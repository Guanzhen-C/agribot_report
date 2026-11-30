"""Paper-only direction selection on a fresh wrist frame, with full-chain planning veto."""

import math
from pathlib import Path
from hashlib import sha256
import time

import numpy as np
from scipy.spatial.transform import Rotation

from agribot_hil_apple.harvest import pose
from parked_scene import CAMERA, WRIST_FOV, wrist_orientation_in_shell
from task_vla_wire import OVERVIEW_FOV
from .chain_features import bake_observation, candidate_features
from .chain_learning import Scorer
from .chain_oracle import GRIPPER, SCREEN_IK_SEC, ChainChecks, NoPlan, frame_at_grasp, fruit_object, pose_parts
from .chain_sweep import PREGRASP_DISTANCE, SweepView
from .stage_budget import FULL_CHAIN, checks_in_budget


SCOUT_ANGLES = ((0., -.2), (1.2, -.2), (-1.2, -.2), (.6, -.2), (-.6, -.2), (0., .2), (0., -.4))
MAX_SCOUT_FRAMES = 2


class WristCueUnavailable(RuntimeError):
    pass


def camera_pose(shell, orientation):
    return shell+orientation.apply(CAMERA), orientation*wrist_orientation_in_shell()


def project(center, origin, view, width, height, fov=WRIST_FOV):
    x, y, z = view.inv().apply(center-origin)
    if x <= .025:
        raise WristCueUnavailable("The annotated fruit is not in front of the camera")
    focal = width/(2*math.tan(fov/2.))
    uv = [round(width/2-focal*y/x), round(height/2-focal*z/x)]
    if not (7 <= uv[0] < width-7 and 7 <= uv[1] < height-7):
        raise WristCueUnavailable("The annotated fruit is outside the image interior")
    return uv


class LiveChain:
    def __init__(self, arm, config, overview=None):
        if config["order"] not in ("learned", "fixed"):
            raise ValueError("Invalid paper chain order")
        self.arm, self.config, self.overview = arm, config, overview
        self.path = Path(config["weights"])
        self.scorer = Scorer(self.path)
        if not self.scorer.angles or not 1 <= config["budget"] <= len(self.scorer.angles):
            raise ValueError("Paper chain checkpoint and planning budget are incompatible")
        self.checks = ChainChecks(self.arm.call, config["ik_sec"], config["plan_sec"])
        self.exit_at_close = None
        self.visual_lock = None
        self.station_witness = None

    def read_target(self, model):
        observation = self.arm.wait_observation()
        item = next(fruit for fruit in observation["fruits"] if fruit["model"] == model)
        base = observation["base_in_world"]
        orient = Rotation.from_quat(base[3:]).inv()
        socket = orient.apply(np.asarray(item["socket_in_world"])-base[:3])
        rotation = orient*Rotation.from_quat(item["orientation_in_world"])
        shape = fruit_object(model, socket, rotation, item.get("socket_to_branch_m", .04))
        return shape, np.asarray(item["grasp_in_base"]), rotation.apply([0., 0., 1.]), orient.apply([0., 0., 1.])

    def scout_and_rank(self, model):
        arm = self.arm
        arm.environment(arm.wait_observation())
        if self.overview is not None:
            try:
                return self.rank(model, source="overview")
            except WristCueUnavailable as error:
                arm.event("chain_overview_frame_rejected", model=model, reason=str(error))
                if self.visual_lock is not None:
                    raise  # This arm of the comparison may not fall back to a simulator-derived pixel.
        target, grasp, stem, _ = self.read_target(model)
        center, _ = pose_parts(target.primitive_poses[0])
        frames = 0
        for angles in SCOUT_ANGLES:
            calls = sum(self.checks.calls.values())
            start = arm.state()
            try:
                shoulder, _ = self.checks.fk(start, "manipulator_link1")
                direction, quat = frame_at_grasp(grasp, shoulder, stem, *angles)
                stage = self.checks.ik(grasp-PREGRASP_DISTANCE*direction, quat, start)
                origin, view = camera_pose(*self.checks.fk(stage, GRIPPER))
                project(center, origin, view, 320, 240)
                trajectory = self.checks.trajectory(start, stage)
            except (NoPlan, WristCueUnavailable) as error:
                arm.event("chain_scout_rejected", model=model, angle=list(angles), reason=str(error),
                          planning_calls=sum(self.checks.calls.values())-calls)
                continue
            arm.event("chain_scout_verified", model=model, angle=list(angles),
                      planning_calls=sum(self.checks.calls.values())-calls)
            if len(trajectory.points) >= 2:
                arm.execute(trajectory)
            frames += 1
            try:
                return self.rank(model)
            except WristCueUnavailable as error:
                arm.event("chain_scout_frame_rejected", model=model, angle=list(angles), reason=str(error))
                if frames == MAX_SCOUT_FRAMES:
                    break
        raise RuntimeError("No collision-checked wrist observation within the scout budget")

    def rank(self, model, source="wrist"):
        arm = self.arm
        self.checks.target, self.checks.grasp, self.checks.stem, up = self.read_target(model)
        if not self.checks.has_world_object(model):
            raise RuntimeError("Cannot verify the load: the selected fruit is absent from the planning scene")
        self.checks.inspect_start(arm.state())
        if source == "overview":
            camera_origin, view = np.asarray(arm.overview_pose[:3]), Rotation.from_euler("xyz", arm.overview_pose[3:])
            try:
                rgb, depth, stamp = self.overview() if self.visual_lock is None else self.visual_lock[0]
            except (TimeoutError, ValueError) as error:
                raise WristCueUnavailable(str(error)) from error
            fov = OVERVIEW_FOV
        else:
            camera_origin, view = camera_pose(*pose_parts(arm.fk(link=GRIPPER)))
            rgb, depth, stamp = arm.fresh_wrist()
            if arm.rgb.encoding == "bgr8":
                rgb = rgb[:, :, ::-1]
            fov = WRIST_FOV
        camera = [*camera_origin.tolist(), *view.as_quat().tolist()]
        rgb, depth = rgb[::2, ::2], depth[::2, ::2]
        center_hint, _ = pose_parts(self.checks.target.primitive_poses[0])
        height, width = depth.shape
        uv = (project(center_hint, camera_origin, view, width, height, fov)
              if self.visual_lock is None else self.visual_lock[1]["uv"])
        # The known center remains a veto after visual estimation, not a ranking feature.
        try:
            sensed = bake_observation(rgb, depth, uv, camera, fov)
        except ValueError as error:
            raise WristCueUnavailable(str(error)) from error
        center_error = math.dist(sensed[0], center_hint)
        if center_error > .065:
            raise WristCueUnavailable(f"The observed cue does not match the selected visible fruit ({center_error:.3f} m)")
        angles = self.scorer.angles
        features = np.stack([candidate_features(*sensed, self.checks.shoulder, up, az, el) for az, el in angles])
        if self.scorer.sweep:
            sweep = SweepView(rgb, depth, camera, fov, sensed[0], sensed[1])
            features = np.stack([sweep.features(x, self.checks.shoulder, up, az, el)
                                 for x, (az, el) in zip(features, angles, strict=True)])
        scores = self.scorer.score(features)
        order = (list(range(len(angles))) if self.config["order"] == "fixed" else
                 sorted(range(len(angles)), key=lambda i: -scores[i]))
        if self.config.get("ik_priority"):
            began = time.monotonic()
            screen = self.checks.screen_approaches(angles)
            if len(screen) != len(angles):
                raise RuntimeError("The park is not clear for directional IK screening")
            initial = order
            order = sorted(order, key=lambda i: screen[i]["error"] is not None)
            arm.event("chain_ik_priority", model=model, seconds_per_query=SCREEN_IK_SEC,
                      wall_sec=time.monotonic()-began, probes=screen, original_order=initial, order=order)
        np.savez_compressed(arm.output_dir / f"chain_{source}_view.npz", rgb=rgb, depth_m=depth, stamp_ns=stamp,
                            camera_in_base=camera, fov=fov, target_pixel=uv, features=features, angles=angles,
                            schema=self.scorer.schema)
        cue_source = "annotated 2D projection" if self.visual_lock is None else "qualified RGB-D component"
        witness = None
        if self.config.get("evidence_guided_retry") and self.station_witness is not None:
            site, angle = self.station_witness
            if site != model or self.visual_lock is None or tuple(angle) not in {tuple(a) for a in angles}:
                raise RuntimeError("Cannot use a station witness from an unverified fruit or direction")
            witness = angle
        arm.event("chain_ranked_live_frame", model=model, frame_stamp_ns=stamp, cue_source=cue_source,
                  rank_input=f"live {source} RGB-D and kinematics; no oracle 3D pose in scorer", angles=angles,
                  view_source=source,
                  scores=scores.tolist(), order=order, policy=self.config["order"], budget=self.config["budget"],
                  schema=self.scorer.schema,
                  weights=str(self.path), weights_sha256=sha256(self.path.read_bytes()).hexdigest(),
                  sensed_center_error_m=center_error, station_witness=witness)
        for result in checks_in_budget(order, angles, self.config["budget"], self.checks.check, witness):
            arm.event("chain_candidate_verified", model=model, **result)
            if tuple(result["labels"]) == FULL_CHAIN:
                return self.checks.last_staging
        raise RuntimeError("No verified full-chain candidate within the pre-registered planning budget")

    def before_close(self, model):
        self.checks.target, self.checks.grasp, self.checks.stem, _ = self.read_target(model)
        if not self.checks.has_world_object(model):
            raise RuntimeError("The selected fruit disappeared before the closure check")
        result = self.checks.check_current_grasp(self.arm.state())
        self.arm.event("chain_preclose_verified", model=model, **result)
        if result["labels"] != [1, 1, 1, 1]:
            raise RuntimeError("The measured grasp failed the loaded pre-close check; gripper remains open")
        self.exit_at_close = self.checks.stem.copy(), result["details"]["selected_retreat_m"]

    def retreat(self, model):
        if self.exit_at_close is None:
            raise RuntimeError("No verified retreat for the actual closure pose")
        arm = self.arm
        stem, (reach, drop) = self.exit_at_close
        origin, rotation = pose_parts(arm.fk())
        horizon = rotation.apply([0., 0., 1.])
        horizon -= np.dot(horizon, stem)*stem
        if np.linalg.norm(horizon) < 1e-6:
            raise RuntimeError("The loaded TCP has no lateral retreat direction")
        end = origin-reach*horizon/np.linalg.norm(horizon)-drop*stem
        # Re-check against the measured state and physically attached payload after detach.
        trajectory = arm.cartesian(arm.state(), pose(end, rotation.as_quat()))
        arm.event("retreat_selected", model=model, horizontal_m=reach, drop_m=drop, source="verified_preclose_chain")
        arm.execute(trajectory)
