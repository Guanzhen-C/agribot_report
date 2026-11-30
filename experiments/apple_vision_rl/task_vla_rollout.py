"""Execute whole-task SmolVLA action requests with the existing MoveIt checks."""

import base64
from collections import deque
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW
from agribot_hil_apple.harvest import Harvester, pose, world_to_base
from camera_sync import closest_frame, fresh_pair
from parked_scene import VIEW_DISTANCE
from simulate import nsec, save_image
from task_vla_wire import (ALLOWED, ANNOTATED_CAPTURE_SCHEMA, ANNOTATED_INSTRUCTION, Action, CAPTURE_SCHEMA,
                           GripFeedback, INSTRUCTIONS, OVERVIEW_FOV, RAW_STATE_DIM,
                           check_action, encode_feedback, task_views)


def xyz(point):
    return np.array([point.x, point.y, point.z])


def quaternion(message):
    return [message.x, message.y, message.z, message.w]


def visual_choices(observation, requested, overview, camera_pose):
    camera = Rotation.from_euler("xyz", camera_pose[3:])
    focal = 320./math.tan(OVERVIEW_FOV/2.)
    indexed = []
    for fruit in observation["fruits"]:
        if fruit["model"] not in requested:
            continue
        center = np.asarray(fruit["grasp_in_base"])-.052*np.asarray(fruit["stem_axis_in_base"])
        x, y, z = camera.inv().apply(center-np.asarray(camera_pose[:3]))
        if x <= .05:
            continue
        u, v = int(round(320.-focal*y/x)), int(round(240.-focal*z/x))
        if not (12 <= u < 628 and 12 <= v < 468):
            continue
        crop = overview[v-12:v+12, u-12:u+12].astype(np.float32)
        r, g, b = crop.transpose(2, 0, 1)
        # Use chroma in the projected fruit region, including fruit visible in deep shade.
        red = int(np.count_nonzero((r >= 9) & (r >= 1.7*g+3) & (r >= 1.3*b+3)))
        indexed.append(dict(model=fruit["model"], u=u, v=v, red_pixels=red))
    return sorted(indexed, key=lambda item: item["u"])


class WholePick:
    def __init__(self, arm, requested, side, directory):
        self.arm, self.requested, self.side, self.directory = arm, requested, side, directory
        self.instruction = INSTRUCTIONS[side]
        self.overview_frames, self.overview_depth_frames = deque(maxlen=12), deque(maxlen=12)
        self.matched_overview = None
        self.overview_sub = arm.create_subscription(Image, "/apple_rl/overview/image_raw",
                                                      self.receive, qos_profile_sensor_data)
        self.model = None
        self.close_stamp = None
        self.phase = "unselected"
        self.offset = arm.test_offset
        self.samples = []
        self.recording = arm.policy is None
        self.paper_site = arm.task_manifest.get("paper_target_site")
        self.paper_solo = self.paper_site is not None and arm.task_manifest.get("paper_context_site") is None
        self.visual_target = None
        self.visual_pair = False
        self.visual_anchor = None
        self.selection_transit_reference = None
        self.other_fruit = {}
        if self.paper_solo:
            if not self.recording and arm.policy.metadata.get("supports_annotated_target") is not True:
                raise ValueError("The checkpoint does not support annotated targets")
            self.model, = requested
            self.phase = "selected"
            self.instruction = ANNOTATED_INSTRUCTION
        self.choices = []
        self.feedback = GripFeedback()
        self.paper_chain = self.overview_depth_sub = None
        if arm.task_manifest.get("paper_chain") is not None:
            from paper.chain_runtime import LiveChain
            config = arm.task_manifest["paper_chain"]
            if config.get("overview_first"):
                self.overview_depth_sub = arm.create_subscription(Image, "/apple_rl/overview/depth/image_raw",
                                                                  self.receive_overview_depth, qos_profile_sensor_data)
            self.paper_chain = LiveChain(arm, config, overview=self.overview_rgbd if self.overview_depth_sub else None)
            if "visual_target" in config:
                from experiments.apple_vision_rl.paper.fruit_target import TargetDetector
                source = config["visual_target"]
                self.visual_pair = source.get("paired_instructions", False)
                self.visual_anchor = source.get("recorded_anchor")
                if ((not self.paper_solo and not self.visual_pair) or self.paper_site is None or self.recording or
                        self.overview_depth_sub is None or (self.visual_pair and len(requested) != 2)):
                    raise ValueError("Visual target qualification requires an instrumented research trial")
                self.visual_target = TargetDetector(Path(source["fit"]), source["variant"], source["fit_sha256"])
                self.model = None

    def detect_visual_targets(self, filename, **envelope):
        arm = self.arm
        frame = self.overview_rgbd()
        rgb, depth, stamp = frame
        cam = [*arm.overview_pose[:3], *Rotation.from_euler("xyz", arm.overview_pose[3:]).as_quat()]
        shoulder = xyz(arm.fk(link="manipulator_link1").position)
        results, probability = self.visual_target.predict(rgb[::2, ::2], depth[::2, ::2], cam, OVERVIEW_FOV, shoulder, **envelope)
        np.savez_compressed(self.directory / filename, rgb=rgb, depth_m=depth, probability=probability,
                            stamp_ns=stamp, camera_in_base=cam, fov=OVERVIEW_FOV, shoulder=shoulder)
        return frame, results, cam, shoulder, probability

    def qualify_visual_target(self, **envelope):
        from experiments.apple_vision_rl.paper.fruit_target import ordered_pair

        arm = self.arm
        frame, results, _, _, _ = self.detect_visual_targets("visual_target_frame.npz", **envelope)
        stamp = frame[2]
        selected = None if self.visual_pair else next((row for row in results if row["coarse_reach"]), None)
        arm.event("paper_visual_target_proposed", candidates=results, chosen=selected, frame_stamp_ns=stamp,
                  inputs="fresh calibrated chassis RGB-D and measured arm shoulder only", **self.visual_target.provenance)
        if self.visual_pair:
            if self.visual_anchor is None:
                self.choices = ordered_pair(results)
                order = "mounted image left to right, independent of simulated IDs"
            else:
                from experiments.apple_vision_rl.paper.visual_tracks import reassociate

                base = arm.wait_observation()["base_in_world"]
                track = reassociate(self.visual_anchor["points_in_map"], results, base)
                arm.event("paper_visual_pair_reassociated", anchor_file=self.visual_anchor["path"], base=base,
                          eligible=len([r for r in results if r["coarse_reach"]]), status=track is not None,
                          errors_m=None if track is None else track["errors_m"])
                if track is None:
                    raise RuntimeError("The original two visual tracks could not be reacquired")
                self.choices = track["candidates"]
                order = "first-view left to right, with sensor-derived anchors preserved"
            self.visual_pair_frame = frame
            arm.event("paper_visual_pair_qualified", ordered_candidates=self.choices, frame_stamp_ns=stamp,
                      order=order)
            return
        if selected is None:
            raise RuntimeError("No qualified apple in the visual work envelope")
        self.bind_visual_target(selected, frame)

    def bind_visual_target(self, selected, frame):
        from experiments.apple_vision_rl.paper.fruit_target import RADIAL_APPLE_M, bind, bind_pair

        arm = self.arm
        # The chosen pixel is already fixed. Only this binding uses simulated fruit poses.
        observed = arm.wait_observation()
        centers = {}
        for fruit in observed["fruits"]:
            if fruit["model"] in self.requested:
                center = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -RADIAL_APPLE_M])
                centers[fruit["model"]] = world_to_base(center, observed["base_in_world"])
        if self.visual_pair:
            association = bind_pair(self.choices, centers)
            self.model, error = association[self.choices.index(selected)]
            arm.event("paper_visual_pair_identity_verified", identities=[name for name, _ in association],
                      errors_m=[value for _, value in association], phase="after command choice; no candidate substitution")
        else:
            self.model, error = bind(selected, centers)
        self.paper_chain.visual_lock = frame, selected
        if self.visual_pair:
            self.other_fruit = {f["model"]: f["socket_in_world"] for f in observed["fruits"]
                                if f["model"] in self.requested and f["model"] != self.model}
            if len(self.other_fruit) != 1:
                raise RuntimeError("The second registered fruit was not observed")
        arm.event("paper_visual_target_bound", model=self.model, site=arm.task_sites.get(self.model, self.model),
                  measured_association_error_m=error,
                  use="Gazebo object identity for planning, contact and transfer; not an input to visual selection")

    def verify_other_fruit(self):
        arm = self.arm
        positions = {item["model"]: item["socket_in_world"] for item in arm.wait_observation()["fruits"]}
        delta = {name: math.dist(point, positions[name]) if name in positions else None for name, point in self.other_fruit.items()}
        stable = bool(delta) and all(value is not None and value <= .015 for value in delta.values())
        arm.event("paper_non_target_verified", displacement_m=delta, stable=stable)
        if not stable:
            raise RuntimeError("The unselected fruit did not remain on its original branch")

    def receive(self, message):
        self.overview_frames.append((nsec(message.header.stamp), message))

    def receive_overview_depth(self, message):
        self.overview_depth_frames.append((nsec(message.header.stamp), message))

    def overview_matches(self, wrist_stamp, *, after=-1):
        pair = closest_frame(self.overview_frames, wrist_stamp, 160_000_000, after=after)
        self.matched_overview = pair[1] if pair else None
        return self.matched_overview is not None

    def overview_frame(self, message):
        if message.encoding not in ("rgb8", "bgr8"):
            raise ValueError(f"Unexpected overview encoding: {message.encoding}")
        rgb = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        rgb = rgb[:, :message.width*3].reshape(message.height, message.width, 3)
        return rgb if message.encoding == "rgb8" else rgb[:, :, ::-1], nsec(message.header.stamp)

    def overview_rgbd(self):
        current = self.arm.get_clock().now().nanoseconds
        deadline = time.monotonic()+3.
        while time.monotonic() < deadline:
            rclpy.spin_once(self.arm, timeout_sec=.03)
            pair = fresh_pair(self.overview_frames, self.overview_depth_frames, current)
            if pair is None:
                continue
            rgb, depth, stamp = pair
            if depth.encoding != "32FC1" or (depth.width, depth.height) != (rgb.width, rgb.height):
                raise ValueError("Chassis RGB-D camera returned incompatible registered images")
            dtype = ">f4" if depth.is_bigendian else "<f4"
            meters = np.frombuffer(depth.data, dtype=dtype).reshape(depth.height, depth.step//4)[:, :depth.width]
            return self.overview_frame(rgb)[0], meters, stamp
        raise TimeoutError("No synchronized chassis RGB-D after the current pose")

    def observe(self, step, suffix="", after=None):
        arm = self.arm
        observed = arm.wait_observation()
        tcp = arm.fk()
        q = np.array([arm.joints[name] for name in JOINTS])
        check_view = self.overview_matches if after is None else lambda value: (
            value > after[0] and self.overview_matches(value, after=after[1]))
        rgb, depth, stamp = arm.fresh_wrist(check_view)
        overview, overview_stamp = self.overview_frame(self.matched_overview)
        contact = self.model is not None and arm.stem_pair_present(arm.stem_matches(self.model))
        state = np.asarray([*arm.opening(), *(2.*xyz(tcp.position)),
            *Rotation.from_quat(quaternion(tcp.orientation)).apply([0., 0., 1.]),
            *np.sin(q), *np.cos(q), float(self.model is not None), float(contact),
            float(bool(arm.report.get("held_fruit"))), float(bool(arm.report["harvested"]))], np.float32)
        if state.shape != (RAW_STATE_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("Invalid whole-task robot feedback")
        if self.paper_site is not None:
            raw = self.directory / "raw" / f"step_{step:02d}{suffix}.npz"
            np.savez_compressed(raw, wrist_rgb=(rgb if arm.rgb.encoding == "rgb8" else rgb[:, :, ::-1]),
                wrist_depth_m=depth, overview_rgb=overview, wrist_rgb_stamp_ns=nsec(arm.rgb.header.stamp),
                depth_stamp_ns=stamp, overview_stamp_ns=overview_stamp, joint_names=JOINTS+FINGERS,
                joint_positions=[arm.joints[n] for n in JOINTS+FINGERS], base_in_world=observed["base_in_world"],
                tcp_in_base=[*xyz(tcp.position), *quaternion(tcp.orientation)])
        return task_views(rgb, depth, overview), state, stamp, overview_stamp, observed, overview

    def teacher(self):
        if self.phase == "unselected":
            return Action.SELECT_LEFT if self.side == "left" else Action.SELECT_RIGHT
        if self.phase == "pregrasp":
            return Action.ADVANCE if abs(self.offset) < .001 else (
                Action.LEFT if self.offset > 0 else Action.RIGHT)
        action, = ALLOWED[self.phase]
        return action

    def request_action(self, step, images, state, suffix=""):
        if self.recording:
            action = self.teacher()
            self.samples.append((images, state, int(action)))
            return action, {"policy": "MoveIt demonstration", "accepted": True}
        reference = self.selection_transit_reference if self.phase == "unselected" else None
        images, state = encode_feedback(state, images, self.feedback, self.arm.policy.metadata["view_schema"],
                                        transit_reference=reference)
        payload = dict(views=base64.b64encode(images.tobytes()).decode("ascii"), state=state.tolist())

        def predict(instruction, append):
            path = self.directory / f"step_{step:02d}{suffix}{append}.npz"
            np.savez_compressed(path, views=images, state=state, instruction=instruction)
            result = self.arm.policy.request(dict(payload, instruction=instruction))
            action = result.pop("action")
            if type(action) is not int or action not in range(len(Action)):
                raise RuntimeError("SmolVLA returned an invalid whole-task action")
            result.update(policy="SmolVLA", model_input=str(path.relative_to(self.arm.output_dir)),
                          accepted=result["margin"] >= self.arm.policy.metadata["min_margin"])
            return Action(action), result

        action, result = predict(self.instruction, "")
        if self.visual_pair and self.phase == "unselected" and step == 0:
            other_side = "right" if self.side == "left" else "left"
            alternative, counterfactual = predict(INSTRUCTIONS[other_side], "_instruction_swap")
            actual_expected = Action.SELECT_LEFT if self.side == "left" else Action.SELECT_RIGHT
            counterfactual_expected = Action.SELECT_RIGHT if self.side == "left" else Action.SELECT_LEFT
            confirmed = (result["accepted"] and counterfactual["accepted"] and action == actual_expected and
                         alternative == counterfactual_expected)
            self.arm.event("paper_paired_instruction_check", actual_instruction=self.instruction,
                           alternative_instruction=INSTRUCTIONS[other_side], actual_action=action.name,
                           alternative_action=alternative.name, actual=result.copy(), alternative=counterfactual,
                           passed=confirmed, same_encoded_observation=True)
            if not confirmed:
                raise RuntimeError("SmolVLA did not distinguish both commands on the same visual observation")
        return action, result

    def reobserve_pregrasp(self, step, action, evidence, state, stamp, overview_stamp):
        from paper.pregrasp_retry import MAX_OBSERVATIONS, MIN_SPACING_NS, PregraspRetry

        decision = PregraspRetry(self.arm.policy.metadata["min_margin"])
        proposal = action.name
        for attempt in range(MAX_OBSERVATIONS):
            selected = decision.observe((stamp, overview_stamp), (state[2:5]*.5).tolist(), action, evidence["scores"])
            self.arm.event("pregrasp_reobservation", step=step, attempt=attempt, model_input=evidence["model_input"],
                           scores=evidence["scores"], **decision.records[-1])
            if selected is not None:
                return selected, dict(evidence, accepted=True, raw_action=action.name, initial_action=proposal,
                                      decision="two-fresh-legal-pregrasp-votes", observations=attempt+1,
                                      legal_margin=decision.records[-1]["legal_margin"]), stamp, overview_stamp
            if attempt+1 == MAX_OBSERVATIONS:
                break
            suffix = f"_retry_{attempt+1}"
            images, state, stamp, overview_stamp, *_ = self.observe(step, suffix, after=(
                stamp+MIN_SPACING_NS-1, overview_stamp+MIN_SPACING_NS-1))
            action, evidence = self.request_action(step, images, state, suffix)
        raise RuntimeError("Pregrasp reobservation could not qualify a consistent legal action")

    def run(self, *, after_selection=None, observation_envelope=None, acquire=None):
        self.directory.mkdir(exist_ok=False)
        if self.paper_site is not None:
            (self.directory / "raw").mkdir()
        try:
            if acquire is not None:
                acquire(self)
            elif self.visual_target is not None:
                self.qualify_visual_target(**(observation_envelope or {}))
            for step in range(28):
                images, state, stamp, overview_stamp, observed, overview = self.observe(step)
                if step == 0 and self.visual_target is None:
                    save_image(self.directory / "target_overview.png", overview)
                    self.choices = visual_choices(observed, self.requested, overview, self.arm.overview_pose)
                    self.arm.event("vla_target_proposals", choices=self.choices,
                                   pose_source="Gazebo projection with RGB visibility check")
                    if self.paper_solo:
                        self.arm.event("paper_target_preselected", model=self.model, site=self.paper_site,
                                       source="simulator annotation; not a visual selection")
                    elif len(self.choices) != 2 or not any(item["red_pixels"] >= 16 for item in self.choices):
                        raise RuntimeError("No visible candidate in the calibrated pair")
                    elif self.paper_site is not None:
                        if any(item["red_pixels"] < 16 for item in self.choices) or self.choices[1]["u"]-self.choices[0]["u"] < 25:
                            raise RuntimeError("Target and context fruit are not separately visible in the fixed camera")
                        left, right = (self.arm.task_sites.get(item["model"], item["model"]) for item in self.choices)
                        if self.paper_site not in (left, right):
                            raise RuntimeError("The planned target site is missing from the measured camera pair")
                        self.side = "left" if self.paper_site == left else "right"
                        self.instruction = INSTRUCTIONS[self.side]
                action, evidence = self.request_action(step, images, state)
                if (self.arm.task_manifest.get("paper_pregrasp_retry") and not self.recording and self.phase == "pregrasp"
                        and action == Action.CLOSE and evidence["accepted"]):
                    action, evidence, stamp, overview_stamp = self.reobserve_pregrasp(step, action, evidence, state, stamp, overview_stamp)
                self.arm.event("task_policy_step", step=step, action=action.name, guard_state=self.phase,
                               wrist_stamp_ns=stamp, overview_stamp_ns=overview_stamp,
                               model=self.model, instruction=self.instruction, **evidence)
                if not evidence["accepted"]:
                    raise RuntimeError(f"SmolVLA action {action.name} was below the minimum margin")
                check_action(self.phase, action)
                finished = self.execute(action)
                self.feedback.completed(action)
                self.arm.event("task_action_executed", step=step, action=action.name,
                               guard_state_after=self.phase, model=self.model)
                if after_selection is not None and action in (Action.SELECT_LEFT, Action.SELECT_RIGHT):
                    after_selection(self)
                if finished:
                    if self.visual_pair:
                        self.verify_other_fruit()
                    if self.recording:
                        views, states, actions = zip(*self.samples)
                        np.savez_compressed(self.directory / "demonstration.npz", views=np.stack(views),
                            state=np.stack(states), actions=actions, instruction=self.instruction,
                            view_schema=(ANNOTATED_CAPTURE_SCHEMA if self.paper_solo else CAPTURE_SCHEMA),
                            selected=self.model,
                            selected_site=self.arm.task_sites.get(self.model, self.model))
                    return
            raise RuntimeError("Whole-task SmolVLA did not finish within its action budget")
        finally:
            self.arm.destroy_subscription(self.overview_sub)
            if self.overview_depth_sub is not None:
                self.arm.destroy_subscription(self.overview_depth_sub)

    def plan_pregrasp(self, approach):
        arm = self.arm
        start = arm.state()
        checked = dict(zip(approach.joint_names, approach.points[0].positions, strict=True))
        checked_seed = arm.state([checked.get(name, value) for name, value in
                                  zip(start.joint_state.name, start.joint_state.position, strict=True)])
        # Preserve the tested IK branch when moving farther back to the wrist-camera pose.
        probe = (self.target - math.copysign(.002, self.offset)*self.lateral if self.offset
                 else self.target + VIEW_DISTANCE*self.direction)
        for name, seed in (("checked_approach", checked_seed), ("current_pose", start)):
            try:
                staging = arm.ik(self.target, self.q, seed)
                arm.cartesian(staging, pose(probe, self.q))
                return arm.plan(start, staging)
            except RuntimeError as error:
                arm.event("task_pregrasp_seed_rejected", seed=name, reason=str(error))
        raise RuntimeError("No collision-checked pregrasp branch with a smooth next movement")

    def paper_direction_candidate(self, angles):
        # The direction is an experimental input, not a replacement for the arm motion checks.
        from paper.chain_oracle import frame_at_grasp

        arm = self.arm
        observation = arm.wait_observation()
        arm.environment(observation)
        fruit = next(item for item in observation["fruits"] if item["model"] == self.model)
        target, stem = np.asarray(fruit["grasp_in_base"]), np.asarray(fruit["stem_axis_in_base"])
        direction, quat = frame_at_grasp(target, xyz(arm.fk(link="manipulator_link1").position), stem, *angles)
        start = arm.state()
        try:
            stage = arm.ik(target-VIEW_DISTANCE*direction, quat, start)
            approach = arm.cartesian(stage, pose(target, quat))
        except RuntimeError:
            goal = arm.ik(target, quat, start)
            stage = arm.ik(target-VIEW_DISTANCE*direction, quat, goal)
            approach = arm.cartesian(stage, pose(target, quat))
        arm.event("paper_approach_direction", model=self.model, azimuth_rad=angles[0], elevation_rad=angles[1],
                  source="designated experiment angle; verified IK and approach")
        return fruit, None, approach, pose(target-.035*direction, quat)

    def execute(self, action):
        arm = self.arm
        if action in (Action.SELECT_LEFT, Action.SELECT_RIGHT):
            side = "left" if action == Action.SELECT_LEFT else "right"
            selected = self.choices[int(side == "right")]
            if self.visual_pair:
                if side != self.side:
                    raise RuntimeError("VLA target did not match the requested side")
                self.bind_visual_target(selected, self.visual_pair_frame)
            else:
                if selected["red_pixels"] < 16:
                    raise RuntimeError(f"Selected fruit {selected['model']} is occluded in the overview image")
                self.model = selected["model"]
            arm.event("vla_target_selected", side=side, requested_side=self.side, model=self.model,
                      site=arm.task_sites.get(self.model, self.model))
            if side != self.side:
                raise RuntimeError("VLA target did not match the requested side")
            self.phase = "selected"
        elif action == Action.PREGRASP:
            if self.paper_chain is not None:
                planned, self.target, self.direction, self.q = self.paper_chain.scout_and_rank(self.model)
                self.lateral = Rotation.from_quat(self.q).apply([0., 1., 0.])
                if len(planned.points) >= 2:
                    arm.execute(planned)
            else:
                angles = arm.task_manifest.get("paper_direction_rad")
                candidates = ([self.paper_direction_candidate(angles)] if angles is not None else
                              Harvester.candidates(arm, models={self.model}, maximum=1))
                if not candidates:
                    raise RuntimeError("The VLA-selected fruit has no collision-checked approach")
                _, _, approach, pre = candidates[0]
                self.q = quaternion(pre.orientation)
                rotation = Rotation.from_quat(self.q)
                self.direction, self.lateral = rotation.apply([0., 0., 1.]), rotation.apply([0., 1., 0.])
                self.target = xyz(pre.position) - (VIEW_DISTANCE-.035)*self.direction + self.offset*self.lateral
                arm.execute(self.plan_pregrasp(approach))
            self.phase = "pregrasp"
        elif action in (Action.LEFT, Action.RIGHT):
            delta = -.002 if action == Action.LEFT else .002
            self.offset += delta
            if abs(self.offset) > .0121:
                raise RuntimeError("VLA left its collision-checked wrist adjustment range")
            self.target += delta*self.lateral
            arm.execute(arm.cartesian(arm.state(), pose(self.target, self.q)))
        elif action == Action.ADVANCE:
            arm.execute(arm.cartesian(arm.state(), pose(self.target+VIEW_DISTANCE*self.direction, self.q)))
            self.phase = "at_stem"
        elif action == Action.CLOSE:
            if self.paper_chain is not None:
                self.paper_chain.before_close(self.model)
            self.close_stamp = arm.close_on_stem(self.model)
            self.phase = "contact"
        elif action == Action.DETACH:
            deadline = time.monotonic()+1.5
            while not arm.stem_pair_present(arm.stem_matches(self.model, self.close_stamp)):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Cannot detach without fresh contact on both fingers")
                rclpy.spin_once(arm, timeout_sec=.02)
            arm.transfer_fixture(self.model)
            arm.report["held_fruit"] = self.model
            arm.event("stem_detached_from_tree", model=self.model)
            arm.attach_planning_object(self.model)
            self.phase = "attached"
        elif action == Action.RETREAT:
            if self.paper_chain is not None:
                self.paper_chain.retreat(self.model)
            else:
                arm.retreat_held(self.model)
            self.phase = "clear"
        elif action == Action.MOVE_TO_TRAY:
            arm.move_to_tray(self.model)
            self.phase = "over_tray"
        elif action == Action.RELEASE:
            observation = arm.wait_observation()
            fruit = next(f for f in observation["fruits"] if f["model"] == self.model)
            body = np.asarray(fruit["socket_in_world"]) + Rotation.from_quat(
                fruit["orientation_in_world"]).apply([0., 0., -.032])
            x, y, z = world_to_base(body, observation["base_in_world"])
            if not (-.15 < x < .03 and abs(y) < .14 and .31 < z < .45):
                raise RuntimeError("The held fruit is not over the tray; release rejected")
            arm.release_into_tray(self.model)
            arm.report.pop("held_fruit")
            arm.report["harvested"].append(self.model)
            arm.event("fruit_deposited", model=self.model)
            self.phase = "deposited"
        elif action == Action.STOW:
            Harvester.stow(arm)
            self.phase = "stowed"
        elif action == Action.FINISH:
            if any(abs(arm.joints[name]-v) > .02 for name, v in zip(JOINTS, STOW)):
                raise RuntimeError("The arm is not stowed at the end of the VLA task")
            arm.event("vla_task_completed", model=self.model, scripted_demonstration=self.recording)
            return True
        return False
