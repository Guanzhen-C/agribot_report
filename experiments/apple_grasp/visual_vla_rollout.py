"""Evaluate the corrected demonstrations' VLA in the matching parked OrBot scene."""

from collections import deque
import json
from pathlib import Path

import numpy as np

from experiments.apple_vision_rl.capture_continuous_chunk import stamp_ns, vectors
from experiments.apple_vision_rl.continuous_chunk import MAX_GAP_M
from experiments.apple_vision_rl.continuous_policy_wire import connect
from experiments.apple_vision_rl.paper.continuous_bounded_jaw import bound_jaw
from experiments.apple_vision_rl.paper.continuous_orchard_live import (
    StalePolicyObservation, dispatch, limits, resize_rgb, stable_tray,
)
from experiments.apple_vision_rl.paper.continuous_receding_check import wait_for_still
from experiments.apple_vision_rl.paper.full_orchard_collect import cargo_positions
from experiments.apple_vision_rl.parked_scene import JOINTS
from experiments.orbot_baseline.run import check_sim_scope, observe_fruit
from visual_batch import INSTRUCTION, read


def goal_distance(arm, plant, goal):
    position, _ = plant.pose([arm.joints[name] for name in JOINTS])
    return float(np.linalg.norm(position - goal))


def MotionFeedback(base):
    class MeasuredMotion(base):
        def __init__(self, scene, output):
            self.measured = deque(maxlen=48)
            super().__init__(scene, output)
            self.overview = self.observation_cameras[1][0]
            self.report.update(object_pose_source="wrist and right overview RGB, measured TCP and aperture",
                               fine_alignment="SmolVLA action chunks")

        def receive_joints(self, message):
            super().receive_joints(message)
            timestamp = stamp_ns(message)
            joints = vectors(message.name, message.position)
            if timestamp > 0 and joints is not None:
                self.measured.append((timestamp, joints))

    return MeasuredMotion


def physical_events(trace, apple):
    with trace.open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    grip = next((row for row in rows if row.get("fruit") == apple and row["event"] == "established_grip"), None)
    if grip is None:
        return {}
    events = {"grip": grip}
    detach = next((row for row in rows if row.get("fruit") == apple and row["event"] == "break"
                   and row["sim_s"] > grip["sim_s"] and row["left"] and row["right"]), None)
    if detach is None:
        return events
    events["detach"] = detach
    closure = next((row for row in rows if row.get("fruit") == apple and row["event"] in ("opened_grip", "grip_slipped")
                    and row["sim_s"] > detach["sim_s"]), None)
    if closure is not None:
        events["release" if closure["event"] == "opened_grip" else "slip"] = closure
    return events


def rollout(arm, plant, apple, scene, out, trace, metrics, *, fit, chunks, monitor_goal=False):
    check_sim_scope()
    manifest = read(fit)
    checkpoint = Path(manifest["weights"])
    digest = manifest["weights_sha256"]
    goal_conditioned = manifest.get("goal_conditioned", False)
    metrics["selectable_fruit_source"] = "SmolVLA RGB and proprioception"
    result = dict(status="chunk_budget_reached", scored_apple=apple, checkpoint=str(checkpoint),
                  checkpoint_sha256=digest, instruction=INSTRUCTION, issued_chunks=0,
                  rejected_chunks=0, jaw_command_range_m=[0., MAX_GAP_M], retimed_prefixes=True, tray=[])
    metrics["policy_test"] = result
    target_view = goal = None
    if goal_conditioned:
        _, camera, fruit = observe_fruit(arm, out, metrics, red_skin=metrics["red_skin"])[0]
        goal = fruit.center
        body_file = out / f"policy_overview_{camera}.npz"
        for eye in range(2):
            (out / f"overview_{eye}.npz").rename(out / f"policy_overview_{eye}.npz")
        with np.load(body_file) as frame:
            target_view = int(frame["stamp_ns"]), resize_rgb(frame["rgb"])
        result["body_rgbd_goal"] = dict(camera=camera, apple_center_in_base_m=goal.tolist(), stamp_ns=target_view[0],
                                        evidence=body_file.name)
        metrics["selectable_fruit_source"] = "chassis RGB-D goal and wrist RGB conditioned SmolVLA"
    metrics["phase"] = "vla_rollout"
    bounds = limits(scene / "vehicle.urdf")
    previous, consecutive = -1, 0
    distance_from_goal = []
    if monitor_goal and goal is not None:
        distance_from_goal.append(goal_distance(arm, plant, goal))
        result["goal_distances_m"] = distance_from_goal
    try:
        with connect(checkpoint, out / "continuous_actor.log", digest, goal_conditioned=goal_conditioned) as predict:
            for i in range(chunks):
                record = out / f"chunk_{i:04d}.json"

                def predict_bounded(views, measured, instruction):
                    raw = predict(views, measured, instruction, body_goal=goal)
                    action = bound_jaw(raw)
                    if (raw[:, 6] != action[:, 6]).any():
                        record.with_suffix(".jaw.json").write_text(json.dumps(raw[:, 6].tolist()) + "\n")
                    return action

                try:
                    previous, issued = dispatch(arm, plant, predict_bounded, bounds, previous, record,
                                                instruction=INSTRUCTION, retime=True, target_view=target_view)
                except StalePolicyObservation:
                    if not monitor_goal:
                        raise
                    result["snapshot_retries"] = result.get("snapshot_retries", 0) + 1
                    previous = max(previous, wait_for_still(arm))
                    issued = False
                result["issued_chunks" if issued else "rejected_chunks"] += 1
                consecutive = 0 if issued else consecutive + 1
                result["physical"] = physical_events(trace, apple)
                physical = result["physical"]
                if distance_from_goal and issued and not physical:
                    distance_from_goal.append(goal_distance(arm, plant, goal))
                    if (len(distance_from_goal) >= 4
                            and min(distance_from_goal[-3:]) - min(distance_from_goal) > .035):
                        result["status"] = "departing_rgbd_goal"
                        break
                if "slip" in physical:
                    result["status"] = "grip_slipped_after_detach"
                    break
                release = physical.get("release")
                if release and release["stem_broken"] and arm.get_clock().now().nanoseconds / 1e9 > release["sim_s"] + 1.:
                    observed = arm.wait_observation()
                    position, = cargo_positions(observed, [apple])
                    tray = result["tray"]
                    if not position["inside_tray"]:
                        tray.clear()
                    elif not tray or observed["stamp"] - tray[-1]["observation"] >= .16:
                        tray.append(dict(observation=observed["stamp"], **position))
                    if stable_tray(tray):
                        result["status"] = "verified_tray_deposit"
                        metrics["phase"] = "vla_deposit_verified"
                        return apple
                if consecutive >= 3:
                    result["status"] = "no_safe_model_prefix"
                    break
    except (RuntimeError, ValueError, TimeoutError) as error:
        result.update(status="stopped", error=str(error))
        raise
    return None


def recovery_start(arm, plant, apple, scene, out, trace, metrics, *, fit, chunks, record=True):
    try:
        completed = rollout(arm, plant, apple, scene, out, trace, metrics, fit=fit, chunks=chunks,
                            monitor_goal=not record)
    except TimeoutError as error:
        recoverable = {"No source-stamped stationary wrist, overview and joint packet",
                       "Joint feedback did not stabilize; no new continuous action may execute"}
        if record or str(error) not in recoverable:
            raise
        completed = None
    result = metrics["policy_test"]
    if completed is not None and not record:
        return completed
    with trace.open() as stream:
        contacted = any(json.loads(line)["event"] in {"established_grip", "break"}
                        for line in stream if line.endswith("\n"))
    if contacted or (record and result["issued_chunks"] < 1):
        raise RuntimeError("Capture needs a model-induced arm state before fruit contact")
    commands = out / "arm_commands.jsonl"
    if commands.is_file():
        commands.rename(out / "policy_prelude_commands.jsonl")
    result["visual_takeover"] = True
    metrics["selectable_fruit_source"] = "live RGB-D during expert recovery"
    arm.report["fine_alignment"] = "live wrist RGB-D during visual recovery"
    metrics["recovery_start_sim_s"] = arm.get_clock().now().nanoseconds / 1e9
    arm.fingers(.0089)
