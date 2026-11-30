"""Capture real slow approaches and witnessed jaw holds on the original full route."""

import argparse
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from unittest.mock import patch

import numpy as np

from ..continuous_teacher_timing import retime
from ..parked_scene import MountedArm
from . import full_orchard_collect as collect, full_orchard_empty_tray_batch as empty_tray
from .approach_capture import fingerprints
from .orchard_physical_pick import observe_dense


SCHEMA = "lite6_stock_route_slow_expert_v1"
APPROACH_M_S = .045
APPROACH_RAD_S = .24
TRANSIT_M_S = .12
TRANSIT_RAD_S = .80
HOLD_S = .45
HOLD_STEP_S = .045
HOLD_MAX_GAP_S = .10
HOLD_DRIFT_M = .0025
HOLD_DRIFT_RAD = .025
HOLD_CONTACT_AGE_S = .085
MAX_JAW_GAP_M = .01781


def is_stem_pad_pair(model, side, pair):
    return len(pair) == 2 and set(pair) == {
        f"{model}::fruit::grasp_stem", f"hil_ackermann::manipulator_finger{side}::stem_soft_pad_collision",
    }


class JawHold:
    def __init__(self):
        self.reset()

    def reset(self):
        self.rows = []
        self.anchor = None

    def add(self, sim_s, joint_stamp, position, rotation, jaw_gap, bilateral):
        if not bilateral:
            self.reset()
            return False
        if (not math.isfinite(sim_s) or not math.isfinite(joint_stamp) or not math.isfinite(jaw_gap)
                or not 0. <= jaw_gap <= MAX_JAW_GAP_M or not np.isfinite(position).all()):
            raise ValueError("Invalid measured wrist state during closure")
        if self.rows:
            elapsed = sim_s - self.rows[-1]["sim_s"]
            if not 0. < elapsed <= HOLD_MAX_GAP_S or joint_stamp <= self.rows[-1]["joint_receipt"]:
                self.reset()
                return False
        if self.anchor is None:
            self.anchor = np.array(position, copy=True), rotation
        translation = float(np.linalg.norm(position - self.anchor[0]))
        orientation = float((rotation * self.anchor[1].inv()).magnitude())
        if not (translation <= HOLD_DRIFT_M and orientation <= HOLD_DRIFT_RAD):
            self.reset()
            return False
        self.rows.append(dict(sim_s=sim_s, joint_receipt=joint_stamp, translation_m=translation,
                             angle_rad=orientation, measured_gap_m=jaw_gap))
        return len(self.rows) >= 6 and sim_s - self.rows[0]["sim_s"] >= HOLD_S


def latest_bilateral(frames, model, now, began):
    pairs = []
    for side in (1, 2):
        if side not in frames:
            return None
        stamp, states = frames[side]
        if stamp < began or not 0. <= now-stamp <= HOLD_CONTACT_AGE_S:
            return None
        pair = next((state for state in states if is_stem_pad_pair(model, side, state)), None)
        if pair is None:
            return None
        pairs.append((stamp, pair))
    return pairs


def witness_dwell(arm, model, began, plant, output):
    import rclpy

    window = JawHold()
    start = time.monotonic()
    clock = arm.get_clock()
    last = -1.
    interruption = arm.retimed_contact_interruptions
    from agribot_hil_apple.arm_preflight import JOINTS, FINGERS

    while time.monotonic()-start <= 6.:
        rclpy.spin_once(arm, timeout_sec=.03)
        now = clock.now().nanoseconds / 1.e9
        if last >= 0. and now-last < HOLD_STEP_S:
            continue
        last = now
        if interruption != arm.retimed_contact_interruptions:
            window.reset()
            interruption = arm.retimed_contact_interruptions
        if time.monotonic()-arm.joint_receipt > .25 or not all(n in arm.joints for n in JOINTS+FINGERS):
            window.reset()
            continue
        gap = sum(arm.joints[n] for n in FINGERS)
        wrist, orientation = plant.pose([arm.joints[n] for n in JOINTS])
        witness = latest_bilateral(arm.retimed_contact_frames, model, now, began)
        complete = window.add(now, arm.joint_receipt, wrist, orientation, gap, witness is not None)
        if window.rows and window.rows[-1]["sim_s"] == now:
            window.rows[-1].update(pad_pairs=witness, contact_interruptions=interruption, measured_tcp_m=wrist.tolist(),
                                   measured_tcp_xyzw=orientation.as_quat().tolist())
        if complete:
            row = dict(model=model, site=arm.task_manifest.get("paper_target_site"), min_duration_s=HOLD_S,
                       rows=window.rows, max_tcp_drift_m=max(r["translation_m"] for r in window.rows))
            with (output / "retimed_dwell.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            arm.event("continuous_bilateral_dwell", model=model, confirmed_samples=len(window.rows),
                      duration_s=now-window.rows[0]["sim_s"], max_tcp_drift_m=row["max_tcp_drift_m"])
            return
    raise RuntimeError("No continuously witnessed stable opposed-finger hold after closure")


def run(plan, wood, output, fixed_plugin, brake_plugin):
    import full_local as engine
    from agribot_hil_apple.harvest import resample

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Retimed collection is limited to the local software-only Gazebo domain")
    spec, sites = collect.load_plan(plan, allow_unloading=True)
    if not spec.get("teacher_hints"):
        raise ValueError("Use the exact signed original-route teacher plan")
    if empty_tray.batch_sites(spec) != sites:
        raise ValueError("Retimed trajectories require the same empty-tray configuration as the prior demonstrations")
    old_execute, old_close, old_step = engine.TaskHarvester.execute, engine.TaskHarvester.close_on_stem, engine.WholePick.execute
    old_contact = engine.TaskHarvester.contact
    drive, original_save = collect.collect_route, collect.save
    plant = None
    scripts = [Path(__file__), Path(retime.__code__.co_filename), Path(observe_dense.__code__.co_filename)]
    scripts.extend(Path(__file__).resolve().parents[1] / n for n in ("continuous_chunk.py", "capture_continuous_chunk.py"))
    pins = fingerprints(scripts)

    def motion(arm, trajectory):
        if not arm.parking_engaged:
            return old_execute(arm, trajectory)
        if arm.policy is not None or arm.report.get("physical_can") is not False or plant is None:
            raise RuntimeError("Only the stopped simulation demonstrator may be retimed")
        arm.wait_observation()
        names = list(trajectory.joint_names)
        if len(names) != 6 or set(names) != set(engine.JOINTS):
            raise ValueError("The selected MoveIt path does not match the six mounted Lite6 joints")
        by_name = [names.index(joint) for joint in engine.JOINTS]
        label = getattr(arm, "retimed_action_scope", "OTHER")
        fine = label in ("ADVANCE", "LEFT", "RIGHT")
        samples, delays, duration, witness = retime(
            trajectory, resample, lambda q: plant.pose(q[by_name]),
            speed=APPROACH_M_S if fine else TRANSIT_M_S, rotation_rate=APPROACH_RAD_S if fine else TRANSIT_RAD_S)
        started, now = time.monotonic(), arm.get_clock().now().nanoseconds/1.e9
        arm.event("continuous_teacher_rate_check", planned_action=label, **witness)
        arm.event("motion_execution_started", trajectory_duration_sim_sec=float(duration))
        arm.send_samples(names, samples, delays)
        arm.wait_joint_goal(dict(zip(names, samples[-1], strict=True)), duration+.15)
        arm.event("motion_execution_completed", wall_duration_sec=time.monotonic()-started,
                  sim_duration_sec=arm.get_clock().now().nanoseconds/1.e9-now)

    def close(arm, model):
        if getattr(arm, "retimed_action_scope", None) != "CLOSE":
            return old_close(arm, model)
        arm.retimed_contact_model = model
        arm.retimed_contact_frames = {}
        arm.retimed_contact_interruptions = 0
        try:
            stamp = old_close(arm, model)
            witness_dwell(arm, model, stamp, plant, output)
            return stamp
        finally:
            arm.retimed_contact_model = None

    def contact(arm, side, message):
        old_contact(arm, side, message)
        model = getattr(arm, "retimed_contact_model", None)
        if model is not None:
            stamp = arm.get_clock().now().nanoseconds/1.e9
            pairs = [(s.collision1_name, s.collision2_name) for s in message.states]
            arm.retimed_contact_frames[side] = stamp, pairs
            if not any(is_stem_pad_pair(model, side, state) for state in pairs):
                arm.retimed_contact_interruptions += 1

    def step(pick, action):
        pick.arm.retimed_action_scope = action.name
        try:
            return old_step(pick, action)
        finally:
            pick.arm.retimed_action_scope = None

    def drive_and_record(engine, mission, *args, **kwargs):
        nonlocal plant
        plant = MountedArm(ET.parse(output / "scene/vehicle.urdf").getroot())
        with observe_dense(output):
            return drive(engine, mission, *args, **kwargs)

    def save_protocol(path, document):
        if path == output / "capture_protocol.json":
            document = document | dict(inputs=document["inputs"] | pins, continuous_teacher=dict(
                schema=SCHEMA, fine_m_s=APPROACH_M_S, fine_rad_s=APPROACH_RAD_S, transit_m_s=TRANSIT_M_S,
                transit_rad_s=TRANSIT_RAD_S, dwell_s=HOLD_S, max_dwell_drift_m=HOLD_DRIFT_M,
                detachable_plant="legacy simulator fixture transfer after contact; not a physical stem-force label"))
        elif path == output / "verified_collection.json" and document["captures"]:
            holds = output / "retimed_dwell.jsonl"
            sites = {row["site"] for row in document["captures"]}
            with holds.open() as stream:
                done = {json.loads(row)["site"] for row in stream}
            if not sites.issubset(done):
                raise RuntimeError("A retimed pick lacks its independent stable closure witness")
            evidence = [holds]
            for site in sorted(sites):
                station = output / "continuous" / site
                meta, raw = station / "recording.json", station / "samples.jsonl"
                status = json.loads(meta.read_text())
                if not status["terminal_hold_observed"] or status["camera_samples"] <= 0:
                    raise RuntimeError("No complete continuous stream for the retimed pick")
                evidence.extend((meta, raw))
            document = document | dict(inputs=document["inputs"] | fingerprints(evidence),
                                       continuous_teacher_witness=str(holds))
        return original_save(path, document)

    with (patch.object(engine.TaskHarvester, "execute", motion), patch.object(engine.TaskHarvester, "close_on_stem", close),
          patch.object(engine.TaskHarvester, "contact", contact), patch.object(engine.WholePick, "execute", step),
          patch.object(collect, "collect_route", drive_and_record),
          patch.object(collect, "save", save_protocol)):
        empty_tray.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "wood", "output", "fixed-plugin", "brake-plugin"):
        p.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    run(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
