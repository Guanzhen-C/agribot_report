"""Evaluate a slow gripper hold from the Gazebo sensor headers, not /clock receipt time."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from ..capture_continuous_chunk import stamp_ns
from ..parked_scene import MountedArm
from . import full_orchard_collect as collect, full_orchard_retimed_capture as retimed
from .approach_capture import fingerprints


NS = 1_000_000_000
RAW_NAME = "retimed_close_sensor_headers.jsonl"


class SourceFrames:
    def __init__(self, model):
        self.model = model
        self.pads = {1: [], 2: []}
        self.joints = []
        self.rejected_stamps = 0

    def add(self, rows, stamp, *values):
        if stamp <= 0 or (rows and stamp <= rows[-1][0]):
            self.rejected_stamps += 1
        else:
            rows.append((stamp, *values))

    def ready_joints(self, after):
        if not all(self.pads.values()):
            return []
        watermark = min(rows[-1][0] for rows in self.pads.values())
        return [r for r in self.joints if after < r[0] <= watermark]

    def bracket(self, after, at, began):
        found, interrupted = [], False
        for side, frames in self.pads.items():
            eligible = [(stamp, next((p for p in pairs if retimed.is_stem_pad_pair(self.model, side, p)), None))
                        for stamp, pairs in frames if began <= stamp <= at]
            if not eligible:
                return None, interrupted
            interrupted |= any(stamp > after and pair is None for stamp, pair in eligible)
            stamp, pair = eligible[-1]
            if pair is None or at-stamp > round(retimed.HOLD_CONTACT_AGE_S*NS):
                return None, interrupted
            found.append((stamp, pair))
        return found, interrupted


def witness(arm, model, began, plant, output):
    import rclpy

    frames = arm.retimed_source_frames
    begin_ns = round(began*NS)
    inspected, used = begin_ns-1, begin_ns-round(retimed.HOLD_STEP_S*NS)
    hold, counters, interrupts = retimed.JawHold(), dict(joints_checked=0, no_bilateral=0, drift_or_gap=0), 0
    start = time.monotonic()
    try:
        while time.monotonic()-start <= 6.:
            rclpy.spin_once(arm, timeout_sec=.03)
            if time.monotonic()-arm.joint_receipt > .25:
                hold.reset()
                continue
            for stamp, received, joints in frames.ready_joints(inspected):
                inspected = stamp
                if stamp-used < round(retimed.HOLD_STEP_S*NS):
                    continue
                pads, interrupted = frames.bracket(used, stamp, begin_ns)
                used = stamp
                if interrupted:
                    interrupts += 1
                    hold.reset()
                counters["joints_checked"] += 1
                if pads is None:
                    counters["no_bilateral"] += 1
                    hold.reset()
                    continue
                wrist, orientation = plant.pose(joints[:6])
                complete = hold.add(stamp/NS, received, wrist, orientation, sum(joints[6:]), True)
                if not hold.rows:
                    counters["drift_or_gap"] += 1
                    continue
                hold.rows[-1].update(measured_tcp_m=wrist.tolist(), measured_tcp_xyzw=orientation.as_quat().tolist(),
                    pad_pairs=[(t/NS, pair) for t,pair in pads], contact_interruptions=interrupts, joint_header_ns=stamp)
                if complete:
                    dwell = dict(model=model, site=arm.task_manifest["paper_target_site"], min_duration_s=retimed.HOLD_S,
                                 rows=hold.rows, max_tcp_drift_m=max(r["translation_m"] for r in hold.rows))
                    with (output/"retimed_dwell.jsonl").open("a") as stream:
                        stream.write(json.dumps(dwell, allow_nan=False)+"\n")
                    arm.event("continuous_bilateral_dwell", model=model, confirmed_samples=len(hold.rows),
                              duration_s=(stamp-hold.rows[0]["joint_header_ns"])/NS,
                              max_tcp_drift_m=dwell["max_tcp_drift_m"], clock="sensor_headers")
                    return
        raise RuntimeError("No stable bilateral hold in the source-stamped gripper feedback")
    finally:
        with (output/RAW_NAME).open("a") as stream:
            stream.write(json.dumps(dict(model=model, site=arm.task_manifest["paper_target_site"], began_ns=begin_ns,
                counters=counters, rejected_stamps=frames.rejected_stamps, pads=frames.pads,
                joints=frames.joints), allow_nan=False)+"\n")
        arm.retimed_source_frames = None


def capture(plan, wood, output, fixed_plugin, brake_plugin):
    import full_local as engine

    arm_class = engine.TaskHarvester
    base_close, base_contact, base_joints = arm_class.close_on_stem, arm_class.contact, arm_class.receive_joints
    base_save = collect.save

    def close(arm, model):
        if getattr(arm, "retimed_action_scope", None) == "CLOSE":
            arm.retimed_source_frames = SourceFrames(model)
        try:
            return base_close(arm, model)
        except Exception:
            arm.retimed_source_frames = None
            raise

    def contact(arm, side, message):
        base_contact(arm, side, message)
        if (data := getattr(arm, "retimed_source_frames", None)) is not None:
            data.add(data.pads[side], stamp_ns(message), [(s.collision1_name, s.collision2_name) for s in message.states])

    def joints(arm, message):
        base_joints(arm, message)
        if (data := getattr(arm, "retimed_source_frames", None)) is None:
            return
        ordered = dict(zip(message.name, message.position))
        if all(n in ordered for n in engine.JOINTS+engine.FINGERS):
            q = [ordered[n] for n in engine.JOINTS+engine.FINGERS]
            if np.isfinite(q).all():
                data.add(data.joints, stamp_ns(message), arm.joint_receipt, q)

    def save(path, doc):
        if path == output/"capture_protocol.json":
            doc = doc | dict(retimed_contact_clock="simulation source field header.stamp",
                            inputs=doc["inputs"] | fingerprints([Path(__file__)]))
        if path == output/"verified_collection.json" and doc["captures"]:
            doc = doc | dict(inputs=doc["inputs"] | fingerprints([output/RAW_NAME]))
        return base_save(path, doc)

    with (patch.object(arm_class, "close_on_stem", close), patch.object(arm_class, "contact", contact),
          patch.object(arm_class, "receive_joints", joints), patch.object(retimed, "witness_dwell", witness),
          patch.object(collect, "save", save)):
        retimed.run(plan, wood, output, fixed_plugin, brake_plugin)


def verify_source_holds(folder, sites):
    def by_site(name):
        with (folder/name).open() as stream:
            rows = [json.loads(line) for line in stream]
        result = {r["site"]:r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate raw closure evidence at an original stop")
        return result

    raw, holds = by_site(RAW_NAME), by_site("retimed_dwell.jsonl")
    plant = MountedArm(ET.parse(folder/"scene/vehicle.urdf").getroot())
    for site in sites:
        closed, stream = holds[site], raw[site]
        if closed["model"] != stream["model"]:
            raise ValueError("Raw sensor tape and closure witness identify different fruits")
        frames = SourceFrames(stream["model"])
        for side, rows in stream["pads"].items():
            for row in rows:
                frames.add(frames.pads[int(side)], *row)
        for row in stream["joints"]:
            frames.add(frames.joints, *row)
        if frames.rejected_stamps or not all(frames.pads.values()):
            raise ValueError("The raw sensor tape has unordered frames or a missing finger stream")
        joints = {t:(receipt, q) for t, receipt, q in frames.ready_joints(stream["began_ns"]-1)}
        previous = closed["rows"][0]["joint_header_ns"]
        for row in closed["rows"]:
            stamp = row["joint_header_ns"]
            receipt, q = joints[stamp]
            pair, interrupted = frames.bracket(previous, stamp, stream["began_ns"])
            if (interrupted or pair is None or row["pad_pairs"] != [[t/NS, c] for t, c in pair]
                    or row["sim_s"] != stamp/NS or row["joint_receipt"] != receipt):
                raise ValueError("A stable hold sample does not match the causal original sensor frames")
            xyz, rotation = plant.pose(q[:6])
            if (not np.allclose(row["measured_tcp_m"], xyz, rtol=0., atol=1.e-9)
                    or not np.allclose(row["measured_tcp_xyzw"], rotation.as_quat(), rtol=0., atol=1.e-9)
                    or abs(row["measured_gap_m"]-sum(q[6:])) > 1.e-9):
                raise ValueError("Raw joint feedback disagrees with the logged TCP or jaw gap")
            previous = stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    path = lambda v: Path(v).resolve()
    source.add_argument("--plan", type=path)
    source.add_argument("--frontier", type=path)
    for name in ("wood", "output", "fixed-plugin", "brake-plugin"):
        parser.add_argument("--"+name, type=path, required=True)
    for name in ("snapshot", "coverage", "fixed"):
        parser.add_argument("--"+name, type=path)
    args = parser.parse_args()
    if args.plan is not None:
        capture(args.plan, args.wood, args.output, args.fixed_plugin, args.brake_plugin)
    else:
        from . import full_orchard_retimed_campaign as campaign

        if not all((args.snapshot, args.coverage, args.fixed)):
            parser.error("The campaign requires --snapshot, --coverage and --fixed")
        original, audit = campaign.isolated_command, campaign.dense_witness

        def launch(module, domain, options):
            if module != "full_orchard_retimed_capture" or domain != 94:
                raise RuntimeError("Use only the private slow-collection experiment")
            return original("full_orchard_retimed_header_capture", domain, options)

        def audit_headers(folder, proof):
            accepted = audit(folder, proof)
            if accepted:
                verify_source_holds(folder, accepted)
            return accepted

        with (patch.object(campaign, "isolated_command", launch), patch.object(campaign, "dense_witness", audit_headers)):
            campaign.run(args)


if __name__ == "__main__":
    main()
