"""Test the rolling-wheel friction frame on signed development ingresses."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_four_wheel_brake as brake
from . import orchard_mobile_scout as mobile
from . import orchard_physical_outcome_cross as runner
from . import orchard_station_qualification as station
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_confirmation_dynamics import passive_window, records, wheel_evidence
from .orchard_mobile_scout_evidence import command_receipts
from .stem_axis_mobile_result import chassis
from .terrain_replay import WHEELS


SCHEMA = "axle-aligned-wheel-friction-v93"
MODES = ("legacy", "axle")
PROBES = ("rolling_slope", "stable_control")
MONITOR_S = 5.5


def channels(world):
    model = world.find("world/model[@name='hil_ackermann']")
    if model is None:
        raise ValueError("Unexpected private vehicle")
    for name in WHEELS:
        wheel = model.find(f"link[@name='{name}']")
        collision = wheel.find("collision[@name='wheel_collision']")
        pose = collision.find("pose")
        joint, = (j for j in model.findall("joint") if j.findtext("child") == name)
        axis = joint.find("axis/xyz")
        if (not joint.get("type") == "revolute" or axis is None or axis.attrib or pose.attrib or
                collision.find("geometry/cylinder") is None):
            raise ValueError("Require the original coaxial revolute wheel cylinder")
        orient = Rotation.from_euler("xyz", list(map(float, pose.text.split()[3:])))
        hinge = np.array(list(map(float, axis.text.split())))
        if not np.isclose(np.linalg.norm(hinge), 1., atol=1e-9):
            raise ValueError("The registered axle must be a unit direction in the wheel frame")
        local = orient.inv().apply(hinge)
        if not np.allclose(abs(local), [0., 0., 1.], atol=1e-9):
            raise ValueError("The SDF wheel cylinder does not share the hinge axle")
        yield name, collision.find("surface/friction/ode")


def parameters(world):
    return {name: {k: ode.findtext(k) for k in ("fdir1", "mu", "mu2", "slip1", "slip2")}
            for name, ode in channels(world)}


def change(world, mode):
    if mode not in MODES:
        raise ValueError("Unknown registered contact-frame condition")
    before = parameters(world)
    for _, ode in channels(world):
        if (ode.findtext("fdir1") != "1 0 0" or
                [float(ode.findtext(k)) for k in ("mu", "mu2")] != [1.8, 1.5] or
                any(float(ode.findtext(k, "0")) != 0. for k in ("slip1", "slip2"))):
            raise ValueError("Do not overwrite a different tire/contact configuration")
        if mode == "axle":
            # The cylinder's local z remains parallel to the hinge while it rolls.
            ode.find("fdir1").text = "0 0 1"
            first, second = ode.find("mu"), ode.find("mu2")
            first.text, second.text = second.text, first.text
    return dict(before=before, after=parameters(world), mode=mode,
                scope="preserve the lateral/longitudinal coefficient pair; no increase in either coefficient")


def modify(scene, mode):
    world = scene / "world.sdf"
    manifest = scene / "rdk/mission.json"
    if (world.is_symlink() or manifest.is_symlink() or
            any(read(manifest)[k] for k in ("hpm6750_enabled", "can_required_for_motion"))):
        raise ValueError("Only edit a generated software-only copy")
    tree = ET.parse(world)
    result = change(tree, mode)
    if mode == "axle":
        tree.write(world, encoding="utf-8")
    save(scene / "wheel_friction_frame.json", result)


def schedule():
    for repeat in range(1, 3):
        for index, label in enumerate(PROBES):
            for mode in MODES[::(-1 if (index + repeat) % 2 == 0 else 1)]:
                yield label, repeat, mode


def freeze(rough, control, holdout, root):
    cases, proof = {}, read(holdout)
    reserved = {p["tree"] for p in proof["parks"].values()}
    signed = fingerprints([rough, control, holdout, Path(__file__)])
    for label, path in zip(PROBES, (rough, control), strict=True):
        cfg = read(path)
        native_path = Path(cfg["stationary"])
        native = read(native_path)
        if (cfg["schema"] != mobile.SCHEMA or native["job"]["tree"] in reserved or
                not {"ingress", "egress"} <= set(cfg["paths"])):
            raise ValueError("Only already registered development paths are eligible")
        plug = cfg.get("wheel_plugin") or cfg["wheel_brake_study"]["plugin"]
        locked = cfg["inputs"] | native["inputs"] | fingerprints([path, native_path, Path(plug)])
        cases[label] = cfg, native, plug, locked
        signed |= locked
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    assignments, files = [], []
    for label, repeat, mode in schedule():
        cfg, native, plug, inputs = cases[label]
        ident = f"{label}_{repeat}_{mode}"
        case = root / ident
        case.mkdir()
        source, target = case / "native.json", case / "protocol.json"
        save(source, native | dict(inputs=inputs, physical_profiles={"natural": {"twig": False}}))
        r = dict(id=ident, park_id=label, repeat=repeat, mode=mode, tree=native["job"]["tree"])
        save(target, cfg | dict(inputs=inputs | fingerprints([source, Path(__file__)]),
            stationary=str(source), profiles=["natural"], frame_probe=SCHEMA, assignment=r,
            wheel_plugin=plug))
        assignments.append(r)
        files.extend((source, target))
    save(root / "roster.json", dict(schema=SCHEMA, inputs=signed | fingerprints(files), cases=assignments,
          scope="Paired development-only stop repeat; two actual sites, two conditions, two starts per "
                "condition and site. No arm command, fixed parking joint, checkpoint or holdout tuning."))


def drive_only(self):
    from .mobile_trial import activate_navigation

    arm = self.harvester
    route = self.manifest["mobile_research"]
    brake.witness_ready(self, True)
    activate_navigation(self.navigator, self.event)
    self.navigator.wait_ready(timeout=75.)
    origin = arm.wait_observation()["base_in_world"]
    if not np.isfinite(origin).all() or math.dist(origin[:2], route["start"][:2]) > .12:
        raise RuntimeError("Unexpected simulator start")
    self.report.update(executed=True, status="wheel_frame_ingress", initial_observed_base=origin, harvested=[])
    arm.transit_hold(True)
    try:
        pose = self.arrived("mobile_to_pickup", route["park"], origin)
        self.report.update(status="wheel_frame_observed", parked_observed_base=pose)
    finally:
        # Record settling even if the unchanged arrival check has just vetoed it.
        # No extra command, joint restraint or later measurement can rescue a veto.
        command = unique(self.report["events"], "registered_arc_brake", phase="mobile_to_pickup")
        if command:
            self.bridge.permit(False)
            _, ns = self.bridge.sample()
            remaining = command["source_stamp_sec"] + MONITOR_S + .12 - ns/1e9
            if 0. < remaining <= MONITOR_S + .12:
                self.wait_sim(remaining)


def worker(root):
    from . import mobile_trial, orchard_matched_fixture_capture, orchard_native_scout_choice

    runner.measured.isolated()
    cfg = read(root / "protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["frame_probe"] != SCHEMA:
        raise ValueError("Unregistered development-only stop")
    initial = mobile_trial.prepare_mobile
    assignment = cfg["assignment"]

    def prepare(data, args, scene):
        result = initial(data, args, scene)
        modify(scene, assignment["mode"])
        brake.mount(scene, cfg["wheel_plugin"], brake.FRONT_TORQUE_NM, True)
        return result

    def no_fixture(_, profile):
        if profile != {"twig": False}:
            raise ValueError("No scene modification except the registered wheel fields")

    def deny_arm(*_):
        raise RuntimeError("This protocol cannot move the arm")

    with ExitStack() as stack:
        for obj, name, value in (
            (mobile_trial, "prepare_mobile", prepare), (mobile_trial.MobilePick, "run_mobile", drive_only),
            (mobile, "modelled_spawn", station.initial_height),
            (orchard_matched_fixture_capture, "twig_world", no_fixture),
            (orchard_native_scout_choice, "actor", lambda *_: deny_arm),
        ):
            stack.enter_context(patch.object(obj, name, value))
        mobile.worker(root, "natural", root / "trial")


def measure(case, row):
    p, codes = map(read, (case / "protocol.json", case / "exit.json"))
    if p["assignment"] != row or codes["job"] != row:
        raise ValueError("Treatment order changed")
    scope = p["inputs"] | codes["inputs"] | fingerprints([case / "exit.json", case / "run.log"])
    trial = case / "trial"
    mission = trial / "mission.json"
    result = row | dict(passed=False, ingress=None, evidence=None, error=None)
    if not mission.is_file():
        return result | dict(error=(case / "run.log").read_text().splitlines()[-1]), scope
    data = read(mission)
    frames = read(trial / "scene/wheel_friction_frame.json")
    parsed = parameters(ET.parse(trial / "scene/world.sdf"))
    ref = {n: dict(mu="1.8", mu2="1.5", fdir1="1 0 0") for n in WHEELS}
    verify = (ref if row["mode"] == "legacy" else
              {n: dict(mu="1.5", mu2="1.8", fdir1="0 0 1") for n in WHEELS})
    if (any({k: frames["before"][n][k] for k in d} != d for n, d in ref.items()) or
            any({k: parsed[n][k] for k in d} != d for n, d in verify.items()) or
            parsed != frames["after"] or data["physical_can"] or data["harvested"]):
        raise ValueError("Wrong collision model or an unauthorized physical task")
    h = read(trial / "harvest.json")["events"]
    if any(e["event"] in ("fixed_parking_pose_witness", "task_action_executed", "simulation_parking_constraint")
           for e in h):
        raise ValueError("An arm or chassis lock participated in the stop")
    result["error"] = data.get("error")
    events = data["events"]
    stop = unique(events, "registered_arc_brake", phase="mobile_to_pickup")
    if stop is None:
        return result, scope
    trace = trial / "nav_truth.jsonl"
    result["ingress"] = command_receipts(trace, events)["mobile_to_pickup"]
    t0 = stop["source_stamp_sec"]
    samples = passive_window(records(trace), t0, t0 + MONITOR_S)
    want = data["manifest"]["mobile_research"]["park"]
    if not samples or samples[-1]["sim_time_sec"] < t0 + MONITOR_S - .18:
        return result | dict(no_end_window=True), scope
    end = samples[-1]
    end_stamp = end["sim_time_sec"]
    begin = next(r for r in reversed(samples) if end_stamp - r["sim_time_sec"] >= station.WINDOW_S)
    rest = station.settled(samples, dict(first_s=begin["sim_time_sec"], last_s=end_stamp,
                                        start_pose=begin["pose"], end_pose=end["pose"]))
    xy = math.dist(want[:2], end["pose"][:2])
    attitude = Rotation.from_quat(end["pose"][3:]).as_euler("xyz").tolist()
    delta = math.remainder(attitude[2] - want[2], math.tau)
    t0yaw = math.remainder(stop["yaw"] - want[2], math.tau)
    wheels, extra = wheel_evidence(trial, samples[0]["sim_time_sec"], end_stamp)
    contacts = chassis(trial / "base_contacts.jsonl", data["manifest"]["mobile_research"]["contact_topics"])
    result |= dict(passed=bool(codes["code"] == 0 and rest and rest["passed"] and
                 xy <= .06 and abs(delta) <= .10 and max(map(abs, attitude[:2])) <= .15 and
                 contacts["instrumented"] and not contacts["unexpected"]),
             evidence=dict(heading_error_rad=delta, drift_from_brake_yaw_rad=math.remainder(delta-t0yaw, math.tau),
                 position_error_m=xy, rest=rest, wheels=wheels, contacts=contacts,
                 curve=[(r["sim_time_sec"]-t0, math.remainder(mobile.xy_yaw(r["pose"])[2]-want[2], math.tau))
                        for r in samples]))
    return result, scope | extra


def audit(root):
    lock = root / "roster.json"
    roster = read(lock)
    if roster["schema"] != SCHEMA:
        raise ValueError("Wrong development roster")
    inputs = roster["inputs"] | fingerprints([lock, Path(__file__)])
    rows = []
    for r in roster["cases"]:
        out, more = measure(root / r["id"], r)
        inputs |= more
        rows.append(out)
    same = {}
    for label in PROBES:
        same[label] = {mode: dict(Counter("passed" if r["passed"] else "veto" for r in rows
                                          if (r["park_id"], r["mode"]) == (label, mode))) for mode in MODES}
    require_hashes(inputs)
    save(root / "verified_brake_frame.json", dict(schema=SCHEMA, inputs=inputs, rows=rows, counts=same,
        scope="Original arrival plus an identical final 1 s free rest and full pose check. "
              "No post-brake motion was commanded. Small development-only study."))
    print(json.dumps(dict(counts=same, stops=[dict(id=r["id"], status=r["passed"], error=r["error"],
               heading=(r["evidence"] or {}).get("heading_error_rad"),
               rest=(r["evidence"] or {}).get("rest")) for r in rows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "rough", "control", "holdout"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=key == "root")
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.rough, args.control, args.holdout, args.root)
    elif args.command == "record":
        with patch.object(runner, "__spec__", __spec__):
            runner.record(args.root, 8)
    elif args.command == "worker":
        worker(args.root)
    else:
        audit(args.root)
