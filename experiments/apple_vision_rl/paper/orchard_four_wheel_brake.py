"""Compare stopped chassis dynamics on a frozen, private Gazebo ingress."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_mobile_slope_brake as descent
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .terminal_stop import ANGULAR_STOP_RADPS, LINEAR_STOP_MPS


SCHEMA = "private-ode-front-wheel-brake-v84"
FRONT_TORQUE_NM = 40.
TRACE = "brake_joints.jsonl"
ORDER = (("rear_a", "aimed_plus", False), ("four_a", "aimed_plus", True),
         ("four_b", "aimed_minus", True), ("rear_b", "aimed_minus", False))


def freeze(old, plugin, root, control=None):
    protocol = old / "protocol.json"
    cfg = read(protocol)
    if cfg.get("brake_refinement") != descent.REVISION or cfg.get("wheel_brake_study"):
        raise ValueError("Use the original signed, measured V83 brake protocol")
    require_hashes(cfg["inputs"])
    prior = old / "brake_evidence.json"
    previous = read(prior)
    require_hashes(previous["inputs"])
    if (plugin.name != "libapple_research_wheel_brake.so" or not plugin.is_file() or
            set(cfg["profiles"]) != {profile for _, profile, _ in ORDER}):
        raise ValueError("Expected built private brake plugin and both registered conditions")
    mode, evidence = "drive_only", []
    trial_order = ORDER
    if control is not None:
        result = read(control)
        require_hashes(result["inputs"])
        if (result["schema"] != SCHEMA or result["old_protocol_sha256"] != file_hash(protocol) or
                result["plugin_sha256"] != file_hash(plugin) or not result["four_wheel_admitted"]):
            raise ValueError("Full missions require verified stops on this exact route and same plugin")
        mode, evidence = "native_full", [control]
        trial_order = tuple((profile, profile, True) for profile in cfg["profiles"])
    source = Path(__file__).with_name("sim_wheel_brake")
    signed = cfg["inputs"] | fingerprints([protocol, prior, plugin, Path(__file__),
                                           source / "wheel_brake.cpp", source / "CMakeLists.txt", *evidence])
    root.mkdir(parents=True, exist_ok=False)
    study = dict(schema=SCHEMA, mode=mode, plugin=str(plugin), torque_nm=FRONT_TORQUE_NM,
                 old_protocol_sha256=file_hash(protocol), trial_order=trial_order,
                 control=str(control) if control else None,
                 scope="Same private measured ingress and limits; add two front wheel brakes only after a drive-to-zero command")
    save(root / "protocol.json", cfg | dict(wheel_brake_study=study, inputs=signed))


def mount(scene, plugin, torque, enabled):
    path = scene / "world.sdf"
    if path.is_symlink() or not path.is_file() or (scene.parent / TRACE).exists():
        raise ValueError("Only a new private generated Gazebo world is eligible")
    doc = ET.parse(path)
    world = doc.find("world")
    if world is None or world.find("model[@name='hil_ackermann']") is None:
        raise ValueError("Missing registered research chassis")
    node = ET.SubElement(world, "plugin", name="apple_research_wheel_brake", filename=plugin)
    settings = {"enabled": str(enabled).lower(), "front_torque_nm": str(torque),
                "trace_file": str(scene.parent / TRACE), "command_topic": "/apple_rl/base/cmd_vel"}
    for key, value in settings.items():
        ET.SubElement(node, key).text = value
    doc.write(path, encoding="utf-8")


def witness_ready(self, enabled):
    for _ in range(3):
        self.wait_sim(.25)
        trace = self.output / TRACE
        if trace.is_file():
            with trace.open() as stream:
                first = stream.readline()
            if first.endswith("\n"):
                row = json.loads(first)
                if (row["enabled"] is not enabled or row["front_brake"] or row["drive_seen"] or
                        not row["motor_ok"] or row["fmax_nm"][:2] != [0., 0.]):
                    raise RuntimeError("Initial front brake state differs from the frozen trial")
                return
    raise RuntimeError("No live wheel brake instrumentation; driving not authorized")


def drive_only(self):
    from .mobile_trial import activate_navigation

    arm = self.harvester
    mobile = self.manifest["mobile_research"]
    activate_navigation(self.navigator, self.event)
    self.navigator.wait_ready(timeout=75.)
    origin = arm.wait_observation()["base_in_world"]
    if not all(map(math.isfinite, origin)) or math.dist(origin[:2], mobile["start"][:2]) > .12:
        raise RuntimeError("Unexpected simulator start state")
    self.report.update(executed=True, status="brake_probe_driving", initial_observed_base=origin)
    arm.transit_hold(True)
    parked = self.arrived("mobile_to_pickup", mobile["park"], origin)
    sample = arm.wait_observation()
    linear, yaw = sample["base_speed"], sample["base_yaw_rate"]
    self.event("brake_settled_before_fixture", vx_mps=linear, yaw_radps=yaw, pose=parked)
    if not (abs(linear) <= LINEAR_STOP_MPS and abs(yaw) <= ANGULAR_STOP_RADPS):
        raise RuntimeError("Measured stop did not satisfy the original speed limits")
    arm.parking_fixture(True)
    try:
        self.wait_sim(1.)
        sample = arm.wait_observation()
        linear, yaw = sample["base_speed"], sample["base_yaw_rate"]
        self.event("brake_fixed_settling", vx_mps=linear, yaw_radps=yaw, pose=sample["base_in_world"])
        if not (abs(linear) <= LINEAR_STOP_MPS and abs(yaw) <= ANGULAR_STOP_RADPS):
            raise RuntimeError("The fixed parking constraint did not settle")
    finally:
        arm.parking_fixture(False)
    self.report.update(status="brake_probe_succeeded", parked_observed_base=parked)


def worker(root, name, out):
    from . import mobile_trial

    cfg = read(root / "protocol.json")
    require_hashes(cfg["inputs"])
    study = cfg["wheel_brake_study"]
    choices = {run: (profile, enabled) for run, profile, enabled in study["trial_order"]}
    if study["schema"] != SCHEMA or name not in choices or out != (root / name):
        raise ValueError("Run only a frozen, isolated brake trial")
    profile, enabled = choices[name]
    original_prepare = mobile_trial.prepare_mobile
    original_run = mobile_trial.MobilePick.run_mobile

    def prepare(data, args, scene):
        result = original_prepare(data, args, scene)
        mount(scene, study["plugin"], study["torque_nm"], enabled)
        return result

    def run(self):
        self.report["wheel_brake_study"] = dict(run=name, profile=profile, enabled=enabled, mode=study["mode"],
                                               protocol_sha256=file_hash(root / "protocol.json"))
        witness_ready(self, enabled)
        if study["mode"] == "drive_only":
            drive_only(self)
        elif study["mode"] == "native_full":
            original_run(self)
        else:
            raise ValueError("Unknown wheel-brake experiment mode")

    with ExitStack() as scope:
        scope.enter_context(patch.object(mobile_trial, "prepare_mobile", prepare))
        scope.enter_context(patch.object(mobile_trial.MobilePick, "run_mobile", run))
        descent.worker(root, profile, out)


def record(root):
    cfg = read(root / "protocol.json")
    require_hashes(cfg["inputs"])
    for name, profile, enabled in cfg["wheel_brake_study"]["trial_order"]:
        out = root / name
        if out.with_suffix(".json").is_file():
            continue
        args = [sys.executable, "-m", __spec__.name, "worker", "--root", str(root), "--run", name]
        log_path = out.with_suffix(".log")
        with log_path.open("x") as log:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=False,
                                    env=dict(os.environ, ROS_LOG_DIR=str(root / "ros")))
        files = [path for path in out.rglob("*") if path.is_file() and
                 path.suffix in (".json", ".jsonl", ".npz", ".sdf", ".mp4")]
        save(out.with_suffix(".json"), dict(run=name, profile=profile, enabled=enabled, process_exit=result.returncode,
                                           argv=args, inputs=fingerprints([*files, log_path])))
        print(json.dumps(dict(run=name, process_exit=result.returncode)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "record", "worker"))
    for key in ("root", "old", "plugin", "control"):
        parser.add_argument("--" + key, type=lambda value: Path(value).resolve(), required=key == "root")
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.old, args.plugin, args.root, args.control)
    elif args.command == "record":
        record(args.root)
    else:
        worker(args.root, args.run, args.root / args.run)
