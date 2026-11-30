"""Test force-gated detachment in Gazebo using the original Lite6 soft pads and stem."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import xml.etree.ElementTree as ET


CASES = ("single", "still", "push_up", "pull")
ROOT = Path(__file__).resolve().parents[3]


def element(parent, tag, text=None, **attributes):
    child = ET.SubElement(parent, tag, attributes)
    child.text = text
    return child


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(original, path, case, physics, driver, grip_stiffness):
    input_world = ET.parse(original / "world.sdf").getroot()
    fruit = copy.deepcopy(input_world.find("world/model[@name='harvest_apple_1']"))
    input_robot = ET.parse(original / "vehicle.sdf").getroot().find("model")
    doc = ET.Element("sdf", version="1.7")
    world = element(doc, "world", name="original_stem_bench")
    element(world, "gravity", "0 0 -9.81")
    profile = element(world, "physics", type="ode", name="stem_break_ode")
    element(profile, "max_step_size", "0.001")
    element(profile, "real_time_update_rate", "1000")
    ode = element(profile, "ode")
    element(element(ode, "solver"), "iters", "100")

    tree = element(world, "model", name="orchard_geometry")
    element(tree, "static", "true")
    element(tree, "link", name="orchard_world_link")
    fruit.find("pose").text = "0 0 1 0 0 0"
    world.append(fruit)

    floor = element(world, "model", name="bench_landing_surface")
    element(floor, "static", "true")
    element(floor, "pose", "0 0 .50 0 0 0")
    ground = element(element(floor, "link", name="receiver"), "collision", name="receiver")
    element(element(element(ground, "geometry"), "box"), "size", ".6 .6 .01")

    rig = element(world, "model", name="hil_ackermann")
    shell = element(rig, "link", name="manipulator_gripper_shell")
    element(shell, "pose", "0 0 .9452 0 0 0")
    element(shell, "gravity", "false")
    for index, pos in [(1, ".016"), (2, "-.016")]:
        name = f"manipulator_finger{index}"
        pad = element(rig, "link", name=name)
        element(pad, "pose", f"0 {pos} .9995 0 0 0")
        element(pad, "gravity", "false")
        original_pad = input_robot.find(f"link[@name='{name}']")
        pad.append(copy.deepcopy(original_pad.find("inertial")))
        pad.append(copy.deepcopy(original_pad.find("collision[@name='stem_soft_pad_collision']")))

    plug = element(world, "plugin", name="research_breakable_stem", filename=str(physics))
    element(plug, "fruit_model", "harvest_apple_1")
    element(plug, "trace", str(path.parent / "stem_trace.jsonl"))
    element(plug, "grip_stiffness_n_m", str(grip_stiffness))
    bench = element(world, "plugin", name="research_bench_motion", filename=str(driver))
    element(bench, "case", case)
    element(bench, "trace", str(path.parent / "bench_trace.jsonl"))
    ET.indent(doc)
    ET.ElementTree(doc).write(path, encoding="utf-8")


def read_events(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def audit(case, stem, movement):
    criteria = [r for r in stem if r.get("event") == "criteria"]
    assert len(criteria) == 1 and sum(r.get("event") == "anchored" for r in stem) == 1
    gate = criteria[0]
    contact = [r for r in stem if r.get("event") == "contact"]
    pops = [r for r in stem if r.get("event") == "break"]
    both = [r for r in contact if r["left"] and r["right"]]
    grip = [r for r in stem if r.get("event") == "established_grip"]
    opened = [r for r in stem if r.get("event") == "opened_grip"]
    fixture_motion = max(math.hypot(r["x_command_m"], r["z_command_m"]) for r in movement)
    xyz = movement[0]["fruit_xyz_m"]
    final = movement[-1]["fruit_xyz_m"]
    pre_open_z = [r["fruit_xyz_m"][2] for r in movement if .85 < r["sim_s"] < 1.04]
    passed = bool(movement[-1]["sim_s"] >= 1.8 and len(contact) >= 6 and pre_open_z)
    if case == "pull":
        passed &= bool(len(both) >= 6 and len(pops) == 1 and fixture_motion >= .0089 and final[2] < xyz[2] - .25)
        if len(pops) == 1:
            row = pops[0]
            passed &= bool(row["left"] and row["right"] and row["sim_s"] > .58
                           and row["loaded_s"] >= gate["load_dwell_s"]
                           and (row["force_n"] >= gate["force_n"] or row["torque_nm"] >= gate["torque_nm"])
                           and (row["pull_m"] >= gate["pull_m"] or row["bend_m"] >= gate["bend_m"]
                                or row["twist_rad"] >= gate["twist_rad"]))
            if gate["grip_stiffness_n_m"] > 0.:
                passed &= bool(len(grip) >= 1 and len(opened) == 1 and min(pre_open_z, default=0.) >= .985
                               and grip[0]["sim_s"] < row["sim_s"] < 1.05 <= opened[0]["sim_s"]
                               and opened[0]["stem_broken"] is True)
    else:
        passed &= not pops and math.dist(xyz, final) <= .002
        if case == "single":
            passed &= not both and not grip and any(r["left"] and not r["right"] for r in contact) and fixture_motion >= .0089
        elif case == "still":
            passed &= len(both) >= 6 and fixture_motion <= 1.e-5
        else:
            passed &= len(both) >= 6 and fixture_motion >= .0089 and any(r["pull_m"] < -.005 for r in both)
    return dict(pass_=passed, contacts=len(contact), bilateral=len(both), breaks=pops, grips=grip, opened=opened,
                final_fruit_xyz_m=final,
                pre_open_fruit_z_min_m=min(pre_open_z, default=None), fixture_motion_m=fixture_motion,
                peak_force_n=max((r["force_n"] for r in contact), default=None),
                peak_torque_nm=max((r["torque_nm"] for r in contact), default=None))


def simulate(path, env):
    folder = path.parent
    state = folder / "bench_trace.jsonl"
    with (folder / "gzserver.log").open("x") as log:
        proc = subprocess.Popen(["/usr/bin/gzserver", "--iters", "1950", "--seed", "226", str(path)],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        reached = False
        try:
            deadline = time.monotonic() + 18.
            while time.monotonic() < deadline:
                if state.is_file():
                    lines = state.read_text().splitlines()
                    try:
                        reached = bool(lines and json.loads(lines[-1])["sim_s"] >= 1.90)
                    except json.JSONDecodeError:
                        pass
                    if reached:
                        break
                if proc.poll() is not None:
                    break
                time.sleep(.05)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if not reached:
            raise RuntimeError(f"No completed Gazebo physics trace; see {folder/'gzserver.log'}")


def run(original, build, output, grip_stiffness):
    physics = build / "libapple_research_stem_break.so"
    driver = build / "libapple_research_stem_bench.so"
    if not physics.is_file() or not driver.is_file():
        raise ValueError("Compile the research-only ODE plugins first")
    output.mkdir(parents=True, exist_ok=False)
    inputs = [original / name for name in ("world.sdf", "vehicle.sdf")]+[physics, driver, Path(__file__)]
    pins = {str(path.resolve()): file_hash(path) for path in inputs}
    results = {}
    for case in CASES:
        folder = output / case
        folder.mkdir()
        path = folder / "world.sdf"
        stage(original, path, case, physics, driver, grip_stiffness)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conn:
            conn.bind(("127.0.0.1", 0))
            port = conn.getsockname()[1]
        env = os.environ.copy()
        env.update(GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}", GAZEBO_IP="127.0.0.1",
                   GAZEBO_MODEL_DATABASE_URI="", GAZEBO_LOG_PATH=str(folder / "gazebo_logs"))
        simulate(path, env)
        results[case] = audit(case, read_events(folder / "stem_trace.jsonl"), read_events(folder / "bench_trace.jsonl"))
        print(json.dumps({case: results[case]}, allow_nan=False), flush=True)
    if any(file_hash(Path(path)) != h for path, h in pins.items()):
        raise RuntimeError("Gazebo assets or research plugin changed during this controlled assay")
    verified = all(r["pass_"] for r in results.values())
    (output / "bench_result.json").write_text(json.dumps(dict(
        all_pass=verified, cases=results, inputs=pins, grip_stiffness_n_m=grip_stiffness,
        scope="Original fruit and Lite6 pad geometry on a disconnected ODE test fixture, not an orchard pickup"),
        ensure_ascii=True, indent=2, allow_nan=False) + "\n")
    if not verified:
        raise RuntimeError("At least one force-gated stem case failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=lambda s: Path(s).resolve(), default=ROOT/".local/hil/runtime/ackermann_apple")
    p.add_argument("--build", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--output", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--grip-stiffness", type=float, default=0.)
    args = p.parse_args()
    if not 0. <= args.grip_stiffness <= 1000.:
        p.error("use a research grip stiffness between 0 and 1000 N/m")
    run(args.source, args.build, args.output, args.grip_stiffness)
