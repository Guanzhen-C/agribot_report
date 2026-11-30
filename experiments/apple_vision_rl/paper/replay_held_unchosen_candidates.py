"""Query unchosen native prefixes against the original held orchard collision scene."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver, check_certificate
from . import continuous_orchard_live as live
from .approach_capture import fingerprints, require_hashes
from .archived_branch_preferences import archive_fruit
from .continuous_sim_finger_roundoff import normalize_feedback
from .joint_stations import read, save
from .limit_guarded_native_vla import reserves


def reconstruct(source, site, target):
    original, case = source/"scene", source/"episodes"/site
    scene = target/"scene"
    (scene/"rdk").mkdir(parents=True, exist_ok=False)
    for name in ("rdk/mission.json", "rdk/arm_moveit.yaml", "vehicle.urdf"):
        shutil.copyfile(original/name, scene/name)
    shutil.copyfile(case/"arm_environment.json", scene/"rdk/arm_environment.json")
    tree = ET.parse(original/"world.sdf")
    trace = tree.find("world/plugin[@name='research_breakable_stem']/trace")
    trace.text = str(target/"archived_stems.jsonl")
    tree.write(scene/"world.sdf", encoding="utf-8")
    return scene, case, original


def replay(coverage, site, target):
    import full_local as engine
    import rclpy
    from moveit_msgs.srv import GetStateValidity

    source = Path(coverage["run"])
    scene, case, original = reconstruct(source, site, target)
    plant = NativeChunk(scene/"vehicle.urdf")
    bounds = live.limits(scene/"vehicle.urdf")
    frozen = case/"route_stop_result.json"
    base = read(frozen)["parked_base_in_world"]
    fruits = archive_fruit(original/"world.sdf")
    inputs = fingerprints([frozen, case/"arm_environment.json", original/"world.sdf", original/"vehicle.urdf",
                           original/"rdk/arm_moveit.yaml", original/"rdk/mission.json"])
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    outputs = []
    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine, stack, scene, target)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk", target)
        stack.callback(arm.destroy_node)

        def refuse(*_args, **_kwargs):
            raise RuntimeError("Read-only collision replay must not publish an arm command")

        arm.send_samples = refuse
        arm.execute = refuse
        current = arm.wait_observation()
        detected = {r["model"]: r for r in current["fruits"]}
        if set(detected) != set(fruits) or any(math.dist(p[:3], detected[k]["socket_in_world"]) > .004
                                               for k, p in fruits.items()):
            raise ValueError("The reconstruction must contain the same original orchard objects")
        arm.environment(current | dict(base_in_world=base, fruits=[
            detected[k] | dict(socket_in_world=p[:3].tolist(),
                orientation_in_world=Rotation.from_euler("xyz", p[3:]).as_quat().tolist()) for k, p in fruits.items()]))

        for row in coverage["batches"]:
            unseen = [x["candidate"] for x in row["better_alternatives"] if x["collision"] == "not_collision_tested"]
            if not unseen:
                continue
            path = Path(row["source"])
            prefix = path.name.removesuffix("_candidates.json")
            raw = path.with_name(prefix+".npz")
            issued = path.with_name(prefix+".json")
            candidate, receipt = map(read, (path, issued))
            with np.load(raw, allow_pickle=False) as f:
                if int(f["sampled_ns"]) != row["stamp_ns"]:
                    raise ValueError("Do not mix candidate and recorded joint epochs")
                measured, q = f["measured"], f["joints"]
            samples = np.asarray(receipt["execution"]["native_setpoints"])
            actual, _ = normalize_feedback(samples[0], *bounds[:2])
            if np.max(np.abs(actual-q)) > .003:
                raise ValueError("The original retiming and observed arm start no longer match")
            required = len(receipt["execution"]["segments"])
            trials = []
            for i in [candidate["selected"], *unseen]:
                actions = np.asarray(candidate["actions_before_dispatch"][i])
                joints = check_certificate(plant, np.r_[measured, q[:6]], actions, candidate["native_joints"][i])
                pairs = set()
                queries = 0

                def validity(point):
                    nonlocal queries
                    request = GetStateValidity.Request(robot_state=arm.state(point), group_name="arm")
                    response = arm.call("/check_state_validity", GetStateValidity, request, timeout=3.)
                    pairs.update(tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in response.contacts)
                    queries += 1
                    return response.valid

                try:
                    timed = compile_timed_prefix(measured, actions, 1, 1, actual, *bounds,
                                 cert_solver(measured, actions, joints), validity, plant.arm.pose)
                    steps, reason = len(timed.segments), timed.skipped
                    safe = steps >= required and reserves(timed, bounds)[-1]
                except (RuntimeError, ValueError) as error:
                    timed, steps, reason, safe = None, 0, str(error), False
                chosen = i == candidate["selected"]
                reproduced = chosen and safe and timed.samples.shape == samples.shape and np.allclose(
                    timed.samples, samples, rtol=0., atol=2.e-7)
                trials.append(dict(candidate=i, chosen=chosen, original_reproduced=bool(reproduced),
                    query_count=queries, suitable_prefix=bool(safe), segments=steps,
                    reason=reason, collision_pairs=sorted(pairs)))
            inputs |= fingerprints([path, raw, issued])
            outputs.append(dict(stamp_ns=row["stamp_ns"], positive_control=trials[0]["original_reproduced"],
                                required_steps=required, trials=trials))
    matched = [r for r in outputs if r["positive_control"]]
    summary = dict(checked_frames=len(outputs), reproduced_chosen_frames=len(matched),
        unchosen_in_reproduced_frames=sum(len(r["trials"])-1 for r in matched),
        alternative_same_length_and_safe=sum(t["suitable_prefix"] for r in matched for t in r["trials"][1:]),
        frames_with_safe_alternative=sum(any(t["suitable_prefix"] for t in r["trials"][1:]) for r in matched))
    save(target/"collisions.json", dict(source=str(source), inputs=inputs, summary=summary, frames=outputs))
    print(json.dumps(summary), flush=True)
    return summary, inputs | fingerprints([target/"collisions.json"])


def run(a):
    if ((os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("96", "1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Require the isolated local read-only simulator domain")
    coverage = read(a.coverage)
    pins = coverage["inputs"] | fingerprints([a.coverage, Path(__file__)])
    require_hashes(pins)
    results = []
    for i, chosen in enumerate(coverage["results"]):
        summary, artifacts = replay(chosen, coverage["site"], a.output/f"archive_{i:02d}")
        pins |= artifacts
        results.append(summary)
    require_hashes(pins)
    save(a.output/"verified_replay.json", dict(results=results, inputs=pins,
             scope="Historical collision and reserve verification only; no action published or grasp attempted."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("coverage", "output"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    run(p.parse_args())
