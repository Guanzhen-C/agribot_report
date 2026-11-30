"""Collect independently verified custody transitions under the original parked arm stack."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from task_vla_wire import Action, task_views
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot, verified_episode
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "orchard-custody-transfer-capture-v147"
PARKS = {
    "train": ("t53001_000", "t63002_001", "t53007_001", "t53001_001", "t63002_005"),
    "test": ("t53003_000", "t63004_001", "t53009_004", "t53003_004", "t53005_001"),
}
TRANSITION = (Action.RETREAT, Action.MOVE_TO_TRAY, Action.RELEASE)
PHASES = ("attached", "clear", "over_tray")


def freeze(survey, chain, out):
    screen = survey / "verified_screen.json"
    measured, reference = read(screen), read(chain)
    if measured["schema"] != "independent-radius-mobile-site-enrollment-v124":
        raise ValueError("Use the independently surveyed arm-reachable parks")
    weights = Path(reference["chain"])
    inputs = fingerprints([screen, chain, weights, Path(__file__), Path(terrain.__file__),
                           EXPERIMENT / "full_local.py", EXPERIMENT / "task_vla_rollout.py",
                           EXPERIMENT / "task_vla_wire.py", Path(__file__).with_name("collect.py")])
    possible = {r["park_id"]: r for r in measured["rows"]}
    jobs = []
    for split, parks in PARKS.items():
        for ident in parks:
            row = possible[ident]
            proof = Path(row["evidence"]["arm_proof"])
            nominees = survey / row["layout"] / "nominations.json"
            catalogue = Path(read(nominees)["catalogue"])
            source = read(catalogue)
            if (not row["evidence"]["robust_arm_pair"] or row["route_vetoes"] or
                    row["tree"] != int(ident[1:6]) or row["evidence"]["park"] != row["park"] or
                    not any(q["site"] == row["site"] and q["tree"] == row["tree"] for q in source["sites"])):
                raise ValueError(f"Require the original mapped, measured arm eligibility: {ident}")
            scene = Path(source["source"])
            inputs |= fingerprints([nominees, proof, catalogue, Path(source["wood_cache"]), *[
                scene / name for name in ("world.sdf", "vehicle.sdf", "vehicle.urdf", "rdk/mission.json",
                                           "rdk/arm_moveit.yaml", "rdk/nav2.yaml", "rdk/map.yaml", "rdk/map.pgm")]])
            jobs.append(dict(id=ident, split=split, park=row["park"], tree=row["tree"], site=row["site"],
                             layout=row["layout"], source=str(scene), wood=source["wood_cache"]))
    if {r["tree"] for r in jobs if r["split"] == "train"} & {r["tree"] for r in jobs if r["split"] == "test"}:
        raise ValueError("Hold out complete trees, not alternate frames or parks of the same fruit")
    out.mkdir(parents=True, exist_ok=False)
    protocol = out / "protocol.json"
    save(protocol, dict(schema=SCHEMA, jobs=jobs, inputs=inputs, chain=str(weights), chain_budget=14,
                        scope="Registered parked expert collection; not a new drive, new stem perturbation or native VLA success. "
                              "Annotate the target; keep unclosed and unfinished episodes within the registration."))
    save(out / "seal.json", dict(inputs=fingerprints([protocol])))
    print(json.dumps(dict(jobs=Counter(j["split"] for j in jobs))), flush=True)


def verify(root):
    require_hashes(read(root / "seal.json")["inputs"])
    plan = read(root / "protocol.json")
    if plan["schema"] != SCHEMA or any(tuple(j["id"] for j in plan["jobs"] if j["split"] == k) != v
                                        for k, v in PARKS.items()):
        raise ValueError("Use the captured tree-disjoint registration")
    require_hashes(plan["inputs"])
    return plan


def travel_witness(raw, event):
    with np.load(raw, allow_pickle=False) as f:
        wrist, depth, overview = (int(f[k]) for k in ("wrist_rgb_stamp_ns", "depth_stamp_ns", "overview_stamp_ns"))
        base, tcp = f["base_in_world"].tolist(), f["tcp_in_base"].tolist()
        joints = f["joint_positions"].tolist()
        images = task_views(f["wrist_rgb"], f["wrist_depth_m"], f["overview_rgb"])
    if (depth != event["wrist_stamp_ns"] or overview != event["overview_stamp_ns"] or
            abs(wrist-depth) > 25_000_000 or abs(overview-depth) > 160_000_000 or
            len(joints) != 8 or not np.isfinite([*base, *tcp, *joints]).all()):
        raise ValueError("Custody image/joint receipts must be causal to the actual action")
    return dict(raw=str(raw), stamp_ns=depth, joints=joints, base=base, tcp=tcp), images


def custody(episode, data):
    """Labels need the same detached fruit plus the observed park, arm and release."""
    harvest = read(episode / "harvest.json")
    with np.load(data, allow_pickle=False) as demo:
        actions, state, views = (demo[k] for k in ("actions", "state", "views"))
        target = str(demo["selected"].item())
    where, = [i for i in range(len(actions)-2) if tuple(actions[i:i+3]) == TRANSITION]
    events = harvest["events"]
    frames, ordered = [], []
    for k, (action, phase) in enumerate(zip(TRANSITION, PHASES, strict=True), where):
        slot, = [(i, e) for i, e in enumerate(events) if e["event"] == "task_policy_step" and e["step"] == k]
        end, = [(i, e) for i, e in enumerate(events) if e["event"] == "task_action_executed" and e["step"] == k]
        i, e = slot
        if (not e["accepted"] or e["action"] != action.name or e["guard_state"] != phase or e["model"] != target or
                end[0] <= i or end[1]["model"] != target or end[1]["action"] != action.name or
                (ordered and ordered[-1][1] >= i) or state[k, 22] != 1. or state[k, 23] != 0.):
            raise ValueError("A measured transfer may not move a different or already deposited fruit")
        raw = episode / "whole_task/raw" / f"step_{k:02d}.npz"
        frame, images = travel_witness(raw, e)
        if (not np.array_equal(views[k], images) or
                np.linalg.norm(state[k, 2:5]/2. - np.asarray(frame["tcp"][:3])) > 1e-6):
            raise ValueError("Demonstration pixels and proprioception do not match archived measurements")
        frames.append(frame | dict(index=k, phase=phase, action=action.name))
        ordered.append((i, end[0]))
    prior = {e["event"]: (i, e) for i, e in enumerate(events)
             if e.get("model") == target and e["event"] in ("stem_contacts_confirmed", "stem_detached_from_tree",
                                                           "fruit_deposited")}
    first, detach, deposited = (prior[k][0] for k in (
        "stem_contacts_confirmed", "stem_detached_from_tree", "fruit_deposited"))
    fingers = prior["stem_contacts_confirmed"][1]["contacts"]
    if (not first < detach < ordered[0][0] < ordered[2][0] < deposited < ordered[2][1] or
            not fingers["1"] or not fingers["2"] or harvest["harvested"] != [target]):
        raise ValueError("Verified bilateral close, original detachment and the same-fruit deposit are required")
    spans = [math.dist(x["tcp"][:3], y["tcp"][:3]) for x, y in zip(frames[:-1], frames[1:])]
    if any(x["stamp_ns"] >= y["stamp_ns"] or math.dist(x["base"][:3], y["base"][:3]) > .006
           for x, y in zip(frames[:-1], frames[1:])) or min(spans) < .015:
        raise ValueError("Require distinct measured arm poses at the same physically rested park")
    return dict(target=target, frames=frames, physical_step_m=spans, bilateral_index=first,
                detach_index=detach, deposit_index=deposited)


def adjust_spawn(scene, manifest, job):
    world = scene / "world.sdf"
    doc = ET.parse(world)
    body = doc.find("world/model[@name='hil_ackermann']")
    pose = body.find("pose")
    before = [float(t) for t in pose.text.split()]
    if (world.is_symlink() or manifest["can_required_for_motion"] or manifest["hpm6750_enabled"] or
            [*before[:2], before[5]] != job["park"]):
        raise ValueError("Height correction must preserve the registered private loopback plan")
    mesh, wheels = terrain.wheel_clearance(world, body, before)
    after = before.copy()
    after[2] = terrain.corrected_height(wheels)
    if abs(after[2]-before[2]) > terrain.LARGEST_CORRECTION_M:
        raise ValueError("This park is outside the declared vertical start range")
    pose.text = " ".join(map(str, after))
    doc.write(world, encoding="utf-8", xml_declaration=True)
    save(scene.parent / "terrain_start.json", dict(before=before, after=after, wheels=wheels,
                                                   inputs=fingerprints([world, mesh])))


def worker(root, plan, job):
    import full_local

    original = full_local.prepare

    def prepare(src, scene, *args, **kwargs):
        mission = original(src, scene, *args, **kwargs)
        adjust_spawn(scene, mission, job)
        return mission

    args = ["full_local.py", "--source", job["source"], "--output", str(root / job["id"]), "--arm-only",
            "--record-vla-task", "--paper-target", job["site"], "--park-pose", *map(str, job["park"]),
            "--test-offset-mm", "0", "--training-wood-cache", job["wood"], "--paper-chain-weights", plan["chain"],
            "--paper-chain-budget", str(plan["chain_budget"]), "--paper-overview-first", "--paper-ik-priority"]
    with patch.object(full_local, "prepare", prepare), patch.object(sys, "argv", args):
        full_local.main()


def record(root, plan, limit):
    receipts = root / "attempts"
    receipts.mkdir(exist_ok=True)
    with simulation_slot():
        pending = [j for j in plan["jobs"] if not (receipts / (j["id"]+".json")).is_file()]
        for job in pending[:limit]:
            ident = job["id"]
            dest, log = root / ident, root / (ident+".log")
            with log.open("x") as f:
                p = subprocess.run([sys.executable, "-m", __spec__.name, "worker", "--root", str(root),
                                    "--job", ident], stdout=f, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, ROS_LOG_DIR=str(root / "ros_logs" / ident)), check=False)
            outcome = dict(job=job, returncode=p.returncode, status="failed", data=None, evidence=None)
            observed = fingerprints([log, *(d for d in (dest / "mission.json", dest / "harvest.json",
                                                        dest / "terrain_start.json") if d.is_file())])
            try:
                receipt = verified_episode(dest, job["site"], p.returncode)
                data = Path(receipt["data"])
                stages = custody(dest, data)
            except (OSError, RuntimeError, StopIteration, ValueError, KeyError) as exc:
                outcome["error"] = str(exc) or "No complete original physical record"
            else:
                outcome.update(status="verified", data=str(data), evidence=stages,
                               actual_base_in_world=receipt["actual_base_in_world"])
                observed |= fingerprints([data, *(Path(e["raw"]) for e in stages["frames"])])
            save(receipts / (ident+".json"), outcome | dict(inputs=observed))
            print(json.dumps(dict(id=ident, split=job["split"], status=outcome["status"],
                                  error=outcome.get("error"))), flush=True)


def audit(root, plan):
    files = [root / "attempts" / (j["id"]+".json") for j in plan["jobs"]]
    signed = plan["inputs"] | fingerprints([root / "seal.json", root / "protocol.json", *files])
    cases = []
    for j, path in zip(plan["jobs"], files, strict=True):
        r = read(path)
        if r["job"] != j:
            raise ValueError("Actual episode was not preregistered")
        signed |= r["inputs"]
        if r["data"]:
            episode = root / j["id"]
            height = read(episode / "terrain_start.json")
            require_hashes(height["inputs"])
            if (height["before"][:2]+height["before"][3:] != height["after"][:2]+height["after"][3:] or
                    height["after"][2] != terrain.corrected_height(height["wheels"]) or
                    custody(episode, r["data"]) != r["evidence"]):
                raise ValueError("Recorded original arm motion or private terrain correction changed")
        cases.append(r)
    require_hashes(signed)
    counts = {s: Counter(r["status"] for r in cases if r["job"]["split"] == s) for s in PARKS}
    save(root / "verified_custody.json", dict(schema=SCHEMA, inputs=signed, cases=cases, counts=counts))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "survey", "chain"):
        parser.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=key == "root")
    parser.add_argument("--job")
    parser.add_argument("--limit", type=int, default=sum(map(len, PARKS.values())))
    args = parser.parse_args()
    with sealed_hash_session():
        if args.mode == "freeze":
            freeze(args.survey, args.chain, args.root)
        else:
            if os.environ.get("ROS_DOMAIN_ID") != "96" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
                raise RuntimeError("Run only the isolated loopback Gazebo environment")
            cfg = verify(args.root)
            if args.mode == "record":
                record(args.root, cfg, args.limit)
            elif args.mode == "worker":
                job, = [r for r in cfg["jobs"] if r["id"] == args.job]
                worker(args.root, cfg, job)
            else:
                audit(args.root, cfg)
