"""Screen physical stopping stations and recertify a fixed-world grasp direction."""

import argparse
from dataclasses import replace
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_four_wheel_brake as brake
from . import orchard_mobile_reserved_parking as parked
from . import orchard_mobile_scout as mobile
from . import orchard_terrain_spawn_diagnostic as spawn
from .anchored_reach import planning_session, transport_angle, unit
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import measured_leg, unique
from .joint_routes import arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid
from .orchard_fixture_feasibility import collision_fixture
from .orchard_four_wheel_audit import PHASE, records, motor_witness
from .orchard_mobile_scout_evidence import command_receipts
from .park_reach_search import Wood
from .stem_axis_mobile_result import chassis
from .terrain_arrival import support_plane
from .terrain_replay import registered_mesh, support
from .terminal_view_capture import compose


SCHEMA = "station-before-arm-qualification-v85"
SLOTS, DRIVEN_LIMIT = 6, 3
XY_ERROR_M, YAW_ERROR_RAD = .035, .065
WINDOW_S, MAX_DRIFT_M = 1., .006
MAX_VX, MAX_WZ = .012, .05
REPEATS = ("repeat_1", "repeat_2")


def terrain_clip(terrain, center, radius):
    xy = np.asarray(center[:2])
    keep = ((terrain.maximum >= xy-radius) & (terrain.minimum <= xy+radius)).all(axis=1)
    return replace(terrain, **{name: getattr(terrain, name)[keep] for name in
                              ("origins", "triangles", "inverses", "minimum", "maximum")})


def pose_at(ground, wheels, position, reference):
    base, heading = reference, mobile.xy_yaw(reference)[2]
    old = support_plane(ground, wheels, *base[:2], heading)
    target = support_plane(ground, wheels, *position)
    roll, pitch, _ = Rotation.from_quat(base[3:]).as_euler("xyz")
    dz, dr, dp = target-old
    quat = Rotation.from_euler("xyz", [roll+dr, pitch+dp, position[2]]).as_quat().tolist()
    return [*position[:2], float(base[2]+dz), *quat]


def station_support(ground, wheels, p):
    a = np.asarray(p[:2])
    cs, sn = math.cos(p[2]), math.sin(p[2])
    n, t = np.asarray([-sn, cs]), np.asarray([cs, sn])
    samples = []
    for along, lateral, heading in itertools.product((-.18, -.12, -.06, 0., .04),
                                                      (-XY_ERROR_M, 0., XY_ERROR_M),
                                                      (-YAW_ERROR_RAD, 0., YAW_ERROR_RAD)):
        samples.append(support(ground, wheels, *(a+along*t+lateral*n), p[2]+heading))
    return {k: max(abs(row[k]) for row in samples) for k in mobile.SUPPORT_KEYS}


def routes(grid, ground, wheels, cfg, p, sign):
    hull = footprint_rectangle(cfg["footprint"], cfg["padding_m"])
    # Rank only after the unchanged reserve checks admit the whole reference.
    candidates = mobile.path_samples(grid, hull, p, cfg["minimum_turning_radius_m"], sign)
    rows = []
    for row in candidates:
        checks = parked.reserves(grid, cfg, row)
        if not all(checks.values()):
            continue
        path = row["path"]
        k = row["curvature_m_inv"]
        at = [support(ground, wheels, *arc(p, k, sign*d)) for d in np.linspace(0., row["arc_length_m"], 43)]
        peaks = {f: max(abs(r[f]) for r in at) for f in mobile.SUPPORT_KEYS}
        rows.append(row | checks | dict(max_support=peaks, terrain_score=max(peaks.values())))
    if not rows:
        return None
    chosen = min(rows, key=lambda row: (round(row["terrain_score"], 2), abs(row["curvature_m_inv"]), row["terrain_score"]))
    return dict(chosen=chosen, candidates=[{k: v for k, v in row.items() if k != "path"} for row in rows])


def freeze(prior, root):
    parent, control, full = (prior/f for f in ("protocol.json", "verified_brake.json", "native_full/verified_native.json"))
    cfg, proof, failed = read(parent), read(control), read(full)
    if (not proof["four_wheel_admitted"] or any(row["full_task"] for row in failed["rows"]) or
            not any("did not remain stationary" in row["error"] for row in failed["rows"])):
        raise ValueError("This study requires measured instability on the already checked treatment")
    require_hashes(proof["inputs"])
    require_hashes(failed["inputs"])
    prior_scene = prior/"four_b/scene"
    grid_file = prior_scene/"navigation_map/map.yaml"
    ground_file, ground, wheels = registered_mesh(prior_scene/"world.sdf")
    grid = Grid.read(grid_file)
    native = read(Path(cfg["stationary"]))
    old = cfg["park"]
    ground = terrain_clip(ground, old, 3.)
    reference = native["expected"]["base"]
    approach = native["expected"]
    along = unit(np.subtract(compose(reference, approach["terminal"])[:3],
                             compose(reference, approach["origin"])[:3])).tolist()
    # Limit development stations to the same approach patch of the same fruit.
    # The scan never uses harvested outcomes or a policy score.
    catalog = read(Path(native["catalogue"]))
    fruit, = (item for item in catalog["sites"] if item["site"] == native["job"]["site"])
    anchor = np.asarray(fruit["socket_pose"][:3])
    hull = footprint_rectangle(cfg["footprint"], cfg["padding_m"]+.03)
    rows = []
    for dx, dy, angle in itertools.product((-.18, -.12, -.06, 0., .06, .12, .18),
                                            (-.15, -.10, -.05, 0., .05, .10, .15),
                                            (-.16, -.08, 0., .08, .16)):
        if not .055 <= math.hypot(dx, dy) <= .205:
            continue
        pose = [old[0]+dx, old[1]+dy, old[2]+angle]
        if not grid.covers_footprint(pose, hull):
            continue
        base = pose_at(ground, wheels, pose, reference)
        local = Rotation.from_quat(base[3:]).inv().apply(anchor-base[:3])
        reach = math.dist(local, [.252327, .000972, .383715])
        if not .14 <= reach <= .55:
            continue
        terrain = station_support(ground, wheels, pose)
        score = terrain["nonplanar_twist_rad"]+.35*max(terrain[k] for k in mobile.SUPPORT_KEYS)
        rows.append(dict(park=pose, base=base, terrain=terrain, terrain_rank=score, reach_proxy_m=reach,
                         offset=[dx, dy, angle]))
    selection = []
    for i, item in enumerate(sorted(rows, key=lambda r:(r["terrain_rank"], math.dist(r["park"][:2], old[:2]), r["park"])), 1):
        p = item["park"]
        if any(math.dist(p[:2], row["park"][:2]) < .070 and abs(p[2]-row["park"][2]) < .095 for row in selection):
            continue
        route = {key: routes(grid, ground, wheels, cfg, p, sign)
                 for key, sign in (("ingress", -1), ("egress", 1))}
        if all(route.values()):
            selection.append(item | dict(id=f"park_{len(selection)+1:02d}", terrain_order=i, paths=route))
        if len(selection) == SLOTS:
            break
    if not selection:
        raise RuntimeError("No new nearby station has a screened arrival and departure")
    signed = cfg["inputs"] | proof["inputs"] | failed["inputs"] | fingerprints(
        [parent, control, full, grid.path, grid.image_path, ground_file, Path(__file__),
         Path(native["catalogue"]), Path(catalog["wood_cache"]), Path(__file__).with_name("anchored_reach.py"),
         Path(__file__).with_name("orchard_fixture_feasibility.py")])
    root.mkdir(parents=True, exist_ok=False)
    save(root/"geometry.json", dict(schema=SCHEMA, inputs=signed, old_protocol=str(parent),
         native=str(Path(cfg["stationary"])), catalogue=native["catalogue"], site=fruit["site"],
         world_approach=along, prior_park=old, prior_support=station_support(ground,wheels,old),
         candidates=selection, filtered_grid_count=len(rows),
         scope="Sensor-independent development screen, no physical proof. Fixed fruit and branch geometry."))
    for row in selection:
        print(json.dumps({k:row[k] for k in ("id","park","terrain","reach_proxy_m","terrain_order")}), flush=True)


def check_arm(oracle, wood, fruit, geometry, native, base):
    from agribot_hil_apple.arm_preflight import STOW
    from .chain_oracle import mark_remove, state
    from .orchard_fixture_feasibility import FIXTURE_ID

    fixture = native["physical_profiles"]
    result = []
    for profile in native["roles"]:
        v, f = wood.near(base)
        oracle.start = state(STOW)
        oracle.configure(base, v, f, [fruit], fruit["site"])
        oracle.apply([collision_fixture(fixture[profile], base)])
        try:
            oracle.inspect_start(oracle.start)
            if not oracle.start_valid:
                result.append(dict(profile=profile, labels=None, start_contacts=oracle.start_contacts))
                continue
            a = transport_angle(geometry["world_approach"], base, oracle.grasp, oracle.shoulder, oracle.stem)
            result.append(dict(profile=profile, local_angle=a, **oracle.check(*a)))
        finally:
            oracle.apply([mark_remove(FIXTURE_ID)])
    return result


def arm_screen(root, measured=False):
    src = root/"geometry.json"
    g = read(src)
    require_hashes(g["inputs"])
    if g["schema"] != SCHEMA:
        raise ValueError("Wrong station study")
    c = read(Path(g["catalogue"]))
    native = read(Path(g["native"]))
    fruit, = (item for item in c["sites"] if item["site"] == g["site"])
    wood = Wood(read(Path(c["wood_cache"])))
    inputs = g["inputs"] | fingerprints([src])
    if measured:
        proof = root/"verified_stops.json"
        d = read(proof)
        require_hashes(d["inputs"])
        inputs |= d["inputs"] | fingerprints([proof])
        jobs = [(row["station"], row["repeat"], row["settled_pose"]) for row in d["runs"] if row["passed"]]
    else:
        jobs = [(row["id"], "predicted", row["base"]) for row in g["candidates"]]
    scope = "actual" if measured else "predicted"
    out = root/f"arm_{scope}"
    out.mkdir(exist_ok=False)
    results = []
    if jobs:
        with planning_session(out, c) as oracle:
            for sid, repeat, base in jobs:
                arms = check_arm(oracle, wood, fruit, g, native, base)
                result = dict(station=sid, repeat=repeat, base=base, arms=arms,
                              planned=all(row["labels"] == [1]*4 for row in arms))
                results.append(result)
                save(out/f"{sid}_{repeat}.json", result)
                print(json.dumps(dict(station=sid, repeat=repeat,
                         labels=[a["labels"] for a in arms], planned=result["planned"])), flush=True)
    save(root/f"arm_{scope}.json", dict(schema=SCHEMA, inputs=inputs, rows=results,
         scope="Planner-only, original orchard and static separate trial branches. No motion or contact."))


def initial_height(scene, args):
    path, mission = scene/"world.sdf", scene/"rdk/mission.json"
    if path.is_symlink() or mission.is_symlink():
        raise ValueError("Never edit an original scene")
    tree = ET.parse(path)
    model = tree.find("world/model[@name='hil_ackermann']")
    node = model.find("pose")
    raw = list(map(float, node.text.split()))
    h = read(mission)
    if (h["can_required_for_motion"] or h["hpm6750_enabled"] or
            [*raw[:2], raw[5]] != list(args.start) or h["spawn"] != [*raw[:3], raw[5]]):
        raise ValueError("Require the exact research-only starting pose")
    asset, gaps = spawn.wheel_clearance(path, model, raw)
    z = spawn.corrected_height(gaps)
    if not -.13 <= z-raw[2] <= .035:
        raise RuntimeError("Initial collision cylinders do not fit the predeclared projection bound")
    after = [*raw]
    after[2] = z
    node.text = " ".join(map(str, after))
    tree.write(path, encoding="utf-8")
    h["spawn"][2] = z
    save(mission, h)
    save(scene/"terrain_spawn.json", dict(before=raw, after=after, wheels=gaps, ground=str(asset),
         scope="A one-time, Z-only correction at the planned initial pose before physics starts"))


def measured_hold(self):
    from .mobile_trial import activate_navigation

    arm = self.harvester
    spec = self.manifest["mobile_research"]
    activate_navigation(self.navigator, self.event)
    self.navigator.wait_ready(timeout=75.)
    origin = arm.wait_observation()["base_in_world"]
    if not all(map(math.isfinite, origin)) or math.dist(origin[:2], spec["start"][:2]) > .12:
        raise RuntimeError("Unregistered start pose")
    self.report.update(executed=True, status="station_driving", initial_observed_base=origin, harvested=[])
    arm.transit_hold(True)
    self.arrived(PHASE, spec["park"], origin)
    start, _ = self.bridge.sample()
    self.wait_sim(WINDOW_S+.15)
    finish, _ = self.bridge.sample()
    if not start or not finish or finish.stamp_ns-start.stamp_ns < 1e9*WINDOW_S:
        raise RuntimeError("The stopped vehicle lacks new measured feedback")
    self.event("unrestrained_station_window", first_s=start.stamp_ns/1e9, last_s=finish.stamp_ns/1e9,
               start_pose=start.pose, end_pose=finish.pose)
    # No parking joint is attached during this test. Audit the complete interval offline.
    self.report.update(status="station_motion_recorded", settled_pose=finish.pose)


def worker(root, repeat):
    with (patch.object(brake.descent.spawn, "worker", parked.worker),
          patch.object(mobile, "modelled_spawn", initial_height),
          patch.object(brake, "drive_only", measured_hold)):
        brake.worker(root, repeat, root/repeat)


def record(root):
    parent = root/"geometry.json"
    g = read(parent)
    predictions = root/"arm_predicted.json"
    planned = read(predictions)
    require_hashes(g["inputs"])
    require_hashes(planned["inputs"])
    parent_cfg = read(Path(g["old_protocol"]))
    source = {v["station"]:v for v in planned["rows"]}
    choices = [row for row in g["candidates"] if source[row["id"]]["planned"]]
    query = choices[:DRIVEN_LIMIT] or g["candidates"][:2]
    scope = "arm_predicted" if choices else "chassis_diagnostic_only"
    paths = root/"probes"
    paths.mkdir(exist_ok=False)
    save(root/"drive_order.json", dict(geometry_sha256=file_hash(parent), predictions_sha256=file_hash(predictions),
         stations=[row["id"] for row in query], scope=scope, repeats=REPEATS))
    for row in query:
        case = paths/row["id"]
        case.mkdir()
        info = parent_cfg["wheel_brake_study"] | dict(mode="drive_only",
                 trial_order=[(q, "aimed_plus", True) for q in REPEATS])
        sig = g["inputs"] | fingerprints([parent, predictions, root/"drive_order.json"])
        save(case/"protocol.json", parent_cfg | dict(station_qualification=row["id"], wheel_brake_study=info,
             park=row["park"], paths=row["paths"], inputs=sig))
        for rep in REPEATS:
            out = case/rep
            args = [sys.executable, "-m", __spec__.name, "worker", "--root", str(case), "--repeat", rep]
            log = out.with_suffix(".log")
            with log.open("x") as stream:
                result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False,
                                        env=dict(os.environ, ROS_LOG_DIR=str(case/"ros")))
            files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".sdf", ".mp4")]
            save(out.with_suffix(".json"), dict(station=row["id"], repeat=rep, returncode=result.returncode,
                 argv=args, inputs=fingerprints(files+[log])))
            print(json.dumps(dict(station=row["id"], repeat=rep, returncode=result.returncode)), flush=True)


def settled(raw, interval):
    first, last = interval["first_s"], interval["last_s"]
    selected = [r for r in raw if first-.11 <= r["sim_time_sec"] <= last+.11]
    if (len(selected)<9 or selected[-1]["sim_time_sec"]-selected[0]["sim_time_sec"] < WINDOW_S-.11 or
            selected[0]["sim_time_sec"] > first+.11 or selected[-1]["sim_time_sec"] < last-.11 or
            any(b["sim_time_sec"]-a["sim_time_sec"]>.19 for a,b in zip(selected,selected[1:]))):
        return None
    poses = [interval["start_pose"], interval["end_pose"], *[r["pose"] for r in selected]]
    drift = max(math.dist(p[:2],q[:2]) for p,q in itertools.combinations(poses,2))
    vx, wz = [max(abs(r["measured_twist"][i]) for r in selected) for i in (0,1)]
    clear = all(not r["permitted"] and r["drive_command"] == [0.,0.] for r in selected)
    return dict(samples=len(selected), drift_m=drift, max_speed_mps=vx, max_yaw_radps=wz, zero_drive=clear,
                passed=clear and drift<=MAX_DRIFT_M and vx<=MAX_VX and wz<=MAX_WZ)


def audit(root):
    src, order = root/"geometry.json", root/"drive_order.json"
    g, cfg = read(src), read(order)
    signed = g["inputs"] | fingerprints([src, order, Path(__file__)])
    require_hashes(signed)
    if cfg["geometry_sha256"] != file_hash(src) or g["schema"] != SCHEMA:
        raise ValueError("Unexpected station registration")
    results = []
    for sid in cfg["stations"]:
        for repeat in cfg["repeats"]:
            case = root/"probes"/sid
            observed = case/repeat
            rec = observed.with_suffix(".json")
            run = read(rec)
            require_hashes(run["inputs"])
            signed |= run["inputs"] | fingerprints([rec, case/"protocol.json"])
            report, events = read(observed/"mission.json"), read(observed/"harvest.json")["events"]
            cfg_case = read(case/"protocol.json")
            park = unique(report["events"], "unrestrained_station_window")
            coast = unique(report["events"], "registered_arc_brake", phase=PHASE)
            trace = observed/"nav_truth.jsonl"
            proof = settled(records(trace), park) if park else None
            received = motor_witness(records(observed/brake.TRACE), coast["source_stamp_sec"],
                                     True, cfg_case["wheel_brake_study"]["torque_nm"]) if coast else None
            collision = chassis(observed/"base_contacts.jsonl", report["manifest"]["mobile_research"]["contact_topics"])
            motion = command_receipts(trace, report["events"])
            unloaded = not report["physical_can"] and report.get("harvested") == [] and not any(
                       e["event"]=="simulation_parking_constraint" for e in events)
            passed = bool(run["returncode"]==0 and proof and proof["passed"] and received and unloaded and
                          PHASE in motion and measured_leg(report["events"], PHASE, report["initial_observed_base"]) and
                          collision["instrumented"] and not collision["unexpected"])
            result = dict(station=sid, repeat=repeat, passed=passed, error=report.get("error"), rest=proof,
                          settled_pose=park["end_pose"] if park else None, received_brake=bool(received),
                          collision=collision, motion=motion)
            results.append(result)
            print(json.dumps({k:result[k] for k in ("station","repeat","passed","error","rest")}), flush=True)
    stable = [sid for sid in cfg["stations"] if all(r["passed"] for r in results if r["station"] == sid)]
    save(root/"verified_stops.json", dict(schema=SCHEMA, inputs=signed, runs=results, stable_repeats=stable,
         scope="Actual stowed-arm arrivals with no parking fixture or pose reset after takeoff."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze","screen","record","worker","audit","measured-arm"))
    for key in ("root","old"):
        parser.add_argument("--"+key, type=lambda value:Path(value).resolve(), required=key=="root")
    parser.add_argument("--repeat", choices=REPEATS)
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command in ("screen", "measured-arm"):
        arm_screen(a.root, a.command=="measured-arm")
    elif a.command=="record":
        record(a.root)
    elif a.command=="audit":
        audit(a.root)
    else:
        worker(a.root,a.repeat)
