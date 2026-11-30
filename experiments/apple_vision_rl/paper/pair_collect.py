"""Check both requested fruits from the same optical-qualified stop."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from moveit_msgs.srv import GetPositionIK
from scipy.spatial.transform import Rotation

from full_local import managed
from agribot_hil_apple.harvest import pose as pose_message
from .catalog import file_hash
from .chain_collect import ANGLES, local_mesh, mesh_cache
from .chain_oracle import ChainOracle, frame_at_grasp
from .chain_sweep import PREGRASP_DISTANCE
from .joint_collect import IK_SEC, PLAN_SEC
from .joint_stations import read, save
from .mobile_map import Grid
from .pair_stations import SCHEMA


# Use an ingress undershoot and measured-size height/yaw error. This is one probe, not a robustness certificate.
PARK_PERTURBATION = [-.035, .030, .040]


def measured_like(proposal):
    x, y, heading = proposal["park"]
    delta, rise, yaw = PARK_PERTURBATION
    return [x+delta*math.cos(heading), y+delta*math.sin(heading), proposal["base"][2]+rise,
            *Rotation.from_euler("z", heading+yaw).as_quat().tolist()]


def configure(oracle, base, world, pair, target):
    vertices, triangles, inventory, sockets = world
    local_vertices, local_faces = local_mesh(vertices, triangles, base[:2])
    near = np.linalg.norm(sockets-np.asarray(target["socket_pose"][:3]), axis=1) < .31
    actors = [f for i, f in enumerate(inventory) if near[i] or f["site"] in pair]
    oracle.configure(base, local_vertices, local_faces, actors, target["site"])


def plans(oracle, base, world, pair, target, cap):
    configure(oracle, base, world, pair, target)
    found = []
    if oracle.start_valid:
        hints = oracle.screen_approaches(ANGLES)
        good = {tuple(r["angle"]) for r in hints if r["error"] is None}
        for choice in sorted(ANGLES, key=lambda angle: angle not in good)[:cap]:
            checked = oracle.check(*choice)
            found.append(dict(angle=choice, **checked))
            if checked["labels"] == [1]*4:
                break
    else:
        hints = []
    return dict(site=target["site"], stowed_clear=oracle.start_valid, stowed_contacts=oracle.start_contacts,
                verified=bool(found and found[-1]["labels"] == [1]*4), ik_hints=hints, full_checks=found)


def select_live(rows):
    """Freeze one conditional station per stratum; no online outcome can affect this ordering."""
    selected = []
    for stratum in ("new_to_both_models", "new_to_vla_only"):
        pool = [r for r in rows if r["stratum"] == stratum and r["nominal_plan_count"] > 0]
        if not pool:
            continue
        chosen = min(pool, key=lambda r: (-r["nominal_plan_count"], -r["perturbed_plan_count"],
                                          not r["route_clear"], r["roster_index"], r["index"]))
        # A one-side feasible case is explicitly an asymmetric diagnostic, not a verified paired station.
        selected.append({k: chosen[k] for k in ("id", "tree", "stratum", "sites", "park", "start", "exit", "route_clear",
                                                 "nominal_plan_count", "perturbed_plan_count")})
    return selected


def run(args):
    protocol, survey = read(args.protocol), read(args.survey)
    catalogue_file = Path(protocol["catalog"])
    catalogue = read(catalogue_file)
    if (protocol["schema"], survey["protocol_sha256"], file_hash(catalogue_file)) != (
            SCHEMA, file_hash(args.protocol), protocol["catalog_sha256"]):
        raise ValueError("Use matching registration, orchard and optical ledger")
    for file, sha in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != sha:
            raise ValueError(f"Changed orchard input: {file}")
    grid = Grid.read(Path(protocol["map"]))
    if [file_hash(grid.path), file_hash(grid.image_path)] != protocol["map_sha"]:
        raise ValueError("Native map changed after the paired registration")
    source = Path(catalogue["source"])
    items = catalogue["sites"]
    inventory = {item["site"]: item for item in items}
    world = (*mesh_cache(source, Path(catalogue["wood_cache"])), items, np.array([r["socket_pose"][:3] for r in items]))
    joints = [j.get("name") for j in ET.parse(source / "vehicle.urdf").getroot().findall("./joint") if j.get("type") != "fixed"]
    seen = {r["id"]: r for r in survey["records"] if r["identity_match"]}
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        records = root / "records"
        records.mkdir()
        budget = dict(protocol=str(args.protocol.resolve()), protocol_sha256=file_hash(args.protocol),
                      survey=str(args.survey.resolve()), survey_sha256=file_hash(args.survey),
                      max_full_angles=args.angles, ik_sec=IK_SEC, plan_sec=PLAN_SEC, parking_probe=PARK_PERTURBATION,
                      planned=len(seen), candidate_order="original registration order; positive short-IK hints first")
        if args.diagnose is not None:
            previous_path = args.diagnose / "configuration.json"
            previous = read(previous_path)
            if previous["protocol_sha256"] != budget["protocol_sha256"] or previous["survey_sha256"] != budget["survey_sha256"]:
                raise ValueError("Use nominal results from this exact registration")
            budget.update(previous_sha256=file_hash(previous_path), motion="none; diagnostic joint state queries only")
        save(root / "configuration.json", budget)
        rows = []
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args", "--params-file",
                str(source / "rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], root))
            oracle = ChainOracle(IK_SEC, PLAN_SEC, joints)
            stack.callback(oracle.destroy_node)
            for roster_index, job in enumerate(protocol["jobs"]):
                for index, proposal in enumerate(job["proposals"]):
                    key = f"{job['tree']}_{index}"
                    if key not in seen:
                        continue
                    observed = seen[key]
                    if (proposal["sites"] != observed["registered_sites"] or
                            file_hash(args.survey.parent / observed["file"]) != observed["sha256"]):
                        raise ValueError("Optical-qualified proposal differs from the frozen geometry")
                    pair = proposal["sites"]
                    if args.diagnose is not None:
                        previous = read(args.diagnose / "records" / (key+".json"))
                        if previous["nominal_plan_count"] != 1:
                            continue
                        failing, = (r["site"] for r in previous["nominal"] if not r["verified"])
                        diagnostic = diagnose(oracle, proposal["base"], world, pair, inventory[failing])
                        row = dict(id=key, tree=job["tree"], requested=failing, checks=diagnostic)
                        save(records / (key+".json"), row)
                        rows.append(row)
                        print(json.dumps(dict(id=key, classification=dict(Counter(r["status"] for r in diagnostic)))), flush=True)
                        continue
                    nominal = [plans(oracle, proposal["base"], world, pair, inventory[site], args.angles) for site in pair]
                    succeed = sum(r["verified"] for r in nominal)
                    perturbed = ([plans(oracle, measured_like(proposal), world, pair, inventory[site], args.angles) for site in pair]
                                 if succeed == 2 else [])
                    row = dict(proposal, id=key, tree=job["tree"], stratum=job["stratum"], roster_index=roster_index,
                               index=index, nominal=nominal, perturbed=perturbed, nominal_plan_count=succeed,
                               perturbed_plan_count=sum(r["verified"] for r in perturbed))
                    save(records / (key+".json"), row)
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ("id", "stratum", "route_clear", "nominal_plan_count", "perturbed_plan_count")}), flush=True)
        if args.diagnose is not None:
            statuses = Counter(probe["status"] for row in rows for probe in row["checks"])
            summary = dict(cases=len(rows), counts=dict(statuses), scope="Independent staging/closure IK diagnostics; no path or actuator commands")
            save(root / "summary.json", summary)
            print(json.dumps(summary), flush=True)
            return
        schedule = select_live(rows)
        save(root / "live_roster.json", budget | dict(selected=schedule, model_sha256=protocol["adapter_sha256"],
             registration_count=len(protocol["jobs"]), record_hashes={r["id"]: file_hash(records / (r["id"]+".json")) for r in schedule}))
        summary = dict(measured_stops=len(rows), both_nominal=sum(r["nominal_plan_count"] == 2 for r in rows),
                       both_perturbed=sum(r["perturbed_plan_count"] == 2 for r in rows),
                       nominal_counts=dict(Counter(str(r["nominal_plan_count"]) for r in rows)), scheduled=schedule)
        save(root / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def diagnose(oracle, base, world, pair, target):
    configure(oracle, base, world, pair, target)
    rows = []
    for angle in ANGLES:
        direction, quat = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, *angle)
        for phase, position in (("pregrasp", oracle.grasp-PREGRASP_DISTANCE*direction), ("grasp", oracle.grasp)):
            request = GetPositionIK.Request()
            spec = request.ik_request
            spec.group_name, spec.ik_link_name, spec.robot_state = "arm", "manipulator_tcp", oracle.start
            spec.pose_stamped.header.frame_id = "base_link"
            spec.pose_stamped.pose = pose_message(position, quat)
            spec.timeout.nanosec = round(IK_SEC*1e9)
            # Never executed: separating numerical IK from validity requires examining an unchecked solution.
            spec.avoid_collisions = False
            solution = oracle.call("/compute_ik", GetPositionIK, request)
            code = solution.error_code.val
            if code != 1:
                rows.append(dict(angle=angle, phase=phase, status="no_ik_this_probe", code=code))
                continue
            valid = oracle.valid(solution.solution)
            contacts = [(c.contact_body_1, c.contact_body_2) for c in valid.contacts]
            status = "candidate_valid_at_endpoint" if valid.valid else "candidate_state_rejected"
            rows.append(dict(angle=angle, phase=phase, status=status, contacts=contacts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "survey", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--angles", type=int, default=10, choices=range(1, 15))
    parser.add_argument("--diagnose", type=Path, help="Probe the failed side of the archived asymmetric stops without moving")
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh pair in its isolated loopback domain")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
