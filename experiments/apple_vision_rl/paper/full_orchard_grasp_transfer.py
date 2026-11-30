"""Use witnessed fruit-in-base geometry to nominate new original-route stops."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_angle_recovery import choose_sites, fresh_angles
from .full_orchard_clearance_retarget import identity, project
from .full_orchard_ground_parks import HELD_LIMITS, SCHEMA, admissible, predicted_states
from .full_orchard_offlane_recovery import MAX_ROUTE_OFFSET_M
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .park_reach_search import local_xy, wheel_offset
from .terrain_replay import registered_mesh


HEADINGS = (0., -.12, .12, -.24, .24)


def stem_point(row):
    socket = row["socket_pose"]
    rotation = Rotation.from_euler("xyz", socket[3:])
    return np.asarray(socket[:3])+rotation.apply([0., 0., .02]), rotation.apply([0., 0., 1.])


def transfer_requests(target_xy, local_grasps, arriving_yaw, residual):
    """Place the median predicted arriving base, not its requested origin."""
    yaw = math.remainder(arriving_yaw-residual[5], math.tau)
    c, s = math.cos(arriving_yaw), math.sin(arriving_yaw)
    offsets = local_grasps[:, :2] @ np.array([[c, s], [-s, c]])
    xy = target_xy-offsets-local_xy(residual[:2], yaw)
    return np.column_stack((xy, np.full(len(xy), yaw)))


def verified_direction(events, model):
    used = None
    for row in events:
        if row.get("model") != model:
            continue
        if row["event"] == "task_action_executed" and row["action"] == "PREGRASP":
            return used
        if row["event"] == "candidate_checked" and row.get("status") == "reachable":
            used = (row["azimuth_rad"], row["elevation_rad"])
        elif row["event"] == "chain_candidate_verified" and row.get("labels") == [1]*4:
            used = tuple(row["angle"])
    return None


def witnesses(data, targets):
    rows, signed = [], {}
    for site, entry in sorted(data["sites"].items()):
        for sample in entry["full_route"]:
            if sample["route_complete"] is not True or sample["site"] != site:
                raise ValueError("A donor must be a verified original full-route pickup")
            run = Path(sample["run"])
            receipts = [run/"verified_collection.json", run/"episodes"/site/"accepted.json",
                        run/"episodes"/site/"harvest.json"]
            route, accepted, harvest = map(read, receipts)
            if (route["full_route"] is not True or accepted["site"] != site or accepted["status"] != "accepted" or
                    accepted["data"] != sample["path"]):
                raise ValueError("Donor parking and recorded demonstration must match")
            signed |= route["inputs"] | accepted["inputs"] | fingerprints(receipts)
            grasp, _ = stem_point(targets[site])
            base = accepted["actual_base_in_world"]
            offset = Rotation.from_quat(base[3:]).inv().apply(grasp-base[:3])
            used = verified_direction(harvest["events"], sample["model"])
            rows.append(dict(site=site, tree=entry["tree"], local=offset.tolist(), height=float(grasp[2]), angle=used,
                             receipt=str(receipts[1])))
    return rows, signed


def run(a):
    root = a.campaign
    fixed, inventory, cover_path = root/"fixed_route.json", root/"route_fruit_inventory.json", root/"stow_ranked_candidate_queue/preferred_coverage.json"
    snap, route, inv, cover, terrain, catalog, frontier, coverage = map(read, (a.snapshot, fixed, inventory, cover_path,
                                                a.terrain, a.catalogue, a.frontier, a.coverage))
    ledger = Path(snap["ledger"])
    data = read(ledger)
    identity_registry = lambda rows: {r["site"]:(r["tree"], r["socket_pose"]) for r in rows}
    targets = {r["site"]:r for r in inv["rows"]}
    if (len(route["waypoints"]) != 23 or [r["pose"] for r in inv["anchors"]] != route["waypoints"] or
            inv["anchors"] != cover["full_waypoints"] or identity_registry(inv["rows"]) != identity_registry(catalog["sites"]) or
            identity_registry(inv["rows"]) != identity_registry(cover["rows"]) or set(targets) != data["sites"].keys() or
            Path(route["source"]).resolve() != Path(catalog["source"]).resolve() or terrain.get("schema") != SCHEMA):
        raise ValueError("Do not move original fruit or change the original twenty-three-waypoint route")
    paths = [a.snapshot, fixed, inventory, cover_path, a.terrain, a.catalogue, a.frontier, a.coverage, ledger,
             Path(__file__), Path(__file__).with_name("full_orchard_angle_recovery.py")]
    signed = fingerprints(paths) | catalog["fingerprints"]
    for obj in (snap, route, inv, cover, terrain, frontier, coverage, data):
        signed |= obj["inputs"]
    excluded = {r["site"] for r in frontier["rows"]} | set(a.exclude)
    for path in a.avoid:
        report = read(path)
        excluded.update(r["site"] for r in report["rows"])
        signed |= report["inputs"] | fingerprints([path])
    donors, donor_evidence = witnesses(data, targets)
    if len(donors) < 12:
        raise ValueError("Require a bank of independently verified actual source grasps")
    signed |= donor_evidence
    parked, _, visits = past_evidence(list(map(Path, snap["runs"])), [])
    signed |= visits
    failed = defaultdict(list)
    for row in parked:
        if row["status"] in FAILURES:
            failed[row["site"]].append(row["park"]["pose"])

    source = Path(route["source"])
    world, vehicle, nav = source/"world.sdf", source/"vehicle.sdf", source/"rdk/nav2.yaml"
    floor, mesh, wheels = registered_mesh(world, vehicle)
    clearance = wheel_offset(vehicle)
    grid = Grid.read(Path(route["map"]))
    wood_p = Path(catalog["wood_cache"])
    forest = read(wood_p)
    wood = replace(grid, pixels=grid.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)[0])
    hull = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed |= fingerprints([world, vehicle, nav, floor, grid.path, grid.image_path, wood_p])
    require_hashes(signed)
    residual, peak, side = np.array(terrain["median"]), np.array(terrain["heldout_peak"]), terrain["bias"]["perturbation"]
    if side not in (0, 1) or np.any(peak[[2, 3, 4]] > HELD_LIMITS):
        raise ValueError("Use the accepted terrain model and the original arrival error gates")
    reach = cover["distal_length_m"]+cover["allowance_m"]
    pivot = np.array(cover["pivot_in_base"])
    samples, local = np.array(inv["samples"]), np.array([d["local"] for d in donors])
    anchors = [r["arc_m"] for r in inv["anchors"]]
    centre = cKDTree(samples[:, 1:3])
    max_ref = MAX_ROUTE_OFFSET_M+max(np.linalg.norm(local[:, :2], axis=1))+.16
    counts, available = Counter(), []
    for row in coverage["rows"]:
        site, tree = row["site"], row["tree"]
        if site in excluded or row["state"] not in ("native_tested_no_chain", "no_native_case_yet"):
            continue
        target, _ = stem_point(targets[site])
        locations = centre.query_ball_point(target[:2], max_ref)
        route_families = {}
        for i in sorted(locations, key=lambda i: np.linalg.norm(samples[i, 1:3]-target[:2])):
            arc, _, _, yaw = samples[i]
            route_families.setdefault((int(arc//2), round(yaw/.13)), samples[i])
        indices = sorted((i for i, d in enumerate(donors) if d["tree"] != tree), key=lambda i: abs(donors[i]["height"]-target[2]))[:12]
        variants = {}
        for arc, x, y, yaw in route_families.values():
            for turn in HEADINGS:
                poses = transfer_requests(target[:2], local[indices], yaw+turn, residual)
                gaps = np.linalg.norm(poses[:, :2]-[x, y], axis=1)
                for idx, pose, gap in zip(indices, poses.tolist(), gaps, strict=True):
                    if gap > MAX_ROUTE_OFFSET_M+.25:
                        continue
                    score = abs(donors[idx]["height"]-target[2])+.065*gap+.08*abs(turn)
                    key = identity(pose)
                    if key not in variants or score < variants[key][0]:
                        variants[key] = (score, pose, arc, idx)
        accepted = []
        for _, pose, arc, idx in sorted(variants.values(), key=lambda c: (c[0], c[2], c[3]))[:a.tries]:
            if any(same_park(pose, other) for other in failed[site]) or any(
                    same_park(pose, p["pose"]) for p in accepted):
                continue
            where = project(samples, arc, pose, anchors)
            if where is None:
                counts["outside_matching_route"] += 1
                continue
            try:
                nominal, expected, bounds = predicted_states(mesh, wheels, clearance, pose, residual)
            except ValueError:
                counts["wheel_support"] += 1
                continue
            predicted_grasp = Rotation.from_quat(expected[3:]).inv().apply(target-expected[:3])
            match = float(np.linalg.norm(predicted_grasp-local[idx]))
            clearance_result = admissible(pose, [nominal, expected, bounds[side]], pivot, target, reach, peak, grid, wood, hull)
            if clearance_result is None:
                counts["stock_wood_tilt_or_reach"] += 1
                continue
            donor = donors[idx]
            prior = [(donor["angle"], 4)] if donor["angle"] is not None else []
            accepted.append(dict(pose=pose, arc_m=where[0], route_offset_m=where[1], models=[nominal, expected, *bounds],
                                 rank_cost=match+.10*where[1], prior_stage_prefix=0, matched_tcp_m=match,
                                 donor=donor["site"], donor_receipt=donor["receipt"],
                                 angle_proposals=fresh_angles(prior, a.width)))
            if len(accepted) >= a.parks:
                break
        if accepted:
            available.append(dict(site=site, tree=tree, atlas_parks=sorted(accepted, key=lambda p:p["rank_cost"])))
        else:
            counts["no_supported_transfer_in_budget"] += 1
    require_hashes(signed)
    rows = choose_sites(available, a.limit)
    if not rows:
        raise ValueError("No demonstrator-derived stops passed original stock constraints")
    a.output.mkdir(parents=True, exist_ok=False)
    proposal = a.output/"ground_park_hypotheses.json"
    options = {r["site"]:r["atlas_parks"] for r in rows}
    save(proposal, dict(schema=SCHEMA, inputs=signed, bias=terrain["bias"], rows=rows, sites=list(options),
                        viable_sites=[r["site"] for r in available], donors=donors, vetoes=counts,
                        scope="Cross-tree transfer of observed fruit-in-base geometry. All new fruit need fresh native checks."))
    save(a.output/"coverage.json", cover | dict(inputs=signed | fingerprints([proposal]), rows=[
        r | dict(parks=options[r["site"]]) if r["site"] in options else r for r in cover["rows"]]))
    print(json.dumps(dict(donors=len(donors), viable=len(available), scheduled=len(rows), counts=counts)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("campaign", "snapshot", "terrain", "catalogue", "frontier", "coverage", "output"):
        p.add_argument("--"+field, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--avoid", type=lambda x: Path(x).resolve(), action="append", default=[])
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--limit", type=int, choices=range(1, 1025), default=48)
    p.add_argument("--parks", type=int, choices=range(1, 5), default=1)
    p.add_argument("--tries", type=int, choices=range(1, 81), default=36)
    p.add_argument("--width", type=int, choices=range(12, 41), default=20)
    run(p.parse_args())
