"""Revisit the complete original-route park lattice using measured 3D shoulder poses."""

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import MAX_MEASURED_GAP_M, SCHEMA as ARM
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE, lateral_parks
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_route import SCHEMA as INVENTORY
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "stock-orchard-measured-3d-park-atlas-v1"


def shoulder_positions(poses, measured, pivot):
    """Use the same local height and tilt estimate as isolated MoveIt preflight."""
    gaps, near = cKDTree(measured[:, :2]).query(poses[:, 1:3])
    attitudes = Rotation.from_quat(measured[:, 3:]).as_euler("xyz")[near]
    attitudes[:, 2] = poses[:, 3]
    bases = np.column_stack((poses[:, 1:3], measured[near, 2]))
    return bases + Rotation.from_euler("xyz", attitudes).apply(pivot), gaps


def park_key(pose):
    x, y, yaw = pose
    return tuple(round(v, 4) for v in (x, y, math.sin(yaw), math.cos(yaw)))


def alternatives(positions, indices, off, shoulders, grasp, stretch, gaps, old, limit):
    clear_dist = np.linalg.norm(shoulders[indices]-grasp, axis=1)
    # Under the unchanged rotary arm, favour useful reach reserve over the 2D radius alone.
    cost = (np.abs(clear_dist-.76*stretch) + .65*np.maximum(clear_dist-.90*stretch, 0.) +
            .18*np.abs(off[indices]) + .12*gaps[indices])
    chosen = []
    for rank in np.argsort(cost, kind="stable"):
        i = int(indices[rank])
        arc, *pose = positions[i].tolist()
        if park_key(pose) in old or any(
                math.dist(pose[:2], p["pose"][:2]) < .19 and
                abs(math.remainder(pose[2]-p["pose"][2], math.tau)) < .12 for p in chosen):
            continue
        chosen.append(dict(arc_m=arc, pose=pose, lateral_m=float(off[i]), sample_index=i,
                           spatial_shoulder_distance_m=float(clear_dist[rank]),
                           measurement_gap_m=float(gaps[i]), rank_cost=float(cost[rank])))
        if len(chosen) == limit:
            break
    return chosen


def shortlist(rows, limit):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "untested_candidate_poses":
            groups[(bool(r["prior_arm_tested_poses"]), r["sector"])].append(r)
    queues = {k: deque(sorted(rs, key=lambda r: (r["atlas_parks"][0]["rank_cost"], r["site"])))
              for k, rs in groups.items()}
    selected, deferred, trees = [], [], set()

    def take(retries, quota):
        chosen = 0
        active = [q for (retry, _), q in sorted(queues.items()) if retry == retries]
        while chosen < quota and any(active):
            for q in active:
                if chosen < quota and q:
                    r = q.popleft()
                    if r["tree"] in trees:
                        deferred.append(r)
                    else:
                        trees.add(r["tree"])
                        selected.append(r["site"])
                        chosen += 1

    take(False, limit-limit//5)
    take(True, min(limit-len(selected), limit//5))
    take(False, limit-len(selected))
    take(True, limit-len(selected))
    selected.extend(r["site"] for r in deferred[:limit-len(selected)])
    return selected


def run(campaign, coverage, ledger, reference, priors, out, limit, per_fruit):
    inventory, fixed = campaign/"route_fruit_inventory.json", campaign/"fixed_route.json"
    evidence, truth = reference/"verified_collection.json", reference/"nav_truth.jsonl"
    inv, route, cover, dataset, verified = map(read, (inventory, fixed, coverage, ledger, evidence))
    locked = inv["inputs"] | route["inputs"] | cover["inputs"] | dataset["inputs"] | verified["inputs"]
    locked |= fingerprints([inventory, fixed, coverage, ledger, evidence, truth, Path(__file__)])
    require_hashes(locked)
    source = {r["site"]: r for r in cover["rows"]}
    registered = {r["site"]: r for r in inv["rows"]}
    anchors = inv["anchors"]
    if ((inv["schema"], cover["schema"], dataset["schema"]) != (INVENTORY, COVERAGE, LEDGER) or
            set(source) != set(registered) or set(source) != set(dataset["sites"]) or len(source) != len(cover["rows"]) or
            cover["full_waypoints"] != anchors or [r["pose"] for r in anchors] != route["waypoints"] or
            any((s["tree"], s["socket_pose"]) != (registered[k]["tree"], registered[k]["socket_pose"])
                for k, s in source.items())):
        raise ValueError("Keep every original fruit anchor and the ordered native route")
    trace = read_trace(truth)
    if not verified["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23:
        raise ValueError("The height/tilt reference needs a physically completed 23-waypoint pass")

    tried, qualified = defaultdict(set), set()
    for prior in priors:
        report = read(prior)
        if report["schema"] != ARM:
            raise ValueError("Prior must be an original-route MoveIt pose audit")
        require_hashes(report["inputs"])
        locked |= report["inputs"] | fingerprints([prior])
        for row in report["results"]:
            if row["site"] not in registered or row["tree"] != registered[row["site"]]["tree"]:
                raise ValueError("An arm audit does not match the original tree and fruit")
            tried[row["site"]].update(park_key(p["park"]["pose"]) for p in row["parks"])
            if row["passing"]:
                qualified.add(row["site"])
    require_hashes(locked)

    nav = Path(route["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(route["map"]))
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    measured = np.asarray([r["pose"] for r in trace if r["permitted"]])
    positions, off = lateral_parks(inv["samples"], cover["lateral_offsets_m"])
    shoulders, gaps = shoulder_positions(positions, measured, cover["pivot_in_base"])
    stretch = cover["distal_length_m"]
    sockets = np.asarray([r["socket_pose"] for r in cover["rows"]], dtype=float)
    targets = sockets[:, :3]+Rotation.from_euler("xyz", sockets[:, 3:]).apply([0., 0., .02])
    groups = cKDTree(shoulders).query_ball_point(targets, stretch+cover["allowance_m"], return_sorted=True)
    needed = {i for group in groups for i in group if gaps[i] <= MAX_MEASURED_GAP_M}
    is_clear = np.zeros(len(positions), dtype=bool)
    for i in sorted(needed):
        is_clear[i] = grid.covers_footprint(positions[i, 1:], footprint)

    atlas, updated = [], []
    anchor_stations = [a["arc_m"] for a in anchors]
    for row, target, group in zip(cover["rows"], targets, groups, strict=True):
        site = row["site"]
        ix = np.asarray(group, dtype=int)
        options = alternatives(positions, ix[is_clear[ix]], off, shoulders, target, stretch, gaps, tried[site], per_fruit)
        status = ("captured_on_full_route" if dataset["sites"][site]["full_route"] else
                  "previous_arm_plan_pending_capture" if site in qualified else
                  "untested_candidate_poses" if options else
                  "no_new_clear_supported_pose_in_lattice")
        sector = int(np.searchsorted(anchor_stations, options[0]["arc_m"], side="right")) if options else None
        atlas.append(dict(site=site, tree=row["tree"], status=status, sector=sector,
                          prior_arm_tested_poses=len(tried[site]), candidate_estimates=len(ix),
                          clear_supported_poses=int(is_clear[ix].sum()), atlas_parks=options))
        updated.append(row | {"parks": options} if status == "untested_candidate_poses" else row)

    chosen = shortlist(atlas, limit)
    locked |= fingerprints([nav, grid.path, grid.image_path])
    require_hashes(locked)
    out.mkdir(parents=True, exist_ok=False)
    receipt = out/"park_atlas.json"
    summary = dict(fruit=len(atlas), lattice_poses=len(positions), footprint_checked=len(needed),
                   clear_poses=int(is_clear.sum()), status=Counter(r["status"] for r in atlas), next_batch=len(chosen))
    save(receipt, dict(schema=SCHEMA, inputs=locked, summary=summary, next_batch=chosen, sites=atlas,
         scope="Finite sampled positions, nearby measured tilt estimates and original raster only. "
               "An empty row does not rule out a fruit; no plan, pickup, or training credit is assigned."))
    save(out/"coverage.json", cover | dict(rows=updated, inputs=locked | fingerprints([receipt])))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).resolve()
    for key in ("campaign", "coverage", "ledger", "reference", "output"):
        p.add_argument("--"+key, type=path, required=True)
    p.add_argument("--prior", type=path, action="append", default=[])
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--per-fruit", type=int, default=6)
    args = p.parse_args()
    if min(args.limit, args.per_fruit) < 1:
        p.error("Use positive next-batch and per-fruit limits")
    run(args.campaign, args.coverage, args.ledger, args.reference, args.prior, args.output, args.limit, args.per_fruit)
