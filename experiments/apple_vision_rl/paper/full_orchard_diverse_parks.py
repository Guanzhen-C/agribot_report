"""Enumerate spatially distinct untested approaches in the unchanged orchard."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_clearance_retarget import identity, project
from .full_orchard_ground_parks import HELD_LIMITS, SCHEMA as GROUND, admissible, predicted_states
from .full_orchard_grouped_parks import round_interleave
from .full_orchard_offlane_recovery import MAX_ROUTE_OFFSET_M
from .full_orchard_rolling_campaign import same_park
from .full_orchard_teacher_hints import past_evidence
from .full_orchard_tool_parks import shoulder_command
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_tool_clearance import SCHEMA as TOOL, approach_frames
from .park_reach_search import wheel_offset
from .terrain_replay import registered_mesh


def diverse(options):
    bins = {}
    for item in sorted(options, key=lambda v: v[0]):
        _, q, *_ = item
        key = (round(q[0]/.22), round(q[1]/.22), round(math.sin(q[2])/.18), round(math.cos(q[2])/.18))
        bins.setdefault(key, []).append(item)
    return round_interleave(dict(enumerate(bins.values())))


def nominations(options, past, budget):
    seen = set()
    for item in diverse(options):
        pose = item[1]
        key = identity(pose)
        if key in seen or any(same_park(pose, old) for old in past):
            continue
        if len(seen) >= budget:
            return
        seen.add(key)
        yield item


def options_for(choices, target, centers, rays, stem, families, pivot, residual):
    options = {}
    for (depth, _, elevation), center, ray in zip(choices, centers, rays, strict=True):
        direction = ray-ray.dot(stem)*stem
        bearing = math.atan2(direction[1], direction[0])
        for (arc, x, y, yaw), turn, lateral, distance in product(
                families, (0.,-.12,.12,-.23,.23), (0.,-.30,.30,-.55,.55,-.82,.82), (.28,.36,.45,.54,.61)):
            q = shoulder_command(center, bearing+lateral, distance, yaw+turn, pivot, residual)
            delta = math.dist(q[:2], [x,y])
            if delta > MAX_ROUTE_OFFSET_M+.18:
                continue
            score = .28*abs(distance-.39)+.12*abs(lateral)+.08*abs(turn)+.11*abs(elevation+.20)+.085*delta
            key = identity(q)
            if key not in options or score < options[key][0]:
                options[key] = score, q, float(arc), float(depth), ray.tolist(), (target+depth*stem).tolist()
    return options.values()


def run(a):
    root = a.campaign
    fixed, inventory = root/"fixed_route.json", root/"route_fruit_inventory.json"
    coverage = root/"stow_ranked_candidate_queue/preferred_coverage.json"
    prior = [a.atlas, a.terrain, a.catalogue, a.snapshot, fixed, inventory, coverage, *a.previous]
    atlas, terr, cat, snap, route, inv, cover, *previous = map(read, prior)
    ledger = Path(snap["ledger"])
    data = read(ledger)

    def ids(rows):
        return {r["site"]: (r["tree"], r["socket_pose"]) for r in rows}

    stock = ids(inv["rows"])
    if (terr["schema"] != GROUND or atlas["schema"] != TOOL or len(route["waypoints"]) != 23 or
            [r["pose"] for r in inv["anchors"]] != route["waypoints"] or inv["anchors"] != cover["full_waypoints"] or
            stock != ids(cat["sites"]) or stock != ids(atlas["records"]) or stock != ids(cover["rows"]) or
            stock.keys() != data["sites"].keys() or not set(a.site) <= stock.keys() or
            atlas["world_source"] != route["source"] or Path(cat["source"]).resolve() != Path(route["source"]).resolve()):
        raise ValueError("The original route, stock orchard and all registered fruit identities must match")
    if any(p["schema"] != GROUND for p in previous):
        raise ValueError("Previously nominated choices must be original terrain-backed park receipts")
    pins = fingerprints([*prior, ledger, Path(__file__), Path(shoulder_command.__code__.co_filename)]) | cat["fingerprints"]
    for value in (atlas, terr, route, inv, cover, snap, data, *previous):
        pins |= value["inputs"]
    visits, _, raw = past_evidence(list(map(Path, snap["runs"])), [])
    pins |= raw
    past = defaultdict(list)
    for visit in visits:
        past[visit["site"]].append(visit["park"]["pose"])
    for report in previous:
        for row in report["rows"]:
            if stock[row["site"]][0] != row["tree"]:
                raise ValueError("A previous parking proposal changed fruit identity")
            past[row["site"]].extend(p["pose"] for p in row["atlas_parks"])

    source = Path(route["source"])
    world, model, nav = source/"world.sdf", source/"vehicle.sdf", source/"rdk/nav2.yaml"
    floor, mesh, wheels = registered_mesh(world, model)
    gap = wheel_offset(model)
    original = Grid.read(Path(route["map"]))
    brush = Path(cat["wood_cache"])
    wood = read(brush)
    trees = replace(original, pixels=original.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    params = yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
    hull = json.loads(params["footprint"])
    pins |= fingerprints([world,model,nav,floor,brush,original.path,original.image_path])
    require_hashes(pins)

    residual, peak = np.asarray(terr["median"]), np.asarray(terr["heldout_peak"])
    if terr["bias"]["perturbation"] != 0 or (peak[[2,3,4]] > HELD_LIMITS).any():
        raise ValueError("Use verified original ground geometry and measured arrival bounds")
    pivot = np.asarray(cover["pivot_in_base"])
    reach = cover["distal_length_m"]+cover["allowance_m"]
    samples = np.asarray(inv["samples"])
    index = cKDTree(samples[:,1:3])
    anchors = [r["arc_m"] for r in inv["anchors"]]
    search = set(a.site) if a.site else stock.keys()
    offered, counts = [], Counter()
    for row in atlas["records"]:
        site = row["site"]
        if site not in search or data["sites"][site]["full_route"]:
            continue
        if not row["candidates"]:
            counts["no_static_tool_direction"] += 1
            continue
        counts["uncollected_tool_direction_available"] += 1
        target = np.array(row["socket_pose"][:3])
        close = index.query_ball_point(target[:2], MAX_ROUTE_OFFSET_M+reach+.35)
        families = {}
        for i in sorted(close, key=lambda i: math.dist(samples[i,1:3],target[:2])):
            arc, _, _, yaw = samples[i]
            families.setdefault((int(arc//2.5), round(math.sin(yaw)/.22), round(math.cos(yaw)/.22)), samples[i])
        centers, _, rays, stem = approach_frames(row["socket_pose"],row["candidates"])
        choices = options_for(row["candidates"],target,centers,rays,stem,families.values(),pivot,residual)
        parks = []
        for score, q, arc, depth, ray, grasp in nominations(choices, past[site], a.budget):
            counts["distinct_parks_checked"] += 1
            route_pose = project(samples,arc,q,anchors)
            if route_pose is None or any(same_park(q,p["pose"]) for p in parks):
                continue
            try:
                nominal, predicted, bounds = predicted_states(mesh,wheels,gap,q,residual)
            except ValueError:
                continue
            if admissible(q,[nominal,predicted,bounds[0]],pivot,grasp,reach,peak,original,trees,hull) is None:
                continue
            parks.append(dict(arc_m=route_pose[0],pose=q,route_offset_m=route_pose[1],models=[nominal,predicted,*bounds],
                              rank_cost=score,depth_m=depth,direction_world=ray))
            if len(parks) == a.parks:
                break
        if parks:
            offered.append(dict(site=site,tree=row["tree"],atlas_parks=parks))
        else:
            counts["no_distinct_stock_park_in_budget"] += 1
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"ground_park_hypotheses.json", dict(schema=GROUND,inputs=pins,bias=terr["bias"],
         sites=[p["site"] for p in offered],rows=offered,counts=counts,scope="Diverse finite stock parking proposals, not pickups or infeasibility."))
    print(json.dumps(dict(counts=counts,sites=len(offered),parks=sum(len(p["atlas_parks"]) for p in offered))),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for key in ("campaign", "atlas", "terrain", "catalogue", "snapshot", "output"):
        parser.add_argument("--"+key,type=path,required=True)
    parser.add_argument("--previous",type=path,action="append",default=[])
    parser.add_argument("--site",action="append",default=[])
    parser.add_argument("--budget",type=int,choices=range(1,513),default=132)
    parser.add_argument("--parks",type=int,choices=range(1,5),default=3)
    run(parser.parse_args())
