"""Recover a visible three-tree cohort with independently checked original exits."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import os

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_departure_frontier import finish_plan, guide_candidates, materialize, native_leg
from .full_orchard_retimed_campaign import seal_empty_tray_frontier
from .full_orchard_retimed_plan import replay_setup
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1"):
        raise RuntimeError("Use the isolated, non-actuating Smac planner")
    fixed, inventory, config = [a.campaign/p for p in ("fixed_route.json","route_fruit_inventory.json","nav2_planning.yaml")]
    route, stock, drift, view, wood = map(read,(fixed,inventory,a.drift,a.visibility,a.wood))
    reference = {r["site"]:r for r in view["eligible_replay"]}
    candidates = a.left + [a.holdout,a.right]
    if (len(route["waypoints"])!=23 or [r["pose"] for r in stock["anchors"]] != route["waypoints"] or
            len(set(candidates)) != len(candidates) or not all(s in reference for s in candidates)):
        raise ValueError("Use distinct original preverified fruit and all 23 unchanged points")
    for s in candidates:
        if reference[s]["projected_roi"]["red_pixels"] < 200:
            raise ValueError("A previously verified visible original is required")
    nav = Path(route["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(route["map"]))
    low = replace(grid,pixels=grid.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)[0])
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    pins = view["inputs"] | route["inputs"] | stock["inputs"] | drift["inputs"] | fingerprints([
        Path(__file__),fixed,inventory,config,a.drift,a.visibility,a.wood,a.previous_checks,nav,grid.path,grid.image_path])
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    attempts, cache, accepted = [],{},None
    anchors = stock["anchors"]
    with contextmanager(planner)(grid,config,route["pose"],a.output) as query:
        for left in a.left:
            selected = (left,a.holdout,a.right)
            if len({reference[s]["tree"] for s in selected}) != 3:
                raise ValueError("Do not reuse a tree across train and test")
            runs = {Path(reference[s]["run"]) for s in selected}
            options, bound = replay_setup(sorted(runs),route,set(selected),drift["drift_samples"])
            if tuple(o["site"] for o in options) != selected:
                raise ValueError("Keep the original ordering of the replay sites")
            for item in options:
                item["tree"] = reference[item["site"]]["tree"]
            source = Path(options[0]["source"])/"nav_truth.jsonl"
            history = read_trace(source)
            if len(ordered_passages(history,route["waypoints"]))!=23:
                raise ValueError("Require a complete measured reference, not a failed approach")
            require_hashes(bound)
            pins |= bound | fingerprints([source])
            park = options[0]["park"]
            span = min(p["arc_m"] for p in anchors if p["arc_m"]>park["arc_m"])-park["arc_m"]-.15
            alternatives = guide_candidates(park["pose"],span,history,(grid,low),footprint)
            guides = list(dict.fromkeys(tuple(g) for g in alternatives))[:14]
            for guide in [options[0]["guide"],*map(list,guides)]:
                group = [options[0] | dict(guide=guide), *options[1:]]
                legs, ordered = materialize(anchors,group,grid,footprint)
                starts, previous, review = [route["pose"]],None,[]
                for i, leg in enumerate(legs):
                    target = leg["harvest"]
                    hint = previous["guide"] if previous else None
                    ident = (tuple(map(tuple,starts)),tuple(map(tuple,leg["goals"])),tuple(hint or ()),
                             tuple(target["pose"]) if target else (),i>0)
                    if ident not in cache:
                        cache[ident] = native_leg(query,starts,leg["goals"],(grid,low),footprint,
                            parking=target["pose"] if target else None,guide=hint,departure=i>0)
                    passed, details = cache[ident]
                    review.append(dict(leg=i+1,passed=passed,details=details))
                    if not passed:
                        break
                    if target:
                        previous = ordered[i]
                        starts = previous["starts"]
                attempts.append(dict(sites=selected,guide=guide,legs=review,accepted=passed))
                if passed:
                    accepted = selected,legs,ordered
                    break
            if accepted:
                break
    review = a.output/"checks.json"
    save(review,dict(inputs=pins,attempts=attempts))
    if not accepted:
        print("No three-tree visual cohort is natively safe under this guide sample budget",flush=True)
        return
    pins |= fingerprints([review])
    require_hashes(pins)
    names, legs, group = accepted
    plan = finish_plan(a.output/"selected",legs,group,route,drift["bias"],pins)
    frontier = a.output/"native_frontier.json"
    save(frontier,dict(inputs=pins,passes=[dict(plan=str(plan),sites=names,inputs=fingerprints([plan]))]))
    replay = seal_empty_tray_frontier(frontier,a.output/"empty_tray")
    save(a.output/"ready_visual.json",dict(train=[names[0],names[2]],holdout=names[1],
        frontier=str(replay),inputs=fingerprints([replay,review]),
        scope="Exact native route evidence only; no new model or harvest implied."))
    print(json.dumps(dict(train=[names[0],names[2]],holdout=names[1],replay=str(replay))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign","visibility","drift","wood","previous-checks","output"):
        p.add_argument("--"+arg,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--left",action="append",required=True)
    p.add_argument("--holdout",required=True)
    p.add_argument("--right",required=True)
    run(p.parse_args())
