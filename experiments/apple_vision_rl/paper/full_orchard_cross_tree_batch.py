"""Join independently screened original fruit into checked multi-stop drives."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_axial_capture import DEFAULT_M, STAGE_PASS, eligible_choices
from .full_orchard_collect import load_plan
from .full_orchard_departure_frontier import departure_starts, finish_plan, materialize, native_leg, pack
from .full_orchard_empty_tray_batch import POLICY, batch_sites
from .full_orchard_guarded_frontier import inspect_receipt
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


def signed_option(record, screened, target, offered, receipt, start, drift):
    site, park, bases = record["site"], record["park"], record["park"]["models"][:3]
    match = [(i, pose, STAGE_PASS) for i, pose in enumerate(bases)]
    chains = [c for c in record["checks"] if c["passed"] and
              [(z["base_index"],z["base"],z["labels"]) for z in c["stages"]] == match]
    if (len(bases) != 3 or not chains or park not in offered["atlas_parks"] or
            not site == target["site"] == screened["site"] == offered["site"] or target["tree"] != offered["tree"] or
            park["donor"] != screened["donor"] or chains[0]["depth_m"] != park["depth_m"]):
        raise ValueError(f"The native arm chain is not the screened original park: {site}")
    detail = screened["details"]
    inbound, outbound = detail["ingress"][-1], detail["departure"][-1]
    starts = departure_starts(park,bases,drift)
    for checks, expected in ((inbound["tests"],[start]),(outbound["tests"],starts)):
        if (sorted(tuple(x["start"]) for x in checks) != sorted(map(tuple,expected)) or
                not all(x["accepted"] and x["native"]["accepted"] for x in checks)):
            raise ValueError(f"Missing native route evidence for one or more starts: {site}")
    depth = None
    if park["depth_m"] != DEFAULT_M:
        grasp = eligible_choices(chains,target["stem_m"])
        if grasp is None or grasp["depth_m"] != park["depth_m"]:
            raise ValueError(f"The screened stem depth is not independently certified: {site}")
        depth = grasp | dict(angles=[list(p) for p in grasp["angles"]],tree=target["tree"],park=park,receipt=str(receipt))
    return dict(site=site,tree=target["tree"],park=park,bases=bases,depth=depth,
                hints=[dict(angle=chains[0]["angle"],checked_base=bases[0])],
                lead_m=inbound["length_m"],guide=outbound["guide"],starts=starts)


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1"):
        raise RuntimeError("Use the local research planner only")
    fixed, inventory, config = (a.campaign/p for p in ("fixed_route.json","route_fruit_inventory.json","nav2_planning.yaml"))
    candidates, receipt, screened = (a.scan/p for p in ("native_candidates.json","native/evidence.json","route_checks.json"))
    route, stocks, geometry, native, screens, catalogue, drift = map(read,
        (fixed,inventory,candidates,receipt,screened,a.catalogue,a.drift))
    head, _, _, accepted = inspect_receipt(a.snapshot)
    EXCLUDED = {site for site,_ in accepted.values()} | set(a.reserve)
    offered = {r["site"]:r for r in geometry["rows"]}
    arm = {r["site"]:r for r in native["results"]}
    target = {r["site"]:r for r in catalogue["sites"]}
    rows = {r["site"]:r for r in screens["checks"]}
    identity = lambda items:{r["site"]:(r["tree"],r["socket_pose"]) for r in items}
    if (len(target) != 1016 or identity(target.values()) != identity(stocks["rows"]) or route["source"] != catalogue["source"]
            or not len(route["waypoints"]) == 23 or [r["pose"] for r in stocks["anchors"]] != route["waypoints"] or
            not offered.keys() == arm.keys() == rows.keys() or len(rows) != len(screens["checks"]) or drift["bias"]["perturbation"] != 0):
        raise ValueError("Only the completely screened original fruit roster and immutable 23-point route are eligible")
    nav = Path(route["source"])/"rdk/nav2.yaml"
    wood = Path(catalogue["wood_cache"])
    grid, forest = Grid.read(Path(route["map"])), read(wood)
    fp = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    low = replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    pins = head["inputs"] | screens["inputs"] | native["inputs"] | geometry["inputs"] | catalogue["fingerprints"]
    pins |= fingerprints([Path(__file__),fixed,inventory,config,candidates,receipt,screened,a.catalogue,a.drift,
                         a.snapshot,nav,wood,grid.path,grid.image_path])
    require_hashes(pins)
    ready = [signed_option(arm[s],r,target[s],offered[s],receipt,route["pose"],drift["drift_samples"])
             for s,r in rows.items() if r["state"] == "native_both_qualified" and s not in EXCLUDED]
    ready.sort(key=lambda option:(option["guide"] is not None,option["park"]["arc_m"]))
    a.output.mkdir(parents=True,exist_ok=False)
    route_checks, batches, cache = [],{},{}
    with contextmanager(planner)(grid,config,route["pose"],a.output) as query:
        def check(group):
            legs, ordered = materialize(stocks["anchors"],group,grid,fp)
            sites = tuple(p["site"] for p in ordered)
            starts, guide = [route["pose"]],None
            checks, passed = [],True
            for i, leg in enumerate(legs):
                stop = leg["harvest"]
                key = (tuple(map(tuple,starts)),tuple(map(tuple,leg["goals"])),tuple(guide or ()),bool(stop),i>0)
                if key not in cache:
                    cache[key] = native_leg(query,starts,leg["goals"],(grid,low),fp,
                                            parking=stop["pose"] if stop else None,guide=guide,departure=i>0)
                passed, tests = cache[key]
                checks.append(dict(leg=i+1,accepted=passed,tests=tests))
                if not passed:
                    break
                if stop:
                    starts, guide = ordered[i]["starts"], ordered[i]["guide"]
            route_checks.append(dict(sites=sites,accepted=passed,checks=checks))
            if passed:
                batches[sites] = legs
            return passed

        groups, left = pack(ready,3,check)
    evidence = a.output/"grouped_route_checks.json"
    save(evidence,dict(inputs=pins,route_checks=route_checks,unpacked=[p["site"] for p in left],reserved=sorted(a.reserve)))
    pins |= fingerprints([evidence])
    plans = []
    for i, group in enumerate(groups,1):
        group.sort(key=lambda p:p["park"]["arc_m"])
        order = tuple(p["site"] for p in group)
        directory = a.output/f"pass_{i:03d}"
        plan = finish_plan(directory,batches[order],group,route,drift["bias"],pins)
        if len(group)>1:
            spec, sites = load_plan(plan,allow_unloading=True)
            packed = spec | dict(empty_tray_policy=POLICY,inputs=spec["inputs"] | fingerprints([plan]))
            if batch_sites(packed) != sites:
                raise ValueError("Witnessed unloading must preserve the exact site order")
            plan = directory/"capture_empty_tray.json"
            save(plan,packed)
        plans.append(dict(plan=str(plan),sites=order,inputs=fingerprints([plan])))
    save(a.output/"frontier.json",dict(inputs=pins,passes=plans,scope="Grouped native preflight, not yet physical route data."))
    print(json.dumps(dict(qualified=len(ready),batches=[r["sites"] for r in plans],unpacked=len(left))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign","scan","snapshot","catalogue","drift","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--reserve",action="append",default=[])
    run(p.parse_args())
