"""Screen unchanged branch geometry across alternate in-stem contact points."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

from .anchored_reach import planning_session
from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM, local_fruit
from .full_orchard_axial_capture import DEFAULT_M, STAGE_PASS, eligible_choices, inside_stem
from .full_orchard_ground_parks import SCHEMA as GROUND
from .full_orchard_grouped_parks import round_interleave
from .joint_stations import read, save
from .park_reach_search import Wood


DEPTHS = (.012, .016, .009, .025, .031)
AZIMUTHS = (0., -.72, .72, -1.38, 1.38, -1.94, 1.94)
ELEVATIONS = (-.34, -.12, .18, .44)


def positions(stem_m, history):
    prior = [float(row["depth_m"]) for row in history if row.get("checked_endpoint")]
    options = list(dict.fromkeys([*prior, *(round(d+delta, 4) for d in prior for delta in (-.003, .003)), *DEPTHS]))
    return [d for d in options if d != DEFAULT_M and inside_stem(d, stem_m)][:5]


def directions(history):
    old = [tuple(angle) for row in history for angle in row.get("checked_endpoint", [])]
    neighbourhood = [tuple(round(v, 4) for v in (a+da, e+de)) for a,e in old
                     for da,de in ((0., 0.), (-.12, 0.), (.12, 0.), (0., -.14), (0., .14))]
    return list(dict.fromkeys([*neighbourhood, *product(AZIMUTHS, ELEVATIONS)]))


def select_sites(ground, raw, completed, focus):
    results = {r["site"]:r for r in raw["results"]}
    regions = {}
    for site in ground["sites"]:
        detail = results[site]
        if site in completed or detail["passing"]:
            continue
        for old in detail["parks"]:
            if old["state"] == "stow_collision":
                continue
            park = old["park"]
            prefix = max((sum(v==1 for v in r["nominal"]["labels"]) for r in old["checked"]), default=0)
            priority = (site not in focus, -prefix, park["rank_cost"], site)
            regions.setdefault(int(park["arc_m"]//75), []).append((priority, site, park))
    for group in regions.values():
        group.sort(key=lambda r: r[0])
    found, seen = [], set()
    for _, site, park in round_interleave(regions):
        if site in seen:
            continue
        seen.add(site)
        found.append((site, park))
    return found


def inspect(oracle, configure, park, side, stem_m, history):
    from .chain_oracle import NoPlan, SCREEN_IK_SEC, frame_at_grasp

    nominal, expected, early, late = park["models"]
    bases = (nominal, expected, (early,late)[side])
    choices, variants = [], []
    for depth in positions(stem_m, history):
        visible = directions([r for r in history if abs(r["depth_m"]-depth) <= .006])
        checks = []
        for base in bases:
            configure(base,depth)
            if not oracle.start_valid:
                visible = []
                break
            previous = oracle.ik_sec
            oracle.ik_sec = SCREEN_IK_SEC
            try:
                passed = []
                for azimuth,elevation in visible:
                    try:
                        _,rotation = frame_at_grasp(oracle.grasp,oracle.shoulder,oracle.stem,azimuth,elevation)
                        oracle.ik(oracle.grasp,rotation,oracle.start)
                        passed.append((azimuth,elevation))
                    except NoPlan:
                        continue
            finally:
                oracle.ik_sec = previous
            checks.append(passed)
            if not passed:
                break
            visible = passed
        variants.append(dict(depth_m=depth,short_ik_by_pose=checks))
        if not checks or not checks[0]:
            continue
        order = list(dict.fromkeys([*checks[-1], *checks[0]]))
        for angle in order[:5]:
            observed = []
            for i, base in enumerate(bases):
                configure(base,depth)
                evidence = oracle.check(*angle)
                observed.append(dict(base_index=i)|evidence)
                if evidence["labels"] != STAGE_PASS:
                    break
            checked = len(observed)==3 and all(r["labels"]==STAGE_PASS for r in observed)
            choices.append(dict(depth_m=depth,angle=angle,stages=observed,passed=checked))
            if checked:
                break
        if eligible_choices(choices,stem_m) is not None:
            break
    return choices, variants


def run(geometry, arm, pilot, receipt, catalogue, out, limit, origins):
    paths = (geometry, arm, pilot, receipt, catalogue)
    ground, old, measured, snapshot, cat = map(read,paths)
    ledger = Path(snapshot["ledger"])
    data = read(ledger)
    if (ground["schema"] != GROUND or old["schema"] != ARM or old["basis"] != GROUND or
            Path(cat["source"]).resolve() not in {Path(p).parent for p in ground["inputs"] if Path(p).name=="world.sdf"} or
            any(old["inputs"].get(k)!=v for k,v in fingerprints([geometry]).items())):
        raise ValueError("Use the exact signed original orchard parks and their prior arm evidence")
    side = ground["bias"]["perturbation"]
    if side not in (0,1):
        raise ValueError("Unknown arrival direction")
    confirmed = {s for s,r in data["sites"].items() if r["full_route"]} | set(origins)
    prior = {r["site"]:r["frames"] for r in measured["results"]}
    focus = {s for s,rows in prior.items() if any(r.get("checked_endpoint") for r in rows)}
    locations = {r["site"]:r for r in cat["sites"]}
    original = {r["site"]:r for r in ground["rows"]}
    selected = select_sites(ground,old,confirmed,focus)[:limit]
    if not selected or any(park not in original[site]["atlas_parks"] or locations[site]["tree"] != original[site]["tree"]
                           for site,park in selected):
        raise ValueError("The proposed axial sweep has no intact original fruit/park roster")
    wood = Path(cat["wood_cache"])
    pins = ground["inputs"]|old["inputs"]|measured["inputs"]|snapshot["inputs"]|data["inputs"]|cat["fingerprints"]
    pins |= fingerprints([*paths,ledger,wood,Path(__file__),Path(__file__).with_name("full_orchard_axial_capture.py")])
    require_hashes(pins)
    forest, actors = Wood(read(wood)), set(old["actor_sites"])
    out.mkdir(parents=True,exist_ok=False)
    protocol=out/"protocol.json"
    save(protocol,dict(inputs=pins,sites=[site for site,_ in selected],side=side,depths=DEPTHS,angles=[AZIMUTHS,ELEVATIONS],
        scope="Unchanged object and contact meshes. Terminal quick checks are ordering only; no simulated capture."))
    paths = [protocol]
    results = []
    with planning_session(out,cat) as oracle:
        for site,park in selected:
            def configure(base,depth):
                xyz,faces=forest.near(base)
                oracle.configure(base,xyz,faces.tolist(),local_fruit(cat["sites"],site,base,actors),site)
                oracle.grasp=oracle.grasp+(depth-DEFAULT_M)*oracle.stem

            stem = locations[site]["stem_m"]
            checks,screen = inspect(oracle,configure,park,side,stem,prior.get(site,[]))
            passed = eligible_choices(checks,stem)
            results.append(dict(site=site,park=park,checks=checks,screen=screen))
            path=out/f"{site}.json"
            save(path,results[-1]); paths.append(path)
            print(json.dumps(dict(site=site,terminal_poses=sum(bool(x["short_ik_by_pose"] and x["short_ik_by_pose"][0]) for x in screen),
                                  admitted=passed)),flush=True)
    require_hashes(pins)
    summary=Counter("common_chain" if any(c["passed"] for c in r["checks"]) else "unresolved" for r in results)
    save(out/"evidence.json",dict(inputs=pins|fingerprints(paths),results=results,summary=summary))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "arm", "pilot", "receipt", "catalogue", "output"):
        cli.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    cli.add_argument("--limit",type=int,choices=range(1,49),default=24)
    cli.add_argument("--exclude",action="append",default=[])
    a=cli.parse_args()
    run(a.geometry,a.arm,a.pilot,a.receipt,a.catalogue,a.output,a.limit,a.exclude)
