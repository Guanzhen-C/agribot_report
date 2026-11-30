"""Compare frozen harvest policies at enrolled stops in the unmodified software orchard."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml

from task_vla_wire import OVERVIEW_POSE
from . import catalog, collect, native_orchard_transfer as native, original_orchard_bulk_fit as bulk
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, displacement, footprint_rectangle, read, save
from .mobile_map import Grid


SCHEMA = "original-stock-camera-reserved-trees-v174"
SEED = 173861
ROLES = ("frozen", "expanded_native")


def freeze(training, out):
    p = bulk.plan(training)
    fit = training / "verified_standard_bulk.json"
    evaluation = read(fit)
    require_hashes(evaluation["inputs"])
    catalogue_path = Path(p["catalog"])
    c = read(catalogue_path)
    require_hashes(c["fingerprints"])
    source = Path(c["source"])
    m, _ = native.source_manifest(source)
    grid = Grid.read(source / "rdk/map.yaml")
    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    footprint = json.loads(nav["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
    aisle = footprint_rectangle(footprint, .035, 1.65, 1.65)
    anchors = next(Path(path) for path in c["fingerprints"] if path.endswith("/orchard_fruit_sites.json"))
    centers = [t["tree_center"] for t in read(anchors)["trees"]]
    sites = c["sites"]
    by_site = {r["site"]: r for r in sites}
    excluded = {r["tree"] for rows in (*p["training"].values(), p["native_regression"],
                                        p["park_regression"], p["tree_test"]) for r in rows}
    ordered = sorted(sites, key=lambda row: (digest(SEED,"tree",row["tree"]),digest(SEED,"fruit",row["site"])))
    seen, rows, screened = set(), [], []
    with patch.object(catalog, "PAPER_OVERVIEW_POSE", OVERVIEW_POSE):
        for item in ordered:
            site, tree = item["site"], item["tree"]
            x, y, z = item["socket_pose"][:3]
            if (tree in excluded or item["split"] != "test_unseen_tree" or not site.startswith("background_") or
                    not (0 <= x <= 42 and 29 <= y <= 36.8 and .52 <= z <= .82)):
                continue
            choices = [r for r in catalog.pose_candidates(item,sites,centers,footprint,.035)
                       if r["context"] and r["context"].startswith("background_") and
                       by_site[r["context"]]["tree"] not in excluded and grid.covers_footprint(r["park"],aisle)]
            screened.append(dict(site=site,tree=tree,coarse_candidates=len(choices)))
            if not choices or tree in seen:
                continue
            seen.add(tree)
            choice = choices[0]
            context = by_site[choice["context"]]
            for label, park in (("nominal",choice["park"]),("forward_065",displacement(choice["park"],.065))):
                target_uv, context_uv = (catalog.projection(r,park,.035) for r in (item,context))
                available = bool(target_uv and context_uv and abs(target_uv[0]-context_uv[0])>=44 and
                                 grid.covers_footprint(park,aisle))
                order = list(ROLES if len(rows)%2==0 else reversed(ROLES))
                rows.append(dict(id=f"tree{tree}_{site}_{label}",site=site,tree=tree,context=context["site"],
                                 context_tree=context["tree"],park=park,projected=[target_uv,context_uv],roles=order,
                                 status="enrolled" if available else "coarse_ineligible"))
    if len(seen) < 2:
        raise RuntimeError("Need independent original trees for the predeclared parked comparison")
    files = [catalogue_path, fit, anchors, Path(__file__), Path(collect.__file__),
             native.REPO/"experiments/apple_vision_rl/full_local.py"]
    weights = {role:evaluation["variants"][role] for role in ROLES}
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,source=str(source),wood_cache=c["wood_cache"],weights=weights,
         catalog=str(catalogue_path),source_route=m["route_sequence"],inputs=evaluation["inputs"]|c["fingerprints"]|fingerprints(files),
         excluded_trees=sorted(excluded),seed=SEED,screened=screened,stations=rows,
         scope="Geometry-only enrollment. Stock camera and source fruit coordinates; park-only, not ingress/egress. "
               "No station changes or model fitting after this file is created."))
    save(out/"seal.json",dict(inputs=fingerprints([out/"protocol.json"])))
    print(json.dumps(dict(trees=len(seen),coarse_screen=len(screened),stations=dict(Counter(r["status"] for r in rows)))),flush=True)


def check_scene(spec, row, directory):
    source = native.world(Path(spec["source"])/"world.sdf")
    live = native.world(directory/"world.sdf")
    m = read(directory/"rdk/mission.json")
    models = {x.get("name"):x for x in live.findall("model")}
    wanted = {row["site"], row["context"]}
    promoted = m["training_fruit_sites"]
    if (set(promoted.values())!=wanted or m["task_overview_pose"]!=list(OVERVIEW_POSE) or
            m["can_required_for_motion"] or m["hpm6750_enabled"]):
        raise RuntimeError("Requested stock camera or original fruit identity changed")
    original = source.find("model[@name='orchard_background_apples']/link")
    for name,site in promoted.items():
        a = original.find(f"visual[@name='{site}_apple']")
        if not a or list(map(float,a.findtext("pose").split()))!=list(map(float,models[name].findtext("pose").split())):
            raise RuntimeError("Promoted fruit did not preserve its source pose")
        for part in ("apple","stem"):
            original.remove(original.find(f"visual[@name='{site}_{part}']"))
    for name in (*promoted,"hil_ackermann"):
        live.remove(models[name])
    if native.originals(source)!=native.originals(live):
        raise RuntimeError("An original orchard object besides the enrolled render pair changed")


def episode(out, row, spec, role):
    import full_local as engine

    create = engine.prepare

    def prepare(src, folder, *args, **kwargs):
        result = create(src,folder,*args,**kwargs)
        check_scene(spec,row,folder)
        return result

    argv = [engine.__file__,"--source",spec["source"],"--output",str(out),"--arm-only","--paper-pair",
            row["site"],row["context"],"--park-pose",*map(str,row["park"]),"--test-offset-mm","0",
            "--training-wood-cache",spec["wood_cache"],"--vla-task-adapter",spec["weights"][role]]
    with patch.object(sys,"argv",argv), patch.object(engine,"PAPER_OVERVIEW_POSE",OVERVIEW_POSE), patch.object(engine,"prepare",prepare):
        engine.main()


def planned(out):
    require_hashes(read(out/"seal.json")["inputs"])
    spec = read(out/"protocol.json")
    if spec["schema"]!=SCHEMA:
        raise ValueError("Expected a frozen original orchard comparison")
    require_hashes(spec["inputs"])
    return spec


def compare(out, limit):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Use the research loopback domain 96")
    spec = planned(out)
    with collect.simulation_slot():
        attempted = 0
        for row in spec["stations"]:
            if row["status"]!="enrolled":
                continue
            for role in row["roles"]:
                run = out/row["id"]/role
                result = run.with_suffix(".json")
                if result.exists():
                    continue
                if attempted>=limit:
                    return
                run.parent.mkdir(parents=True,exist_ok=True)
                args = [sys.executable,"-u","-m",__spec__.name,"episode","--output",str(out),"--station",row["id"],"--role",role]
                with run.with_suffix(".log").open("x") as log:
                    child = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
                report = dict(role=role,station=row["id"],tree=row["tree"],site=row["site"],returncode=child.returncode,passed=False)
                try:
                    _, harvest, parked, actions = collect.verified_sequence(run,row["site"],child.returncode,teacher=False)
                    m = read(run/"mission.json")
                    expected = spec["inputs"][spec["weights"][role]]
                    if m["vla"]["adapter_sha256"]!=expected or m["physical_can"] is not False:
                        raise RuntimeError("A different controller was used")
                    model, = harvest["harvested"]
                    touch = native.event(harvest["events"],"stem_contacts_confirmed",model=model)
                    if any(not any(f"{model}::fruit::grasp_stem" in pair for _,pair in touch["contacts"][str(i)]) for i in (1,2)):
                        raise RuntimeError("Missing physical contact from both pads")
                    report.update(passed=True,measured_park=parked["base_in_world"],actions=actions)
                except (OSError,KeyError,RuntimeError,ValueError,StopIteration) as exc:
                    report["error"] = str(exc) or "Missing required evidence"
                save(result,report)
                print(json.dumps(report),flush=True)
                attempted += 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","compare","episode"))
    parser.add_argument("--output",type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument("--training",type=lambda x:Path(x).resolve())
    parser.add_argument("--limit",type=int,default=2)
    parser.add_argument("--station")
    parser.add_argument("--role",choices=ROLES)
    a=parser.parse_args()
    if a.mode=="freeze":
        freeze(a.training,a.output)
    elif a.mode=="compare":
        compare(a.output,a.limit)
    else:
        plan=planned(a.output)
        station, = [r for r in plan["stations"] if r["id"]==a.station and r["status"]=="enrolled"]
        episode(a.output/station["id"]/a.role,station,plan,a.role)
