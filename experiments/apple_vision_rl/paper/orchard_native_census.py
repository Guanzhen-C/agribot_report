"""Freeze unused natural tree identities, then screen multiple fruits mechanically."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import WOOD_BAND, digest, footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_native_prospective import SCHEMA as ADMISSION
from .orchard_pose_transport import stations, verified_templates
from .park_reach_search import Wood, model_pose, park_residual, wheel_offset
from .terminal_view_plan import SCHEMA as MECHANICS, plan_one
from .terrain_replay import registered_mesh


SCHEMA = "native-all-unenrolled-trees-v1"
SEED = 2026112137
HEIGHT_RANGE_M = (.38,1.10)
MAX_EXACT_PARKS_PER_FRUIT = 4


def registry(catalogue, before, optical_test, terminal, broad):
    all_used = (set(before["excluded"])|{r["tree"] for r in before["targets"]}|
                {t for label in ("training_trees","test_trees") for t in optical_test[label]}|
                {t for label in ("fit_trees","threshold_trees","test_trees") for t in terminal[label]})
    exposure = broad["exposure"]
    detector = set(exposure["detector_labels"])|set(exposure["detector"])
    fruit = defaultdict(list)
    for s in catalogue["sites"]:
        t = s["tree"]
        if t not in all_used and s["site"].startswith("background_"):
            z = s["socket_pose"][2]
            fruit[t].append(dict(site=s["site"],z=z,admissible_height=HEIGHT_RANGE_M[0]<=z<=HEIGHT_RANGE_M[1]))
    return [dict(tree=t,split="test",stratum="detector_only" if t in detector else "not_in_detector_labels",
                 previous_wrist_collection=False,fruits=sorted(fruit[t],key=lambda s:(abs(s["z"]-.675),
                            digest(SEED,"fruit",s["site"]))))
            for t in sorted(fruit,key=lambda tree:digest(SEED,"tree",tree))], sorted(all_used)


def body_calibration(scope, baseline, ground, wheels, offset, items):
    grouped = defaultdict(list)
    updates, files = [], {}
    for path,key in ((scope,"mobile"),(baseline,"motion")):
        info = read(path)
        require_hashes(info["inputs"])
        files |= fingerprints([path])
        for r in info["runs" if key=="mobile" else "results"]:
            run = Path(r["view"]["directory"])
            h = run/"harvest.json"
            if not h.is_file():
                continue
            events = read(h)["events"]
            arrived = unique(events,"paper_parking_observed")
            if arrived is None:
                continue
            files |= fingerprints([h])
            body = arrived["base_in_world"]
            park = arrived["requested_xy_yaw"]
            measured = park_residual(ground,wheels,offset,park,body)
            t = r["tree"]
            grouped[t].append(dict(run=str(run),residual=measured))
            if r[key]["full_task"]:
                initial = next(v for v in events if v["event"]=="chain_candidate_verified" and v["labels"]==[1]*4)
                site = r[key]["binding"]["site"]
                point = np.asarray(items[site]["socket_pose"][:3])-body[:3]
                local = Rotation.from_quat(body[3:]).inv().apply(point)
                updates.append(dict(tree=t,site=site,socket_in_base=local.tolist(),angle=initial["angle"],park=park))
    if len(grouped)<3 or not updates:
        raise ValueError("Retain multiple actual arrival profiles, not one convenient park")
    # Weigh each parked tree equally, not each repeat.
    centers = [np.median([v["residual"] for v in group],axis=0) for group in grouped.values()]
    middle = np.median(centers,axis=0).tolist()
    return middle,dict(grouped),updates,files


def freeze(output, catalogue, prior_native, broad, fitted, terminal, old_mechanics, scope, baseline, map_path):
    cat, previous, v28, optical, head, mp = map(read,(catalogue,prior_native,broad,fitted,terminal,map_path))
    require_hashes(cat["fingerprints"]|previous["inputs"]|v28["inputs"]|optical["inputs"]|head["inputs"])
    rows, excluded = registry(cat,previous,optical,head,v28)
    if not rows:
        raise ValueError("No new native tree remains in the registered world")
    weights = {k:v for k,v in optical["inputs"].items() if Path(k).name.startswith("vision_plain_")}
    if len(weights)!=3:
        raise ValueError("The original frozen projected scorer is required")
    source = Path(cat["source"])
    mesh_path, ground, wheels = registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    offset = wheel_offset(source/"vehicle.sdf")
    index = {s["site"]:s for s in cat["sites"]}
    nominal,calibration,templates,hist = body_calibration(scope,baseline,ground,wheels,offset,index)
    old = read(old_mechanics)
    require_hashes(old["inputs"])
    donors = [*verified_templates(old,cat),*templates]
    raster = Grid.read(Path(mp["full_map"]))
    require_hashes({str(raster.path):mp["map_yaml_sha256"],str(raster.image_path):mp["map_image_sha256"]})
    hull = footprint_rectangle(previous["footprint"],previous["padding_m"])
    wood_path = Path(cat["wood_cache"])
    wood = read(wood_path)
    altered,_ = raster.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
    grid = replace(raster,pixels=altered)
    output.mkdir(exist_ok=False,parents=True)
    files = (hist|weights|fingerprints([Path(__file__),catalogue,prior_native,broad,fitted,terminal,
                    old_mechanics,scope,baseline,map_path,mesh_path,wood_path,raster.path,raster.image_path]))
    plan = output/"census.json"
    save(plan,dict(schema=SCHEMA,inputs=files,seed=SEED,excluded=excluded,catalogue=str(catalogue),
                   checkpoints=weights,terminal_head=str(terminal),rows=rows,donors=donors,
                   measured_arrivals=calibration,median_body_residual=nominal,nominal_height_band=HEIGHT_RANGE_M,
                   padding_m=previous["padding_m"],footprint=previous["footprint"],radius_m=previous["radius_m"],
                   scope="Entire remaining native tree cohort, no new imagery or policy outcome during registration. "
                         "Consistent geometry-only per-tree nominated fruit order frozen before arm screening."))
    frozen = files|fingerprints([plan])
    items = []
    cases = output/"exact_crops"
    cases.mkdir()
    arrival = lambda p:model_pose(ground,wheels,offset,p,nominal)
    for tree in rows:
        alternatives = []
        for fruit in tree["fruits"]:
            label = fruit["site"]
            if not fruit["admissible_height"]:
                alternatives.append(fruit|dict(geometry_status="outside_nominal_height_band",stations=[]))
                continue
            starts,stats = stations(index[label],donors,grid,previous["footprint"],previous["padding_m"],arrival)
            passed,decisions = [],[]
            for i,s in enumerate(starts):
                raw = raster.crop_route([s["ingress"]["selected"]["path"][0],s["park"],s["egress"]["selected"]["path"][-1]],
                                        cases/f"{label}_{i:02d}")
                local = Grid.read(Path(raw["research_yaml"]))
                pixels,_ = local.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
                pixels.save(local.image_path)
                local = replace(local,pixels=pixels)
                proved = {phase:blocked_segment(local,s[phase]["selected"]["path"],hull) for phase in ("ingress","egress")}
                receipt = fingerprints([local.path,local.image_path])
                frozen |= receipt
                decisions.append(dict(index=i,veto=proved,map=receipt))
                if not any(proved.values()) and len(passed)<MAX_EXACT_PARKS_PER_FRUIT:
                    passed.append(s|dict(nominated_index=i))
            alternatives.append(fruit|dict(geometry_status="ready" if passed else "no_exact_safe_parking_route",
                        stations=passed,nominated=len(starts),counts=stats,crop_checks=decisions))
        items.append(tree|dict(fruits=alternatives))
        print(json.dumps(dict(tree=tree["tree"],fruits=len(alternatives),clear=sum(bool(f["stations"]) for f in alternatives))),flush=True)
    save(output/"nominations.json",dict(schema=SCHEMA,inputs=frozen,rows=items))


def screen(root):
    from .anchored_reach import planning_session

    p,q = root/"census.json",root/"nominations.json"
    cfg,nomination = read(p),read(q)
    require_hashes(cfg["inputs"]|nomination["inputs"])
    catalogue = Path(cfg["catalogue"])
    cat = read(catalogue)
    require_hashes(cat["fingerprints"])
    woods = Path(cat["wood_cache"])
    forest = Wood(read(woods))
    directory = root/"arm_screen"
    directory.mkdir()
    rows,files,stages = [],[],[]
    with planning_session(directory,cat) as oracle:
        for desc in nomination["rows"]:
            common = {k:desc[k] for k in ("tree","split","stratum","previous_wrist_collection")}
            t = desc["tree"]
            tried = []
            elected = None
            for f in desc["fruits"]:
                candidate = common|dict(site=f["site"],stations=f["stations"])
                if elected is not None or not f["stations"]:
                    tried.append(dict(site=f["site"],status="after_first_qualified" if elected else f["geometry_status"]))
                    continue
                path = directory/f"{t:03d}_{f['site']}.json"
                test = plan_one(oracle,candidate,forest,cat["sites"])
                save(path,test)
                files.append(path)
                chosen = test["selected"]
                count = len(chosen["actions"]) if chosen else 0
                tried.append(dict(site=f["site"],status="qualified" if count>=2 else "insufficient_complete_actions",
                                  actions=count,proof=str(path)))
                if count>=2:
                    elected = test
            rows.append(elected or common|dict(site=desc["fruits"][0]["site"],stations=[],selected=None))
            stages.append(dict(tree=t,selected_site=elected["site"] if elected else None,attempts=tried))
            print(json.dumps(dict(tree=t,action_count=len(elected["selected"]["actions"]) if elected else 0)),flush=True)
    signed = nomination["inputs"]|fingerprints([Path(__file__),p,q,woods,*files])
    admission = root/"admission.json"
    save(admission,dict(schema=ADMISSION,inputs=signed,rows=stages,checkpoints=cfg["checkpoints"],outcomes_observed=False,
                        scope="Mechanical-only first qualifying fruit per previously unexposed tree. A failed candidate "
                              "is retained; no test optical or native action outcomes informed admission."))
    reg, proto = root/"registration.json",root/"protocol.json"
    ledger = signed|fingerprints([admission])
    save(reg,cfg|dict(inputs=ledger,targets=[{k:r[k] for k in ("tree","site","split","stratum","previous_wrist_collection")} for r in rows]))
    save(proto,dict(schema=MECHANICS,inputs=ledger|fingerprints([reg]),catalogue=str(catalogue),rows=rows))
    save(root/"mechanics.json",dict(schema=MECHANICS,inputs=ledger|fingerprints([reg,proto]),records=rows))
    print(json.dumps(dict(tree_count=len(rows),census=Counter(
         "mechanical_pass" if r["selected"] else "no_admitted_fruit" for r in rows))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","screen"))
    required = ("catalogue","prior-native","broad","fitted","terminal","old-mechanics","scope","baseline","map")
    for key in ("root",*required):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    a = p.parse_args()
    if a.action=="screen":
        screen(a.root)
    elif all(getattr(a,k.replace("-","_")) for k in required):
        freeze(a.root,*(getattr(a,k.replace("-","_")) for k in required))
    else:
        p.error("Supply registered world, old exposures and actual arrival evidence")


if __name__=="__main__":
    main()
