"""Capture the same orchard fruit from several genuinely different parked base poses."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from . import collect_side_overview_demonstrations as capture
from . import orchard_physical_pick as physical, orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid, blocked_segment


POSE_SHIFTS = ((.085,.038,.085),(-.078,-.044,-.095),(.060,-.038,.06),(-.061,.045,-.065))
PURPOSE = "shifted_original_panorama_training_only_v1"


def register(a):
    source = read(a.manifest)
    allowed = {r["tree"] for r in source["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in source["rows"] if r["split"]!="train"}
    if allowed&held:
        raise ValueError("Original training and evaluation trees must remain disjoint")
    seeds,common,pins = {},None,fingerprints([a.manifest,Path(__file__),Path(capture.__file__)])
    for wave in a.wave:
        protocol = wave/"protocol.json"
        doc = read(protocol)
        if doc["schema"]!=batch.SCHEMA or not doc.get("fixture"):
            raise ValueError("Only the previously verified private orchard is eligible")
        if common is None:
            common = doc
        if any(doc[key]!=common[key] for key in ("schema","source","bench","fixture")):
            raise ValueError("Use a single unchanged simulator, camera mount and parking plant")
        pins |= doc["inputs"]|fingerprints([protocol])
        for task in doc["tasks"]:
            if task["site"] not in a.site:
                continue
            path = wave/"trials"/task["key"]/"verified_stow_to_tray.json"
            if not path.is_file():
                continue
            receipt = read(path)
            if (task["tree"] not in allowed-held-set(doc["excluded"]) or task["site"] in seeds
                    or task["offset"]!=[0.,0.,0.] or receipt["complete_route"]
                    or any(task[field]!=receipt[field] for field in ("tree","site","park","reference"))):
                raise ValueError("Use distinct whole training trees with signed nominal custody and no evaluation overlap")
            pins |= receipt["signed"]|fingerprints([path])
            seeds[task["site"]] = task
    if set(seeds)!=set(a.site) or len({t["tree"] for t in seeds.values()})<3:
        raise ValueError("Need at least three already verified whole training trees")
    nav = Path(common["source"])/"rdk/nav2.yaml"
    params = yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(params["footprint"])
    tasks, skipped, grids = [], [], {}
    for task in seeds.values():
        ref = Path(task["reference"])
        verified = physical.witnessed_reference(ref,Path(common["bench"]))
        if not np.allclose(task["park"],verified["park"],rtol=0.,atol=1.e-6):
            raise ValueError("Nominal park differs from the actual archived base pose")
        plan = Path(read(ref.parents[2]/"capture_protocol.json")["plan"])
        raster = Path(read(plan)["full_map"])
        mesh = verified["wood"]
        if (raster,mesh) not in grids:
            world = read(mesh)
            grid = Grid.read(raster)
            trees,_ = grid.collision_projection(world["vertices_in_world"],world["triangles"],WOOD_BAND)
            grids[raster,mesh] = [grid,replace(grid,pixels=trees)]
            pins |= fingerprints([raster,grid.image_path,mesh])
        pins |= verified["inputs"]|fingerprints([plan,nav])
        chosen = 0
        for i,delta in enumerate(POSE_SHIFTS,1):
            pose = batch.offset(task["park"],delta)
            if any(blocked_segment(grid,[task["park"],pose],footprint) is not None for grid in grids[raster,mesh]):
                skipped.append(dict(site=task["site"],delta=list(delta),reason="mapped footprint impinges on orchard"))
                continue
            tasks.append(task|dict(key=f"{len(tasks)+1:03d}_{task['site']}_park{i}",park=pose,offset=list(delta)))
            chosen += 1
            if chosen==2:
                break
    if len(tasks)<5 or len({t["tree"] for t in tasks})<3:
        raise ValueError("Require at least five map-checked pose variations and three independent donor trees")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",common|dict(tasks=tasks,inputs=pins,purpose=PURPOSE,
         rejected_footprints=skipped,scope="Software-only expert demonstrations. Same fruit and tree; actual base pose changes. "
         "Screens against the original map and wood projection; runtime arm checks still apply."))
    print(json.dumps(dict(poses=len(tasks),trees=len({t["tree"] for t in tasks}),skipped=len(skipped))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    p.add_argument("command",choices=("register","run","worker"))
    p.add_argument("--root",type=path,required=True)
    p.add_argument("--manifest",type=path)
    p.add_argument("--wave",type=path,action="append",default=[])
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="register":
        if not a.manifest or not a.wave or len(set(a.site))<3:
            p.error("Supply the fixed training split and at least three signed original teaching trees")
        register(a)
    elif read(a.root/"protocol.json")["purpose"]!=PURPOSE:
        raise ValueError("This worker is only for frozen non-evaluation base-pose variations")
    elif a.command=="worker":
        with patch.object(capture.teacher,"worker",capture.teacher.feedback.worker):
            capture.worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
