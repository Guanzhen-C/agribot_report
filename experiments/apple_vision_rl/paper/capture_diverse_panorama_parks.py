"""Broaden actual RGB position coverage with map-checked training-tree parking stations."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .. import orchard_overview_panorama as optics
from . import capture_registered_park_rgb as collector, collect_shifted_panorama_training as shifts
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid, blocked_segment
from .original_overview_survey import qualify


SCHEMA = "original-orchard-separate-rendered-parallax-stations-v1"


def opened(case, bench):
    proof = Path(case["proof"])
    physical = proof.parent/"physical_pick.json"
    witness = qualify(case,"train")
    if witness is None or witness["reference"]!=case["reference"]:
        raise ValueError("Require independent opposed grip and same-fruit detachment on the original map")
    previous = read(physical)
    spec = collector.witnessed_reference(Path(case["reference"]),bench)
    if spec["site"]!=case["site"] or not np.allclose(spec["park"],witness["park"],rtol=0.,atol=1.e-6):
        raise ValueError("The registered observation is not the independently witnessed stop")
    return spec, witness,previous, witness["evidence"]|spec["inputs"]|fingerprints([proof,physical])


def pixel(projected_contact, actual, park):
    roll,pitch,_ = Rotation.from_quat(actual[3:]).as_euler("xyz")
    seen = np.r_[park[:2],actual[2],Rotation.from_euler("xyz",(roll,pitch,park[2])).as_quat()]
    return collector.panorama_pixel(projected_contact,actual,seen)


def cell(uv):
    return tuple(math.floor(x/16) for x in uv)


def diversity(bank, occupied, keeps):
    ranked = []
    for offset, park, uv in bank:
        separated = min((math.dist(uv,p) for _,_,p in keeps),default=44.)
        # Adjacent frames in the same static view add little new geometric evidence.
        if separated>=10.:
            ranked.append((occupied[cell(uv)],-min(70.,separated),abs(uv[0]-128),offset,park,uv))
    return (min(ranked)[-3:]) if ranked else None


def register(a):
    survey, frozen, original, shifted = map(read,(a.survey,a.manifest,a.optical_split,a.known))
    if frozen["overview_panorama"]!=optics.document() or shifted["purpose"]!=shifts.PURPOSE:
        raise ValueError("Use the original observed wide mount and established original move envelope")
    held = ({r["tree"] for r in frozen["rows"] if r["split"]!="train"} |
            {r["tree"] for r in original["rows"] if r["role"]!="train"} | set(shifted["excluded"]))
    train = {(r["site"],r["tree"]) for r in frozen["rows"] if r["split"]=="train"}
    bench,fixture = Path(shifted["bench"]),Path(shifted["fixture"])
    pins = survey["inputs"] | fingerprints([a.survey,a.manifest,a.optical_split,a.known,bench,fixture,Path(__file__)])
    require_hashes(survey["inputs"]|original["inputs"])
    tasks, rejected, grids = [],[],{}
    old = {r["site"]:[r] for r in shifted["tasks"]}
    for r in shifted["tasks"]:
        if old[r["site"]][0]!=r:
            old[r["site"]].append(r)
    accepted_bins = Counter()
    used_trees = set()
    for signed in sorted(survey["cases"],key=lambda c:(c["tree"],c["site"])):
        site,tree = signed["site"],signed["tree"]
        if signed["split"]!="train" or tree in held|used_trees or (site,tree) not in train:
            continue
        spec,witness,physical,inputs = opened(signed,bench)
        grip = witness["runs"][0]["grip_witness"]["xyz_m"]
        actual = physical["base_in_world"]
        frozen_plan = Path(read(Path(signed["reference"]).parents[2]/"capture_protocol.json")["plan"])
        raster = Path(read(frozen_plan)["full_map"])
        mesh,nav = spec["wood"],spec["source"]/"rdk/nav2.yaml"
        params = yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
        footprint = json.loads(params["footprint"])
        if (raster,mesh) not in grids:
            grid,wood = Grid.read(raster),read(mesh)
            occupied,_ = grid.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
            grids[raster,mesh] = grid,replace(grid,pixels=occupied)
            pins |= fingerprints([grid.path,grid.image_path,mesh])
        last = [r["park"] for r in old.get(site,())]
        polar = [(round(radius*math.cos(k*math.tau/12),4),round(radius*math.sin(k*math.tau/12),4),yaw)
                 for radius,k,yaw in product((.070,.115,.155),range(12),(-.20,-.12,.12,.20))]
        nominal = spec["park"]
        reserve = [(None,nominal,pixel(grip,actual,nominal))]+[(None,p,pixel(grip,actual,p)) for p in last]
        safe, offscreen = [],[]
        for offset in polar:
            pose = shifts.batch.offset(nominal,offset)
            if any(blocked_segment(g,[nominal,pose],footprint) is not None for g in grids[raster,mesh]):
                continue
            uv = pixel(grip,actual,pose)
            if all(20<=v<=235 for v in uv):
                safe.append((offset,pose,uv))
            elif not all(-12<=v<=268 for v in uv):
                offscreen.append((offset,pose,uv))
        selected = []
        for _ in range(3):
            good = diversity(safe,accepted_bins,reserve+selected)
            if good is None:
                break
            accepted_bins[cell(good[2])] += 1
            selected.append(good)
        if not selected:
            rejected.append(dict(site=site,reason="No new map-safe in-frame bearing separated from known parks"))
            continue
        used_trees.add(tree)
        if offscreen:
            # Offscreen is a negative for the target on this panorama, not a claim of zero other apples.
            selected.append(min(offscreen,key=lambda r:math.hypot(*r[0][:2])))
        for offset,park,uv in selected:
            tasks.append(dict(key=f"{len(tasks)+1:03d}_{site}_diverse_{len(selected)}_{len(tasks)+1}",
                site=site, tree=tree, park=park, offset=list(offset), expected_pixel=uv,
                proof=signed["proof"],reference=signed["reference"]))
        pins |= inputs|fingerprints([frozen_plan,nav])
    if len(used_trees)<5 or len(accepted_bins)<8:
        raise ValueError(f"Proposed geometry does not broaden independent coverage: {len(used_trees)} trees, {len(accepted_bins)} bins")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(schema=SCHEMA,tasks=tasks,excluded=sorted(held),bench=str(bench),fixture=str(fixture),
        manifest=str(a.manifest),inputs=pins,priorities_rejected=rejected,proposed_positive_bins=len(accepted_bins),
        scope="Offline training-only experiment. Planned pixels merely diversify views, never certify a rendered observation."))
    print(json.dumps(dict(registered=len(tasks),trees=sorted(used_trees),positive_bins=len(accepted_bins),rejected=rejected)),flush=True)


def contexts(a,key):
    protocol = read(a.protocol)
    task, = (t for t in protocol["tasks"] if t["key"]==key)
    if protocol["schema"]!=SCHEMA or task["tree"] in protocol["excluded"] or protocol["manifest"]!=str(a.manifest):
        raise ValueError("A held or unregistered tree must not enter the optical experiment")
    bench,fixture = Path(protocol["bench"]),Path(protocol["fixture"])
    spec,witness,physical,pins = opened(task,bench)
    if not np.allclose(shifts.batch.offset(spec["park"],task["offset"]),task["park"],rtol=0.,atol=1.e-6):
        raise ValueError("The map-screened stop changed")
    pins |= protocol["inputs"]|fingerprints([a.protocol,fixture,Path(collector.__file__),Path(optics.__file__)])
    require_hashes(pins)
    return task,spec,witness,physical,fixture,pins


def run(a):
    protocol = read(a.protocol)
    require_hashes(protocol["inputs"])
    a.manifest = Path(protocol["manifest"])
    a.output.mkdir(parents=True,exist_ok=False)
    results = []
    for case in protocol["tasks"]:
        k = case["key"]
        with (a.output/(k+".log")).open("x") as log:
            process = subprocess.run([sys.executable,"-u","-m",__spec__.name,"worker",
                "--protocol",str(a.protocol),"--output",str(a.output),"--key",k], stdout=log, stderr=subprocess.STDOUT)
        receipt = a.output/k/"capture.json"
        result = dict(key=k,exit=process.returncode,receipt=str(receipt) if receipt.is_file() else None)
        if result["exit"]==0 and not result["receipt"]:
            raise ValueError("No actual frame evidence after a reported optical pass")
        results.append(result)
        print(json.dumps(result),flush=True)
    saved = [Path(r["receipt"]) for r in results if r["receipt"]]
    raw = [read(p) for p in saved]
    verified = [r for r in raw if r["visual_corroborated"]]
    summary = dict(captures=len(raw),visible_support=len(verified),trees=sorted({r["tree"] for r in verified}),
                   measured_bins=len({cell(r["supervision_pixel"]) for r in verified}))
    save(a.output/"summary.json",dict(schema=SCHEMA,results=results,results_summary=summary,
        inputs=fingerprints([a.protocol,Path(__file__),*saved])))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","run"))
    for key in ("survey","manifest","optical-split","known","output","protocol"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    p.add_argument("--key")
    args = p.parse_args()
    if args.mode=="register":
        register(args)
    elif args.mode=="worker":
        args.manifest = Path(read(args.protocol)["manifest"])
        with patch.object(collector,"context",contexts):
            collector.capture(args)
    else:
        run(args)
