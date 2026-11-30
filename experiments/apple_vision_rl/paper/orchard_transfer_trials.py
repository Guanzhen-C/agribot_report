"""Paired frozen transfer to unexecuted orchard trees, changed starts and lighting."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from dataclasses import replace

from . import mobile_harvest_trials as pipeline
from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .joint_routes import arc
from .joint_stations import WOOD_BAND,digest,footprint_rectangle,read,save
from .mobile_harvest_search import SCHEMA as REACH
from .mobile_map import Grid,blocked_segment
from .orchard_transfer_cohort import SCHEMA as COHORT


SEED = 2026112113
PER_STRATUM = 3
MAX_PAIRS = 5
CONDITIONS = ("native_daylight","side_overcast")


def assigned_condition(tree):
    rank=int(digest(SEED,"conditions",tree),16)
    return dict(light=CONDITIONS[rank%2],ingress_delta_m=(-.14,.12)[(rank//2)%2])


def revised_ingress(entry, delta):
    old=entry["ingress"]["selected"]
    curvature=old["curvature_m_inv"]
    length=old["arc_length_m"]+delta
    if not 1.<=length<=2. or abs(length*curvature)>=math.pi/2:
        raise ValueError("Perturbed forward primitive leaves the original controller bounds")
    gap=.015
    n=math.ceil(length/gap)
    poses=[arc(entry["park"],curvature,-length*i/n) for i in range(n,-1,-1)]
    change=old|dict(arc_length_m=length,path=poses,declared_start_delta_m=delta)
    return entry|dict(ingress=dict(selected=change))


def edit_lighting(world, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown registered orchard lighting")
    if condition=="native_daylight":
        return
    parsed=ET.parse(world)
    w=parsed.find("world")
    sunlight=w.find("light[@name='sun'][@type='directional']")
    scene=w.find("scene")
    if sunlight is None or scene is None or scene.find("ambient") is None:
        raise ValueError("No native lighting fixture to adjust in this research world")
    scene.find("ambient").text="0.65 0.69 0.75 1"
    sunlight.find("diffuse").text="0.84 0.85 0.88 1"
    sunlight.find("direction").text="0.62 -0.28 -0.72"
    parsed.write(world,encoding="utf-8")


def freeze(root, prompts, map_file, center, optics, weights, output):
    roster,station,screen,camera=(root/"registration.json",root/"screening/geometry.json",
                                  root/"screening/screen.json",prompts/"summary.json")
    reg,geom,arm,native,map_data=[read(p) for p in (roster,station,screen,camera,map_file)]
    require_hashes({k:v for d in (reg,geom,arm,native) for k,v in d["inputs"].items()})
    if (reg["schema"]!=COHORT or native["schema"]!=COHORT or
            arm["inputs"].get(str(station))!=file_hash(station) or native["inputs"].get(str(screen))!=file_hash(screen)):
        raise ValueError("The selected stations must come from the unchanged transfer census")
    cat=read(Path(reg["catalogue"]))
    require_hashes(cat["fingerprints"])
    grid=Grid.read(Path(map_data["full_map"]))
    require_hashes({str(grid.path):map_data["map_yaml_sha256"],str(grid.image_path):map_data["map_image_sha256"]})
    woodp=Path(cat["wood_cache"])
    wood=read(woodp)
    grid=replace(grid,pixels=grid.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)[0])
    hull=footprint_rectangle(reg["footprint"],reg["padding_m"])
    sources=fingerprints([Path(__file__),roster,station,screen,camera,map_file,woodp,grid.path,grid.image_path])
    configs,verified,declared,status=[],[],[],[]
    counts=Counter()
    for t,g,a,c in zip(reg["targets"],geom["records"],arm["records"],native["rows"],strict=True):
        identity=(t["tree"],t["site"])
        if any((d["tree"],d["site"])!=identity for d in (g,a,c)) or a["selected"]!=c["station"]:
            raise ValueError("Target swapping during capture is not an admission mechanism")
        condition=assigned_condition(t["tree"])
        row=t|dict(condition=condition,original_screen_index=a["selected"],prompt_status=c["status"])
        archived=dict(tree=t["tree"],site=t["site"])
        selected=None
        stages=list(g["proposals"])
        if c["status"]!="captured":
            row["status"]=c["status"]
        else:
            archived.update(cue=c["cue"],base=c["base"],pixel=c["pixel"],front_path=c["path"],front_sha256=c["sha256"])
            try:
                opt=revised_ingress(stages[a["selected"]],condition["ingress_delta_m"])
            except ValueError:
                row["status"]="perturbed_start_out_of_bounds"
            else:
                if blocked_segment(grid,opt["ingress"]["selected"]["path"],hull) is not None:
                    row["status"]="perturbed_start_blocked"
                elif counts[t["stratum"]]>=PER_STRATUM or sum(counts.values())>=MAX_PAIRS:
                    row["status"]="outside_preregistered_comparison_budget"
                else:
                    selected=a["selected"]
                    stages[selected]=opt
                    counts[t["stratum"]]+=1
                    row.update(status="scheduled",original_start=g["proposals"][selected]["ingress"]["selected"]["path"][0],
                               perturbed_start=opt["ingress"]["selected"]["path"][0])
        status.append(row)
        declared.append(dict(tree=t["tree"],group="first_mobile_screen",case=archived,stratum=t["stratum"]))
        configs.append(g|dict(proposals=stages))
        verified.append(a|dict(selected=selected))
    output.mkdir(exist_ok=False,parents=True)
    transfer=output/"cohort.json"
    save(transfer,dict(schema=COHORT,roster=str(roster),inputs=sources,rows=status,
           scheduled=[r["tree"] for r in status if r["status"]=="scheduled"],specific_conditions=CONDITIONS,
           scope="Fixed one start and lighting profile per tree, matched before either method runs. No rescheduling after a failure."))
    rp=output/"roster.json"
    save(rp,dict(schema=REACH,inputs=sources|fingerprints([transfer]),catalogue=reg["catalogue"],trials=declared))
    gp=output/"geometry.json"
    save(gp,geom|dict(inputs=sources|fingerprints([rp,transfer]),records=configs))
    sp=output/"screen.json"
    save(sp,arm|dict(inputs=sources|fingerprints([gp,transfer]),records=verified))
    old=pipeline.NATIVE_NEW_LIMIT
    try:
        pipeline.NATIVE_NEW_LIMIT=MAX_PAIRS
        pipeline.compile_trials(output,center,optics,weights)
    finally:
        pipeline.NATIVE_NEW_LIMIT=old
    compiled=pipeline.checked(output)
    actual=[r["tree"] for r in compiled["trials"]]
    if actual!=read(transfer)["scheduled"]:
        raise ValueError("Transfer compilation silently omitted a matched case")
    print(json.dumps(dict(strata=dict(counts),scheduled=actual)),flush=True)


def run(root,tree,mode,destination):
    from . import mobile_trial,stem_transport_centered as centered
    from .mobile_optical_synchrony import synchronized

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("The independent test must be software-only")
    config=read(root/"cohort.json")
    require_hashes(config["inputs"])
    locked,= [d for d in config["rows"] if d["tree"]==tree and d["status"]=="scheduled"]
    condition=locked["condition"]
    prior,base=mobile_trial.prepare_mobile,centered.CenteredRollout

    def annotated(*args,**kw):
        receipt=prior(*args,**kw)
        scene=args[2]
        world=scene/"world.sdf"
        before=file_hash(world)
        edit_lighting(world,condition["light"])
        save(scene/"transfer_condition.json",dict(tree=tree,**condition,native_pre_light_sha256=before,
                   running_world_sha256=file_hash(world),inputs=fingerprints([root/"cohort.json",Path(__file__)])))
        return receipt

    try:
        centered.CenteredRollout=synchronized(base)
        mobile_trial.prepare_mobile=annotated
        pipeline.run(root,tree,mode,destination)
    finally:
        centered.CenteredRollout=base
        mobile_trial.prepare_mobile=prior


def batch(root):
    cfg=pipeline.checked(root)
    runs=root/"runs"
    runs.mkdir()
    for j in cfg["trials"]:
        for mode in j["order"]:
            name=f"tree_{j['tree']:03d}_{mode}"
            out=runs/name
            cli=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(j["tree"]),
                 "--mode",mode,"--output",str(out)]
            with out.with_suffix(".log").open("x",buffering=1) as log:
                print(json.dumps(dict(name=name,state="started")),flush=True)
                r=subprocess.run(cli,stdout=log,stderr=subprocess.STDOUT,check=False)
            save(out.with_suffix(".exit.json"),dict(argv=cli,tree=j["tree"],mode=mode,code=r.returncode))
            print(json.dumps(dict(name=name,code=r.returncode)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for n in ("root","prompts","map","center","optics","weights","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=n=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=pipeline.MODES)
    a=p.parse_args()
    if a.action=="freeze" and all((a.prompts,a.map,a.center,a.optics,a.weights,a.output)):
        freeze(a.root,a.prompts,a.map,a.center,a.optics,a.weights,a.output)
    elif a.action=="run" and all((a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        p.error("Supply the independent transfer materials")


if __name__=="__main__":
    main()
