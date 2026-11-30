"""Apply a measured wheel-clearance lift at the previously registered mobile start."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_mobile_reserved_parking as parked
from . import orchard_mobile_scout as study
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "measured-positive-clearance-spawn-v82"


def geometry(world):
    model=ET.parse(world)
    car=model.find("world/model[@name='hil_ackermann']")
    node=car.find("pose")
    start=[float(x) for x in node.text.split()]
    asset,wheels=terrain.wheel_clearance(world,car,start)
    target=terrain.corrected_height(wheels)
    gap=min(w["drop_m"] for w in wheels)
    if not 0.<=gap<.004 or not 0.<target-start[2]<=.020:
        raise ValueError("The failed scene is not the expected small positive-clearance correction")
    return model,node,asset,start,wheels,target


def freeze(old,root):
    source=old/"protocol.json"
    cfg=read(source)
    if cfg.get("parking_refinement")!=parked.REVISION or cfg.get("spawn_refinement"):
        raise ValueError("Use the existing reserve-screened study")
    files=[]
    opts={}
    for role in cfg["profiles"]:
        d=old/role
        receipt=old/(role+".json")
        report=read(receipt)
        require_hashes(report["inputs"])
        log=old/(role+".log")
        if (report["process_exit"]==0 or (d/"mission.json").exists() or
                "original spawn would load a wheel into terrain" not in log.read_text()):
            raise ValueError("This reissue is only for the two original prelaunch spawn vetoes")
        world=d/"scene/world.sdf"
        _,_,asset,start,wheels,target=geometry(world)
        opts[role]=dict(height=target,before=start,wheel_drop_m=[w["drop_m"] for w in wheels])
        files.extend([log,receipt,world,asset])
    if len({tuple(r["before"]) for r in opts.values()})!=1:
        raise ValueError("Both scenarios must use the same original start")
    sig=cfg["inputs"]|fingerprints([source,Path(__file__),*files])
    require_hashes(sig)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=sig,spawn_refinement=REVISION,registered_spawn=opts))
    print(json.dumps(opts),flush=True)


def spawn(scene,args,spec):
    world,m=scene/"world.sdf",scene/"rdk/mission.json"
    if world.is_symlink() or m.is_symlink():
        raise ValueError("Do not alter shared worlds")
    tree,node,asset,before,wheels,target=geometry(world)
    data=read(m)
    if before!=spec["before"] or abs(target-spec["height"])>1e-8 or data["spawn"]!=[*before[:3],before[5]]:
        raise RuntimeError("Do not change a different initial model orientation or position")
    if data["can_required_for_motion"] or data["hpm6750_enabled"]:
        raise RuntimeError("This is not the private local software world")
    after=list(before)
    after[2]=target
    node.text=" ".join(map(str,after))
    tree.write(world,encoding="utf-8")
    data["spawn"][2]=target
    mtemp=m.with_suffix(".ground_calibrated.json")
    save(mtemp,data)
    mtemp.replace(m)
    save(scene/"terrain_spawn.json",dict(schema=REVISION,before=before,after=after,wheels=wheels,
         final_drop_m=[w["drop_m"]+target-before[2] for w in wheels],inputs=fingerprints([world,m,asset]),
         scope="One-time initialization above the measured ground. No post-spawn pose change."))


def worker(root,role,out):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("spawn_refinement")!=REVISION:
        raise ValueError("Invalid ground-clearance reissue")
    with patch.object(study,"modelled_spawn",lambda s,a:spawn(s,a,cfg["registered_spawn"][role])):
        parked.worker(root,role,out)


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for role in cfg["profiles"]:
        out=root/role
        cmd=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",role,"--output",str(out)]
        with out.with_suffix(".log").open("x") as stream:
            ret=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False,
                               env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
        files=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".npz",".mp4",".sdf")]
        save(out.with_suffix(".json"),dict(profile=role,process_exit=ret.returncode,argv=cmd,inputs=fingerprints(files)))
        print(json.dumps(dict(profile=role,process_exit=ret.returncode)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for k in ("root","old","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--profile",choices=study.native.SIDES)
    a=p.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        record(a.root)
    else:
        worker(a.root,a.profile,a.output)
