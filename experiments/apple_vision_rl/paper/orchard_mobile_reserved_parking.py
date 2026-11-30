"""Reserve measured steering error and use a real fixed joint in private Gazebo."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_mobile_contact_reobserve as retry
from . import orchard_mobile_scout as study
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_routes import arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid
from .stem_match_plan import pose_gap


REVISION = "reserve-padded-approach-fixed-gazebo-parking-v82"
EXTRA_M = .03
YAW_RESERVE = .055


def reserves(grid,cfg,row):
    way = row["path"]
    plain=footprint_rectangle(cfg["footprint"],pad=cfg["padding_m"])
    wide=footprint_rectangle(cfg["footprint"],pad=cfg["padding_m"]+EXTRA_M)
    lateral=all(grid.covers_footprint(p,wide) for p in way)
    heading=all(grid.covers_footprint([*p[:2],p[2]+turn*YAW_RESERVE],plain)
                for p in way for turn in (-1.,1.))
    return dict(extra_translation_clear=lateral,heading_clear=heading)


def freeze(old,plugin,root):
    source=old/"protocol.json"
    cfg=read(source)
    if cfg.get("execution_refinement")!=retry.REVISION or cfg.get("parking_refinement"):
        raise ValueError("Register only after both actual paced and reobservation trials")
    inputs=[]
    records=[]
    prepared=[]
    for profile in cfg["profiles"]:
        rec=old/(profile+".json")
        ledger=read(rec)
        require_hashes(ledger["inputs"])
        d=old/profile
        mission=read(d/"mission.json")
        h=read(d/"harvest.json")["events"]
        if ledger["process_exit"]==0:
            raise ValueError("Do not replace a completed condition")
        stop=unique(h,"manipulation_settle_timeout")
        if stop:
            prepared.append(d/"scene/navigation_map/map.yaml")
        records.append(dict(profile=profile,error=mission.get("error"),settling=stop))
        inputs.extend([rec,d/"mission.json",d/"harvest.json",d/"nav_truth.jsonl"])
    if len(prepared)!=1 or not any("checked corridor" in row["error"] for row in records if row["error"]):
        raise ValueError("Require both a real locked-base oscillation and a drive preview veto")
    grid=Grid.read(prepared[0])
    path=cfg["paths"]["ingress"]
    length=path["chosen"]["arc_length_m"]
    n=math.ceil(length/min(.008,.5*grid.config["resolution"]))
    straight=[]
    admitted=[]
    for candidate in path["candidates"]:
        k=candidate["curvature_m_inv"]
        ref=[arc(cfg["park"],k,-i*length/n) for i in range(n,-1,-1)]
        row=candidate|dict(path=ref,**reserves(grid,cfg,dict(path=ref)))
        if row["extra_translation_clear"] and row["heading_clear"]:
            admitted.append(row)
        straight.append({k:v for k,v in row.items() if k!="path"})
    if not admitted:
        raise RuntimeError("No candidate satisfies the newly diagnosed route reserve")
    choice=min(admitted,key=lambda r:(round(r["terrain_score"],2),abs(r["curvature_m_inv"]),r["terrain_score"]))
    code=Path(__file__).parent/"sim_parking"
    signed=cfg["inputs"]|fingerprints([source,plugin,code/"CMakeLists.txt",code/"fixed_parking.cpp",
                                  Path(__file__),grid.path,grid.image_path,*inputs])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,parking_refinement=REVISION,previous=str(old),vetoes=records,
         fixed_plugin=str(plugin),paths=cfg["paths"]|dict(ingress=dict(chosen=choice,candidates=straight)),
         route_reserve_m=EXTRA_M,route_heading_reserve_rad=YAW_RESERVE,
         scope="Keep the measured endpoint and frozen native closure chain. Prescreen real tracked "
               "heading and translation sensitivities on the original overlaid map; use a Gazebo fixed chassis joint."))
    print(json.dumps(dict(curvature=choice["curvature_m_inv"],terrain=choice["terrain_score"],
                          candidates=len(admitted),fixed_plugin=str(plugin))),flush=True)


def fixed(self,engage):
    from std_srvs.srv import SetBool

    before=self.wait_observation()["base_in_world"] if engage else None
    result=self.call("/apple_rl/park_fixed",SetBool,SetBool.Request(data=engage),timeout=6.)
    if not result.success:
        raise RuntimeError(result.message)
    self.parking_engaged=engage
    self.report["parking_constraint_engaged"]=engage
    self.event("simulation_parking_constraint",engaged=engage,method="private Gazebo fixed joint")
    if engage:
        after=self.wait_observation()["base_in_world"]
        dx,r=pose_gap(before,after)
        if dx>.002 or r>.015:
            raise RuntimeError("Fixed parking altered the measured stop geometry")
        self.event("fixed_parking_pose_witness",translation_m=dx,rotation_rad=r)


def worker(root,profile,out):
    from agribot_hil_apple.harvest import Harvester
    from . import mobile_trial

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("parking_refinement")!=REVISION:
        raise ValueError("Incorrect park-constraint registration")
    original=mobile_trial.prepare_mobile

    def prepare(data,args,scene):
        report=original(data,args,scene)
        path=scene/"world.sdf"
        if path.is_symlink():
            raise RuntimeError("The research plug-in can only enter a generated local scene")
        doc=ET.parse(path)
        ET.SubElement(doc.find("world"),"plugin",name="mobile_research_fixed_parking",filename=cfg["fixed_plugin"])
        doc.write(path,encoding="utf-8")
        return report

    with ExitStack() as scope:
        scope.enter_context(patch.object(Harvester,"parking_fixture",fixed))
        scope.enter_context(patch.object(mobile_trial,"prepare_mobile",prepare))
        retry.worker(root,profile,out)


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for profile in cfg["profiles"]:
        out=root/profile
        args=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",profile,"--output",str(out)]
        with out.with_suffix(".log").open("x") as stream:
            run=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=False,
                               env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
        files=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".npz",".mp4",".sdf")]
        save(out.with_suffix(".json"),dict(profile=profile,process_exit=run.returncode,argv=args,inputs=fingerprints(files)))
        print(json.dumps(dict(profile=profile,process_exit=run.returncode)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for k in ("root","old","plugin","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--profile",choices=study.native.SIDES)
    a=p.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.plugin,a.root)
    elif a.command=="record":
        record(a.root)
    else:
        worker(a.root,a.profile,a.output)
