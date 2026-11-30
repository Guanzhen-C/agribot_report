"""Brake the reserved simulated ingress from measured downhill speed and position."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from . import orchard_mobile_contact_reobserve as retry
from . import orchard_mobile_ground_spawn as spawn
from . import orchard_mobile_scout as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .terminal_stop import (BRAKE_ACCEL_MPS2, BRAKE_DELAY_SEC, MAX_BRAKE_ENTRY_MPS, bounded_brake)


REVISION = "measured-downhill-anticipatory-brake-v83"
MIN_ACCELERATED_MPS = .075
MAX_REMAINING_M = .055
AIM_ERROR_M = .010


class SlopeBrake(retry.PacedPrecision):
    def command(self,xy,yaw,twist):
        checked=super().command(xy,yaw,twist)
        left=self.length-self.project(xy,yaw)[0]
        vx=twist[0]
        stopping=BRAKE_DELAY_SEC*vx+vx**2/(2.*BRAKE_ACCEL_MPS2)
        anticipate=(MIN_ACCELERATED_MPS<=vx<=MAX_BRAKE_ENTRY_MPS and 0.<left<=MAX_REMAINING_M and
                    abs(left-stopping)<=AIM_ERROR_M and bounded_brake(xy,yaw,twist,self.goal,self.start))
        return None if anticipate else checked


def freeze(old,root):
    p=old/"protocol.json"
    cfg=read(p)
    if cfg.get("spawn_refinement")!=spawn.REVISION or cfg.get("brake_refinement"):
        raise ValueError("Begin with the actually driven reserved route")
    witnesses=[]
    files=[]
    for role in cfg["profiles"]:
        d,receipt=old/role,old/(role+".json")
        result=read(receipt)
        require_hashes(result["inputs"])
        m=read(d/"mission.json")
        if result["process_exit"]==0 or not str(m.get("error","")).startswith("Guarded steering or braking"):
            raise ValueError("The original condition is not an ingress braking veto")
        path=d/"nav_truth.jsonl"
        with path.open() as stream:
            raw=[z for line in stream if (z:=json.loads(line))["drive_source"]=="short" and z["permitted"]]
        x=raw[-1]
        if x["measured_twist"][0]<=MAX_BRAKE_ENTRY_MPS or x["drive_command"][0]>.05 or (
                math.dist(x["pose"][:2],cfg["park"][:2])>.06):
            raise ValueError("Expected observed acceleration close to the stop, despite slow command")
        witnesses.append(dict(profile=role,sample=x))
        files.extend([receipt,path,d/"mission.json"])
    signed=cfg["inputs"]|fingerprints([p,Path(__file__),*files])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,brake_refinement=REVISION,
          original_late_speed=witnesses,brake_parameters=dict(slope_speed_min_mps=MIN_ACCELERATED_MPS,
                                                              limit_mps=MAX_BRAKE_ENTRY_MPS,
                                                              terminal_window_m=MAX_REMAINING_M,
                                                              aim_m=AIM_ERROR_M),
          scope="Only anticipate a bounded stop earlier, using observed odometry. Retain the original "
                "brake-speed envelope, map preview, settling, vision and closure requirements."))


def worker(root,role,out):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("brake_refinement")!=REVISION:
        raise ValueError("This private trial is not signed")
    with patch.object(retry,"PacedPrecision",SlopeBrake):
        spawn.worker(root,role,out)


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for role in cfg["profiles"]:
        out=root/role
        cmd=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",role,"--output",str(out)]
        with out.with_suffix(".log").open("x") as log:
            p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False,env=dict(
                os.environ,ROS_LOG_DIR=str(root/"ros")))
        files=[f for f in out.rglob("*") if f.is_file() and f.suffix in (".json",".jsonl",".npz",".mp4",".sdf")]
        save(out.with_suffix(".json"),dict(profile=role,process_exit=p.returncode,argv=cmd,inputs=fingerprints(files)))
        print(json.dumps(dict(profile=role,process_exit=p.returncode)),flush=True)


if __name__=="__main__":
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("command",choices=("freeze","record","worker"))
    for k in ("root","old","output"):
        pa.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    pa.add_argument("--profile",choices=study.native.SIDES)
    a=pa.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        record(a.root)
    else:
        worker(a.root,a.profile,a.output)
