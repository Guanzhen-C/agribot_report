"""Reissue the exact mobile study with a later, still guarded ingress stop."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from . import orchard_mobile_scout as study
from .approach_capture import fingerprints, require_hashes
from .cargo_curve import MIN_VX
from .heldout_results import unique
from .joint_stations import read, save
from .route_arc_control import ForwardArc


REVISION = "same-route-shorter-ingress-brake-lead-v80"
LEAD_M = .008


class PrecisionIngress(ForwardArc):
    def command(self,xy,yaw,twist):
        motion=super().command(xy,yaw,twist)
        if motion is not None:
            return motion
        along,side,heading=self.project(xy,yaw)
        left=self.length-along
        if not LEAD_M<left<=.023:
            return None
        k=float(np.clip(self.curvature-6.*math.sin(heading)-11.*side,-.92/self.radius,.92/self.radius))
        return MIN_VX, MIN_VX*k


def freeze(old, root):
    source=old/"protocol.json"
    cfg=read(source)
    if cfg["schema"]!=study.SCHEMA or cfg.get("motion_refinement"):
        raise ValueError("First measure the inherited stopping rule")
    evidence=[]
    records=[]
    for profile in cfg["profiles"]:
        attempt=old/(profile+".json")
        ledger=read(attempt)
        mission=old/profile/"mission.json"
        stage=read(mission)
        require_hashes(ledger["inputs"])
        errors=stage.get("error")
        stop=unique(stage["events"],"registered_arc_brake",phase="mobile_to_pickup")
        end=unique(stage["events"],"mobile_leg_observed",phase="mobile_to_pickup")
        if (ledger["process_exit"]==0 or not stop or not end or not errors or
                "local fixture transport envelope" not in errors):
            raise ValueError("Reissue needs the measured ingress stop and the native stage veto both times")
        drift=math.dist(stop["xy"],end["actual_pose"][:2])
        records.append(dict(profile=profile,settled_position_error_m=end["position_error_m"],brake_to_settle_m=drift))
        evidence.extend([attempt,mission])
    signed=cfg["inputs"]|fingerprints([source,*evidence,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,motion_refinement=REVISION,
         earlier_brake_observations=records,ingress_brake_lead_m=LEAD_M,
         scope="Native approach, optical and custody guards remain unchanged. "
               "Change only the final positive crawl interval before braking inside the same checked ingress."))


@contextmanager
def stricter_ingress():
    original=study.drive

    def drive(mission,phase,goal,cfg):
        if phase!="mobile_to_pickup":
            return original(mission,phase,goal,cfg)
        mission.event("native_scout_ingress_precision",original_stop_lead_m=.023,registered_stop_lead_m=LEAD_M)
        with patch.object(study,"ForwardArc",PrecisionIngress):
            return original(mission,phase,goal,cfg)
    with patch.object(study,"drive",drive):
        yield


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for profile in cfg["profiles"]:
        out=root/profile
        req=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",profile,"--output",str(out)]
        with out.with_suffix(".log").open("x") as log:
            p=subprocess.run(req,stdout=log,stderr=subprocess.STDOUT,check=False,
                             env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
        files=[f for f in out.rglob("*") if f.is_file() and f.suffix in (".json",".jsonl",".mp4",".npz")]
        save(out.with_suffix(".json"),dict(profile=profile,inputs=fingerprints(files),process_exit=p.returncode,argv=req))
        print(json.dumps(dict(profile=profile,process_exit=p.returncode)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for k in ("old","root","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--profile",choices=study.native.SIDES)
    a=p.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.root)
    elif a.command=="record":
        record(a.root)
    else:
        with stricter_ingress():
            study.worker(a.root,a.profile,a.output)
