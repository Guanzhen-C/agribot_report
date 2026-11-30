"""Repeat an unchanged learned mobile trial with paced ingress and fresh detach votes."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from . import orchard_mobile_scout as study
from . import orchard_mobile_scout_precision as precision
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_temporal_handoff import (MAX_OBSERVATIONS,SIM_BUDGET_NS,SPACING_NS,
                                             WALL_BUDGET_NS,sample_file)
from .stem_match_plan import comparable


REVISION = "paced-ingress-and-native-detach-reobservation-v81"
CURVED_LIMIT_MPS = .072


class PacedPrecision(precision.PrecisionIngress):
    def command(self,xy,yaw,twist):
        motion=super().command(xy,yaw,twist)
        if motion is None or abs(self.curvature)<1e-6 or motion[0]<=CURVED_LIMIT_MPS:
            return motion
        return CURVED_LIMIT_MPS,motion[1]*CURVED_LIMIT_MPS/motion[0]


def same_contact_frame(ref,new,last):
    (stamp,q,b,current),(stamps,origin,base,previous)=new,ref
    if (any(t-s<SPACING_NS for t,s in zip(stamp,last,strict=True)) or
            max(t-s for t,s in zip(stamp,stamps,strict=True))>SIM_BUDGET_NS or
            not comparable(q,b,origin,base)):
        return False
    difference=np.abs(np.subtract(current,previous))
    return difference[:6].max()<=.003 and difference[6:].max()<=.0004


def guarded_detach(parent):
    from task_vla_wire import Action

    class ReobservingPick(parent):
        def request_action(self,step,images,state,suffix=""):
            action,result=super().request_action(step,images,state,suffix)
            if self.phase!="contact" or action!=Action.DETACH or result["accepted"] or suffix or self.recording:
                return action,result
            arm=self.arm

            def contact_live():
                return (arm.parking_engaged and arm.transit_status is False and
                        arm.stem_pair_present(arm.stem_matches(self.model)))

            original=action,result
            root=self.directory/"raw"
            ref=sample_file(root/f"step_{step:02d}.npz")
            last=ref[0]
            wall=time.monotonic_ns()
            match=0
            arm.event("native_detach_reobservation",attempt=0,accepted=False,margin=result["margin"],
                      raw_action=action.name,stamps=list(last),support=contact_live(),reason="raw margin veto")
            for i in range(1,MAX_OBSERVATIONS):
                if not contact_live() or time.monotonic_ns()-wall>WALL_BUDGET_NS:
                    break
                extra=f"_detach_consensus_{i}"
                im,x,*_=self.observe(step,extra,after=tuple(v+SPACING_NS-1 for v in last))
                file=root/f"step_{step:02d}{extra}.npz"
                q=sample_file(file)
                if not same_contact_frame(ref,q,last) or time.monotonic_ns()-wall>WALL_BUDGET_NS:
                    raise RuntimeError("Cannot reobserve native detachment without a fresh unchanged contact pose")
                last=q[0]
                act,evidence=super().request_action(step,im,x,extra)
                support=contact_live()
                ok=bool(act==Action.DETACH and evidence["accepted"] and support)
                match=match+1 if ok else 0
                arm.event("native_detach_reobservation",attempt=i,accepted=bool(evidence["accepted"]),margin=evidence["margin"],
                          raw_action=act.name,stamps=list(last),support=support,consecutive=match,
                          raw_frame=str(file),model_input=evidence["model_input"])
                if match>=2:
                    return act,dict(evidence,decision="two_fresh_native_detach_votes",
                                    decision_wrist_stamp_ns=last[0],decision_overview_stamp_ns=last[1])
            return original

    return ReobservingPick


def freeze(old,root):
    src=old/"protocol.json"
    cfg=read(src)
    if cfg.get("motion_refinement")!=precision.REVISION or cfg.get("execution_refinement"):
        raise ValueError("Use the actual precision reissue logs as a diagnostic")
    signed=cfg["inputs"]|fingerprints([src,Path(__file__)])
    observed=[]
    for profile in cfg["profiles"]:
        receipt=old/(profile+".json")
        run=read(receipt)
        m=read(old/profile/"mission.json")
        h=read(old/profile/"harvest.json")["events"]
        if run["process_exit"]==0:
            raise ValueError("Do not discard a successful original condition")
        votes=unique(h,"task_policy_step",action="DETACH")
        pads=unique(h,"stem_contacts_confirmed")
        observed.append(dict(profile=profile,error=m.get("error"),bilateral_native=pads is not None,
                             detach_margin=votes["margin"] if votes else None))
        signed|=run["inputs"]|fingerprints([receipt])
    if not any("Guarded steering or braking" in x["error"] for x in observed) or not any(
            x["bilateral_native"] and "DETACH was below" in x["error"] for x in observed):
        raise ValueError("Register the separately measured drive and native contact-stage vetoes")
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,execution_refinement=REVISION,vetoes=observed,
         curved_speed_limit_mps=CURVED_LIMIT_MPS,detach_rule="Original positive margin, two fresh unchanged-pose "
          "votes, observed bilateral support, maximum 3 views and inherited 1.5 simulated second budget."))


def worker(root,profile,out):
    cfg=read(root/"protocol.json")
    if cfg.get("execution_refinement")!=REVISION:
        raise ValueError("Invalid diagnostic revision")
    actor=study.native.actor
    with ExitStack() as scope:
        scope.enter_context(patch.object(precision,"PrecisionIngress",PacedPrecision))
        scope.enter_context(precision.stricter_ingress())
        scope.enter_context(patch.object(study.native,"actor",lambda *a:guarded_detach(actor(*a))))
        study.worker(root,profile,out)


def record(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    for profile in cfg["profiles"]:
        out=root/profile
        args=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",profile,"--output",str(out)]
        with out.with_suffix(".log").open("x") as f:
            run=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=False,
                               env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
        paths=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".npz",".mp4")]
        save(out.with_suffix(".json"),dict(profile=profile,process_exit=run.returncode,argv=args,inputs=fingerprints(paths)))
        print(json.dumps(dict(profile=profile,process_exit=run.returncode)),flush=True)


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
