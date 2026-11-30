"""Parameterize a native VLA ADVANCE with a freshly checked alternate direction."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read, save
from .mobile_harvest_trials import checked
from .stem_match_plan import pose_gap
from .terminal_view_mobile import MODE, TREE


def freeze(previous,out):
    prior = previous/"protocol.json"
    spec = read(prior)
    require_hashes(spec["inputs"])
    variant = previous/"original"
    data = checked(variant)
    runs = [previous/a/"runs"/f"tree_{TREE:03d}_{MODE}" for a in ("original","alternate")]
    exits = [r.with_suffix(".exit.json") for r in runs]
    if any(read(e)["code"]==0 for e in exits):
        raise ValueError("The pregrasp timing diagnostic must not replace a completion")
    failed = read(runs[1]/"harvest.json")["events"]
    cert = unique(failed,"mobile_station_certificate_recheck")
    if not cert or not cert["complete"] or not any(e["event"]=="pregrasp_reobservation" for e in failed):
        raise ValueError("Require a live valid alternate that the original pregrasp timing could not use")
    files = fingerprints([prior,variant/"trial.json",variant/"cohort.json",Path(__file__),*exits,
                          *(r/"harvest.json" for r in runs)])
    out.mkdir(parents=True,exist_ok=False)
    p=out/"switch.json"
    save(p,dict(inputs=files,alternate=spec["alternate"],tree=TREE,site=spec["site"],mode=MODE,
                scope="Post-diagnostic same-farm trial. Original VLA observes the original pregrasp; only the checked "
                      "geometric parameters of its accepted ADVANCE change. No closure or VLA rule change."))
    save(out/"cohort.json",read(variant/"cohort.json"))
    save(out/"trial.json",data|dict(inputs=data["inputs"]|files|fingerprints([p,out/"cohort.json"])))


def bridge(base,config):
    from .anchored_reach import transport_angle

    class ViewSwitch(base):
        def sniff(self):
            arm = self.arm
            if self.phase!="pregrasp" or self.approach_frame is None or self.close_stamp is not None:
                raise RuntimeError("A checked VLA ADVANCE must lead to the alternate observation")
            accepted = unique(arm.report["events"],"task_policy_step",action="ADVANCE",accepted=True)
            if (accepted is None or accepted["guard_state"]!="pregrasp" or accepted["model"]!=self.model
                    or not arm.parking_engaged or self.recording):
                raise RuntimeError("No accepted, unexecuted native ADVANCE for the locked fruit")
            before = self.approach_frame
            early = self.frame(before)
            feedback = arm.wait_observation()
            if pose_gap(early["base"],feedback["base_in_world"])[0]>.004 or pose_gap(self.current(),early["tcp"])[0]>.001:
                raise RuntimeError("The received VLA frame is not from the current parked pose")
            checks = self.paper_chain.checks
            checks.inspect_start(arm.state())
            direction = config["alternate"]["direction"]
            angle = transport_angle(direction,feedback["base_in_world"],checks.grasp,checks.shoulder,checks.stem)
            proof = checks.check(*angle)
            arm.event("advance_direction_rechecked",model=self.model,angle=angle,direction=direction,proof=proof,
                      prior_frame=early["path"],prior_stamp_ns=early["stamp"],vla_step=accepted["step"])
            if proof["labels"]!=[1]*4 or checks.last_staging is None:
                raise RuntimeError("Alternate approach rejected starting from the measured original pregrasp")
            trajectory,pre,axis,q = checks.last_staging
            arm.execute(trajectory)
            after = self.current()
            distance,rotation = pose_gap(after,[*pre,*q])
            if distance>.0018 or rotation>.016 or pose_gap(early["base"],arm.wait_observation()["base_in_world"])[0]>.004:
                raise RuntimeError("Checked transition left the desired alternate pregrasp")
            self.target,self.direction,self.q = pre,axis,q
            from scipy.spatial.transform import Rotation
            self.lateral = Rotation.from_quat(q).apply([0.,1.,0.])
            step,_,stamp,overview = before
            self.observe(step,"_advance_new_direction",after=(stamp,overview))
            new = self.frame(self.approach_frame)
            arm.event("advance_direction_executed",model=self.model,vla_step=accepted["step"],from_tcp=early["tcp"],
                      actual_tcp=after.tolist(),observed_wrist=new["path"],observed_sha256=file_hash(Path(new["path"])),
                      observed_stamp_ns=new["stamp"],motion_error_m=distance)
            return super().sniff()

    return ViewSwitch


def run(root,out):
    from . import stem_transport_centered
    from .orchard_transfer_trials import run as replay

    cfg=read(root/"switch.json")
    require_hashes(cfg["inputs"])
    original=stem_transport_centered.CenteredRollout
    try:
        stem_transport_centered.CenteredRollout=bridge(original,cfg)
        replay(root,TREE,MODE,out)
    finally:
        stem_transport_centered.CenteredRollout=original


def batch(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Only the isolated local simulator may perform this motion")
    q=root/"runs"
    q.mkdir()
    out=q/f"tree_{TREE:03d}_{MODE}"
    argv=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out)]
    with out.with_suffix(".log").open("x",buffering=1) as log:
        code=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(argv=argv,tree=TREE,mode=MODE,code=code))
    print(json.dumps(dict(tree=TREE,code=code)),flush=True)


def audit(root,out):
    from .live_mechanical_audit import audit_one
    from .orchard_transfer_evidence import first_failure, material_check
    from .stem_transport_fit import get_terminal
    from .stem_view_result import audit as motion_audit

    cfg=read(root/"switch.json")
    require_hashes(cfg["inputs"])
    case,=checked(root)["trials"]
    reg,=read(root/"cohort.json")["rows"]
    config=read(Path(read(Path(case["guard"]))["centering"]))
    fit=read(Path(config["fit"]))
    require_hashes(fit["plan"])
    used=fingerprints([root/"switch.json",root/"trial.json",root/"cohort.json",Path(__file__)])
    view=audit_one(root,TREE,MODE,case["archive"],used)
    path=Path(view["directory"])
    motion=motion_audit(path,view["process_exit"],case["site"],get_terminal(Path(fit["late"])),used)
    material_check(path,reg,view["process_exit"],used)
    events=read(path/"harvest.json")["events"] if (path/"harvest.json").is_file() else []
    certain=unique(events,"mobile_station_certificate_recheck")
    moved=unique(events,"advance_direction_executed")
    planned=unique(events,"advance_direction_rechecked")
    if moved:
        image=Path(moved["observed_wrist"])
        require_hashes({str(image):moved["observed_sha256"]})
        used.update(fingerprints([image]))
        ask=unique(events,"task_policy_step",action="ADVANCE",accepted=True)
        if (not planned or planned["proof"]["labels"]!=[1]*4 or not ask or
                ask["step"]!=moved["vla_step"] or ask["model"]!=moved["model"] or
                not ask["sim_time"]<=planned["sim_time"]<moved["sim_time"]):
            raise ValueError("A moved alternate must follow the accepted VLA vote and complete recertification")
    if motion["full_task"] and not moved:
        raise ValueError("Successful rollout did not exercise this treatment")
    save(out,dict(scope=cfg["scope"],inputs=used,office="local Gazebo",view=view,mobile=motion,
                  switch_proof=planned,switch_motion=moved,first_outcome=first_failure(motion,view,certain)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.previous,a.root)
    elif a.action=="run":
        run(a.root,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        audit(a.root,a.output)


if __name__=="__main__":
    main()
