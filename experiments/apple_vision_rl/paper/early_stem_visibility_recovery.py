"""Checked open-jaw centering to recover a verifiable terminal image, never a closure override."""

import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_transfer_trials as transfer
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read,save
from .mobile_harvest_trials import MODES,checked
from .stem_match_plan import pose_gap
from .stem_transport import MAX_CHANGE_M,persistent


def propose_without_terminal_mask(anchors,current):
    candidates=[]
    for first,second in itertools.combinations([x for x in anchors if x is not None],2):
        a,b=sorted((first,second),key=lambda q:q["stamp"])
        if a["stamp"]==b["stamp"] or pose_gap(a["tcp"],b["tcp"])[0]<MIN_PAIR_M:
            continue
        proof=persistent([a,b],current,fragment=False)
        if proof["valid"]:
            candidates.append((min(a["span_m"],b["span_m"]),proof,a,b))
    if not candidates:
        return dict(valid=False,reason="No independent early stem pair to justify moving the open gripper")
    offsets=[p[1]["offset_m"] for p in candidates]
    if not np.isfinite(offsets).all() or max(offsets)-min(offsets)>MAX_CHANGE_M:
        return dict(valid=False,reason="Earlier pairs disagree at the current pose")
    _,proof,a,b=max(candidates,key=lambda r:r[0])
    return proof|dict(support_paths=[a["path"],b["path"]],support_stamps_ns=[a["stamp"],b["stamp"]],
                      evidence_scope="bounded open-jaw adjustment only")


def freeze(previous,diagnosis,output):
    cfg=checked(previous)
    d=read(diagnosis)
    require_hashes(d["inputs"])
    study=read(previous/"cohort.json")
    require_hashes(study["inputs"])
    supporting={r["tree"] for r in d["rows"] if r["stage"]=="diagnosed" and not r["same_learned"]["valid"] and
                any(x["no_terminal_filter"]["valid"] for x in r["pair_traces"])}
    selected=[t for t in cfg["trials"] if t["tree"] in supporting]
    files=[Path(__file__),previous/"trial.json",previous/"cohort.json",diagnosis]
    if not selected:
        raise ValueError("No registered early-supported but late-vetoed case")
    for row in selected:
        for mode in row["order"]:
            old=previous/"runs"/f"tree_{row['tree']:03d}_{mode}"
            exit_=old.with_suffix(".exit.json")
            report=read(old/"harvest.json")
            axis=unique(report["events"],"paper_stem_mobile_axis")
            if read(exit_)["code"]==0 or not axis or axis["before"]["valid"]:
                raise ValueError("This exploratory roll-out requires the exact held failed optical pair")
            files.extend([exit_,old/"harvest.json"])
    output.mkdir(exist_ok=False)
    meta=output/"cohort.json"
    save(meta,study|dict(inputs=study["inputs"]|fingerprints(files),
          rows=[r if r["tree"] in supporting else r|dict(status="outside_optical_diagnostic",) for r in study["rows"]],
          scheduled=[r["tree"] for r in selected],previous=str(previous),
          scope="Post-diagnostic optical observability intervention, not new held-out outcomes."))
    save(output/"trial.json",cfg|dict(inputs=cfg["inputs"]|fingerprints([*files,meta]),trials=selected,
          optical_diagnostic=str(diagnosis),
          scope="Unchanged vehicles, route, target, VLA and close threshold; a bounded early-axis recenter before rechecking a real terminal image."))


def wrap(controller, standard_align):
    from .stem_transport_centered import TOLERANCE_M,centered

    class PositiveEvidence(controller):
        def observe(self,step,suffix="",after=None):
            if (self.phase!="at_stem" or not self.axis_interference or self.optics_before_vote or self._in_reobserve):
                return super().observe(step,suffix,after)
            self._in_reobserve=True
            original=super().observe(step,suffix,after)
            try:
                self.arm.event("paper_stem_pre_vla_observation",step=step,stamp_ns=original[2],
                               mode="checked open-jaw sight recovery before a fresh VLA vote")
                evidence=self.evidence()
                standard=self.infer(evidence) if evidence is not None else dict(valid=False)
                if standard["valid"] or evidence is None:
                    standard_align(self)
                else:
                    self.recover_sight(step,evidence,standard)
                self.optics_before_vote=True
                a,b=self.axis_frame[2:]
                return super().observe(step,"_after_checked_alignment",after=(a,b))
            finally:
                self._in_reobserve=False

        def recover_sight(self,step,evidence,standard):
            from .contact_protocol import OPEN_M

            arm=self.arm
            proposal=propose_without_terminal_mask(self.anchors,evidence)
            leap=centered(proposal)
            start=self.current()
            error=pose_gap(start,evidence["tcp"])
            aim=Rotation.from_quat(start[3:])
            if (leap==0. or not arm.parking_engaged or arm.report.get("held_fruit") or self.close_stamp is not None
                    or error[0]>.0008 or error[1]>.01
                    or np.max(abs(np.asarray(arm.opening())*OPEN_M-OPEN_M))>.0004):
                raise RuntimeError("None of the earlier visual pairs justify a bounded open-finger move")
            shift=aim.apply([0.,leap,0.])
            self.move(start[:3]+shift,start[3:])
            after_pose=self.current()
            difference=aim.inv().apply(after_pose[:3]-start[:3])
            if abs(difference[1]-leap)>.0008 or np.linalg.norm(difference[[0,2]])>.0008 or pose_gap(start,after_pose)[1]>.01:
                raise RuntimeError("Open-jaw recovery motion did not match its checked trajectory")
            _,_,wrist,overview=self.axis_frame
            super().observe(step,"_sight_recovery",after=(wrist,overview))
            fresh=self.evidence()
            proof=self.infer(fresh) if fresh is not None else dict(valid=False,reason="No fresh matched depth")
            accepted=proof["valid"] and abs(proof["offset_m"])<=TOLERANCE_M and \
                     pose_gap(self.current(),fresh["tcp"])[0]<=.0008 and pose_gap(evidence["base"],fresh["base"])[0]<=.004
            arm.event("early_axis_open_jaw_sight_recovery",terminal_veto=standard,proposal=proposal,applied_m=float(difference[1]),
                      retained_original_close_threshold_m=TOLERANCE_M,accepted=bool(accepted),fresh_proof=proof)
            row=dict(frame=evidence["frame"],frame_sha256=evidence["sha256"],proposed_m=leap,before=proposal,
                     accepted=bool(accepted),actual_local_m=difference.tolist(),after=proof)
            if fresh is not None:
                row.update(after_frame=fresh["frame"],after_sha256=fresh["sha256"])
            if not accepted:
                self.move(start[:3],start[3:])
                row["reverted"]=True
                arm.event("paper_stem_mobile_axis",**row)
                raise RuntimeError("No unchanged terminal evidence after the open-jaw sight recovery")
            self.axis_used=True
            arm.event("paper_stem_mobile_axis",**row)
            arm.event("paper_bilateral_clearance_verified",passed=True,estimate=proof,threshold_m=TOLERANCE_M)

    return PositiveEvidence


def run(root,tree,mode,output):
    from . import stem_transport_centered as exact,stem_view_recovery as optics

    if "optical_diagnostic" not in checked(root):
        raise ValueError("Use the separate old-failure recovery census")
    original=optics.execute

    def edited(path,destination):
        connected=optics.wrist_handoff.execute
        old_aligner=exact.CenteredRollout.realign

        def inherit(handoff,later):
            saved=exact.CenteredRollout
            try:
                exact.CenteredRollout=wrap(saved,old_aligner)
                return connected(handoff,later)
            finally:
                exact.CenteredRollout=saved

        try:
            optics.wrist_handoff.execute=inherit
            return original(path,destination)
        finally:
            optics.wrist_handoff.execute=connected

    try:
        optics.execute=edited
        transfer.run(root,tree,mode,output)
    finally:
        optics.execute=original


def batch(root):
    cases=checked(root)["trials"]
    (root/"runs").mkdir(exist_ok=False)
    for row in cases:
        for mode in row["order"]:
            dest=root/"runs"/f"tree_{row['tree']:03d}_{mode}"
            args=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--tree",str(row["tree"]),
                  "--mode",mode,"--output",str(dest)]
            with dest.with_suffix(".log").open("x",buffering=1) as output:
                print(json.dumps(dict(case=dest.name,state="started")),flush=True)
                result=subprocess.run(args,stdout=output,stderr=subprocess.STDOUT,check=False)
            save(dest.with_suffix(".exit.json"),dict(tree=row["tree"],mode=mode,code=result.returncode,argv=args))
            print(json.dumps(dict(case=dest.name,code=result.returncode)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for n in ("root","previous","diagnosis","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve())
    p.add_argument("--tree",type=int)
    p.add_argument("--mode",choices=MODES)
    a=p.parse_args()
    if a.action=="freeze" and all((a.previous,a.diagnosis,a.output)):
        freeze(a.previous,a.diagnosis,a.output)
    elif a.action=="run" and all((a.root,a.tree,a.mode,a.output)):
        run(a.root,a.tree,a.mode,a.output)
    elif a.action=="batch" and a.root:
        batch(a.root)
    else:
        p.error("Use registered failed transfer inputs")


if __name__=="__main__":
    main()
