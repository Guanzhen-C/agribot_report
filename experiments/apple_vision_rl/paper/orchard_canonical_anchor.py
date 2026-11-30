"""Refresh independent canonical stem views before a checked VLA direction change."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .adaptive_stem_views import MIN_PAIR_M, choose_pair
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_native_direction_pair import METHODS, WRIST_MODE
from .stem_match_plan import pose_gap
from .stem_transport_data import FULL_M, input_only, progress, rgbd


FRESH_STROKES=(.005,.027)


def diagnose(before):
    from .orchard_stem_diagnosis import assess
    from .stem_axis_benchmark import load_models,maps
    from .stem_transport_fit import get_terminal,sensed

    tree,=[r["tree"] for r in read(before/"comparison.json")["rows"] if r["final_status"]=="scheduled"]
    notes=[]; source={}
    torch.set_num_threads(2)
    for method in METHODS:
        home=before/f"tree_{tree:03d}"/method
        path=home/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"
        outcome=read(path/"mission.json")
        if outcome["status"]!="failed" or outcome.get("harvested"):
            raise ValueError("Only study the recorded pre-close failures; keep the paired ledger")
        cfg,=read(home/"trial.json")["trials"]
        center=read(Path(read(Path(cfg["guard"]))["centering"]))
        fit=Path(center["fit"])
        fitted=read(fit)
        require_hashes(fitted["plan"])
        selected=fitted["heads"][fitted["selected"]]
        net=load_models(selected,"cpu")
        events=read(path/"harvest.json")["events"]
        recorded=unique(events,"online_terminal_forecast_choice")
        axis=unique(events,"paper_stem_mobile_axis")
        fruit=unique(events,"paper_visual_target_bound")["model"]
        actual=list(map(Path,recorded["early_frames"]))
        init,mid=map(rgbd,actual)
        if init["stamp"]>=mid["stamp"]:
            raise ValueError("Independent early views must retain their observed timing")
        a=[input_only(init,FULL_M),input_only(mid,FULL_M-progress(init,mid))]
        anchors=[sensed(r|dict(prob=p),selected["cutoff"]) for r,p in zip(a,maps(net,"depth_mask",a,"cpu"),strict=True)]
        if any(a is None for a in anchors):
            raise ValueError("The original canonical learned axes did not exist")
        final=Path(axis["frame"])
        receipt={str(final):axis["frame_sha256"]}|recorded["early_frames"]
        require_hashes(receipt)
        native,_,view,geometry=assess(path,fruit,actual,final,get_terminal(Path(fitted["late"])))
        aged=choose_pair(anchors,view)
        # Offline geometry diagnostic only; the live arm below does not import these frames or timestamps.
        newer=view|dict(stamp=max(x["stamp"] for x in anchors)+1_000_000_000)
        spatial=choose_pair(anchors,newer)
        duration=[(view["stamp"]-x["stamp"])*1e-9 for x in anchors]
        if aged["valid"] or not spatial["valid"] or min(duration)<=10.:
            raise ValueError("Fresh acquisition did not have this specific geometric rationale")
        notes.append(dict(method=method,age_s=duration,actual_time_result=aged,spatial_only_replay=spatial,
                          nominal_error_m=native["nominal_terminal_jaw_intercept_m"]))
        source |= receipt|fingerprints([path/"mission.json",path/"harvest.json",fit,*geometry])
    return tree,notes,source


def freeze(before,out):
    previous=read(before/"comparison.json")
    require_hashes(previous["inputs"])
    tree,notes,source=diagnose(before)
    out.mkdir(parents=True,exist_ok=False)
    evidence=out/"anchor_replay.json"
    save(evidence,dict(inputs=source|fingerprints([Path(__file__),before/"comparison.json"]),rows=notes,tree=tree,
                     scope="The original frame ages remain a veto. Spatial replay asks only whether fresh acquisition is justified."))
    choice=[r|dict(order=["learned"]) if r["tree"]==tree and r["final_status"]=="scheduled" else r for r in previous["rows"]]
    info=source|fingerprints([evidence,Path(__file__),before/"comparison.json"])
    p=out/"comparison.json"
    save(p,previous|dict(rows=choice,inputs=previous["inputs"]|info,
                         scope="Postdiagnostic exact-sweep learned repetition; refresh independent early stem frames before switching. "
                               "Original 10 s, metric and camera/contact gates unchanged. No archived image used for control."))
    based=before/f"tree_{tree:03d}"/"learned"
    here=out/f"tree_{tree:03d}"/"learned"
    here.mkdir(parents=True)
    c=here/"cohort.json"
    save(c,read(based/"cohort.json"))
    trial=read(based/"trial.json")
    save(here/"trial.json",trial|dict(inputs=trial["inputs"]|info|fingerprints([p,c])))
    print(json.dumps(dict(tree=tree,actual_ages=[r["age_s"] for r in notes],offline_spatial_valid=True)),flush=True)


def retain(base,config,bridge):
    from .contact_protocol import OPEN_M

    class Carry(base):
        def sniff(self):
            super().sniff()
            # The unchanged persistent estimator still checks actual age, pose and current terminal depth.
            source=[a for a in getattr(self,"refreshed_canonical",[]) if a is not None]
            self.anchors=[*source,*self.anchors]
            self.arm.event("canonical_stem_anchors_carried",source=len(source),total=len(self.anchors))

    class Refresh(bridge(Carry,config)):
        def sniff(self):
            arm=self.arm
            event=unique(arm.report["events"],"task_policy_step",action="ADVANCE",accepted=True)
            if (event is None or self.phase!="pregrasp" or event["model"]!=self.model or not arm.parking_engaged or
                    self.close_stamp is not None or self.recording or arm.report.get("held_fruit")):
                raise RuntimeError("Fresh canonical probes require the already accepted native ADVANCE")
            node=self.current()
            if pose_gap(node,[*(self.target+.026*np.asarray(self.direction)),*self.q])[0]>.0025:
                raise RuntimeError("Canonical forecasting midpoint no longer matches the actual arm")
            prior=self.frame(self.approach_frame)
            self.refreshed_canonical=[]
            paths=[]
            for s,delta in enumerate(FRESH_STROKES):
                target=self.target+delta*np.asarray(self.direction)
                self.move(target,self.q)
                now=self.current()
                d,q=pose_gap(now,[*target,*self.q])
                if d>.0015 or q>.012 or not arm.parking_engaged or np.max(abs(np.asarray(arm.opening())*OPEN_M-OPEN_M))>.0004:
                    raise RuntimeError("Fresh open-jaw camera stroke left its checked pose")
                step,_,wr,ov=self.approach_frame
                self.observe(step,f"_refreshed_canonical_{s}",after=(wr,ov))
                observed=self.frame(self.approach_frame)
                if pose_gap(prior["base"],observed["base"])[0]>.004:
                    raise RuntimeError("The parked base drifted during fresh landmark capture")
                paths.append(Path(observed["path"]))
                self.refreshed_canonical.append(self.anchor(observed,FULL_M-delta))
            useful=[a for a in self.refreshed_canonical if a is not None]
            if len(useful)!=2 or pose_gap(useful[0]["tcp"],useful[1]["tcp"])[0]<MIN_PAIR_M:
                raise RuntimeError("Fresh depth did not reproduce two independent stem landmarks")
            arm.event("canonical_stem_anchors_refreshed",model=self.model,stamps=[a["stamp"] for a in useful],
                      source=fingerprints(paths),vla_step=event["step"])
            return super().sniff()

    return Refresh


def run(root,tree,method,out):
    from . import orchard_native_direction_pair,terminal_view_switch

    old=terminal_view_switch.bridge
    try:
        terminal_view_switch.bridge=lambda base,cfg:retain(base,cfg,old)
        orchard_native_direction_pair.run(root,tree,method,out)
    finally:
        terminal_view_switch.bridge=old


def batch(root):
    import subprocess
    import sys

    cfg=read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    row,=[v for v in cfg["rows"] if v["final_status"]=="scheduled"]
    tree=row["tree"]
    case=root/f"tree_{tree:03d}"/"learned"/"runs"
    case.mkdir()
    out=case/f"tree_{tree:03d}_{WRIST_MODE}"
    command=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out),"--tree",str(tree),"--method","learned"]
    with out.with_suffix(".log").open("x",buffering=1) as f:
        rc=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(tree=tree,mode=WRIST_MODE,code=rc,argv=command))
    print(json.dumps(dict(tree=tree,code=rc)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for key in ("root","previous","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--method",choices=METHODS)
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.previous,a.root)
    elif a.action=="run":
        run(a.root,a.tree,a.method,a.output)
    else:
        batch(a.root)


if __name__=="__main__":
    main()
