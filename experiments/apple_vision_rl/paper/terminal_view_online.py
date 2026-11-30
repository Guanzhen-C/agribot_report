"""Score freshly recertified approach actions from measured images after VLA ADVANCE."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read, save
from .mobile_harvest_trials import checked
from .stem_match_plan import pose_gap
from .stem_transport_data import FULL_M, input_only, progress
from .terminal_view_forecast import DIAGNOSTIC_HOLDOUT, cloud, describe, maps, output_scores, sensed
from .terminal_view_mobile import MODE, TREE


def freeze(base, actions, forecast, out):
    cfg=checked(base)
    orig=[base/n for n in ("departure.json","switch.json","cohort.json","trial.json")]
    departure,switch,cohort,trial=map(read,orig)
    trained=read(forecast)
    require_hashes(departure["inputs"]|trained["weights"]|trained["inputs"])
    case,=cfg["trials"]
    learned={k:v for k,v in trained["weights"].items() if "/learned_projected_" in k}
    data=read(actions)
    s=data["selected"]
    if (DIAGNOSTIC_HOLDOUT!=TREE or TREE in trained["training_trees"] or data["tree"]!=TREE or
            tuple(s["station"]["park"])!=tuple(case["park"]) or case["site"]!=data["site"] or len(learned)!=3):
        raise ValueError("Independent fit of this tree's recorded action bank is required")
    base_q=Rotation.from_quat(s["station"]["base"][3:])
    offered=[dict(index=x["index"],nominal_planned_cost_s=x["approach_duration_s"],
                  world_direction=base_q.apply(x["approach_direction_in_base"]).tolist()) for x in s["actions"]]
    out.mkdir(parents=True,exist_ok=False)
    p=out/"online.json"
    inputs=fingerprints([Path(__file__),*orig,actions,forecast])|learned
    save(p,dict(inputs=inputs,tree=TREE,site=data["site"],checkpoints=learned,offered=offered,
                scope="Same diagnosed tree, never fit on it. Uses live wrist frames and the trained reward only to "
                      "rank checked geometric parameters of an accepted VLA action. No terminal renders at runtime."))
    for name,data_ in (("departure",departure),("switch",switch),("cohort",cohort)):
        save(out/f"{name}.json",data_)
    files=[out/f"{n}.json" for n in ("departure","switch","cohort","online")]
    save(out/"trial.json",trial|dict(inputs=trial["inputs"]|inputs|fingerprints(files)))


def load(weights):
    require_hashes(weights)
    nets=[]
    for name in sorted(weights):
        with np.load(name,allow_pickle=False) as f:
            center,scale=f["center"],f["scale"]
            n=len(center)
            net=nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,1))
            net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files if k not in ("center","scale")})
            nets.append((net.eval(),center,scale))
    return nets,len(nets[0][1])


def attach(base,cfg,bank,fixed,nets,width):
    from .anchored_reach import transport_angle
    from .stem_transport_capture import MID_M

    active=cfg|dict(alternate=dict(cfg["alternate"]))

    class Forecast(fixed(base,active)):
        def sniff(self):
            arm=self.arm
            approve=unique(arm.report["events"],"task_policy_step",action="ADVANCE",accepted=True)
            if (not approve or approve["guard_state"]!="pregrasp" or approve["model"]!=self.model or
                    self.approach_frame is None or not arm.parking_engaged or self.recording or self.close_stamp is not None):
                raise RuntimeError("The learned forecast cannot authorize its own ADVANCE")
            reference=self.approach_frame
            early=self.frame(reference)
            start=self.current()
            if pose_gap(start,early["tcp"])[0]>.001:
                raise RuntimeError("Pre-action RGB-D does not match the real canonical pregrasp")
            self.move(start[:3]+MID_M*np.asarray(self.direction),start[3:])
            step,_,wa,ov=reference
            self.observe(step,"_forecast_canonical_mid",after=(wa,ov))
            mid=self.frame(self.approach_frame)
            traveled=progress(early,mid)
            body=arm.wait_observation()["base_in_world"]
            if abs(traveled-MID_M)>.0015 or pose_gap(early["base"],body)[0]>.004:
                raise RuntimeError("The canonical view left its checked stand-off envelope")
            rows=[input_only(early,FULL_M),input_only(mid,FULL_M-traveled)]
            anchors=[sensed(row|dict(prob=p),self.axis_head["early_cutoff"]) for row,p in zip(rows,maps(
                     self.axis_head["early"],"depth_mask",rows,"cpu"),strict=True)]
            contexts=[(frame,cloud(frame["depth"])) for frame in (early,mid)]
            oracle=self.paper_chain.checks
            oracle.inspect_start(arm.state())
            measured=[]
            for item in bank["offered"]:
                direction=item["world_direction"]
                a=transport_angle(direction,body,oracle.grasp,oracle.shoulder,oracle.stem)
                scene=oracle.check(*a)
                receipt=item|dict(complete=scene["labels"]==[1]*4,labels=scene["labels"],actual_angles=a)
                if receipt["complete"] and oracle.last_staging is not None:
                    q=oracle.last_staging[3]
                    vf,hint=describe(contexts,anchors,[*oracle.grasp,*q],body,a,item["nominal_planned_cost_s"])
                    receipt.update(features=vf.tolist(),geometric_hint=hint)
                measured.append(receipt)
            legal=[v for v in measured if "features" in v]
            if len(legal)<2:
                arm.event("online_terminal_forecast_insufficient_actions",records=measured)
                raise RuntimeError("Need at least two live legal directions to test the learned action selector")
            for score,e in zip(np.mean([output_scores(f,legal,width) for f in nets],axis=0),legal,strict=True):
                e["learned_score"]=float(score)
            best=max(legal,key=lambda q:(q["learned_score"],-q["index"]))
            active["alternate"]=dict(direction=best["world_direction"])
            paths=[Path(x["path"]) for x in (early,mid)]
            arm.event("online_terminal_forecast_choice",model=self.model,step=approve["step"],choice=best["index"],
                      measurements=measured,early_frames=fingerprints(paths),source_model=bank["checkpoints"],
                      RGBD_stamps_ns=[early["stamp"],mid["stamp"]],available_learned_axes=sum(a is not None for a in anchors))
            if pose_gap(body,arm.wait_observation()["base_in_world"])[0]>.004 or pose_gap(mid["tcp"],self.current())[0]>.001:
                raise RuntimeError("Candidate forecasting is too stale to authorize arm motion")
            return super().sniff()

    return Forecast


def run(root,out):
    from . import terminal_view_departure,terminal_view_switch

    cfg=read(root/"online.json")
    require_hashes(cfg["inputs"])
    net,width=load(cfg["checkpoints"])
    original=terminal_view_switch.bridge
    try:
        terminal_view_switch.bridge=lambda base,guard:attach(base,guard,cfg,original,net,width)
        terminal_view_departure.run(root,out)
    finally:
        terminal_view_switch.bridge=original


def batch(root):
    parent=root/"runs"
    parent.mkdir()
    out=parent/f"tree_{TREE:03d}_{MODE}"
    args=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out)]
    with out.with_suffix(".log").open("x",buffering=1) as log:
        code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(argv=args,tree=TREE,mode=MODE,code=code))
    print(json.dumps(dict(tree=TREE,code=code)),flush=True)


def audit(root,out):
    from .terminal_view_departure import audit as departure

    cfg=read(root/"online.json")
    require_hashes(cfg["inputs"])
    stage=out.with_name("verified_departure_and_picker.json")
    departure(root,stage)
    data=read(stage)
    trace=root/"runs"/f"tree_{TREE:03d}_{MODE}"/"harvest.json"
    h=read(trace)["events"] if trace.is_file() else []
    chosen=unique(h,"online_terminal_forecast_choice")
    switch=unique(h,"advance_direction_rechecked")
    inputs=fingerprints([root/"online.json",stage])
    if chosen:
        require_hashes(chosen["early_frames"]|chosen["source_model"])
        inputs |= chosen["early_frames"]|chosen["source_model"]|fingerprints([trace])
        checked=[x for x in chosen["measurements"] if x.get("learned_score") is not None]
        best=max(checked,key=lambda q:(q["learned_score"],-q["index"]))
        if (len(checked)<2 or not best["complete"] or best["index"]!=chosen["choice"] or
                chosen["source_model"]!=cfg["checkpoints"] or switch and switch["direction"]!=best["world_direction"]):
            raise ValueError("Executed direction must come from the frozen model and verified live candidates")
    if data["physical"]["mobile"]["full_task"] and not chosen:
        raise ValueError("Missing native online selection")
    save(out,dict(physical=data,selection=chosen,inputs=inputs,scope=cfg["scope"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for k in ("root","base","actions","model","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.base,a.actions,a.model,a.root)
    elif a.action=="run":
        run(a.root,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        audit(a.root,a.output)


if __name__=="__main__":
    main()
