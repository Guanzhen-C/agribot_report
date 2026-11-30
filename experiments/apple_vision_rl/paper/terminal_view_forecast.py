"""Forecast terminal stem evidence from common early RGB-D and prospective arm geometry."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import CROP, STEM_RADIUS_M
from .stem_axis_benchmark import load_models, maps
from .stem_transport import frame_transform, line_at
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import sensed
from .terminal_view_plan import SCHEMA


SEEDS = (309,601,997)
FOCAL = 320./math.tan(WRIST_FOV/2.)
FUTURE_NS = (-.0255,-.020,-.014,-.0085)
MAX_FILLED_GAP = .003
CANONICAL_CONTEXT = ("early","middle")
DIAGNOSTIC_HOLDOUT = 207
GEOMETRY_SIZE = 10
WRIST = wrist_orientation_in_shell()


def uvz(shell):
    optical = WRIST.inv().apply(np.asarray(shell)-CAMERA)
    depth = optical[:,0]
    divisor = np.where(depth>.020,depth,1.)
    u,v = (np.rint(k-f*FOCAL/divisor).astype(int) for k,f in ((320,optical[:,1]),(240,optical[:,2])))
    ok = (depth>.020)&(depth<.60)&(u>=0)&(u<640)&(v>=0)&(v<480)
    return u,v,depth,ok


def cloud(depth):
    d=depth[::2,::2]
    v,u=np.nonzero(np.isfinite(d)&(d>.024)&(d<.50))
    mm=d[v,u]
    rays=np.column_stack((mm,(320-2*u)*mm/FOCAL,(240-2*v)*mm/FOCAL))
    points = CAMERA+WRIST.apply(rays)
    # Reproject scene surfaces, not the hardware rigidly attached to the first camera.
    return points[points[:,2]>TCP[2]+.009]


def visibility(ray_shell, observed):
    x,y,z,inside = uvz(observed)
    buf=np.full((240,320),np.inf)
    np.minimum.at(buf,(y[inside]//2,x[inside]//2),z[inside])
    # A one-bin splat tolerates sparse points but still treats unseen cells as unknown.
    buf=minimum_filter(buf,size=3,mode="constant",cval=np.inf)
    x,y,z,inside=uvz(ray_shell)
    hit=inside&(x>=CROP[1].start)&(x<CROP[1].stop)&(y>=CROP[0].start)&(y<CROP[0].stop)
    result=np.zeros((len(z),5),dtype=np.float32)
    result[~hit,4]=1.
    got=buf[y[hit]//2,x[hit]//2]
    obs=np.isfinite(got)
    diff=got-z[hit]
    result[hit]=np.column_stack((obs&(abs(diff)<=MAX_FILLED_GAP),obs&(diff< -MAX_FILLED_GAP),
                                 obs&(diff>MAX_FILLED_GAP),~obs,np.zeros(len(diff),dtype=bool)))
    return result


def plausible_axis(anchors, goal, body):
    moved = []
    for x in anchors:
        if x is None:
            continue
        axis=frame_transform(x["axis"],x["tcp"],x["base"],goal,body)
        try:
            hit = np.stack([line_at(axis,p) for p in FUTURE_NS])
        except ValueError:
            continue
        if np.max(np.abs(hit[:,1]))<.020 and np.max(abs(hit[:,2]-TCP[2]))<.024:
            moved.append(hit)
    if moved:
        return np.mean(moved,axis=0),len(moved)
    # Coarse fallback from planned open-jaw geometry, not the catalogue target coordinates.
    vertical=(Rotation.from_quat(body[3:])*Rotation.from_quat(goal[3:])).inv().apply([0.,0.,1.])
    if abs(vertical[0])<.7:
        raise ValueError("Candidate cannot predict a graspable vertical stem axis")
    return TCP+np.array(FUTURE_NS)[:,None]*vertical[None,:]/vertical[0],0


def ray_samples(axis):
    direction=axis[-1]-axis[0]
    direction/=np.linalg.norm(direction)
    a=np.cross(direction,[0.,1.,0.])
    a/=np.linalg.norm(a)
    b=np.cross(direction,a)
    theta=np.linspace(0.,math.tau,16,endpoint=False)
    around=np.cos(theta)[:,None]*a+np.sin(theta)[:,None]*b
    near=axis[:,None,:]+STEM_RADIUS_M*around
    facing=np.sum(around[None,:,:]*(CAMERA-near),axis=-1)>0.
    return near,facing


def describe(contexts, anchors, terminal, body, angle, cost):
    first=contexts[0][0]
    pose=Rotation.from_quat(first["tcp"][3:]).inv()*Rotation.from_quat(terminal[3:])
    delta=Rotation.from_quat(first["tcp"][3:]).inv().apply(np.subtract(terminal[:3],first["tcp"][:3]))
    base_features=[*delta/.075,*pose.as_rotvec()/.65,math.sin(angle[0]),math.cos(angle[0]),angle[1]/.4,cost/8.]
    axis,n=plausible_axis(anchors,terminal,body)
    near,front=ray_samples(axis)
    future=[]
    for frame,points in contexts:
        old=frame_transform(points,frame["tcp"],frame["base"],terminal,body)
        mask=visibility(near.reshape(-1,3),old).reshape(*front.shape,5)
        stats=(mask*front[...,None]).sum(axis=1)/np.maximum(1,front.sum(axis=1))[:,None]
        future.append(stats)
    rays=np.stack(future)
    support,blocked,free,unknown,cropped=rays.mean(axis=(0,1))
    hint=float(support-.9*blocked+.10*free-.25*unknown-.8*cropped)
    return np.r_[base_features,rays.flatten(),n/2.,axis[:,1:3].flatten()/.08].astype(np.float32),hint


def features(capture, labels, fit):
    src,truth,frozen=[read(p) for p in (capture,labels,fit)]
    require_hashes(src["inputs"]|truth["inputs"]|frozen["plan"])
    from .catalog import file_hash

    if src["schema"]!=SCHEMA or truth["inputs"].get(str(capture))!=file_hash(capture):
        raise ValueError("Use the corresponding checked action bank")
    config=frozen["heads"][frozen["selected"]]
    model=load_models(config,"cpu")
    sources=fingerprints([capture,labels,fit,Path(__file__)])|config["weights"]
    target={r["tree"]:r for r in truth["records"]}
    rows=[]
    for r in src["records"]:
        t=r["tree"]
        case=dict(tree=t,site=r["site"],split=r["split"],earlier_group=r.get("earlier_group"),cases=[])
        rows.append(case)
        scored=target[t]
        if scored["site"]!=r["site"] or not r["selected"]:
            continue
        reference=r["frames"]["0"]
        signed=[reference[k] for k in CANONICAL_CONTEXT]
        if any("path" not in u for u in signed):
            case["missing_context"]=True
            continue
        require_hashes({u["path"]:u["sha256"] for u in signed})
        sources.update({u["path"]:u["sha256"] for u in signed})
        initial,mid=[rgbd(Path(u["path"])) for u in signed]
        observations=[input_only(initial,FULL_M),input_only(mid,FULL_M-progress(initial,mid))]
        anchors=[sensed(b|dict(prob=s),config["cutoff"]) for b,s in zip(
            observations,maps(model,"depth_mask",observations,"cpu"),strict=True)]
        contexts=[(raw,cloud(raw["depth"])) for raw in (initial,mid)]
        body=r["selected"]["station"]["base"]
        for action,proved in zip(r["selected"]["actions"],scored["rows"],strict=True):
            i=action["index"]
            if i!=proved["index"] or proved["status"]!="measured":
                raise ValueError("Freeze a complete labelled candidate set before scoring")
            cost=action["approach_duration_s"]
            vector,hint=describe(contexts,anchors,action["poses"]["terminal"]["tcp"],body,action["angle"],cost)
            case["cases"].append(dict(index=i,angle=action["angle"],duration_s=cost,projected_hint=hint,
                 features=vector.tolist(),observed=proved["verified"],points=proved["paired_points"]))
        case["pre_action_images"]=[u["path"] for u in signed]
        case["good_source_axes"]=sum(a is not None for a in anchors)
    return rows,sources


def train(rows, n, seed):
    torch.manual_seed(seed)
    samples=[x for c in rows for x in c["cases"]]
    weights=np.concatenate([np.full(len(r["cases"]),1./len(r["cases"])) for r in rows])
    x=np.asarray([s["features"][:n] for s in samples],dtype=np.float32)
    center=x.mean(axis=0)
    scale=np.maximum(.06,x.std(axis=0))
    x=torch.from_numpy(np.clip((x-center)/scale,-5.,5.))
    y=torch.tensor(np.log1p([s["points"] for s in samples])/6.5,dtype=torch.float32)
    importance=torch.tensor(weights/weights.mean(),dtype=torch.float32)
    net=nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,1))
    fit=torch.optim.AdamW(net.parameters(),lr=.013,weight_decay=.03)
    trace=[]
    begin=0
    for row in rows:
        end=begin+len(row["cases"])
        if end-begin>1:
            trace.append(slice(begin,end))
        begin=end
    for _ in range(145):
        guess=net(x)[:,0]
        loss=(importance*(guess-y).square()).mean()
        extra=[F.smooth_l1_loss(guess[k,None]-guess[None,k],y[k,None]-y[None,k]) for k in trace]
        if extra:
            loss+=.7*torch.stack(extra).mean()
        fit.zero_grad(set_to_none=True)
        loss.backward()
        fit.step()
    return net.eval(),center,scale


def output_scores(fitted,cases,n):
    net,center,scale=fitted
    x=np.asarray([s["features"][:n] for s in cases],dtype=np.float32)
    with torch.inference_mode():
        return net(torch.from_numpy(np.clip((x-center)/scale,-5.,5.)))[:,0].numpy()


def policies(cases,fits):
    if not cases:
        return {}
    hints={"fixed":[-x["index"] for x in cases],"shortest":[-x["duration_s"] for x in cases],
           "pitch":[x["angle"][1] for x in cases],"projected":[x["projected_hint"] for x in cases]}
    for name,n,ensemble in fits:
        hints[name]=np.mean([output_scores(f,cases,n) for f in ensemble],axis=0)
    hints["observed_upper_bound"]=[x["points"] for x in cases]
    return {m:int(np.argmax(v)) for m,v in hints.items()}


def comparison(rows, models):
    evaluated=[]
    for r in rows:
        cases=r["cases"]
        selection=policies(cases,models)
        peak=max((n["points"] for n in cases),default=None)
        evaluated.append({k:v for k,v in r.items() if k!="cases"}|dict(action_count=len(cases),
            chosen={m:dict(index=c,observed=cases[c]["observed"],points=cases[c]["points"],
                           regret=peak-cases[c]["points"]) for m,c in selection.items()}))
    return evaluated


def totals(rows):
    counts=Counter()
    for r in rows:
        counts["registered"]+=1
        counts["with_action"]+=bool(r["action_count"])
        for m,x in r["chosen"].items():
            counts[m+"_observable"]+=x["observed"]
            counts[m+"_points"]+=x["points"]
            counts[m+"_regret"]+=x["regret"]
    return dict(counts)


def run(capture,label,fit,output):
    torch.set_num_threads(2)
    rows,source=features(capture,label,fit)
    planned=[r for r in rows if r["split"]=="train" and r["cases"]]
    p_cal=[r for r in rows if r["split"]=="calibration" and r["cases"]]
    # Explicit exploratory re-use of earlier mechanical trees. Keep the primary split unchanged.
    boot=[r for r in rows if r["split"]=="diagnostic" and r["tree"]!=DIAGNOSTIC_HOLDOUT and r["cases"]]
    diagnosed=[r for r in rows if r["split"]=="diagnostic" and r["tree"]==DIAGNOSTIC_HOLDOUT]
    train_rows=planned+boot
    if not boot or len(train_rows)<5 or DIAGNOSTIC_HOLDOUT in {r["tree"] for r in train_rows}:
        raise ValueError("Insufficient tree-disjoint exploratory bank")
    output.mkdir(parents=True,exist_ok=False)
    width=len(train_rows[0]["cases"][0]["features"])
    models=[]
    weights={}
    for name,n in (("learned_pose",GEOMETRY_SIZE),("learned_projected",width)):
        result=[train(train_rows,n,s) for s in SEEDS]
        models.append((name,n,result))
        for seed,(net,center,scale) in zip(SEEDS,result,strict=True):
            p=output/f"{name}_{seed}.npz"
            np.savez_compressed(p,center=center,scale=scale,**{k:v.numpy() for k,v in net.state_dict().items()})
            weights |= fingerprints([p])
    strict_test=[r for r in rows if r["split"]=="test"]
    sets=dict(prospective_no_fit=comparison(strict_test,[]),
              exploratory_legacy_fit=comparison(strict_test,models),
              diagnosed_207_never_fitted=comparison(diagnosed,models))
    tallies={k:totals(v) for k,v in sets.items()}
    save(output/"camera_features.json",dict(rows=rows,inputs=source,scope="Only the same first planned stop's two earlier "
         "RGB-D frames and prospective TCP enter policy features; late labels are stored separately from feature construction."))
    save(output/"report.json",dict(inputs=source|fingerprints([output/"camera_features.json"]),weights=weights,
         training_trees=[r["tree"] for r in train_rows],training_actions=sum(len(r["cases"]) for r in train_rows),
         primary_fitting_trees_without_contrast=[r["tree"] for r in planned],calibration_action_trees=[r["tree"] for r in p_cal],
         prediction=sets,totals=tallies,scope="One-step offline action-value forecast, not a deployed policy. Primary optics cohort "
         "lacked negative fitted labels. Models use eight older diagnostic trees alongside the primary positives; "
         "previously diagnosed tree 207 was never fitted or used as validation, and is not a blind generalization test. "
         "Compare same-case support and report all screened-out trees."))
    print(json.dumps(tallies),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("capture","labels","fit","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.capture,a.labels,a.fit,a.output)


if __name__=="__main__":
    main()
