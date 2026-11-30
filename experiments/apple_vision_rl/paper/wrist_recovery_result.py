"""Audit the two native wrist acquisitions and the separate VLA handoff."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .approach_capture import fingerprints, require_hashes
from .fruit_target import BIND_RADIUS_M
from .heldout_results import unique
from .joint_stations import read, save
from .stem_axis_benchmark import load_models
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import estimate, get_terminal, with_maps
from .wrist_view_geometry import corroborates


def trial(path, old, files, *, stowed):
    m,h = path/"mission.json",path/"harvest.json"
    report, events = read(m),read(h)["events"]
    files.update(fingerprints([m,h,path/"nav_truth.jsonl",path/"arm_commands.jsonl",path/"gazebo_harvest.mp4"]))
    authored = unique(events,"wrist_recovery_initial_cue")
    confirmed = unique(events,"wrist_recovery_two_views")
    bound = unique(events,"paper_visual_target_bound")
    view = unique(events,"paper_visual_target_proposed")
    if report["physical_can"] or report["status"]!="failed" or view["candidates"] or authored["pixel"]!=old["pixel"]:
        raise ValueError("The recorded comparison did not preserve the front camera admission failure")
    views = {e["path"]:e for e in events if e["event"]=="wrist_recovery_observation"}
    if len(views)!=confirmed["executed"] or len(views)!=3 or bound["measured_association_error_m"]>BIND_RADIUS_M:
        raise ValueError("Result did not use three checked observations and the native identity gate")
    for key,e in views.items():
        require_hashes({key:e["sha256"]})
        with np.load(key,allow_pickle=False) as f:
            if int(f["stamp_ns"])!=e["stamp_ns"] or not np.array_equal(f["camera_in_base"],e["camera"]):
                raise ValueError("Camera call and saved measurement disagree")
        files[key] = e["sha256"]
    before,after = (views[confirmed[k]] for k in ("before","after"))
    if not corroborates(before,after) or not math.isclose(confirmed["separation_m"],math.dist(before["camera"][:3],after["camera"][:3])):
        raise ValueError("The original matched camera evidence does not corroborate the target")
    moves = [e for e in events if e["event"]=="task_action_executed"]
    step, = [e for e in events if e["event"]=="task_policy_step" and e["step"]==0]
    handoff = unique(events,"wrist_handoff_stowed")
    if ((handoff is not None)!=stowed or (stowed and (handoff["view_stamp_ns"]>=step["wrist_stamp_ns"] or
            handoff["source_sha256"]!=after["sha256"] or [e["action"] for e in moves]!=["PREGRASP","ADVANCE"])) or
            (not stowed and (step["action"]!="CLOSE" or moves)) or unique(events,"stem_contacts_confirmed") is not None):
        raise ValueError("Unexpected change to the archived VLA action boundary")
    return dict(status=report["status"],error=report["error"],site=bound["site"],bound=bound,views=views,
                camera_baseline_m=confirmed["separation_m"],position_agreement_m=confirmed["center_difference_m"],
                first_action=step["action"],executed=[e["action"] for e in moves],handoff=handoff,paired_paths=[before["path"],after["path"]])


def frozen_optics(path, fit, files):
    report = read(path/"harvest.json")["events"]
    involved = unique(report,"paper_stem_temporal_anchors")
    _,last = [e for e in report if e["event"]=="task_policy_step" and e["guard_state"] in ("pregrasp","at_stem")]
    files.update(fingerprints([fit]))
    cfg = read(fit)
    require_hashes(cfg["plan"])
    selected = cfg["heads"][cfg["selected"]]
    early = load_models(selected,"cpu")
    terminal, cutoff = get_terminal(Path(cfg["late"]))
    a,b,c = [rgbd(p) for p in (Path(involved["original_frame"]),Path(involved["middle_frame"]),
                               path/"whole_task/raw"/f"step_{last['step']:02d}.npz")]
    if (c["stamp"]!=last["wrist_stamp_ns"] or not a["stamp"]<b["stamp"]<c["stamp"]):
        raise ValueError("Use the synchronized raw frames from the rejected decision")
    items = dict(early=input_only(a,FULL_M),middle=input_only(b,FULL_M-progress(a,b)),terminal=input_only(c,None))
    views = with_maps([dict(key="blocked",frames=items)],early,terminal,cutoff)["blocked"]
    files.update(fingerprints([Path(x["path"]) for x in (a,b,c)]))
    return {name:estimate(views,selected["cutoff"],name) for name in ("terminal","early_verified","persistent")}


def figure(run, result, pixel, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    front = run/"whole_task/visual_target_frame.npz"
    views = [front,*map(Path,result["paired_paths"])]
    fig,axes = plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
    for i,(axis,path) in enumerate(zip(axes,views,strict=True)):
        with np.load(path,allow_pickle=False) as rgbd_frame:
            axis.imshow(rgbd_frame["rgb"])
        u,v = pixel if i==0 else [2*x for x in result["views"][str(path)]["target"]["uv"]]
        axis.scatter(u,v,s=130,facecolors="none",edgecolor="#5ff0d1" if i else "#f6bd57",linewidth=1.6)
        axis.set_title(["Forward RGB-D: no detection","Wrist view A: qualified","Wrist view B: corroborated"][i],fontsize=11)
        axis.set_axis_off()
    fig.suptitle("Same orchard fruit, measured wrist parallax",fontsize=16)
    fig.savefig(output,dpi=175)
    plt.close(fig)


def report(args):
    pilot = read(args.protocol)
    require_hashes(pilot["inputs"])
    files = fingerprints([args.protocol,Path(__file__),args.second/"whole_task/visual_target_frame.npz"])
    first = trial(args.first,pilot,files,stowed=False)
    next_ = trial(args.second,pilot,files,stowed=True)
    if first["site"]!=next_["site"]:
        raise ValueError("Target identity changed during the staged intervention")
    optics = frozen_optics(args.second,args.fit,files)
    figure(args.second,next_,pilot["pixel"],args.figure)
    files.update(fingerprints([args.figure]))
    save(args.output,dict(sources=files,first=first,handoff=next_,preclose_offline=optics,
         scope="Post-failure development, guided by a 2D user cue. Two real wrist scans recover identity; no close or cargo completion."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol","first","second","fit","figure","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    report(p.parse_args())


if __name__=="__main__":
    main()
