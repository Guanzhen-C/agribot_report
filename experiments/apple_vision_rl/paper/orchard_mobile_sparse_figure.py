"""Show pregrasp acquisition attrition and the actual low-support wrist depth."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from vla_wire import DEPTH_ROI
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_sparse_depth_fit import near


def report(root):
    checked = root/"drive_verified.json"
    witness = root/"prospective_capture/verified.json"
    chambers = [f for label in ("central_leader","open_v")
                if (f := root/"measured_stops"/label/"verified.json").is_file()]
    inputs = fingerprints([Path(__file__),checked,witness,*chambers])
    drive, mobile = read(checked),read(witness)
    cameras = {}
    for f in chambers:
        a = read(f)
        cameras |= a["parks"]
        inputs |= a["inputs"]
    inputs |= drive["inputs"]|mobile["inputs"]
    require_hashes(inputs)
    if drive["pending"] or mobile["pending"]:
        raise ValueError("Do not render a partial prefix as a complete acquisition cohort")
    stops = {r["park_id"] for r in drive["rows"] if r["passed"]}
    home = root/"prospective_capture/roster.json"
    roster = read(home)
    jobs = {p["id"]:p["park_id"] for p in roster["cases"]}
    captures = {jobs[r["id"]]:r for r in mobile["rows"]}
    if set(cameras) != stops or set(captures) != {k for k,v in cameras.items() if v["robust_joint"]}:
        raise ValueError("The recordings differ from the complete preregistered qualification course")
    if any(r["id"] not in jobs for r in mobile["rows"]):
        raise ValueError("An unknown capture replaced the original target")
    alive = [{r["park_id"] for r in drive["rows"]},stops,{k for k,s in cameras.items() if s["all_views"]},
             set(captures),{k for k,r in captures.items() if r["complete"]}]
    if not alive[-1]:
        raise ValueError("No verified raw wrist sequence to illustrate")
    fig = plt.figure(figsize=(12.1,5.3))
    panels = fig.add_gridspec(2,3,left=.19,right=.97,bottom=.15,top=.82,wspace=.25,hspace=.47,
                              width_ratios=[1.65,1,1])
    panel = fig.add_subplot(panels[:,0])
    labels = ("New locked routes","Drive and rest","Front RGB-D cue","Cue + 2 arm directions","Full open-wrist capture")
    size = list(map(len,alive))
    y = np.arange(len(labels))
    panel.barh(y,size,height=.54,color=("#546a7f","#3d7276","#9b8156","#386d76","#286853"),zorder=3)
    panel.set(xlim=(0,max(size)+.75),xticks=range(max(size)+1),yticks=y,yticklabels=labels,
              ylim=(len(labels)-.45,-.55),xlabel="Distinct development targets",title="Admission at measured stops")
    panel.grid(axis="x",color="#e1e6ea",zorder=0)
    for i,n in enumerate(size):
        panel.text(n+.11,i,str(n),ha="left",va="center",fontsize=10)
    views = []
    for i,tag in enumerate(sorted(alive[-1])[:2]):
        item = captures[tag]
        for j,group in enumerate((item["groups"][0],next(g for g in item["groups"] if g["offset_m"] > 0)),1):
            ax = fig.add_subplot(panels[i,j])
            ref = group["raw"][0]
            with np.load(ref["path"],allow_pickle=False) as f:
                d = f["wrist_depth_m"][DEPTH_ROI]
            mask = near(d)
            if int(mask.sum()) != group["near_cells"][0] or inputs[ref["path"]] != ref["sha256"]:
                raise ValueError("Only input frames with verified raw near-depth count may be shown")
            x = np.ma.array(d,mask=~mask)
            im = ax.imshow(x,cmap="viridis_r",vmin=.075,vmax=.18,interpolation="nearest")
            ax.set_facecolor("#18232a")
            ax.set(xticks=[],yticks=[],title=f"t{item['tree']}  {'Centered' if j == 1 else '+2 mm shift'}",xlabel=f"{int(mask.sum()):,} near cells")
            views.append(dict(case=tag,path=ref["path"],shown_cells=int(mask.sum()),offset_m=group["offset_m"]))
    fig.suptitle("Wrist RGB-D collected after actual guarded Gazebo arrivals",y=.947,fontsize=15,fontweight="semibold")
    fig.text(.19,.047,"Unmodified depth cropped to the original wrist window (0.075 to 0.180 m). "
             "Open-jaw capture only; no fruit was detached.",fontsize=9)
    destination = root/"native_mobile_observations.png"
    fig.savefig(destination,dpi=200)
    plt.close(fig)
    save(root/"acquisition_summary.json",dict(inputs=inputs|fingerprints([home,destination]),stages=dict(zip(labels,size)),
        coverage={t:dict(tree=captures[t]["tree"], frames=sum(len(g["raw"]) for g in captures[t]["groups"]),
                        near_cells=[n for g in captures[t]["groups"] for n in g["near_cells"]]) for t in sorted(alive[-1])},
        displayed_frames=views,scope="Development evidence; no candidate was selected by a grasp outcome. "
               "Consecutive samples of the same tree are not independent."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    report(p.parse_args().root)
