"""Render measured stages of both completed, loaded mobile trajectories."""

import argparse
from pathlib import Path

import numpy as np

from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import pose_gap


def render(source,out):
    import matplotlib.pyplot as plt

    proof = read(source)
    require_hashes(proof["inputs"])
    cases = [r for r in proof["rows"] if r["full_task"] and r["single"]]
    if len(cases)!=2:
        raise ValueError("The figure requires both measured replications")
    fig,axes = plt.subplots(2,5,figsize=(14.7,6.8),layout="constrained")
    inputs = fingerprints([Path(__file__),source])
    rows = []
    for i,r in enumerate(cases):
        launch = r["handoff"]["initial"]
        side = r["handoff"]["geometry"]["records"][0]
        a,b = r["applied"]
        delta = 1000*pose_gap(a["actual"],b["actual"])[0]
        m = r["mobile"]
        exit_ = m["egress"]["travel_m"]
        names = (("Initial branch occlusion",launch["raw"],"Original pregrasp veto"),
                 ("Checked side view",side["raw"],"Observation only"),
                 ("First fresh landmark",a["frame"],"Stem axis verified"),
                 ("Second fresh landmark",b["frame"],f"{delta:.1f} mm between exposures"),
                 ("Terminal recheck",m["axis"]["after_frame"],f"Both pads confirmed\n{exit_:.3f} m loaded exit"))
        rows.append(dict(run=r["job"]["id"],frames=[f for _,f,_ in names],exit_m=exit_,baseline_mm=delta))
        for j,(title,raw,caption) in enumerate(names):
            ax = axes[i,j]
            require_hashes({raw:proof["inputs"][raw]})
            inputs[raw] = proof["inputs"][raw]
            with np.load(raw,allow_pickle=False) as camera:
                ax.imshow(camera["wrist_rgb"][CROP])
            ax.set_xticks([])
            ax.set_yticks([])
            if i==0:
                ax.set_title(title,fontsize=11,weight="bold")
            if j==0:
                ax.set_ylabel(f"Replication {i+1}",fontsize=10,weight="bold")
            ax.set_xlabel(caption,fontsize=9)
    fig.suptitle("Fresh stem evidence from side observation through physical mobile harvesting",
                 weight="bold",fontsize=14)
    fig.savefig(out,dpi=170,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(inputs=inputs|fingerprints([out]),rows=rows,
         scope="Original Gazebo RGB crops from the independent audited runs; no rendered reconstructions."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","output"):
        p.add_argument("--"+k,required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    render(a.source,a.output)
