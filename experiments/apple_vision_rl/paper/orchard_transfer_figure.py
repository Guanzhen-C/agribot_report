"""Show measured terminal traction and native early/late stem support."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .stem_axis import CROP


def run(grade,stem,dest):
    flow,images=read(grade),read(stem)
    require_hashes(flow["inputs"]|images["inputs"])
    q,shortest=(next(r for r in images["rows"] if r["tree"]==207 and r["mode"]==mode and r["stage"]=="diagnosed")
                for mode in ("mechanical_q","shortest"))
    fig=plt.figure(figsize=(12,5.4),layout="constrained")
    gs=fig.add_gridspec(1,2,width_ratios=(1.,1.))
    ax=fig.add_subplot(gs[0,0])
    for tree,color in ((25,"#94422c"),(289,"#00796c")):
        row,=[x for x in flow["records"] if x["tree"]==tree and x["mode"]=="mechanical_q"]
        sample=row["samples"]
        t=np.array([p["remaining_m"] for p in sample])*100.
        ax.plot(t,[p["observed"][0] for p in sample],color=color,lw=2,label=f"Tree {tree}: measured")
        ax.plot(t,[p["corrective_command"][0] for p in sample],color=color,lw=1.5,ls="--",label=f"Tree {tree}: commanded")
    ax.invert_xaxis()
    ax.set(xlabel="Distance remaining along ingress (cm)",ylabel="Forward velocity (m/s)",
           title="Measured speed near the intended park")
    ax.grid(alpha=.2)
    ax.legend(loc="best",frameon=False,fontsize=8,ncol=2)
    views=fig.add_subfigure(gs[0,1])
    views.suptitle("Tree 207 | Same target, measured wrist RGB-D",fontsize=11,fontweight="bold")
    panels=views.subplots(2,2)
    for (row,col),filename,title,count in (
            ((0,0),q["earlier"][0]["path"],"Mechanical Q | early",q["earlier"][0]["native"]["points"]),
            ((0,1),q["terminal"],"Mechanical Q | terminal",q["native_terminal"]["terminal_patch_points"]),
            ((1,0),shortest["terminal"],"Shortest planner | terminal",shortest["native_terminal"]["terminal_patch_points"])):
        panel=panels[row,col]
        with np.load(filename,allow_pickle=False) as frame:
            panel.imshow(frame["wrist_rgb"][CROP])
        panel.set_title(f"{title}\n{count} measured stem points",fontsize=9)
        panel.set_axis_off()
    info=panels[1,1]
    info.set_axis_off()
    info.text(.03,.72,"Two different failures",fontweight="bold",fontsize=10)
    info.text(.03,.60,"Q: stem surface not observed.\n"
             "Shortest: model missed the points.\n"
             "Terminal counts use the required\n"
             "area; exact labels are offline only.",va="top",fontsize=9,linespacing=1.4)
    fig.suptitle("Orchard transfer diagnostics: stopping dynamics and stem observability",fontsize=14,fontweight="bold")
    fig.savefig(dest,dpi=170,facecolor="white")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("grade","stem","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.grade,a.stem,a.output)


if __name__=="__main__":
    main()
