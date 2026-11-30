"""Show mobile progression and static admission on separately defined denominators."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read


STAGES=("park","target","planned","bilateral","deposited","full_task")
NAMES=("Parked","Bound target","Plan bank","Contact","In tray","Loaded exit")
METHODS=("camera","arm","transport","nominal_joint","robust_joint")
RANKERS=("Camera","Arm","Transport","Joint nominal","Joint robust")
COLORS=("#1d7567","#b85a42")
INK="#243247"


def render(mobile_path,static_paths,output):
    actual=read(mobile_path)
    registries=list(map(read,static_paths))
    for report in (actual,*registries):
        require_hashes(report["inputs"])
    if len(registries)!=2 or any(r["tree_count"]!=12 for r in registries) or any(not p["both_measured"] for p in actual["pairs"]):
        raise ValueError("Both complete static layouts and the complete registered mobile matrix are required")
    fig,(run,parks)=plt.subplots(1,2,figsize=(12.6,4.2),layout="constrained")
    x=np.arange(len(STAGES))
    for method,color,offset,explain in zip(("learned","projected"),COLORS,(-.18,.18),("Learned score","Geometric score"),strict=True):
        observed=actual["methods"][method]["phases"]
        values=[observed.get(s,0) for s in STAGES]
        bars=run.bar(x+offset,values,width=.34,color=color,label=explain)
        run.bar_label(bars,padding=3,fontsize=9,color=INK)
    n=len(actual["pairs"])
    run.set(xticks=x,xticklabels=NAMES,ylim=(0,n+1.8),ylabel=f"Native attempts reaching each stage (out of {n} per score)")
    run.set_title("A  New-tree mobile execution",loc="left",fontweight="bold",fontsize=11)
    run.legend(loc="upper right",frameon=False,ncol=2,fontsize=8)
    y=np.arange(len(METHODS))
    for k,color,offset,label in zip(("nominal_joint","robust_joint"),COLORS,(-.16,.16),("Nominal","Robust across 5 poses"),strict=True):
        values=[sum(len(f["per_method"][m][k]) for f in registries) for m in METHODS]
        bars=parks.barh(y+offset,values,height=.3,color=color,label=label)
        parks.bar_label(bars,padding=3,fontsize=9,color=INK)
    parks.set(yticks=y,yticklabels=RANKERS,xlim=(0,25.),xlabel="Trees with joint visual and arm admission (out of 24)")
    parks.invert_yaxis()
    parks.set_title("B  Static parking nomination",loc="left",fontweight="bold",fontsize=11)
    parks.legend(loc="lower right",frameon=False,fontsize=8)
    for axis in (run,parks):
        axis.spines[["top","right"]].set_visible(False)
        axis.set_axisbelow(True)
    run.grid(axis="y",alpha=.15)
    parks.grid(axis="x",alpha=.15)
    fig.suptitle("Same orchard platform, distinct experimental endpoints",fontweight="bold",color=INK)
    fig.savefig(output,dpi=170,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("mobile","central","open-v","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    render(a.mobile,[a.central,a.open_v],a.output)
