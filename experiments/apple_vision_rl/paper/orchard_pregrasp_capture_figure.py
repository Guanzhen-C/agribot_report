"""Show the actual model crops and pregrasp margins from the capture-only trial."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read


def render(path,out):
    r=read(path)
    require_hashes(r["inputs"])
    if not r["test_only"] or len(r["votes"])!=4:
        raise ValueError("Need the original four capture-only votes")
    fig=plt.figure(figsize=(11.,5.7),layout="constrained")
    rows=fig.add_gridspec(2,4,height_ratios=(1.4,1.))
    names=("Original","Same pose","Retracted 1","Retracted 2")
    for i,(v,label) in enumerate(zip(r["votes"],names,strict=True)):
        ax=fig.add_subplot(rows[0,i])
        with np.load(v["encoded"],allow_pickle=False) as f:
            ax.imshow(f["views"][0].transpose(1,2,0))
        ax.set_title(f"{label}  |  {r['measured_shift_m'][i]*1000:.2f} mm",fontsize=9.5,fontweight="bold")
        ax.axis("off")
    chart=fig.add_subplot(rows[1,:])
    margins=[q["margin"] for q in r["votes"]]
    chart.bar(names,margins,color=["#b85a42" if q<r["margin"] else "#1d7567" for q in margins],width=.54)
    for i,m in enumerate(margins):
        chart.text(i,max(m+.025,r["margin"]+.035),f"{m:.3f}",ha="center",va="bottom",fontsize=10)
    chart.axhline(r["margin"],ls="--",lw=1.35,color="#253348",label="Frozen acceptance margin 0.12")
    chart.set(ylabel="SmolVLA score margin",ylim=(0,1.28))
    chart.legend(loc="upper left",frameon=False,fontsize=9)
    chart.spines[["top","right"]].set_visible(False)
    chart.grid(axis="y",alpha=.14)
    chart.set_axisbelow(True)
    fig.suptitle(f"Tree {r['tree']} | native wrist-camera inputs | observation only, no harvest",fontweight="bold",color="#253348")
    fig.savefig(out,bbox_inches="tight",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("report","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    render(a.report,a.output)
