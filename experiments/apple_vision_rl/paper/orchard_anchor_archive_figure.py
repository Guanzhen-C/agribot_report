"""Plot archive latency and the final unchanged native observation reserve."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .orchard_anchor_archive_trial import MODES, POLICIES, SCHEMA


def figure(source, out):
    p = read(source)
    require_hashes(p["inputs"])
    if p["schema"] != SCHEMA or p["pending"] or len(p["rows"])!=8:
        raise ValueError("The paired figure needs every preregistered timing trial")
    table = {(r["block"],r["policy"],r["mode"]):r for r in p["rows"]}
    labels = [(b,m) for b in (1,2) for m in POLICIES]
    fig,(left,right) = plt.subplots(1,2,figsize=(11.5,4.4),gridspec_kw={"width_ratios":[1.0,1.12]})
    fig.subplots_adjust(left=.193,right=.956,bottom=.28,top=.779,wspace=.32)
    names = {POLICIES[0]:"Contact policy",POLICIES[1]:"Geometry"}
    colors = ("#b36747","#316c6e")
    y = np.arange(len(labels))
    for j,mode in enumerate(MODES):
        label = "Compressed" if j==0 else "Uncompressed"
        positions = y+(j-.5)*.25
        values = [table[(*row,mode)] for row in labels]
        a = [sum(e["serialize_ns"] for e in r["anchors"][:2])*1e-6 if len(r["anchors"])>=2 else None for r in values]
        b = [r["budget"][-1]["slack_s"]*1000. if len(r["budget"])==4 else None for r in values]
        for ax,data in ((left,a),(right,b)):
            chosen = [i for i,v in enumerate(data) if v is not None]
            ax.barh(positions[chosen],[data[i] for i in chosen],height=.18,color=colors[j],label=label,zorder=3)
            for n,v in enumerate(data):
                if v is None:
                    ax.text(0,positions[n],"  Not reached",va="center",fontsize=8,color="#65717a")
                else:
                    ax.annotate(f"{v:.0f}",(v,positions[n]),xytext=(4 if v>=0 else -4,0),textcoords="offset points",
                                va="center",ha="left" if v>=0 else "right",fontsize=8,color="#222b34")
    for ax in (left,right):
        ax.set(ylim=(3.55,-.55),yticks=y)
        ax.grid(axis="x",color="#e3e8ec",zorder=0)
        ax.margins(x=.15)
    left.set(yticklabels=[f"{names[m]}  |  Repeat {b}" for b,m in labels],xlabel="Wall time (ms)",
             title="A  Archive first two verified frames")
    right.set(yticklabels=[],xlabel="Simulation time remaining (ms)",title="B  Reserve before terminal dispatch")
    right.axvline(0,color="#515861",linestyle="--",linewidth=.9,zorder=1)
    fig.suptitle("Lossless wrist archives under the same eight-second gate",fontsize=15,fontweight="semibold",y=.936)
    fig.legend(*left.get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.596,.085))
    fig.text(.193,.038,"Eight cold repetitions at one development park. Unobserved stages stay in the execution ledger.",fontsize=9)
    fig.savefig(out,dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("verified","output"):
        parser.add_argument("--"+name,required=True,type=lambda v:Path(v).resolve())
    args = parser.parse_args()
    figure(args.verified,args.output)
