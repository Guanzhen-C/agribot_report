"""Plot the selected renderer's actual same-fruit view reversals and policy results."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .stem_axis import CROP


def render(captures,scores,out):
    sample,result=read(captures),read(scores)
    require_hashes(sample["inputs"]|result["inputs"])
    rows=[r for r in sample["records"] if r["tree"]==80]
    if len(rows)!=2 or rows[0]["site"]!=rows[1]["site"]:
        raise ValueError("Require the same two held-out Tree 80 optical interventions")
    table=result["results"]["all"]
    order=("pitch","projected","v32_frozen","pose_only","vision_plain","vision_paired","observed_upper_bound")
    titles=("Higher pitch","Depth projection","Previous visual model","Pose-only network",
            "New visual network","With paired loss","Available-view ceiling")
    colors=("#54636d","#507b8c","#858e98","#ac8063","#076f64","#55a396","#344556")
    fig=plt.figure(figsize=(11.8,5.6),layout="constrained")
    grid=fig.add_gridspec(1,2,width_ratios=(1.2,1.))
    part=fig.add_subfigure(grid[0,0]); axes=part.subplots(2,2)
    part.suptitle("Tree 80: same fruit, same positions, different occlusion",fontsize=11,fontweight="bold")
    for row,(data,tag) in enumerate(zip(rows,("Mask aimed at higher pitch","Mask aimed at lower pitch"),strict=True)):
        for col,orientation in enumerate((1,2)):
            f=data["frames"][str(orientation)]
            with np.load(f["terminal"]["path"],allow_pickle=False) as a:
                rr=a["wrist_rgb"][CROP]
            axes[row,col].imshow(rr)
            axes[row,col].set_title(f"{tag}\nDirection {orientation} | {f['labels']['paired_points']} stem samples",fontsize=9)
            axes[row,col].set_axis_off()
    ax=fig.add_subplot(grid[0,1])
    b=np.arange(len(order))
    we=[table[k]["visible"] for k in order]
    ax.barh(b,we,color=colors,height=.56)
    for i,n in enumerate(we):
        ax.text(n+.19,i,f"{n}/12",va="center",fontsize=10)
    ax.set(yticks=b,yticklabels=titles,xlim=(0,12.7),xticks=range(0,13,2),xlabel="Profiles with usable terminal depth",
           title="Held out: 6 trees, 2 mask placements per tree")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.17)
    ax.spines[["right","top","left"]].set_visible(False)
    fig.suptitle("Action-conditioned stem observability under controlled occlusion",fontsize=14,fontweight="bold")
    fig.savefig(out,facecolor="white",dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("captures","scores","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    render(a.captures,a.scores,a.output)


if __name__=="__main__":
    main()
