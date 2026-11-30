"""Plot the actual depth pixels and exact replayed pregrasp margins."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read


def draw(cross, pixels, output):
    proof, sample = read(cross), read(pixels)
    require_hashes(proof["inputs"] | sample["inputs"])
    images = []
    for path in proof["files"]:
        with np.load(path,allow_pickle=False) as a:
            images.append(a["views"][1,0])
    fig, axes = plt.subplots(1,3,figsize=(10.7,4.8),gridspec_kw=dict(width_ratios=(1,1,2.35)))
    fig.subplots_adjust(left=.04,right=.955,top=.82,bottom=.17,wspace=.51)
    group_colors = ("#68b6fc","#e9b863","#ff8e7b")
    for ax, frame, caption in zip(axes[:2],images,("A. First observation","B. Next observation"),strict=True):
        ax.imshow(frame,vmin=0,vmax=255,cmap="gray",interpolation="nearest")
        ax.set(xlim=(85,163),ylim=(258,77),title=caption,xticks=[],yticks=[])
        for j, g in enumerate(sample["groups"]):
            y,x = np.mean(g["tensor_pixels"],axis=0)
            ax.scatter(x,y,facecolors="none",edgecolors=group_colors[j],s=64,linewidths=1.45)
            ax.text(x+5,y,str(j+1),color=group_colors[j],fontsize=9,va="center")
    order = ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,1))
    values = {tuple(r["restored_cells"]):r["advance_margin"] for r in sample["rows"]}
    ax = axes[-1]
    y = np.arange(len(order))
    margins = [values[k] for k in order]
    ax.barh(y,margins,color=["#b36653" if m<.12 else "#245f76" for m in margins],height=.57,zorder=3)
    ax.axvline(0.,color="#424b54",linewidth=.8)
    ax.axvline(.12,color="#4c535c",linestyle="--",linewidth=1.,label="Original 0.12 gate")
    ax.set(yticks=y,yticklabels=("Observed", "Cell 1", "Cell 2", "Cell 3", "All 3 cells"),ylim=(4.6,-.6),
           xlim=(-.051,.355), xlabel="Signed ADVANCE margin",title="C. Restore on the next frame")
    ax.grid(axis="x",color="#e0e5ea",zorder=0)
    ax.legend(loc="upper right",fontsize=8,framealpha=1.)
    for row,m in zip(y,margins,strict=True):
        ax.text(max(0.,m)+.007,row,f"{m:.3f}",va="center",fontsize=8)
    fig.suptitle("Pregrasp sensitivity to one wrist-depth observation",fontsize=16,fontweight="semibold",y=.97)
    fig.text(.5,.057,"Three changed sensor cells (nine encoded pixels); tool displacement: 1.2 micrometres. "
                     "Replay only, no motion command.",ha="center",fontsize=9)
    fig.savefig(output,dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cross","pixels","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    draw(a.cross,a.pixels,a.output)
