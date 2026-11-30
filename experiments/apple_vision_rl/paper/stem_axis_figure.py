"""Plot raw held-out wrist views and the frozen signed-correction scores."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .approach_capture import require_hashes
from .joint_stations import read
from .stem_axis import CROP
from .stem_axis_benchmark import load_models, maps
from .stem_axis_data import live_rows


METHODS = (("no_adjustment","Keep pose","#60717b"),("color_line","Color rule","#a85628"),
           ("depth_mask","Depth mask","#4b7ea4"),("depth_paired","Paired depth","#14756d"),
           ("rgbd_mask","RGB-D mask","#386486"))


def render(root, fit_path, score_path, output):
    fitted,scores = read(fit_path),read(score_path)
    require_hashes(scores["sources"])
    result = scores["results"]
    test,_,_ = live_rows(root,"test")
    config = fitted["models"]["depth_paired"]
    torch.set_num_threads(2)
    trees = sorted({r["tree"] for r in test})
    panel = [min((r for r in test if r["tree"]==tree),key=lambda r:(abs(r["angle"]-9),r["key"])) for tree in trees]
    inferred = maps(load_models(config,"cpu"),"depth_paired",panel,"cpu")
    fig = plt.figure(figsize=(10.1,7.4),facecolor="white")
    grid = fig.add_gridspec(2,6,left=.085,right=.976,bottom=.10,top=.85,hspace=.58,wspace=.78)
    fig.suptitle("Estimating signed stem alignment in held-out orchard views",x=.065,y=.96,ha="left",
                 fontsize=15,fontweight="bold")
    fig.text(.065,.907,"Original wrist RGB with contours of prediction from depth alone",
             fontsize=10,color="#52616b")
    for i,(tree,item,prob) in enumerate(zip(trees,panel,inferred,strict=True)):
        ax = fig.add_subplot(grid[0,2*i:2*i+2])
        with np.load(item["raw"],allow_pickle=False) as f:
            ax.imshow(f["wrist_rgb"][CROP])
        estimate = item["roi"] & (prob>=config["cutoff"])
        for mask,color,style in ((item["mask"],"#ffdc8d","dashed"),(estimate,"#80e5d1","solid")):
            if mask.any():
                ax.contour(mask.astype(float),levels=[.5],colors=[color],linestyles=[style],linewidths=.7)
        trial = next(r for r in result["depth_paired"]["trace"] if r["key"]==item["key"])
        predicted = "-" if trial["estimate_mm"] is None else f'{trial["estimate_mm"]:+.1f} mm'
        ax.set(title=f"Tree {tree}",xlabel=f'Truth {trial["truth_mm"]:+.1f} mm  |  Estimate {predicted}',xticks=[],yticks=[])
    ax = fig.add_subplot(grid[1,:3])
    case = result["depth_paired"]["trace"]
    for tree,marker in zip(trees,("o","s","^"),strict=True):
        subset = [r for r in case if r["tree"]==tree]
        ax.scatter([r["truth_mm"] for r in subset],[r["shift_mm"] for r in subset],s=30,marker=marker,
                   alpha=.81,label=f"Tree {tree}")
    rng = max(abs(row["truth_mm"]) for row in case)
    x = np.linspace(-max(6,rng),max(6,rng),80)
    ax.plot(x,np.clip(x*.8,-5,5),ls="--",lw=1,color="#9ea7aa")
    ax.set(xlabel="Measured signed offset (mm)",ylabel="Proposed motion (mm)",title="Proposal vs. measured offset")
    ax.legend(fontsize=8,frameon=False)
    ax.grid(alpha=.18)
    bars = fig.add_subplot(grid[1,3:])
    vals = [result[mode]["tree_balanced_mm"] for mode,_,_ in METHODS]
    bars.barh(range(len(vals)),vals,color=[c for _,_,c in METHODS],height=.59)
    bars.set(yticks=range(len(vals)),yticklabels=[name for _,name,_ in METHODS],xlabel="Mean residual (mm)",
             title="Tree-balanced, no live motion")
    bars.invert_yaxis()
    for i,value in enumerate(vals):
        bars.text(value+.06,i,f"{value:.2f}",ha="left",va="center",fontsize=8)
    bars.set_xlim(0.,max(vals)*1.26)
    for a in (ax,bars):
        a.spines[["top","right"]].set_visible(False)
        a.tick_params(labelsize=8)
    fig.text(.085,.032,"Dashed gold: visible reference surface. Solid teal: predicted depth mask. Abstentions count as zero motion.",
             fontsize=8,color="#52616b")
    with output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=168)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","fit","scores","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    render(args.dataset,args.fit,args.scores,args.output)


if __name__=="__main__":
    main()
