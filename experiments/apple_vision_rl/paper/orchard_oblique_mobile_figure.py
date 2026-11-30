"""Draw registered geometry and actual Gazebo travel, including safety-veto samples."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .mobile_map import Grid


def build(root, report, replays, output):
    cfg = read(root/"protocol.json")
    trace, stops = read(report),read(replays)
    require_hashes(cfg["inputs"]|trace["inputs"]|stops["inputs"])
    failed = {e["id"]:e for e in stops["rows"]}
    survey, = read(Path(cfg["route_file"]))["rows"]
    registered = [np.asarray(survey[part]["selected"]["path"]) for part in ("ingress","egress")]
    starts = np.vstack(registered)
    park = cfg["park"]
    traces = []
    bounds = None
    image = None
    for row in trace["rows"]:
        run = Path(row["run"])
        path = run/"nav_truth.jsonl"
        if not path.is_file():
            continue
        require_hashes({str(path):trace["inputs"][str(path)]})
        m = read(run/"mission.json")
        if image is None:
            grid = Grid.read(Path(m["manifest"]["mobile_research"]["map"]["research_yaml"]))
            r = grid.config["resolution"]
            x,y = grid.config["origin"][:2]
            bounds = x,x+r*grid.pixels.width,y,y+r*grid.pixels.height
            image = np.asarray(grid.pixels)
        runs, part = [],[]
        with path.open() as stream:
            for line in stream:
                v = json.loads(line)
                if v["permitted"]:
                    part.append(v["pose"][:2])
                elif part:
                    runs.append(np.asarray(part))
                    part = []
        if part:
            runs.append(np.asarray(part))
        kind = "complete" if row["stages"].get("full_task") else (
            "ingress" if row["id"] in failed else "after_park")
        traces.append((kind,runs))
    if image is None:
        raise ValueError("No measured mobile trace to display")

    fig, axs = plt.subplots(1,2,figsize=(11.2,5.35),layout="constrained",
                             gridspec_kw={"width_ratios":[1.48,1.]},facecolor="#fafbfc")
    colors = {"complete":"#126f93","ingress":"#b85233","after_park":"#71609a"}
    for ax in axs:
        ax.imshow(image,cmap="gray",vmin=0,vmax=255,extent=bounds,origin="upper",alpha=.26)
        for leg in registered:
            ax.plot(leg[:,0],leg[:,1],color="#293740",lw=1.45,ls=(0,(4,3)),zorder=3)
        for label, segments in traces:
            for segment in segments:
                ax.plot(segment[:,0],segment[:,1],lw=1.75,color=colors[label],alpha=.56,zorder=4)
        for row in stops["rows"]:
            ax.scatter(*row["reported_failure_xy"],marker="x",s=58,lw=2.2,color=colors["ingress"],zorder=8)
        ax.scatter(*park[:2],s=36,facecolors="white",edgecolors="#213a47",linewidths=1.5,zorder=6)
        ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("World x (m)")
        ax.grid(lw=.45,alpha=.25)
    axs[0].set(xlim=(starts[:,0].min()-.18,starts[:,0].max()+.23),
               ylim=(starts[:,1].min()-.30,starts[:,1].max()+.22),ylabel="World y (m)",
               title="Measured ingress and loaded departure")
    axs[1].set(xlim=(park[0]-.31,park[0]+.17),ylim=(park[1]-.13,park[1]+.21),
               title="Veto region at the approach")
    if stops["rows"]:
        axs[1].annotate(f'{len(stops["rows"])} preview vetoes',xy=stops["rows"][0]["reported_failure_xy"],
                        xytext=(park[0]-.285,park[1]+.155),fontsize=8.4,color=colors["ingress"],
                        arrowprops=dict(arrowstyle="-",lw=.85,color=colors["ingress"]))
    guide = [Line2D([],[],color="#293740",lw=1.45,ls="--",label="Registered geometry"),
             Line2D([],[],color=colors["complete"],lw=2,label="Loaded finish"),
             Line2D([],[],color=colors["ingress"],lw=2,label="Ingress veto"),
             Line2D([],[],color=colors["after_park"],lw=2,label="Post-park stop"),
             Line2D([],[],marker="o",markerfacecolor="white",markeredgecolor="#213a47",
                    linestyle="none",label="Registered park")]
    axs[0].legend(handles=guide,loc="upper left",framealpha=.94,fontsize=8.5,ncol=2)
    fig.suptitle("Native orchard mobile trials at tree 258",weight="semibold",fontsize=16)
    fig.savefig(output,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","report","replays","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    build(a.root,a.report,a.replays,a.output)
