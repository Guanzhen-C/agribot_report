"""Plot native stem views and held-out results without substituting probe evidence for grasping."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import require_hashes
from .catalog import file_hash
from .joint_stations import read
from .wrist_view_q import SEEDS


METHODS = (
    ("fixed_order", "Fixed order"),
    ("projected_heuristic", "Reprojection heuristic"),
    ("joint_geometry", "Geometry / joint reward"),
    ("identity_rgbd", "Pooled RGB-D / identity reward"),
    ("joint_rgbd", "Pooled RGB-D / joint reward"),
    ("identity_projected", "Reprojection / identity reward"),
    ("joint_projected", "Reprojection / joint reward"),
)


def plot(comparison, labels, tree, actions, output):
    report, source = read(comparison),read(labels)
    if report["sources"].get(str(labels))!=file_hash(labels):
        raise ValueError("Use the native view labels scored in the policy comparison")
    chosen = {(r["tree"],r["action"]):r for r in source["records"]}
    fig = plt.figure(figsize=(12.8,6.2),layout="constrained")
    grid = fig.add_gridspec(2,4,width_ratios=(1.,1.,1.22,1.22),height_ratios=(.72,1.))
    for i,action in enumerate(actions):
        row = chosen[tree,action]
        require_hashes({row["native"]:row["native_sha256"],row["counterfactual"]:row["sha256"]})
        with np.load(row["native"],allow_pickle=False) as frame, np.load(row["counterfactual"],allow_pickle=False) as pair:
            ax = fig.add_subplot(grid[0,i])
            ax.imshow(frame["rgb"])
            mask = pair["stem_mask"]
            if mask.any():
                ax.contour(mask,levels=[.5],colors=["#77ffe4"],linewidths=.7)
            ax.set(xlim=(90,230),ylim=(147,45))
            ax.set_title(f"View {action}\n{1000*row['axial_span_m']:.1f} mm visible",fontsize=11)
            ax.set_axis_off()
    text = fig.add_subplot(grid[0,2:])
    text.set_axis_off()
    text.text(0.,.74,f"Tree {tree:03d} | native RGB-D evidence",fontsize=15,fontweight="bold")
    text.text(0.,.16,"Cyan marks depth support from the stem-only pair.\n"
                    "The policy sees only the original frame.\n"
                    "Bars include all registered trees.\n"
                    "Whiskers show the range across three training seeds.",fontsize=10,linespacing=1.4)
    for column,group in enumerate(("strict","secondary")):
        ax = fig.add_subplot(grid[1,2*column:2*column+2])
        v = report["results"][group]
        for j,(tag,label) in enumerate(METHODS):
            stats = [v[tag]["strong_pairs"]] if tag in v else [v[f"{tag}_{seed}"]["strong_pairs"] for seed in SEEDS]
            m = np.mean(stats)
            color = "#007e68" if tag=="joint_projected" else "#476787"
            ax.barh(j,m,color=color,height=.55,xerr=[[m-min(stats)],[max(stats)-m]],error_kw={"capsize":3})
            ax.text(max(stats)+.16,j,str(stats[0]) if max(stats)==min(stats) else f"{min(stats)}-{max(stats)}",
                    va="center",fontsize=9,color="#263949")
        n = report["registered"][group]
        ax.set(xlim=(0,n+1),yticks=range(len(METHODS)),yticklabels=[label for _,label in METHODS],
               title=f"{group.capitalize()} holdout: {report['admitted'][group]}/{n} with prompts",
               xlabel=f"Correct fruit + two strong views (out of {n})")
        ax.set_xticks(range(0,n+1,3))
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.18)
        ax.invert_yaxis()
        ax.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("Orchard wrist-view selection: sensor evidence and held-out outcomes",fontsize=15,fontweight="bold")
    fig.savefig(output,dpi=180,facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("comparison","labels","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--tree",type=int,required=True)
    p.add_argument("--actions",type=int,nargs=2,required=True)
    a = p.parse_args()
    plot(a.comparison,a.labels,a.tree,a.actions,a.output)


if __name__=="__main__":
    main()
