"""Visualize an audited physical retry, its original clock, and the unmodified VLA votes."""

import argparse
from pathlib import Path

import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read


def draw(report, tree, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vla_wire import CROP

    p = read(report)
    require_hashes(p["inputs"])
    eligible = [r for r in p["rows"] if r["tree"] == tree and r.get("retry") and r["retry"]["resumed"]]
    if len(eligible) != 1:
        raise ValueError("Require one audited return with newly accepted votes for this tree")
    row, = eligible
    d = row["retry"]
    first, end = d["initial"], d["resumed"]
    start = first["wrist_ns"]
    time_s = lambda t: (t-start)*1e-9
    votes = [first,*d["votes"]]
    frames = [("Initial",q["raw"],f"{q['action']}  |  {q['margin']:.3f}") for q in votes[:1]]
    frames.extend((f"New view {i}",q["raw"],f"{q['action']}  |  {q['margin']:.3f}")
                  for i,q in enumerate(votes[1:],1))
    frames.append(("Checked return",end["raw"],"New canonical exposure"))
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig = plt.figure(figsize=(11.5,6.6),layout="constrained")
    grid = fig.add_gridspec(2,4,height_ratios=(1.25,1.))
    accent, navy, warning = "#146b63","#223047","#9c432f"
    for i,(title,raw,label) in enumerate(frames):
        ax = fig.add_subplot(grid[0,i])
        with np.load(raw,allow_pickle=False) as image:
            ax.imshow(image["wrist_rgb"][CROP])
        ax.set_title(title+"\n"+label,color=warning if i == 0 else accent)
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1,:])
    budget = time_s(end["deadline_ns"])
    granted = time_s(end["granted_ns"])
    ax.axvline(budget,color=warning,lw=2,linestyle="--",label="Original retry limit")
    ax.axvline(granted,color=accent,alpha=.5,lw=1.5)
    for i,leg in enumerate(d["motion"]):
        begin,finish = (time_s(leg[k]) for k in ("from_ns","to_ns"))
        ax.barh(0,finish-begin,left=begin,height=.32,color="#7c91a8",label="Checked motion" if i==0 else None)
        ax.text(.5*(begin+finish),0,leg["leg"].title(),va="center",ha="center",color="#121f2c")
    ax.scatter([time_s(v["wrist_ns"]) for v in votes[1:]], [1.]*2, marker="D",s=48,
               color=accent,label="Native ADVANCE vote")
    ax.scatter([0.],[1.],s=58,color=warning,marker="x",label="Illegal CLOSE proposal")
    ax.scatter([time_s(end["canonical_stamp_ns"])],[1.],s=54,facecolor="white",edgecolor=accent,
               label="Fresh canonical frame",zorder=4)
    ax.set_yticks([0.,1.],["Arm motion","Camera"])
    ax.set_xlim(-.2,budget+.23)
    ax.set_ylim(-.45,1.85)
    ax.grid(axis="x",alpha=.18)
    ax.set_xlabel("Simulator seconds since the initial measured exposure")
    ax.set_title(f"Original forward permission restored at {granted:.3f} s; "
                 f"{'target picked and deposited' if row['deposited'] else 'observation recovered only'}",
                 loc="left",color=navy)
    ax.legend(loc="upper center",ncol=5,frameon=False,fontsize=9)
    fig.suptitle(f"Native parked phase recovery  |  Tree {tree}, {row['role']}",color=navy,weight="bold")
    output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(output,dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("report","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--tree",required=True,type=int)
    a = p.parse_args()
    draw(a.report,a.tree,a.output)
