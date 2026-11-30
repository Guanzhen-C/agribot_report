"""Plot an original depth crop and the measured native closing alternatives."""

import argparse
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def plot(channels,baseline,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q,b=read(channels),read(baseline)
    signed=q["inputs"] | b["inputs"] | fingerprints([channels,baseline,Path(__file__)])
    require_hashes(signed)
    left,right = b["rows"]
    originals=[r for r in q["rows"] if r["profile"]==left["profile"]]
    if len(originals)!=1 or left.get("summary") is None or right.get("summary") is None:
        raise ValueError("Use the original measured depth witness and both native comparison cases")
    with np.load(left["model_input"],allow_pickle=False) as a:
        depth=a["views"][1,0]
    fig,ax=plt.subplots(1,2,figsize=(10.7,4.0),layout="constrained",facecolor="#f7f7f2",
                        gridspec_kw={"width_ratios":[.86,1.65]})
    fig.suptitle("A crop-border depth cue vetoed an otherwise valid close",fontsize=16,fontweight="bold")
    ax[0].imshow(depth,cmap="viridis",vmin=0,vmax=255)
    ax[0].axvspan(-.5,7.5,color="#e2aa67",alpha=.35)
    ax[0].annotate("All depth support\nin columns 0 to 5",(3,174),(34,191),color="white",fontsize=9,
                   arrowprops={"arrowstyle":"->","color":"white","linewidth":1.4})
    ax[0].set(xlabel="Columns in actual model depth crop",ylabel="Rows",title="Current wrist depth")
    labels=["Raw native","RGB only","Depth only","Summary only","Live border rule"]
    d={r["profile"]:r for r in b["rows"]}
    for i,r in enumerate(q["rows"]):
        vals=[r["shifted_margin"],*[r["restore_individual"][k] for k in ("wrist_rgb","wrist_depth","depth_summary")],
              d[r["profile"]]["new_margin"]]
        ax[1].bar(np.arange(5)+(i-.5)*.30,vals,width=.28,color=["#785341","#21776a"][i],label=f"Twig condition {i+1}")
    ax[1].axhline(.12,color="#38434d",linestyle=":",label="Unchanged native margin")
    ax[1].set_xticks(range(len(labels)),labels,rotation=20,ha="right")
    ax[1].set(ylabel="CLOSE versus next highest action",title="Isolated offline changes and live repeat")
    ax[1].legend(loc="upper left",frameon=False,fontsize=8)
    ax[1].spines[["top","right"]].set_visible(False)
    ax[1].grid(axis="y",alpha=.22)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output,dpi=172)
    plt.close(fig)
    save(output.with_suffix(".json"),dict(inputs=signed | fingerprints([output]),scope="Original sensor input and native log scores"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("channels","baseline","output"):
        p.add_argument("--"+k,type=lambda v:Path(v).resolve(),required=True)
    a=p.parse_args()
    plot(a.channels,a.baseline,a.output)
