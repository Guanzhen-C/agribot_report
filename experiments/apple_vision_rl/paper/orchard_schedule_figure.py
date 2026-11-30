"""Draw the raw score and exact planned-time tradeoff before optical exposure."""

import argparse
from pathlib import Path

from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


def render(stationary,mobile,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    prepared=[read(stationary),read(mobile)]
    sources=fingerprints([Path(__file__),stationary,mobile])
    examples=[]
    for part in prepared:
        require_hashes(part["inputs"])
        sources |= part["inputs"]
        for row in part["rows"]:
            report=row.get("schedule")
            if not report or not report["chosen"]:
                continue
            name=(f"Native tree 258, round {row['round']+1}" if "round" in row else
                  f"{row['layout'].replace('_',' ').title()}, tree {row['tree']}")
            full=(row["evidence"]["full_parked_task"] if "round" in row else row["full_task"])
            end=("fixed-base harvest verified" if "round" in row else "mobile harvest verified") if full else "task not completed"
            examples.append((name,end,report))
    if not examples:
        raise ValueError("No checked physical sequence is available for the figure")
    n=len(examples)
    fig,axes=plt.subplots((n+1)//2,2,figsize=(12,3.5*((n+1)//2)),layout="constrained",squeeze=False)
    for ax,(name,outcome,source) in zip(axes.flat,examples):
        ranked=[x for x in source["forecasts"] if x["certified"]]
        pick=source["chosen"]
        cap=1e-9*source["max_age_ns"]-source["preview_margin_s"]
        low=min(cap-1.,min(v["remaining_s"] for v in ranked)-.18)
        high=max(cap+.5,max(v["remaining_s"] for v in ranked)+.28)
        ax.axvspan(cap,high,color="#a33d42",alpha=.12)
        ax.axvline(cap,color="#752b35",linestyle="--",linewidth=1)
        for v in ranked:
            raw=(v["index"]==source["source_choice"] and v["kind"]=="switch")
            selected=(pick==v)
            coords=v["remaining_s"],v["score"]
            ax.scatter(*coords,s=100 if raw or selected else 48,marker="D" if raw or selected else "o",
                       facecolor="#19956f" if selected else "#d47a47" if raw else "#55768d",
                       edgecolors="#4b302b" if raw else "white",linewidths=1.1,zorder=3)
            ax.annotate(str(v["index"])+("c" if v["kind"]=="continue" else ""),coords,
                        xytext=(5,4),textcoords="offset points",fontsize=8)
        rejected=sum(not v["certified"] for v in source["forecasts"])
        ax.set_title(f"{name}: {outcome}",loc="left",fontsize=10)
        ax.set_xlim(low,high)
        ax.set_xlabel(f"Planned work after first frame (s), {rejected} geometry vetoes not plotted")
        ax.set_ylabel("Frozen forecast score")
        ax.grid(axis="y",alpha=.17)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    legends=[Line2D([],[],linestyle="none",marker="D",color=c,label=s) for s,c in
             (("Executed schedule","#19956f"),("Unconstrained top switch","#d47a47"))]
    fig.suptitle("Collision-checked sequence admission before actual RGB-D acquisition",fontsize=14)
    axes.flat[0].legend(handles=legends,loc="lower left",fontsize=8,frameon=False)
    fig.savefig(output,dpi=155,facecolor="white")
    plt.close(fig)
    save(output.with_suffix(".json"),dict(inputs=sources|fingerprints([output]),
         panels=[dict(case=name,result=r,chosen=s["chosen"],model_top_index=s["source_choice"]) for name,r,s in examples],
         scope="Planned times under frozen reservation rules; not measured task durations or population success rates."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("stationary","mobile","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    render(a.stationary,a.mobile,a.output)
