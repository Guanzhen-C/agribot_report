"""Plot the signed common-state time comparison and all registered native attempts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .approach_capture import require_hashes
from .heldout_results import unique
from .joint_stations import read
from .orchard_factorized_schedule import FACTORS


LABELS=("Top score + switch","Time mask only","Continuation only","Both")
STAGES=("park","target","planned","selected","two_exposures","bilateral","deposited","full_task")
HEADER=("Parked","Target","Plan bank","Selected","Two frames","Contact","Deposited","Loaded exit")
GREEN,INK,RED="#147a68","#223042","#ac473e"


def sequence(row,path):
    schedule=row["schedule"]
    winning=schedule["chosen"]
    decision=row["raw_choice"]["switch_top"]
    top=next(q for q in schedule["forecasts"] if (q["kind"],q["index"])==(decision["kind"],decision["index"]))
    fig,(plan,clock)=plt.subplots(1,2,figsize=(12.4,3.7),layout="constrained")
    names=[f"Top score: dir. {top['index']}",f"Selected: dir. {winning['index']}"]
    values=[top["remaining_s"],winning["remaining_s"]]
    plan.barh(names,values,color=[RED,GREEN],height=.44)
    plan.invert_yaxis()
    plan.set_xlim(0,max(11.5,1.08*max(values)))
    for i,v in enumerate(values):
        plan.text(v-.16,i,f"{v:.3f} s",color="white",ha="right",va="center",fontweight="bold")
    expiry=schedule["max_age_ns"]*1e-9
    plan.axvline(expiry,color=INK,ls="--",lw=1.2,label="Original 10 s limit")
    plan.axvline(expiry-schedule["preview_margin_s"],color=INK,ls=":",lw=1.,label="Planning admission")
    plan.legend(loc="center left",bbox_to_anchor=(.02,.5),frameon=False,fontsize=8)
    plan.set_title("A  Planned sequence at the same observed state",loc="left",fontsize=11,fontweight="bold")
    plan.set_xlabel("Reserved simulation time after first image (s)")
    events=read(Path(row["run"])/"harvest.json")["events"]
    start=row["clocks"][0]["image_ns"]*1e-9
    second=row["clocks"][1]["image_ns"]*1e-9
    final=unique(events,"paper_stem_post_vla_recheck")["sim_time"]
    touch=unique(events,"stem_contacts_confirmed")["sim_time"]
    seconds=[0.,second-start,final-start,touch-start]
    clock.hlines(0,0,expiry,color=INK,alpha=.22)
    clock.scatter(seconds,[0]*4,s=58,color=GREEN,zorder=3)
    for i,(v,label) in enumerate(zip(seconds,("Frame 1","Frame 2","Final optical check","Bilateral contact"),strict=True)):
        clock.annotate(f"{label}\n{v:.3f} s",(v,0),(5,19 if i%2==0 else -19),textcoords="offset points",
                       ha="left",va="bottom" if i%2==0 else "top",fontsize=8.5,color=INK)
    clock.axvline(expiry,color=INK,ls="--",lw=1.2)
    clock.set(xlim=(-.3,expiry+.7),ylim=(-.42,.43),yticks=[],xlabel="Observed simulation time since first image (s)")
    clock.set_title("B  Actual camera and controller timestamps",loc="left",fontsize=11,fontweight="bold")
    for ax in (plan,clock):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.12)
        ax.set_axisbelow(True)
    fig.suptitle(f"Tree {row['tree']} | same-tree mechanism repeat | native Gazebo",fontweight="bold",color=INK)
    fig.savefig(path,dpi=170,bbox_inches="tight")
    plt.close(fig)


def signed_figures(path,out):
    report=read(path)
    require_hashes(report["inputs"])
    rows=report["rows"]
    if any(r["status"]=="not_run" for r in rows):
        raise ValueError("Report the complete registered matrix, not an interim snapshot")
    out.mkdir(exist_ok=False,parents=True)
    order={k:i for i,k in enumerate(FACTORS)}
    cases=list(dict.fromkeys(r["case"] for r in rows))
    rows=sorted(rows,key=lambda r:(cases.index(r["case"]),order[r["role"]]))
    names=[f"{r['tree']}  |  {LABELS[order[r['role']]]}" for r in rows]
    fig,ax=plt.subplots(figsize=(11.2,5.7),layout="constrained")
    ax.imshow([[int(r["stages"][k]) for k in STAGES] for r in rows],aspect="auto",vmin=0,vmax=1,
              cmap=ListedColormap(["#eef0f3",GREEN]),interpolation="nearest")
    ax.set_xticks(range(len(HEADER)),HEADER,fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)),names,fontsize=9)
    ax.set_xticks([i-.5 for i in range(1,len(HEADER))],minor=True)
    ax.set_yticks([i-.5 for i in range(1,len(names))],minor=True)
    ax.grid(which="minor",color="white",alpha=.48,linewidth=.8)
    ax.tick_params(which="minor",length=0)
    ax.tick_params(length=0,pad=9)
    for i in range(1,len(cases)):
        ax.axhline(i*len(FACTORS)-.5,color="white",lw=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Green: verified phase reached. Gray: not reached. 10001 is the mechanism repeat, not a new tree.",
                  labelpad=14,color=INK)
    fig.suptitle("Native mobile attempts across the four scheduler settings",fontweight="bold",color=INK)
    fig.savefig(out/"registered_native_stages.png",dpi=170,bbox_inches="tight")
    plt.close(fig)
    chosen=next((r for r in rows if r["case"]=="mechanism_repeat" and r["role"]=="combined" and r["full_task"]),None)
    if chosen:
        sequence(chosen,out/"same_observation_timing.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--out",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    signed_figures(a.report,a.out)
