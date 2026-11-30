"""Measure downhill coast and wheel support from the actual odometry and contacts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_mobile_slope_brake import REVISION
from .terminal_stop import BRAKE_ACCEL_MPS2, BRAKE_DELAY_SEC, LINEAR_STOP_MPS


WITNESS_SEC = .80


def measure(mission, odom, contacts):
    phase="mobile_to_pickup"
    brake=unique(mission["events"],"registered_arc_brake",phase=phase)
    end=unique(mission["events"],"mobile_leg_observed",phase=phase)
    if not brake or not end or end["position_error_m"]<=.06:
        raise ValueError("This diagnostic is for an actual bounded-brake command followed by an endpoint miss")
    t0=brake["source_stamp_sec"]
    trace=[]
    with odom.open() as f:
        for line in f:
            row=json.loads(line)
            t=row["sim_time_sec"]
            if t0<=t<=end["sim_time"]:
                if row["permitted"] or abs(row["drive_command"][0])>1e-8:
                    raise ValueError("Uncommanded coast must have zero drive command and no active ownership")
                trace.append(dict(t=t-t0,speed=row["measured_twist"][0],distance=math.dist(
                                     brake["xy"],row["pose"][:2])))
    if not trace or trace[-1]["speed"]>LINEAR_STOP_MPS:
        raise ValueError("Missing original coast and near-rest feedback")
    messages,feet=Counter(),Counter()
    with contacts.open() as f:
        for line in f:
            d=json.loads(line)
            if t0<=d["sim_ns"]*1e-9<=t0+WITNESS_SEC:
                channel=d["topic"].rsplit("/",1)[-1]
                messages[channel]+=1
                feet[channel]+=int(any(x.endswith("::ground_collision") for pair in d["pairs"] for x in pair))
    wheel={k:dict(messages=n,ground_contact_messages=feet[k]) for k,n in messages.items() if k.endswith("_wheel_link")}
    if len(wheel)!=4 or any(not d["messages"] for d in wheel.values()):
        raise ValueError("Do not confuse missing tire instrumentation with no ground contacts")
    start=brake["twist"][0]
    return dict(command_time=t0,entry_speed_mps=start,max_after_zero_mps=max(x["speed"] for x in trace),
                position_error_m=end["position_error_m"],coast_distance_m=math.dist(brake["xy"],end["actual_pose"][:2]),
                assumed_flat_stop_m=BRAKE_DELAY_SEC*start+start**2/(2*BRAKE_ACCEL_MPS2),
                wheel_support=wheel,trace=trace,witness_s=WITNESS_SEC)


def audit(root,out):
    source=root/"protocol.json"
    cfg=read(source)
    if cfg.get("brake_refinement")!=REVISION:
        raise ValueError("Use the signed original downhill predictive stop attempt")
    signed=cfg["inputs"]|fingerprints([source,Path(__file__)])
    require_hashes(signed)
    reports=[]
    for name in cfg["profiles"]:
        d=root/name
        a=root/(name+".json")
        run=read(a)
        require_hashes(run["inputs"])
        m,n,c=(d/f for f in ("mission.json","nav_truth.jsonl","base_contacts.jsonl"))
        report=measure(read(m),n,c)
        reports.append(dict(fixture=name,**report))
        signed|=run["inputs"]|fingerprints([a,m,n,c])
    save(out,dict(rows=reports,inputs=signed,scope="Contact presence, not contact force. "
         "All coast measurements are in private Gazebo after drive output was disabled."))
    print(json.dumps([{k:r[k] for k in ("fixture","max_after_zero_mps","coast_distance_m","position_error_m",
                                       "wheel_support")} for r in reports]),flush=True)


def plot(source,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data=read(source)
    signed=data["inputs"]|fingerprints([source])
    require_hashes(signed)
    if out.exists():
        raise FileExistsError(out)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.35),layout="constrained",facecolor="#f6f7f4")
    fig.suptitle("Downhill response after drive command reaches zero",fontsize=16,fontweight="bold")
    for i,record in enumerate(data["rows"]):
        color=("#0d6f63","#964f36")[i]
        trace=record["trace"]
        label=f"Condition {i+1}"
        axs[0].plot([r["t"] for r in trace],[r["speed"] for r in trace],color=color,label=label)
        axs[1].plot([r["t"] for r in trace],[100*r["distance"] for r in trace],color=color,label=label)
        axs[1].axhline(100*record["assumed_flat_stop_m"],color=color,linestyle=":",alpha=.75)
    axs[0].axhline(.12,linestyle=":",color="#454c48",label="Brake entry limit")
    axs[0].set(ylabel="Forward speed (m/s)",xlabel="Seconds after guarded brake")
    axs[1].set(ylabel="Coast displacement (cm)",xlabel="Seconds after guarded brake")
    axs[0].legend(loc="best",frameon=False,fontsize=9)
    for ax in axs:
        ax.grid(alpha=.23)
        ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("Dotted displacement lines: prior assumed flat-ground stop",fontsize=9)
    fig.savefig(out,dpi=175)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(inputs=signed|fingerprints([out]),scope="Original simulated feedback only"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit","plot"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,required=k=="output",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.command=="audit":
        audit(a.root,a.output)
    else:
        plot(a.source,a.output)
