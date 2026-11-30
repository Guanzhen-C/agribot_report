"""Plot real stopped-body records for the repeated candidate station."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_station_qualification import MAX_VX, SCHEMA


def figure(roots, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,2,figsize=(11.,4.2),layout="constrained",facecolor="#f6f7f4")
    fig.suptitle("The same candidate station does not settle on every arrival",fontsize=15,fontweight="bold")
    signed = fingerprints([Path(__file__)])
    for version,root in enumerate(roots,85):
        proof, geom = root/"verified_stops.json",root/"geometry.json"
        result, protocol = read(proof),read(geom)
        if result["schema"]!=SCHEMA:
            raise ValueError("Expected independent station audits")
        signed |= result["inputs"] | protocol["inputs"] | fingerprints([proof,geom])
        target = next(p["park"] for p in protocol["candidates"] if p["id"]=="park_04")
        for row in result["runs"]:
            if row["station"]!="park_04":
                continue
            d = root/"probes"/row["station"]/row["repeat"]
            mission = read(d/"mission.json")
            stop = unique(mission["events"],"registered_arc_brake",phase="mobile_to_pickup")
            if stop is None:
                continue
            log = d/"nav_truth.jsonl"
            with log.open() as stream:
                data = [r for line in stream if not (r:=json.loads(line))["permitted"] and
                        0.<=r["sim_time_sec"]-stop["source_stamp_sec"]<=4.]
            signed |= fingerprints([log,d/"mission.json"])
            times = [r["sim_time_sec"]-stop["source_stamp_sec"] for r in data]
            label = f"V{version} / {row['repeat'][-1]}: {'pass' if row['passed'] else 'veto'}"
            color = "#116f60" if row["passed"] else "#a04e2e"
            style = "-" if version==85 else "--"
            axes[0].plot(times,[1000*r["measured_twist"][0] for r in data],color=color,linestyle=style,label=label)
            axes[1].plot([1000*(r["pose"][0]-target[0]) for r in data],
                         [1000*(r["pose"][1]-target[1]) for r in data],color=color,linestyle=style)
            if data:
                x,y = data[-1]["pose"][:2]
                axes[1].scatter(1000*(x-target[0]),1000*(y-target[1]),c=color,s=26)
    require_hashes(signed)
    axes[0].axhspan(-1000*MAX_VX,1000*MAX_VX,color="#c9e9df",alpha=.55,label="Rest-speed band")
    axes[1].scatter(0,0,c="#37517a",marker="+",s=62,label="Registered target")
    axes[0].set(xlabel="Seconds from brake",ylabel="Measured forward speed (mm/s)")
    axes[1].set(xlabel="Map X relative to target (mm)",ylabel="Map Y relative to target (mm)")
    for ax in axes:
        ax.legend(loc="best",frameon=False,fontsize=8)
        ax.grid(alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("All traces are unrestrained; no parking joint engaged and no second drive command.",fontsize=9)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output,dpi=172)
    plt.close(fig)
    save(output.with_suffix(".json"),dict(inputs=signed | fingerprints([output]),scope="Actual measured chassis responses"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",action="append",required=True,type=lambda v:Path(v).resolve())
    parser.add_argument("--output",required=True,type=lambda v:Path(v).resolve())
    a = parser.parse_args()
    figure(a.root,a.output)
