"""Visualize matched open-wrist inputs and the original contact streams."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vla_wire import CROP
from .approach_benchmark import bundle, features
from .approach_capture import require_hashes
from .contact_protocol import contact_label, relative
from .joint_stations import read


def measured_rows(directory):
    row = read(directory/"staging.json")
    anchor, q, *_ = bundle(Path(row["path"]))
    output = []
    for path in sorted(directory.glob("probe_*/outcome.json")):
        row = read(path)
        obs = row.get("observation")
        if obs is None or "sensor_file" not in row:
            continue
        require_hashes({obs["path"]:obs["sha256"],**row["source_sha256"]})
        sensor = read(Path(row["sensor_file"]))
        code = contact_label(sensor["contacts"],sensor["command_ns"],sensor["model"])["label"]
        if code != row["label"]:
            raise ValueError("Original contact stream disagrees with outcome")
        now, *_ = bundle(Path(obs["path"]))
        output.append(row | features(now,anchor,q) | dict(raw_sensor=sensor))
    return output


def run(args):
    rows = measured_rows(args.directory)
    good = next(r for r in rows if r["name"]=="nominal_first" and r["label"]=="bilateral")
    bad = min((r for r in rows if r["label"]=="partial"), key=lambda r:abs(r["along"]-good["along"]))
    if abs(good["along"]-bad["along"]) > .006:
        raise ValueError("Supply a station with a physically matched nominal/partial pair")
    fig = plt.figure(figsize=(10.,5.9),facecolor="white")
    grid = fig.add_gridspec(2,3,width_ratios=[1.,1.,1.54],left=.06,right=.98,top=.85,bottom=.16,wspace=.54,hspace=.57)
    contact = fig.add_subplot(grid[1,:])
    colors = {"bilateral":"#00686d","partial":"#b25b24","empty":"#687783"}
    for i,(r,title) in enumerate(((good,"A  |  Bilateral"),(bad,"B  |  Partial"))):
        ax = fig.add_subplot(grid[0,i])
        with np.load(r["observation"]["path"],allow_pickle=False) as archive:
            ax.imshow(archive["wrist_rgb"][CROP])
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set_xlabel(f"{r['along']*1000:.1f} mm approach",fontsize=9)
        ax.set(xticks=[],yticks=[])
        trace = r["raw_sensor"]
        target = trace["model"]+"::fruit::grasp_stem"
        for side,messages in enumerate(trace["contacts"]):
            all_t = [relative(t,trace["command_ns"]) for t,_ in messages]
            hit = [t for t,(_,pairs) in zip(all_t,messages,strict=True) if any(target in pair for pair in pairs)]
            contact.scatter(all_t,[4.-2*i-.5*side]*len(all_t),s=5,color="#c6d0d4",alpha=.8)
            contact.scatter(hit,[4.-2*i-.5*side]*len(hit),s=10,color=colors[r["label"]],alpha=.88)
    dot = fig.add_subplot(grid[0,2])
    outcomes = ("empty","partial","bilateral")
    for i,code in enumerate(outcomes):
        x = [r["along"]*1000 for r in rows if r["label"]==code]
        dot.scatter(x,[i]*len(x),s=32,color=colors[code],alpha=.85)
    dot.set(yticks=[0,1,2],yticklabels=["Empty","Partial","Bilateral"],xlabel="Measured approach (mm)",xlim=(-3,83),ylim=(-.5,2.5))
    dot.set_title("C  |  All measured probes",loc="left",fontsize=11,fontweight="bold")
    dot.grid(axis="x",color="#e2e8eb")
    contact.axvspan(1.,1.40,color="#eaf2f0",label="Contact scoring window",zorder=-1)
    contact.set(xlim=(.65,1.47),yticks=(4.,3.5,2.,1.5),yticklabels=("A left","A right","B left","B right"),
                xlabel="Simulation seconds since the close command")
    contact.set_title("D  |  Stamped finger messages on the same native stem",loc="left",fontsize=11,fontweight="bold")
    contact.legend(loc="lower left",frameon=False,fontsize=8)
    for ax in (dot,contact):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.suptitle(f"Measured approach contrast on {good['site']}",x=.04,y=.96,ha="left",fontsize=15,fontweight="bold")
    fig.text(.04,.058,"Gray ticks mark received messages; colored ticks report contact with the selected stem. No fruit was detached.",
             fontsize=9,color="#435059")
    with args.output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=168)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
