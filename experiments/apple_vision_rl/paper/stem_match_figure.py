"""Draw an actual matched robot-pose pair, with its original raw jaw streams."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vla_wire import CROP
from .approach_capture import require_hashes
from .contact_protocol import contact_label, relative
from .joint_stations import read
from .stem_match_observe import camera_points
from .stem_match_plan import comparable, pose_gap


def select(directory):
    rows = [read(p) for p in sorted(directory.glob("probe_*/outcome.json"))]
    if not rows:
        raise ValueError("No measured closure probes")
    pairs = [(a,b) for a in rows if a["label"]=="bilateral" for b in rows if b["label"]=="partial"
             and comparable(a["tcp"],a["base"],b["tcp"],b["base"])]
    if not pairs:
        raise ValueError("No physically matched bilateral and partial observations")
    return min(pairs,key=lambda p:pose_gap(p[0]["tcp"],p[1]["tcp"]))


def run(args):
    pair = select(args.directory)
    fig = plt.figure(figsize=(10.,6.2),facecolor="white")
    cells = fig.add_gridspec(2,3,left=.075,right=.98,bottom=.15,top=.83,wspace=.44,hspace=.55,
                             width_ratios=(1.,1.,1.35))
    colors = ("#006b70","#a45527")
    motion = fig.add_subplot(cells[1,:])
    profile = fig.add_subplot(cells[0,2])
    for i,(row,color) in enumerate(zip(pair,colors,strict=True)):
        ob = row["observation"]
        require_hashes({ob["path"]:ob["sha256"],**row["source_sha256"]})
        data = read(Path(row["sensor_file"]))
        if contact_label(data["contacts"],data["command_ns"],data["model"])["label"] != row["label"]:
            raise ValueError("Cannot render inconsistent contact labels")
        ax = fig.add_subplot(cells[0,i])
        with np.load(ob["path"],allow_pickle=False) as f:
            ax.imshow(f["wrist_rgb"][CROP])
            x,y,z = camera_points(f["wrist_depth_m"]).T
        mask = (x>=-.032)&(x<-.006)&(np.abs(y)<.009)&(abs(z-.071)<.012)
        hist,bins = np.histogram(y[mask]*1000,np.linspace(-9.,9.,19))
        profile.step(bins[:-1]+.5,hist,label=row["label"].title(),color=color,lw=1.8,where="mid")
        ax.set(title=f"{'AB'[i]}  |  {row['label'].title()} contact",xticks=[],yticks=[],
               xlabel=f"Stem angle {row['angle_deg']:+d} deg")
        t,joints = zip(*data["joints"])
        dt = [relative(stamp,data["command_ns"]) for stamp in t]
        gaps = np.asarray(joints)[:,-2:]*1000.
        for finger,style in enumerate(("-","--")):
            motion.plot(dt,gaps[:,finger],color=color,linestyle=style,lw=1.5,
                        label=f"{'AB'[i]} {'left' if finger==0 else 'right'} jaw")
    profile.set(title="C  |  Depth in jaw coordinates",xlabel="Signed distance to center (mm)",ylabel="Image samples")
    profile.grid(alpha=.24)
    profile.legend(fontsize=8,frameon=False)
    motion.set(xlim=(0.,1.46),xlabel="Simulation seconds after close command",ylabel="Measured jaw opening (mm)",
               title="D  |  Original joint feedback under the same command")
    motion.axvspan(1.,1.40,color="#eaf2f0",zorder=-1)
    motion.legend(ncol=2,frameon=False,fontsize=8)
    motion.grid(axis="x",alpha=.24)
    for ax in (motion,profile):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    dx,dr = pose_gap(pair[0]["tcp"],pair[1]["tcp"])
    fig.suptitle("Different stem contacts at the same measured gripper pose",x=.06,y=.96,ha="left",fontweight="bold",fontsize=15)
    fig.text(.06,.07,f"Measured TCP difference {dx*1000:.4f} mm / {np.rad2deg(dr):.4f} deg. The branch tip stays fixed.",
             fontsize=9,color="#435059")
    with args.output.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=168)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())


if __name__=="__main__":
    main()
