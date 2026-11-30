"""Show the actual wrist crop and unchanged-pose planning comparison."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_live_approach_support import COMPLETE
from .orchard_terminal_pitch_pair import common_offsets


def render(source,output):
    proof = read(source)
    require_hashes(proof["inputs"])
    a,b = proof["rows"]
    verified = common_offsets([a,b])
    raw = read(Path(a["receipt"]))
    frame, = raw["frame"]
    require_hashes({frame:proof["inputs"][frame],a["receipt"]:proof["inputs"][a["receipt"]]})
    with np.load(frame,allow_pickle=False) as capture:
        rgb = capture["wrist_rgb"]
        if rgb.ndim!=3 or rgb.shape[-1]!=3:
            raise ValueError("The figure requires a real RGB wrist exposure")
    fig,(camera,chart) = plt.subplots(1,2,figsize=(11,4.8),layout="constrained",
                                      gridspec_kw=dict(width_ratios=[1.,1.30]))
    camera.imshow(rgb[110:-90,128:-122])
    camera.set_axis_off()
    camera.set_title("Measured wrist RGB",loc="left",fontweight="bold")
    camera.text(0.,-.045,"Physical twig present; arm open and parked.",transform=camera.transAxes,fontsize=10)

    ref = np.asarray(a["original"][0]["angle"])
    offered = np.degrees(np.asarray([p["angle"] for p in a["original"]])-ref)
    offsets = np.asarray([p["angle"] for p in a["neighbourhood"]])-ref
    repeated = np.array([any(np.linalg.norm(x-y)<1e-8 for y in verified) for x in offsets])
    chart.set_axisbelow(True)
    chart.grid(True,color="#e3e8ea",linewidth=.8)
    style = dict(s=66,linewidths=1.65)
    chart.scatter(*np.degrees(offsets[~repeated]).T,marker="x",color="#9e5a53",label="Extra direction: veto",**style)
    chart.scatter(*np.degrees(offsets[repeated]).T,marker="o",color="#00786f",label="Extra direction: 2/2 full checks",**style)
    chart.scatter(*offered.T,marker="D",facecolors="none",edgecolors="#242b31",label="Original direction: 0/2",**style)
    chart.axhspan(5.0,6.4,color="#e3f1ed",alpha=.62,zorder=0)
    chart.set_title("Live midpoint, twig collider retained",loc="left",fontweight="bold")
    chart.set_xlabel("Azimuth offset from the original first direction (deg)")
    chart.set_ylabel("Elevation offset (deg)")
    chart.set_ylim(-13,21)
    chart.legend(loc="upper left",frameon=False,fontsize=9)
    chart.text(.99,.05,"Without twig in planner only: original 3/3 pass\nat the same parked state in both repeats.",
               transform=chart.transAxes,ha="right",va="bottom",fontsize=9,
               bbox=dict(facecolor="white",edgecolor="#e3e8ea",boxstyle="square,pad=.35"))
    fig.suptitle("The observed stem and a safe grasp direction are separate constraints",fontweight="bold",fontsize=14)
    fig.savefig(output,dpi=180)
    plt.close(fig)
    save(output.with_suffix(".json"),dict(inputs=fingerprints([source,output,Path(__file__)])|raw["frame"],
         raw_frame=frame,scope="Matched planning-only frontier at two measured native starts; not physical execution."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source","output"):
        parser.add_argument("--"+k,required=True,type=lambda p:Path(p).resolve())
    a = parser.parse_args()
    render(a.source,a.output)
