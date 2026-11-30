"""Compare the original RGB frames at two actual paths to one terminal tool pose."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED, VERIFIED


def render(verified, out):
    data = read(verified)
    if data["schema"]!=VERIFIED:
        raise ValueError("Use the raw audited observations")
    signed = data["inputs"]|fingerprints([verified,Path(__file__)])
    require_hashes(signed)
    case, = [x for x in data["rows"] if x["tree"]==137 and x["profile"]=="natural"]
    choices = [case["options"][n] for n in ("forward","aimed_minus")]
    if any(o["status"]!=OBSERVED for o in choices) or out.exists() or out.with_suffix(".json").exists():
        raise ValueError("Need both observed routes and a new artifact")
    fig, pan = plt.subplots(2,3,figsize=(10.8,7.),layout="constrained")
    for j,(name,stage) in enumerate(zip(("First fresh anchor","Second fresh anchor","Common terminal pose"),
                                    ("first","second","terminal"),strict=True)):
        for i,row in enumerate(choices):
            ax = pan[i,j]
            path = row["frames"][stage]["path"]
            with np.load(path,allow_pickle=False) as frame:
                rgb = frame["wrist_rgb"]
                ax.imshow(rgb[60:440,152:488])
            ax.set_axis_off()
            if i==0:
                ax.set_title(name,loc="left",fontweight="bold")
            if j==0:
                tag,color = ("Straight","#aa4b3d") if i==0 else ("Aimed side","#04746b")
                ax.text(.02,.04,tag,transform=ax.transAxes,color="white",ha="left",fontsize=10,
                        bbox=dict(facecolor=color,edgecolor="none",pad=4))
            if j==2:
                error = row["abs_lateral_error_mm"]
                score = (f"{error:.2f} mm lateral error" if error is not None else "No verified pair")
                ax.text(.98,.04,f'{row["elapsed_s"]:.2f} s | {score}',transform=ax.transAxes,
                        color="#29333b",ha="right",fontsize=9,
                        bbox=dict(facecolor="white",edgecolor="none",pad=4))
    fig.suptitle("Different measured wrist routes to the same verified open pose",
                 fontweight="bold",fontsize=14)
    fig.savefig(out,dpi=165)
    plt.close(fig)
    save(out.with_suffix(".json"),dict(inputs=signed|fingerprints([out]),tree=137,route_rows=choices,
         scope="Real Gazebo frames; lateral error uses the separately measured stem. No closure in this comparison."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("verified","output"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    render(a.verified,a.output)
