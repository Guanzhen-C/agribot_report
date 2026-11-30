"""Plot the matched free-stop traces and keep endpoint vetoes in view."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import orchard_wheel_friction_axis as native
from . import orchard_wheel_solver_check as solver
from .approach_capture import require_hashes
from .joint_stations import read


COLORS = ("#247766", "#b45b37", "#3568a0", "#85588c")
LABELS = ("Legacy / 50 iter", "Axle / 50 iter", "Legacy / 150 iter", "Axle / 150 iter")


def figure(baseline, iterations, output):
    old, high = map(read, (baseline, iterations))
    if old["schema"] != native.SCHEMA or high["schema"] != solver.SCHEMA:
        raise ValueError("Expected both matched stop audits")
    require_hashes(old["inputs"] | high["inputs"])
    controls = [r for r in old["rows"] if r["park_id"] == "rolling_slope"]
    current = [p["high_iterations"] for p in high["pairs"]]
    if {r["id"] for r in controls} != {r["id"] for r in current}:
        raise ValueError("The figure must include both cold starts for each condition")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25))
    fig.subplots_adjust(left=.08, right=.98, bottom=.24, top=.88, wspace=.40)
    yaw, pose = axes
    hue = math.degrees(.10)
    yaw.axhspan(-hue, hue, color="#eef2f5", zorder=0)
    pose.axhline(60., color="#58606e", linestyle="--", linewidth=1.)
    for k, rows in enumerate((controls, current)):
        for position, mode in enumerate(native.MODES):
            i = k*len(native.MODES)+position
            group = [r for r in rows if r["mode"] == mode]
            for r in group:
                proof = r["evidence"]
                if proof is None:
                    continue
                t, h = zip(*proof["curve"], strict=True)
                style = "-" if r["repeat"] == 1 else "--"
                yaw.plot(t, np.rad2deg(h), color=COLORS[i], linestyle=style, linewidth=1.55)
                pose.scatter(i + (.08 if r["repeat"] == 1 else -.08), proof["position_error_m"]*1000.,
                             color=COLORS[i], marker="o" if r["passed"] else "x", s=55, zorder=3)
    yaw.set(title="A. Passive heading after braking", xlabel="Simulator seconds at zero drive",
            ylabel="Heading error (deg)", xlim=(0, native.MONITOR_S))
    pose.set(title="B. Position at the same stop horizon", ylabel="Distance to requested park (mm)",
             ylim=(0, None), xticks=np.arange(4), xticklabels=("Legacy\n50", "Axle\n50", "Legacy\n150", "Axle\n150"))
    for ax in axes:
        ax.grid(axis="y", color="#dce1e6")
    handles = [Line2D([], [], color=c, linewidth=1.8) for c in COLORS]
    fig.legend(handles, LABELS, ncol=4, loc="lower center", bbox_to_anchor=(.5, .015), frameon=False)
    fig.savefig(output, dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "iterations", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    figure(a.baseline, a.iterations, a.output)
