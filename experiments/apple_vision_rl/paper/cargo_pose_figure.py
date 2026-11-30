"""Plot measured approach to the unchanged cargo arrival window."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .catalog import file_hash
from .joint_stations import read
from .terminal_stop import HEADING_RAD, POSITION_M


def run(args):
    rows = {r["run"]: r for r in read(args.audit)["trials"]}
    verified = {r["run"]: r for r in read(args.verified)["outcomes"]}
    figure, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained", sharey=True)
    xlim, ylim = 260, 13
    specs = (("Native MPPI, legacy", "legacy_resample", "#986012", "--", None),
             ("Native MPPI, fresh", "fresh_parking", "#b64022", "--", None),
             ("Pose curve, legacy", "pose_curve_229_legacy_resample", "#144a89", "-", None),
             ("Pose curve, fresh", "pose_curve_229_fresh_parking", "#087e71", "-", None),
             ("Initial pose curve", "pose_curve_329_fresh_parking", "#986012", "--", "veto"),
             ("Pose curve with brake check", "pose_curve_329_brake_checked", "#087e71", "-", None))
    for ax, header, subset in zip(axes, ("Tree 229 | matched replay", "Tree 329 | brake diagnostic"),
                                  (specs[:4], specs[4:]), strict=True):
        ax.add_patch(Rectangle((0, 0), POSITION_M*1000, math.degrees(HEADING_RAD),
                               facecolor="#dbeee5", edgecolor="#45906f", linewidth=.7, zorder=0))
        ax.text(23, .67, "Arrival\nwindow", fontsize=8, color="#236344", ha="center")
        for label, name, color, style, stop in subset:
            path, = [p for p in rows if Path(p).name == name]
            row, outcome = rows[path], verified[path]
            if any(file_hash(Path(path)) != sha for path, sha in row["inputs"].items()):
                raise ValueError("An original run has changed since the cargo audit")
            trace = row["samples_in_target_region"]
            x = [s["distance_m"]*1000 for s in trace]
            y = [math.degrees(s["heading_rad"]) for s in trace]
            ax.plot(x, y, style, color=color, linewidth=1.6, label=label)
            if stop == "veto":
                ax.plot(x[-1], y[-1], marker="x", color=color, markersize=8)
            if outcome["complete_requested_task"]:
                final, = [p for p in outcome["measured_legs"] if p["phase"] == "mobile_with_cargo"]
                ax.plot(final["position_error_m"]*1000, math.degrees(final["angle_error_rad"]), "D",
                        color=color, markeredgecolor="white", markersize=7, zorder=4)
        ax.set(xlim=(xlim, 0), ylim=(0, ylim), xlabel="Distance to endpoint (mm)")
        ax.set_title(header, loc="left")
        ax.grid(alpha=.18, linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].set_ylabel("Absolute heading error (deg)")
    figure.suptitle("Measured approach to the cargo stop\nDiamonds: settled and cargo verified   |   X: last sample before preview rejection",
                    fontsize=12, linespacing=1.5)
    with args.output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "verified", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
