"""Show measured acquisition frames beside the registered analysis outcomes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from .joint_stations import read


def draw(root, trial, output):
    rows = [e for e in read(trial / "harvest.json")["events"] if e["event"] == "active_view_observed"]
    if len(rows) < 2:
        raise ValueError("The selected run does not have before/after observations")
    first, second = rows[:2]
    fig = plt.figure(figsize=(10.5, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1.))
    for position, row, title in ((0, first, "A  Before the guarded move"), (1, second, "B  After the guarded move")):
        ax = fig.add_subplot(grid[0, position])
        with np.load(trial / "whole_task" / row["archive"], allow_pickle=False) as frame:
            if frame["stamp_ns"].item() != row["frame_stamp_ns"]:
                raise ValueError("Camera frame no longer matches the recorded observation")
            ax.imshow(frame["rgb"])
        for item in row["candidates"]:
            if item["coarse_reach"]:
                ax.add_patch(Circle(np.asarray(item["uv"])*2, 22, color="#ffe36d", fill=False, linewidth=2.3))
        ax.set_title(title, loc="left", pad=8, fontweight="semibold")
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :])
    methods = read(root / "fit/holdout.json")["metrics"]
    order = ["no_move", "fixed_reference", "geometry_q", "shuffled_q", "matched_view_q"]
    labels = ["No move", "Fixed reference", "Geometry Q", "Shuffled Q", "Matched-view Q"]
    counts = [[methods[k]["outcomes"].get(s, 0) for k in order] for s in ("correct", "wrong", "seek", "unavailable")]
    assert all(sum(values) == methods[method]["cases"] for method, values in zip(order, zip(*counts), strict=True))
    start = np.zeros(len(order))
    for items, color, label in zip(counts, ("#1f7285", "#bf533b", "#d4d9de", "#77828d"),
                                   ("Correct pair", "Wrong pair", "No pair", "Unavailable"), strict=True):
        if not sum(items):
            continue
        ax.barh(labels, items, left=start, color=color, label=label, height=.62)
        for i, width in enumerate(items):
            if width:
                ax.text(start[i]+.5*width, i, str(width), color="white" if label in ("Correct pair", "Wrong pair") else "#17252c",
                        va="center", ha="center", fontweight="semibold")
        start += np.asarray(items)
    ax.invert_yaxis()
    ax.set(xlim=(0, int(start[0])), xlabel="Recorded fixed-view sequences (24 trees, 2 pose realizations per tree)")
    ax.set_title("C  Offline observation-policy comparison", loc="left", pad=6, fontweight="semibold")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", bbox_to_anchor=(1., 1.0), ncol=3, frameon=False, fontsize=9)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "trial", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Do not overwrite experiment evidence")
    draw(args.root, args.trial, args.output)


if __name__ == "__main__":
    main()
