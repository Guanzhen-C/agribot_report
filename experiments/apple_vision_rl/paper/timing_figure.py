"""Plot native wrist observations and the corresponding offline input swaps."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .joint_stations import read
from .timing_factorial import approach_pair


def run(args):
    cases = read(args.scores)["results"]
    pair = approach_pair(Path(cases[0]["episode"]), {})
    elapsed = (pair[1][3]["wrist_stamp_ns"]-pair[0][3]["wrist_stamp_ns"])*1e-9
    fig = plt.figure(figsize=(10.5, 4.6), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=(1., 1., 1.95), left=.04, right=.98, top=.83, bottom=.19,
                            wspace=.59)
    for i, title in enumerate(("A  |  Before advance", "B  |  At the stem")):
        ax = fig.add_subplot(grid[i])
        ax.imshow(pair[i][0][0].transpose(1, 2, 0))
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel(f"Wrist RGB input   +{i*elapsed:.2f} s", fontsize=9)
        ax.set(xticks=[], yticks=[])
    ax = fig.add_subplot(grid[2])
    colors = ("#006f73", "#905019", "#394968")
    for i, (case, color) in enumerate(zip(cases, colors, strict=True)):
        y = np.arange(3)+(.22*(i-1))
        effects = []
        table = {tuple(map(int, key)): row["close_minus_advance"] for key,row in case["rows"].items()}
        for index in range(3):
            diffs = [table[bits[:index]+(1,)+bits[index+1:]]-table[bits]
                     for bits in product((0, 1), repeat=3) if bits[index] == 0]
            effects.append(float(np.mean(diffs)))
        ax.scatter(effects, y, color=color, s=38, label=f"Tree {args.trees[i]}", zorder=3)
        ax.hlines(y, 0., effects, color=color, lw=1.8)
    ax.set_yticks(range(3), ("Wrist RGB-D", "Chassis RGB", "Measured arm state"), fontsize=9)
    ax.invert_yaxis()
    ax.set_title("C  |  Swapped timing cues", loc="left", weight="bold", fontsize=11)
    ax.set_xlabel("Change in close-minus-advance score", fontsize=9)
    ax.axvline(0., color="#667175", lw=.7, zorder=0)
    ax.grid(axis="x", color="#e3e8e9", zorder=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("Apple picking: visual timing versus measured arm motion", x=.03, ha="left", y=.96,
                 fontsize=15, fontweight="bold")
    fig.text(.03, .027, "Paired native frames and offline input swaps. Swapped frames were never used to drive the arm.",
             fontsize=9, color="#414b52")
    with args.output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=172)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=int, nargs=3, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
