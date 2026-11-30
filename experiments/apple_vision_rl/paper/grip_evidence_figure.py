"""Render a raw synchronized Gazebo example without replacing native pixels."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .catalog import file_hash
from .joint_stations import read


def run(args):
    case, = [r for r in read(args.evidence)["accepted"] if r["id"] == args.episode]
    figure = plt.figure(figsize=(12.8, 8.8))
    grid = figure.add_gridspec(3, 4, width_ratios=[1., 1., 1., .038],
                             left=.065, right=.92, bottom=.03, top=.86, hspace=.061, wspace=.08)
    axs = np.array([[figure.add_subplot(grid[row, col]) for col in range(3)] for row in range(3)])
    cbar = None
    headings = ("Before advance", "At stem, before closure", "After bilateral contact")
    t0 = case["steps"][0]["clock_ns"]["depth_stamp_ns"]
    for column, (step, title) in enumerate(zip(case["steps"], headings, strict=True)):
        path = Path(step["raw"])
        if file_hash(path) != step["sha256"]:
            raise ValueError("The indexed original capture changed")
        with np.load(path, allow_pickle=False) as frame:
            wrist, overview, depth = (frame[k] for k in ("wrist_rgb", "overview_rgb", "wrist_depth_m"))
        axial = (step["clock_ns"]["depth_stamp_ns"]-t0)/1e9
        axs[0, column].imshow(wrist)
        axs[0, column].set_title(f"{title}\n{step['action']} | +{axial:.2f} s", fontsize=12, loc="left")
        valid = np.isfinite(depth) & (depth > 0.)
        cbar = axs[1, column].imshow(np.ma.masked_where(~valid, depth), vmin=.04, vmax=.5, cmap="viridis")
        axs[2, column].imshow(overview)
        for ax in axs[:, column]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, title in zip(axs[:, 0], ("Wrist RGB", "Wrist depth", "Chassis RGB"), strict=True):
        ax.set_ylabel(title, fontsize=12, labelpad=10)
    figure.colorbar(cbar, cax=figure.add_subplot(grid[1, 3]), label="Depth (m), clipped at 0.50 m")
    contact = case["contact"]
    figure.suptitle(f"Gazebo grasp boundary  |  {case['id']}\n"
                    f"Tree {case['tree']}   /   two stem pads confirmed at sim {contact['sim_time']:.1f} s",
                    fontsize=15, y=.974)
    with args.output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=145)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
