"""Create a paper figure from real RGB-D frames and simulator odometry."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.spatial.transform import Rotation

from .joint_stations import read


def one(rows, name):
    item, = [row for row in rows if row["event"] == name]
    return item


def show_frame(ax, directory, filename, event, pixel, title):
    with np.load(directory / "whole_task" / filename, allow_pickle=False) as frame:
        if frame["stamp_ns"].item() != event["frame_stamp_ns"]:
            raise ValueError("Image timestamp and reported target do not match")
        ax.imshow(frame["rgb"])
    ax.add_patch(Circle((2*pixel[0], 2*pixel[1]), 23, fill=False, lw=2, ec="#ffe665"))
    ax.set_title(title, loc="left", pad=8)
    ax.axis("off")


def draw(directory, output):
    arm = read(directory / "harvest.json")["events"]
    mission = read(directory / "mission.json")
    old, new = one(arm, "repark_target_locked"), one(arm, "repark_target_reacquired")
    if old["model"] != new["model"]:
        raise ValueError("This episode did not preserve its fruit identity")
    wait = one(mission["events"], "repark_short_drive_started")
    stop = one(mission["events"], "repark_short_drive_stop")
    with (directory / "nav_truth.jsonl").open() as stream:
        trace = [row["pose"][:2] for line in stream if (row := json.loads(line))["permitted"] and
                 wait["sim_time"] <= row["sim_time_sec"] <= stop["source_stamp_sec"]]
    if len(trace) < 3:
        raise ValueError("Odometry has no measured movement segment")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), layout="constrained")
    show_frame(axes[0], directory, "visual_target_frame.npz", old, old["pixel"], "A  Lock at observation stop")
    show_frame(axes[1], directory, "visual_after_repark.npz", new, new["new_pixel"], "B  Reacquire after movement")
    ax = axes[2]
    x, y = np.array(trace).T
    ax.plot(x, y, color="#297a99", lw=2, label="Measured path")
    start, final = mission["observation_base"], mission["grasp_base"]
    for base, label, color in ((start, "Observation", "#2d5f9b"), (final, "Grasp station", "#7b226d")):
        yaw = Rotation.from_quat(base[3:]).as_euler("xyz")[2]
        ax.quiver(base[0], base[1], math.cos(yaw)*.065, math.sin(yaw)*.065, angles="xy", scale_units="xy",
                  scale=1, color=color, width=.012, label=label)
    anchor = old["point_in_map"]
    ax.scatter(*anchor[:2], marker="*", c="#c77f15", s=95, label="Locked fruit")
    ax.set(xlabel="Map X (m)", ylabel="Map Y (m)", aspect="equal")
    ax.set_title("C  Actual base movement", loc="left", pad=8)
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Do not overwrite a saved evidence figure")
    draw(args.run, args.output)


if __name__ == "__main__":
    main()
