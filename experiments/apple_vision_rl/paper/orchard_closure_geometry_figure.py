"""Plot recorded final wrist images and independent pre-ramp geometry."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def render(original, corrected, output):
    a, b = map(read, (original, corrected))
    inputs = a["inputs"] | b["inputs"] | fingerprints([original, corrected, Path(__file__)])
    require_hashes(inputs)
    old, new = [{p["id"]: p for p in trial["rows"]} for trial in (a, b)]
    ordered = [(controller[key], f"{park} / {tag}")
               for key, park in (("shallower_park", "Shallower park"), ("wider_park", "Wider park"))
               for controller, tag in ((old, "original"), (new, "cylinder"))]
    if any(row["status"] != "measured" for row, _ in ordered):
        raise ValueError("Each displayed closure must have real pre-ramp receipts")
    if {r["measured"]["ideal_lateral_allowance_m"] for r, _ in ordered} != {.0005}:
        raise ValueError("These repeats did not have the same simulated pad/axis dimensions")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)

    fig, axes = plt.subplot_mosaic([["original", "corrected"], ["offsets", "offsets"]],
                                   figsize=(10.6, 7.7), layout="constrained",
                                   gridspec_kw=dict(height_ratios=[1.05, 1.0]))
    colors = ["#a74940", "#047f74"]
    for axis, group, title, color in (
        ("original", old, "Original center estimate", colors[0]),
        ("corrected", new, "Guarded cylinder estimate", colors[1]),
    ):
        row = group["shallower_park"]
        frame = row["observation"]
        if frame not in inputs:
            raise ValueError("The plotted frame was not signed in the closure audit")
        with np.load(frame, allow_pickle=False) as src:
            rgb = src["wrist_rgb"]
            height, width = rgb.shape[:2]
            axes[axis].imshow(rgb[height//8:-height//8, width//6:-width//6])
        ax = axes[axis]
        outcome = "Two pads; fruit retained after departure" if row["full_task"] else "Single pad; jaws reopen"
        ax.set_title(title, fontweight="bold", loc="left", color=color)
        ax.set_axis_off()
        ax.text(.01, -.036, outcome, transform=ax.transAxes, color=color, fontsize=10, va="top")

    ax = axes["offsets"]
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(-.50, .50, color="#e5f2ed", zorder=0)
    ax.axvline(0, color="#81968c", linewidth=1)
    values = []
    for i, (row, label) in enumerate(ordered):
        estimate = 1000 * row["optical_y_m"]
        measured = 1000 * row["at_image_pose_from_pre_ramp_m"][1]
        color = colors[i % 2]
        ax.plot([estimate, measured], [i, i], linewidth=2.1, color=color, alpha=.67)
        ax.scatter(estimate, i, s=65, facecolor="white", edgecolor=color, linewidth=1.5, zorder=4)
        ax.scatter(measured, i, s=54, color=color, zorder=5)
        values.append(dict(label=label, measured_mm=measured, image_estimate_mm=estimate,
                           original_frame=row["observation"], link_packets=row["raw"],
                           native_bilateral=row["native_bilateral"], full_task=row["full_task"]))
    ax.set_yticks(range(4), [label for _, label in ordered])
    ax.set_xlim(-.92, .65)
    ax.set_ylim(3.8, -1.2)
    ax.set_xlabel("Signed lateral offset relative to tool center (mm)")
    ax.set_title("Wrist-image estimate versus pre-ramp Gazebo link measurement", loc="left", fontweight="bold")
    ax.legend(handles=[
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#263d46", linestyle="None",
               label="Image estimate"),
        Line2D([], [], marker="o", color="#263d46", linestyle="None", label="Link packet in image tool frame"),
    ], loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax.text(.47, 3.67, "Shading: ideal symmetric capture corridor, not a pass criterion",
            color="#3a5a4d", ha="right", fontsize=8)
    fig.suptitle("Stem centering at the same two parking poses", fontweight="bold", fontsize=15)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    save(output.with_suffix(".json"), dict(inputs=inputs | fingerprints([output]), values=values,
         scope="Actual wrist exposures at each trial's final visual estimate; not replayed or synthesized. "
               "Known-park diagnostic comparisons, not a held-out result."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "corrected", "output"):
        parser.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    a = parser.parse_args()
    render(a.original, a.corrected, a.output)
