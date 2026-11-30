"""Show same-station intervention traces with original wrist images and contact timestamps."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .catalog import file_hash
from .contact_protocol import CLOSE_M, COMMAND_LEAD_SEC, DWELL_BOUNDARIES, OPEN_M, RAMP_SEC
from .joint_stations import read


def run(args):
    trial = read(args.run/"probe_summary.json")
    cases = []
    for label in ("bilateral", "partial", "empty"):
        rows = [r for r in trial["trials"] if r["label"] == label and not r.get("camera_error")]
        if rows:
            cases.append(rows[0])
    if len(cases) < 2:
        raise ValueError("A figure needs distinct observed outcomes from the same station")
    figure, axes = plt.subplots(2, len(cases), figsize=(4.5*len(cases), 6.2), layout="constrained",
                               gridspec_kw=dict(height_ratios=(1., 1.15)), squeeze=False)
    colors = ("#176a9a", "#a64b21")
    for i, row in enumerate(cases):
        if any(file_hash(Path(p)) != sha for p, sha in row["source_sha256"].items()):
            raise ValueError("Original synchronized evidence changed")
        raw = read(Path(row["sensor_file"]))
        t0 = raw["command_ns"]
        with np.load(row["wrist_file"], allow_pickle=False) as archive:
            wrist = archive["rgb"][3]
            sample = (archive["camera_ns"][3, 1]-t0)/1e9
        view, ax = axes[:, i]
        view.imshow(wrist)
        view.set_axis_off()
        view.set_title(f"{row['label'].replace('_', ' ').capitalize()}: probe {row['index']:02d}\n"
                       f"Wrist RGB at +{sample:.3f} s")
        jaw, joints = zip(*raw["joints"], strict=True)
        time = (np.asarray(jaw)-t0)/1e9
        aperture = np.asarray(joints)[:, -2:]*1e3
        ax.axvspan(DWELL_BOUNDARIES[0], DWELL_BOUNDARIES[-1], color="#e2f0e6", zorder=0)
        ax.axvline(.85, linestyle=":", color="#48505b", linewidth=1.)
        ax.plot([0., COMMAND_LEAD_SEC, COMMAND_LEAD_SEC+RAMP_SEC, 1.49],
                [OPEN_M*1e3, OPEN_M*1e3, CLOSE_M*1e3, CLOSE_M*1e3],
                "--", color="#545454", linewidth=1., label="Nominal command")
        stem = raw["model"]+"::fruit::grasp_stem"
        for side, color in enumerate(colors):
            ax.plot(time, aperture[:, side], color=color, label=f"Finger {side+1}")
            hits = [(t-t0)/1e9 for t, pairs in raw["contacts"][side] if any(stem in pair for pair in pairs)]
            ax.plot(hits, [-.28-.36*side]*len(hits), "|", color=color, markersize=5)
        ax.set(xlim=(0, 1.5), ylim=(-1., 9.6), xlabel="Time after close command (s)")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_ylabel("Finger displacement (mm)")
            ax.legend(loc="upper right", frameon=False, fontsize=8)
    figure.suptitle(f"Same close profile, different measured outcomes: {trial['site']}\n"
                    "Dotted: forecast deadline | Shaded: persistence label window | Bottom ticks: measured stem contact",
                    fontsize=12, linespacing=1.5)
    with args.output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=155)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
