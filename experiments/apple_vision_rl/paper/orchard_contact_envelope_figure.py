"""Render the raw contact witnesses and held-out comparison side by side."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import orchard_contact_envelope as experiment
from .approach_capture import require_hashes
from .joint_stations import read


def render(evidence, comparison, output):
    physical, measured = read(evidence), read(comparison)
    if physical["schema"] != experiment.dense.SCHEMA or measured["schema"] != experiment.SCHEMA:
        raise ValueError("Only the preregistered paired contact reports are compatible")
    require_hashes(measured["inputs"])
    labels = {r["key"]: r for r in physical["rows"]}
    checked = {r["key"]: r for rows in measured["heldout"].values() for r in rows}
    if any(k not in labels or labels[k]["actual_mm"] != v["actual_mm"] or
           labels[k]["bilateral"] != v["contact"] for k, v in checked.items()):
        raise ValueError("The measured label and figure input disagree")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.9), layout="constrained",
                                     gridspec_kw=dict(width_ratios=[1.05, 1.]))
    fig.suptitle("Apple stem capture: measured Gazebo contact and whole-tree holdout", fontweight="bold", fontsize=16)
    fig.supxlabel(f"{len(labels)} closures, {len(checked)} with paired pre-action observations, "
                  f"{len(measured['heldout'])} held-out trees", fontsize=10)
    left.set_title("A   Measured contact at each close", loc="left", fontweight="bold")
    left.axvspan(-.50, .50, color="#eff4f5", alpha=1., zorder=0)
    for x in (-.5, .5):
        left.axvline(x, color="#526975", linewidth=1., linestyle="--", zorder=1)
    trees = sorted({r["tree"] for r in physical["rows"]})
    for success, color, marker, title in ((True, "#15716e", "o", "Bilateral"),
                                         (False, "#b9492d", "x", "Single side")):
        selection = [r for r in physical["rows"] if r["bilateral"] == success]
        left.scatter([r["actual_mm"] for r in selection], [trees.index(r["tree"]) for r in selection],
                     color=color, marker=marker, s=48, linewidths=1.4, label=f"{title} (n={len(selection)})", zorder=3)
    left.set(xlim=(-.66, .66), ylim=(-.48, len(trees) - .02), xlabel="Measured stem offset from pad center (mm)",
             yticks=range(len(trees)), yticklabels=[f"Tree {t}" for t in trees])
    left.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    left.grid(axis="y", color="#dce3e7", linewidth=.8)

    names = ["Fixed geometric interval", "Fitted geometric interval", "Center learner (same data)",
             "Center learner (paired)", "Interval learner (same data)", "Interval learner (paired)"]
    order = (experiment.FIXED, experiment.GLOBAL, *experiment.V112, experiment.PLAIN, experiment.PAIRED)
    scores = measured["macro"]["edge"]
    values = [scores[k]["brier"] for k in order]
    right.set_title("B   Boundary prediction on unseen trees", loc="left", fontweight="bold")
    right.barh(names, values, height=.53, color=["#15716e", "#527782", "#9bb1b9", "#627d97", "#d69a75", "#b8613f"])
    for i, value in enumerate(values):
        right.text(value + .003, i, f"{value:.3f}", va="center", fontsize=10)
    right.set(xlim=(0., 1.20 * max(values)), xlabel="Brier score at |offset| = 0.38-0.62 mm (lower is better)")
    right.invert_yaxis()
    right.grid(axis="x", color="#e1e7e9", linewidth=.7)
    right.set_axisbelow(True)
    for ax in (left, right):
        for key in ("right", "top"):
            ax.spines[key].set_visible(False)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "comparison", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    render(args.evidence, args.comparison, args.output)
