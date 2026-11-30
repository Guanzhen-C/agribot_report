"""Show a registered held-out wrist sequence and the measured view-choice endpoints."""

import argparse
from pathlib import Path

import numpy as np

from .approach_capture import require_hashes
from .joint_stations import read
from .orchard_pregrasp_pairs import CHOICES


POLICIES = (
    ("Same pose", "stay"),
    ("Axial retreat", "retreat"),
    ("Scores only", "scores_only"),
    ("Scores + RGB-D", "scores_rgbd"),
    ("Paired oracle", "observed_oracle"),
)


def draw(scored, fitted, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vla_wire import CROP

    data, report = read(scored), read(fitted)
    require_hashes(data["inputs"] | report["inputs"])
    test = [r for r in data["rows"] if r["fold"] == "test"]
    if not test or [(r["tree"], r["context"]) for r in test] != [
        (r["tree"], r["context"]) for r in report["test"]
    ]:
        raise ValueError("Figure must use the same held-out observations as the model report")
    # Deterministic example, not selected for the direction or success of an intervention.
    example = next((r for r in test if r["uncertain"]), test[0])
    frames = [("Initial view", example["initial"], example["first"])]
    for action in example["context"]["order"]:
        chosen = example["options"][action]
        name = "Same pose" if action == "stay" else "Axial retreat"
        frames.extend((f"{name} {k}", raw, v)
                      for k, (raw, v) in enumerate(zip(chosen["raw"], chosen["votes"], strict=True), 1))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12.5, 7.4), layout="constrained")
    grid = fig.add_gridspec(2, 10, height_ratios=(1., 1.1))
    color = "#176d65"
    for i, (title, chip, vote) in enumerate(frames):
        ax = fig.add_subplot(grid[0, 2*i:2*i+2])
        with np.load(chip["path"], allow_pickle=False) as raw:
            ax.imshow(raw["wrist_rgb"][CROP])
        ax.set_axis_off()
        ax.set_title(f"{title}\n{vote['action']}  |  {vote['margin']:.3f}",
                     color=color if vote["accepted"] else "#93442f")
    names = [name for name, _ in POLICIES]
    labels = ["All paired contexts", "Original low-margin contexts"]
    modes = ("all_paired", "original_uncertain")
    for k, (group, label) in enumerate(zip(modes, labels, strict=True)):
        ax = fig.add_subplot(grid[1, 5*k:5*k+5])
        values = report["policies"][group]
        n, trees = values["stay"]["cases"], values["stay"]["trees"]
        ax.set_title(f"{label}: {n} contexts / {trees} trees", loc="left")
        if n:
            bars = ax.barh(names, [values[a]["admissible"] for _, a in POLICIES],
                           color=[color, color, "#b55e44", "#b55e44", "#7a8490"])
            ax.bar_label(bars, fmt="%d", padding=5)
            ax.set_xlim(0, max(1, n*1.18))
            ax.invert_yaxis()
            ax.set_xlabel("Pairs with two native ADVANCE approvals")
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.2)
        else:
            ax.text(.5, .5, "No eligible context recorded", va="center", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.suptitle(
        f"Physically measured view changes, replayed VLA decisions\n"
        f"Tree {example['tree']}, context {example['context']['index']}  |  "
        f"Unchanged margin {report['original_margin']:.2f}  |  "
        f"{len(CHOICES)} paired options; no grasp executed",
        weight="bold", color="#223047",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("scores", "fitted", "output"):
        p.add_argument("--"+arg, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    draw(a.scores, a.fitted, a.output)
