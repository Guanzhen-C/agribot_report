"""Display real three-view samples and measured contact as a function of clearance."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def render(audit, output):
    data = read(audit)
    inputs = data["inputs"] | fingerprints([audit, Path(__file__)])
    require_hashes(inputs)
    rows = [r for r in data["rows"] if r["status"] == "usable"]
    training = [r for r in rows if r["fold"] == "train"]
    tree = min(s for s in {r["tree"] for r in training}
               if {r["label"] == "bilateral" for r in training if r["tree"] == s} == {False, True})
    example = min((r for r in training if r["tree"] == tree and r["label"] == "bilateral"),
                  key=lambda r: abs(r["measured_mm"]))
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    panels = [["a", "b", "c"], ["d", "d", "d"]]
    fig, ax = plt.subplot_mosaic(panels, layout="constrained", figsize=(11., 6.3),
                                  gridspec_kw=dict(height_ratios=[1., 1.25]))
    for tag, title, cam in zip(("a","b","c"), ("Early view", "Mid-approach view", "Pre-close view"),
                              example["camera"], strict=True):
        with np.load(cam["path"], allow_pickle=False) as img:
            real = img["wrist_rgb"]
            ax[tag].imshow(real[65:435, 145:495])
        ax[tag].set_axis_off()
        ax[tag].set_title(title, loc="left", fontweight="bold")
    chart = ax["d"]
    trees = sorted({row["tree"] for row in rows})
    colors = {True:"#0b8071", False:"#ad4e44"}
    labels = {True:"Sustained bilateral stem contact", False:"Nonbilateral response"}
    chart.axvspan(-.50,.50,color="#e4f2ed",zorder=0)
    chart.axvline(0.,color="#a0b5ab",linewidth=1)
    chart.spines[["top", "right"]].set_visible(False)
    chart.set_axisbelow(True)
    chart.grid(axis="y", color="#e9edee", linewidth=.7)
    for bi in (True, False):
        group = [r for r in rows if (r["label"] == "bilateral") == bi]
        chart.scatter([r["measured_mm"] for r in group], [trees.index(r["tree"]) for r in group],
                      s=46, label=labels[bi], c=colors[bi], marker="o" if bi else "x", zorder=3)
    split = {r["tree"]:r["fold"] for r in rows}
    chart.set_yticks(range(len(trees)), [f"{t} / {split[t]}" for t in trees])
    chart.set_ylim(-.55, len(trees)+.72)
    chart.set_xlabel("Camera-independent lateral stem offset just before ramp (mm)")
    chart.set_title("Physical outcomes, not commands or classifier labels", loc="left", fontweight="bold")
    chart.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    chart.set_xlim(min(-1.18, min(row["measured_mm"] for row in rows)-.07),
                   max(1.18, max(row["measured_mm"] for row in rows)+.07))
    fig.suptitle("Three causal wrist observations and the physical stem capture region", fontsize=14, fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)
    save(output.with_suffix(".json"), dict(inputs=inputs | fingerprints([output]),
         displayed_probe={k:example[k] for k in ("tree","station","index","camera","link_file","pad_file")},
         shown_rows=[dict(**{k:r[k] for k in ("tree","fold","station","index","measured_mm","label")}) for r in rows],
         scope="Actual RGB crops and independent contact-bank readout; ideal band shown for interpretation. "
               "Missing trials remain in the original audit; this figure has no learned or task-level success claim."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit","output"):
        p.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    render(a.audit, a.output)
