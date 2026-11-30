"""Visualize audited native contact and predictions from the preceding camera pair."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import orchard_fragment_native_transfer as transfer
from . import orchard_native_radius_contrast as experiment
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M
from .joint_stations import read


def checked_rows(native_path, model_path):
    physical, estimates = map(read, (native_path, model_path))
    native_hash = fingerprints([native_path])
    require_hashes(native_hash)
    if (physical["schema"] != experiment.SCHEMA or estimates["schema"] != transfer.SCHEMA or
            any(estimates["inputs"].get(k) != v for k, v in native_hash.items())):
        raise ValueError("The plotted probabilities must be tied to the same audited native closes")
    base = {r["id"]: r for r in estimates["rows"]}
    if len(base) != len(estimates["rows"]) or set(base) != {r["id"] for r in physical["rows"]}:
        raise ValueError("Do not remove attempted runs from the evidence figure")
    joined = []
    for r in physical["rows"]:
        s = base[r["id"]]
        if r["action"] != s["action"] or r["contact"] is not s["contact"]:
            raise ValueError("A prediction labels a different action or a different contact")
        joined.append(r | dict(learned=s["scores"], moved=s["moved"]))
    return sorted(joined, key=lambda r: (r["radius_mm"], r["action"]))


def render(native_path, model_path, output):
    if output.exists():
        raise ValueError("Write the figure outside the existing evidence")
    rows = checked_rows(native_path, model_path)
    labels = {True: "Bilateral", False: "No bilateral", None: "Not labeled"}
    colors = {True: "#12746c", False: "#bf5b38", None: "#879297"}
    markers = {True: "o", False: "x", None: "s"}
    fig, (mechanical, predictive) = plt.subplots(1, 2, figsize=(10.6, 4.7), layout="constrained",
                                               gridspec_kw={"width_ratios": [1.14, 1.]})
    fig.suptitle("Native mobile apple picking: contact by stem size and commanded trim", fontweight="bold", fontsize=15)
    fig.supxlabel("Four Gazebo runs on one unseen tree. Predictions use pre-close RGB-D and planned pose; "
                  "measured stem radii and pad poses are evaluation labels.", fontsize=9)
    mechanical.set_title("A  Measured contact", loc="left", fontweight="bold")
    predictive.set_title("B  Predicted bilateral probability", loc="left", fontweight="bold")
    y = list(reversed(range(len(rows))))
    ticks = [f"Radius {r['radius_mm']:.2f} mm\n{('Edge' if r['action'] else 'Centered')} action" for r in rows]
    for i, (row, coordinate) in enumerate(zip(rows, y, strict=True)):
        contact, measured = row["contact"], row["offset_mm"]
        half_width = row["radius_mm"] - 1000.*CLOSE_M
        mechanical.hlines(coordinate, -half_width, half_width, color="#dce6e8", linewidth=13, zorder=0)
        if measured is not None:
            mechanical.scatter(measured, coordinate, color=colors[contact], marker=markers[contact], s=70, zorder=3)
            disposition = "retained" if row["full"] else labels[contact].lower()
            mechanical.annotate(f"{measured:+.3f} mm, {disposition}", (measured, coordinate),
                                xytext=(0, -13), textcoords="offset points", ha="center", fontsize=9)
        else:
            mechanical.text(0., coordinate, "No measured closure", fontsize=9, va="center", ha="center")
        a = row["scores"].get("unregularized_rgbd_radius")
        b = row["learned"].get(transfer.model.PAIRED)
        if a is not None and b is not None:
            predictive.plot([a, b], [coordinate + .10, coordinate - .10], color="#a2b3bd", linewidth=1.)
        if a is not None:
            predictive.scatter(a, coordinate + .10, color="#326382", marker="D", s=48, label="RGB-D geometry" if not i else None)
        if b is not None:
            predictive.scatter(b, coordinate - .10, facecolor="white", edgecolor="#b75b31", marker="o",
                               linewidth=1.6, s=66, label="Paired learned model" if not i else None)
    bound = max(.8, max(abs(r["offset_mm"] or 0.) for r in rows)*1.22)
    mechanical.axvline(0., linewidth=.85, color="#8f9fa7", zorder=1)
    mechanical.set(xlim=(-bound, bound), yticks=y, yticklabels=ticks, xlabel="Signed physical offset at closure (mm)")
    predictive.axvline(.5, linestyle="--", linewidth=.8, color="#8f9fa7", zorder=0)
    predictive.set(xlim=(-.025, 1.025), yticks=y, yticklabels=[], xlabel="Predicted probability")
    if predictive.get_legend_handles_labels()[0]:
        predictive.legend(loc="lower left", frameon=False, fontsize=9)
    for ax in (mechanical, predictive):
        ax.set_ylim(-.78, len(rows)-.52)
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
    mechanical.text(.012, .03, "Gray bands: nominal radius minus pad stop", transform=mechanical.transAxes,
                    fontsize=8.5, color="#435662")
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "transfer", "output"):
        p.add_argument("--" + k, required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    render(a.native, a.transfer, a.output)
