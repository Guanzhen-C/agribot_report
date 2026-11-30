"""Draw actual custody milestones separately from the paired model replay."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_native_retreat_handoff import SCHEMA
from .sealed_hash_session import sealed_hash_session


LABEL = {"raw": "Raw", "normalized": "Normalized"}
MARKS = {
    "park": ("Park verified", "o", "#537581"),
    "retreat": ("Checked retreat", "s", "#bc784c"),
    "tray": ("Fruit in tray", "D", "#287469"),
    "departure": ("Fruit retained at exit", "^", "#205e93"),
    "veto": ("Upstream veto", "x", "#ae4f4a"),
}


def make(root, shadows, output):
    actual_path = root / "verified_retreat_handoffs.json"
    actual, replay = map(read, (actual_path, shadows))
    evidence = output.with_suffix(".json")
    if (actual["schema"] != SCHEMA or replay["schema"] != SCHEMA or output.exists() or evidence.exists() or
            [r["id"] for r in actual["rows"]] != [r["id"] for r in replay["rows"]]):
        raise ValueError("Use the terminal paired report and new figure output")
    signed = fingerprints([actual_path, shadows, Path(__file__)])
    phases = []
    for row in actual["rows"]:
        attempted = root / row["id"] / "trial"
        m, h = (attempted / k for k in ("mission.json", "harvest.json"))
        mission, harvest = [read(s)["events"] for s in (m, h)]
        milestones = dict(park=unique(mission, "fixed_world_station_rechecked"), retreat=unique(harvest, "native_short_retreat_motion"),
                          tray=unique(harvest, "fruit_deposited"), departure=unique(mission, "mobile_cargo_verified"),
                          veto=unique(harvest, "failed"))
        have = {k: v["sim_time"] for k,v in milestones.items() if v}
        if row["retained"] is not bool(milestones["departure"] and milestones["departure"]["inside"]):
            raise ValueError("The timeline cannot award virtual custody to a noncompleted attempt")
        if row["clear"] and have.get("veto") is not None:
            have.pop("veto")  # The role's end status stays in the signed full ledger.
        paths = fingerprints([m, h])
        if any(actual["inputs"].get(k) != v for k,v in paths.items()):
            raise ValueError("Only original audited task event logs may be plotted")
        signed |= paths
        phases.append(have)
    require_hashes(signed)
    fig, (trajectory, score) = plt.subplots(1, 2, figsize=(12.0, 5.0), layout="constrained",
                                            gridspec_kw={"width_ratios":[1.33, 1]})
    labels = [f'{k+1}. {LABEL[r["role"]]}' for k,r in enumerate(actual["rows"])]
    for i, (milestones, row) in enumerate(zip(phases, replay["rows"], strict=True)):
        if milestones:
            trajectory.hlines(i, 0, max(milestones.values()), color="#becace", linewidth=1.3)
        for stage, t in milestones.items():
            name, mark, c = MARKS[stage]
            trajectory.scatter(t, i, marker=mark, c=c, s=44, label=name, zorder=3)
        if row["raw"] is None:
            score.text(.5, i, "Handoff was not reached", transform=score.get_yaxis_transform(),
                       va="center", ha="center", color="#5d6870", fontsize=9)
            continue
        a, b = (row[k]["tray_margin"] for k in ("raw", "normalized"))
        score.plot([a,b],[i,i],color="#9ba9aa",linewidth=1.45)
        for value, mode, color, marker in ((a,"raw","#bc784c","o"), (b,"normalized","#287469","s")):
            score.scatter(value, i, color=color, marker=marker, s=60 if mode==row["role"] else 44,
                          facecolors=color if mode==row["role"] else "none", zorder=3)
            score.annotate(f"{value:+.2f}", (value,i), xytext=(0,9), textcoords="offset points",
                           ha="center", color=color, fontsize=8)
    for a in (trajectory, score):
        a.set_yticks(range(len(labels)), labels)
        a.set_ylim(len(labels)-.6, -.6)
        a.grid(axis="x", color="#e4e9eb")
        a.set_axisbelow(True)
    trajectory.set(xlabel="Gazebo time (s)", title="Actual mobile and custody outcomes")
    handles, names = trajectory.get_legend_handles_labels()
    legend = dict(zip(names, handles, strict=True))
    trajectory.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(.52,-.16),
                      ncol=2, frameon=False, fontsize=8)
    threshold = score.axvline(.12,color="#596278",linestyle="--",linewidth=1.,label="Original margin required")
    score.set(xlabel="Signed tray margin vs. best competing action", title="Same recorded input, offline replay")
    score.margins(x=.12)
    score.legend(handles=[threshold,
                 Line2D([], [], color="#bc784c", marker="o", linestyle="", label="Raw input"),
                 Line2D([], [], color="#287469", marker="s", linestyle="", label="Normalized input"),
                 Line2D([], [], color="#596278", marker="o", markerfacecolor="none", linestyle="", label="Offline alternative")],
                 loc="upper center", bbox_to_anchor=(.5,-.16), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Verified short-retreat handoff: native execution and paired inference", fontsize=14)
    fig.savefig(output, dpi=210)
    plt.close(fig)
    save(evidence, dict(inputs=signed | fingerprints([output]), milestones_sim_s=phases,
         source=str(actual_path), shadows=str(shadows), scope="Only actual milestones and separately labeled replay."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "shadows", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=True)
    a = p.parse_args()
    with sealed_hash_session():
        make(a.root, a.shadows, a.output)
