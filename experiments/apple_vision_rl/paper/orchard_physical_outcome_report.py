"""Present matched raw frames and keep endpoint supervision distinct from optics."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_matched_fixture_value import model_from
from .orchard_physical_outcome_cross import ROLES, SCHEMA
from .orchard_scout_policy import choose
from .stem_match_plan import pose_gap


MODES = ("roi_projection", "wide_projection", "fitted_q")


def examples(rows, pairs, weights):
    data = []
    for p in pairs:
        if not p["matched"]:
            continue
        a, b = [next(r for r in rows if (r["tree"], r["fixture"], r["side"]) == (p["tree"], p["fixture"], side))
                for side in ROLES]
        target = dict(zip(ROLES, p["labels"]["loaded"])) if p["labels"]["loaded"] is not None else None
        optical = dict(zip(ROLES, p["labels"]["optical"])) if p["labels"]["optical"] is not None else None
        examples = []
        for q in (a, b):
            first = q["first"]
            ranking = {policy: choose(first["features"], policy, weights) for policy in MODES}
            examples.append(dict(source=first["path"], candidates=first["features"], choice=ranking,
                physical_replay={k: None if target is None else target.get(v) for k, v in ranking.items()}))
        data.append(dict(tree=p["tree"], fixture=p["fixture"], site=a["site"], stationary=a["mode"] != "mobile",
                         initial_examples=examples, pair_body_gap=pose_gap(a["first"]["base"], b["first"]["base"]),
                         pair_wrist_gap=pose_gap(a["first"]["tcp"], b["first"]["tcp"]),
                         optical=optical, loaded=target, pairs=[a["id"], b["id"]]))
    return data


def figure(rows, pairs, output):
    n = len(pairs)
    if not n:
        return
    fig, axes = plt.subplots(n, 4, figsize=(13.2, 3.6 * n + .7), squeeze=False)
    for i, pair in enumerate(pairs):
        episode = [next(r for r in rows if r["id"] == ident) for ident in pair["pairs"]]
        for j, r in enumerate(episode):
            paint = axes[i, 2 * j]
            look = axes[i, 2 * j + 1]
            with np.load(r["first"]["path"], allow_pickle=False) as raw:
                paint.imshow(raw["wrist_rgb"], interpolation="nearest")
            with np.load(r["side_frame"]["path"], allow_pickle=False) as raw:
                look.imshow(raw["wrist_rgb"], interpolation="nearest")
            face = r["side"].removeprefix("aimed_")
            paint.set_title(f"Tree {r['tree']}, {r['fixture'].removeprefix('aimed_')} fixture: prior shared view", fontsize=9)
            look.set_title(f"Measured {face} side view", fontsize=10)
            for ax in (paint, look):
                ax.axis("off")
            if r["full"]:
                n1, n2 = r["bilateral"]
                metres = r["mobility"]["mobile_with_cargo"]["travel_m"]
                verdict = f"Two-pad contact {n1}/{n2}; loaded departure {metres:.3f} m"
            else:
                verdict = "No measured axis; no closure" if not r["side_frame"]["axis"] else "Task did not reach loaded custody"
            look.text(.5, -.065, verdict, ha="center", va="top", transform=look.transAxes, fontsize=8)
    fig.suptitle("Matched physical view actions after mobile arrival", fontsize=15, x=.055, ha="left")
    fig.subplots_adjust(left=.022, right=.985, wspace=.16, top=.84 if n == 1 else .90, bottom=.11, hspace=.31)
    fig.savefig(output, dpi=172)
    plt.close(fig)


def report(root, native_path):
    file = root / "verified_outcomes.json"
    data, model = map(read, (file, native_path))
    if data["schema"] != SCHEMA:
        raise ValueError("Export only auditable same-start, two-action physical data")
    qp = Path(model["weights"]["fitted_q"])
    signed = data["inputs"] | fingerprints([file, native_path, qp, Path(__file__)])
    require_hashes(signed)
    paired = examples(data["rows"], data["pairs"], {"fitted_q": model_from(qp)})
    usable = [p for p in paired if p["loaded"] is not None]
    by_tree = Counter(p["tree"] for p in usable)
    physical_only = [p for p in usable if p["optical"] is not None and p["loaded"] != p["optical"]]
    save(root / "matched_physical_training.json", dict(inputs=signed, pairs=paired, distinct_mobile_trees=len(by_tree),
         counts_by_tree=dict(by_tree), custody_different_from_optics=len(physical_only),
         scope="Within-tree development pairs. Each context counts once, not twice for the two camera streams. "
         "Stored past FQI ranks are replayed on fresh measurements but not an independent test or executed policy. "
         "No new training or fitted checkpoint on this small bank."))
    figure(data["rows"], usable, root / "physical_view_contrasts.png")
    print(json.dumps(dict(measured_pairs=len(paired), mobile_pairs=len(usable), trees=list(by_tree),
                          different_labels=len(physical_only), pair_details=usable)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "native"):
        p.add_argument("--" + k, type=lambda v: Path(v).resolve(), required=True)
    a = p.parse_args()
    report(a.root, a.native)
