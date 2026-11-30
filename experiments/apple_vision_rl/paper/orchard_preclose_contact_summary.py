"""Summarize audited live decisions without treating a non-actuation as a miss."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_gripper_tolerance_audit import ALL_PADS_FAILURE
from .orchard_preclose_contact import SCHEMA as OFFLINE
from .orchard_preclose_contact_live import POLICIES, SCHEMA


LABELS = ("Contact learner", "Optical learner", "Calibrated geometry")
COLORS = ("#1c7969", "#bf6a30", "#406da4")


def contact_outcome(row, events):
    ramp = unique(events, "native_anchor_ramp_issued")
    if bool(ramp) != row.get("native_ramp", False):
        raise ValueError("Audit and native closure command disagree")
    if row["contact"] is True:
        if not ramp or not all(row["bilateral"]):
            raise ValueError("A contact success requires both native pad streams")
        return True
    if not ramp:
        return None
    failure = unique(events, "failed")
    if (failure and failure["error"] == ALL_PADS_FAILURE and failure["sim_time"] > ramp["sim_time"] and
            not unique(events, "stem_contacts_confirmed", model=row["model"])):
        return False
    if row["contact"] is False:
        raise ValueError("A recorded miss needs the timed native response")
    return None


def analyze(live_file, offline_file, output):
    live, offline = map(read, (live_file, offline_file))
    if live["schema"] != SCHEMA or offline["schema"] != OFFLINE:
        raise ValueError("The report must pair the original offline and live audits")
    inputs = live["inputs"] | offline["inputs"] | fingerprints([live_file, offline_file, Path(__file__)])
    values = []
    stats = {policy: Counter() for policy in POLICIES}
    for r in live["rows"]:
        run = Path(r["run"])
        harvest = run / "harvest.json"
        events = read(harvest)["events"] if harvest.is_file() else []
        c = stats[r["policy"]]
        decision = r.get("decision")
        choice = decision["choice"] if decision else None
        picked = decision["candidates"][choice] if choice is not None else None
        result = contact_outcome(r, events)
        if harvest.is_file():
            inputs |= fingerprints([harvest])
        if r.get("native_ramp"):
            inputs |= fingerprints([run / "closure_link_packets.json"])
        loaded = r["loaded"] is True
        c.update(attempts=1, ranked=picked is not None, issued_close=bool(r.get("native_ramp")),
                 known_contact=result is not None, bilateral=result is True, no_bilateral=result is False,
                 no_close=not r.get("native_ramp"), loaded=loaded)
        values.append(dict(id=r["id"], repeat=r["repeat"], policy=r["policy"], contact=result,
                           dispatched_trim_mm=picked["trim_m"]*1000. if picked else None, loaded=loaded,
                           payload_travel_m=r["mobility"]["mobile_with_cargo"]["travel_m"] if loaded else None,
                           pad_reports=r.get("bilateral"), physical_error_mm=r["physical"]["relative_error_m"]*1000.
                           if r.get("physical") else None, failure=r["error"], run=str(run)))
    require_hashes(inputs)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "summary.json", dict(schema=SCHEMA, inputs=inputs, statistics=stats, episodes=values,
         scope="Contact false requires a command followed by the native two-pad timeout. This comparison "
               "uses one development tree and two cold runs per policy, not independent trees."))
    pairs = [p for p in offline["pairs"] if p["eligible"] and "predictions" in p]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    fig.subplots_adjust(left=.21, right=.97, top=.86, bottom=.23, wspace=.40)
    y = np.arange(len(pairs))
    for j, (policy, name, color) in enumerate(zip(POLICIES, LABELS, COLORS, strict=True)):
        difference = []
        for pair in pairs:
            winner, = [i for i, r in enumerate(pair["rows"]) if r["contact"]]
            scores = pair["predictions"][policy]
            difference.append(scores[winner] - scores[1-winner])
        left.scatter(difference, y+(j-1)*.19, color=color, s=45, label=name, zorder=3)
    left.set_yticks(y, [f"Tree {p['tree']} | pad {p['comparisons']['bias_m']*1000:+.2f} mm" for p in pairs])
    left.axvline(0, color="#616770", linewidth=.85)
    left.set(xlim=(-1.04, 1.04), xlabel="Score of contacted action minus other action",
             title="A. Two-frame diagnostic replay")
    left.grid(axis="x", color="#e2e5ea", zorder=0)
    stages = ("ranked", "issued_close", "bilateral", "loaded")
    x = np.arange(len(stages))
    for i, (policy, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
        right.bar(x+(i-1)*.24, [stats[policy][stage] for stage in stages], width=.22, color=color, zorder=3)
    right.set(ylim=(0, 2.25), yticks=(0, 1, 2), ylabel="Episodes (out of 2 per method)",
              title="B. Native mobile harvest at one known site")
    right.set_xticks(x, ("Ranked", "Closed", "Two pads", "Loaded exit"))
    right.grid(axis="y", color="#e2e5ea", zorder=0)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .018),
               ncol=3, frameon=False)
    fig.savefig(output / "preterminal_contact_comparison.png", dpi=210)
    plt.close(fig)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("live", "offline", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    args = p.parse_args()
    analyze(args.live, args.offline, args.output)
