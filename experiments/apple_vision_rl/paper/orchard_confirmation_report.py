"""Tabulate the frozen orchard evaluation without hiding upstream vetoes."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_confirmation import SCHEMA
from .orchard_preclose_contact_live import POLICIES, load_fit, rank, weights
from .orchard_preclose_contact_summary import LABELS
from .stem_transport_data import rgbd


STAGES = {
    "pending": ("Not executed", "#e6e8eb", "--"),
    "before_trace": ("Before harvest trace", "#94a2ad", "T"),
    "ingress": ("Ingress / no qualified rest", "#537084", "I"),
    "before_rank": ("Rest passed / before ranking", "#6d5c96", "P"),
    "rank_abstention": ("Ranking abstention", "#a78325", "A"),
    "ranked": ("Selected / no close issued", "#d69f50", "R"),
    "closed": ("Closed / no confirmed contact", "#b45f51", "C"),
    "contact": ("Bilateral / no loaded exit", "#469786", "B"),
    "loaded": ("Same fruit after loaded exit", "#135f53", "L"),
}


def join(roster, audit):
    if roster["schema"] != SCHEMA or audit["schema"] != SCHEMA or tuple(roster["methods"]) != POLICIES:
        raise ValueError("Use the original three-policy roster and its independently verified audit")
    cases, seen = {r["id"]: r for r in roster["cases"]}, {}
    for attempted, source in ((False, audit["pending"]), (True, audit["rows"])):
        for row in source:
            case = cases.get(row["id"])
            if not case or row["id"] in seen or any(row.get(k) != v for k, v in case.items()):
                raise ValueError("Duplicate, unknown or reassigned park or policy in the audit")
            seen[row["id"]] = row if attempted else None
    if set(seen) != set(cases) or len(cases) != len(roster["cases"]) or audit["parks"] != roster["parks"]:
        raise ValueError("All planned attempts and unadmitted parks must remain in the ledger")
    pairs = defaultdict(dict)
    for case in roster["cases"]:
        park = roster["parks"][case["park_id"]]
        policy, group = case["policy"], pairs[case["park_id"]]
        if (policy in group or park["admission"] != "scheduled" or
                any(case[k] != park[k] for k in ("tree", "layout", "site"))):
            raise ValueError("A park must retain one run per method for the original target")
        group[policy] = seen[case["id"]]
    if (set(pairs) != {p for p, r in roster["parks"].items() if r["admission"] == "scheduled"} or
            any(set(g) != set(POLICIES) for g in pairs.values())):
        raise ValueError("Incomplete method assignment, distinct from an unexecuted run")
    return pairs


def observation(row):
    if row is None:
        return dict(stage="pending", attempted=False, full=None, contact=None)
    motion, decision = row.get("mobility") or {}, row.get("decision")
    rest = ((motion.get("rest") or {}).get("evidence") or {}).get("passed")
    choice = None if decision is None else decision["choice"]
    trim = None if choice is None else decision["candidates"][choice]["trim_m"] * 1000.
    ramp, contact, full = bool(row.get("native_ramp")), row["contact"], row["full"]
    if (contact is not None and not ramp or ramp and choice is None or full and
            not (contact is True and row["loaded"] and motion.get("complete") and motion.get("mobile_with_cargo"))):
        raise ValueError("Whole-task success must retain the selected action, native contact and payload evidence")
    if full or contact is True or ramp:
        phase = "loaded" if full else "contact" if contact is True else "closed"
    elif decision is not None:
        phase = "rank_abstention" if choice is None else "ranked"
    elif row["stage"] == "before_harvest_trace":
        phase = "before_trace"
    elif rest is True or row["decision_stage"] in ("arm_chain_or_pregrasp", "native_advance_or_early_observation"):
        phase = "before_rank"
    else:
        phase = "ingress"
    return dict(stage=phase, attempted=True, full=full, contact=contact, close_issued=ramp,
                reach_rank=decision is not None, choice=choice, trim_mm=trim, reached_arrival=bool(
                    motion.get("mobile_to_pickup")), rest=rest, error=row["error"],
                loaded_travel_m=motion["mobile_with_cargo"]["travel_m"] if full else None, run=row["run"])


def count(values):
    return dict(scheduled=len(values), attempted=sum(v["attempted"] for v in values),
                stage=dict(Counter(v["stage"] for v in values)),
                arrived=sum(bool(v.get("reached_arrival")) for v in values),
                passed_rest=sum(v.get("rest") is True for v in values),
                reached_rank=sum(bool(v.get("reach_rank")) for v in values),
                dispatched=sum(v.get("choice") is not None for v in values),
                issued_close=sum(bool(v.get("close_issued")) for v in values),
                verified_bilateral=sum(v["contact"] is True for v in values),
                verified_contact_miss=sum(v["contact"] is False for v in values),
                full=sum(v["full"] is True for v in values))


def aggregate(parks, pairs):
    outcomes = {p: {m: observation(r) for m, r in rows.items()} for p, rows in pairs.items()}
    completed = [p for p, rows in outcomes.items() if all(r["attempted"] for r in rows.values())]
    trees = defaultdict(list)
    for p in completed:
        trees[parks[p]["tree"]].append(p)
    tree_rows = [dict(tree=tree, layout=parks[ps[0]]["layout"], parks=ps, full_rate={
        m: mean(outcomes[p][m]["full"] for p in ps) for m in POLICIES}) for tree, ps in sorted(trees.items())]
    contrasts = {}
    treatment = POLICIES[0]
    for control in POLICIES[1:]:
        differences = [t["full_rate"][treatment] - t["full_rate"][control] for t in tree_rows]
        loo = [mean(differences[:i] + differences[i+1:]) for i in range(len(differences))] if len(differences) > 1 else []
        contrasts[control] = dict(park_counts=Counter(
            str(int(outcomes[p][treatment]["full"]) - int(outcomes[p][control]["full"])) for p in completed),
            mean_paired_tree_difference=mean(differences) if differences else None,
            leave_one_tree_out_range=[min(loo), max(loo)] if loo else None)
    layouts = {}
    for layout in sorted({r["layout"] for r in parks.values()}):
        p = {k: r for k, r in parks.items() if r["layout"] == layout}
        eligible = [k for k in outcomes if k in p]
        layouts[layout] = dict(nominated_parks=len(p), nominated_trees=len({r["tree"] for r in p.values()}),
            admission=Counter(r["admission"] for r in p.values()),
            scheduled_trees=len({p[k]["tree"] for k in eligible}),
            by_method={m: count([outcomes[k][m] for k in eligible]) for m in POLICIES})
    return dict(layouts=layouts, full_blocks=len(completed), matched_trees=tree_rows, outcomes=outcomes,
                by_method={m: count([r[m] for r in outcomes.values()]) for m in POLICIES}, contrasts=contrasts)


def same_observation(roster_path, audit):
    """Use the same two pre-action frames, never the subsequent contact packet."""
    import torch

    torch.set_num_threads(2)
    result = {}
    for row in audit["rows"]:
        decision = row.get("decision")
        if decision is None:
            continue
        case = roster_path.parent / row["id"]
        p = read(case / "protocol.json")
        fitted = weights(p)
        optic = load_fit(Path(read(Path(p["stationary"]))["calibration"]))
        frames = [rgbd(Path(f)) for f in decision["frames"]]
        if (len(frames) != 2 or max(f["stamp"] for f in frames) >= decision["decision_stamp_ns"] or
                any(str(f["path"]) not in audit["inputs"] for f in frames)):
            raise ValueError("Only pre-action frames from the native audit are eligible")
        choices = {}
        for method in POLICIES:
            candidates, index = rank(p | dict(policy=method), frames, decision["nominal"], decision["base"], optic, fitted)
            if method == row["policy"] and (index != decision["choice"] or candidates != decision["candidates"]):
                raise ValueError("Could not reproduce the recorded online decision")
            choices[method] = dict(index=index, trim_mm=None if index is None else candidates[index]["trim_m"] * 1000.,
                                   scores=[c.get("score") for c in candidates])
        result[row["id"]] = dict(park=row["park_id"], tree=row["tree"], executed=row["policy"],
                                 frames=decision["frames"], choices=choices)
    return result


def draw(path, report, parks):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    order = sorted(report["outcomes"], key=lambda k: (parks[k]["layout"], k))
    fig, ax = plt.subplots(figsize=(10.3, max(4., len(order)*.30 + 2.4)))
    fig.subplots_adjust(left=.27, right=.97, top=.86, bottom=.17)
    used = set()
    for i, park in enumerate(order):
        for j, method in enumerate(POLICIES):
            phase = report["outcomes"][park][method]["stage"]
            used.add(phase)
            _, fill, code = STAGES[phase]
            ax.add_patch(Rectangle((j-.46, i-.43), .92, .86, facecolor=fill, edgecolor="none"))
            ax.text(j, i, code, ha="center", va="center", weight="medium",
                    color="#142128" if phase in ("pending", "before_trace", "ranked") else "white")
        if i and parks[order[i-1]]["layout"] != parks[park]["layout"]:
            ax.axhline(i-.5, color="#495862", linewidth=.9)
    ax.set(xlim=(-.5, 2.5), ylim=(len(order)-.5, -.5))
    ax.set_xticks(range(len(POLICIES)), LABELS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [f"{k}   {'CL' if parks[k]['layout'] == 'central_leader' else 'OV'}" for k in order])
    ax.tick_params(length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [Patch(facecolor=color, label=f"{code}  {label}") for k, (label, color, code) in STAGES.items() if k in used]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .018), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Prospective apple harvest: last verified stage", fontsize=16, fontweight="semibold", y=.982)
    fig.text(.5, .937, f"{report['full_blocks']}/{len(order)} parks with all three runs recorded | CL: central leader; OV: open V",
             ha="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def report(roster_path, audit_path, output, allow_partial=False):
    roster, audit = read(roster_path), read(audit_path)
    pairs = join(roster, audit)
    if audit["pending"] and not allow_partial:
        raise ValueError("The campaign is incomplete; use --allow-partial for a prefix report")
    roster_key = str(roster_path)
    expected = fingerprints([roster_path, audit_path, Path(__file__)])
    if audit["inputs"].get(roster_key) != expected[roster_key] or any(
            audit["inputs"].get(k) != v for k, v in roster["inputs"].items()):
        raise ValueError("Audit inputs must preserve the entire locked protocol")
    require_hashes(audit["inputs"] | expected)
    summary = aggregate(roster["parks"], pairs)
    replays = same_observation(roster_path, audit)
    recovered = {}
    for row in audit["rows"]:
        receipt = roster_path.parent / row["id"] / "exit.json"
        if str(receipt) not in audit["inputs"]:
            raise ValueError("Every observed trial requires a signed native exit or recovery receipt")
        provenance = read(receipt)
        recovery = provenance.get("recovery")
        summary["outcomes"][row["park_id"]][row["policy"]].update(exit_code=provenance["code"],
            receipt_source="coordinator_recovery" if recovery else "native_worker_exit")
        if recovery:
            recovered[row["id"]] = recovery
    summary.update(schema="orchard-paired-description-v94", inputs=audit["inputs"] | expected,
        same_observation=replays, rank_input_count=len(replays),
        recovered_receipts=recovered, errors=Counter(row["error"] for row in audit["rows"] if row["error"]),
        input_disagreements=sum(len({p["index"] for p in r["choices"].values()}) > 1 for r in replays.values()),
        scope="Original protocol only. Reissues are not substituted. Paired differences average parks within each "
              "tree; leave-one-tree-out ranges are sensitivity summaries, not confidence intervals. Native results "
              "belong to independently reset simulations. Same-input replays show choices only, not physical "
              "outcomes for unexecuted options. The two generated layouts are not independent orchard sites.")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "summary.json", summary)
    columns = ("park", "tree", "layout", "site", "admission", "policy", "attempted", "exit_code", "receipt_source", "stage", "full", "contact",
               "reached_arrival", "rest", "reach_rank", "choice", "trim_mm", "close_issued", "loaded_travel_m", "error", "run")
    with (output / "park_ledger.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for park, record in roster["parks"].items():
            meta = {k: record[k] for k in ("tree", "layout", "site", "admission")}
            rows = summary["outcomes"].get(park, {"": dict(stage="not_admitted", attempted=False)})
            for method, row in rows.items():
                writer.writerow(dict(park=park, policy=method) | meta | row)
    draw(output / "stage_matrix.png", summary, roster["parks"])
    print(json.dumps({k: summary[k] for k in ("full_blocks", "by_method", "contrasts", "rank_input_count",
                                            "input_disagreements")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "audit", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args()
    report(a.roster, a.audit, a.output, a.allow_partial)
