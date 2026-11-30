"""Compare contact risk on identical observed closures, with trees as the unit."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import SCHEMA


def paired(analytic, learned):
    left = {q["key"]:q for q in analytic["records"]}
    right = {q["key"]:q for q in learned["records"]}
    if set(left) != set(right):
        raise ValueError("Compare predictions on the same closed probes")
    cases = []
    for key, a in left.items():
        b = right[key]
        if any(a[k] != b[k] for k in ("bilateral", "measured_mm", "tree")):
            raise ValueError("An endpoint or held-out tree changed")
        if not a["prediction"] or not b["prediction"]:
            continue
        actual = float(a["bilateral"])
        y = a["measured_mm"]
        z1, z2 = a["prediction"], b["prediction"]
        cases.append(dict(key=key, tree=a["tree"], bilateral=a["bilateral"],
                          absolute_difference_mm=abs(z2["center_mm"]-y)-abs(z1["center_mm"]-y),
                          brier_difference=(z2["p"]-actual)**2-(z1["p"]-actual)**2))
    trees = {}
    for tree in sorted({s["tree"] for s in cases}):
        got = [s for s in cases if s["tree"] == tree]
        trees[tree] = dict(samples=len(got), bilateral=sum(s["bilateral"] for s in got),
                           **{k:float(np.mean([s[k] for s in got])) for k in (
                               "absolute_difference_mm", "brier_difference")})
    n = len(trees)
    summary = {}
    for key in ("absolute_difference_mm", "brier_difference"):
        grouped = np.array([s[key] for s in trees.values()])
        interval = None
        if n >= 3:
            indices = np.random.default_rng(2184).integers(0, n, (10_000, n))
            interval = np.quantile(grouped[indices].mean(axis=1), [.025, .975]).tolist()
        summary[key] = dict(tree_mean=float(grouped.mean()) if n else None,
                            descriptive_tree_bootstrap_interval=interval)
    return dict(common=len(cases), analytic_only=analytic["supported"]-len(cases),
                learned_only=learned["supported"]-len(cases), trees=trees, delta=summary, cases=cases)


def replay(audit, scores, output):
    measured, fitted = map(read, (audit, scores))
    if fitted["schema"] != SCHEMA or fitted["inputs"][str(audit)] != fingerprints([audit])[str(audit)]:
        raise ValueError("A score must come from that exact independent contact audit")
    inputs = measured["inputs"] | fitted["inputs"] | fingerprints([audit, scores, Path(__file__)])
    require_hashes(inputs)
    results = fitted["results"]
    comparisons = []
    for name in ("single_view", "transported_views"):
        for estimate in results[name]:
            for base in ("late_surface", "paired_surface", "cylinder_guard"):
                contrasts = paired(results[base]["test"], estimate["test"])
                comparisons.append(dict(model=name, baseline=base, seed=estimate["seed"], **contrasts))
    endpoints = {}
    for fold in measured["groups"]:
        planned = [r for r in measured["rows"] if r["fold"] == fold]
        observed = [r for r in planned if r["status"] == "usable"]
        counts = Counter((r["label"], abs(r["measured_mm"]) <= r["physical_capture_limit_mm"]) for r in observed)
        endpoints[fold] = dict(planned=len(planned), observed=len(observed), trees=sorted({r["tree"] for r in observed}),
                               contact_vs_ideal=[dict(label=k[0], inside=k[1], trials=v) for k, v in sorted(counts.items())])
    save(output, dict(inputs=inputs, endpoints=endpoints, paired_differences=comparisons,
                      scope="Same physical labels and common method support on each contrast. No inference about "
                            "unobserved stations or live learned action. Bootstrap uses only the measured trees."))
    print(json.dumps(dict(endpoints=endpoints, models=len(comparisons))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "scores", "output"):
        p.add_argument("--"+name, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    replay(a.audit, a.scores, a.output)
