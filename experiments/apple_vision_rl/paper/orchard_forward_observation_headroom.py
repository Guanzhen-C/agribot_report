"""Measure short-to-long observation opportunity and cost without fitting a policy."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from . import orchard_confirm_selective_contacts as scored
from .approach_capture import fingerprints
from .joint_stations import read, save


SCHEMA = "observed-forward-contact-information-headroom"


def pairs(predictions, measured):
    key = lambda r: (r["station"], r["index"])
    recorded = {key(r): r for r in measured}
    if (len(recorded) != len(measured) or len(predictions) != len(recorded) or
            set(recorded) != {key(r) for r in predictions}):
        raise ValueError("All measured closure assignments, including sensor vetoes, must remain in the analysis")
    for result in predictions:
        raw = recorded[key(result)]
        if raw["tree"] != result["tree"] or raw["status"] != result["status"] or raw.get("contact") != result.get("contact"):
            raise ValueError("Observation analysis cannot substitute a different contact")
        row = {k: result[k] for k in ("station", "index", "tree", "status")}
        p = result["scores"][scored.geometry.UNBIASED]
        if p is None:
            yield row | dict(scored=False)
            continue
        a, b, terminal = raw["camera"]
        short = raw["short_view"]
        if not a["stamp"] < short["stamp"] < b["stamp"] < terminal["stamp"]:
            raise ValueError("An observation is not in the registered pre-close order")
        y = result["contact"]
        good = [(v >= .5) == y for v in p]
        yield row | dict(scored=True, contact=y, p_short=p[0], p_long=p[1], short_correct=good[0], long_correct=good[1],
                         elapsed_sim_s=(b["stamp"]-short["stamp"])*1e-9,
                         tool_translation_m=math.dist(b["tcp"][:3], short["tcp"][:3]),
                         short_m=raw["measured_baselines_m"]["short"], long_m=raw["measured_baselines_m"]["long"],
                         shared_plan_recorded_before_short=raw["planned_stamp_ns"] < short["stamp"])


def summarise(rows):
    valid = [r for r in rows if r["scored"]]
    flips = Counter((r["short_correct"], r["long_correct"]) for r in valid)
    times = [r["elapsed_sim_s"] for r in valid]
    error = defaultdict(list)
    for r in valid:
        error[r["tree"]].append(((r["p_short"]-r["contact"])**2, (r["p_long"]-r["contact"])**2))
    by_tree = {str(tree): list(map(mean, zip(*values, strict=True))) for tree, values in sorted(error.items())}
    macro = list(map(mean, zip(*by_tree.values(), strict=True))) if by_tree else [None, None]
    return dict(assigned=len(rows), paired=len(valid), corrected=flips[False, True], degraded=flips[True, False],
                both_correct=flips[True, True], both_wrong=flips[False, False], brier_short=macro[0], brier_long=macro[1],
                short_long_brier_by_tree=by_tree, extra_sim_s=[min(times), median(times), max(times)] if times else None)


def run(root, output):
    estimates, witnessed = (root / f for f in ("verified_scores.json", "verified_baselines.json"))
    scores, actual = map(read, (estimates, witnessed))
    signature = fingerprints([witnessed])
    if (scores["schema"] != scored.SCHEMA or actual["schema"] != scored.confirmation.SCHEMA or
            any(scores["inputs"].get(k) != v for k, v in signature.items())):
        raise ValueError("Analyze only the exact original holdout evidence")
    rows = list(pairs(scores["rows"], actual["rows"]))
    stats = summarise(rows)
    save(output, dict(schema=SCHEMA, inputs=signature | fingerprints([estimates, Path(__file__)]), rows=rows,
         statistics=stats, scope="Descriptive observed information gain at the same planned action. "
         "A saved shared plan may postdate the short frame; this is not a live short-only run, equal-pose repeat, "
         "trained view policy or task-time saving. Times are simulated exposure-to-exposure differences."))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        p.add_argument("--" + k, required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    run(a.root, a.output)
