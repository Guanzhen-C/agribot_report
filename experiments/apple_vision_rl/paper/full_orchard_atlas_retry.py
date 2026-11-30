"""Reopen the search for fruit whose prior arm plan cannot be used on the actual route."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_grouped_parks import passing_perturbations
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_teacher_hints import arm_reports, arrival_sign, past_evidence
from .joint_stations import save


def retry_candidates(reports, visits, expected):
    blocked = defaultdict(list)
    for r in visits:
        if r["status"] in FAILURES:
            blocked[r["site"]].append(r["park"]["pose"])
    results, before, after, reasons = {}, set(), set(), Counter()
    for report in reports:
        for row in report["results"]:
            site = row["site"]
            cached = results.setdefault(site, dict(site=site, tree=row["tree"], parks=[], passing=[]))
            if cached["tree"] != row["tree"]:
                raise ValueError("Incompatible original fruit identity in arm inputs")
            cached["parks"].extend(row["parks"])
            for p in row["passing"]:
                before.add(site)
                if any(same_park(p["park"]["pose"], old) for old in blocked[site]):
                    reasons["previous_driven_failure"] += 1
                elif expected not in passing_perturbations(p):
                    reasons["no_supported_arrival_direction"] += 1
                else:
                    cached["passing"].append(p)
                    after.add(site)
    return list(results.values()), sorted(before-after), reasons


def run(output, reports, runs, calibration):
    arm, arm_inputs = arm_reports(reports)
    visits, arrivals, actual = past_evidence(runs, calibration)
    bias = arrival_sign(arrivals)
    signed = actual | arm_inputs | fingerprints([Path(__file__)])
    require_hashes(signed)
    results, reopened, reasons = retry_candidates(arm, visits, bias["perturbation"])
    save(output, dict(schema=ARM, results=results, reopened=reopened, bias=bias, discarded_plan_votes=reasons,
                      inputs=signed, scope="Subset of signed prior arm plans for atlas deferral only. "
                      "All measured and planned attempts remain recorded; none proves fruit unreachable."))
    print(json.dumps(dict(reopened=len(reopened), discarded_plan_votes=reasons, prior_sites=len(results))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    p.add_argument("--output", required=True, type=path)
    for key in ("arm", "run", "calibrate-run"):
        p.add_argument("--"+key, action="append", type=path, required=True)
    a = p.parse_args()
    run(a.output, a.arm, a.run, a.calibrate_run)
