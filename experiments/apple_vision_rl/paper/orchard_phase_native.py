"""Register and run same-route, same-fruit phase recovery in the private mobile simulator."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_clearance_policy_pair import SCHEDULE, SCHEMA as RANK_SCHEMA
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_phase_gate import ROLES, enabled, timing_reserve, trigger


SCHEMA = "native-prefit-phase-consistency-v1"
SEED = 2026112144
VARIANT = "scores_rgbd"


def freeze(source, scores, weights, root):
    protocol = source/"protocol.json"
    report = source/"audited/verified.json"
    old, audit, bank, fit = map(read, (protocol, report, scores, weights))
    if old["schema"] != RANK_SCHEMA or str(scores) not in fit["inputs"]:
        raise ValueError("Use the registered original rank comparison and untouched view fit")
    scripts = ("orchard_phase_gate.py", "orchard_pregrasp_value.py")
    signed = old["inputs"] | audit["inputs"] | bank["inputs"] | fit["inputs"] | fingerprints([
        protocol, report, scores, weights, Path(__file__), *(Path(__file__).with_name(n) for n in scripts)])
    chosen = []
    for row in audit["rows"]:
        if row["method"] != "learned" or not row["stages"]["target"] or row["stages"]["planned"]:
            continue
        run = Path(row["run"])
        receipt = run/"harvest.json"
        original = next((q for q in read(receipt)["events"] if
                         q["event"] == "task_policy_step" and q["guard_state"] == "pregrasp"), None)
        if original is None:
            continue
        reason = trigger(original["action"], original["margin"])
        if reason is None:
            continue
        template, = [q for q in old["runs"] if q["tree"] == row["tree"] and q["method"] == row["method"]]
        branch = Path(template["branch"])
        key = Path(f"tree_{row['tree']:03d}")/"learned"
        files = (branch/"comparison.json", branch/key/"cohort.json", branch/key/"trial.json")
        c, h, t = map(read, files)
        signed |= template["inputs"] | c["inputs"] | t["inputs"] | fingerprints([
            *files, receipt, run/original["model_input"]])
        chosen.append((row, reason, original, key, c, h, t))
    if not chosen:
        raise ValueError("No previous native pregrasp evidence to test")
    require_hashes(signed)
    root.mkdir(exist_ok=False, parents=True)
    costs = timing_reserve(bank)
    scope = ("Same-route post-diagnostic mobile trial on previously driven trees. No phase-inconsistent "
             "proposal may directly authorize motion. Only the reobservation strategy changes.")
    jobs = []
    for row, reason, original, key, c, h, t in chosen:
        tree = row["tree"]
        roles = sorted(ROLES, key=lambda role: digest(SEED, tree, role))
        for role in roles:
            branch = root/f"tree_{tree:05d}"/role/"fresh_front"
            work = branch/key
            work.mkdir(parents=True)
            conf, cohort, trial = branch/"comparison.json", work/"cohort.json", work/"trial.json"
            save(conf, c | dict(inputs=signed, scope=scope, phase_schema=SCHEMA, phase_role=role,
                               phase_overhead=costs, phase_fit=str(weights)))
            save(cohort, h)
            save(trial, t | dict(inputs=signed | fingerprints([conf, cohort])))
            jobs.append({k: row[k] for k in ("tree", "site", "park", "layout")} |
                        dict(role=role, branch=str(branch), independent=False, previous_reason=reason,
                             previous_margin=original["margin"], inputs=fingerprints([conf, cohort, trial])))
    save(root/"protocol.json", dict(schema=SCHEMA, scope=scope, inputs=signed, runs=jobs,
                                   scores=str(scores), fit=str(weights), oversight_s=costs, seed=SEED))
    print(json.dumps(dict(runs=[(j["tree"], j["role"], j["previous_reason"]) for j in jobs],
                          development_observation_overhead_s=costs)), flush=True)


def run(branch, output):
    from .orchard_pregrasp_value import ViewValue
    from .orchard_wrist_reacquisition import run as trial

    c = read(branch/"comparison.json")
    require_hashes(c["inputs"])
    if ((os.getenv("ROS_DOMAIN_ID"), os.getenv("ROS_LOCALHOST_ONLY")) != ("96", "1") or
            (c["phase_schema"], c["factor_role"], c["ranking_method"]) != (SCHEMA, SCHEDULE, "learned") or
            c["phase_role"] not in ROLES):
        raise RuntimeError("Run only the registered simulation comparison with a shared geometric envelope")
    value = ViewValue(c["phase_fit"], VARIANT) if c["phase_role"] == "learned" else None
    with enabled(c["phase_role"], c["phase_overhead"], value):
        trial(branch, output)


def batch(root):
    p = read(root/"protocol.json")
    require_hashes(p["inputs"])
    if p["schema"] != SCHEMA:
        raise ValueError("Wrong phase recovery protocol")
    for j in p["runs"]:
        require_hashes(j["inputs"])
        branch = Path(j["branch"])
        tag = f"tree_{j['tree']:03d}"
        parent = branch/tag/"learned"/"runs"
        parent.mkdir(exist_ok=True)
        out = parent/f"{tag}_{WRIST_MODE}"
        receipt = out.with_suffix(".exit.json")
        if receipt.exists():
            continue
        print(json.dumps(dict(tree=j["tree"], role=j["role"], stage="start")), flush=True)
        args = [sys.executable, "-m", __spec__.name, "run", "--root", str(branch), "--output", str(out)]
        with out.with_suffix(".log").open("x", buffering=1) as log:
            rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        save(receipt, dict(argv=args, tree=j["tree"], mode=WRIST_MODE, code=rc))
        print(json.dumps(dict(tree=j["tree"], role=j["role"], exit=rc)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "batch", "run"))
    for key in ("root", "source", "scores", "weights", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=key == "root")
    a = p.parse_args()
    if a.action == "freeze" and all((a.source, a.scores, a.weights)):
        freeze(a.source, a.scores, a.weights, a.root)
    elif a.action == "batch":
        batch(a.root)
    elif a.action == "run" and a.output:
        run(a.root, a.output)
    else:
        p.error("Supply the original mobile comparison and fitted wrist view model, or the run output")
