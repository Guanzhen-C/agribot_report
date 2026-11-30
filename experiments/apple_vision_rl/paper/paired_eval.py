"""Compare frozen action experts in the same held-out orchard parking schedule."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil

from .catalog import file_hash, near_pose
from .collect import execute_trial, park_xy_yaw, read, save, simulation_slot
from .paired_collect import load_protocol


def observed_training_parks(cohort, train_paths):
    parks, unknown = defaultdict(list), []
    for path in train_paths:
        demo = Path(path).resolve()
        log = demo.parents[1] / "harvest.json"
        events = read(log)["events"] if log.is_file() else []
        fruit = next((e.get("site") for e in events if e["event"] in ("paper_target_preselected", "vla_target_selected")), None)
        base = next((e["base_in_world"] for e in events if e["event"] == "paper_parking_observed"), None)
        if fruit and base:
            parks[fruit].append(dict(base=park_xy_yaw(base), source=str(log)))
        else:
            if demo.is_relative_to(cohort / "episodes"):
                raise ValueError(f"A measured training capture lost its raw parking record: {demo}")
            unknown.append(str(demo))
    return parks, unknown


def evaluation_jobs(protocol):
    # Sweep one held-out offset over every fruit before trying the next offset.
    return sorted((job for job in protocol["jobs"] if job["split"] == "test_unseen_pose"), key=lambda job: job["index"])


def freeze(args):
    protocol, _ = load_protocol(args.cohort)
    variants, context = {}, None
    for name, path in (("no_consistency", args.control), ("park_consistency", args.candidate)):
        path = path.resolve()
        fit = read(path / "adaptation.json")
        if fit["park_cohort"] != str(args.cohort.resolve()) or not fit["selected_research_checkpoint"]:
            raise ValueError("Use a frozen candidate from this parked-pose training cohort")
        identity = {key: fit[key] for key in ("base_revision", "view_schema", "train", "holdout", "task_init",
                                              "wrist_init", "parking_comparisons", "primary_validation",
                                              "optimization", "inputs_sha256")}
        identity["steps"] = fit["history"][-1]["step"]
        if identity["steps"] != fit["optimization"]["steps"]:
            raise ValueError("One of the candidate fits has not completed the training budget")
        if context is not None and identity != context:
            raise ValueError("The controls use different samples, training steps or initialization")
        context = identity
        weight = fit["park_consistency"]
        if (name == "no_consistency" and weight != 0.) or (name == "park_consistency" and not .0 < weight <= 1.):
            raise ValueError("The expected ablation is the parking consistency weight, zero vs positive")
        weights = path / "candidate_task.safetensors"
        variants[name] = dict(path=str(weights), sha256=file_hash(weights), weight=weight,
                              adaptation_sha256=file_hash(path / "adaptation.json"))
    known, unknown = observed_training_parks(args.cohort.resolve(), context["train"])
    jobs = evaluation_jobs(protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "online_protocol.json", dict(schema="paired-smolvla-live-v1", cohort=str(args.cohort.resolve()),
        parking_protocol_sha256=file_hash(args.cohort / "paired_protocol.json"), variants=variants,
        context=context, observed_training_parks=known, prior_demos_without_measured_parking=unknown, jobs=jobs))
    print(json.dumps(dict(stations=len(jobs), variants=list(variants), train_park_sites=len(known))), flush=True)


def describe(result, job, known):
    path = Path(result["episode"]) / "harvest.json"
    if not path.is_file():
        return dict(actual_parking_novel=None, evidence=None, failure_stage="startup")
    harvest = read(path)
    events = harvest["events"]
    observed = next((e["base_in_world"] for e in events if e["event"] == "paper_parking_observed"), None)
    history = [e for e in events if e["event"] == "task_policy_step"]
    checks = [e for e in events if e["event"] == "chain_candidate_verified"]
    executed = [e["action"] for e in events if e["event"] == "task_action_executed"]
    previous = known.get(job["site"], [])
    novelty = (not any(near_pose(park_xy_yaw(observed), p["base"]) for p in previous) if observed and previous else None)
    distances = [dict(delta_m=math.dist(observed[:2], p["base"][:2]),
                      delta_rad=abs(math.remainder(park_xy_yaw(observed)[2]-p["base"][2], math.tau)))
                 for p in previous] if observed else []
    peak = next((e["action"] for e in reversed(history) if not e["accepted"]), None)
    return dict(actual_parking_novel=novelty, train_pose_comparisons=distances,
                measured_base=observed, evidence=str(path), commands_executed=executed,
                checks=len(checks), any_planned=any(c["labels"] == [1, 1, 1, 1] for c in checks),
                policy_ms=[e["latency_ms"] for e in history if "latency_ms" in e],
                failure_stage=None if result["status"] == "accepted" else peak or (history[-1]["action"] if history else "startup"))


def write_summary(root, spec):
    by_method = {name: {} for name in spec["variants"]}
    for job in spec["jobs"]:
        for name, trial_map in by_method.items():
            file = root / "records" / f"{job['id']}_{name}.json"
            if file.is_file():
                observed = read(file)
                if observed["job"] != job or observed["method"] != name:
                    raise ValueError(f"Mismatched evidence for {file}")
                trial_map[job["id"]] = observed["result"]
    matched = set.intersection(*(set(outcomes) for outcomes in by_method.values()))
    methods = {}
    for name, outcomes in by_method.items():
        trials = [outcomes[key] for key in sorted(matched)]
        methods[name] = dict(attempts=len(outcomes), complete=sum(row["status"] == "accepted" for row in trials),
                             measured_novel=sum(row["actual_parking_novel"] is True for row in trials),
                             complete_at_measured_novel=sum(row["status"] == "accepted" and
                                                            row["actual_parking_novel"] is True for row in trials),
                             full_chain_plan=sum(bool(row.get("any_planned")) for row in trials),
                             failures=dict(Counter(row["failure_stage"] for row in trials if row["status"] != "accepted")))
    both = Counter()
    for key in matched:
        passed = tuple(name for name in by_method if by_method[name][key]["status"] == "accepted")
        both["+".join(passed) if passed else "neither"] += 1
    save(root / "summary.json", dict(stations_scheduled=len(spec["jobs"]), matched_stations=len(matched),
         outcome_agreement=dict(sorted(both.items())), methods=methods,
         note="Counts use only stations executed by both frozen policies; startup and planner failures stay in the denominator."))


def run(args):
    root = args.output.resolve()
    spec = read(root / "online_protocol.json")
    cohort = Path(spec["cohort"])
    protocol, catalog = load_protocol(cohort)
    if (spec["schema"] != "paired-smolvla-live-v1" or file_hash(cohort / "paired_protocol.json") != spec["parking_protocol_sha256"] or
            spec["jobs"] != evaluation_jobs(protocol)):
        raise ValueError("The held-out schedule changed after freezing the model comparison")
    variants = spec["variants"]
    for key, variant in variants.items():
        if file_hash(Path(variant["path"])) != variant["sha256"]:
            raise ValueError(f"Frozen adapter changed: {key}")
    results = root / "records"
    results.mkdir(exist_ok=True)
    by_site = {row["site"]: row for row in catalog["sites"]}
    jobs = [(i, job) for i, job in enumerate(spec["jobs"]) if not all((results / f"{job['id']}_{v}.json").exists() for v in variants)]
    with simulation_slot():
        for index, job in jobs[:args.limit]:
            methods = list(variants)
            if index % 2:
                methods.reverse()
            for method in methods:
                evidence = results / f"{job['id']}_{method}.json"
                if evidence.exists():
                    continue
                if shutil.disk_usage(root).free < 2*(1 << 30):
                    raise RuntimeError("Less than 2 GiB free on the experiment output volume")
                trial = execute_trial(root / method, catalog, by_site[job["site"]], job, job["index"], 0,
                    chain_weights=protocol["weights"], chain_budget=protocol["budget"], adapter=variants[method]["path"])
                trial.update(describe(trial, job, spec["observed_training_parks"]))
                save(evidence, dict(job=job, method=method, result=trial))
                write_summary(root, spec)
                print(json.dumps(dict(id=job["id"], method=method, status=trial["status"], reason=trial.get("reason"),
                                      novel=trial["actual_parking_novel"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    initial = sub.add_parser("freeze")
    initial.add_argument("--cohort", type=Path, required=True)
    initial.add_argument("--control", type=Path, required=True)
    initial.add_argument("--candidate", type=Path, required=True)
    initial.set_defaults(command=freeze)
    online = sub.add_parser("run")
    online.add_argument("--limit", type=int, help="Number of stations; each runs both frozen adapters")
    online.set_defaults(command=run)
    for mode in (initial, online):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.command(args)


if __name__ == "__main__":
    main()
