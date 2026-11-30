"""Score a frozen contact head on newly executed, independently placed probe stations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .catalog import file_hash
from .contact_learning import LABELS, MODES, matrix, metrics, observations
from .contact_protocol import OFFSETS_MM, contact_label
from .joint_stations import read, save


def freeze(args):
    fit, corpus, search = read(args.fit), read(args.corpus), read(args.search)
    if fit["status"] != "development_only":
        raise ValueError("Use the archived checkpoints and fixed thresholds")
    ids = {i for i in args.station}
    if len(ids) != len(args.station) or len(ids) != len(args.directory):
        raise ValueError("Each registered station needs its own capture directory")
    if any(search["tree"] in corpus["groups"][name] for name in ("train", "calibration")) or search["tree"] == fit["pilot_tree"]:
        raise ValueError("A transfer tree must be untouched by model fitting and threshold selection")
    jobs = []
    for index, directory in zip(args.station, args.directory, strict=True):
        match, = [r for r in search["candidates"] if r["index"] == index]
        if match["original"] or match.get("variant_plans") != 2:
            raise ValueError("Choose a new envelope-screened station without contact outcome information")
        jobs.append(dict(index=index, site=search["site"], tree=search["tree"], park=match["park"],
                         directory=str(directory.resolve())))
    files = (args.corpus, args.fit, args.search, Path(__file__))
    save(args.output, dict(jobs=jobs, fit=str(args.fit.resolve()), inputs={str(p.resolve()): file_hash(p) for p in files},
         offsets_mm=OFFSETS_MM, scope="New outcome data on a held-out tree for the contact head. Park selected in a diagnostic search."))


def predict(weight_file, rows, mode, seed):
    with np.load(weight_file, allow_pickle=False) as d, torch.no_grad():
        state = torch.from_numpy((matrix(rows, mode, seed, "features")-d["mean"])/d["sd"])
        for layer in (0, 2, 4):
            state = F.linear(state, torch.from_numpy(d[f"{layer}.weight"]), torch.from_numpy(d[f"{layer}.bias"]))
            if layer < 4:
                state = F.silu(state)
        return state.flatten().sigmoid().numpy()


def run(args):
    plan = read(args.plan)
    if any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("The acquisition roster or originally sealed evaluator changed")
    weights = read(Path(plan["fit"]))["modes"]
    cohorts, counts = [], {}
    for job in plan["jobs"]:
        root = Path(job["directory"])
        summary = root/"probe_summary.json"
        if summary.is_file():
            built = read(summary)
            if (built["site"], built["park"]) != (job["site"], job["park"]):
                raise ValueError("Unexpected simulated park or target")
            trials = built["trials"]
        else:
            trials = [read(p) for p in sorted(root.glob("probe_*/outcome.json"))]
        tally = Counter(r["label"] for r in trials)
        tally["scheduled"] = len(plan["offsets_mm"])
        tally["unmeasured"] = tally["scheduled"]-len(trials)
        station = f"station_{job['index']}"
        counts[station] = dict(trial_completed=summary.is_file(), **tally)
        for trial in trials:
            label = trial["label"]
            if label not in LABELS or trial["camera_error"]:
                continue
            files = trial["source_sha256"]
            if (any(file_hash(Path(p)) != sha for p, sha in files.items()) or trial["socket_drift_m"] > .003 or
                    trial["offset_mm"] != plan["offsets_mm"][trial["index"]] or trial["site"] != job["site"]):
                raise ValueError("The original close capture or protocol changed")
            raw = read(Path(trial["sensor_file"]))
            if contact_label(raw["contacts"], raw["command_ns"], raw["model"])["label"] != label:
                raise ValueError("The independent contact events do not match the stored result")
            with np.load(trial["wrist_file"], allow_pickle=False) as archive:
                try:
                    features, gap = observations(archive, raw["command_ns"])
                except ValueError:
                    counts[station]["late_or_invalid"] = counts[station].get("late_or_invalid", 0)+1
                    continue
            cohorts.append(dict(id=f"{station}:{trial['index']}", station=station, tree=job["tree"],
                                label=label, wanted=LABELS[label], features=features, jaw=gap))
    result = dict(plan_sha256=file_hash(args.plan), counts=counts, eligible=len(cohorts), metrics={})
    if cohorts:
        torch.set_num_threads(2)
        result["metrics"]["jaw_rule"] = metrics(cohorts, [r["jaw"] for r in cohorts], weights["jaw_rule"]["threshold"])
        for mode in MODES:
            scores = []
            for model in weights[mode]:
                file = Path(model["weights"])
                if file_hash(file) != model["weights_sha256"]:
                    raise ValueError("One of the frozen contact checkpoints changed")
                predicted = predict(file, cohorts, mode, model["seed"])
                scores.append(metrics(cohorts, predicted, model["threshold"]))
            result["metrics"][mode] = scores
            print(json.dumps(dict(mode=mode, correct=[r["authorize_positive"] for r in scores],
                                  incorrect=[r["authorize_negative"] for r in scores])), flush=True)
    save(args.output, result)
    print(json.dumps(dict(eligible=len(cohorts), counts=counts)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("freeze")
    for name in ("fit", "corpus", "search", "output"):
        register.add_argument("--"+name, type=Path, required=True)
    register.add_argument("--station", action="append", type=int, required=True)
    register.add_argument("--directory", action="append", type=Path, required=True)
    register.set_defaults(fn=freeze)
    score = commands.add_parser("score")
    score.add_argument("--plan", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.set_defaults(fn=run)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
