"""Evaluate a bounded, learned phase prior on the same frozen VLA inputs offline."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from task_vla_policy import model_for
from task_vla_wire import Action, RESEARCH_SCHEMA
from vla_policy import MIN_MARGIN, verdict
from .catalog import file_hash
from .grip_temporal import LABEL, MODES, SCHEMA
from .joint_stations import read, save


CATEGORIES = tuple(map(tuple, ((Action.LEFT, Action.RIGHT, Action.ADVANCE), (Action.CLOSE,), (Action.DETACH,))))
CONFIDENCE = .90
BONUS = .70


def reweight(score, probabilities):
    check, _ = verdict(score, len(Action))
    if check not in {a for group in CATEGORIES for a in group}:
        return score, None
    choice = [int(np.argmax(vector)) for vector in probabilities]
    if not choice or len(set(choice)) != 1 or min(float(vector[k]) for vector, k in zip(probabilities, choice, strict=True)) < CONFIDENCE:
        return score, None
    prior = choice[0]
    updated = score.copy()
    updated[list(CATEGORIES[prior])] += BONUS
    return updated, prior


def score_record(scores, allowed):
    index, margin = verdict(scores, len(Action))
    return dict(action=Action(index).name, margin=margin, passed=bool(index in allowed and margin >= MIN_MARGIN),
                accepted=margin >= MIN_MARGIN, scores=scores.tolist())


def run(args):
    plan_path, temporal_eval = args.temporal / "plan.json", args.temporal / "evaluation.json"
    plan, study = read(plan_path), read(temporal_eval)
    if (plan["schema"] != SCHEMA or file_hash(plan_path) != study["plan_sha256"] or
            any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items())):
        raise ValueError("Use the unchanged temporal cue study and its raw observations")
    adapter = args.fit / "fresh_parking/candidate_task.safetensors"
    fit_results = args.fit / "summary.json"
    if read(fit_results)["models"]["fresh_parking"]["sha256"] != file_hash(adapter):
        raise ValueError("The candidate VLA no longer matches the data comparison")
    inputs = {str(p): file_hash(p) for p in (adapter, fit_results, plan_path, temporal_eval)}
    torch.set_num_threads(2)
    model = model_for(args.device, RESEARCH_SCHEMA)
    model.restore(adapter)
    outcomes = {}
    for scope in ("archived", "independent"):
        priors = {}
        for mode in MODES:
            scores = [r["metrics"][scope+"_native"]["records"] for r in study["conditions"][mode]]
            priors[mode] = {(r[0]["source"], r[0]["step"]): [v["probabilities"] for v in r]
                            for r in zip(*scores, strict=True)}
        traces = []
        for job in plan[scope]:
            for step in job["steps"]:
                key, phase = (job["run"], step["step"]), step["phase"]
                if phase not in LABEL or key not in priors["instant"]:
                    continue
                with np.load(step["input"], allow_pickle=False) as data:
                    views, state, prompt = data["views"], data["state"], str(data["instruction"].item())
                with torch.no_grad():
                    raw, = model.scores(views[None], state[None], [prompt])
                baseline = score_record(raw, step["expected"])
                responses = {"vla_only": baseline}
                for mode in MODES:
                    updated, proposed = reweight(raw, priors[mode][key])
                    responses[mode] = score_record(updated, step["expected"]) | dict(proposed_group=proposed)
                traces.append(dict(source=key[0], step=key[1], tree=job["tree"], phase=phase,
                                   input=step["input"], responses=responses))
        stats = {}
        for mode in ("vla_only", *MODES):
            counts = Counter(row["phase"] for row in traces if row["responses"][mode]["passed"])
            stats[mode] = dict(total=len(traces), accepted=sum(counts.values()), passed_by_phase=dict(counts),
                               corrected=sum(not t["responses"]["vla_only"]["passed"] and t["responses"][mode]["passed"] for t in traces),
                               regressed=sum(t["responses"]["vla_only"]["passed"] and not t["responses"][mode]["passed"] for t in traces))
        outcomes[scope] = dict(metrics=stats, traces=traces)
        print(json.dumps(dict(scope=scope, metrics=stats)), flush=True)
    save(args.output, dict(inputs=inputs, confidence=CONFIDENCE, raw_score_bonus=BONUS, outcomes=outcomes,
         scope="Exploratory same-frame action score fusion; labels are used for scoring only and no physical transition is executed."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("temporal", "fit", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Do not overwrite an existing audit")
    run(args)


if __name__ == "__main__":
    main()
