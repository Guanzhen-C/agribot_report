"""Separate VLA phase confusion from genuine mechanical contact failures."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from task_vla_wire import Action, ALLOWED

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "frozen-vla-clear-phase-admission-diagnostic"
PHASE = "clear"
EXPECTED_ACTION, = ALLOWED[PHASE]


def classify(events):
    retreat = None
    for e in events:
        if e["event"] == "task_action_executed" and e["guard_state_after"] == PHASE:
            if e["action"] != "RETREAT":
                raise ValueError("The clear phase was not reached through the original RETREAT")
            retreat = e
        elif e["event"] == "task_policy_step" and e["guard_state"] == PHASE:
            if retreat is None or e["step"] != retreat["step"]+1 or e["model"] != retreat["model"]:
                raise ValueError("Do not score an unrelated phase or fruit")
            if len(e["scores"]) != len(Action) or not all(map(math.isfinite, e["scores"])):
                raise ValueError("All actions must be scored on the same original image")
            ranked = sorted(Action, key=lambda k: e["scores"][k], reverse=True)
            if (ranked[0].name != e["action"] or
                    not math.isclose(e["scores"][ranked[0]]-e["scores"][ranked[1]], e["margin"], abs_tol=2e-6)):
                raise ValueError("The original top action or confidence did not reproduce")
            return dict(step=e["step"], action=e["action"], confidence=e["accepted"],
                        stage_legal=ranked[0] is EXPECTED_ACTION, expected_rank=1+ranked.index(EXPECTED_ACTION),
                        margin=e["margin"], desired_score=e["scores"][EXPECTED_ACTION],
                        selected_score=e["scores"][ranked[0]], wrist_ns=e["wrist_stamp_ns"],
                        model_input=e["model_input"], adapter=e["active_adapter_sha256"])
    return None


def diagnose(sources, fit, out):
    plan_file, old_eval = fit / "plan.json", fit / "fresh_parking/evaluation.json"
    plan, previous = read(plan_file), read(old_eval)
    old = [r for r in previous["live_frames"] if r["phase"] == PHASE]
    if plan["schema"] != "verified-grip-data-ablation-v1" or not old:
        raise ValueError("The original training and held-in diagnostics must be identified")
    signed = fingerprints([plan_file, old_eval, Path(__file__)])
    rows = []
    for source in sources:
        raw = read(source)
        if raw["pending"]:
            raise ValueError("A result denominator must retain all terminal and unsuccessful assignments")
        signed |= fingerprints([source])
        for attempt in raw["rows"]:
            trial = Path(attempt["run"])
            harvest = trial / "harvest.json"
            row = dict(case=attempt["id"], source=str(source), physical_contact=attempt["contact"],
                       loaded_exit=attempt["full"], error=attempt["error"], clear=None)
            if harvest.is_file():
                signature = fingerprints([harvest])
                if any(raw["inputs"].get(k) != v for k, v in signature.items()):
                    raise ValueError("The harvest events differ from the already verified native run")
                signed |= signature
                after = classify(read(harvest)["events"])
                row["clear"] = after
                if after:
                    if after["adapter"] != previous["sha256"]:
                        raise ValueError("Do not pool action acceptance across model versions")
                    target = trial / after["model_input"]
                    signed |= fingerprints([target])
                    after["path"] = str(target)
            rows.append(row)
    counts = Counter("never_proposed" if r["clear"] is None else
                     "below_margin" if not r["clear"]["confidence"] else
                     "legal" if r["clear"]["stage_legal"] else "wrong_phase" for r in rows)
    require_hashes(signed)
    save(out, dict(schema=SCHEMA, inputs=signed, rows=rows, counts=counts, adapter_sha256=previous["sha256"],
         fitted=dict(steps=plan["steps"], old_sources=len(plan["old_train"]), fresh_sources=len(plan["train"]),
                     recorded_clear_total=len(old), recorded_clear_correct=sum(r["passed"] for r in old)),
         scope="Published local native diagnostic runs, not a new sample from the orchard population. "
               "The model can clear its confidence cutoff while the independent stage rule rejects it. "
               "These observations do not identify which training intervention would resolve it."))
    print(json.dumps(dict(counts=counts, previous_clear_count=len(old), steps=plan["steps"],
                        wrong=[r["case"] for r in rows if r["clear"] and r["clear"]["confidence"] and
                               not r["clear"]["stage_legal"]])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=lambda x: Path(x).resolve(), action="append", required=True)
    for k in ("fit", "output"):
        p.add_argument("--" + k, type=lambda x: Path(x).resolve(), required=True)
    a = p.parse_args()
    diagnose(a.source, a.fit, a.output)
