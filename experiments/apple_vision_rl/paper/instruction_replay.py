"""Ablate sensor inputs in archived pre-motion VLA instruction pairs without actuating."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, INSTRUCTIONS
from vla_wire import connect_vla
from .catalog import file_hash
from .joint_stations import read, save


def trials(batch):
    summary = read(batch / "summary.json")
    if summary["unavailable"]:
        raise ValueError("Score the complete frozen batch before the replay")
    for row in summary["members"]:
        if not row["same_observation_sha256"]:
            continue
        with np.load(batch / row["attempt_id"] / "whole_task/step_00.npz", allow_pickle=False) as measured:
            yield row["attempt_id"], np.copy(measured["views"]), np.copy(measured["state"])


def analyze(policy, views, state):
    variants = {"all_views": views, "no_images": np.zeros_like(views), "no_overview": views.copy()}
    variants["no_overview"][2] = 0
    results = {}
    for name, image in variants.items():
        payload = dict(state=state.tolist(), views=base64.b64encode(image.tobytes()).decode("ascii"))
        pair = {}
        for side, action in (("left", Action.SELECT_LEFT), ("right", Action.SELECT_RIGHT)):
            result = policy.request(dict(payload, instruction=INSTRUCTIONS[side]))
            pair[side] = result | dict(valid=result["action"] == action and result["margin"] >= policy.metadata["min_margin"])
        results[name] = pair
    return results


def run(args):
    plan = read(args.batch / "plan.json")
    adapter = Path(plan["adapter"])
    if file_hash(adapter) != plan["inputs"][str(adapter.resolve())]:
        raise ValueError("Frozen policy weights changed")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    with connect_vla(adapter, args.output / "vla.log", whole_task=True) as policy:
        for id, views, state in trials(args.batch):
            scores = analyze(policy, views, state)
            rows.append(dict(id=id, variants=scores))
    metrics = {mode: sum(all(v["valid"] for v in r["variants"][mode].values()) for r in rows)
               for mode in ("all_views", "no_images", "no_overview")}
    save(args.output / "summary.json", dict(batch=str(args.batch.resolve()), batch_sha256=file_hash(args.batch / "summary.json"),
         total=len(rows), correct_instruction_pairs=metrics, records=rows,
         scope="Open-loop input ablation. Robot state and text kept fixed; no pose estimate, binding or movement."))
    print(json.dumps(dict(total=len(rows), correct_instruction_pairs=metrics)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("batch", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
