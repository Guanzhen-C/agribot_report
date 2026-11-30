"""Replay fresh live selection inputs against the frozen stow adaptation controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from task_vla_policy import model_for
from task_vla_wire import RESEARCH_SCHEMA
from .catalog import file_hash
from .joint_stations import read, save
from .stow_invariance import PAIR_CHOICES, SCHEMA, archive_pair, scored


def run(args):
    plan_path = args.study / "plan.json"
    plan, summary = read(plan_path), read(args.study / "summary.json")
    plan_hash = file_hash(plan_path)
    if plan["schema"] != SCHEMA or plan_hash != summary["plan_sha256"]:
        raise ValueError("Use a completed, unchanged stow counterfactual training plan")
    archives = [p.resolve() for p in args.archive]
    previous = {Path(r["path"]).resolve() for r in plan["source_selection"]}
    if previous.intersection(archives) or len(set(archives)) != len(archives):
        raise ValueError("Only distinct new captures, not the stress-grid source frames")
    frames, hashes = [], {}
    for archive in archives:
        mission = archive / "mission.json"
        evidence = read(mission)
        if evidence["manifest"]["mobile_research"].get("transit_relative_selection"):
            raise ValueError(f"{archive}: input must use the normal measured-state, not the alternate fold reference")
        if not any(e["event"] == "mobile_leg_observed" and e.get("phase", "").startswith("mobile_observe_")
                   for e in evidence["events"]):
            raise ValueError(f"{archive}: missing measured observation drive")
        (image, state, commands), sources = archive_pair(archive)
        hashes.update({str(p): file_hash(p) for p in (mission, *sources)})
        for mode, values in (("native", image), ("no_images", np.zeros_like(image))):
            for command in commands:
                frames.append((values, state, command, PAIR_CHOICES[command],
                               dict(capture=str(archive), mode=mode, stow_distance_feature=float(state[-2]))))
    torch.set_num_threads(2)
    model = model_for(args.device, RESEARCH_SCHEMA)
    evaluated = {}
    for method in summary["results"]:
        adapter = Path(plan["adapter"]) if method == "reference" else args.study / method / "candidate_task.safetensors"
        digest = file_hash(adapter)
        if digest != read(args.study / method / "fit.json")["sha256"] or (
                method == "reference" and plan["inputs"][str(adapter.resolve())] != digest):
            raise ValueError(f"Changed checkpoint: {adapter}")
        model.restore(adapter)
        with torch.no_grad():
            actions = scored(model, frames)
        pairs = [{k: a[k] for k in ("capture", "mode", "stow_distance_feature")} |
                 dict(correct=a["success"] and b["success"], actions=[a, b])
                 for a, b in zip(actions[::2], actions[1::2], strict=True)]
        evaluated[method] = dict(adapter=str(adapter), sha256=digest, pairs=pairs,
                                 passed={mode: sum(p["correct"] for p in pairs if p["mode"] == mode)
                                         for mode in ("native", "no_images")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(plan_sha256=plan_hash, images=hashes, captures=len(archives), models=evaluated,
         scope="Post-fit same-input action replay. Gray/zero camera input is an ablation, not a live association or grasp."))
    print(json.dumps({k: v["passed"] for k, v in evaluated.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("study", "output"):
        parser.add_argument("--"+field, required=True, type=Path)
    parser.add_argument("--archive", required=True, action="append", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a recorded evaluation")
    run(args)


if __name__ == "__main__":
    main()
