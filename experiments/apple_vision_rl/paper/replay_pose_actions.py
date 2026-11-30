"""Compare both action experts on exactly the same inputs logged during live tests."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action
from vla_wire import connect_vla
from .catalog import file_hash
from .collect import read


def traces(root, sites):
    for path in sorted((root / "records").glob("*.json")):
        record = read(path)
        job, result = record["job"], record["result"]
        if (sites and job["site"] not in sites) or not result.get("evidence"):
            continue
        episode = Path(result["episode"]).resolve()
        harvest = read(Path(result["evidence"]))
        complete = result["status"] == "accepted" and harvest["status"] == "parked_arm_test_succeeded"
        execution = {e["step"]: e["action"] for e in harvest["events"] if e["event"] == "task_action_executed"}
        for event in harvest["events"]:
            if event["event"] != "task_policy_step" or not event.get("model_input"):
                continue
            file = (episode / event["model_input"]).resolve()
            if not file.is_relative_to(episode / "whole_task"):
                raise ValueError("Unexpected replay evidence path outside the episode")
            yield dict(file=str(file), sha256=file_hash(file), station=job["id"], trace_policy=record["method"],
                       expected=execution.get(event["step"]) if complete else None,
                       phase=event["guard_state"], step=event["step"], recorded_decision=event["action"], predictions={})


def run(args):
    protocol = read(args.evaluation / "online_protocol.json")
    if protocol["schema"] != "paired-smolvla-live-v1":
        raise ValueError("Expected a frozen live policy comparison")
    examples = list(traces(args.evaluation, args.site))
    if not examples:
        raise ValueError("Nothing to replay")
    for name, archive in protocol["variants"].items():
        weights = Path(archive["path"])
        if file_hash(weights) != archive["sha256"]:
            raise ValueError(f"The frozen model changed: {name}")
        log = args.output.with_name(args.output.stem+f"_{name}.log")
        with connect_vla(weights, log, whole_task=True) as policy:
            for example in examples:
                file = Path(example["file"])
                if file_hash(file) != example["sha256"]:
                    raise ValueError("An inference input changed during comparison")
                with np.load(file, allow_pickle=False) as data:
                    result = policy.request(dict(views=base64.b64encode(data["views"].tobytes()).decode("ascii"),
                        state=data["state"].tolist(), instruction=data["instruction"].item()))
                margin = result["margin"]
                example["predictions"][name] = dict(action=Action(result["action"]).name, margin=margin,
                                                     accepted=margin >= policy.metadata["min_margin"])
    names = tuple(protocol["variants"])
    agreement = Counter()
    for row in examples:
        a, b = (row["predictions"][name] for name in names)
        agreement["action" if a["action"] != b["action"] else "acceptance" if a["accepted"] != b["accepted"] else "same"] += 1
    eligible = [row for row in examples if row["expected"] is not None]
    result = dict(rows=len(examples), eligible_completed_trace_frames=len(eligible), agreement=dict(agreement),
                  accepted_and_correct={name: sum(row["predictions"][name]["accepted"] and
                        row["predictions"][name]["action"] == row["expected"] for row in eligible) for name in names},
                  scope="Matched inputs only. Verified labels from completed traces; failed traces unlabelled. Not an on-policy result.",
                  examples=examples)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site", action="append", default=[])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
