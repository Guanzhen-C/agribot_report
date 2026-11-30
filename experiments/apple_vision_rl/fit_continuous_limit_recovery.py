"""Repeat the same continuous SmolVLA fit with two additional real limit recoveries."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import fit_continuous_custody_mix as custody
from .continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from .continuous_dataset import read_windows, sha256
from .retimed_continuous_study import read, verify


def audited_limit_examples(path, prior_sources):
    evidence = read(path)
    pins = evidence["inputs"] | {str(path): sha256(path)}
    verify(pins)
    result = []
    used = set(prior_sources)
    for case in evidence["cases"]:
        if case["status"] != "captured":
            continue
        name, source = case["episode"], case["source"]
        if (not name.startswith("background_83_recovery_") or Path(name).name!=name or source in used or
                case["region"] != "descent" or not .04 <= case["actual_start_joints"][4]+2.1642 <= .18 or
                case["goal_position_error_m"]>.012 or case["goal_orientation_error_rad"]>.06):
            raise ValueError("Near-limit correction must come from an unused physically verified training-tree recording")
        used.add(source)
        tape = path.parent/"continuous"/name
        windows, stats = read_windows(tape, HORIZON)
        start, end = case["began_ns"], case["completed_ns"]
        sampled = [w for w in windows if start-350_000_000<=w.stamp_ns<end-350_000_000]
        targets = {tape/"samples.jsonl",tape/"recording.json",*(p for w in sampled for p in w.tracks)}
        if (start>=end or len(sampled)!=case["windows"] or stats!=case["statistics"] or
                any(str(p.resolve()) not in pins for p in targets) or
                read(tape/"recording.json")["terminal_hold_observed"] is not True):
            raise ValueError("Archived causal observations or verified terminal hold changed")
        moving = [w for w in sampled if np.linalg.norm(w.actions[:EXECUTE_STEPS,:3].sum(axis=0))>=.003]
        if len(moving)<24:
            raise ValueError("Do not train a static or duplicated camera packet as recovery")
        early = [w for w in moving if w.stamp_ns-moving[0].stamp_ns<=15*PERIOD_NS]
        if len(early)<4:
            raise ValueError("Missing early causal corrective actions")
        result.append(dict(name="joint_limit_"+name, region="descent", count=len(sampled),
            early=early, moving=moving, all_windows=sampled))
    if len(result)<2:
        raise ValueError("At least two distinct demonstrated close-to-limit corrections are required")
    return result, pins


def fit(args):
    relevant, output = custody.recover.corrections, custody.write
    extra, pins = audited_limit_examples(args.near_limit, {r["source"] for r in read(args.recovery)["cases"]})
    module = Path(__file__).resolve()

    def corrections(path, held):
        train, validation, source = relevant(path, held)
        return train+extra, validation, source|pins|{str(module):sha256(module)}

    def write(path, data):
        if path.name in ("protocol.json","comparison.json"):
            data = data | dict(extra_limit_cases=[dict(name=r["name"],frames=r["count"],onset=len(r["early"])) for r in extra],
                               matching="Original curriculum and held-out recordings, add only physical near-limit corrections.")
        return output(path,data)

    with patch.object(custody.recover,"corrections",corrections),patch.object(custody,"write",write):
        custody.fit(args)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    path=lambda s:Path(s).resolve()
    for field in ("manifest","initial","slow-route","action-reference","recovery","recovery-fit",
                  "near-limit","control","phases","output"):
        parser.add_argument("--"+field,type=path,required=True)
    parser.add_argument("--hold",type=path,action="append",nargs=2,required=True)
    for field in ("admit","physical-train","physical-test"):
        parser.add_argument("--"+field,type=path,action="append",required=True)
    parser.add_argument("--recovery-hold",nargs=2,required=True)
    parser.add_argument("--steps",type=int,choices=range(80,361),default=240,metavar="80..360")
    parser.add_argument("--min-trees",type=int,choices=range(4,21),default=4,metavar="4..20")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    fit(parser.parse_args())
