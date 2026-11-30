"""Use verified changes of the parked base as paired SmolVLA supervision."""

from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

from task_vla_wire import ANNOTATED_INSTRUCTION, Action


MIN_XY_M, MIN_HEADING_RAD = .035, .08
INVARIANT_ACTIONS = tuple(action for action in Action if action >= Action.PREGRASP or action == Action.ADVANCE)


def observed_park(base):
    x, y, _, a, b, c, d = base
    if not all(math.isfinite(v) for v in base) or not .98 < a*a+b*b+c*c+d*d < 1.02:
        raise ValueError("The paired episode has no valid measured base pose")
    return x, y, math.atan2(2*(d*c+a*b), 1-2*(b*b+c*c))


def cohort_observations(root, train, validation):
    root = Path(root).resolve()
    protocol = json.loads((root / "paired_protocol.json").read_text())
    if protocol["schema"] != "orchard-paired-parking-episodes-v1":
        raise ValueError("Unrecognized parked-pose experiment")
    captured = {}
    for job in protocol["jobs"]:
        if job["split"] not in ("train", "validation"):
            continue
        evidence = root / "paired_records" / f"{job['id']}.json"
        if not evidence.is_file():
            continue
        record = json.loads(evidence.read_text())
        if record["job"] != job:
            raise ValueError(f"The capture does not match its frozen job: {evidence}")
        result = record["result"]
        if result["status"] != "accepted":
            continue
        data = Path(result["data"]).resolve()
        if (not data.is_relative_to(root / "episodes") or
                data != (Path(result["episode"]) / "whole_task/demonstration.npz").resolve() or data in captured):
            raise ValueError(f"Wrong or reused demonstration for {evidence}")
        captured[data] = dict(site=job["site"], split=job["split"], id=job["id"],
                              park=observed_park(result["actual_base_in_world"]))
    for name, files in (("train", train), ("validation", validation)):
        for path in map(Path.resolve, files):
            if path.is_relative_to(root / "episodes") and captured.get(path, {}).get("split") != name:
                raise ValueError(f"Missing physical verification or wrong fold for {path}")
    return captured


def step_pairs(episodes, captured):
    fruits = defaultdict(list)
    offset = 0
    for path, (_, _, labels, instructions) in episodes:
        record = captured.get(path.resolve())
        if record is not None:
            if record["split"] != "train" or set(instructions) != {ANNOTATED_INSTRUCTION}:
                raise ValueError("Paired positives must be training captures with the same annotated instruction")
            by_action = {}
            for i, label in enumerate(labels):
                if label in INVARIANT_ACTIONS:
                    if label in by_action:
                        raise ValueError("The paired capture has ambiguous repeated action boundaries")
                    by_action[label] = i+offset
            fruits[record["site"]].append((record, by_action))
        offset += len(labels)
    pairs, comparisons = defaultdict(list), []
    for site, examples in fruits.items():
        for (a, steps_a), (b, steps_b) in combinations(examples, 2):
            distance = math.dist(a["park"][:2], b["park"][:2])
            heading = abs(math.remainder(a["park"][2]-b["park"][2], math.tau))
            if distance < MIN_XY_M and heading < MIN_HEADING_RAD:
                continue
            shared = [action for action in INVARIANT_ACTIONS if action in steps_a and action in steps_b]
            if shared:
                comparisons.append(dict(site=site, trials=[a["id"], b["id"]], delta_m=distance, delta_rad=heading,
                                        actions=[action.name for action in shared]))
                pairs[site].extend((steps_a[action], steps_b[action]) for action in shared)
    return list(pairs.values()), comparisons


def flow_consistency(velocity, time, actions):
    """Compare denoised actions when the first two rows share noise, time and label."""
    from torch.nn.functional import smooth_l1_loss
    difference = time[0]*(velocity[0, :, :actions]-velocity[1, :, :actions])
    return smooth_l1_loss(difference, difference.new_zeros(difference.shape), beta=.25)
