"""Test whether repeatable metric evidence can remove transient fruit distractors."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .active_views import HORIZON, OFFSETS, certify, legal_successors, wrong_or_right
from .fruit_target import AMBIGUITY_M, ordered_pair
from .joint_stations import save
from .view_q import VALID, compare, replay, trees_and_frames
from .visual_tracks import actual_coordinates


ASSOCIATION_M = .038
MIN_BASE_SHIFT_M = .12


def mutual_associations(current, previous):
    if not current or not previous:
        return []
    distances = np.linalg.norm(np.asarray(current)[:, None, :]-np.asarray(previous)[None, :, :], axis=-1)

    def unique(row):
        order = np.argsort(row)
        return (int(order[0]) if row[order[0]] <= ASSOCIATION_M and
                (len(order) == 1 or row[order[1]]-row[order[0]] >= AMBIGUITY_M) else None)

    matched = []
    for i, row in enumerate(distances):
        j = unique(row)
        if j is not None and unique(distances[:, j]) == i:
            matched.append(i)
    return matched


def repeated_pair(current, history, singleton):
    """Use exactly two currently visible, mutually matched tracks or return nothing."""
    rows = [row for row in current["candidates"] if row["coarse_reach"]]
    if len(rows) < 2:
        return None
    now = actual_coordinates(rows, current["base"])
    supported = set()
    for view in history:
        if math.dist(view["base"][:2], current["base"][:2]) < MIN_BASE_SHIFT_M:
            continue
        prior = [row for row in view["candidates"] if row["coarse_reach"]]
        if prior:
            supported.update(mutual_associations(now, actual_coordinates(prior, view["base"])))
    if len(supported) != 2 or (singleton is not None and not mutual_associations(now, [singleton])):
        return None
    if singleton is not None and not set(mutual_associations(now, [singleton])) <= supported:
        return None
    try:
        return ordered_pair([rows[i] for i in sorted(supported)])
    except ValueError:
        return None


def fixed_reference(state, remaining, legal):
    return min(legal, key=lambda i: abs(OFFSETS[i]-.36))


def run_episode(episode):
    index, anchor, history, trace = 0, None, [], []
    outcome = "seek"
    for attempt in range(HORIZON+1):
        frame = episode["frames"][index]
        if frame is None:
            outcome = "unavailable"
            break
        single_view, updated = certify(frame["candidates"], frame["base"], anchor)
        paired = single_view if single_view is not None else repeated_pair(frame, history, anchor)
        truth = wrong_or_right(paired, episode["expected_centers"], frame["base"])
        trace.append(dict(view=index, outcome=truth, corroborated=paired is not None and single_view is None))
        if truth:
            outcome = "correct" if truth > 0 else "wrong"
            break
        anchor = updated
        history.append(frame)
        legal = legal_successors(index, VALID)
        if attempt == HORIZON or not legal:
            break
        index = fixed_reference(None, HORIZON-attempt, legal)
    return dict(tree=episode["tree"], replica=episode["replica"], stratum=episode["stratum"],
                outcome=outcome, travelled=OFFSETS[index], trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "capture", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    splits = trees_and_frames(args.capture.resolve(), args.protocol.resolve())
    report = {}
    for name, episodes in splits.items():
        baseline = [replay(ep, fixed_reference) for ep in episodes]
        matched = [run_episode(ep) for ep in episodes]
        report[name] = dict(baseline=dict(Counter(row["outcome"] for row in baseline)),
                            consensus=dict(Counter(row["outcome"] for row in matched)),
                            corroboration_only=[row for row in matched if any(t["corroborated"] for t in row["trace"])],
                            new_wrong=sum(m["outcome"] == "wrong" and b["outcome"] != "wrong" for m, b in zip(matched, baseline)),
                            lost_correct=sum(m["outcome"] != "correct" and b["outcome"] == "correct" for m, b in zip(matched, baseline)),
                            paired_difference=compare(matched, baseline, 9161), baseline_episodes=baseline, consensus_episodes=matched)
    save(args.output, dict(folds=report, scope="Exploratory re-analysis of already inspected RGB-D test views, no independent claim"))
    print(json.dumps({name: {k: v for k, v in item.items() if not k.endswith("_episodes")} for name, item in report.items()}), flush=True)


if __name__ == "__main__":
    main()
