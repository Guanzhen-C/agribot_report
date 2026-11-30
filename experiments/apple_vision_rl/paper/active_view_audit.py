"""Locate the optical acquisition bottleneck without supplying labels to a controller."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .active_views import HORIZON, legal_successors
from .fruit_target import AMBIGUITY_M, BIND_RADIUS_M
from .joint_stations import save
from .view_q import VALID, recognize, trees_and_frames
from .visual_tracks import actual_coordinates


def detected_ids(frame, references):
    if frame is None or not frame["candidates"]:
        return set()
    eligible = [x for x in frame["candidates"] if x["coarse_reach"]]
    if not eligible:
        return set()
    result = set()
    for point in actual_coordinates(eligible, frame["base"]):
        (dist, index), (alternative, _) = sorted((math.dist(point, known), i) for i, known in enumerate(references))
        if dist <= BIND_RADIUS_M and alternative-dist >= AMBIGUITY_M:
            result.add(index)
    return result


def paths(index=0, remaining=HORIZON):
    yield (index,)
    if remaining:
        for successor in legal_successors(index, VALID):
            for tail in paths(successor, remaining-1):
                yield (index, *tail)


def inspect(episode):
    matched = [detected_ids(scene, episode["expected_centers"]) for scene in episode["frames"]]
    support = max(len(set().union(*(matched[i] for i in sequence))) for sequence in paths())
    initial = recognize(episode, 0, None)
    possibilities = []
    for sequence in paths():
        result = initial
        for p in sequence[1:]:
            if result.result != "seek":
                break
            result = recognize(episode, p, result.anchor)
        if result.result == "correct":
            possibilities.append(sequence)
    stage = ("both_at_initial" if len(matched[0]) == 2 else "both_at_later_view" if max(map(len, matched)) == 2 else
             "combined_only" if support == 2 else "one_only" if support == 1 else "neither")
    max_support = [max(sum(target in matched[i] for i in sequence) for sequence in paths()) for target in (0, 1)]
    return dict(tree=episode["tree"], replica=episode["replica"], stratum=episode["stratum"], stage=stage,
                visible_target_ids=[sorted(m) for m in matched], individually_repeated_support=max_support,
                controlled_pair_ever=bool(possibilities), valid_sequences=[list(x) for x in possibilities])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "capture", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    results, report = {}, {}
    for fold, episodes in trees_and_frames(args.capture.resolve(), args.protocol.resolve()).items():
        rows = [inspect(ep) for ep in episodes]
        summaries = dict(sequences=len(rows), stages=dict(Counter(row["stage"] for row in rows)),
                         controlled_pair_ever=sum(row["controlled_pair_ever"] for row in rows))
        for stratum in {r["stratum"] for r in rows}-{None}:
            summaries[stratum] = dict(Counter(r["stage"] for r in rows if r["stratum"] == stratum))
        report[fold] = summaries
        results[fold] = rows
    save(args.output, dict(stats=report, records=results,
         scope="Ground-truth visibility ceiling over complete data and fixed two-step graph; not a deployment policy."))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
