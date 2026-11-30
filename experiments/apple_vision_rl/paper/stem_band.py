"""Compare the fixed grasp height with small checked shifts along an unchanged stem."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .anchored_reach import anchor_vector, planning_session, setup
from .catalog import file_hash
from .joint_stations import read, save


NOMINAL_M = .020
SHIFTS_M = (-.005, .005)
SAME_ANGLES = ((0., -.2), (.3, -.2), (-.3, -.2), (.6, -.2), (-.6, -.2), (1.2, -.2), (-1.2, -.2))


def permitted_height(stem_m, shift_m):
    """Keep the TCP center at least nine millimetres from either end of the stem collider."""
    center = NOMINAL_M+shift_m
    if not math.isfinite(stem_m+shift_m) or abs(shift_m) > .005001 or not .03 <= stem_m <= .08:
        raise ValueError("Invalid grasp offset or native stem length")
    return center-.001 >= .009-1e-9 and stem_m-.006-center >= .009-1e-9


def stem_length(case):
    value, = [row["stem_m"] for row in case["fruits"] if row["site"] == case["target"]]
    return value


def probe(oracle, case, angle, shift):
    if not permitted_height(stem_length(case), shift):
        return dict(shift_m=shift, angle=angle, veto="outside native stem interior")
    original = oracle.grasp.copy()
    oracle.grasp = original+shift*np.asarray(oracle.stem)
    try:
        row = oracle.check(*angle)
        world = anchor_vector(case["observed"], oracle.grasp, oracle.shoulder, oracle.stem, *angle)
        return dict(shift_m=shift, angle=angle, world_direction=world.tolist(), **row)
    finally:
        oracle.grasp = original


def run(args):
    path, catalogue = args.replay/"protocol.json", args.catalogue.resolve()
    plan, catalog = read(path), read(catalogue)
    if any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Original measured pose inputs changed")
    selected = [c for c in plan["jobs"] if c["split"] == "test"]
    if not all(list(a) in plan["native"] for a in SAME_ANGLES):
        raise ValueError("All band-tested directions must occur in the original control")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"protocol.json", dict(angles=SAME_ANGLES, shifts=SHIFTS_M, jobs=[c["id"] for c in selected],
         hashes={str(p.resolve()): file_hash(p) for p in (path, catalogue, Path(__file__))},
         scope="Complete offline planning on measured poses, native colliders. No motion, longer stem or collision exemptions."))
    totals = []
    with planning_session(args.output, catalog) as oracle:
        for i, case in enumerate(selected):
            setup(oracle, case, case["observed"])
            direction = SAME_ANGLES[::-1] if i % 2 else SAME_ANGLES
            first = [probe(oracle, case, angle, shift) for angle in direction for shift in SHIFTS_M]
            witnesses = []
            for found in (r for r in first if r.get("labels") == [1]*4):
                pairs = [(probe(oracle, case, found["angle"], 0.),
                          probe(oracle, case, found["angle"], found["shift_m"])) for _ in range(3)]
                witnesses.append(dict(angle=found["angle"], shift_m=found["shift_m"], measurements=pairs,
                     fixed_passes=sum(x.get("labels")==[1]*4 for x, _ in pairs),
                     shifted_passes=sum(y.get("labels")==[1]*4 for _, y in pairs)))
            row = dict(id=case["id"], site=case["site"], tree=case["tree"], park=case["park"], first=first,
                       passes=sum(p.get("labels")==[1]*4 for p in first), paired=witnesses)
            save(args.output/f"{case['id']}.json", row)
            totals.append(row)
            print(json.dumps(dict(id=row["id"], geometry_passes=row["passes"],
                matched=[[a["fixed_passes"], a["shifted_passes"]] for a in witnesses])), flush=True)
    save(args.output/"summary.json", dict(results=totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("replay", "catalogue", "output"):
        parser.add_argument("--"+n, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
