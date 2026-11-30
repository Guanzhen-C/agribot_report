"""Recover supported orchard parks from more than one audited original route."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import full_orchard_collect as collect
from . import full_orchard_rolling_campaign as rolling
from . import full_orchard_teacher_hints as teacher
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-completed-drive-bank-v1"
MAX_GAP_M = .35
HEADING_RAD = .16


@dataclass
class DriveLane:
    run: str
    rows: list
    index: cKDTree
    headings: np.ndarray

    @classmethod
    def build(cls, run, trace):
        rows = [(i, r) for i, r in enumerate(trace, 1) if r["permitted"]]
        if not rows:
            raise ValueError("Only physically driven lane poses can support a parking candidate")
        poses = np.asarray([r["pose"] for _, r in rows])
        return cls(str(run), rows, cKDTree(poses[:, :2]), Rotation.from_quat(poses[:, 3:]).as_euler("xyz")[:, 2])

    def near(self, pose, radius):
        indices = self.index.query_ball_point(pose[:2], radius)
        compatible = [i for i in indices if abs(math.remainder(self.headings[i]-pose[2], math.tau)) <= HEADING_RAD]
        if not compatible:
            return None
        def distance(i):
            return math.dist(self.index.data[i], pose[:2])
        i = min(compatible, key=lambda n: (distance(n), n))
        line, row = self.rows[i]
        return dict(run=self.run, line=line, sim_time_sec=row["sim_time_sec"], pose=row["pose"],
                    gap_m=distance(i), heading_error_rad=math.remainder(self.headings[i]-pose[2], math.tau))


def witness(lanes, pose, radius):
    if not 0. < radius <= MAX_GAP_M:
        raise ValueError("Do not extend the established driven-lane admission radius")
    matches = [w for lane in lanes if (w := lane.near(pose, radius)) is not None]
    return min(matches, key=lambda w: (w["gap_m"], abs(w["heading_error_rad"]), w["run"], w["line"]), default=None)


def validate_reference(plan, proof, route, trace):
    if (proof["full_route"] is not True or plan["fixed_waypoints"] != route["waypoints"] or
            plan["start"] != route["pose"] or Path(plan["full_map"]).resolve() != Path(route["map"]).resolve() or
            len(route["waypoints"]) != 23 or len(collect.ordered_passages(trace, route["waypoints"])) != 23):
        raise ValueError("Only a proven drive over the same original twenty-three points, spawn and map can support a park")


def run(args):
    route_file = args.campaign/"fixed_route.json"
    route, source = read(route_file), read(args.coverage)
    histories = list(dict.fromkeys(args.run))
    if args.reference not in histories or not 0. < args.max_lane_gap <= MAX_GAP_M:
        raise ValueError("Keep the newest fully audited reference and the original lane radius")
    lanes, signed = [], route["inputs"] | source["inputs"] | fingerprints([route_file,args.coverage,Path(__file__)])
    for path in histories:
        terminal = path/"verified_collection.json"
        if not terminal.is_file():
            continue
        protocol, raw = path/"capture_protocol.json", path/"nav_truth.jsonl"
        plan_path = Path(read(protocol)["plan"])
        proof, plan, trace = read(terminal), read(plan_path), collect.read_trace(raw)
        validate_reference(plan, proof, route, trace)
        seal = proof["inputs"] | plan["inputs"] | fingerprints([terminal,protocol,raw,plan_path])
        require_hashes(seal)
        signed |= seal
        lanes.append(DriveLane.build(path, trace))
    if len(lanes) < 2 or str(args.reference) not in {lane.run for lane in lanes}:
        raise ValueError("Require at least two terminal, audited traces, including the primary reference")
    require_hashes(signed)
    args.output.mkdir(parents=True, exist_ok=False)
    registration = args.output/"completed_drive_bank.json"
    save(registration,dict(schema=SCHEMA, inputs=signed, histories=[lane.run for lane in lanes],
                           primary=str(args.reference), radius_m=args.max_lane_gap, heading_rad=HEADING_RAD,
                           scope="Verified odometry only. Native route, footprint and live arm checks still apply."))
    wrapped = args.output/"bank_coverage.json"
    save(wrapped,source | dict(inputs=signed | fingerprints([registration])))

    def historical_gap(_index, _headings, pose):
        match = witness(lanes, pose, args.max_lane_gap)
        return match["gap_m"] if match else None

    queue = args.output/"queue"
    options = argparse.Namespace(**(vars(args) | dict(coverage=wrapped, output=queue)))
    with patch.object(rolling,"lane_gap",historical_gap):
        teacher.prepare(options)
    choice, selected = queue/"directional_queue.json", queue/"coverage.json"
    decisions = read(choice)
    matches = [dict(site=r["site"], request=p["pose"], evidence=p["evidence"],
                    witness=witness(lanes,p["pose"],args.max_lane_gap)) for r in decisions["selected"] for p in r["parks"]]
    if any(m["witness"] is None and m["evidence"]!="verified_partial_pick" for m in matches):
        raise RuntimeError("A selected native-arm park must have its own physical lane witness")
    proof = args.output/"selected_lane_witnesses.json"
    seal = fingerprints([choice, selected, registration])
    save(proof,dict(schema=SCHEMA, inputs=seal, rows=matches))
    updated = read(selected)
    save(args.output/"supported_coverage.json",updated | dict(inputs=updated["inputs"] | seal | fingerprints([proof])))
    print(json.dumps(dict(audited_routes=len(lanes), candidates=decisions["sites"], witnessed_options=sum(
        m["witness"] is not None for m in matches))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for key in ("campaign","coverage","reference","output"):
        p.add_argument("--"+key,type=path,required=True)
    for key in ("run","arm","calibrate-run"):
        p.add_argument("--"+key,type=path,action="append",required=True)
    p.add_argument("--prefer",action="append",default=[])
    p.add_argument("--batch-size",type=int,default=12)
    p.add_argument("--max-lane-gap",type=float,default=MAX_GAP_M)
    a = p.parse_args()
    if not 1 <= a.batch_size <= collect.MAX_BATCH_WITH_UNLOAD:
        p.error("Keep cargo scheduling within the original bounded collection policy")
    run(a)
