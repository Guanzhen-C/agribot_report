"""Audit the terminal gate against native Gazebo odometry without moving a vehicle."""

import argparse
import json
from pathlib import Path

from .arrival_error import angles
from .catalog import file_hash
from .joint_stations import read, save
from .terminal_stop import HEADING_RAD, POSITION_M, beyond_egress_limit, bounded_brake, capture_egress, pose_error


def audit(run):
    mission, trace = run / "mission.json", run / "nav_truth.jsonl"
    data = read(mission)
    following = [e for e in data["events"] if e["event"] == "following" and e.get("phase") == "mobile_with_cargo"]
    if not following:
        return dict(run=str(run), status=data["status"], error=data.get("error"), egress_reached=False,
                    mission_sha256=file_hash(mission))
    begin, = following
    target = data["manifest"]["mobile_research"]["exit"]
    start = data["parked_observed_base"]
    observed = []
    with trace.open() as log:
        for line in log:
            row = json.loads(line)
            if not row["permitted"] or row["sim_time_sec"] < begin["sim_time"]:
                continue
            pose, twist = row["pose"], row["measured_twist"]
            xy, yaw = pose[:2], float(angles(pose)[2])
            distance, heading = pose_error(xy, yaw, target)
            observed.append(dict(stamp_sec=row["sim_time_sec"], distance_m=distance, heading_rad=heading,
                xy=xy, yaw=yaw, twist=twist, in_position=distance <= POSITION_M, in_heading=heading <= HEADING_RAD,
                brake=bounded_brake(xy, yaw, twist, target, start), captured=capture_egress(xy, yaw, twist, target, start),
                overrun=beyond_egress_limit(xy, target, start)))
    positions = [s for s in observed if s["in_position"]]
    return dict(run=str(run), status=data["status"], error=data.get("error"), egress_reached=True,
        inputs={str(p): file_hash(p) for p in (mission, trace)}, target=target, start=start,
        samples=len(observed), in_position=len(positions), in_position_and_heading=sum(s["in_heading"] for s in positions),
        closest=min(observed, key=lambda s: s["distance_m"], default=None),
        best_heading_in_position=min(positions, key=lambda s: s["heading_rad"], default=None),
        brake_samples=sum(s["brake"] for s in observed), settled_samples=sum(s["captured"] for s in observed),
        native_events=[e for e in data["events"] if e["event"].startswith("egress_")],
        samples_in_target_region=[s for s in observed if s["distance_m"] < .25])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audited = [audit(p.resolve()) for p in args.run]
    save(args.output, dict(trials=audited, scope="Recorded decimated Gazebo odometry; not the full online receiving schedule or a new dynamics simulation."))
    print(json.dumps([{k: v for k, v in r.items() if k != "samples_in_target_region"} for r in audited]), flush=True)


if __name__ == "__main__":
    main()
