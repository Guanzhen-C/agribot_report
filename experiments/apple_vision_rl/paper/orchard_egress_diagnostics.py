"""Reconstruct the first measured corridor violation on loaded departure."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints
from .cargo_curve import TRACK_M, TRACK_RAD
from .heldout_results import unique
from .joint_stations import read, save
from .route_arc_control import ForwardArc
from .terminal_stop import OVERSHOOT_LIMIT_M


def diagnose(run, trial, out):
    mission = read(run/"mission.json")
    if mission["physical_can"] or mission["error"]!="Observed base left the certified forward arc":
        raise ValueError("The specific native egress veto is needed")
    ready = unique(mission["events"],"following",phase="mobile_with_cargo")
    if not ready or not mission["harvested"]:
        raise ValueError("The failure was not on the loaded route")
    enrolled, = read(trial)["trials"]
    guard = Path(enrolled["guard"])
    reference = Path(read(guard)["screening"])
    survey = read(reference)
    row, = survey["rows"]
    edge = row["egress"]["selected"]
    arc = ForwardArc(tuple(edge["path"][0]),edge["arc_length_m"],edge["curvature_m_inv"],survey["radius_m"])
    observed, first = [], None
    raw = run/"nav_truth.jsonl"
    with raw.open() as stream:
        for line, record in enumerate(stream,1):
            tick = json.loads(record)
            if tick["sim_time_sec"]<ready["sim_time"] or not tick["permitted"]:
                continue
            pose = tick["pose"]
            yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
            along, side, heading = arc.project(pose[:2],yaw)
            checks = dict(before_start=along<-.06,after_end=along-arc.length>OVERSHOOT_LIMIT_M,
                          lateral=abs(side)>TRACK_M,heading=abs(heading)>TRACK_RAD)
            observed.append(dict(line=line,sim_time_sec=tick["sim_time_sec"],along_m=along,side_m=side,
                                 heading_rad=heading,measured_twist=tick["measured_twist"],
                                 drive_command=tick["drive_command"],veto=checks))
            if any(checks.values()):
                first = observed[-1]
                break
    if not first:
        raise ValueError("No sampled motion shows the stated guard violation")
    contacts = run/"base_contacts.jsonl"
    hit = Counter()
    with contacts.open() as stream:
        for record in stream:
            v = json.loads(record)
            if ready["sim_time"]<=v["sim_ns"]*1e-9<=first["sim_time_sec"]:
                for a,b in v["pairs"]:
                    key = "wheel_ground" if ("wheel_collision" in a+b and "ground_collision" in a+b) else a+" + "+b
                    hit[key] += 1
    save(out,dict(inputs=fingerprints([Path(__file__),run/"mission.json",raw,contacts,trial,guard,reference]),
                  route_start=list(arc.start),announced_exit=mission["manifest"]["mobile_research"]["exit"],
                  thresholds=dict(max_lateral_m=TRACK_M,max_heading_rad=TRACK_RAD),
                  first_violation=first,track=observed,contacts=dict(hit),
                  maximum_measured_abs_yaw_rate=max(abs(x["measured_twist"][1]) for x in observed),
                  maximum_commanded_abs_yaw_rate=max(abs(x["drive_command"][1]) for x in observed),
                  scope="Raw supervised Gazebo telemetry prior to the veto. Association with wheel contact or slip is "
                        "not proof of the physical cause. The original guard remains in force."))
    print(json.dumps(dict(violation=first,oldest=observed[0],contact_types=list(hit),
                          yaw_degrees=math.degrees(first["heading_rad"]))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run","trial","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    a = p.parse_args()
    diagnose(a.run,a.trial,a.output)


if __name__=="__main__":
    main()
