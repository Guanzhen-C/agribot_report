"""Verify the orchard support comparison using native motion and contact records."""

import argparse
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import MAX_VX
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_evidence import trace_summary
from .orchard_native_direction_pair import WRIST_MODE, audit as audit_native
from .orchard_support_departure import CONDITIONS, FIXED_MPS, record_pose, speed_at
from .route_arc_control import ForwardArc


def motion(run, inputs):
    doc = read(run/"mission.json")
    drive = [x for x in doc["navigation"] if x["phase"]=="mobile_with_cargo"]
    if not drive:
        return {}
    stage, = drive
    reference = stage["reference"]
    ready = unique(doc["events"],"following",phase="mobile_with_cargo")
    route = ForwardArc(tuple(reference[0]),math.fsum(math.dist(x[:2],y[:2]) for x,y in zip(reference,reference[1:])),
                       math.remainder(reference[-1][2]-reference[0][2],math.tau)/
                       math.fsum(math.dist(x[:2],y[:2]) for x,y in zip(reference,reference[1:])),
                       doc["manifest"]["minimum_turning_radius_m"])
    raw = run/"nav_truth.jsonl"
    inputs.update(fingerprints([raw]))
    rows = []
    if ready:
        with raw.open() as fp:
            for line,record in enumerate(fp,1):
                row = json.loads(record)
                if row["sim_time_sec"]>=ready["sim_time"] and row["permitted"] and row["drive_source"]=="short":
                    x,y,q = record_pose(row["pose"])
                    ds,dy,da = route.project([x,y],q)
                    rows.append(dict(line=line,t=row["sim_time_sec"],progress_m=ds,lateral_m=dy,yaw_error_rad=da,
                                     twist=row["measured_twist"],command=row["drive_command"]))
    return dict(clear=stage.get("path_map_clear"),reference_start=list(route.start),reference_goal=reference[-1],
                native_gap_m=stage.get("native_reference_gap_m"),status=stage["status"],error=stage.get("error"),
                progress_m=max((x["progress_m"] for x in rows),default=None),n=len(rows),
                duration_s=(rows[-1]["t"]-rows[0]["t"]) if rows else None,
                highest_abs_heading_rad=max((abs(x["yaw_error_rad"]) for x in rows),default=None),
                highest_abs_lateral_m=max((abs(x["lateral_m"]) for x in rows),default=None),
                max_observed_yaw_rate=max((abs(x["twist"][1]) for x in rows),default=None),track=rows)


def pace(path, profile, method):
    n, values, limited = 0, [], 0
    with path.open() as fp:
        for line in fp:
            row = json.loads(line)
            speed, warp = speed_at(profile,row["along_m"])
            cap = dict(preview=speed,fixed=FIXED_MPS,nominal=MAX_VX)[method]
            v,w = row["native_command"]
            scale = min(v,cap)/v
            if (row["condition"]!=method or row["warp_rad"]!=warp or row["prospective_limit_mps"]!=cap or
                    any(not math.isclose(a,b,abs_tol=1e-9) for a,b in zip([v*scale,w*scale],row["requested"]))):
                raise ValueError("Requested paced command does not match the frozen control")
            n += 1
            values.append(v*scale)
            limited += v*scale<v
    return dict(samples=n,limited=limited,speed_range_mps=[min(values),max(values)] if n else [])


def audit(root, output):
    file = root/"wheel_support.json"
    study = read(file)
    require_hashes(study["inputs"])
    tree = study["tree"]
    paths = [(c,root/c) for c in (*CONDITIONS,"alternate_exit")]
    rows = []
    inputs = fingerprints([Path(__file__),file])
    for method,branch in paths:
        report = branch/"native_audit.json"
        if not report.exists():
            audit_native(branch,report)
        done = read(report)
        require_hashes(done["inputs"])
        inputs |= done["inputs"]|fingerprints([report])
        entry, = done["results"]
        directory = branch/f"tree_{tree:03d}"/"learned"/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"
        live = trace_summary(directory,inputs,entry)
        status = motion(directory,inputs) if (directory/"mission.json").is_file() else {}
        if method in CONDITIONS:
            journal = directory.with_name(directory.name+".pace.jsonl")
            inputs |= fingerprints([journal])
            ctrl = pace(journal,study["geometry"],method)
            if status and (status["reference_start"]!=study["edge"]["path"][0] or
                           status["reference_goal"]!=study["edge"]["path"][-1]):
                raise ValueError("A fixed-route variant has an unmatched endpoint")
        else:
            alt = branch/"new_exit.json"
            guard = read(alt)
            require_hashes(guard["inputs"])
            inputs |= guard["inputs"]|fingerprints([alt])
            ctrl = dict(registered_new_goal=guard["selected"]["end"])
            if status and status["reference_goal"]!=guard["selected"]["end"]:
                raise ValueError("The alternate departure used a different goal")
        rows.append(dict(method=method,live=live,egress=status,control=ctrl))
    save(output,dict(inputs=inputs,rows=rows,prior_contacts=study["measured_prior"]["counts"],
                     scope="Same tree. Three matched fixed-route pace runs and one separate route change. "
                           "Departure performance is conditional on reaching deposit."))
    print(json.dumps([dict(method=r["method"],deposited=r["live"].get("deposited"),full=r["live"]["full_task"],
                           progress_m=r["egress"].get("progress_m"),outcome=r["live"]["outcome"]) for r in rows]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    audit(a.root.resolve(),a.output.resolve())


if __name__=="__main__":
    main()
