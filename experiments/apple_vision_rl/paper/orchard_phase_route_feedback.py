"""Isolate measured ingress deviations instead of counting them as view-policy misses."""

import argparse
import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import TRACK_M, TRACK_RAD
from .joint_stations import read, save
from .route_arc_control import ForwardArc
from .terminal_stop import OVERSHOOT_LIMIT_M


def evaluate(source,out):
    cohort=read(source)
    require_hashes(cohort["inputs"])
    inputs=cohort["inputs"]|fingerprints([source,Path(__file__)])
    rows=[]
    for r in cohort["rows"]:
        if r["status"]!="startup_or_ingress" or r.get("error")!="Observed base left the certified forward arc":
            continue
        run=Path(r["run"])
        task=run.parents[1]/"trial.json"
        guard=Path(read(task)["trials"][0]["guard"])
        survey=Path(read(guard)["screening"])
        cfg=read(survey)
        spec,=[x["ingress"]["selected"] for x in cfg["rows"] if x["pose_index"]==cfg["selected_pose"]]
        trace,mission=run/"nav_truth.jsonl",run/"mission.json"
        m=read(mission)
        nav,=[x for x in m["navigation"] if x["phase"]=="mobile_to_pickup"]
        if (nav["reference"]!=spec["path"] or not nav["path_map_clear"] or nav["status"]!="failed" or
                nav["error"]!=r["error"]):
            raise ValueError("The recorded tracking failure must be on the exact enrolled clear map route")
        arc=ForwardArc(tuple(spec["path"][0]),spec["arc_length_m"],spec["curvature_m_inv"],cfg["radius_m"])
        inputs |= fingerprints([task,guard,survey,trace,mission])
        permitted,violate = [],[]
        with trace.open() as fp:
            for i,line in enumerate(fp,1):
                tick=json.loads(line)
                if not tick["permitted"] or not all(map(math.isfinite,tick["pose"])):
                    continue
                x,y,*_=tick["pose"]
                yaw=float(Rotation.from_quat(tick["pose"][3:]).as_euler("xyz")[2])
                along,cross,angle=arc.project([x,y],yaw)
                row=dict(line=i,sim_s=tick["sim_time_sec"],xy=[x,y],along_m=along,lateral_m=cross,yaw_rad=angle)
                permitted.append(row)
                reasons=[label for label,flag in (("lateral",abs(cross)>TRACK_M),("heading",abs(angle)>TRACK_RAD),
                     ("before_start",along<-.06),("overshoot",arc.length-along < -OVERSHOOT_LIMIT_M)) if flag]
                if reasons:
                    violate.append(row|dict(reasons=reasons))
        rows.append(dict(tree=r["tree"],role=r["role"],samples=len(permitted),route_m=arc.length,
            first_measured_violation=violate[0] if violate else None,
            maximum_measured_progress_m=max((q["along_m"] for q in permitted),default=None),
            lateral_limit_m=TRACK_M,heading_limit_rad=TRACK_RAD,trace=str(trace)))
    save(out,dict(inputs=inputs,rows=rows,scope="Direct recomputation on retained permitted feedback; an "
         "unrecorded dispatch callback cannot be inferred from the sample frequency. No new chassis motion."))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","output"):
        p.add_argument("--"+n,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    evaluate(a.source,a.output)
