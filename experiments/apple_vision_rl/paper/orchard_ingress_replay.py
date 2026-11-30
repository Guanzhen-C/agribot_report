"""Separate corridor width, padded occupancy and brake feasibility at native vetoes."""

import argparse
import json
import math
from pathlib import Path
import re

from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, braking_arc, corridor_distances, preview_arc
from .joint_stations import footprint_rectangle,read,save
from .mobile_map import Grid,blocked_segment
from .route_arc_control import ForwardArc


def position(tick):
    return float(Rotation.from_quat(tick["pose"][3:]).as_euler("xyz")[2])


def replay(attempt,source):
    run=Path(attempt["directory"])
    mission,ticks=run/"mission.json",run/"nav_truth.jsonl"
    doc=read(mission)
    nav,=[r for r in doc["navigation"] if r["phase"]=="mobile_to_pickup"]
    match=re.fullmatch(r"Forward preview or stop envelope left the clear corridor at (\[.*\])",nav["error"])
    if not match or not nav["path_map_clear"] or nav["status"]!="failed":
        raise ValueError("Need a checked native plan that failed only once live tracking began")
    xy=json.loads(match[1])
    with ticks.open() as f:
        rows=[json.loads(line) for line in f]
    nearest=min(range(len(rows)),key=lambda j:math.dist(xy,rows[j]["pose"][:2]))
    s=nav["reference"]
    body=doc["manifest"]
    tpath=run.parents[1]/"trial.json"
    target,=read(tpath)["trials"]
    guard=Path(target["guard"])
    cfg=Path(read(guard)["screening"])
    signed=read(cfg)
    route,=[r for r in signed["rows"] if r["pose_index"]==signed["selected_pose"]]
    ingress=route["ingress"]["selected"]
    if ingress["path"]!=s or signed["radius_m"]!=body["minimum_turning_radius_m"]:
        raise ValueError("The logged reference differs from its original checked route")
    model=ForwardArc(tuple(s[0]),ingress["arc_length_m"],ingress["curvature_m_inv"],signed["radius_m"])
    m=body["mobile_research"]["map"]
    grid=Grid.read(Path(m["research_yaml"]))
    hull=footprint_rectangle(m["footprint"],pad=signed["padding_m"])
    files=fingerprints([mission,ticks,tpath,guard,cfg,grid.path,grid.image_path,Path(__file__)])
    source |= files
    details=[]
    for i in range(max(0,nearest-3),min(len(rows),nearest+4)):
        t=rows[i]
        x,y=t["pose"][:2]
        yaw=position(t)
        q=t["measured_twist"]
        u=model.command([x,y],yaw,q)
        if u is None:
            raise ValueError("This trace already satisfied the original braking criterion")
        preview=preview_arc([x,y],yaw,*u)
        brake=braking_arc([x,y],yaw,*q)
        details.append(dict(log_line=i+1,sample_m=[x,y],yaw=yaw,sim_time=t["sim_time_sec"],observed_drive_enabled=t["permitted"],
             separation_from_veto_m=math.dist(xy,[x,y]),remaining_xy_m=math.dist([x,y],model.goal[:2]),
             progress_cross_yaw=model.project([x,y],yaw),command=list(u),twist=q,
             preview_footprint_veto=blocked_segment(grid,preview,hull),brake_footprint_veto=blocked_segment(grid,brake,hull),
             deviation_m=float(corridor_distances(preview,nav["path"]).max()),deviation_limit_m=CORRIDOR_M,
             can_park_after_braking=model.can_brake([x,y],yaw,q)))
    return dict(variant=attempt["variant"],requested_park=model.goal,logged_veto_xy=xy,nearest_line=nearest+1,
                reference_original_count=len(s),nearby_timestamps=details,scope="Sampled diagnostics, not exact control-rate replay.")


def run(path,output):
    cfg=read(path)
    require_hashes(cfg["inputs"])
    files=fingerprints([path])
    results=[replay(r,files) for r in cfg["rows"]]
    save(output,dict(rows=results,inputs=files,scope="Reruns the original occupied-cell and stop envelope on archived samples. "
         "Intermediate controller samples are not inferred from sparsely retained navigation logs."))
    print(json.dumps([dict(variant=r["variant"],nearest=r["nearby_timestamps"][
          next(i for i,t in enumerate(r["nearby_timestamps"]) if t["log_line"]==r["nearest_line"])]) for r in results]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.source,a.output)
