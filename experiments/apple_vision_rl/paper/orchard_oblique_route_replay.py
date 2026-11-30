"""Replay only the recorded samples bracketing mobile ingress preview failures."""

import argparse
import json
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, LOOKAHEAD_M, braking_arc, corridor_distances, preview_arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_oblique_mobile import out_path
from .route_arc_control import ForwardArc


PREFIX = "Forward preview or stop envelope left the clear corridor at "
BRACKET_M = .020


def evidence(grid, hull, native, model, xy, yaw, twist):
    proj = model.project(xy,yaw)
    remaining = model.length-proj[0]
    action = model.command(xy,yaw,twist)

    def conflict(path):
        gap = float(corridor_distances(path,native).max())
        first = blocked_segment(grid,path,hull)
        short = None if first is None else model.length-model.project(first[:2],first[2])[0]
        return dict(clear=(first is None and gap<=CORRIDOR_M),first_blocked=first,
                    corridor_distance_m=gap,blocked_remaining_m=short)

    value = dict(path_remaining_m=remaining,lateral_m=proj[1],heading_rad=proj[2],
                 can_brake_at_endpoint=model.can_brake(xy,yaw,twist),command=action,
                 brake=conflict(braking_arc(xy,yaw,*twist)))
    if action is not None:
        value |= dict(preview=conflict(preview_arc(xy,yaw,*action)),
                      to_endpoint=conflict(preview_arc(xy,yaw,*action,length=min(LOOKAHEAD_M,max(0.,remaining)))))
    return value


def bracket(run, entry, routes, signed):
    mission = read(run/"mission.json")
    path = run/"nav_truth.jsonl"
    reported = json.loads(entry["error"].removeprefix(PREFIX))
    meta = mission["manifest"]["mobile_research"]["map"]
    grid = Grid.read(Path(meta["research_yaml"]))
    hull = footprint_rectangle(meta["footprint"],routes["padding_m"])
    route = routes["rows"][0]["ingress"]["selected"]
    model = ForwardArc(tuple(route["path"][0]),route["arc_length_m"],route["curvature_m_inv"],routes["radius_m"])
    if route["path"]!=entry["reference"]:
        raise ValueError("A different geometry drove into the veto")
    before, after = None,None
    with path.open() as stream:
        for i,line in enumerate(stream,1):
            tick = json.loads(line)
            xy = tick["pose"][:2]
            if math.dist(xy,reported)>BRACKET_M:
                continue
            if tick["permitted"]:
                before, after = (i,tick),None
            elif before is not None:
                after = (i,tick)
                break
    rows = []
    for label, item in (("last_permitted",before),("first_not_permitted",after)):
        if item is None:
            continue
        i,tick = item
        pose = tick["pose"]
        yaw = float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])
        rows.append(dict(kind=label,line=i,stamp_s=tick["sim_time_sec"],sample_distance_m=math.dist(pose[:2],reported),
                         measured_xy=pose[:2],measured_yaw=yaw,measured_twist=tick["measured_twist"]) |
                    evidence(grid,hull,entry["path"],model,pose[:2],yaw,tick["measured_twist"]))
    signed |= fingerprints([path,run/"mission.json",grid.path,grid.image_path])
    return dict(run=str(run),phase=entry["phase"],reported_failure_xy=reported,samples=rows,
                exact_pose_seen=any(r["sample_distance_m"]<=1e-6 for r in rows))


def analyse(root, output):
    lock = root/"protocol.json"
    cfg = read(lock)
    routes = Path(cfg["route_file"])
    signed = cfg["inputs"]|fingerprints([lock,routes,Path(__file__)])
    require_hashes(signed)
    cert = read(routes)
    rows = []
    for job in cfg["jobs"]:
        out = out_path(job)
        if not out.with_suffix(".exit.json").is_file():
            raise ValueError("Finish all registered episodes before inspecting route vetoes")
        h = out/"mission.json"
        if not h.is_file():
            continue
        for entry in read(h)["navigation"]:
            if (entry["phase"]=="mobile_to_pickup" and entry["status"]=="failed" and
                    entry.get("error","").startswith(PREFIX)):
                rows.append(dict(id=job["id"],role=job["role"])|bracket(out,entry,cert,signed))
    save(output,dict(inputs=signed,rows=rows,scope="Raw sampled neighbours, not an assertion that the "
         "controller callback was saved or that actual physical contact occurred. No coordinate/path changed."))
    print(json.dumps([{k:r[k] for k in ("id","phase","exact_pose_seen")} |
                     dict(samples=[(s["line"],s.get("preview",{}).get("blocked_remaining_m"))
                                   for s in r["samples"]]) for r in rows]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    analyse(a.root,a.output)
