"""Screen independently registered parks against measured, coherent tracking residuals."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, braking_arc, corridor_distances, preview_arc
from .heldout_results import unique
from .joint_routes import arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .route_arc_control import ForwardArc
from .terminal_view_departure import END_SPEED_MPS, MIN_VX, SPEED_MARGIN_MPS, end_horizon


SCHEMA = "measured-route-residual-orchard-screen-v1"
STAGES = {"mobile_to_pickup":"ingress", "mobile_with_cargo":"egress"}
PROGRESS_BINS = .045
TERMINAL_WINDOW_M = .27


def controller(spec, radius):
    return ForwardArc(tuple(spec["path"][0]),spec["arc_length_m"],spec["curvature_m_inv"],radius)


def coordinates(model, tick):
    """Keep lateral, yaw and velocity residuals together; do not invent marginal corners."""
    x,y = tick["pose"][:2]
    yaw = float(Rotation.from_quat(tick["pose"][3:]).as_euler("xyz")[2])
    progress,lateral,heading = model.project((x,y),yaw)
    vx,wz = tick["measured_twist"]
    return dict(remaining_m=model.length-progress,lateral_m=lateral,heading_rad=heading,
                vx=vx,wz_residual=wz-vx*model.curvature)


def from_residual(model, measured):
    along = model.length-measured["remaining_m"]
    x,y,t = arc(model.start,model.curvature,along)
    side = measured["lateral_m"]
    xy = [x-side*math.sin(t),y+side*math.cos(t)]
    vx = measured["vx"]
    return xy,t+measured["heading_rad"],[vx,vx*model.curvature+measured["wz_residual"]]


def development(live):
    f = live/"audited"/"verified.json"
    v = live/"ingress_feedback.json"
    lock = live/"protocol.json"
    doc, vetoes, cfg = map(read,(f,v,lock))
    source_route = Path(cfg["route_file"])
    survey = read(source_route)
    station, = survey["rows"]
    models = {key:controller(station[key]["selected"],survey["radius_m"]) for key in STAGES.values()}
    known = {a["id"]:a for a in vetoes["rows"]}
    inputs = doc["inputs"]|vetoes["inputs"]|fingerprints([lock,f,v,source_route,Path(__file__)])
    require_hashes(inputs)
    residuals = {part:[] for part in models}
    stops = []
    for job in doc["rows"]:
        run = Path(job["run"])
        mission_path, nav_path = run/"mission.json", run/"nav_truth.jsonl"
        require_hashes({str(p):inputs[str(p)] for p in (mission_path,nav_path)})
        mission = read(mission_path)
        with nav_path.open() as stream:
            ticks = [json.loads(line) for line in stream]
        windows = [e for e in mission["events"] if e["event"]=="following"]
        for idx, e in enumerate(windows):
            kind = STAGES[e["phase"]]
            before = windows[idx+1]["sim_time"] if idx+1<len(windows) else math.inf
            buckets = {}
            for i,t in enumerate(ticks,1):
                if not (t["permitted"] and e["sim_time"]<=t["sim_time_sec"]<before):
                    continue
                d = coordinates(models[kind],t)
                r = d["remaining_m"]
                if not 0.<=r<=TERMINAL_WINDOW_M:
                    continue
                score = abs(d["lateral_m"])+.8*abs(d["heading_rad"])
                key = int(r/PROGRESS_BINS)
                if key not in buckets or score>buckets[key][0]:
                    buckets[key] = score,dict(d,id=job["id"],line=i,trace=str(nav_path),timing="permitted")
            residuals[kind].extend(row[1] for row in buckets.values())
        if job["id"] in known:
            for x in known[job["id"]]["samples"]:
                i = x["line"]
                d = coordinates(models["ingress"],ticks[i-1])
                residuals["ingress"].append(dict(d,id=job["id"],line=i,trace=str(nav_path),timing="around_veto"))
        parked = unique(mission["events"],"mobile_leg_observed",phase="mobile_to_pickup")
        if parked:
            if len(parked["actual_pose"])!=7:
                raise ValueError("No measured stop pose in shared frame")
            d = coordinates(models["ingress"],dict(pose=parked["actual_pose"],measured_twist=[0.,0.]))
            stops.append(dict(d,id=job["id"],source=str(mission_path)))
    if not all(residuals.values()) or not stops:
        raise ValueError("Both actual legs and registered measured stops are required")
    return residuals,stops,inputs


def sweep(grid,hull,model,registered,profile,part):
    path = np.asarray(registered)[:,:2]
    checks = []
    first = None
    for sample in profile:
        xy,yaw,twist = from_residual(model,sample)
        try:
            command = model.command(xy,yaw,twist)
        except ValueError:
            reason = "tracking_envelope"
        else:
            paths = [braking_arc(xy,yaw,*twist)]
            if command is not None:
                speed,wz = command
                length = None
                if part=="egress":
                    bounded = max(MIN_VX,min(END_SPEED_MPS,speed))
                    length = end_horizon(sample["remaining_m"],twist[0],bounded)
                    if length is not None:
                        wz *= bounded/speed
                        speed = bounded
                        high = max(abs(twist[0]),speed)+SPEED_MARGIN_MPS
                        paths.append(braking_arc(xy,yaw,high,high*wz/speed))
                paths.append(preview_arc(xy,yaw,speed,wz) if length is None else
                             preview_arc(xy,yaw,speed,wz,length=length))
            reason = None
            if any(float(corridor_distances(p,path).max())>CORRIDOR_M for p in paths):
                reason = "retained_reference_corridor"
            if any(blocked_segment(grid,p,hull) is not None for p in paths):
                reason = "measured_pose_swept_footprint"
        checks.append(reason)
        if reason and first is None:
            first = dict(reason=reason,source=sample,pose=[*xy,yaw])
    return dict(available=not any(checks),checked=len(checks),counts=Counter(c or "clear" for c in checks),first=first)


def full_stow(proof):
    common = proof["common_direction_ids"]
    if not common or not proof["whole_nominal"]["selected"] or len(proof["arrival_rechecks"])!=4:
        return False
    for scenario in proof["arrival_rechecks"]:
        good = {q["index"] for q in scenario["details"] if q.get("action") and q["proof"]["labels"]==[1,1,1,1]}
        if not set(common).issubset(good):
            raise ValueError("A supposedly common direction replaced the original stow qualification")
    return True


def screen(topology, reserve, live, old, output):
    residuals,stops,signed = development(live)
    prior = read(reserve)
    signed |= prior["inputs"]|fingerprints([reserve,*old])
    exposed = {j["tree"] for x in old for j in read(x)["jobs"]}
    cutoffs = {r["park"]:r for r in prior["rows"]}
    rows = []
    for layout in ("central_leader","open_v"):
        src = topology/"heldout_evaluation"/layout/"evaluation"
        cfg_path, report_path = src/"nominations.json", src/"verified.json"
        cfg, obs = map(read,(cfg_path,report_path))
        catalogue = Path(cfg["catalogue"])
        cat = read(catalogue)
        signed |= cfg["inputs"]|obs["inputs"]|cat["fingerprints"]|fingerprints([cfg_path,report_path,catalogue])
        hull = footprint_rectangle(cfg["footprint"],cfg["padding_m"])
        for tree in cfg["rows"]:
            for key,station in tree["parks"].items():
                p = obs["parks"][key]
                static = cutoffs[key]
                if (p["tree"]!=tree["tree"] or p["site"]!=tree["site"] or p["park"]!=station["park"] or
                        static["route_map"]!=station["route_map"]):
                    raise ValueError("Crossed tree, fruit or map in the source station")
                baseline = (p["robust_joint"] and
                            static["both_legs_clear_mm"]>=math.ceil(static["development_residual_example_mm"]))
                result = dict(key=key,tree=p["tree"],site=p["site"],park=station["park"],layout=layout,
                              catalogue=str(catalogue),arm_proof=p["arm_proof"],known_probe=p["tree"] in exposed,
                              previous_admitted=baseline,reserve_mm=static["both_legs_clear_mm"],
                              native_arm_pair=p["robust_arm_pair"],front_complete=p["all_views"],status="screened_out")
                rows.append(result)
                if not baseline:
                    continue
                proof = read(Path(p["arm_proof"]))
                require_hashes({p["arm_proof"]:signed[p["arm_proof"]]})
                if not full_stow(proof):
                    raise ValueError("Existing robust station failed its original complete chain")
                grid = Grid.read(Path(station["route_map"]))
                signed |= fingerprints([grid.path,grid.image_path])
                legs = {}
                detail = {}
                for part in STAGES.values():
                    spec = station[part]["selected"]
                    model = controller(spec,cfg["radius_m"])
                    legs[part] = spec
                    detail[part] = sweep(grid,hull,model,spec["path"],residuals[part],part)
                finish = controller(legs["ingress"],cfg["radius_m"])
                stopped = [grid.covers_footprint([*xy,yaw],hull) for xy,yaw,_ in
                           (from_residual(finish,v) for v in stops)]
                result.update(legs=legs,dynamic=detail,parked_profiles=stopped,common_stow=proof["common_direction_ids"],
                              usable_views=p["usable_views"],route_map=station["route_map"],radius_m=cfg["radius_m"],
                              status="admitted" if all(stopped) and all(q["available"] for q in detail.values()) else "pose_veto")
    require_hashes(signed)
    stats = {key:dict(parks=sum(r["status"]==key for r in rows),
                      trees=len({r["tree"] for r in rows if r["status"]==key}),
                      new_probe_trees=len({r["tree"] for r in rows if r["status"]==key and not r["known_probe"]}))
             for key in ("admitted","pose_veto","screened_out")}
    save(output,dict(schema=SCHEMA,inputs=signed,rows=rows,stats=stats,profiles=residuals,stops=stops,
         scope="Reproject actual same-orchard terminal samples onto other registered routes as a conservative "
               "sensitivity screen. This is not an observed drive or a guarantee about other terrain. "
               "Preserve the existing full-stow proofs; no native action scores are used for enrollment."))
    print(json.dumps(dict(poses={k:len(v) for k,v in residuals.items()},stops=len(stops),stats=stats,
                    fresh=[(r["tree"],r["key"]) for r in rows if r["status"]=="admitted" and not r["known_probe"]])),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("topology","reserve","live","output"):
        parser.add_argument("--"+f,required=True,type=lambda s:Path(s).resolve())
    parser.add_argument("--old",required=True,nargs="+",type=lambda s:Path(s).resolve())
    a = parser.parse_args()
    screen(a.topology,a.reserve,a.live,a.old,a.output)
