"""Controlled tracking follow-up after a native short-leg stop failure."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from sim_feedback import feedback_veto, transit_veto
from . import mobile_trial, stem_axis_mobile, stem_transport_centered, stem_transport_mobile
from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, braking_arc, corridor_distances, preview_arc
from .joint_routes import SCHEMA, arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .route_arc_control import ForwardArc
from .terminal_stop import HEADING_RAD, POSITION_M, pose_error


FOLLOWUP = "native-smac-guarded-arc-followup-v1"
LEGS = {"mobile_to_pickup":"ingress", "mobile_with_cargo":"egress"}


def register(protocol, screening, baseline, output):
    old, screen, mission = read(protocol), read(screening), read(baseline/"mission.json")
    plan_path = Path(old["plan"])
    require_hashes(old["inputs"] | screen["inputs"])
    if screen["schema"]!=SCHEMA or str(screening) not in old["inputs"]:
        raise ValueError("Tracking follow-up must reuse the selected station and frozen endpoints")
    entry, = mission["navigation"]
    if (mission["stem_alignment_study"]["plan_sha256"]!=fingerprints([plan_path])[str(plan_path)] or
            entry["phase"]!="mobile_to_pickup" or entry.get("path_map_clear") is not True or
            entry.get("status")!="failed" or mission["status"]!="failed"):
        raise ValueError("Native baseline must be the failed control, with a map-cleared plan")
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(schema=FOLLOWUP,centering=str(protocol),screening=str(screening),
         inputs=fingerprints([protocol,screening,plan_path,baseline/"mission.json",baseline/"nav_truth.jsonl",
              Path(__file__),Path(__file__).with_name("route_arc_control.py"),Path(__file__).with_name("run_joint_route_exec.sh")]),
         scope="Exploratory post-native diagnostic. Same station, active cameras, weights, contact and cargo criteria."))


def measured_pose(observation):
    x,y = observation[:2]
    yaw = float(Rotation.from_quat(observation[3:]).as_euler("xyz")[2])
    return [x,y,yaw]


def execute(protocol, output):
    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID")) != ("1","96"):
        raise RuntimeError("The registered arc follower requires the private software simulation")
    cfg = read(protocol)
    require_hashes(cfg["inputs"])
    centering, survey = read(Path(cfg["centering"])),read(Path(cfg["screening"]))
    require_hashes(centering["inputs"] | survey["inputs"])
    if cfg["schema"]!=FOLLOWUP or centering["schema"]!=stem_transport_centered.SCHEMA:
        raise ValueError("Wrong registered tracking follow-up")
    row, = [r for r in survey["rows"] if r["pose_index"]==survey["selected_pose"]]
    references = {phase:row[key]["selected"] for phase,key in LEGS.items()}
    original = mobile_trial.MobilePick

    class GuardedPick(original):
        def navigate(self, phase, points):
            nav,arm = self.navigator,self.harvester
            stow = mobile_trial.STOW[:len(mobile_trial.JOINTS)]
            if (nav.active_goal is not None or arm.parking_engaged or arm.transit_status is not True or
                    any(abs(arm.joints[j]-value)>.02 for j,value in zip(mobile_trial.JOINTS,stow,strict=True))):
                raise RuntimeError("Arc controller is not authorized with this arm/drive state")
            spec = references[phase]
            way = spec["path"]
            radius = survey["radius_m"]
            goal, = points
            model = ForwardArc(tuple(way[0]),spec["arc_length_m"],spec["curvature_m_inv"],radius)
            start = measured_pose(arm.wait_observation()["base_in_world"])
            distance, heading = pose_error(start[:2],start[2],way[0])
            if (distance>POSITION_M or heading>HEADING_RAD or math.dist(model.goal,goal)>1e-8 or
                    radius!=self.manifest["minimum_turning_radius_m"]):
                raise RuntimeError("Actual start or requested goal does not match the registered route")
            intermediate = [arc(model.start,model.curvature,.33*model.length),
                            arc(model.start,model.curvature,.67*model.length)] if model.curvature else []
            goals = [*intermediate,goal]
            entry = dict(method=FOLLOWUP,phase=phase,status="planning",requested_goals=goals,reference=way)
            self.report["navigation"].append(entry)
            self.event("planning",phase=phase,attempt=1)
            nav.begin_route(goals)
            try:
                path = nav.plan(goals)
                native = [[p.pose.position.x,p.pose.position.y,float(Rotation.from_quat(
                          [p.pose.orientation.x,p.pose.orientation.y,p.pose.orientation.z,p.pose.orientation.w]
                          ).as_euler("xyz")[2])] for p in path.poses]
                xy = [p[:2] for p in native]
                length = sum(math.dist(a,b) for a,b in zip(xy,xy[1:]))
                direct = math.dist(start[:2],goal[:2])
                if len(native)<2 or length>1.8*direct+.30:
                    raise RuntimeError("Native Smac route would require a long detour")
                info = self.manifest["mobile_research"]["map"]
                grid = Grid.read(Path(info["research_yaml"]))
                hull = footprint_rectangle(info["footprint"],pad=survey["padding_m"])
                blocked = blocked_segment(grid,native,info["footprint"])
                delta = float(corridor_distances(way,native).max())
                entry.update(path=xy,path_length_m=length,plan_endpoint=native[-1],native_reference_gap_m=delta,
                             path_map_clear=blocked is None,first_blocked_pose=blocked)
                if blocked is not None or delta>CORRIDOR_M or blocked_segment(grid,way,hull) is not None:
                    raise RuntimeError("Registered route and native Smac path do not share a clear corridor")
                entry["status"] = "following"
                self.event("following",phase=phase,path_length_m=length,method=FOLLOWUP)
                self.track(phase,model,stow,grid,hull,native,entry)
                entry.update(status="succeeded",termination="registered_arc_measured_brake")
                self.event("navigation_completed",phase=phase)
            except Exception as error:
                entry.update(status="failed",error=str(error))
                self.event("navigation_attempt_failed",phase=phase,error=str(error))
                raise
            finally:
                self.bridge.permit(False)
                nav.stop()

        def track(self, phase, model, stow, grid, hull, native, entry):
            def clearance(poses):
                return (float(corridor_distances(poses,native).max())<=CORRIDOR_M and
                        blocked_segment(grid,poses,hull) is None)

            tick, clock = self.bridge.sample()
            if clock<=0:
                raise RuntimeError("Arc following needs a valid Gazebo clock")
            started = max(clock,tick.stamp_ns+1 if tick else clock)
            wall_start = last_fresh = time.monotonic()
            deadline = mobile_trial.SimulationDeadline(40.,clock/1e9,wall_start)
            previous,counts = -1,Counter()
            try:
                with self.bridge.short_drive() as steer:
                    while True:
                        tick, clock = self.bridge.sample()
                        wall = time.monotonic()
                        deadline.check(clock/1e9,wall)
                        if wall-last_fresh>.45 or wall-wall_start>65.:
                            raise TimeoutError("Arc tracking lost fresh feedback or timed out")
                        veto = transit_veto(*self.bridge.transit_feedback(),wall,clock,stow)
                        if veto:
                            raise RuntimeError(f"Arc monitoring rejected arm transit: {veto}")
                        veto = feedback_veto(tick,clock,wall,started,previous)
                        if veto:
                            counts[veto]+=1
                            time.sleep(.008)
                            continue
                        previous,last_fresh = tick.stamp_ns,wall
                        counts["accepted"]+=1
                        *xy,yaw = measured_pose(tick.pose)
                        cmd = model.command(xy,yaw,tick.twist)
                        safe = cmd is not None and clearance(preview_arc(xy,yaw,*cmd))
                        if not safe:
                            self.bridge.permit(False)
                            if not model.can_brake(xy,yaw,tick.twist) or not clearance(braking_arc(xy,yaw,*tick.twist)):
                                raise RuntimeError(f"Forward preview or stop envelope left the clear corridor at {xy}")
                            self.event("registered_arc_brake",phase=phase,xy=xy,yaw=yaw,twist=tick.twist,
                                       source_stamp_sec=tick.stamp_ns/1e9)
                            return
                        steer(*cmd)
            finally:
                entry["feedback_checks"] = dict(counts)

    plan = Path(centering["plan"])
    route, = read(plan)["routes"]
    orig_roll, orig_shift = stem_transport_mobile.TrackedRollout,stem_axis_mobile.displacement
    try:
        mobile_trial.MobilePick = GuardedPick
        stem_transport_mobile.TrackedRollout = stem_transport_centered.CenteredRollout
        stem_axis_mobile.displacement = stem_transport_centered.centered
        stem_transport_mobile.run(plan,Path(centering["fit"]),route,"temporal",output)
    finally:
        mobile_trial.MobilePick = original
        stem_transport_mobile.TrackedRollout,stem_axis_mobile.displacement = orig_roll,orig_shift


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run"))
    for name in ("protocol","screening","baseline","output"):
        p.add_argument("--"+name,type=lambda value: Path(value).resolve(),required=name in ("protocol","output"))
    a = p.parse_args()
    if a.action=="register" and a.screening and a.baseline:
        register(a.protocol,a.screening,a.baseline,a.output)
    elif a.action=="run":
        execute(a.protocol,a.output)
    else:
        p.error("Registration requires both the geometry screen and the native control")


if __name__=="__main__":
    main()
