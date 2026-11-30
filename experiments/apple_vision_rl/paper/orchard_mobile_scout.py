"""Run the frozen learned wrist policy between verified simulated drive legs."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import orchard_native_scout_choice as native
from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, braking_arc, corridor_distances, preview_arc
from .catalog import file_hash
from .chain_collect import mesh_cache
from .joint_routes import arc, leg
from .joint_stations import LEG_M, footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .route_arc_control import ForwardArc
from .terminal_stop import HEADING_RAD, POSITION_M, pose_error
from .terrain_replay import registered_mesh, support


SCHEMA = "terrain-screened-mobile-frozen-shared-scout-v79"
ROUTES = {"mobile_to_pickup":"ingress","mobile_with_cargo":"egress"}
SUPPORT_KEYS = ("front_crossfall_rad","rear_crossfall_rad","nonplanar_twist_rad","rise_rad")


def xy_yaw(pose):
    return [*pose[:2],float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])]


def path_samples(grid, hull, park, radius, sign):
    from .joint_routes import CURVATURE_FRACTION, CURVATURE_STEPS

    record = leg(grid,hull,park,radius,sign)
    n = math.ceil(LEG_M/record["maximum_sample_spacing_m"])
    rows=[]
    flags=[r["first_blocked_pose"] is None for r in record["options"]]
    for i,opt in enumerate(record["options"]):
        if not flags[i] or not 0<i<2*CURVATURE_STEPS or not (flags[i-1] and flags[i+1]):
            continue
        k=opt["curvature_m_inv"]
        if abs(k)>.90/radius or CURVATURE_FRACTION>=.90:
            raise ValueError("Route exceeds the native curvature envelope")
        way=[arc(park,k,sign*j*LEG_M/n) for j in range(n+1)]
        rows.append(dict(path=way if sign==1 else way[::-1],curvature_m_inv=k,arc_length_m=LEG_M))
    return rows


def best_ground_path(grid,hull,park,radius,sign,ground,offsets):
    results=[]
    for row in path_samples(grid,hull,park,radius,sign):
        path=row["path"]
        stride=max(1,round(.04/(row["arc_length_m"]/(len(path)-1))))
        at = path[::stride]+[path[-1]]
        try:
            wheels=[support(ground,offsets,*pose) for pose in at]
        except ValueError:
            continue
        peaks={k:max(abs(t[k]) for t in wheels) for k in SUPPORT_KEYS}
        score=max(peaks.values())
        results.append(row|dict(max_support=peaks,terrain_score=score,terrain_samples=len(wheels)))
    if not results:
        raise RuntimeError("No robust forward arc has map and four-wheel terrain coverage at this native park")
    chosen=min(results,key=lambda r:(round(r["terrain_score"],2),abs(r["curvature_m_inv"]),r["terrain_score"]))
    return dict(chosen=chosen,candidates=[{k:v for k,v in r.items() if k!="path"} for r in results])


def freeze(previous,map_protocol,root):
    from . import mobile_trial

    old, proof = previous/"protocol.json",previous/"verified_choice.json"
    native_cfg=read(old)
    prior=read(proof)
    if native_cfg.get("native_revision")!=native.REVISION or not all(
            q["available_both"] and q["native"]["stationary_complete"] for q in prior["rows"]):
        raise ValueError("Require the original two successful learned-to-native stationary conditions")
    m=read(map_protocol)
    cfg=read(Path(native_cfg["catalogue"]))
    source=Path(cfg["source"])
    grid=Grid.read(Path(m["full_map"]))
    installed=Grid.read(source/"rdk/map.yaml")
    clip=grid.verify_parent(installed)
    nav=source/"rdk/nav2.yaml"
    n=yaml.safe_load(nav.read_text())
    lookup=n["planner_server"]["ros__parameters"]["GridBased"]
    footprint=json.loads(n["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    if lookup["motion_model_for_search"]!="DUBIN" or footprint!=m["footprint"]:
        raise ValueError("Map projection and native vehicle do not share the same footprint and steering model")
    v,f=mesh_cache(source,Path(cfg["wood_cache"]))
    canvas,wood=grid.collision_projection(v,f,mobile_trial.WOOD_CONTACT_BAND)
    grid_with_wood=replace(grid,pixels=canvas)
    request=native_cfg["expected"]["base"]
    pose=xy_yaw(request)
    radius=lookup["minimum_turning_radius"]
    pad=m["padding_m"]
    hull=footprint_rectangle(footprint,pad=pad)
    terrain,ground,offsets=registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    roads={name:best_ground_path(grid_with_wood,hull,pose,radius,sign,ground,offsets)
           for name,sign in (("ingress",-1),("egress",1))}
    inputs=native_cfg["inputs"]|prior["inputs"]|cfg["fingerprints"]|fingerprints(
        [old,proof,map_protocol,grid.path,grid.image_path,installed.path,installed.image_path,nav,terrain,Path(__file__),
         Path(mobile_trial.__file__),Path(__file__).with_name("route_arc_control.py"),
         Path(__file__).with_name("terrain_replay.py"),Path(__file__).with_name("orchard_terrain_spawn_diagnostic.py")])
    require_hashes(inputs)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=inputs,stationary=str(old),profiles=native_cfg["roles"],
         minimum_turning_radius_m=radius,padding_m=pad,footprint=footprint,full_map=str(grid.path),crop=clip,
         terrain=str(terrain),wood_projection=wood,park=pose,paths=roads,
         selection="Map-clear paths and adjacent curvature, same settled stationary pose. "
                   "Rank finite support samples and tie-break by absolute curvature before behavior."))
    print(json.dumps(dict(park=pose,paths={k:{"pair":[v["chosen"]["path"][0],v["chosen"]["path"][-1]],
         "curvature":v["chosen"]["curvature_m_inv"],"support":v["chosen"]["max_support"]} for k,v in roads.items()})),
         flush=True)


def modelled_spawn(scene,args):
    from . import orchard_terrain_spawn_diagnostic as terrain

    world=scene/"world.sdf"
    node=ET.parse(world).find("world/model[@name='hil_ackermann']")
    staging=[float(x) for x in node.findtext("pose").split()]
    path, wheels=terrain.wheel_clearance(world,node,staging)
    reduction=staging[2]-terrain.corrected_height(wheels)
    if .045<=reduction<=terrain.LARGEST_CORRECTION_M and min(w["drop_m"] for w in wheels)>=.07:
        terrain.adjust(scene,args)
    else:
        if min(w["drop_m"] for w in wheels)<.004:
            raise RuntimeError("The original spawn would load a wheel into terrain")
        save(scene/"terrain_spawn.json",dict(before=staging,after=staging,wheels=wheels,correction_m=0.,
             inputs=fingerprints([world,path]),scope="Original altitude retained; no registered excess-drop correction."))


def drive(mission, phase, goal, cfg):
    from . import mobile_trial
    from sim_feedback import feedback_veto, transit_veto

    nav,arm=mission.navigator,mission.harvester
    stow=mobile_trial.STOW[:len(mobile_trial.JOINTS)]
    if (nav.active_goal is not None or arm.parking_engaged or arm.transit_status is not True or
            any(abs(arm.joints[j]-v)>.02 for j,v in zip(mobile_trial.JOINTS,stow,strict=True))):
        raise RuntimeError("Drive requires stowed measured joints and restrained fingers, with parking fixture off")
    spec=cfg["paths"][ROUTES[phase]]["chosen"]
    way=spec["path"]
    radius=cfg["minimum_turning_radius_m"]
    arc_model=ForwardArc(tuple(way[0]),spec["arc_length_m"],spec["curvature_m_inv"],radius)
    start=xy_yaw(arm.wait_observation()["base_in_world"])
    dist, heading=pose_error(start[:2],start[2],way[0])
    if dist>POSITION_M or heading>HEADING_RAD or math.dist(arc_model.goal,goal)>1e-8 or (
            radius!=mission.manifest["minimum_turning_radius_m"]):
        raise RuntimeError(f"Measured drive start or requested endpoint differs from the frozen leg: {start}")
    sub=([arc(arc_model.start,arc_model.curvature,f*arc_model.length) for f in (.33,.67)]
         if arc_model.curvature else [])
    pts=[*sub,goal]
    entry=dict(phase=phase,method=SCHEMA,status="planning",requested_goals=pts,reference=way)
    mission.report["navigation"].append(entry)
    mission.event("planning",phase=phase,attempt=1)
    nav.begin_route(pts)
    try:
        result=nav.plan(pts)
        native_poses=[]
        for p in result.poses:
            pos,q=p.pose.position,p.pose.orientation
            native_poses.append(xy_yaw([pos.x,pos.y,pos.z,q.x,q.y,q.z,q.w]))
        xy=[p[:2] for p in native_poses]
        length=sum(math.dist(a,b) for a,b in zip(xy,xy[1:]))
        info=mission.manifest["mobile_research"]["map"]
        grid=Grid.read(Path(info["research_yaml"]))
        hull=footprint_rectangle(cfg["footprint"],pad=cfg["padding_m"])
        if (len(native_poses)<2 or length>1.8*math.dist(start[:2],goal[:2])+.30 or
                math.dist(xy[-1],goal[:2])>POSITION_M):
            raise RuntimeError("Native Smac path is not an endpoint-matched short forward leg")
        blocked=blocked_segment(grid,native_poses,info["footprint"])
        delta=float(corridor_distances(way,native_poses).max())
        entry.update(path=xy,path_map_clear=blocked is None,first_blocked_pose=blocked,native_reference_gap_m=delta,
                     path_length_m=length,plan_endpoint=native_poses[-1])
        if blocked is not None or delta>CORRIDOR_M or blocked_segment(grid,way,hull) is not None:
            raise RuntimeError("The native plan and the screened forward arc do not share one clear corridor")
        entry["status"]="following"
        mission.event("following",phase=phase,method=SCHEMA,path_length_m=length)

        def safe(poses):
            return (float(corridor_distances(poses,native_poses).max())<=CORRIDOR_M and
                    blocked_segment(grid,poses,hull) is None)

        tick,clock=mission.bridge.sample()
        if clock<=0:
            raise RuntimeError("Arc following needs original simulator time")
        opened=max(clock,tick.stamp_ns+1 if tick else clock)
        previous=-1
        wall0=last_fresh=time.monotonic()
        deadline=mobile_trial.SimulationDeadline(40.,clock/1e9,wall0)
        counts=Counter()
        try:
            with mission.bridge.short_drive() as steer:
                while True:
                    tick,clock=mission.bridge.sample()
                    t=time.monotonic()
                    deadline.check(clock/1e9,t)
                    if t-last_fresh>.45 or t-wall0>65.:
                        raise TimeoutError("Arc tracking lost current measured feedback or exceeded its time limit")
                    veto=transit_veto(*mission.bridge.transit_feedback(),t,clock,stow)
                    if veto:
                        raise RuntimeError(f"Frozen mobile arm transit posture was lost: {veto}")
                    veto=feedback_veto(tick,clock,t,opened,previous)
                    if veto:
                        counts[veto]+=1
                        time.sleep(.008)
                        continue
                    previous,last_fresh=tick.stamp_ns,t
                    counts["accepted"]+=1
                    *xy,yaw=xy_yaw(tick.pose)
                    cmd=arc_model.command(xy,yaw,tick.twist)
                    if cmd is None or not safe(preview_arc(xy,yaw,*cmd)):
                        mission.bridge.permit(False)
                        if not arc_model.can_brake(xy,yaw,tick.twist) or not safe(braking_arc(xy,yaw,*tick.twist)):
                            raise RuntimeError(f"Guarded steering or braking would leave the checked corridor: {xy}")
                        mission.event("registered_arc_brake",phase=phase,xy=xy,yaw=yaw,twist=tick.twist,
                                      source_stamp_sec=tick.stamp_ns/1e9)
                        break
                    steer(*cmd)
        finally:
            entry["feedback_checks"]=dict(counts)
        entry.update(status="succeeded",termination="registered_arc_measured_brake")
        mission.event("navigation_completed",phase=phase)
    except Exception as error:
        entry.update(status="failed",error=str(error))
        mission.event("navigation_attempt_failed",phase=phase,error=str(error))
        raise
    finally:
        mission.bridge.permit(False)
        nav.stop()


def worker(root,profile,out):
    import full_local
    from agribot_hil_apple.harvest import FINGERS, JOINTS
    from . import mobile_trial
    from .contact_protocol import OPEN_M
    from .orchard_anchor_measured_handoff import actor_class
    from .orchard_cylindrical_center import load_fit
    from .orchard_matched_fixture_capture import twig_world
    from .stem_view_trial import light_private_world

    native.measured.isolated()
    protocol=root/"protocol.json"
    cfg=read(protocol)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA or profile not in cfg["profiles"]:
        raise ValueError("Run one signed mobile fixture condition")
    source=read(Path(cfg["stationary"]))
    exact=mobile_trial.prepare_mobile
    task=full_local.TaskHarvester
    optics=load_fit(Path(source["calibration"]))
    routine=native.actor(actor_class,source,profile,out,optics)

    class MeasuredTask(task):
        def __init__(self,*args,**kwargs):
            self.recent_joints=deque(maxlen=20)
            super().__init__(*args,**kwargs)

        def receive_joints(self,msg):
            super().receive_joints(msg)
            stamp=full_local.nsec(msg.header.stamp)
            if all(k in msg.name for k in JOINTS+FINGERS) and (
                    not self.recent_joints or stamp>self.recent_joints[-1][0]):
                self.recent_joints.append((stamp,[float(self.joints[k]) for k in JOINTS+FINGERS]))

    class Mission(mobile_trial.MobilePick):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.harvester.pick=self.timing_pick
            sha=self.harvester.policy.metadata["adapter_sha256"]
            if sha!=source["inputs"][source["adapter"]]:
                raise ValueError("Mobile native adapter differs from the parked trial")
            self.report["shared_scout_mobile"]=dict(sha256=file_hash(protocol),fixture=profile,
                                                    weights=source["weights"],physical_can=False)

        def make_pick(self,candidate):
            arm = self.harvester
            arm.fingers(OPEN_M)
            return routine(arm,candidate,arm.side,out/"whole_task")

        def navigate(self,phase,points):
            goal, = points
            drive(self,phase,goal,cfg)

    def prepare(data,args,scene):
        m,topics=exact(data,args,scene)
        body=read(scene/"rdk/mission.json")
        twig_world(scene/"world.sdf",source["physical_profiles"][profile])
        fruit,=body["pickup_stops"][0]["target_models"]
        light_private_world(scene/"world.sdf",fruit,source["job"])
        modelled_spawn(scene,args)
        return m,topics

    egress=cfg["paths"]["egress"]["chosen"]["path"][-1]
    ingress=cfg["paths"]["ingress"]["chosen"]["path"][0]
    argv=[sys.argv[0],"--catalog",source["catalogue"],"--chain",source["chain"],"--adapter",source["adapter"],
          "--output",str(out),"--site",source["job"]["site"],"--budget","14","--full-map",cfg["full_map"],
          "--overview-first","--ik-priority","--record-contacts","--wood-overlay","--verify-map-path",
          "--observed-egress","--predictive-egress-stop","--pregrasp-retry","--record-video",
          "--start",*map(str,ingress),"--park",*map(str,cfg["park"]),"--exit",*map(str,egress)]
    with ExitStack() as scope:
        for obj,name,value in ((sys,"argv",argv),(mobile_trial,"prepare_mobile",prepare),
                              (mobile_trial,"MobilePick",Mission),(full_local,"TaskHarvester",MeasuredTask)):
            scope.enter_context(patch.object(obj,name,value))
        mobile_trial.main()


def record(root,limit):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    chosen=[p for p in cfg["profiles"] if not (root/(p+".json")).is_file()]
    for profile in chosen[:limit]:
        out=root/profile
        args=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--profile",profile,"--output",str(out)]
        with out.with_suffix(".log").open("x") as log:
            ret=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False,
                               env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
        evidence=[p for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl",".npz",".mp4")]
        save(out.with_suffix(".json"),dict(profile=profile,process_exit=ret.returncode,argv=args,inputs=fingerprints(evidence)))
        print(json.dumps(dict(profile=profile,process_exit=ret.returncode)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for k in ("root","native","map","output"):
        parser.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    parser.add_argument("--profile",choices=native.SIDES)
    parser.add_argument("--limit",type=int,default=2)
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.native,a.map,a.root)
    elif a.command=="record":
        record(a.root,a.limit)
    else:
        worker(a.root,a.profile,a.output)
