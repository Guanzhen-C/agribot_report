"""Drive all stock orchard waypoints and capture physically verified fruit demonstrations."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import collect, native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment


SCHEMA = "motion-verified-original-23-waypoint-collection-v1"
DOMAIN = "94"
SITE = re.compile(r"(?:harvest_apple_[1-7]|background_[0-9]+)\Z")
WAYPOINT_RADIUS_M = .75
MIN_FREE_BYTES = 8 * 1024**3
UNLOAD_MODE = "simulation-only-after-verified-deposit"
MAX_BATCH_WITH_UNLOAD = 24
MAX_REQUALIFIED_OFFSET_M = .14
MAX_SKIPPABLE_STOP_OFFSET_M = .45
LEAD_IN_RANGE_M = (1.2, 3.)
REJOIN_FORWARD_M = (1.4, 3.5)
REJOIN_SIDE_M = .95
REJOIN_YAW_RAD = .20
FIXED_PARKING_LIBRARY = "libapple_research_fixed_parking.so"


class OptionalStopUnreached(Exception):
    """Exit the simulator's harvest leg before it replans away from the lane."""


class ParkingPrecisionError(RuntimeError):
    def __init__(self, observation, xy_error, yaw_error):
        super().__init__(f"Actual parking error is too large: XY {xy_error:.3f} m, yaw {yaw_error:.3f} rad")
        self.observation = observation
        self.xy_error = xy_error
        self.yaw_error = yaw_error

    def permits_route_continuation(self, manifest):
        return (self.xy_error <= 2.*manifest["pickup_position_tolerance_m"] and
                self.yaw_error <= 2.*manifest["pickup_yaw_tolerance_rad"])


def check_lead_in(lead, goal, grid, footprint):
    if len(lead) != 3 or len(goal) != 3 or not all(map(math.isfinite, [*lead, *goal])):
        raise ValueError("Expected finite lead-in x, y and yaw")
    gap = math.dist(lead[:2], goal[:2])
    if (not LEAD_IN_RANGE_M[0]-1e-6 <= gap <= LEAD_IN_RANGE_M[1]+1e-6 or
            abs(math.remainder(lead[2]-goal[2], math.tau)) > 1e-6 or
            math.dist(lead[:2], [goal[0]-gap*math.cos(goal[2]), goal[1]-gap*math.sin(goal[2])]) > 1e-6):
        raise ValueError("Lead-in must be a short, straight, forward approach to the original parking pose")
    if blocked_segment(grid, [lead, goal], footprint) is not None:
        raise ValueError("The original map does not clear the approach footprint")


def rejoin_displacement(park, rejoin):
    dx, dy = rejoin[0]-park[0], rejoin[1]-park[1]
    c, s = math.cos(park[2]), math.sin(park[2])
    return c*dx+s*dy, -s*dx+c*dy, abs(math.remainder(rejoin[2]-park[2], math.tau))


def check_rejoin(park, rejoin, grid, footprint):
    if len(rejoin) != 3 or len(park) != 3 or not all(map(math.isfinite, [*park, *rejoin])):
        raise ValueError("Expected finite original parking and lane rejoin poses")
    forward, side, yaw = rejoin_displacement(park, rejoin)
    if not (REJOIN_FORWARD_M[0] <= forward <= REJOIN_FORWARD_M[1] and
            abs(side) <= REJOIN_SIDE_M and yaw <= REJOIN_YAW_RAD):
        raise ValueError("A rejoin must be close and ahead in the direction of the same lane")
    if not grid.covers_footprint(rejoin, footprint):
        raise ValueError("The rejoin footprint is not free on the original map")


def load_plan(path, allow_unloading=False):
    spec = read(path)
    require_hashes(spec["inputs"])
    source = Path(spec["source"])
    original, _ = native.source_manifest(source)
    route = native.REPO/"ros2_ws/src"/original["fixed_route_source"]
    waypoints = [[float(row[k]) for k in ("x", "y", "yaw")]
                 for row in yaml.safe_load(route.read_text())["waypoints"]]
    start = [*original["spawn"][:2], original["spawn"][3]]
    full_map = native.REPO/"ros2_ws/src"/original["source_map"]
    if full_map.resolve() != Path(spec["full_map"]).resolve():
        raise ValueError("Use the original full orchard map")
    grid = Grid.read(full_map)
    grid.verify_parent(Grid.read(source/"rdk/map.yaml"))
    if any(leg["harvest"] and {"lead_in", "rejoin"} & leg["harvest"].keys() for leg in spec["legs"]):
        params = yaml.safe_load((source/"rdk/nav2.yaml").read_text())
        footprint = json.loads(params["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    order, sites, next_rejoin = [], [], None
    for leg in spec["legs"]:
        indexes = leg["passes"]
        goals = [waypoints[i-1] for i in indexes]
        order.extend(indexes)
        if next_rejoin is not None:
            goals.insert(0, next_rejoin)
        next_rejoin = None
        pickup = leg["harvest"]
        if pickup:
            if not pickup["sites"] or any(not SITE.fullmatch(site) for site in pickup["sites"]):
                raise ValueError("Use existing orchard fruit identities")
            sites.extend(pickup["sites"])
            if "lead_in" in pickup:
                if pickup["pose"] in goals or pickup["lead_in"] in waypoints:
                    raise ValueError("A lead-in cannot reorder the original waypoints")
                check_lead_in(pickup["lead_in"], pickup["pose"], grid, footprint)
                goals.append(pickup["lead_in"])
            if "rejoin" in pickup:
                next_rejoin = pickup["rejoin"]
                if next_rejoin in waypoints:
                    raise ValueError("A lane rejoin cannot duplicate a required waypoint")
                check_rejoin(pickup["pose"], next_rejoin, grid, footprint)
            if not goals or goals[-1] != pickup["pose"]:
                goals.append(pickup["pose"])
        if not goals or leg["goals"] != goals:
            raise ValueError("A leg changed the original waypoints or its registered stop")
    capacity = original["maximum_harvest_count"]
    maximum = MAX_BATCH_WITH_UNLOAD if allow_unloading and spec.get("unload_mode")==UNLOAD_MODE else capacity
    if (next_rejoin is not None or spec["local_only"] is not True or order != list(range(1,24)) or spec["pass_order"] != order or
            spec["fixed_waypoints"] != waypoints or spec["start"] != start or
            spec["legs"][-1]["goals"][-1] != waypoints[-1] or
            len(set(sites)) != len(sites) or not 1 <= len(sites) <= maximum):
        raise ValueError("Require the full fixed route and tray capacity or an explicit simulation unloading plan")
    return spec, sites


def ordered_passages(trace, waypoints, radius=WAYPOINT_RADIUS_M):
    found, cursor = [], 0
    for i, goal in enumerate(waypoints, 1):
        for at in range(cursor, len(trace)):
            row = trace[at]
            error = math.dist(row["pose"][:2], goal[:2])
            if error <= radius:
                found.append(dict(waypoint=i, sim_time_sec=row["sim_time_sec"], error_m=error))
                cursor = at+1
                break
        else:
            break
    return found


def stage(engine, source, scene, spec, sites, wood, chain):
    from orchard_data import paper_targets

    manifest = engine.prepare(source, scene, False, whole_task=True)
    path = scene/"world.sdf"
    doc = ET.parse(path)
    world = doc.find("world")
    expected = native.world(source/"world.sdf")
    raw = expected.find("model[@name='orchard_background_apples']/link")
    tree_bounds = [(min(a), max(a)) for a in zip(*read(wood)["vertices_in_world"])]
    model_for = {}
    for site in sites:
        number, = paper_targets(world, manifest, [site], tree_bounds)
        model = model_for[site] = f"harvest_apple_{number}"
        if site.startswith("background_"):
            apple = raw.find(f"visual[@name='{site}_apple']")
            body = world.find(f"model[@name='{model}']")
            if list(map(float, apple.findtext("pose").split())) != list(map(float, body.findtext("pose").split())):
                raise ValueError(f"Moved original fruit {site}")
            for part in ("apple", "stem"):
                raw.remove(raw.find(f"visual[@name='{site}_{part}']"))
    preserved = native.world(path)
    preserved[:] = [node for node in world if node.get("name") not in
                    {model_for[site] for site in sites if site.startswith("background_")}]
    if native.originals(expected) != native.originals(preserved, "hil_ackermann"):
        raise ValueError("The collection changed an unrelated original orchard asset")

    vehicle_base = world.find("model[@name='hil_ackermann']/link[@name='base_link']")
    vehicle_base.remove(vehicle_base.find("sensor[@name='apple_task_overview']"))
    engine.mount_overview(vehicle_base, engine.PAPER_OVERVIEW_POSE,
                          depth=any(p.get("overview_first") for p in chain.values()))
    doc.write(path, encoding="utf-8")
    manifest.update(fixed_route_points=spec["fixed_waypoints"], fixed_route_order=spec["pass_order"],
                    route_sequence=spec["pass_order"], finish=spec["fixed_waypoints"][-1],
                    pickup_stops=[dict(park=r["harvest"]["pose"],
                                       target_models=[model_for[s] for s in r["harvest"]["sites"]])
                                  for r in spec["legs"] if r["harvest"]],
                    task_overview_pose=list(engine.PAPER_OVERVIEW_POSE), campaign_scope=SCHEMA)
    (scene/"rdk/mission.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (scene/"rdk/arm_environment.json").unlink()
    return model_for


def read_trace(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def apply_simulation_tracking(path):
    profile = native.REPO/"ros2_ws/src/agribot_vehicle_description/config/ackermann_mppi_simulation.yaml"
    nav = yaml.safe_load(path.read_text())
    follow = nav["controller_server"]["ros__parameters"]["FollowPath"]
    if follow.get("motion_model")!="Ackermann" or "MPPIController" not in follow.get("plugin",""):
        raise ValueError("The stock Ackermann tracking profile requires the original controller")
    for key,value in yaml.safe_load(profile.read_text())["FollowPath"].items():
        if isinstance(value,dict):
            follow[key].update(value)
        else:
            follow[key] = value
    path.write_text(yaml.safe_dump(nav,sort_keys=False))
    return profile


def add_fixed_parking(path, plugin):
    if path.is_symlink() or plugin.name != FIXED_PARKING_LIBRARY or not plugin.is_file():
        raise ValueError("Expected a generated scene and the local research parking plug-in")
    doc = ET.parse(path)
    world = doc.find("world")
    if world.find("plugin[@name='collection_fixed_parking']") is not None:
        raise ValueError("Duplicate collection parking plug-in")
    ET.SubElement(world,"plugin",name="collection_fixed_parking",filename=str(plugin.resolve()))
    doc.write(path, encoding="utf-8")


def terminal_speed_limit(distance):
    if distance >= 1.8:
        return 0.
    return .08+.22*max(0.,distance-.70)/1.10


def route_navigator(base, slow_stop=False):
    class RouteNavigator(base):
        def follow(self, path, timeout=900.):
            from agribot_hil_apple.navigation import ControllerPathError

            try:
                return self._follow_with_terminal_limit(path,timeout)
            except ControllerPathError as error:
                park = getattr(self,"optional_stop",None)
                if self.active_goal is not None or park is None:
                    raise
                pose = self.pose.pose.pose.position
                if math.hypot(park[0]-pose.x,park[1]-pose.y) > MAX_SKIPPABLE_STOP_OFFSET_M:
                    raise
                self.stop()
                raise OptionalStopUnreached(str(error)) from error

        def _follow_with_terminal_limit(self, path, timeout):
            pos = [p.pose.position for p in path.poses]
            length = sum(math.hypot(b.x-a.x,b.y-a.y) for a,b in zip(pos,pos[1:]))
            timeout = max(timeout, 65.+length/.17)
            if not slow_stop:
                return super().follow(path,timeout=timeout)
            from nav2_msgs.msg import SpeedLimit

            if not hasattr(self,"station_speed"):
                self.station_speed = self.create_publisher(SpeedLimit,"/speed_limit",10)
            if not self.station_speed.get_subscription_count():
                raise RuntimeError("The private Nav2 controller did not subscribe to the terminal speed limit")
            target = pos[-1]

            def publish(speed):
                message = SpeedLimit(percentage=False,speed_limit=speed)
                message.header.stamp = self.get_clock().now().to_msg()
                self.station_speed.publish(message)

            def adjust():
                pose = self.pose.pose.pose.position
                publish(terminal_speed_limit(math.hypot(target.x-pose.x,target.y-pose.y)))

            adjust()
            timer = self.create_timer(.20,adjust)
            try:
                return super().follow(path,timeout=timeout)
            finally:
                self.destroy_timer(timer)
                if self.active_goal is None:
                    publish(0.)

    return RouteNavigator


def parked(engine, mission, park=None):
    if park is None:
        mission.wait_sim(2.)
    arm = mission.harvester
    obs = arm.wait_observation()
    base = obs["base_in_world"]
    sample, _ = mission.bridge.sample()
    # LinkStates has no ROS timestamp. The observer and the odometry use different clocks.
    if (sample is None or not np.isfinite([*base,*sample.pose,*sample.twist,sample.received_at,arm.received]).all() or
            time.monotonic()-sample.received_at > .50 or
            abs(sample.received_at-arm.received) > .50 or math.dist(sample.pose[:3],base[:3]) > .03 or
            mission.bridge.allowed or
            abs(sample.twist[0]) > .035 or abs(sample.twist[1]) > .05):
        raise RuntimeError("Require fresh stopped vehicle feedback with drive disabled")
    observation = obs | {"drive_stamp_sec":sample.stamp_ns/1e9}
    if park is not None:
        roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
        error, angle = math.dist(base[:2], park[:2]), abs(math.remainder(yaw-park[2], math.tau))
        if max(abs(roll),abs(pitch)) > .15:
            raise RuntimeError("Actual parking tilt is too large to manipulate or resume the route")
        if error > mission.manifest["pickup_position_tolerance_m"] or angle > mission.manifest["pickup_yaw_tolerance_rad"]:
            raise ParkingPrecisionError(observation,error,angle)
    return observation


def refuse_pick(mission, site, leg, error):
    details = dict(site=site,error=str(error),leg=leg)
    if isinstance(error,ParkingPrecisionError):
        details.update(xy_error_m=error.xy_error,yaw_error_rad=error.yaw_error,
                       actual_base_in_world=error.observation["base_in_world"])
    mission.report["refused"].append(details)
    mission.event("collection_pick_refused",**details)


def requalify_park(error, manifest, grid, footprint):
    if error.xy_error > MAX_REQUALIFIED_OFFSET_M or error.yaw_error > manifest["pickup_yaw_tolerance_rad"]:
        return None
    base = error.observation["base_in_world"]
    yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
    pose = [*base[:2],yaw]
    if not grid.covers_footprint(pose,footprint):
        return None
    return dict(actual_pose=pose,nominal_error_m=error.xy_error,nominal_yaw_error_rad=error.yaw_error,
                source="measured stopped pose with clear footprint; arm must still pass its own checks")


def can_leave_optional_stop(observation, goal, grid, footprint):
    base = observation["base_in_world"]
    roll,pitch,yaw = map(float,Rotation.from_quat(base[3:]).as_euler("xyz"))
    return (math.dist(base[:2],goal[:2]) <= MAX_SKIPPABLE_STOP_OFFSET_M and max(abs(roll),abs(pitch)) <= .15 and
            abs(math.remainder(yaw-goal[2],math.tau)) <= .35 and grid.covers_footprint([*base[:2],yaw],footprint))


def can_skip_pickup(error, goal, manifest, can_leave):
    return can_leave(error.observation,goal) if can_leave is not None else error.permits_route_continuation(manifest)


def checked_park(engine, mission, goal, review):
    try:
        return parked(engine,mission,goal)
    except ParkingPrecisionError as error:
        verified = review(error,mission.manifest) if review is not None else None
        if verified is None:
            raise
        mission.event("collection_park_requalified",nominal_pose=goal,**verified)
        return error.observation|dict(parking_review=verified)


def save_pick(engine, mission, out, scene, site, model, park, obs, wood, chain, ingress):
    arm = mission.harvester
    folder = out/"episodes"/site
    folder.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(out).free < MIN_FREE_BYTES:
        raise RuntimeError("Stop before exhausting the data volume")
    mesh = engine.local_wood_mesh(native.world(scene/"world.sdf"), wood, obs["base_in_world"])
    save(folder/"arm_environment.json", mesh)
    geometry = scene/"rdk/arm_environment.json"
    shutil.copyfile(folder/"arm_environment.json", geometry)
    armed_manifest = arm.task_manifest
    arm.task_manifest = armed_manifest | dict(paper_target_site=site, paper_context_site=None,
                                             paper_chain=chain, pickup_stops=[dict(park=park, target_models=[model])])
    start = len(arm.report["events"])
    begun = list(arm.report["harvested"])
    arm.event("paper_parking_observed", requested_xy_yaw=park, base_in_world=obs["base_in_world"],
              source="actual drive and settling", sim_stamp=obs["drive_stamp_sec"])
    if not arm.parking_engaged:
        arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        engine.WholePick(arm, frozenset([model]), "left", folder/"whole_task").run()
        if arm.report["harvested"] != [*begun, model]:
            raise RuntimeError("The verified stop did not collect precisely the expected fruit")
        arm.transit_hold(True)
        manifest_file, harvest_file = folder/"mission.json", folder/"harvest.json"
        save(manifest_file,dict(status="demonstration_captured", harvested=[model], manifest=arm.task_manifest))
        save(harvest_file,dict(harvested=[model], events=arm.report["events"][start:]))
        result = collect.verified_episode(folder, site, 0)
        events = read(harvest_file)["events"]
        touch = native.event(events, "stem_contacts_confirmed", model=model)
        if any(not any(f"{model}::fruit::grasp_stem" in pair for _, pair in touch["contacts"][str(i)]) for i in (1,2)):
            raise RuntimeError("Both fingers must confirm the same fruit stem")
        evidence = dict(result, site=site, model=model, drive=ingress, parking_review=obs.get("parking_review"),
                        inputs=fingerprints([manifest_file,harvest_file,folder/"arm_environment.json",Path(result["data"])]))
        save(folder/"accepted.json", evidence)
        return evidence
    finally:
        arm.task_manifest = armed_manifest
        if arm.parking_engaged and not arm.report.get("held_fruit"):
            arm.parking_fixture(False)


def cargo_positions(obs, models):
    rotation = Rotation.from_quat(obs["base_in_world"][3:]).inv()
    origin = np.asarray(obs["base_in_world"][:3])
    fruits = {r["model"]:r for r in obs["fruits"]}
    cargo = []
    for model in models:
        if model not in fruits:
            cargo.append(dict(model=model, center_in_base=None, inside_tray=False))
            continue
        fruit = fruits[model]
        center = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0.,0.,-.032])
        x,y,z = map(float,rotation.apply(center-origin))
        cargo.append(dict(model=model,center_in_base=[x,y,z],inside_tray=-.15<x<.03 and abs(y)<.14 and .22<z<.32))
    return cargo


def stowed_for_unload(engine, positions):
    names = (*engine.JOINTS,*engine.FINGERS)
    return all(name in positions and
               abs(positions[name]-wanted) <= (.0005 if name in engine.FINGERS else .02)
               for name,wanted in zip(names,engine.STOW,strict=True))


def unload_tray(engine, mission, park):
    from gazebo_msgs.srv import DeleteEntity
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene, PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene

    arm = mission.harvester
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1") or mission.report["physical_can"] is not False:
        raise RuntimeError("Never unload models outside the private simulator")
    obs = parked(engine,mission,park)
    if (arm.report.get("held_fruit") or not arm.parking_engaged or arm.transit_status is not True or
            not stowed_for_unload(engine,arm.joints)):
        raise RuntimeError("Tray unloading requires witnessed parking, stow and no held fruit")
    cargo = cargo_positions(obs,arm.report["harvested"])
    accepted = {r["model"]:r["site"] for r in mission.report["captures"]}
    if (len(cargo)!=mission.manifest["maximum_harvest_count"] or
            any(not r["inside_tray"] or r["model"] not in accepted for r in cargo)):
        raise RuntimeError("Only confirmed captures visibly retained in the full tray may be unloaded")
    components = PlanningSceneComponents(components=PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
    def attached_models():
        response = arm.call('/get_planning_scene',GetPlanningScene,GetPlanningScene.Request(components=components))
        return {item.object.id:item.link_name for item in response.scene.robot_state.attached_collision_objects}

    links = attached_models()
    if any(links.get(r["model"])!="base_link" for r in cargo):
        raise RuntimeError("The arm planning scene does not confirm these items as tray cargo")
    for r in cargo:
        model = r["model"]
        result = arm.call('/delete_entity',DeleteEntity,DeleteEntity.Request(name=model))
        if not result.success:
            raise RuntimeError(f"Simulation could not unload {model}: {result.status_message}")
        detach = PlanningScene()
        item = CollisionObject(id=model,operation=CollisionObject.REMOVE)
        detach.robot_state.attached_collision_objects = [AttachedCollisionObject(link_name="base_link",object=item)]
        arm.apply_scene(detach)
        discard = PlanningScene()
        discard.world.collision_objects = [item]
        arm.apply_scene(discard)
        if model in {f["model"] for f in arm.wait_observation()["fruits"]} or model in attached_models():
            raise RuntimeError(f"Removal from the simulated tray or planning scene is not witnessed for {model}")
        arm.report["harvested"].remove(model)
        event = r|dict(site=accepted[model],mode=UNLOAD_MODE,parked_pose=obs["base_in_world"])
        mission.report.setdefault("unloads",[]).append(event)
        mission.event("collection_simulation_unloaded",**event)


def collect_route(engine, mission, spec, scene, out, models, wood, chains, allow_unloading=False,
                  review=None, can_leave=None):
    from agribot_hil_apple.mission import validate_finish_position

    nav, arm = mission.navigator, mission.harvester
    nav.wait_ready(timeout=90.)
    for server in ("planner_server", "controller_server"):
        nav.wait_active(server)
    origin = arm.wait_observation()["base_in_world"]
    if math.dist(origin[:2], spec["start"][:2]) > .25:
        raise RuntimeError("Full collection must start at the original orchard start")
    mission.report.update(status="running", executed=True, initial_observed_base=origin, captures=[], refused=[])
    mission.save()
    arm.transit_hold(True)
    limits = {"goal_checker.xy_goal_tolerance": mission.manifest["pickup_position_tolerance_m"],
              "goal_checker.yaw_goal_tolerance": mission.manifest["pickup_yaw_tolerance_rad"],
              "FollowPath.GoalAngleCritic.enabled": True, "FollowPath.PathAlignCritic.use_path_orientations": True}
    trace_path = out/"nav_truth.jsonl"
    for number, leg in enumerate(spec["legs"],1):
        opened, _ = mission.bridge.sample()
        if opened is None:
            raise RuntimeError("Missing real odometry before route leg")
        pickup = leg["harvest"]
        phase = f"collection_{number:03d}"
        profile = limits if pickup else {"goal_checker.xy_goal_tolerance": mission.manifest["return_position_tolerance_m"]*.9}
        nav.optional_stop = pickup["pose"] if pickup and can_leave is not None else None
        park_error = None
        try:
            mission.navigate_profile(phase, leg["goals"], "/controller_server", profile)
        except OptionalStopUnreached as error:
            obs = parked(engine,mission)
            if not pickup or can_leave is None or not can_leave(obs,pickup["pose"]):
                raise
            park_error = error
            if mission.report.get("navigation"):
                mission.report["navigation"][-1].update(status="optional_stop_unreached",error=str(error))
            mission.event("collection_optional_stop_unreached",phase=phase,actual_base_in_world=obs["base_in_world"],
                          planned_park=pickup["pose"],error=str(error))
        finally:
            nav.optional_stop = None
        if not park_error:
            try:
                obs = checked_park(engine,mission,pickup["pose"] if pickup else None,review)
            except ParkingPrecisionError as error:
                if pickup is None or not can_skip_pickup(error,pickup["pose"],mission.manifest,can_leave):
                    raise
                park_error,obs = error,error.observation
        rows = [r for r in read_trace(trace_path) if opened.stamp_ns/1e9 < r["sim_time_sec"] <= obs["drive_stamp_sec"]]
        traveled = sum(math.dist(a["pose"][:2], b["pose"][:2]) for a,b in zip(rows,rows[1:]))
        hits = ordered_passages(rows, [spec["fixed_waypoints"][i-1] for i in leg["passes"]])
        if (not rows or traveled < .25 or not any(r["permitted"] for r in rows) or
                len(hits) != len(leg["passes"])):
            raise RuntimeError(f"The executed leg {number} lacks motion or ordered waypoint evidence")
        ingress = dict(leg=number, sim_window=[opened.stamp_ns/1e9, obs["drive_stamp_sec"]], traveled_m=traveled,
                       waypoints=[h | dict(waypoint=i) for i,h in zip(leg["passes"],hits,strict=True)])
        mission.event("collection_leg_verified", **ingress)
        if pickup:
            if park_error:
                for site in pickup["sites"]:
                    refuse_pick(mission,site,number,park_error)
                continue
            arm.parking_fixture(True)
            for index,site in enumerate(pickup["sites"]):
                if index:
                    try:
                        obs = checked_park(engine,mission,pickup["pose"],review)
                    except ParkingPrecisionError as error:
                        if not can_skip_pickup(error,pickup["pose"],mission.manifest,can_leave):
                            raise
                        for remaining in pickup["sites"][index:]:
                            refuse_pick(mission,remaining,number,error)
                        break
                if len(arm.report["harvested"])>=mission.manifest["maximum_harvest_count"]:
                    if not allow_unloading:
                        raise RuntimeError("Cannot pick beyond physical tray capacity")
                    if not arm.parking_engaged:
                        obs = checked_park(engine,mission,pickup["pose"],review)
                        arm.parking_fixture(True)
                    retained_pose = obs.get("parking_review",{}).get("actual_pose",pickup["pose"])
                    unload_tray(engine,mission,retained_pose)
                try:
                    data = save_pick(engine,mission,out,scene,site,models[site],pickup["pose"],obs,wood,chains.get(site),ingress)
                except (RuntimeError, ValueError, TimeoutError) as error:
                    refuse_pick(mission,site,number,error)
                    arm.wait_observation()
                    if (arm.report.get("held_fruit") or arm.parking_engaged or
                            any(abs(arm.joints[k]-v)>.02 for k,v in zip(engine.JOINTS,engine.STOW))):
                        raise
                    arm.transit_hold(True)
                else:
                    mission.report["captures"].append(data)
                    mission.event("collection_pick_verified", site=site, model=models[site], episode=data["data"])
    final = obs["base_in_world"]
    error = math.dist(final[:2], spec["fixed_waypoints"][-1][:2])
    validate_finish_position(error, mission.manifest["return_position_tolerance_m"])
    cargo = cargo_positions(obs,arm.report["harvested"])
    mission.report.update(status="complete_route", final_cargo=cargo, final_position_error_m=error,
                          full_route=True, harvest_retained=bool(cargo) and not mission.report.get("unloads") and
                          all(r["inside_tray"] for r in cargo))
    mission.save()


def run(plan, wood, out, chain_manifest=None, simulation_tracking=False, allow_unloading=False,
        review_parks=False, slow_stop=False, fixed_parking_plugin=None):
    import full_local as engine
    import rclpy

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1"):
        raise RuntimeError("Use the private software-only domain 94")
    spec, sites = load_plan(plan,allow_unloading)
    if allow_unloading and spec.get("unload_mode")!=UNLOAD_MODE:
        raise ValueError("Simulation unloading must be recorded in the approved pass")
    extra = read(chain_manifest)["manifest"] if chain_manifest else {}
    chains = {extra["paper_target_site"]:extra["paper_chain"]} if extra else {}
    out.mkdir(parents=True, exist_ok=False)
    scene, source = out/"scene", Path(spec["source"])
    models = stage(engine,source,scene,spec,sites,wood,chains)
    authority = out/"capture_protocol.json"
    archived_code = out/"collector_source.py"
    shutil.copyfile(Path(__file__), archived_code)
    nav_file = scene/"rdk/nav2.yaml"
    inputs = [plan, wood, scene/"world.sdf", scene/"rdk/mission.json", archived_code, nav_file]
    review = can_leave = None
    if review_parks:
        grid = Grid.read(Path(spec["full_map"]))
        params = yaml.safe_load(nav_file.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
        footprint = json.loads(params["footprint"])
        review = partial(requalify_park,grid=grid,footprint=footprint)
        can_leave = partial(can_leave_optional_stop,grid=grid,footprint=footprint)
        inputs.extend([grid.path,grid.image_path])
    if simulation_tracking:
        inputs.append(apply_simulation_tracking(nav_file))
    if chain_manifest:
        inputs.extend([chain_manifest, Path(extra["paper_chain"]["weights"])])
    if fixed_parking_plugin is not None:
        from . import orchard_mobile_reserved_parking as parking

        add_fixed_parking(scene/"world.sdf",fixed_parking_plugin)
        parking_source = Path(parking.__file__)
        inputs.extend([fixed_parking_plugin, parking_source, parking_source.parent/"sim_parking/fixed_parking.cpp"])
    save(authority,dict(schema=SCHEMA, plan=str(plan), tray_capacity=3, model_for=models,
                        simulation_tracking=simulation_tracking,
                        unload_mode=UNLOAD_MODE if allow_unloading else None,
                        measured_stop_review=review_parks,
                        terminal_speed_limiter=slow_stop,
                        fixed_parking_plugin=str(fixed_parking_plugin) if fixed_parking_plugin else None,
                        inputs=spec["inputs"]|fingerprints(inputs)))
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    trace_path = out/"nav_truth.jsonl"

    with collect.simulation_slot(), ExitStack() as stack:
        rclpy.init(args=["--ros-args","-r","/fastlivo_rtk/ready:=/apple_rl/base/ready",
                         "-r","/fastlivo_rtk/odometry:=/apple_rl/base/map_pose"])
        stack.callback(rclpy.try_shutdown)
        if fixed_parking_plugin is not None:
            stack.enter_context(patch.object(engine.Harvester,"parking_fixture",parking.fixed))
        with patch.object(engine,"gazebo",partial(engine.gazebo,factory=allow_unloading)):
            engine.start_stack(stack,scene,out,False,map_file=Path(spec["full_map"]))
        trace = stack.enter_context(trace_path.open("x",buffering=1))
        bridge = stack.enter_context(engine.navigation_bridge(trace))
        with patch.object(engine,"Navigator",route_navigator(engine.Navigator,slow_stop)):
            mission = engine.LocalMission(scene/"rdk",out,bridge,None,0.,"left")
        try:
            collect_route(engine,mission,spec,scene,out,models,wood,chains,allow_unloading,review,can_leave)
        except Exception as error:
            mission.report.update(status="failed", error=str(error))
            mission.event("collection_failed", error=str(error))
            raise
        finally:
            mission.close()
    final = read(out/"mission.json")
    require_hashes(read(authority)["inputs"])
    save(out/"verified_collection.json",dict(schema=SCHEMA,status=final["status"],full_route=final["full_route"],
         harvest_retained=final["harvest_retained"], captures=final["captures"],refused=final["refused"],
         unloads=final.get("unloads",[]),
         inputs=fingerprints([authority,trace_path,out/"mission.json"])))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan","wood","output","chain-manifest"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k!="chain-manifest")
    p.add_argument("--simulation-tracking",action="store_true",help="Use the stock Car0 simulation MPPI profile")
    p.add_argument("--simulation-unloading",action="store_true",help="Unload physically confirmed cargo only in the private simulator")
    p.add_argument("--simulation-review-parks",action="store_true",help="Separately requalify narrowly missed stops in the simulator")
    p.add_argument("--simulation-slow-stop",action="store_true",help="Decelerate only on final simulated controller approaches")
    p.add_argument("--fixed-parking-plugin",type=lambda s:Path(s).resolve(),
                   help="Use the local research fixed joint without changing observed stop limits")
    a = p.parse_args()
    run(a.plan,a.wood,a.output,a.chain_manifest,a.simulation_tracking,a.simulation_unloading,
        a.simulation_review_parks,a.simulation_slow_stop,a.fixed_parking_plugin)
