"""Latch the harmless simulator parking fixture before requiring sustained pose stillness."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

from scipy.spatial.transform import Rotation
import yaml

from . import orchard_mobile_reserved_parking as parking, orchard_physical_route as trial
from .approach_capture import fingerprints
from .full_orchard_braked_capture import WheelWitness
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid


def eligible(sample, goal, yaw_tolerance, occupancy, wood, footprint):
    body = sample["base_in_world"]
    speed, yaw_rate = sample["base_speed"], sample["base_yaw_rate"]
    if (len(body)!=7 or not all(map(math.isfinite,[speed,yaw_rate,*body])) or
            not 0. <= speed <= .022 or abs(yaw_rate) > .027 or abs(math.hypot(*body[3:])-1.)>1.e-4):
        return False
    roll,pitch,yaw = Rotation.from_quat(body[3:]).as_euler("xyz")
    planar = [*body[:2],float(yaw)]
    return (max(abs(roll),abs(pitch)) <= .15 and abs(math.remainder(yaw-goal[2],math.tau))<=yaw_tolerance and
            math.dist(planar[:2],goal[:2])<=trial.collect.MAX_REQUALIFIED_OFFSET_M and
            occupancy.covers_footprint(planar,footprint) and wood.covers_footprint(planar,footprint))


def run(args):
    import full_local as engine

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("94","1") or os.environ.get("ROS_DISCOVERY_SERVER"):
        raise RuntimeError("The fixed-joint stop protocol is a private Gazebo-only experiment")
    spec, sites = trial.collect.load_plan(args.plan)
    if len(sites)!=1:
        raise ValueError("Qualify the measured handoff on exactly one original parked fruit")
    route_stop = spec["legs"][0]["harvest"]["pose"]
    fruit = trial.physical.witnessed_reference(args.reference,args.bench)
    wood_data = read(fruit["wood"])
    occupancy = Grid.read(Path(spec["full_map"]))
    wood = replace(occupancy,pixels=occupancy.collision_projection(wood_data["vertices_in_world"],
                   wood_data["triangles"],WOOD_BAND)[0])
    nav = fruit["source"]/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    strict_still, fixture, park_guard, emit = trial.still.wait_still, parking.fixed, trial.collect.checked_park, trial.collect.save
    engaged = dict(arm=None, sustained=False)
    evidence = []

    def use_fixture(arm, enabled):
        if enabled and engaged["arm"] is arm and engaged["sustained"] and arm.parking_engaged:
            return
        result = fixture(arm, enabled)
        if not enabled and engaged["arm"] is arm:
            engaged.update(arm=None,sustained=False)
        return result

    def latch_and_verify(arm, deadline):
        if arm.parking_engaged:
            return strict_still(arm, deadline)
        if arm.report.get("physical_can") is not False or arm.transit_status is not True or not trial.collect.stowed_for_unload(engine,arm.joints):
            raise RuntimeError("No Gazebo parking handoff without the original arm transit restraint and stow")
        allowed_yaw = read(arm.scenario/"mission.json")["pickup_yaw_tolerance_rad"]
        path = args.output/trial.brake.TRACE
        chosen = None
        with path.open() as stream:
            brake = WheelWitness(stream)
            while time.monotonic()<deadline:
                now = arm.wait_observation()
                if time.monotonic()-arm.received>trial.still.MAX_SENSOR_GAP_S or not eligible(
                        now,route_stop,allowed_yaw,occupancy,wood,footprint):
                    continue
                stamp = arm.get_clock().now().nanoseconds/1.e9
                witness = brake.at_stop(stamp)
                try:
                    fixture(arm,True)
                except RuntimeError as error:
                    if str(error)!="Vehicle is moving" or arm.parking_engaged:
                        raise
                    continue
                chosen = dict(base_in_world=now["base_in_world"],speed_mps=now["base_speed"],
                              yaw_rate_radps=now["base_yaw_rate"],brake=witness,sim_sec=stamp)
                break
        if chosen is None:
            raise RuntimeError("No acceptable initial measured stop at which to latch the original fixture")
        engaged["arm"] = arm
        try:
            settled = strict_still(arm,time.monotonic()+trial.still.WAIT_WALL_S)
        except Exception:
            use_fixture(arm,False)
            raise
        engaged["sustained"] = True
        row = dict(before=chosen,after=settled["base_in_world"],held_at_least_s=trial.still.HOLD_S,
                   measured_source_stamp=settled["stamp"])
        evidence.append(row)
        arm.event("park_fixture_before_strict_hold_verified", **row)
        return settled

    def guard(engine, mission, goal, review):
        try:
            return park_guard(engine,mission,goal,review)
        except Exception:
            if engaged["arm"] is mission.harvester and mission.harvester.parking_engaged:
                use_fixture(mission.harvester,False)
            raise

    def signed(path,data):
        if path.name=="capture_protocol.json":
            data |= dict(inputs=data["inputs"]|fingerprints([Path(__file__),nav,occupancy.path,occupancy.image_path]),
                        parking_order="measured stopped chassis and brakes, original fixed joint, unchanged sustained hold, arm")
        return emit(path,data)

    with (patch.object(trial.still,"wait_still",latch_and_verify),patch.object(parking,"fixed",use_fixture),
          patch.object(trial.collect,"checked_park",guard),patch.object(trial.collect,"save",signed)):
        trial.run(args.plan,args.reference,args.bench,args.parked_proof,args.fixed,args.brake_plugin,args.output)
    if len(evidence)!=1 or engaged["arm"] is not None:
        raise RuntimeError("Complete route is missing the actual latched stop or subsequent release")
    save(args.output/"verified_stationary_handoff.json",dict(evidence=evidence,inputs=fingerprints([
        args.output/"verified_physical_route.json",args.output/"harvest.json",args.output/trial.brake.TRACE])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("plan","reference","bench","parked-proof","fixed","brake-plugin","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
