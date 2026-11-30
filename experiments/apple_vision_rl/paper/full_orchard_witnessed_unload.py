"""Recheck the same independently observed stop before simulation-only unloading."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import yaml

from . import full_orchard_collect as collect
from . import full_orchard_terminal_guard as terminal
from .approach_capture import fingerprints
from .full_orchard_departure_frontier import planar
from .joint_stations import WOOD_BAND, read
from .mobile_map import Grid


MAX_STILL_SHIFT_M = .03
MAX_STILL_YAW_RAD = .05
MAX_WITNESS_AGE_SEC = 8.
POLICY = "fresh settled proof against the same original braked park"


def difference(a, b):
    return math.dist(a[:2], b[:2]), abs(math.remainder(a[2]-b[2], math.tau))


def confirm(engine, mission, supplied, fields, footprint, original_parked):
    witness = next((r for r in reversed(mission.report["events"])
                    if r["event"] == "collection_wheel_brake_witness"), None)
    if witness is None:
        raise RuntimeError("Unloading requires a measured wheel-braked park first")
    nominal, previous = witness["requested_pose"], planar(witness["base_in_world"])
    if not any(difference(goal, supplied) == (0., 0.) for goal in (nominal, previous)):
        raise RuntimeError("Unloading cannot use a different park from the witnessed stop")
    grid, low_wood = fields
    try:
        observed = original_parked(engine, mission, nominal)
    except collect.ParkingPrecisionError as error:
        review = collect.requalify_park(error, mission.manifest, grid, footprint)
        if review is None:
            raise
        observed = error.observation
    else:
        review = None
    measured = planar(observed["base_in_world"])
    age = observed["drive_stamp_sec"]-witness["stamp"]
    translation, yaw = difference(previous, measured)
    if (not 0. <= age <= MAX_WITNESS_AGE_SEC or translation > MAX_STILL_SHIFT_M or yaw > MAX_STILL_YAW_RAD or
            not all(field.covers_footprint(measured, footprint) for field in fields)):
        raise RuntimeError("Unloading requires the same settled stop and a clear original footprint")
    position_error, yaw_error = difference(nominal, measured)
    mission.event("collection_unload_pose_verified", requested_pose=nominal, initial_stop=previous,
                  actual_pose=measured, witness_sim_sec=witness["stamp"], fresh_sim_sec=observed["drive_stamp_sec"],
                  shift_m=translation, yaw_shift_rad=yaw, nominal_error_m=position_error,
                  nominal_yaw_error_rad=yaw_error, requalified=review is not None)
    return observed if review is None else observed | dict(parking_review=review)


def run(plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Witnessed unloading is only for the private software collector")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    grid = Grid.read(Path(spec["full_map"]))
    raw = read(wood)
    low = replace(grid, pixels=grid.collision_projection(raw["vertices_in_world"], raw["triangles"], WOOD_BAND)[0])
    nav = Path(spec["source"])/"rdk/nav2.yaml"
    params = yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(params["footprint"])
    parked, unload, save_pick, save = collect.parked, collect.unload_tray, collect.save_pick, collect.save
    pins = fingerprints([Path(__file__), wood, nav, grid.path, grid.image_path])
    pending = None

    def guarded_unload(engine, mission, goal):
        nonlocal pending
        verified = None

        def sampled(e, m, requested):
            nonlocal verified
            verified = confirm(e, m, requested, (grid, low), footprint, parked)
            return verified

        # The existing operation still verifies the fixture, stow and tray cargo before deleting anything.
        with patch.object(collect, "parked", sampled):
            unload(engine, mission, goal)
        if verified is None:
            raise RuntimeError("Unloading did not take a fresh observed pose")
        pending = mission, verified

    def use_unload_pose(engine, mission, out, scene, site, model, park, obs, wood, chain, ingress):
        nonlocal pending
        if pending is not None:
            owner, refreshed = pending
            pending = None
            if owner is not mission or refreshed["drive_stamp_sec"] < obs["drive_stamp_sec"]:
                raise RuntimeError("Fresh unload evidence does not correspond to this harvest")
            obs = refreshed
        return save_pick(engine, mission, out, scene, site, model, park, obs, wood, chain, ingress)

    def signed_save(path, value):
        if path == output/"capture_protocol.json":
            value = value | dict(unload_park_policy=POLICY, inputs=value["inputs"] | pins)
        return save(path, value)

    with (patch.object(collect, "unload_tray", guarded_unload),
          patch.object(collect, "save_pick", use_unload_pose),
          patch.object(collect, "save", signed_save)):
        terminal.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "wood", "output", "fixed-plugin", "brake-plugin"):
        parser.add_argument("--"+name, type=lambda p: Path(p).resolve(), required=True)
    a = parser.parse_args()
    run(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
