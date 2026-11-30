"""Prevent post-stop travel from invalidating the original-route slow capture."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from scipy.spatial.transform import Rotation
import yaml

from . import full_orchard_collect as collect, full_orchard_retimed_campaign as campaign
from . import full_orchard_retimed_capture as slow, full_orchard_retimed_header_capture as header
from .approach_capture import fingerprints
from .joint_stations import WOOD_BAND, read
from .mobile_map import Grid


END_GOAL_TOLERANCE = .110
MAX_REAPPROACH_M = .45
LONG_HOLD_S = 2.05


def correction_allowed(observed, target, original_tolerance, grids, footprint):
    base = observed["base_in_world"]
    distance = math.dist(base[:2], target[:2])
    if distance <= original_tolerance:
        return False
    roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
    if (not original_tolerance < distance <= MAX_REAPPROACH_M or max(abs(roll), abs(pitch)) > .15
            or not all(field.covers_footprint([*base[:2], float(yaw)], footprint) for field in grids)):
        raise RuntimeError("Terminal drift is outside the registered short collision-checked reapproach")
    return True


def run_capture(plan, wood, output, fixed_plugin, brake_plugin):
    from nav2_msgs.msg import SpeedLimit

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("The terminal speed correction is only for the software-only research domain")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    final_goals = spec["legs"][-1]["goals"]
    if spec["legs"][-1]["harvest"] or final_goals[-1] != spec["fixed_waypoints"][-1]:
        raise ValueError("Keep the exact original return goal")
    stock = Grid.read(Path(spec["full_map"]))
    forest = read(wood)
    low = replace(stock, pixels=stock.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)[0])
    nav = Path(spec["source"])/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    make, drive, save = collect.route_navigator, collect.collect_route, collect.save
    pins = fingerprints([Path(__file__), nav, wood, stock.path, stock.image_path])

    def navigator(base, _):
        inherited = make(base, True)

        class FinalSpeed(inherited):
            final_approach = False

            def _follow_with_terminal_limit(self, path, timeout):
                if self.final_approach:
                    return super()._follow_with_terminal_limit(path, timeout)
                pos = [p.pose.position for p in path.poses]
                length = sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(pos, pos[1:]))
                return base.follow(self, path, timeout=max(timeout, 65.+length/.17))

        return FinalSpeed

    def route(engine, mission, *args, **kwargs):
        controller = mission.navigator
        controller.station_speed = controller.create_publisher(SpeedLimit, "/speed_limit", 10)
        old = mission.navigate_profile

        def profile(phase, points, server, values):
            if points != final_goals:
                return old(phase, points, server, values)
            parameters = values | {"goal_checker.xy_goal_tolerance": min(END_GOAL_TOLERANCE, values["goal_checker.xy_goal_tolerance"])}
            controller.final_approach = True
            try:
                old(phase, points, server, parameters)
                observed = collect.parked(engine, mission)
                tolerance = mission.manifest["return_position_tolerance_m"]
                error = math.dist(observed["base_in_world"][:2], points[-1][:2])
                mission.event("collection_terminal_first_settle", observed_error_m=error, tolerance_m=tolerance)
                if correction_allowed(observed, points[-1], tolerance, (stock, low), footprint):
                    old(phase+"_same_endpoint_retry", [points[-1]], server, parameters)
            finally:
                controller.final_approach = False

        with patch.object(mission, "navigate_profile", profile):
            return drive(engine, mission, *args, **kwargs)

    def protocol(path, value):
        if path == output/"capture_protocol.json":
            value = value | dict(inputs=value["inputs"] | pins, terminal_profile=dict(goal_tolerance_m=END_GOAL_TOLERANCE,
                original_endpoint=final_goals[-1], max_single_reapproach_m=MAX_REAPPROACH_M, measured_dwell_s=LONG_HOLD_S))
        return save(path, value)

    with (patch.object(collect, "route_navigator", navigator), patch.object(collect, "collect_route", route),
          patch.object(collect, "save", protocol), patch.object(slow, "HOLD_S", LONG_HOLD_S)):
        header.capture(plan, wood, output, fixed_plugin, brake_plugin)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    path = lambda v: Path(v).resolve()
    source.add_argument("--plan", type=path)
    source.add_argument("--frontier", type=path)
    for name in ("wood", "output", "fixed-plugin", "brake-plugin"):
        p.add_argument("--"+name, type=path, required=True)
    for name in ("snapshot", "coverage", "fixed"):
        p.add_argument("--"+name, type=path)
    a = p.parse_args()
    if a.plan:
        return run_capture(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
    if not (a.snapshot and a.coverage and a.fixed):
        p.error("The campaign requires --snapshot, --coverage and --fixed")
    command, audit = campaign.isolated_command, campaign.dense_witness

    def launch(module, domain, options):
        if module != "full_orchard_retimed_capture" or domain != 94:
            raise RuntimeError("Use the isolated original orchard replay only")
        return command("full_orchard_retimed_final", domain, options)

    def recover(folder, proof):
        accepted = audit(folder, proof)
        if accepted:
            header.verify_source_holds(folder, accepted)
            with (folder/"retimed_dwell.jsonl").open() as handle:
                for row in map(json.loads, handle):
                    if row["site"] in accepted and (row["rows"][-1]["joint_header_ns"]-row["rows"][0]["joint_header_ns"])/1.e9 < LONG_HOLD_S:
                        raise ValueError("An extra continuous close window does not have the required raw hold")
        return accepted

    with (patch.object(campaign, "isolated_command", launch), patch.object(campaign, "dense_witness", recover)):
        campaign.run(a)


if __name__ == "__main__":
    main()
