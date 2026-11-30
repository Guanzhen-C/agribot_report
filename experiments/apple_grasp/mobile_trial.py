"""Drive a private orchard harvest into and out of a screened station."""

from dataclasses import replace
from itertools import chain, product
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
from scipy.spatial.transform import Rotation

from agribot_hil_apple.harvest import FINGERS, JOINTS, STOW
from agribot_hil_apple.manual_orchard_scene import OrchardBranches, swept_footprint
from agribot_vehicle_config_tools.model import footprint
from experiments.apple_vision_rl.paper.cargo_curve import LOOKAHEAD_M
from experiments.apple_vision_rl.paper.fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M
from experiments.apple_vision_rl.paper.full_orchard_collect import cargo_positions
from experiments.apple_vision_rl.paper.joint_routes import arc, leg
from experiments.apple_vision_rl.paper.joint_stations import footprint_rectangle
from experiments.apple_vision_rl.paper.mobile_map import Grid
from experiments.apple_vision_rl.paper.terrain_replay import registered_mesh, support
from experiments.apple_vision_rl.paper.terminal_stop import HEADING_RAD, POSITION_M, pose_error
from experiments.orbot_baseline.audit_rehang_access import (
    EXTRA_CLEARANCE_M, free_padding, reverse_ingress, wood_grid,
)
from experiments.orbot_baseline.mobile_station import StationDriver, monitor_chassis


TRACKING_RESERVE_M = .035
STATION_FRUIT_RADIUS_M = .10


def registered_fruit(source, site, station):
    if station is not None:
        return np.asarray(station["branch"]) - [0., 0., station["stem_length_m"] + RADIAL_APPLE_M]
    world = ET.parse(source / "world.sdf").find("world")
    if site.startswith("background_"):
        pose = world.findtext(f"model[@name='orchard_background_apples']/link/visual[@name='{site}_apple']/pose")
    else:
        pose = world.findtext(f"model[@name='{site}']/pose")
    if pose is None:
        raise ValueError(f"No registered orchard station for {site}")
    return np.fromstring(pose, sep=" ")[:3] - [0., 0., RADIAL_APPLE_M]


def nearby_parks(reference, fruit):
    x, y, heading = reference
    xs, ys = fruit[:2]
    mx, my, _ = LITE6_SHOULDER
    parks = []
    samples = ([x + .025 * i, y + .025 * j, k * math.pi / 36]
               for i, j, k in product(range(-22, 33), range(-22, 33), range(-36, 36)))
    for park in chain((reference,), samples):
        px, py, yaw = park
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = xs - px, ys - py
        forward, side = c * dx + s * dy, -s * dx + c * dy
        bearing = math.atan2(side, forward)
        shoulder_xy = math.hypot(forward - mx, side - my)
        if shoulder_xy < .585 and abs(bearing) <= 1.40:
            preference = (shoulder_xy + .055 * abs(bearing) + .75 * math.hypot(px - x, py - y)
                          + .04 * abs(math.remainder(yaw - heading, math.tau)))
            parks.append((preference, park, shoulder_xy, bearing))
    return sorted(parks, key=lambda row: (row[1] != reference, row[0]))


def grade_terrain(ground, wheels, park, curvature, length, *, direction=-1):
    samples = [support(ground, wheels, *arc(park, curvature, distance))
               for distance in np.linspace(0., direction * length, math.ceil(length / .025) + 1)]
    slopes = ("front_crossfall_rad", "rear_crossfall_rad", "nonplanar_twist_rad", "rise_rad")
    peak = max(abs(row[key]) for row in samples for key in slopes)
    wheel_heights = [row["wheel_ground_m"] for row in samples]
    change = float(np.abs(np.diff(wheel_heights, axis=0)).max())
    return dict(peak_support_angle_rad=peak, max_wheel_height_step_m=change)


def checked_route(grid, hull, radius, reference, fruit, ground, wheels, rank, *, route_choices=False,
                  search_parks=False):
    padded = footprint_rectangle(hull, EXTRA_CLEARANCE_M)
    reserved = footprint_rectangle(hull, EXTRA_CLEARANCE_M + TRACKING_RESERVE_M)
    routes = []
    for _, park, shoulder_xy, bearing in nearby_parks(reference, fruit):
        if any(math.dist(park[:2], item["pose"][:2]) < .08 and
               abs(math.remainder(park[2] - item["pose"][2], math.tau)) < .15 for item in routes):
            continue
        if not grid.covers_footprint(park, padded):
            continue
        try:
            support_at_park = support(ground, wheels, *park)
        except ValueError:
            continue
        base_height = float(np.mean(support_at_park["wheel_ground_m"])) + .071
        reach = math.hypot(shoulder_xy, fruit[2] - base_height - LITE6_SHOULDER[2])
        if reach >= .59:
            continue
        candidates = []
        for length in (1.15, 1.40, 1.65):
            screened = leg(grid, padded, park, radius, -1, length)
            options = screened["options"]
            for i, option in enumerate(options[1:-1], 1):
                if any(row["first_blocked_pose"] is not None for row in options[i-1:i+2]):
                    continue
                curvature = option["curvature_m_inv"]
                # Keep the measured controller's steering preview clear through both stops.
                extensions = (arc(park, curvature, distance) for distance in
                              (-length - LOOKAHEAD_M, -length - LOOKAHEAD_M / 2,
                               LOOKAHEAD_M / 2, LOOKAHEAD_M))
                if any(not grid.covers_footprint(pose, padded) for pose in extensions):
                    continue
                try:
                    terrain = grade_terrain(ground, wheels, park, curvature, length)
                except ValueError:
                    continue
                steps = math.ceil(length / screened["maximum_sample_spacing_m"])
                path = [arc(park, curvature, -length * j / steps) for j in range(steps, -1, -1)]
                if math.dist(path[0][:2], park[:2]) < 1.:
                    continue
                reserve_fraction = sum(grid.covers_footprint(pose, reserved) for pose in path[::4]) / len(path[::4])
                risk = (terrain["peak_support_angle_rad"] + 10 * terrain["max_wheel_height_step_m"]
                        + .30 * (1. - reserve_fraction))
                candidates.append((risk, abs(curvature), dict(path=path, curvature_m_inv=curvature,
                                  arc_length_m=length, terrain=terrain, tracking_reserve_fraction=reserve_fraction)))
        if not candidates:
            continue
        clearance = free_padding(grid, hull, park)
        ordered = sorted(candidates, key=lambda item: item[:2])
        for risk, _, approach in ordered[:3 if route_choices else 1]:
            score = (risk + reach + .06 * abs(bearing) + .35 * math.dist(park[:2], reference[:2])
                     + 1.25 * max(0., .15 - clearance))
            routes.append(dict(pose=park, score=score, nominal_shoulder_range_m=reach,
                               nominal_bearing_rad=bearing, extra_clearance_m=clearance,
                               approach=approach, exit=reverse_ingress(approach)))
        if (park == reference and rank == 0 and not search_parks) or len(routes) >= 24:
            break
    return sorted(routes, key=lambda row: (row["pose"] != reference, row["score"]))


def restrain_for_drive(arm):
    if arm.report.get("held_fruit"):
        raise RuntimeError("Driving requires verified release of the gripped fruit")
    arm.wait_observation()
    if any(abs(arm.joints.get(name, math.inf) - value) >= .0004
           for name, value in zip(FINGERS, STOW[len(JOINTS):], strict=True)):
        arm.fingers(STOW[-1])
    arm.transit_hold(True)
    arm.wait_observation()


def shorter_exit(route, length, grid, hull):
    if not 1. <= length <= route["arc_length_m"]:
        raise ValueError("The exit must stop inside the existing screened lane")
    steps = math.ceil((len(route["path"])-1) * length / route["arc_length_m"])
    start = route["path"][0]
    sign = -1 if route["direction"] == "reverse" else 1
    path = [arc(start, sign * route["curvature_m_inv"], sign * length * i / steps) for i in range(steps+1)]
    padded = footprint_rectangle(hull, EXTRA_CLEARANCE_M)
    if any(not grid.covers_footprint(pose, padded) for pose in path):
        raise RuntimeError("The shortened exit lost the original chassis clearance")
    return route | dict(path=path, arc_length_m=length, original_arc_length_m=route["arc_length_m"])


def through_routes(grid, hull, radius, reference, fruit, ground, wheels, exit_distance, excluded):
    """Search for by-pass parking poses that leave usable forward corridors."""
    padded = footprint_rectangle(hull, EXTRA_CLEARANCE_M)
    reserved = footprint_rectangle(hull, EXTRA_CLEARANCE_M + TRACKING_RESERVE_M)
    curvature_samples = [.89 * i / (4 * radius) for i in (0, -1, 1, -2, 2, -3, 3, -4, 4)]
    seen = set()
    routes = []
    length = max(1.15, exit_distance or 1.15)
    for _, park, shoulder_xy, bearing in nearby_parks(reference, fruit):
        cell = tuple(round(value / step) for value, step in zip(park, (.075, .075, .105), strict=True))
        if cell in seen:
            continue
        seen.add(cell)
        if not grid.covers_footprint(park, padded):
            continue
        if not any(all(grid.covers_footprint(arc(park, k, s), padded)
                       for s in np.linspace(.18, length + LOOKAHEAD_M, 8)) for k in curvature_samples):
            continue
        parts = []
        for sign, extent in ((-1, 1.15), (1, length)):
            report = leg(grid, padded, park, radius, sign, extent)["selected"]
            if not report or not report["adjacent_curvatures_clear"]:
                break
            k = report["curvature_m_inv"]
            if not all(grid.covers_footprint(arc(park, k, s), padded)
                       for s in (-.5 * sign * LOOKAHEAD_M, sign * (extent + LOOKAHEAD_M))):
                break
            try:
                terrain = grade_terrain(ground, wheels, park, k, extent, direction=sign)
            except ValueError:
                break
            fraction = sum(grid.covers_footprint(p, reserved) for p in report["path"]) / len(report["path"])
            parts.append(report | {"direction": "forward", "terrain": terrain,
                                   "tracking_reserve_fraction": fraction})
        if len(parts) != 2:
            continue
        approach, departure = parts
        if any(row.get("direction", "reverse") == "forward"
               and np.allclose(park, row["park"], rtol=0., atol=1.e-5)
               and abs(departure["curvature_m_inv"] - row["curvature"]) < 1.e-6 for row in excluded):
            continue
        try:
            base_height = float(np.mean(support(ground, wheels, *park)["wheel_ground_m"])) + .071
            if exit_distance is not None:
                departure = shorter_exit(departure, exit_distance, grid, hull)
        except (RuntimeError, ValueError):
            continue
        reach = math.hypot(shoulder_xy, fruit[2] - base_height - LITE6_SHOULDER[2])
        if reach >= .59:
            continue
        clearance = free_padding(grid, hull, park)
        risk = sum(.5 * (row["terrain"]["peak_support_angle_rad"] + 10 * row["terrain"]["max_wheel_height_step_m"]
                           + .30 * (1. - row["tracking_reserve_fraction"])) for row in parts)
        routes.append(dict(pose=park, score=risk + reach + .06 * abs(bearing)
                           + .35 * math.dist(park[:2], reference[:2]) + 1.25 * max(0., .15 - clearance),
                           nominal_shoulder_range_m=reach, nominal_bearing_rad=bearing,
                           extra_clearance_m=clearance, approach=approach, exit=departure))
        if len(routes) >= 6:
            break
    return sorted(routes, key=lambda row: row["score"])


class MobileStation:
    def __init__(self, map_path, rank, *, reverse_speed_m_s=.045, exit_distance=None):
        self.map_path, self.rank = map_path, rank
        self.reverse_speed_m_s = reverse_speed_m_s
        self.exit_distance = exit_distance

    def plan(self, source, reference, site, station, out, *, agent=None):
        original_map = Grid.read(self.map_path)
        crop = original_map.crop_route([reference], out / "mobile_map", margin=4.)
        grid = Grid.read(Path(crop["research_yaml"]))
        grid = wood_grid(grid, OrchardBranches(source / "world.sdf"), reference)
        ground_path, ground, wheels = registered_mesh(source / "world.sdf", source / "vehicle.sdf")
        xy = np.asarray(reference[:2])
        nearby = ((ground.maximum >= xy-4.) & (ground.minimum <= xy+4.)).all(axis=1)
        ground = replace(ground, **{name: getattr(ground, name)[nearby] for name in
                                   ("origins", "triangles", "inverses", "minimum", "maximum")})
        config = Path(get_package_share_directory("agribot_vehicle_description"))
        vehicle = json.loads((config / "generated/ackermann_current/vehicle_config.json").read_text())
        model = ET.parse(source / "vehicle.sdf").find("model")
        drive = model.find("plugin[@name='ackermann_drive']")
        wheelbase = float(drive.findtext("wheelbase"))
        steering = float(drive.findtext("max_steering_angle"))
        radius = wheelbase / math.tan(steering)
        inside_wheel_angle = math.atan2(wheelbase, radius - float(drive.findtext("front_track_width")) / 2)
        hull = swept_footprint(footprint(vehicle | {"implements": []}), vehicle["geometry"], inside_wheel_angle)
        self.registered_center_world = registered_fruit(source, site, station)
        excluded = [] if agent is None else [row for row in agent.route_failures if row["site"] == site]
        routes = checked_route(grid, hull, radius, reference, self.registered_center_world, ground, wheels, self.rank,
                               route_choices=agent is not None, search_parks=bool(excluded))
        self.audit = dict(map=crop["research_yaml"], local_grid_center=reference, footprint=hull,
                          turn_radius_m=radius)
        if agent is None:
            self.route = routes[self.rank] if self.rank < len(routes) else None
            if self.route is not None and self.exit_distance is not None:
                self.route = self.route | {"exit": shorter_exit(self.route["exit"], self.exit_distance, grid, hull)}
        else:
            checked = []
            for route in routes:
                if any(row.get("direction", "reverse") == "reverse"
                       and np.allclose(route["pose"], row["park"], rtol=0., atol=1.e-5)
                       and abs(route["exit"]["curvature_m_inv"] - row["curvature"]) < 1.e-6 for row in excluded):
                    continue
                try:
                    if self.exit_distance is not None:
                        route = route | {"exit": shorter_exit(route["exit"], self.exit_distance, grid, hull)}
                except (RuntimeError, ValueError):
                    continue
                checked.append(route)
            if checked and excluded:
                alternatives = [checked[0]]
                for rank_by in (
                        lambda route: (route["nominal_shoulder_range_m"], route["score"]),
                        lambda route: (-route["approach"]["tracking_reserve_fraction"], route["score"])):
                    remaining = [route for route in checked
                                 if all(tuple(route["pose"]) != tuple(candidate["pose"]) for candidate in alternatives)]
                    if remaining:
                        alternatives.append(min(remaining, key=rank_by))
                alternatives.extend(route for route in checked if route not in alternatives)
                checked = alternatives
            forward = through_routes(grid, hull, radius, reference, self.registered_center_world,
                                     ground, wheels, self.exit_distance, excluded) if excluded else []
            if forward:
                checked = forward[:2] + checked[:1] if checked else forward[:3]
            checked = checked[:3]
            self.route = agent.choose_route(checked, excluded=excluded) if checked else None
            if self.route is not None:
                traversed = self.route["approach"]["curvature_m_inv"]
                self.mission_exits = {i: route for i, route in enumerate(checked, 1)
                                      if tuple(route["pose"]) == tuple(self.route["pose"])
                                      and route["approach"]["curvature_m_inv"] == traversed}
        (out / "mobile_plan.json").write_text(json.dumps(dict(self.audit, parked_reference=reference,
                                     map_crop=crop, rank=self.rank, ground_mesh=str(ground_path),
                                     tracking_reserve_m=TRACKING_RESERVE_M,
                                     previous_clearance_refusals=excluded,
                                     registered_station=site,
                                     certified_choices=checked if agent is not None else [],
                                     shortlist=[{k: v for k, v in row.items() if k not in ("approach", "exit")}
                                                for row in routes],
                                     route=self.route), indent=2) + "\n")
        if self.route is None:
            raise RuntimeError(f"No screened ingress and egress at mobile park rank {self.rank}")
        return self.route["pose"]

    def prepare_world(self, world):
        document = ET.parse(world)
        pose = document.find("world/model[@name='hil_ackermann']/pose")
        z = float(pose.text.split()[2])
        x, y, yaw = self.route["approach"]["path"][0]
        pose.text = f"{x} {y} {z} 0 0 {yaw}"
        document.write(world, encoding="utf-8")
        monitor_chassis(world)

    def drive(self, leg):
        with self.bridge.short_drive():
            return self.driver.follow(leg, self.route[leg])

    def arrive(self, arm, bridge, world, metrics):
        from experiments.apple_vision_rl.full_local import BASE_TRUTH

        self.arm, self.bridge = arm, bridge
        self.driver = StationDriver(arm, self.audit, world, odometry_topic=BASE_TRUTH,
                                    command_sink=bridge.short_command, steer_with_clearance=True,
                                    reverse_speed_m_s=self.reverse_speed_m_s)
        metrics["mobile"] = {"planned_park": self.route["pose"], "complete": False}
        restrain_for_drive(arm)
        metrics["mobile"]["approach"] = self.drive("approach")

    def verify_locked(self, base, metrics):
        orientation = Rotation.from_quat(base[3:])
        yaw = float(orientation.as_euler("xyz")[2])
        errors = pose_error(base[:2], yaw, self.route["pose"])
        metrics["mobile"].update(locked_base_in_world=base, locked_position_heading_error=errors)
        if errors[0] > POSITION_M or errors[1] > HEADING_RAD:
            raise RuntimeError(f"Locked base outside parking tolerance: position and heading error {errors}")
        self.registered_center_in_base = orientation.inv().apply(self.registered_center_world - base[:3])

    def selectable(self, observed_center):
        return math.dist(observed_center, self.registered_center_in_base) <= STATION_FRUIT_RADIUS_M

    def custody(self, model):
        if model is None:
            self.arm.report.pop("held_fruit", None)
        else:
            self.arm.report["held_fruit"] = model

    def choose_departure(self, agent, metrics):
        cards = [{"id": number, "length_m": route["exit"]["arc_length_m"],
                  "direction": route["exit"]["direction"],
                  "curvature_m_inv": route["exit"]["curvature_m_inv"],
                  "tracking_reserve": route["exit"].get("tracking_reserve_fraction",
                                                        route["approach"]["tracking_reserve_fraction"]),
                  "used_for_ingress": number == agent.route_id}
                 for number, route in self.mission_exits.items()]
        selected = agent.authorize_departure(self.arm, metrics, cards)
        self.route = self.route | {"exit": self.mission_exits[selected]["exit"]}
        metrics["mobile"]["agent_ingress_route_id"] = agent.route_id
        metrics["mobile"]["agent_exit_route_id"] = selected

    def depart(self, expected, actual, metrics):
        skipped = actual is None and metrics["phase"] == "agent_skipped"
        if not skipped and (actual is None or actual != expected or metrics["phase"] != "tray_and_stow_verified"):
            raise RuntimeError(f"Expected a verified tray deposit of {expected}, received {actual}")
        restrain_for_drive(self.arm)
        self.arm.parking_fixture(False)
        metrics["mobile"]["exit"] = self.drive("exit")
        if skipped:
            metrics["mobile"]["left_without_harvest"] = True
            return
        observation = self.arm.wait_observation()
        fruit, = cargo_positions(observation, [actual])
        metrics["mobile"]["tray_after_exit"] = fruit
        if not fruit["inside_tray"]:
            raise RuntimeError("Fruit left the tray during egress")
        metrics["mobile"]["complete"] = True
