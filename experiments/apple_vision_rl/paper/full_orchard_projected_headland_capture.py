"""Run the proved wood-projection route in the isolated orchard simulator only."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from scipy.spatial.transform import Rotation
import yaml

from . import full_orchard_collect as collect
from . import full_orchard_witnessed_unload as guarded
from .approach_capture import fingerprints, require_hashes
from .full_orchard_before_first_recovery import corner_prefix
from .full_orchard_corner_kinematics import segments
from .joint_stations import WOOD_BAND, read
from .mobile_map import Grid, blocked_segment


def certify(plan, packet, wood):
    spec, sites = collect.load_plan(plan, allow_unloading=True)
    selection = read(packet)
    proof_path = Path(selection["proof"])
    proof = read(proof_path)
    winner = proof["winner"]
    if not (selection["plan"] == str(plan) and selection["sites"] == sites == [proof["site"]] and
            winner["layer"] == "full_original_wood_projection" and winner["mode"] == "continuous" and
            proof["required"] == spec["fixed_waypoints"] and proof["original_map"] == spec["full_map"]):
        raise ValueError("The private full-scene projection does not match the sealed forward experiment")
    arrival, departure = spec["legs"]
    if not (arrival["passes"] == [] and arrival["goals"] == [proof["station"]] and
            departure["goals"] == proof["required"] and departure["passes"] == list(range(1, 24))):
        raise ValueError("Keep the pre-waypoint pick and every original required route point")
    tests, = [r for r in proof["tests"] if r["layer"] == winner["layer"] and r["map"] == winner["map"]]
    if not (tests["ordinary"]["accepted"] and tests["ingress"]["accepted"] and tests["no_early_one"] and
            len(tests["origins"]) >= 9 and all(r["continuous"]["accepted"] for r in tests["origins"])):
        raise ValueError("Each required origin needs an exact independent native path proof")
    original = Grid.read(Path(spec["full_map"]))
    diagnostic = Grid.read(Path(winner["map"]))
    if original.config | {"image": diagnostic.config["image"]} != diagnostic.config:
        raise ValueError("The raster geometry and occupancy definitions must stay unchanged")
    actual = read(wood)
    computed, scope = original.collision_projection(actual["vertices_in_world"], actual["triangles"], WOOD_BAND)
    if (computed.tobytes() != diagnostic.pixels.tobytes() or computed.size != diagnostic.pixels.size or
            scope["newly_blocked_free_pixels"] != winner["changed_pixels"]):
        raise ValueError("The admitted map must be exactly the real low-wood projection on the stock map")
    pins = spec["inputs"] | selection["inputs"] | proof["inputs"]
    files = fingerprints([plan, packet, proof_path, wood, original.path, original.image_path,
                          diagnostic.path, diagnostic.image_path, Path(__file__)])
    if any(spec["inputs"].get(k) != v for k, v in files.items() if k in (str(proof_path), str(diagnostic.path), str(wood))):
        raise ValueError("The capture plan does not bind the original mesh, raster and native proof together")
    pins |= files
    require_hashes(pins)
    return spec, original, diagnostic, pins


def safe_prefix(path, goals, passed, park, required):
    if goals == [park]:
        return path
    if goals != required:
        raise RuntimeError("Live goals differ from the approved isolated mission")
    if passed >= 2:
        return None
    return corner_prefix(path, required[passed:], 2-passed)


def run(plan, packet, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("The headland experiment may not leave the private Gazebo domain")
    import full_local as engine

    spec, original, projected, pins = certify(plan, packet, wood)
    nav_config = Path(spec["source"])/"rdk/nav2.yaml"
    global_costmap = yaml.safe_load(nav_config.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(global_costmap["footprint"])
    parked = spec["legs"][0]["harvest"]["pose"]
    required = spec["fixed_waypoints"]
    start_stack, create, save = engine.start_stack, collect.route_navigator, collect.save
    raw = output/"projection_checks.jsonl"

    def projected_stack(stack, scene, out, arm_only, nav_lifecycle=True, map_file=None):
        if out != output or arm_only or not map_file or Path(map_file).resolve() != original.path:
            raise RuntimeError("Cannot change the map of an unrelated scenario")
        return start_stack(stack, scene, out, arm_only, nav_lifecycle=nav_lifecycle, map_file=projected.path)

    def screened_navigator(base, slow):
        class ProjectionGuard(create(base, slow)):
            def follow(self, path, timeout=900.):
                if path.header.frame_id != "map":
                    raise RuntimeError("The headland guard needs a map-frame path")
                actual = []
                for stamped in path.poses:
                    p, q = stamped.pose.position, stamped.pose.orientation
                    yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
                    actual.append([p.x, p.y, float(yaw)])
                prefix = safe_prefix(actual, self.route_points, self.route_index, parked, required)
                if prefix is not None:
                    blocked = blocked_segment(projected, prefix, footprint)
                    directions = segments(prefix)
                    accepted = bool(prefix and blocked is None and directions["reverse_m"] < .03 and
                                    directions["ambiguous_m"] < .10)
                    observation = dict(route_index=self.route_index, before_first=self.route_points == [parked],
                                       count=len(prefix), blocked=blocked, accepted=accepted, **directions)
                    with raw.open("a") as stream:
                        stream.write(json.dumps(observation, allow_nan=False)+"\n")
                    if not accepted:
                        raise RuntimeError("The live native path does not clear the projected headland")
                return super().follow(path, timeout=timeout)
        return ProjectionGuard

    def signed_save(path, value):
        if path == output/"capture_protocol.json":
            value = value | dict(inputs=value["inputs"] | pins, extra_wood_projection=str(projected.path),
                                 original_raster=str(original.path), live_corner_guard=str(raw))
        if path == output/"verified_collection.json":
            if not raw.is_file():
                raise RuntimeError("A completed headland trial must preserve its live path checks")
            value = value | dict(inputs=value["inputs"] | fingerprints([raw]))
        return save(path, value)

    with (patch.object(engine, "start_stack", projected_stack),
          patch.object(collect, "route_navigator", screened_navigator),
          patch.object(collect, "save", signed_save)):
        guarded.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command, params in (("verify", ("plan", "packet", "wood")),
                            ("capture", ("plan", "packet", "wood", "output", "fixed-plugin", "brake-plugin"))):
        cli = sub.add_parser(command)
        for field in params:
            cli.add_argument("--"+field, type=lambda x: Path(x).resolve(), required=True)
    a = p.parse_args()
    if a.command == "verify":
        _, original, projected, inputs = certify(a.plan, a.packet, a.wood)
        print(json.dumps(dict(stock=str(original.path), projected=str(projected.path), pinned_files=len(inputs))))
    else:
        run(a.plan, a.packet, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
