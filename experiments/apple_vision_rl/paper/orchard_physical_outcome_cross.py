"""Collect controlled view-action outcomes with the native grasp and custody checks."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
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

from . import orchard_anchor_measured_handoff as measured
from . import orchard_fixed_world_mobile as fixed
from . import orchard_four_wheel_brake as brake
from . import orchard_matched_fixture_capture as capture
from . import orchard_mobile_reserved_parking as parked
from . import orchard_mobile_scout as mobile
from . import orchard_native_scout_choice as native
from . import orchard_routed_mobile_transfer as routed
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .heldout_results import unique
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid
from .orchard_anchor_route_bank import STAGE_M, T_SIM_NS, T_WALL_NS, routes
from .orchard_fixture_feasibility import SIDES
from .orchard_shared_scout import shifted
from .stem_match_plan import comparable, pose_gap
from .terminal_view_capture import compose


SCHEMA = "physically-crossed-diagnostic-observation-outcomes-v89"
TREES = (329, 119, 137)
ROLES = ("aimed_minus", "aimed_plus")
BASE_SCOUT_ACTOR = native.actor


def schedule():
    for i, tree in enumerate(TREES):
        for k, fixture in enumerate(ROLES[::(-1 if i % 2 else 1)]):
            for side in ROLES[::(-1 if (i + k) % 2 else 1)]:
                yield tree, fixture, side


def roads(scout, map_path, cases):
    from . import mobile_trial
    from .chain_collect import mesh_cache
    from .terrain_replay import registered_mesh

    cat = read(Path(scout["catalogue"]))
    require_hashes(cat["fingerprints"])
    m = read(map_path)
    source = Path(cat["source"])
    grid = Grid.read(Path(m["full_map"]))
    installed = Grid.read(source / "rdk/map.yaml")
    clip = grid.verify_parent(installed)
    nav = source / "rdk/nav2.yaml"
    n = yaml.safe_load(nav.read_text())
    planner = n["planner_server"]["ros__parameters"]["GridBased"]
    footprint = json.loads(n["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    if planner["motion_model_for_search"] != "DUBIN" or footprint != m["footprint"]:
        raise ValueError("Use the original orchard navigation map and steering envelope")
    radius, pad = planner["minimum_turning_radius"], m["padding_m"]
    v, f = mesh_cache(source, Path(cat["wood_cache"]))
    canvas, wood = grid.collision_projection(v, f, mobile_trial.WOOD_CONTACT_BAND)
    grid = replace(grid, pixels=canvas)
    terrain, ground, wheels = registered_mesh(source / "world.sdf", source / "vehicle.sdf")
    model = dict(minimum_turning_radius_m=radius, padding_m=pad, footprint=footprint, full_map=str(grid.path),
                 crop=clip, terrain=str(terrain), wood_projection=wood)
    hull = footprint_rectangle(footprint, pad=pad + parked.EXTRA_M)
    result = {}
    for tree, setup in cases.items():
        park = mobile.xy_yaw(setup["base"])
        report, vetoes = {}, {}
        for key, direction in (("ingress", -1), ("egress", 1)):
            try:
                found = mobile.best_ground_path(grid, hull, park, radius, direction, ground, wheels)
                check = parked.reserves(grid, model, found["chosen"])
                if not all(check.values()):
                    raise RuntimeError("Registered heading and translation reserves do not both pass")
                report[key] = found | dict(reserves=check)
            except RuntimeError as exc:
                vetoes[key] = str(exc)
        result[tree] = dict(mode="mobile" if not vetoes else "stationary", park=park, paths=report, vetoes=vetoes)
    files = fingerprints([map_path, grid.path, grid.image_path, installed.path, installed.image_path, nav, terrain])
    return model, result, files | cat["fingerprints"]


def freeze(scout_root, native_root, reserved, map_path, wheel_plugin, fixed_plugin, root):
    parent, records, template = (scout_root / "protocol.json", scout_root / "verified.json",
                                 native_root / "protocol.json")
    scout, observed, base = map(read, (parent, records, template))
    reserved_trees = {r["tree"] for r in read(reserved)["rows"]}
    if set(TREES) & reserved_trees or base["native_revision"] != native.REVISION:
        raise ValueError("Never enroll a confirmation tree or replace the proven native action contract")
    cases = {r["tree"]: r for r in observed["cases"] if r["tree"] in TREES}
    reg = {q["job"]["tree"]: q for q in scout["jobs"] if q["job"]["tree"] in TREES}
    if set(cases) != set(TREES) or any(r["qualification"] != "qualified" for r in cases.values()):
        raise ValueError("Use all three measured two-option development contexts")
    setups = {}
    signed = scout["inputs"] | observed["inputs"] | base["inputs"] | fingerprints([
        parent, records, template, reserved, wheel_plugin, fixed_plugin, Path(__file__),
        Path(fixed.__file__), Path(routed.__file__), Path(mobile.__file__),
    ])
    for tree, q in reg.items():
        origin = Path(q["source"])
        poses, raw = origin / "setup.json", origin / "harvest.json"
        a, = [e["angle"] for e in read(raw)["events"] if e["event"] == "chain_candidate_verified"
              and e["labels"] == [1, 1, 1, 1]]
        f = read(poses)
        setups[tree] = ({k: f[k] for k in ("base", "origin", "terminal")}, a)
        signed |= fingerprints([poses, raw])
    defaults, nominations, locks = roads(scout, map_path, {t: cases[t]["actual_setup"] for t in TREES})
    signed |= locks
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    ordered = []
    for tree, fixture, side in schedule():
        info = reg[tree]
        job = info["job"]
        expected, angle = setups[tree]
        world = compose(expected["base"], expected["origin"])
        vector = Rotation.from_quat(world[3:]).apply([0., 0., 1.]).tolist()
        ident = f"t{tree:03d}_{fixture.removeprefix('aimed_')}_{side.removeprefix('aimed_')}"
        case = root / ident
        case.mkdir()
        native_cfg = base | dict(inputs=signed, job=job, catalogue=scout["catalogue"], chain=scout["chain"],
                 expected=expected, scout=scout["scout"], roles=[fixture], physical_profiles=info["profiles"],
                 approach_angle=angle, reference_world_origin=world, policy_arm="edge_learned")
        native_path = case / "native.json"
        save(native_path, native_cfg)
        files = signed | fingerprints([native_path])
        mobility = nominations[tree]
        common = dict(cross_schema=SCHEMA, forced_view=side, fixture=fixture, qualified_station=ident,
                      world_approach=vector, wheel_plugin=str(wheel_plugin), fixed_plugin=str(fixed_plugin),
                      study_mode=mobility["mode"], paths=mobility["paths"], road_vetoes=mobility["vetoes"], inputs=files)
        if mobility["mode"] == "mobile":
            config = defaults | dict(schema=mobile.SCHEMA, stationary=str(native_path), profiles=[fixture],
                                     park=mobility["park"]) | common
        else:
            config = native_cfg | common
        save(case / "protocol.json", config)
        ordered.append(dict(id=ident, tree=tree, site=job["site"], fixture=fixture, side=side, mode=mobility["mode"]))
    save(root / "roster.json", dict(schema=SCHEMA, inputs=signed | fingerprints(
         [root / x["id"] / "protocol.json" for x in ordered]), cases=ordered, road_nominations=nominations,
         scope="Controlled development outcome collection. Unexecuted/stationary choices are not loaded-custody labels."))
    print(json.dumps(dict(roster=ordered, road_modes={t: nominations[t]["mode"] for t in TREES})), flush=True)


def intervention(original, cfg, fixture, out, optics, side):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .chain_sweep import PREGRASP_DISTANCE
    from .orchard_anchor_route_value import camera_state
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .orchard_scout_policy import state_actions
    from .stem_transport_data import rgbd

    parent = BASE_SCOUT_ACTOR(original, cfg, fixture, out, optics)

    class PhysicalOutcome(parent):
        def advance(self):
            arm = self.arm
            base = arm.wait_observation()["base_in_world"]
            pre = [*self.target, *self.q]
            origin = [*(self.target + STAGE_M * self.direction), *self.q]
            terminal = [*(self.target + PREGRASP_DISTANCE * self.direction), *self.q]
            if any(not comparable(v, base, cfg["expected"][k], cfg["expected"]["base"])
                   for k, v in (("origin", origin), ("terminal", terminal))):
                raise RuntimeError("Live approach differs from the registered common geometry")
            self.verified_pose(pre, base)

            def plan(state, target):
                path = arm.cartesian(state, pose(target[:3], target[3:]))
                return path, plan_duration(path)

            def move(state, path):
                if not matching_state(state, self.checked()):
                    raise RuntimeError("Action path no longer starts at the inspected joints")
                arm.execute(path)

            def observe(target, index, after):
                self.verified_pose(target, base)
                return snapshot(self, out / f"anchor_{index}.npz", target[:3], after)

            source = self.checked()
            move(source, plan(source, origin)[0])
            self.verified_pose(origin, base)
            clock = lambda: arm.get_clock().now().nanoseconds
            begin, wall = clock(), time.monotonic_ns()

            def fits(seconds):
                return clock() - begin + round(seconds * 1e9) <= T_SIM_NS and time.monotonic_ns() - wall <= T_WALL_NS

            scout = shifted(origin, cfg["scout"]["xyz"], cfg["scout"]["spin"])
            goals = {key: routes(origin, terminal)[key][0] for key in SIDES}
            source = self.checked()
            leg, t0 = plan(source, scout)
            after = finish_state(leg, source)
            admitted, rejected = {}, {}
            for key, target in goals.items():
                try:
                    if pose_gap(scout, target)[0] < MIN_PAIR_M:
                        raise RuntimeError("Site cannot provide independent anchors")
                    path, t1 = plan(after, target)
                    _, t2 = plan(finish_state(path, after), terminal)
                    reserve = measured.reserve_s([t0, t1, t2], 3)
                    if not fits(reserve):
                        raise RuntimeError("Checked path is outside the common observation horizon")
                    admitted[key] = (target, reserve, t2)
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    rejected[key] = str(exc)
            arm.event("outcome_menu", admitted=list(admitted), rejected=rejected, start_ns=begin,
                      common_scout=scout, origin=origin, terminal=terminal, base=base)
            if side not in admitted:
                raise RuntimeError("Assigned observation action was not physically available")
            move(source, leg)
            first = observe(scout, 0, (-1, -1))
            views = state_actions(first["path"], terminal, base, {r: a[0] for r, a in admitted.items()},
                                  {r: a[1] for r, a in admitted.items()}, optics)
            arm.event("outcome_forced_assignment", side=side, frame=first["path"], candidates=views,
                      first_stamp_ns=max(first["matched_ns"]), start_ns=begin, legal_choices=list(admitted))
            if not views[side]["first_anchor_ready"]:
                raise RuntimeError("The shared observation did not establish a verified first anchor")
            target, _, terminal_guess = admitted[side]
            source = self.checked()
            leg, duration = plan(source, target)
            if not fits(measured.reserve_s([duration, terminal_guess], 2)):
                raise RuntimeError("Fresh side trajectory no longer fits the common observation horizon")
            arm.event("outcome_side_dispatched", side=side, target=target, expected_duration_s=duration)
            move(source, leg)
            second = observe(target, 1, first["matched_ns"])
            _, _, _, _, _, axis = camera_state(second["path"], terminal, base, optics)
            arm.event("outcome_side_measurement", side=side, frame=second["path"], axis=bool(axis),
                      elapsed_s=(max(second["matched_ns"]) - begin) / 1e9)
            if not axis:
                raise RuntimeError("The measured side image does not supply an independent axis")
            source = self.checked()
            leg, duration = plan(source, terminal)
            if not fits(measured.reserve_s([duration], 1)):
                raise RuntimeError("The checked terminal image no longer fits the common horizon")
            move(source, leg)
            final = observe(terminal, 2, second["matched_ns"])
            elapsed = max(final["matched_ns"]) - begin
            if not 0 < elapsed <= T_SIM_NS or not fits(0.):
                raise RuntimeError("Measured contact exposure exceeded the common observation horizon")
            frames = [rgbd(Path(r["path"])) for r in (first, second, final)]
            self.anchor_frames = tuple(frames[:2])
            arm.event("native_anchor_route_measured", role=fixture, chosen_side=side,
                      elapsed_s=elapsed / 1e9, frames=[f["path"] for f in frames])
            self.verify_axis(frames[2])
            self.phase = "at_stem"
            return False

    return PhysicalOutcome


def worker(case, out):
    import full_local

    measured.isolated()
    p = read(case / "protocol.json")
    require_hashes(p["inputs"])
    if p["cross_schema"] != SCHEMA or p["fixture"] not in ROLES or p["forced_view"] not in ROLES:
        raise ValueError("Only execute the registered physical intervention in private Gazebo")
    fixture = p["fixture"]

    def build(original, cfg, profile, path, optics):
        return intervention(original, cfg, profile, path, optics, p["forced_view"])

    anchored = fixed.actor_factory(build, p, p["world_approach"])
    if p["study_mode"] == "stationary":
        prepare, original = full_local.prepare, measured.actor_class

        def scene(*args, **options):
            env = prepare(*args, **options)
            if env["can_required_for_motion"] or env["hpm6750_enabled"]:
                raise RuntimeError("No physical equipment may execute this study")
            fixed.fixed_body(args[1] / "world.sdf", p["physical_profiles"][fixture])
            return env

        with (simulation_slot(), routed.install(p), patch.object(full_local, "prepare", scene),
              patch.object(measured, "actor_class", lambda *args: anchored(original, *args))):
            measured.worker(case, fixture, out)
    elif p["study_mode"] == "mobile":
        from agribot_hil_apple.harvest import Harvester
        from . import mobile_trial

        n = read(Path(p["stationary"]))
        prepare, run = mobile_trial.prepare_mobile, mobile_trial.MobilePick.run_mobile

        def scene(data, args, path):
            env, topics = prepare(data, args, path)
            if env["can_required_for_motion"] or env["hpm6750_enabled"]:
                raise RuntimeError("No physical equipment may execute this study")
            brake.mount(path, p["wheel_plugin"], 40., True)
            world = path / "world.sdf"
            doc = ET.parse(world)
            ET.SubElement(doc.find("world"), "plugin", name="mobile_research_fixed_parking", filename=p["fixed_plugin"])
            doc.write(world, encoding="utf-8")
            return env, topics

        def execute(self):
            brake.witness_ready(self, True)
            return run(self)

        with ExitStack() as stack:
            stack.enter_context(routed.install(n))
            for obj, attr, value in (
                (native, "actor", anchored), (capture, "twig_world", fixed.fixed_body),
                (mobile_trial, "prepare_mobile", scene), (Harvester, "parking_fixture", parked.fixed),
                (mobile_trial.MobilePick, "run_mobile", execute),
                (mobile_trial.MobilePick, "arrived", fixed.arrival(mobile_trial.MobilePick.arrived)),
            ):
                stack.enter_context(patch.object(obj, attr, value))
            mobile.worker(case, fixture, out)
    else:
        raise ValueError("No registered physical execution mode")


def record(root, limit):
    measured.isolated()
    roster = read(root / "roster.json")
    require_hashes(roster["inputs"])
    pending = [row for row in roster["cases"] if not (root / row["id"] / "exit.json").exists()]
    for row in pending[:limit]:
        case = root / row["id"]
        out = case / "trial"
        command = [sys.executable, "-m", __spec__.name, "worker", "--root", str(case)]
        print(json.dumps(row | dict(status="start")), flush=True)
        with (case / "run.log").open("x", buffering=1) as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False,
                env=dict(os.environ, ROS_LOG_DIR=str(case / "ros"))).returncode
        files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".npz", ".mp4", ".sdf")]
        save(case / "exit.json", dict(job=row, code=code, argv=command, inputs=fingerprints(files)))
        print(json.dumps(row | dict(code=code)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "record", "worker"))
    for name in ("root", "scout", "native", "reserved", "map", "wheel-plugin", "fixed-plugin"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=name == "root")
    parser.add_argument("--limit", type=int, default=100)
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.scout, a.native, a.reserved, a.map, a.wheel_plugin, a.fixed_plugin, a.root)
    elif a.command == "record":
        record(a.root, a.limit)
    else:
        worker(a.root, a.root / "trial")
