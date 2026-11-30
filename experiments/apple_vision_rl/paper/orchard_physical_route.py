"""Drive the exact original route and retain one actually stem-picked apple."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

from ..continuous_chunk import HORIZON
from ..continuous_dataset import read_windows
from ..parked_scene import MountedArm
from . import full_orchard_collect as collect, full_orchard_settled_replay as still
from . import full_orchard_retimed_header_capture as headers, orchard_four_wheel_brake as brake
from . import orchard_arm_clock_grip_probe as probe, orchard_min_turn_carry_probe as hold
from . import orchard_orbit_carry_probe as orbit, orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .full_orchard_braked_capture import WheelWitness
from .joint_stations import read, save


SCHEMA = "original-orchard-physical-stem-route-v1"


def audit(out, plan):
    from agribot_hil_apple.mission import validate_finish_position

    spec, sites = collect.load_plan(plan)
    mission, terminal = read(out/"mission.json"), read(out/"verified_collection.json")
    proof = read(out/"physical_pick.json")
    trace = out/"nav_truth.jsonl"
    raw = collect.read_trace(trace)
    passes = collect.ordered_passages([r for r in raw if r["permitted"]], spec["fixed_waypoints"])
    if (len(passes) != 23 or terminal["full_route"] is not True or mission["status"] != "complete_route" or
        mission["physical_can"] is not False or not terminal["harvest_retained"] or mission.get("unloads")):
        raise ValueError("The complete route and actual tray custody must both be observed")
    site, = sites
    arrival, = terminal["captures"]
    if arrival["site"] != site or proof["site"] != site or proof["model"] != arrival["model"]:
        raise ValueError("The driven park picked a different fruit from the one registered")
    if [r["waypoint"] for r in arrival["drive"]["waypoints"]] != spec["legs"][0]["passes"]:
        raise ValueError("The actual approach did not cover every registered ingress waypoint")
    if not any(r["model"] == proof["model"] and r["inside_tray"] for r in mission["final_cargo"]):
        raise ValueError("The same physically grasped fruit was not present at route finish")
    bound = mission["manifest"]["return_position_tolerance_m"]
    validate_finish_position(mission["final_position_error_m"], bound)
    if raw[-1]["permitted"] or math.dist(raw[-1]["pose"][:2], spec["fixed_waypoints"][-1][:2]) > bound:
        raise ValueError("The last raw stopped sample disagrees with the registered finish")
    headers.verify_source_holds(out, sites)
    folder = out/"continuous"/site
    if read(folder/"recording.json")["terminal_hold_observed"] is not True:
        raise ValueError("The recorder did not observe the full contact-to-stow episode")
    windows, stats = read_windows(folder, HORIZON)
    if not windows or not (windows[0].stamp_ns/1e9 < proof["grip"]["sim_s"] < proof["break_event"]["sim_s"] <
                           proof["opening"]["sim_s"] < windows[-1].stamp_ns/1e9):
        raise ValueError("The measured RGB and action clock do not bracket physical detachment and opening")
    stem_trace = out/"stem_trace.jsonl"
    for key, event in (("grip", "established_grip"), ("break_event", "break"), ("opening", "opened_grip")):
        if physical.evidence(stem_trace, event, proof["model"]) != proof[key]:
            raise ValueError("A physical pick event disagrees with the original stem sensor log")
    require_hashes(terminal["inputs"] | arrival["inputs"] | proof["evidence"])
    save(out/"verified_physical_route.json", dict(schema=SCHEMA, site=site, waypoints=passes,
        native_motion_m=sum(math.dist(a["pose"][:2], b["pose"][:2]) for a,b in zip(raw, raw[1:])),
        final_position_error_m=mission["final_position_error_m"], final_cargo=mission["final_cargo"],
        windows=len(windows), stats=stats, inputs=terminal["inputs"] | arrival["inputs"] | proof["evidence"] |
        fingerprints([out/"verified_collection.json", out/"arm_commands.jsonl", stem_trace,
                      folder/"recording.json", folder/"samples.jsonl",
                      *(p for w in windows for p in w.tracks)]),
        scope="Actually driven exact 23-point software route and physically actuated expert pick; not learned control."))


def run(plan, reference, bench, parked_proof, fixed, brake_plugin, out):
    import full_local as engine

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Use the private software-only domain 94")
    spec, sites = collect.load_plan(plan)
    fruit = physical.witnessed_reference(reference, bench)
    parked = read(parked_proof)
    if (sites != [fruit["site"]] or parked["site"] != fruit["site"] or len(spec["legs"]) != 2 or
            not spec["legs"][0]["harvest"] or spec["legs"][1]["harvest"] or spec["source"] != str(fruit["source"])):
        raise ValueError("Require the original fruit, witnessed parked carry and unchanged one-stop route")
    if brake_plugin.name != "libapple_research_wheel_brake.so" or not brake_plugin.is_file():
        raise ValueError("Only the original witnessed private brake plugin may be loaded")
    pins = fruit["inputs"] | parked["inputs"] | fingerprints([parked_proof, plan, fixed, brake_plugin,
                                                              Path(__file__), Path(orbit.__file__)])
    require_hashes(pins)
    bare_mount = physical.mount_physics
    trace = out/"stem_trace.jsonl"

    def driving_trial(_reference, _bench, _out, mode):
        stage, stack_start, guard, drive, emit = collect.stage, engine.start_stack, collect.checked_park, collect.collect_route, collect.save
        plant = None
        checked_wheels = None

        def stage_physical(engine, source, scene, *args):
            nonlocal plant
            result = stage(engine, source, scene, *args)
            bare_mount(scene, fruit["physics"], trace, fruit["grip_stiffness"])
            brake.mount(scene, str(brake_plugin), brake.FRONT_TORQUE_NM, True)
            plant = MountedArm(ET.parse(scene/"vehicle.urdf").getroot())
            return result

        def start_without_fixture(stack, scene, output, arm_only, **kwargs):
            if scene != out/"scene" or output != out or arm_only:
                raise RuntimeError("The physical stem plugin owns fruit anchors in this trial only")
            launch = subprocess.run

            def run(command, *args, **options):
                if command == ["/usr/bin/python3", "-m", "agribot_hil_apple.bootstrap"]:
                    options["stdout"].write("Legacy fruit attachment omitted; use the actual stem plugin.\n")
                    return subprocess.CompletedProcess(command, returncode=0)
                return launch(command, *args, **options)

            with patch.object(subprocess, "run", run):
                return stack_start(stack, scene, output, arm_only, **kwargs)

        def teacher(scenario, output, policy, offset, _side):
            if plant is None or policy is not None:
                raise RuntimeError("Require the mounted and configured physical demonstrator")
            arm = physical.teacher_class(engine, plant)(scenario, output, policy, offset)
            arm.task_manifest = read(scenario/"mission.json")
            return arm

        def parked_checked(engine, mission, goal, review):
            arm = mission.harvester
            if goal is None:
                return guard(engine, mission, goal, review)
            if mission.bridge.allowed or arm.transit_status is not True:
                raise RuntimeError("Keep the base disabled while verifying the stopped pose")
            still.wait_still(arm, time.monotonic()+still.WAIT_WALL_S)
            observation = guard(engine, mission, goal, review)
            reading = checked_wheels.at_stop(observation["drive_stamp_sec"])
            mission.event("physics_route_stationary_brake_witnessed", pose=observation["base_in_world"],
                          stamp=observation["drive_stamp_sec"], brake=reading)
            return observation

        def drive_and_record(engine, mission, *args):
            nonlocal checked_wheels
            brake.witness_ready(mission, True)
            with (out/brake.TRACE).open() as stream, physical.observe_dense(out):
                checked_wheels = WheelWitness(stream)
                return drive(engine, mission, *args)

        def take(engine, mission, output, scene, site, model, _park, observation, wood, _chain, ingress):
            arm = mission.harvester
            if site != fruit["site"] or not arm.parking_engaged or mission.bridge.allowed or arm.report["harvested"]:
                raise RuntimeError("Require the original fruit and an empty tray at a witnessed stop")
            geometry = scene/"rdk/arm_environment.json"
            mesh = engine.local_wood_mesh(collect.native.world(scene/"world.sdf"), wood, observation["base_in_world"])
            save(geometry, mesh)
            episode = output/"episodes"/site
            episode.mkdir(parents=True, exist_ok=False)
            arm.task_manifest = arm.task_manifest | dict(paper_target_site=site)
            arm.event("physical_route_arrival", site=site, pose=observation["base_in_world"], **ingress)
            physical.wait_event(arm, trace, "anchored", model)
            native_fingers = arm.fingers
            at_tray = False

            def carry(_model):
                nonlocal at_tray
                orbit.carry(arm, _model, plant, trace)
                at_tray = True

            def jaws(opening):
                if at_tray:
                    hold.verify_retained(trace, model)
                    arm.event("intentional_tray_release_command", model=model, opening_m=2.*float(opening))
                return native_fingers(opening)

            arm.transit_hold(False)
            with patch.object(arm, "move_to_tray", carry), patch.object(arm, "fingers", jaws):
                result = physical.run_pick(arm, model, trace, fruit["angles"], fruit["depth_m"], mode)
            arm.transit_hold(True)
            arm.parking_fixture(False)
            recorded_pick = output/"physical_harvest_at_release.json"
            save(recorded_pick, arm.report)
            release, = [r for r in arm.report["events"] if r["event"] == "intentional_tray_release_command"]
            if result["opening"]["sim_s"] < release["sim_time"] or len(result["tray_positions"]) != 5:
                raise RuntimeError("The tray release does not follow the actual issued jaw command")
            data = output/"physical_pick.json"
            save(data, dict(site=site, model=model, arrival=observation["base_in_world"], **result,
                scope="During the original driven route; final return and retention separately verified.",
                evidence=fingerprints([geometry, recorded_pick])))
            accepted = dict(site=site, model=model, drive=ingress, data=str(data), inputs=fingerprints([data]))
            save(episode/"accepted.json", accepted)
            return accepted

        def signed(path, value):
            if path == out/"capture_protocol.json":
                value = value | dict(physical_stem_schema=SCHEMA, inputs=value["inputs"] | pins)
            return emit(path, value)

        with (patch.object(collect, "stage", stage_physical), patch.object(engine, "start_stack", start_without_fixture),
              patch.object(engine, "TaskHarvester", teacher), patch.object(collect, "checked_park", parked_checked),
              patch.object(collect, "collect_route", drive_and_record), patch.object(collect, "save_pick", take),
              patch.object(collect, "save", signed)):
            collect.run(plan, fruit["wood"], out, simulation_tracking=True, review_parks=True,
                        slow_stop=True, fixed_parking_plugin=fixed)

    with patch.object(physical, "run", driving_trial):
        probe.run(reference, bench, out)
    audit(out, plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "reference", "bench", "parked-proof", "fixed", "brake-plugin", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    run(a.plan, a.reference, a.bench, a.parked_proof, a.fixed, a.brake_plugin, a.output)
