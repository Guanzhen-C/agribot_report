"""Run and attest the original software orchard, with no generated tree or fruit substitution."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import math
import os
import sys
from unittest.mock import patch
from urllib.parse import unquote
import xml.etree.ElementTree as ET

from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save


SCHEMA = "original-software-orchard-vla-transfer-v1"
REPO = Path(__file__).resolve().parents[3]
WORLD = "scout_gazebo/worlds/orchard_barriers.world"
SOURCE_MAP = "scout_navigation/maps/orchard_v2_map6.yaml"
MESHES = ("orchard_world.dae", "orchard_trunks.dae", "orchard_leaves.dae")
KEEP = ("scenario", "source_scenario", "source_world", "source_map", "spawn", "park", "finish", "route_sequence",
        "fixed_route_points", "outbound_via", "completion_via", "pickup_stops", "apples", "branch_anchors",
        "fruit_socket_to_branch_m", "stem_diameter_m")
ACTIONS = ("SELECT_LEFT", "PREGRASP", "ADVANCE", "CLOSE", "DETACH", "RETREAT", "MOVE_TO_TRAY", "RELEASE", "STOW", "FINISH")


def world(path):
    return ET.parse(path).find("world")


def structure(node):
    return node.tag, tuple(sorted(node.attrib.items())), (node.text or "").strip(), tuple(map(structure,node))


def originals(node, skip=None):
    return [structure(elem) for elem in node if elem.tag in ("model", "include") and
            not (skip is not None and elem.tag == "model" and elem.get("name") == skip)]


def source_manifest(source):
    m = read(source / "rdk/mission.json")
    if (m.get("source_scenario") != "orchard" or m.get("source_world") != WORLD or m.get("source_map") != SOURCE_MAP or
            m.get("route_sequence") != [1, 2, 3] or len(m["fixed_route_points"]) != 3 or len(m["pickup_stops"]) != 1):
        raise ValueError("Use the existing software apple orchard and its published 1-2-3 pickup mission")
    w = world(source / "world.sdf")
    models = {p.get("name") for p in w.findall("model")}
    if not set(m["pickup_stops"][0]["target_models"]) <= models or not m["pickup_stops"][0]["target_models"]:
        raise ValueError("Every eligible apple must already exist in the original scene")
    return m, w


def seal(source, adapter, out):
    m, scene = source_manifest(source)
    original = REPO / "ros2_ws/src" / WORLD
    grove = scene.find("model[@name='orchard_geometry']")
    if grove is None or world(original).find("model[@name='orchard_geometry']") is None:
        raise ValueError("The included orchard geometry is missing")
    matched, packaged = {}, []
    for name in MESHES:
        used = {unquote(uri.text.removeprefix("file://")) for uri in grove.findall(".//mesh/uri")
                if uri.text and uri.text.startswith("file://") and Path(uri.text).name == name}
        path, = map(Path,used)
        native = original.parent.parent / "meshes" / name
        hashes = fingerprints([native,path])
        if len(set(hashes.values())) != 1:
            raise ValueError(f"Packaged orchard mesh differs from the shipping asset: {name}")
        matched[name] = hashes[str(native)]
        packaged.extend((native,path))
    source_paths = ("world.sdf", "vehicle.sdf", "vehicle.urdf", "rdk/mission.json", "rdk/arm_moveit.yaml",
                    "rdk/arm_environment.json", "rdk/map.yaml", "rdk/map.pgm", "rdk/nav2.yaml")
    locks = fingerprints([original, adapter, *packaged, *(source / p for p in source_paths), Path(__file__)])
    out.mkdir(exist_ok=False,parents=True)
    save(out / "original_assets.json", dict(schema=SCHEMA, source=str(source), adapter=str(adapter), inputs=locks,
         mesh_sha256=matched, native_world=str(original), original_models=len(originals(scene)),
         fixed={k:m[k] for k in KEEP}, scope="Shipping orchard mesh and existing HIL-scenario fruit, route and map. "
               "Local software-only ROS/Gazebo, not validation of physical hardware or localization."))


def check_clone(source, run):
    signed, original = source_manifest(source)
    copied = read(run / "rdk/mission.json")
    live = world(run / "world.sdf")
    expected_actor = ET.parse(source / "vehicle.sdf").find("model").get("name")
    if (len(live.findall(f"model[@name='{expected_actor}']")) != 1 or
            originals(original) != originals(live,expected_actor) or any(signed[k] != copied[k] for k in KEEP) or
            any(k in copied for k in ("paper_target_site", "paper_chain", "training_wood_source")) or
            any(copied[k] is not False for k in ("can_required_for_motion", "hpm6750_enabled")) or
            any((run / "rdk" / f).resolve() != (source / "rdk" / f).resolve() for f in ("map.yaml", "map.pgm"))):
        raise ValueError("The run must preserve original orchard objects, route, fruits and mission map")
    return expected_actor


def run(source, adapter, out):
    import full_local as engine
    from gazebo_video import mount_spectator, record_video

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("94","1"):
        raise RuntimeError("Original orchard transfer must use private loopback domain 94")
    seal(source,adapter,out)
    trial = out / "trial"
    create, start, bridge = engine.prepare, engine.start_stack, engine.navigation_bridge

    def prepare(src, folder, *args, **kw):
        m = create(src,folder,*args,**kw)
        actor = check_clone(src,folder)
        path = folder / "world.sdf"
        doc = ET.parse(path)
        node = doc.find(f"world/model[@name='{actor}']/link[@name='base_link']")
        staged = ET.Element("world")
        mount_spectator(staged,(0.,0.,0.))
        node.append(staged.find("model/link/sensor"))
        doc.write(path,encoding="utf-8")
        check_clone(src,folder)
        return m

    def start_recorded(stack, scene, directory, arm_only, *args, **kw):
        if arm_only:
            raise ValueError("A parked demonstration is not a full orchard run")
        env = start(stack,scene,directory,arm_only,*args,**kw)
        stack.enter_context(record_video(directory))
        return env

    @contextmanager
    def traced():
        with (trial / "nav_truth.jsonl").open("x") as trace, bridge(trace) as listener:
            yield listener

    argv = [str(Path(engine.__file__)), "--source", str(source), "--output", str(trial), "--vla-task-adapter",
            str(adapter), "--task-side", "left", "--test-offset-mm", "0"]
    with (simulation_slot(), patch.object(sys,"argv",argv), patch.object(engine,"prepare",prepare),
          patch.object(engine,"start_stack",start_recorded), patch.object(engine,"navigation_bridge",traced)):
        engine.main()


def event(events, name, **match):
    found, = [r for r in events if r["event"] == name and all(r.get(k) == v for k,v in match.items())]
    return found


def audit(out):
    authority = out / "original_assets.json"
    proof = read(authority)
    if proof["schema"] != SCHEMA:
        raise ValueError("Expected a certified original-orchard run")
    require_hashes(proof["inputs"])
    source, trial = Path(proof["source"]), out / "trial"
    check_clone(source,trial / "scene")
    mission, harvest = (read(trial / n) for n in ("mission.json", "harvest.json"))
    route = proof["fixed"]
    m = mission["manifest"]
    model, = mission["harvested"]
    cargo, = mission["final_cargo"]
    if (mission["status"] != "succeeded" or not mission["executed"] or mission["physical_can"] is not False or
            model not in route["pickup_stops"][0]["target_models"] or cargo["model"] != model or not cargo["inside_tray"] or
            mission["vla"]["adapter_sha256"] != proof["inputs"][proof["adapter"]] or
            any(m[k] != route[k] for k in KEEP) or math.dist(mission["initial_observed_base"][:2],route["spawn"][:2]) > .25):
        raise ValueError("The actual mission did not start at the original spawn and carry the native target to the end")
    expected = {"outbound":route["outbound_via"][:-1]+[route["pickup_stops"][0]["park"]], "completion":route["completion_via"]}
    states = {r["phase"]:r for r in mission["navigation"]}
    if (states.keys() != expected.keys() or any(states[k]["requested_goals"] != v or states[k]["status"] != "succeeded"
                                               for k,v in expected.items())):
        raise ValueError("Do not substitute a parked motion or a different route for the original navigation sequence")
    events = harvest["events"]
    touch = event(events,"stem_contacts_confirmed",model=model)
    done = event(events,"vla_task_completed",model=model,scripted_demonstration=False)
    deposit = event(events,"fruit_deposited",model=model)
    remain = iter(ACTIONS)
    wanted = next(remain,None)
    chosen, files = {}, []
    accepted = {r["step"]:r for r in events if r["event"] == "task_policy_step" and r["accepted"]}
    for r in events:
        if r["event"] != "task_action_executed" or r["action"] != wanted:
            continue
        vote = accepted[r["step"]]
        if vote["action"] != wanted or r["model"] != model:
            raise ValueError("Model inference did not dispatch the required actions on the same fruit")
        path = (trial / vote["model_input"]).resolve()
        if not path.is_relative_to(trial.resolve()) or not path.is_file():
            raise ValueError("Missing original model input")
        files.append(path)
        chosen[wanted] = r["sim_time"]
        wanted = next(remain,None)
    if (wanted is not None or any(not any(f"{model}::fruit::grasp_stem" in pair for _,pair in touch["contacts"][str(i)])
                                  for i in (1,2)) or not touch["sim_time"] <= chosen["DETACH"] < deposit["sim_time"] <= done["sim_time"]):
        raise ValueError("Missing same-fruit bilateral contact, detach, release or stow chain")
    path = trial / "nav_truth.jsonl"
    with path.open() as f:
        route_samples = [json.loads(line) for line in f]
    motion = [r for r in route_samples if r["permitted"] and r["sim_time_sec"] >= chosen["FINISH"]]
    if len(motion) < 2 or math.dist(motion[0]["pose"][:2],motion[-1]["pose"][:2]) < math.dist(route["park"][:2],route["finish"][:2])-1.:
        raise ValueError("No measured loaded drive after the same fruit was deposited and the arm stowed")
    traveled = sum(math.dist(a["pose"][:2],b["pose"][:2]) for a,b in zip(motion,motion[1:]))
    video = trial / "gazebo_harvest.mp4"
    logs = [trial / v for v in ("mission.json", "harvest.json", "scene/world.sdf", "scene/rdk/mission.json")]
    signed = proof["inputs"] | fingerprints([authority,path,video,*logs,*files])
    result = dict(schema=SCHEMA, inputs=signed, passed=True, loaded_model=model, route=route["route_sequence"],
                  original_models=proof["original_models"], executed=chosen, loaded_travel_m=traveled,
                  finish_error_m=mission["observed_finish_position_error_m"], final_cargo=cargo, video=str(video),
                  scope="One verified software-only full route in the original user orchard. End-to-end task "
                        "demonstration, not evidence that a new learned observation policy improves harvesting.")
    save(out / "verified_original_orchard.json",result)
    print(json.dumps({k:v for k,v in result.items() if k != "inputs"}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "audit"))
    p.add_argument("--root", required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--source", type=lambda s: Path(s).resolve())
    p.add_argument("--adapter", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.mode == "run":
        if a.source is None or a.adapter is None:
            p.error("run requires the original --source and frozen --adapter")
        run(a.source,a.adapter,a.root)
    else:
        audit(a.root)
