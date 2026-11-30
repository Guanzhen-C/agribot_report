"""Drive the unmodified 23-point orchard route and harvest only with the native VLA."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from .. import grounded_native_joint_wire as wire, orchard_overview_panorama as optics
from ..continuous_dataset import sha256
from ..continuous_joint_observation import JointLayout, TCP_AND_JOINTS, contract
from ..native_joint_chunk import SCHEMA as NATIVE
from . import continuous_orchard_live as live, full_orchard_collect as route
from . import orchard_arm_clock_replay as timing, orchard_physical_pick as physics
from .approach_capture import fingerprints, require_hashes
from .continuous_grounded_joint_panorama_live import CONTEXT
from .continuous_panorama_live import optical_lineage
from .joint_stations import read, save
from . import route_vla_stop as stop
from .stationary_orchard_multiview import side_views


SCHEMA = "original-23-waypoints-closed-loop-native-vla-v1"
ORDER = list(range(1,24))


def check_scope():
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (route.DOMAIN,"1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The route is available only in the isolated loopback software simulator")


def fit_entry(fit):
    model = read(fit)["results"][TCP_AND_JOINTS]
    layout = JointLayout.from_document(model["input_contract"]["layout"])
    if (model["input_contract"]!=contract(layout,TCP_AND_JOINTS) or model["native_latent"]!=NATIVE
            or model.get("image_only_context")!=CONTEXT or model.get("overview_panorama")!=optics.document()):
        raise ValueError("Run only the trained, coordinate-free panorama VLA with exact native geometry")
    require_hashes({model["weights"]:model["weights_sha256"]})
    return model,layout


def source_authority(a, model):
    spec,sites = route.load_plan(a.plan)
    source = Path(spec["source"])
    bench = read(a.bench)
    if not bench["all_pass"] or bench["grip_stiffness_n_m"]<=0.:
        raise ValueError("Require the passing original stem/retention physics witness")
    stems, = [Path(p) for p in bench["inputs"] if Path(p).name=="libapple_research_stem_break.so"]
    if (sha256(source/"vehicle.urdf")!=model["mounted_urdf_sha256"]
            or spec["inputs"].get(str(a.wood))!=sha256(a.wood)):
        raise ValueError("Use the signed route wood mesh and the exact six-joint geometry")
    pins = spec["inputs"]|bench["inputs"]|fingerprints([a.plan,a.wood,a.fit,a.bench,a.fixed_plugin,Path(__file__),
           source/"vehicle.urdf",source/"world.sdf",Path(stop.__file__),
           Path(wire.__file__)])
    pins[model["weights"]] = model["weights_sha256"]
    require_hashes(pins)
    return spec,sites,stems,bench["grip_stiffness_n_m"],pins


def prepare_panorama(scene, plugin, stiffness):
    manifest = read(scene/"rdk/mission.json")
    optics.require_mount(manifest["task_overview_pose"])
    optics.require_mount(side_views(scene))
    world = scene/"world.sdf"
    trees = ET.parse(world)
    mount = trees.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
    mount.remove(mount.find("sensor[@name='apple_task_overview_wide']"))
    mount.find("sensor[@name='apple_task_overview']/camera/horizontal_fov").text = str(optics.WIDE_FOV)
    trees.write(world,encoding="utf-8")
    physics.mount_physics(scene,plugin,scene.parent/"stem_trace.jsonl",stiffness)


def start_navigation(engine, stack, scene, output, map_file):
    # The stem plugin owns the anchors. Never start the legacy fixture/bootstrap executable.
    physics.bringup(engine,stack,scene,output)
    config = str(scene/"rdk/nav2.yaml")
    for package,name,extra in (
        ("nav2_map_server","map_server",["-p",f"yaml_filename:={map_file}"]),
        ("nav2_planner","planner_server",[]),
        ("nav2_controller","controller_server",["-r","cmd_vel:="+engine.NAV_CMD]),
        ("nav2_lifecycle_manager","lifecycle_manager",["-p","autostart:=true","-p","use_sim_time:=true",
             "-p","bond_timeout:=40.0","-p","node_names:=[map_server,planner_server,controller_server]"]),
    ):
        params = ["--params-file",config] if name!="lifecycle_manager" else []
        stack.enter_context(engine.managed(name,["ros2","run",package,name,"--ros-args",*params,*extra],output))


def stowed(engine, arm):
    return route.stowed_for_unload(engine,arm.joints)


def execute_stop(engine, mission, out, scene, site, model, park, observation, wood, ingress, actions, limit):
    arm = mission.harvester
    folder = out/"episodes"/site
    folder.mkdir(parents=True,exist_ok=False)
    trace = out/"stem_trace.jsonl"
    status = dict(site=site,model=model,requested_park=park,parked_base_in_world=observation["base_in_world"],
                  status="incomplete",tray=[],issued_chunks=0,refused_chunks=0)
    terminal = False
    contacted = False
    command_log = out/"arm_commands.jsonl"
    command_offset = len(stop.recorded_commands(command_log))
    line_offset = len(stop.recorded_commands(trace))
    try:
        if (not stowed(engine,arm) or arm.transit_status is not True or not arm.parking_engaged
                or trace.is_symlink() or not out.is_dir()):
            raise RuntimeError("Do not start an arm episode until safe driving has finished and the base is fixed")
        physics.wait_event(arm,trace,"anchored",model)
        mesh = engine.local_wood_mesh(route.native.world(scene/"world.sdf"),wood,observation["base_in_world"])
        save(folder/"arm_environment.json",mesh)
        geometry = scene/"rdk/arm_environment.json"
        if geometry.is_symlink():
            raise RuntimeError("The route must own its private planning geometry")
        geometry.write_text(json.dumps(mesh)+"\n")
        arm.environment(arm.wait_observation())
        arm.transit_hold(False)
        stamp = arm.get_clock().now().nanoseconds
        refused = 0
        for i in range(limit+1):
            live.custody(arm,model,trace,status)
            for event in stop.recorded_commands(trace)[line_offset:]:
                if event.get("event") in ("established_grip","break"):
                    contacted = True
                    if event.get("fruit")!=model:
                        raise RuntimeError("The original fruit at this route stop was not the fruit actually gripped")
            if live.stable_tray(status["tray"]) and stowed(engine,arm) and status.get("released"):
                terminal = True
                status["status"] = "closed_loop_complete"
                arm.report["harvested"].append(model)
                break
            if i==limit:
                break
            stamp, issued = actions.run_chunk(arm,stamp,folder/f"chunk_{i:04d}.json")
            status["issued_chunks" if issued else "refused_chunks"] += 1
            refused = 0 if issued else refused+1
            if refused==3:
                break
        if not terminal:
            raise RuntimeError("VLA did not complete the physical grasp, tray deposit and stow at this stop")
    except Exception as exc:
        status["error"] = str(exc)
        raise
    finally:
        try:
            if stowed(engine,arm) and (terminal or not contacted) and not arm.report.get("held_fruit"):
                arm.transit_hold(True)
                arm.parking_fixture(False)
        finally:
            save(folder/"route_stop_result.json",status)
    audited = optical_lineage(folder)
    chunks = [read(p) for p in sorted(folder.glob("chunk_????.json"))]
    publications = stop.recorded_commands(command_log)[command_offset:]
    if (status["issued_chunks"]<1 or not audited["packets"] or not status.get("break")
            or stop.verify_publications(chunks,publications)!=status["issued_chunks"]):
        raise ValueError("A claimed harvest must have real model action, stem break and causal camera evidence")
    commands = folder/"verified_arm_publications.json"
    save(commands,dict(positions_in_original_log_start=command_offset,count=len(publications),rows=publications))
    outproof = folder/"verified_vla_stop.json"
    save(outproof,dict(schema=SCHEMA,result=status,inputs=audited["inputs"]|
         fingerprints([folder/"route_stop_result.json",commands,*folder.glob("chunk_????*.json")]),
         actor_controls_arm_only=True))
    return dict(site=site,model=model,drive=ingress,data=str(outproof),status="verified_vla_stop")


def audit_route(output, spec, sites, pins):
    navigation, mission = output/"nav_truth.jsonl",output/"mission.json"
    drive = route.ordered_passages([r for r in route.read_trace(navigation) if r["permitted"]],spec["fixed_waypoints"]) if navigation.is_file() else []
    result = read(mission) if mission.is_file() else {}
    trays = result.get("final_cargo",[])
    records = result.get("captures",[])
    proof = {r["site"]:Path(r["data"]) for r in records}
    if len(proof)!=len(records):
        raise ValueError("Duplicate physical stops must not inflate route coverage")
    for site, path in proof.items():
        receipt = read(path)
        require_hashes(receipt["inputs"])
        if receipt["schema"]!=SCHEMA or receipt["result"]["site"]!=site or receipt["result"]["status"]!="closed_loop_complete":
            raise ValueError("Navigation success cannot substitute for a VLA stop proof")
    passed = [r["waypoint"] for r in drive]==ORDER and result.get("full_route") is True
    all_picked = set(proof)==set(sites) and len(trays)==len(sites) and all(r["inside_tray"] for r in trays)
    report = dict(schema=SCHEMA,waypoints=drive,full_route_driven=passed,requested_sites=sites,
                  verified_sites=sorted(proof),route_vla_pass=bool(passed and all_picked),motion_status=result.get("status"),
                  error=result.get("error"),scope="One original route and its requested stops under stock tray capacity; "
                      "not proof for any fruit outside this enrollment.")
    route_files = [output/"capture_protocol.json",mission,navigation,output/"stem_trace.jsonl"]
    save(output/"verified_route_vla.json",report|dict(inputs=pins|fingerprints([*proof.values(),*(f for f in route_files if f.is_file())])))
    print(json.dumps(report),flush=True)


def run(a):
    import full_local as engine

    check_scope()
    model,layout = fit_entry(a.fit)
    spec,sites,stems,stiffness,pins = source_authority(a,model)
    new_arm = stop.navigation_arm(engine)
    previous_stage = route.stage

    def stage(context,source,scene,settings,targets,wood,chain):
        if chain:
            raise ValueError("No demonstration plan may command the VLA route arm")
        roster = previous_stage(context,source,scene,settings,targets,wood,{})
        prepare_panorama(scene,stems,stiffness)
        return roster

    def no_bootstrap(stack,scene,output,arm_only,map_file=None):
        if arm_only or map_file!=Path(spec["full_map"]):
            raise ValueError("This run requires all original route anchors and the original full map")
        return start_navigation(engine,stack,scene,output,map_file)

    # Stage-only enforces the same world transformation without publishing a ROS message.
    if a.stage_only:
        a.output.mkdir(parents=True,exist_ok=False)
        scene = a.output/"scene"
        roster = stage(engine,Path(spec["source"]),scene,spec,sites,a.wood,{})
        route.add_fixed_parking(scene/"world.sdf",a.fixed_plugin)
        timing.insert_clock(scene,timing.clock_plugin())
        save(a.output/"stage_only.json",dict(schema=SCHEMA,waypoints=ORDER,roster=roster,executed=False,
             actor_inputs=["wrist RGB","chassis panorama","measured proprioception","language"],
             inputs=pins|fingerprints([scene/"world.sdf",scene/"rdk/mission.json"])))
        return

    with ExitStack() as actor_manager:
        controls = None

        def at_stop(context,mission,out,scene,site,object_id,park,obs,wood,chain,ingress):
            nonlocal controls
            if chain:
                raise ValueError("The arm may not receive a teacher trajectory")
            if controls is None:
                urdf = scene/"vehicle.urdf"
                actor = actor_manager.enter_context(wire.connect(Path(model["weights"]),out/"native_vla_actor.log",
                                                  model["weights_sha256"],layout,urdf))
                controls = stop.RouteStopActions(urdf,actor)
            return execute_stop(context,mission,out,scene,site,object_id,park,obs,wood,ingress,controls,a.chunks)

        try:
            with (patch.object(route,"stage",stage),patch.object(route,"save_pick",at_stop),
                  patch.object(engine,"start_stack",no_bootstrap),patch.object(engine,"TaskHarvester",new_arm),
                  timing.patched_arm_clock(engine)):
                route.run(a.plan,a.wood,a.output,simulation_tracking=True,review_parks=True,slow_stop=True,
                          fixed_parking_plugin=a.fixed_plugin)
        finally:
            if a.output.is_dir():
                audit_route(a.output,spec,sites,pins)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","wood","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+name,type=lambda value:Path(value).resolve(),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128,metavar="1..128")
    p.add_argument("--stage-only",action="store_true")
    run(p.parse_args())
