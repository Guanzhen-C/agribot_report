"""Bind actual driven training-tree empty pinches to an independent physical teacher."""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_GAP_M, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_actual_empty_jaw_recovery as recovery
from . import collect_driven_training_native_failures as driven
from . import collect_visited_full_harvest as visited, orchard_stowed_collection as stock
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point
from .joint_stations import read, save
from .register_latest_policy_handoffs import external_contact


def offset_park(actual,nominal):
    yaw = float(Rotation.from_quat(actual[3:]).as_euler("xyz")[2])
    angular = math.remainder(yaw-nominal[2],math.tau)
    dx,dy = np.asarray(actual[:2])-nominal[:2]
    if math.hypot(dx,dy)>.18 or abs(angular)>.18:
        raise ValueError("Actual driven park does not match the independently taught station")
    c,s = math.cos(nominal[2]),math.sin(nominal[2])
    delta = [float(c*dx+s*dy),float(-s*dx+c*dy),angular]
    return stock.offset(nominal,delta),delta


def sensor_packet(path,raw,stamp):
    with np.load(path,allow_pickle=False) as packet, np.load(raw,allow_pickle=False) as camera:
        ns = int(packet["sampled_ns"])
        ages = camera["stamps_ns"]
        views = np.stack((camera["wrist"],optics.project({k:camera[k] for k in optics.CAMERA_YAW})))
        if (ns!=stamp or not np.array_equal(views,packet["observations"]) or len(ages)!=4 or
                max(ages)-min(ages)>MAX_STEREO_SKEW_NS or any(not 0<=ns-t<=MAX_CAMERA_AGE_NS for t in ages) or
                list(packet["camera_ns"])!=[ages[0],min(ages[1:])] or not 0<=ns-int(packet["joint_ns"])<=MAX_JOINT_AGE_NS):
            raise ValueError("The four causal real camera exposures and measured joint decision must match")
        q,tcp = packet["joints"],packet["measured"]
    if (not np.isfinite(np.r_[q,tcp]).all() or not .001<=tcp[7]<=MAX_GAP_M+.0018 or
            not np.isclose(q[-2:].sum(),tcp[7],rtol=0.,atol=1.e-6)):
        raise ValueError("Require original measured, not commanded, gripper and arm state")
    return dict(raw=path,joints=q,tcp=tcp,stamp=ns)


def open_pose_candidates(rows,plant,target,attitude,limit):
    options = []
    for row in rows:
        q,tcp = row["joints"],row["tcp"]
        q6 = q[:6]
        distance,heading,visible = visited.bearing(tcp,target)
        if not (tcp[7]>=recovery.OPEN_JAW and .170<=distance<=.50 and
                np.all(q6>=plant.lower+.024) and np.all(q6<=plant.upper-.024) and np.max(abs(q6-stock.STOW[:6]))>=.24):
            continue
        axis = Rotation.from_quat(tcp[3:7]).apply([0.,1.,0.])
        error = np.degrees(np.arccos(np.clip(abs(axis@attitude.apply([0.,1.,0.])),0.,1.)))
        options.append((abs(distance-.29)+.03*max(heading,0.),row|dict(
            distance=float(distance),heading=float(heading),jaw_axis_error_deg=float(error),inside_frustum=bool(visible),
            role=recovery.PERTURBED,staging_total_gap_m=.0045)))
    picks = []
    for _,candidate in sorted(options,key=lambda v:(v[0],v[1]["stamp"])):
        if any(abs(candidate["stamp"]-r["stamp"])<800_000_000 or
               np.max(abs(candidate["joints"][:6]-r["joints"][:6]))<.15 for r in picks):
            continue
        picks.append(candidate)
        if len(picks)==limit:
            break
    return picks


def run(a):
    manifest = read(a.manifest)["rows"]
    held = {r["tree"] for r in manifest if r["split"]!="train"}
    train = {(r["site"],r["tree"]) for r in manifest if r["split"]=="train"}
    pins = fingerprints([a.manifest,a.fixed_plugin,Path(__file__)])
    tasks,common = [],None
    for spec,root in a.pair:
        obs_file = root/"driven_training_feedback.json"
        registration,obs = read(spec),read(obs_file)
        site,tree = registration["site"],registration["tree"]
        if (registration["schema"]!=driven.SCHEMA or obs["schema"]!=driven.SCHEMA or
                obs["result"]["site"]!=site or obs["result"]["tree"]!=tree or tree in held or (site,tree) not in train):
            raise ValueError("Only frozen training fruit can supply native recovery starts")
        stop_path = root/"episodes"/site/"route_stop_result.json"
        closed = read(stop_path)
        if closed["status"]!="incomplete" or closed["site"]!=site or closed["tray"] or closed["issued_chunks"]!=obs["result"]["issued"]:
            raise ValueError("The driven run must actually stop without the fruit")
        native = root/"scene/vehicle.urdf"
        trace = root/"native_gripper_contact.jsonl"
        route,scene = root/"capture_protocol.json",root/"scene/world.sdf"
        route_meta = read(route)
        plugin = ET.parse(scene).find(".//plugin[@name='apple_research_gripper_observer']")
        if (plugin is None or Path(plugin.findtext("trace"))!=trace or plugin.attrib["filename"]!=registration["observer"] or
                route_meta["training_driven_scope"]!=driven.SCHEMA or Path(route_meta["plan"])!=Path(registration["plan"]) or
                Path(route_meta["fixed_parking_plugin"])!=a.fixed_plugin or route_meta["input_coordinates"] is not False or
                Path(registration["nominal"])==spec):
            raise ValueError("Require the native driven capture with a passive isolated contact witness")
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        first = external_contact(records)
        if not records or first!=obs["result"]["first_external_contact_ns"]:
            raise ValueError("Do not use an unobserved or already loaded gripper")
        loaded = Path(registration["nominal"])
        physical,taught_urdf = loaded.parent/"physical_pick.json",loaded.parent/"scene/vehicle.urdf"
        teacher = read(loaded)
        teacher_doc = loaded.parents[2]/"protocol.json"
        original = read(teacher_doc)
        if ((teacher["site"],teacher["tree"],teacher["schema"])!=(site,tree,stock.SCHEMA) or len(teacher["tray_witnesses"])!=5 or
                original["schema"]!=stock.SCHEMA or Path(original["fixture"])!=a.fixed_plugin):
            raise ValueError("Require a real same-fruit teacher, not a geometry-only reference")
        bank = {k:original[k] for k in ("schema","source","bench")}
        if common is not None and bank!=common:
            raise ValueError("All training recoveries must use the same original orchard")
        common = bank
        tape = Path(teacher["episode"])/"samples.jsonl"
        additions = fingerprints([spec,obs_file,stop_path,native,taught_urdf,trace,route,scene,loaded,physical,tape,teacher_doc])
        if additions[str(native.resolve())]!=additions[str(taught_urdf.resolve())]:
            raise ValueError("The actual collected model and teacher disagree on mounted actuators")
        for group in (registration["inputs"],obs["inputs"],route_meta["inputs"],teacher["signed"],original["inputs"],additions):
            if any(pins[k]!=group[k] for k in pins.keys() & group.keys()):
                raise ValueError("The reported driven data, contact trace and physical teacher changed")
            pins |= group
        proof = read(physical)
        stamp = round(proof["grip"]["sim_s"]*1.e9)
        near = max((r for t,r in index_frames(tape).items() if 0<=stamp-t<=125_000_000 and
                    age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),key=lambda r:r["feedback_ns"])
        base = closed["parked_base_in_world"]
        xy,delta = offset_park(base,teacher["park"])
        target = registered_point(near["measured"][:3],proof["base_in_world"],base)
        r = Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(proof["base_in_world"][3:])
        attitude = r*Rotation.from_quat(near["measured"][3:7])
        rows,open_rows = [], []
        for item in obs["records"]:
            ns = item["stamp_ns"]
            low = item["low_before_any_observed_contact"]
            eligible = a.include_perturbations and item["aperture_m"]>=recovery.OPEN_JAW and (first is None or ns<first-150_000_000)
            if not low and not eligible:
                continue
            packet = Path(item["packet"])
            raw = stop_path.parent/"panorama_sources"/f"{ns}.npz"
            if (packet.parent!=stop_path.parent or str(packet) not in obs["inputs"] or str(raw) not in obs["inputs"] or
                    (first is not None and ns>=first-150_000_000)):
                raise ValueError("The actual measured frame must predate any observed grasp/contact")
            registered = sensor_packet(packet,raw,ns)
            if not np.isclose(registered["tcp"][7],item["aperture_m"],rtol=0.,atol=1.e-7):
                raise ValueError("The original actuator receipt and training observation disagree")
            (rows if low else open_rows).append(registered)
        arm = NativeChunk(native).arm
        selected = recovery.empty_observations(rows,first,arm,target,attitude,limit=a.per_tree)
        if not selected and a.include_perturbations:
            selected = open_pose_candidates(open_rows,arm,target,attitude,a.per_tree)
        for i,result in enumerate(selected,1):
            staging = {k:result[k] for k in ("staging_total_gap_m",) if k in result}
            tasks.append({k:teacher[k] for k in ("site","tree","reference")} | dict(
                key=f"{site}_driven_reopen_{i:02d}",park=xy,offset=delta,from_archive=str(result["raw"]),capture_root=str(root),
                archived_joints=result["joints"].tolist(),archived_ns=result["stamp"],screening_distance_m=result["distance"],
                screening_heading=result["heading"],initial_error_deg=result["jaw_axis_error_deg"],
                correction_role=result["role"],geometric_frustum_record=result["inside_frustum"]) | staging)
    if len({r["tree"] for r in tasks})<(1 if a.collection_only else 2):
        raise ValueError("Insufficient independent actual driven empty-pinch trees")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",common|dict(inputs=pins,fixture=str(a.fixed_plugin),excluded=sorted(held),tasks=tasks,
         empty_jaw_recovery=recovery.SCHEMA,collection_only=a.collection_only,full_visited_schema=recovery.visited.SCHEMA,
         intervention_is_training_only=a.include_perturbations,
         scope="Measured precontact recovery starts on original driven training plots only. Re-record with physical same-fruit custody, "
               "not a VLA success; no action or target supplied during evaluation."))
    print(json.dumps(dict(tasks=[(r["key"],r["archived_ns"],r["screening_distance_m"]) for r in tasks])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","fixed-plugin","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--pair",nargs=2,type=lambda s:Path(s).resolve(),action="append",required=True,
                   metavar=("DRIVEN_REGISTRATION","DRIVEN_TRIAL"))
    p.add_argument("--per-tree",type=int,choices=(1,2),default=2)
    p.add_argument("--collection-only",action="store_true")
    p.add_argument("--include-perturbations",action="store_true")
    run(p.parse_args())
