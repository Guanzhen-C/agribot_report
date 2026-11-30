"""Observe one physically witnessed fruit at signed displaced parks, without arm or drive commands."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_STEREO_SKEW_NS, causal_sample
from . import collect, collect_shifted_panorama_training as shifts
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point
from .continuous_orchard_live import add_fixed_parking, image_array, mount_physics, stamp_ns, witnessed_reference
from .joint_stations import read, save
from .original_overview_survey import qualify
from .stationary_orchard_multiview import POSE_BRACKET_NS, base_pose, bracket, optical_contact, pose_at, side_views
from .trace_registered_contact_visibility import classify


SCHEMA = "signed-original-orchard-displaced-park-optical-v1"
TOPICS = {"center":"overview_wide", "left":"overview_left", "right":"overview_right", "wrist":"wrist"}


def close_pose(first, second, distance, angle):
    return (math.dist(first[:3],second[:3])<=distance and
            (Rotation.from_quat(first[3:]).inv()*Rotation.from_quat(second[3:])).magnitude()<=angle)


def panorama_pixel(tcp, old, current):
    x,y,z = registered_point(tcp,old,current)-np.asarray(optics.MOUNT[:3])
    az = math.degrees(math.remainder(math.atan2(y,x)-optics.MOUNT[-1],math.tau))
    el = math.degrees(math.atan2(z,math.hypot(x,y)))
    return [(hi-v)/(hi-lo)*256.-.5 for v,(lo,hi) in zip((az,el),(optics.HORIZONTAL,optics.VERTICAL),strict=True)]


def admit_station(actual, nominal, requested):
    current = base_pose(actual)
    old = base_pose(nominal)
    roll, pitch, yaw = Rotation.from_quat(current[3:]).as_euler("xyz")
    heading = Rotation.from_quat(old[3:]).as_euler("xyz")[2]
    wrap = lambda x: abs(math.remainder(x,math.tau))
    return (math.dist(current[:2],requested[:2])<=.035 and wrap(yaw-requested[2])<=.030 and
            max(abs(roll),abs(pitch))<=.15 and math.dist(current[:2],old[:2])>=.045 and wrap(yaw-heading)>=.035)


def context(a, key):
    registered = read(a.protocol)
    if registered["purpose"]!=shifts.PURPOSE:
        raise ValueError("Require the original map-checked parking variation protocol")
    task, = (r for r in registered["tasks"] if r["key"]==key)
    if task["tree"] in registered["excluded"] or task["offset"]==[0.,0.,0.]:
        raise ValueError("Held trees and replayed nominal views cannot supplement training")
    manifest = read(a.manifest)
    roles = {r["split"] for r in manifest["rows"] if r["tree"]==task["tree"]}
    if roles!={"train"} or manifest["overview_panorama"]!=optics.document():
        raise ValueError("Do not cross whole-tree boundaries or change the camera geometry")
    candidates = [Path(p) for p in registered["inputs"] if Path(p).name=="verified_stow_to_tray.json" and
                  Path(p).parent.name.endswith(task["site"])]
    def mission(proof):
        return proof.parent/"scene/rdk/mission.json"
    proof, = (p for p in candidates if mission(p).is_file() and math.isclose(
              read(mission(p)).get("research_overview_hfov_rad",0.),optics.WIDE_FOV,abs_tol=1.e-8))
    witness = qualify(task|dict(proof=str(proof)),"train")
    if witness is None or witness["reference"]!=task["reference"]:
        raise ValueError("Need independently verified measured contact on the same original fruit")
    bench, fixture = Path(registered["bench"]),Path(registered["fixture"])
    spec = witnessed_reference(Path(task["reference"]),bench)
    if task["site"]!=spec["site"] or not np.allclose(shifts.batch.offset(spec["park"],task["offset"]),
                                                    task["park"],rtol=0.,atol=1.e-6):
        raise ValueError("The displaced park no longer matches the signed original stop")
    phys, = (Path(p) for p in witness["evidence"] if Path(p).name=="physical_pick.json")
    pins = registered["inputs"]|witness["evidence"]|spec["inputs"]|fingerprints([
        a.protocol,a.manifest,mission(proof),Path(__file__),fixture,Path(optics.__file__)])
    require_hashes(pins)
    return task, spec, witness, read(phys), fixture, pins


def capture(a):
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1")
            or os.environ.get("ROS_DISCOVERY_SERVER") or 'id="96"' not in os.environ.get("CYCLONEDDS_URI","")):
        raise RuntimeError("Use only the isolated loopback research Gazebo domain")
    import full_local as engine
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as SensorImage
    from std_msgs.msg import String
    from std_srvs.srv import SetBool

    task,spec,witness,physical,fixture,pins = context(a,a.key)
    target = a.output/task["key"]
    target.mkdir(exist_ok=False)
    scene,trace = target/"scene",target/"stem_trace.jsonl"
    cfg = engine.prepare(spec["source"],scene,True,park_pose=task["park"],whole_task=True,
                         wood_cache=spec["wood"],paper_sites=[task["site"]])
    if cfg["paper_target_site"]!=task["site"]:
        raise ValueError("Wrong original fruit in scene")
    model, = cfg["pickup_stops"][0]["target_models"]
    if physical["model"]!=model:
        raise ValueError("Scene source changed the original fruit identity")
    optics.require_mount(side_views(scene))
    optics.require_mount(cfg["task_overview_pose"])
    mount_physics(scene,spec["physics"],trace,spec["grip_stiffness"])
    add_fixed_parking(scene/"world.sdf",fixture)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    cameras = {key:deque(maxlen=18) for key in TOPICS}
    telemetry = deque(maxlen=64)

    def incoming(message):
        row = json.loads(message.data)
        stamp = round(row["stamp"]*1.e9)
        same = [f for f in row["fruits"] if f["model"]==model]
        if stamp>0 and len(same)==1:
            fruit = same[0]
            telemetry.append((stamp,dict(base=base_pose(row["base_in_world"]),
                socket=base_pose(fruit["socket_in_world"]+fruit["orientation_in_world"]),
                speed=float(row["base_speed"]))))

    with collect.simulation_slot(),ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        stack.enter_context(engine.gazebo(scene,target/"gazebo.log"))
        stack.enter_context(engine.managed("fruit_observer",["/usr/bin/python3","-m",
             "agribot_hil_apple.fruit_observer","--ros-args","-p","use_sim_time:=true"],target))
        node = rclpy.create_node("park_rgb_read_only",parameter_overrides=[Parameter("use_sim_time",value=True)])
        stack.callback(node.destroy_node)
        node.create_subscription(String,"/hil/fruit/observations",incoming,qos_profile_sensor_data)
        for tag,key in TOPICS.items():
            topic = f"/apple_rl/{key}/image_raw"
            node.create_subscription(SensorImage,topic,lambda m,q=cameras[tag]:q.append((stamp_ns(m),m)),qos_profile_sensor_data)
        client = node.create_client(SetBool,"/apple_rl/park_fixed")
        deadline = time.monotonic()+18.
        for_zero = None
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.03)
            if telemetry and telemetry[-1][1]["speed"]<.02 and rclpy.ok() and client.service_is_ready():
                for_zero = telemetry[-1]
                break
        if for_zero is None:
            raise TimeoutError("No settled measured base, physical fruit and parking service")
        before = for_zero[1]["base"]
        if not admit_station(before,physical["base_in_world"],task["park"]):
            raise RuntimeError("Measured pose does not verify the distinct registered station")
        job = client.call_async(SetBool.Request(data=True))
        rclpy.spin_until_future_complete(node,job,timeout_sec=6.)
        if not job.done() or job.result() is None or not job.result().success:
            raise RuntimeError("The real Gazebo fixed-parking constraint was not established")
        start,deadline = node.get_clock().now().nanoseconds,time.monotonic()+16.
        frames = None
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.02)
            now = node.get_clock().now().nanoseconds
            if frames is None:
                fresh = {key:causal_sample(queue,now,MAX_CAMERA_AGE_NS) for key,queue in cameras.items()}
                if any(r is None for r in fresh.values()):
                    continue
                stamps = [r[0] for r in fresh.values()]
                if min(stamps)<=start or max(stamps)-min(stamps)>MAX_STEREO_SKEW_NS:
                    continue
                frames = fresh
            brackets = {tag:bracket(telemetry,row[0]) for tag,row in frames.items()}
            if all(pair is not None and pair[0][0]>start for pair in brackets.values()):
                break
            if now-min(row[0] for row in frames.values())>POSE_BRACKET_NS:
                frames = None
        else:
            save(target/"timing_diagnostic.json",dict(telemetry_ns=[r[0] for r in telemetry],
                camera_ns={k:[t for t,_ in v] for k,v in cameras.items()},parking_ns=start))
            raise TimeoutError("No independent synchronized exposures and bracketing true base/fruit poses")
        raw = {key:image_array(record[1]).copy() for key,record in frames.items()}
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    active = [e["event"] for e in events if e.get("fruit")==model]
    if active!=["anchored"]:
        raise RuntimeError("The optical label requires the same untouched anchored fruit")
    used = [row for pair in brackets.values() for _,row in pair]
    if not all(close_pose(row["base"],before,.002,.015) and row["speed"]<.02 and
               close_pose(row["socket"],used[0]["socket"],.002,.015) for row in used):
        raise RuntimeError("Camera evidence includes base or fruit movement")
    grip = witness["runs"][0]["grip_witness"]["xyz_m"]
    old = base_pose(physical["base_in_world"])
    contact = old[:3]+Rotation.from_quat(old[3:]).apply(grip)
    if math.dist(contact,used[0]["socket"][:3])>.075:
        raise RuntimeError("The physically verified grasp does not match the current same-fruit socket")
    exposure = {}
    for tag,photo in raw.items():
        if photo.shape!=(480,640,3):
            raise ValueError("The camera geometry changed")
        t = frames[tag][0]
        pair = brackets[tag]
        chassis = pose_at(tuple((s,r["base"]) for s,r in pair),t)
        Image.fromarray(photo).save(target/(tag+".png"))
        exposure[tag] = dict(stamp_ns=t,actual_base=chassis.tolist(),bracket=[dict(stamp_ns=s,
            base=r["base"].tolist(),socket=r["socket"].tolist(),speed=r["speed"]) for s,r in pair])
    label = panorama_pixel(grip,old,exposure["center"]["actual_base"])
    rays = {k:classify(optical_contact(grip,old,exposure[k]["actual_base"],optics.MOUNT,yaw),
            optics.WIDE_FOV,raw[k]) for k,yaw in optics.CAMERA_YAW.items()}
    seen = all(7<=v<249 for v in label) and any(r["status"]=="supported" for r in rays.values())
    pins |= fingerprints([scene/"world.sdf",scene/"rdk/mission.json",trace,*[target/(k+".png") for k in raw]])
    require_hashes(pins)
    result = dict(key=task["key"],site=task["site"],tree=task["tree"],requested=task["park"],model=model,
        view=exposure,anchor_source=witness["proof"],supervision_pixel=label,visual_corroborated=bool(seen),rays=rays,
        inputs=pins,scope="Unactuated optical capture; measured grasp is label-only. No trajectory or harvest proof.")
    save(target/"capture.json",result)
    print(json.dumps({k:result[k] for k in ("key","site","supervision_pixel","visual_corroborated")}),flush=True)


def campaign(a):
    protocol = read(a.protocol)
    require_hashes(protocol["inputs"])
    a.output.mkdir(parents=True,exist_ok=False)
    rows = []
    for task in protocol["tasks"]:
        key = task["key"]
        args = [sys.executable,"-u","-m",__spec__.name,"--manifest",str(a.manifest),
                "--protocol",str(a.protocol),"--output",str(a.output),"--key",key]
        with (a.output/(key+".log")).open("x") as stream:
            result = subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=False)
        report = a.output/key/"capture.json"
        result = dict(key=key,exit=result.returncode,capture=str(report) if report.exists() else None)
        rows.append(result)
        print(json.dumps(result),flush=True)
    save(a.output/"summary.json",dict(schema=SCHEMA,results=rows,
        inputs=fingerprints([a.manifest,a.protocol,Path(__file__),*[Path(r["capture"]) for r in rows if r["capture"]]])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","protocol","output"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--key")
    args = parser.parse_args()
    (capture if args.key else campaign)(args)
