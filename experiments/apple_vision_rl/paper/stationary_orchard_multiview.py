"""Compare physically rendered directions at a measured fixed stop, without policy input."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_STEREO_SKEW_NS, causal_sample
from ..task_vla_wire import OVERVIEW_FOV
from . import continuous_orchard_live as live
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .observe_wider_overview import WIDE_FOV, extra_view
from .trace_registered_contact_visibility import classify

YAW = {"stock":0., "wide":0., "left":math.radians(55.), "right":math.radians(-55.)}
POSE_BRACKET_NS = 200_000_000


def oriented(mount_rpy, yaw):
    return Rotation.from_euler("z",yaw)*Rotation.from_euler("xyz",mount_rpy)


def side_views(scene):
    extra_view(scene)
    xml = scene/"world.sdf"
    doc = ET.parse(xml)
    base = doc.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
    wide = base.find("sensor[@name='apple_task_overview_wide']")
    pose_node = wide.find("pose")
    mount = np.fromstring(pose_node.text,sep=" ")
    if mount.shape!=(6,) or pose_node.attrib:
        raise ValueError("Expected the calibrated camera pose relative to base_link")
    for name in ("left","right"):
        sensor = ET.fromstring(ET.tostring(wide))
        sensor.set("name","apple_task_overview_"+name)
        sensor.find("pose").text = " ".join(map(str,np.r_[mount[:3],oriented(mount[3:],YAW[name]).as_euler("xyz")]))
        plugin = sensor.find("plugin")
        plugin.set("name","apple_task_overview_"+name+"_camera")
        plugin.find("camera_name").text = "overview_"+name
        plugin.find("frame_name").text = "apple_task_overview_"+name+"_optical"
        base.append(sensor)
    doc.write(xml,encoding="utf-8")
    return mount


def base_pose(value):
    pose = np.asarray(value,dtype=float)
    if pose.shape!=(7,) or not np.isfinite(pose).all() or not math.isclose(np.linalg.norm(pose[3:]),1.,abs_tol=1.e-5):
        raise ValueError("Expected a measured unit-quaternion Gazebo base pose")
    return pose


def bracket(history, stamp):
    before = causal_sample(history,stamp,POSE_BRACKET_NS)
    after = min((r for r in history if 0 < r[0]-stamp <= POSE_BRACKET_NS),key=lambda r:r[0],default=None)
    return None if before is None or after is None else (before,after)


def pose_at(witness, stamp):
    (low,p),(high,q) = witness
    t = (stamp-low)/(high-low)
    attitude = Slerp([0.,1.],Rotation.from_quat([p[3:],q[3:]]))([t]).as_quat()[0]
    return np.r_[(1.-t)*p[:3]+t*q[:3], attitude]


def optical_contact(tcp, previous_pose, current_pose, mount, yaw):
    p,q = base_pose(previous_pose),base_pose(current_pose)
    world_point = p[:3]+Rotation.from_quat(p[3:]).apply(tcp)
    contact_base = Rotation.from_quat(q[3:]).inv().apply(world_point-q[:3])
    return oriented(mount[3:],yaw).inv().apply(contact_base-mount[:3])


def show(a):
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Camera direction comparison is limited to private software Gazebo")
    import full_local as engine
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as SensorImage
    from std_msgs.msg import String

    witness = read(a.audit)
    require_hashes(witness["evidence"])
    pick, = (Path(p) for p in witness["evidence"] if Path(p).name=="physical_pick.json")
    old_pose = base_pose(read(pick)["base_in_world"])
    tcp = np.asarray(witness["runs"][0]["grip_witness"]["xyz_m"])
    spec = live.witnessed_reference(a.reference,a.bench)
    if witness["site"]!=spec["site"] or not np.allclose(witness["park"],spec["park"],rtol=0.,atol=1.e-6):
        raise ValueError("The old witnessed grip comes from a different original scene")
    a.output.mkdir(parents=True,exist_ok=False)
    scene = a.output/"scene"
    cfg = engine.prepare(spec["source"],scene,True,park_pose=spec["park"],whole_task=True,
                         wood_cache=spec["wood"],paper_sites=[spec["site"]])
    mount = side_views(scene)
    if not np.allclose(mount,cfg["task_overview_pose"],rtol=0.,atol=1.e-8):
        raise ValueError("The camera SDF and mission extrinsic differ")
    live.mount_physics(scene,spec["physics"],a.output/"stem_trace.jsonl",spec["grip_stiffness"])
    live.add_fixed_parking(scene/"world.sdf",a.fixed_plugin)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    views = {tag:deque(maxlen=16) for tag in YAW}
    telemetry = deque(maxlen=40)
    managed = engine.managed

    def sim_timed_observer(name,command,*args,**kwargs):
        if name=="fruit_observer":
            command = [*command,"--ros-args","-p","use_sim_time:=true"]
        return managed(name,command,*args,**kwargs)

    def base_observation(message):
        row = json.loads(message.data)
        stamp = round(row["stamp"]*1.e9)
        if stamp>0:
            telemetry.append((stamp,base_pose(row["base_in_world"])))

    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        with patch.object(engine,"managed",sim_timed_observer):
            live.bringup(engine,stack,scene,a.output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",a.output)
        stack.callback(arm.destroy_node)
        arm.create_subscription(String,"/hil/fruit/observations",base_observation,qos_profile_sensor_data)
        for tag, queue in views.items():
            topic = "overview" if tag=="stock" else "overview_"+tag
            arm.create_subscription(SensorImage,f"/apple_rl/{topic}/image_raw",
                                    lambda m,q=queue:q.append((live.stamp_ns(m),m)),qos_profile_sensor_data)
        arm.parking_fixture(True)
        start = arm.get_clock().now().nanoseconds
        stop = time.monotonic()+14.
        frames = None
        while time.monotonic()<stop:
            rclpy.spin_once(arm,timeout_sec=.02)
            now = arm.get_clock().now().nanoseconds
            if frames is None:
                fresh = {kind:causal_sample(q,now,MAX_CAMERA_AGE_NS) for kind,q in views.items()}
                if any(row is None for row in fresh.values()):
                    continue
                stamps = [row[0] for row in fresh.values()]
                if min(stamps)<=start or max(stamps)-min(stamps)>MAX_STEREO_SKEW_NS:
                    continue
                frames = fresh
            brackets = {tag:bracket(telemetry,row[0]) for tag,row in frames.items()}
            if all(pair is not None and pair[0][0]>start for pair in brackets.values()):
                break
            if now-min(row[0] for row in frames.values())>POSE_BRACKET_NS:
                frames = None
        else:
            save(a.output/"timing_diagnostic.json",dict(parking_ns=start,sim_ns=now,
                telemetry_ns=[t for t,_ in telemetry],camera_ns={k:[t for t,_ in q] for k,q in views.items()}))
            raise TimeoutError("No four simultaneous camera headers bracketed by post-parking pose telemetry")
        raw = {tag:live.image_array(frame).copy() for tag,(_,frame) in frames.items()}
    eligible = [p for bounds in brackets.values() for _,p in bounds]
    for pose in eligible:
        if (math.dist(pose[:2],spec["park"][:2])>.06 or
                (Rotation.from_quat(pose[3:]).inv()*Rotation.from_quat(old_pose[3:])).magnitude()>.10 or
                any(math.dist(pose[:3],other[:3])>.005 or
                    (Rotation.from_quat(pose[3:]).inv()*Rotation.from_quat(other[3:])).magnitude()>.015
                    for other in eligible)):
            raise RuntimeError("Pose telemetry does not establish an unchanged signed parking view")
    panel = Image.new("RGB",(1280,1016),(20,24,27))
    details, files = {}, []
    for n,tag in enumerate(YAW):
        stamp = frames[tag][0]
        pose = pose_at(brackets[tag],stamp)
        lens = OVERVIEW_FOV if tag=="stock" else WIDE_FOV
        result = classify(optical_contact(tcp,old_pose,pose,mount,YAW[tag]),lens,raw[tag])
        pic = Image.fromarray(raw[tag])
        file = a.output/(tag+".png")
        pic.save(file)
        files.append(file)
        x,y = n%2*640,n//2*508
        panel.paste(pic,(x,y+28))
        painter = ImageDraw.Draw(panel)
        painter.text((x+10,y+8),f"{tag} / {result['status']}",fill="white")
        if result["uv"] is not None:
            u,v = result["uv"]
            u,v = x+u/.4,y+28+(v-32)/.4
            painter.ellipse((u-11,v-11,u+11,v+11),outline="yellow",width=4)
        details[tag] = result|dict(stamp_ns=stamp,actual_base=pose.tolist(),
            bracketing=[[t,p.tolist()] for t,p in brackets[tag]],yaw_offset_rad=YAW[tag],horizontal_fov_rad=lens)
    panel.save(a.output/"four_lenses.png")
    save(a.output/"vision.json",dict(site=spec["site"],tree=witness["tree"],split=witness["split"],
         directions=details,inputs=witness["evidence"]|fingerprints([a.audit,Path(__file__),scene/"world.sdf",*files,
             a.output/"four_lenses.png"]),
         scope="Raw RGB visibility only. The signed proof annotates pixels after capture and is never model input."))
    print(json.dumps(dict(site=spec["site"],views={k:r["status"] for k,r in details.items()})),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fixed-plugin","audit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    show(p.parse_args())
