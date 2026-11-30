"""Measure whether a wider physical camera can see two original stationary orchard targets."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..continuous_chunk import camera_pair, MAX_CAMERA_AGE_NS
from ..task_vla_wire import OVERVIEW_FOV
from . import continuous_orchard_live as live
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .trace_registered_contact_visibility import classify


WIDE_FOV = math.radians(104.)


def extra_view(scene):
    xml = scene/"world.sdf"
    doc = ET.parse(xml)
    base = doc.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
    overview = base.find("sensor[@name='apple_task_overview']")
    if not math.isclose(float(overview.findtext("camera/horizontal_fov")), OVERVIEW_FOV):
        raise ValueError("Preserve the original camera for the comparison")
    other = ET.fromstring(ET.tostring(overview))
    other.set("name","apple_task_overview_wide")
    plugin = other.find("plugin")
    plugin.set("name","apple_task_overview_wide_camera")
    plugin.find("camera_name").text = "overview_wide"
    plugin.find("frame_name").text = "apple_task_overview_wide_optical"
    other.find("camera/horizontal_fov").text = str(WIDE_FOV)
    base.append(other)
    doc.write(xml,encoding="utf-8")


def capture(a):
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The new diagnostic camera is only allowed in the private software domain 95")
    import full_local as engine
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image as SensorImage

    spec = live.witnessed_reference(a.reference,a.bench)
    truth = read(a.audit)
    require_hashes(truth["evidence"])
    if truth["site"]!=spec["site"] or not np.allclose(truth["park"],spec["park"],rtol=0.,atol=1.e-6):
        raise ValueError("The measured prior grip must come from this fixed parked scene")
    tcp = np.asarray(truth["runs"][0]["grip_witness"]["xyz_m"])
    a.output.mkdir(parents=True,exist_ok=False)
    scene = a.output/"scene"
    cfg = engine.prepare(spec["source"],scene,True,park_pose=spec["park"],whole_task=True,
                         wood_cache=spec["wood"],paper_sites=[spec["site"]])
    extra_view(scene)
    trace = a.output/"stem_trace.jsonl"
    live.mount_physics(scene,spec["physics"],trace,spec["grip_stiffness"])
    live.add_fixed_parking(scene/"world.sdf",a.fixed_plugin)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    wide = deque(maxlen=8)
    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine,stack,scene,a.output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",a.output)
        stack.callback(arm.destroy_node)
        arm.create_subscription(SensorImage,"/apple_rl/overview_wide/image_raw",
                                lambda m:wide.append((live.stamp_ns(m),m)),qos_profile_sensor_data)
        before = arm.wait_observation()["base_in_world"]
        if math.dist(before[:2],spec["park"][:2])>.06:
            raise RuntimeError("Both optical rays require the same signed parked base")
        arm.parking_fixture(True)
        start = arm.get_clock().now().nanoseconds
        deadlines = time.monotonic()+10.
        while time.monotonic()<deadlines:
            rclpy.spin_once(arm,timeout_sec=.04)
            now = arm.get_clock().now().nanoseconds
            views = camera_pair(now,arm.overview,wide)
            if views and min(t for t,_ in views)>start and all(now-t<=MAX_CAMERA_AGE_NS for t,_ in views):
                break
        else:
            raise TimeoutError("No simultaneous raw RGB for both fields of view")
        images = [live.image_array(msg) for _,msg in views]
        after = arm.wait_observation()["base_in_world"]
        if math.dist(before[:3],after[:3])>.005 or (Rotation.from_quat(before[3:]).inv()*
                Rotation.from_quat(after[3:])).magnitude()>.015:
            raise RuntimeError("The robot moved between the camera frames")
    mount = np.asarray(cfg["task_overview_pose"])
    contact = Rotation.from_euler("xyz",mount[3:]).inv().apply(tcp-mount[:3])
    output = {}
    panel = Image.new("RGB",(1280,508),(20,24,27))
    for col,(tag,bearing,photo) in enumerate(zip(("stock","wide"),(OVERVIEW_FOV,WIDE_FOV),images,strict=True)):
        pic = Image.fromarray(photo)
        pic.save(a.output/(tag+".png"))
        result = classify(contact,bearing,photo)
        panel.paste(pic,(col*640,28))
        painter = ImageDraw.Draw(panel)
        painter.text((col*640+10,8),f"{tag}: {math.degrees(bearing):.1f} degrees / {result['status']}",fill="white")
        if result["uv"] is not None:
            u,v = result["uv"]
            u,v = col*640+u/.4,28+(v-32)/.4
            painter.ellipse((u-11,v-11,u+11,v+11),outline="yellow",width=4)
        output[tag] = result
    panel.save(a.output/"overview_comparison.png")
    save(a.output/"vision.json",dict(site=spec["site"],views=output,frame_times_ns=[t for t,_ in views],
        evidence=fingerprints([a.audit,Path(__file__),scene/"world.sdf",a.output/"stock.png",a.output/"wide.png"]),
        scope="Lens-only observation from stationary Gazebo. No VLA commands or result claims."))
    print(json.dumps(output),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fixed-plugin","audit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    capture(p.parse_args())
