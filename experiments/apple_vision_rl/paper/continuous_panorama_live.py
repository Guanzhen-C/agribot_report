"""Cold-test the panorama-conditioned VLA in the original physical Gazebo orchard."""

import argparse
from collections import deque
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS,causal_sample
from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_orchard_live as live, continuous_wide_precise_servo as servo
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read,save
from .stationary_orchard_multiview import side_views


def synchronized_sources(eyes,stamp,minimum):
    if set(eyes)!={"wrist","center","left","right"}:
        raise ValueError("Require all physical image sources for a panorama")
    pair = {k:causal_sample(q,stamp,MAX_CAMERA_AGE_NS) for k,q in eyes.items()}
    if any(value is None for value in pair.values()):
        return None
    times = [p[0] for p in pair.values()]
    if min(times)<=minimum or max(times)-min(times)>MAX_STEREO_SKEW_NS:
        return None
    return pair


def optical_lineage(root):
    clips = sorted(root.glob("chunk_????.npz"))
    inputs = []
    for packet in clips:
        with np.load(packet,allow_pickle=False) as issued:
            stamp = int(issued["sampled_ns"])
            raw = root/"panorama_sources"/f"{stamp}.npz"
            with np.load(raw,allow_pickle=False) as src:
                eyes = {k:src[k] for k in optics.CAMERA_YAW}
                ns = src["stamps_ns"].tolist()
                expected = np.stack((src["wrist"],optics.project(eyes)))
                if (not np.array_equal(expected,issued["observations"]) or
                        len(ns)!=4 or any(not 0<=stamp-n<=MAX_CAMERA_AGE_NS for n in ns) or
                        max(ns)-min(ns)>MAX_STEREO_SKEW_NS or
                        issued["camera_ns"].tolist()!=[ns[0],min(ns[1:])]):
                    raise ValueError("Native policy inputs cannot be reproduced from the raw camera packet")
            inputs.extend([packet,raw])
    return dict(packets=len(clips),projection=optics.document(),inputs=fingerprints(inputs),
                scope="Camera provenance is not proof of a successful grip.")


def run(a):
    import full_local as engine
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    servo.check_scope()
    checkpoint = read(a.fit)["results"][TCP_AND_JOINTS]
    if (checkpoint.get("overview_panorama")!=optics.document() or
            not checkpoint.get("real_panorama_updates") or checkpoint["real_panorama_windows"]<240):
        raise ValueError("Only weights trained on this exact physically witnessed panorama may start")
    require_hashes({checkpoint["weights"]:checkpoint["weights_sha256"]})
    native_build,native_arm,native_save = engine.prepare,live.observed_arm,live.save
    pinned = fingerprints([a.fit,Path(__file__),Path(optics.__file__)])

    def prepare(*args,**kwargs):
        config = native_build(*args,**kwargs)
        scene = args[1] if len(args)>1 else kwargs["scene"]
        optics.require_mount(config["task_overview_pose"])
        optics.require_mount(side_views(scene))
        world = scene/"world.sdf"
        root = ET.parse(world)
        base = root.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
        base.remove(base.find("sensor[@name='apple_task_overview_wide']"))
        root.write(world,encoding="utf-8")
        config["research_panorama"] = optics.document()
        return config

    def factory(context):
        class RawPanorama(native_arm(context)):
            def __init__(self,*args):
                super().__init__(*args)
                self.sides = {k:deque(maxlen=24) for k in ("left","right")}
                for direction,queue in self.sides.items():
                    self.create_subscription(Image,f"/apple_rl/overview_{direction}/image_raw",
                        lambda msg,q=queue:q.append((live.stamp_ns(msg),msg)),qos_profile_sensor_data)
        return RawPanorama

    def observe(arm,plant,minimum):
        stop = time.monotonic()+8.
        while time.monotonic()<stop:
            rclpy.spin_once(arm,timeout_sec=.02)
            now = arm.get_clock().now().nanoseconds
            q = causal_sample(arm.measured,now,MAX_JOINT_AGE_NS)
            frames = synchronized_sources({"wrist":arm.rgb_frames,"center":arm.overview}|arm.sides,now,minimum)
            if now<=minimum or q is None or frames is None:
                continue
            stamp,q = q
            joint = np.asarray(q,dtype=float)
            xyz,r = plant.pose(joint[:6])
            rgb = {k:live.resize_rgb(live.image_array(packet)) for k,(_,packet) in frames.items()}
            panorama = optics.project({k:rgb[k] for k in optics.CAMERA_YAW})
            stamps = [frames[k][0] for k in ("wrist","center","left","right")]
            folder = a.output/"panorama_sources"
            folder.mkdir(exist_ok=True)
            with (folder/f"{now}.npz").open("xb") as stream:
                np.savez(stream,**rgb,stamps_ns=stamps)
            return now,stamp,[stamps[0],min(stamps[1:])],joint,np.r_[xyz,r.as_quat(),joint[6:].sum()],np.stack((rgb["wrist"],panorama))
        raise TimeoutError("No fresh pixel-level wrist and all three overview sources at the same physical stop")

    def protocol(path,data):
        if path.name=="protocol.json":
            data |= dict(overview_panorama=optics.document(),inputs=data["inputs"]|pinned,
                         actor_inputs=["wrist RGB","synchronized measured chassis RGB panorama","TCP/jaw","six joints","text"])
        return native_save(path,data)

    with (patch.object(engine,"prepare",prepare),patch.object(live,"observed_arm",factory),
          patch.object(live,"synchronized",observe),patch.object(live,"save",protocol)):
        servo.run(a)
    save(a.output/"optical_lineage.json",optical_lineage(a.output))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
