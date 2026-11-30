"""Use the parked VLA's measured feedback and certified native actions at a route stop."""

from collections import deque
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from .. import native_joint_policy_wire as native, orchard_overview_panorama as optics
from ..continuous_chunk import MAX_JOINT_AGE_NS, causal_sample
from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..parked_scene import FINGERS, JOINTS
from . import continuous_feasible_ensemble as ensemble, continuous_orchard_live as live
from .continuous_joint_live import ObservedPacket
from .continuous_panorama_live import synchronized_sources
from .continuous_receding_check import wait_for_still
from .continuous_sim_finger_roundoff import normalize_feedback
from .joint_stations import save


def recorded_commands(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def verify_publications(chunks, published):
    issued = [chunk for chunk in chunks if chunk.get("issued")]
    if len(issued)!=len(published):
        raise ValueError("Each actual arm publication must correspond to one VLA prefix")
    for chunk,msg in zip(issued,published,strict=True):
        expected = chunk["execution"]
        if (not chunk.get("finished") or msg["sim_time_ns"]!=expected["published_ns"]
                or msg["joint_names"]!=JOINTS+FINGERS
                or not np.array_equal(msg["positions"],expected["native_setpoints"])
                or not np.array_equal(msg["delays_sec"],expected["native_delays_sec"])):
            raise ValueError("The actual arm publication differs from the checked VLA command")
    return len(issued)


def navigation_arm(engine):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    class RouteArm(live.observed_arm(engine)):
        def __init__(self, scenario, output, *unused):
            super().__init__(scenario,output)
            self.sides = {key:deque(maxlen=24) for key in ("left","right")}
            for key,queue in self.sides.items():
                self.create_subscription(Image,f"/apple_rl/overview_{key}/image_raw",
                    lambda msg,q=queue:q.append((live.stamp_ns(msg),msg)),qos_profile_sensor_data)
            self.report["object_pose_source"] = "Gazebo for safety scene and outcome witness only"
            self.report["fine_alignment"] = "Native VLA RGB, measurements and language; no scripted arm motion"

        def pick(self, *args, **kwargs):
            raise RuntimeError("A legacy pick cannot run on the VLA route")

        def stow(self):
            raise RuntimeError("The action model must stow itself before drive resumes")

    return RouteArm


def snapshot(arm, plant, minimum, out):
    import rclpy

    timeout = time.monotonic()+8.
    while time.monotonic()<timeout:
        rclpy.spin_once(arm,timeout_sec=.02)
        now = arm.get_clock().now().nanoseconds
        state = causal_sample(arm.measured,now,MAX_JOINT_AGE_NS)
        views = synchronized_sources({"wrist":arm.rgb_frames,"center":arm.overview}|arm.sides,now,minimum)
        if now<=minimum or state is None or views is None:
            continue
        joints = np.asarray(state[1],dtype=float)
        xyz, attitude = plant.pose(joints[:6])
        images = {k:live.resize_rgb(live.image_array(msg)) for k,(_,msg) in views.items()}
        rgb = np.stack((images["wrist"],optics.project({k:images[k] for k in optics.CAMERA_YAW})))
        times = [views[k][0] for k in ("wrist","center","left","right")]
        folder = out/"panorama_sources"
        folder.mkdir(exist_ok=True)
        with (folder/f"{now}.npz").open("xb") as stream:
            np.savez(stream,**images,stamps_ns=times)
        return (now,state[0],[times[0],min(times[1:])],joints,
                np.r_[xyz,attitude.as_quat(),joints[6:].sum()],rgb)
    raise TimeoutError("No fresh synchronized wrist, panorama and arm measurement at this stop")


class RouteStopActions:
    def __init__(self, urdf: Path, actor):
        self.native = NativeChunk(urdf)
        self.plant = self.native.arm
        self.bounds = live.limits(urdf)
        self.actor = actor

    def run_chunk(self, arm, previous, record):
        from moveit_msgs.srv import GetStateValidity

        packet,compiled,issued,published_ns = None,None,0,None
        certificates = {}
        send,wait = arm.send_samples,arm.wait_joint_goal

        def observe(watched,plant,minimum):
            nonlocal packet
            raw = snapshot(watched,plant,minimum,record.parent)
            packet = ObservedPacket(raw)
            return raw

        def compile(anchor,actions,t,now,measured,bounds,collision):
            key = np.ascontiguousarray(actions,dtype="<f8").tobytes()
            joints = certificates[key]
            if not np.array_equal(anchor,packet.state[:8]):
                raise ValueError("Model certificate does not belong to this arm and RGB packet")
            actual,_ = normalize_feedback(measured,*bounds[:2])
            return compile_timed_prefix(anchor,actions,t,now,actual,*bounds,
                                        native.cert_solver(anchor,actions,joints),collision,self.plant.pose)

        def select(images,anchor,language):
            if packet is None or images is not packet.views or not np.array_equal(anchor,packet.anchor):
                raise ValueError("Refuse any unmeasured observation substituting for the physical state")
            proposals, native_joints = [], []
            for _ in range(ensemble.CANDIDATES):
                actions,joints,_ = self.actor(images,packet.state,language)
                native.check_certificate(self.native,packet.state,actions,joints)
                key = np.ascontiguousarray(actions,dtype="<f8").tobytes()
                if key in certificates and not np.array_equal(certificates[key],joints):
                    raise ValueError("Two native joint branches cannot share one ambiguous action")
                certificates[key] = joints
                proposals.append(actions)
                native_joints.append(joints.tolist())
                packet.requests += 1

            def state_valid(row):
                request = GetStateValidity.Request(robot_state=arm.state(row),group_name="arm")
                return arm.call("/check_state_validity",GetStateValidity,request,timeout=3.).valid

            now = arm.get_clock().now().nanoseconds
            q = np.asarray([arm.joints[n] for n in JOINTS+FINGERS])

            def timed(actions,native_collision):
                return compile(anchor,actions,packet.stamp,now,q,self.bounds,state_valid if native_collision else lambda _:True)

            proposals = np.stack(proposals)
            chosen,details = ensemble.select(proposals,timed)
            save(record.with_name(record.stem+"_candidates.json"),dict(selected=chosen,count=len(proposals),
                 actions_before_dispatch=proposals.tolist(),native_joints=native_joints,
                 joint_observation=packet.evidence(),**details))
            if chosen is None:
                raise RuntimeError("No unchanged model candidate passes native movement and collision checks")
            return proposals[chosen]

        def certify(anchor,actions,t,now,measured,low,high,rate,_ik,collision):
            nonlocal compiled
            compiled = compile(anchor,actions,t,now,measured,(low,high,rate),collision)
            return compiled.samples,compiled.delays

        def dispatch(names,commands,delays):
            nonlocal issued,published_ns
            if (issued or compiled is None or tuple(names)!=tuple(JOINTS+FINGERS)
                    or not np.array_equal(commands,compiled.samples) or not np.array_equal(delays,compiled.delays)):
                raise RuntimeError("Only the exact collision-certified prefix of an actual VLA candidate can move the arm")
            send(names,commands,delays)
            published_ns = arm.get_clock().now().nanoseconds
            issued += 1

        def evidence(path, value):
            if path==record and compiled is not None:
                value |= dict(execution=dict(segments=compiled.segments,next_segment_refused=compiled.skipped,
                                             duration_sim_sec=float(compiled.delays.sum()),published_ns=published_ns,
                                             native_setpoints=compiled.samples.tolist(),native_delays_sec=compiled.delays.tolist()))
            save(path,value)

        def await_measured(target,_):
            if issued!=1 or tuple(target)!=tuple(JOINTS):
                raise RuntimeError("No exact issued VLA prefix to await")
            wait(target,.15+float(compiled.delays.sum()))

        still = wait_for_still(arm)
        with (patch.object(live,"synchronized",observe),patch.object(live,"compile_prefix",certify),
              patch.object(live,"save",evidence),patch.object(arm,"send_samples",dispatch),
              patch.object(arm,"wait_joint_goal",await_measured)):
            return live.dispatch(arm,self.plant,select,self.bounds,max(previous,still),record)
