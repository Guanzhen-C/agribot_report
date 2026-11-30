"""Separate, geometry-derived centering diagnostic with native contact recording."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from gazebo_msgs.msg import ContactsState
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from . import stem_axis_mobile as axis_mobile, stem_transport_mobile as mobile
from .approach_capture import fingerprints,require_hashes
from .contact_protocol import CLOSE_M
from .joint_stations import read,save
from .stem_match_plan import pose_gap


SCHEMA = "center-to-fixed-bilateral-clearance-v1"
TOLERANCE_M = .0004
MAX_SHIFT_M = .005


def clearance(scene,model):
    root = ET.parse(scene).getroot()
    vehicle = root.find("world/model[@name='hil_ackermann']")
    ax = [vehicle.findtext(f"joint[@name='manipulator_finger_joint{i}']/axis/xyz") for i in (1,2)]
    if tuple(tuple(map(float,x.split())) for x in ax)!=((0.,1.,0.),(0.,-1.,0.)):
        raise ValueError("The three-dimensional pad geometry does not match this diagnostic")
    for i in (1,2):
        pad = vehicle.find(f"link[@name='manipulator_finger{i}']/collision[@name='stem_soft_pad_collision']")
        half = float(pad.findtext("geometry/box/size").split()[1])/2.
        inner = abs(float(pad.findtext("pose").split()[1]))-half
        if abs(inner)>.00001:
            raise ValueError("This derivation needs a pad face at its finger's local origin")
    tag = root.find(f"world/model[@name='{model}']/link/collision[@name='grasp_stem']/geometry/cylinder/radius")
    radius = float(tag.text)
    available = radius-CLOSE_M
    if not TOLERANCE_M<=available<.001:
        raise ValueError("No justified centering tolerance from this scene")
    return dict(radius_m=radius,half_gap_m=CLOSE_M,available_m=available,target_m=TOLERANCE_M)


def register(plan,fit,failed,output):
    cfg,f = read(plan),read(fit)
    require_hashes(cfg["inputs"]|f["plan"])
    row, = [e for e in read(failed/"harvest.json")["events"] if e["event"]=="paper_stem_mobile_axis" and e["accepted"]]
    name, = [e["model"] for e in read(failed/"harvest.json")["events"] if e["event"]=="vla_target_selected"]
    geometry = clearance(failed/"scene/world.sdf",name)
    if abs(row["after"]["offset_m"])<=geometry["available_m"] or read(failed/"mission.json")["status"]!="failed":
        raise ValueError("This is not the registered gain-limited failure")
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(schema=SCHEMA,plan=str(plan),fit=str(fit),geometry=geometry,
         inputs=fingerprints([plan,fit,Path(__file__),failed/"harvest.json",failed/"mission.json",failed/"scene/world.sdf"]),
         scope="Post-diagnosis exploratory run. No planner, contact or loaded-motion threshold changes."))


def centered(policy):
    if not policy["valid"] or abs(policy["offset_m"])<=TOLERANCE_M:
        return 0.
    return float(np.clip(policy["offset_m"],-MAX_SHIFT_M,MAX_SHIFT_M))


def nsec(header):
    stamp = header.stamp
    return stamp.sec*1_000_000_000+stamp.nanosec


class CenteredRollout(mobile.TrackedRollout):
    def realign(self):
        super().realign()
        ev = self.evidence()
        estimate = self.infer(ev) if ev is not None else {"valid":False}
        same_pose = ev is not None and pose_gap(self.current(),ev["tcp"])[0]<.0008
        accepted = same_pose and estimate["valid"] and abs(estimate["offset_m"])<=TOLERANCE_M
        self.arm.event("paper_bilateral_clearance_verified",passed=bool(accepted),estimate=estimate,
                       threshold_m=TOLERANCE_M)
        if not accepted:
            raise RuntimeError("Observed stem does not fit the fixed bilateral centering clearance")

    def execute(self,action):
        if action!=mobile.Action.CLOSE:
            return super().execute(action)
        arm = self.arm
        with (arm.output_dir/"closing_feedback.jsonl").open("x",buffering=1) as stream:
            def record(topic,message):
                row = dict(topic=topic,stamp_ns=nsec(message.header),receipt_ns=arm.get_clock().now().nanoseconds)
                if topic=="joints":
                    row["measured"] = {k:v for k,v in zip(message.name,message.position)
                                       if k in ("manipulator_finger_joint1","manipulator_finger_joint2")}
                else:
                    row["pairs"] = [[s.collision1_name,s.collision2_name] for s in message.states]
                stream.write(json.dumps(row)+"\n")

            subs = [arm.create_subscription(JointState,"/joint_states",lambda m:record("joints",m),qos_profile_sensor_data)]
            for i in (1,2):
                subs.append(arm.create_subscription(ContactsState,f"/hil/gripper/finger{i}/contacts",
                            lambda m,f=f"finger{i}":record(f,m),qos_profile_sensor_data))
            try:
                return super().execute(action)
            finally:
                for sub in subs:
                    arm.destroy_subscription(sub)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run"))
    for key in ("plan","fit","failed","protocol","output"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--route",choices=("left","right"),default="left")
    opt = p.parse_args()
    if opt.action=="register" and all((opt.plan,opt.fit,opt.failed,opt.output)):
        register(*(x.resolve() for x in (opt.plan,opt.fit,opt.failed,opt.output)))
    elif opt.action=="run" and all((opt.protocol,opt.output)):
        plan = read(opt.protocol)
        require_hashes(plan["inputs"])
        if plan["schema"]!=SCHEMA:
            raise ValueError("Not the registered centering diagnostic")
        original,shift = mobile.TrackedRollout,axis_mobile.displacement
        try:
            mobile.TrackedRollout,axis_mobile.displacement = CenteredRollout,centered
            mobile.run(Path(plan["plan"]),Path(plan["fit"]),opt.route,"temporal",opt.output.resolve())
        finally:
            mobile.TrackedRollout,axis_mobile.displacement = original,shift
    else:
        p.error("Incomplete centering comparison")


if __name__=="__main__":
    main()
