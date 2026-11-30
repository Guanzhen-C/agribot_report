"""Record the measured gripper and fruit during unchanged native closure."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_capture_reserve_study as reserve, orchard_guarded_mobile as mobile
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M
from .heldout_results import unique
from .heldout_stem_replay import matched_close
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .stem_transport import frame_transform, line_at


SCHEMA = "closure-same-link-packet-measured-geometry-v62"
PARTS = ("base_link", "manipulator_gripper_shell", "manipulator_finger1", "manipulator_finger2")
TCP = np.array([0.,0.,.071])
TOOL = PARTS[1]


def six_pose(sequence):
    data = np.asarray(sequence,dtype=float)
    if data.shape!=(6,) or not np.isfinite(data).all():
        raise ValueError("Bad private collision transform")
    return [*data[:3],*Rotation.from_euler("xyz",data[3:]).as_quat()]


def geometry(world,model):
    xml = ET.parse(world)
    vehicle = xml.find("world/model[@name='hil_ackermann']")
    fruit = xml.find(f"world/model[@name='{model}']/link/collision[@name='grasp_stem']")
    shape = fruit.find("geometry/cylinder")
    radius,length = (float(shape.findtext(k)) for k in ("radius","length"))
    pads = []
    for i in (1,2):
        collision = vehicle.find(f"link[@name='manipulator_finger{i}']/collision[@name='stem_soft_pad_collision']")
        size = list(map(float,collision.findtext("geometry/box/size").split()))
        pose = six_pose(collision.findtext("pose").split())
        axis = vehicle.findtext(f"joint[@name='manipulator_finger_joint{i}']/axis/xyz")
        if not np.allclose(list(map(float,axis.split())),[0.,3-2*i,0.],atol=1e-9,rtol=0):
            raise ValueError("Unexpected slider geometry in the private scene")
        pads.append(dict(size=size,pose=pose))
    if not radius>CLOSE_M or not .018<length<.08:
        raise ValueError("Unexpected finite physical stem")
    return dict(radius_m=radius,length_m=length,pose=six_pose(fruit.findtext("pose").split()),pads=pads)


def relative(points,part,reference):
    p,q = (np.asarray(v,dtype=float) for v in (part,reference))
    return Rotation.from_quat(q[3:]).inv().apply(Rotation.from_quat(p[3:]).apply(points)+p[:3]-q[:3])


def finite_stem(shape):
    z = shape["length_m"]*.5
    return relative([[0.,0.,-z],[0.,0.,z]],shape["pose"],[0.,0.,0.,0.,0.,0.,1.])


def physical(packet,shape):
    links = packet["links"]
    shell = links[TOOL]
    segment = relative(finite_stem(shape),links["fruit"],shell)
    a,b = segment
    if abs(b[0]-a[0])<.008 or not min(a[0],b[0])<=0.<=max(a[0],b[0]):
        raise ValueError("The finite physical stem does not cross the jaw center plane")
    hit = line_at(segment,0.)
    faces = []
    for i,pad in enumerate(shape["pads"],1):
        offset = relative([[0.,(2*i-3)*pad["size"][1]*.5,0.]],pad["pose"],[0.,0.,0.,0.,0.,0.,1.])
        center = relative(offset,links[f"manipulator_finger{i}"],shell)[0]
        distance = abs(float(hit[1]-center[1]))
        fits = all(abs(hit[j]-center[j])<=.5*pad["size"][j] for j in (0,2))
        faces.append(dict(inner_center_m=center.tolist(),lateral_distance_m=distance,section_in_xz=bool(fits)))
    return dict(finite_axis_m=segment.tolist(),intercept_m=hit.tolist(),inner_faces=faces)


def closure_summary(samples,command,shape):
    ticks = [r["wall_ns"] for r in samples]
    if ticks!=sorted(set(ticks)):
        raise ValueError("Duplicated or backwards closure packet receipts")
    before = [r for r in samples if r["wall_ns"]<=command["wall_ns"]]
    after = [r for r in samples if r["wall_ns"]>command["wall_ns"]]
    if not before or not after or command["wall_ns"]-before[-1]["wall_ns"]>220_000_000:
        raise ValueError("The headerless simulator packets do not bracket the published close ramp")
    p = physical(before[-1],shape)
    travel = []
    # Relative fruit movement is independent of camera estimates and robust to slight base drift.
    start = relative([0.,0.,0.],before[-1]["links"]["fruit"],before[-1]["links"][TOOL])
    for e in after:
        x = relative([0.,0.,0.],e["links"]["fruit"],e["links"][TOOL])
        travel.append(x-start)
    moved = np.array(travel)
    return dict(pre_ramp=p,last_pre_ramp=before[-1],open_to_ramp_ms=(command["wall_ns"]-before[-1]["wall_ns"])*1e-6,
                packets_before=len(before),packets_after=len(after),post_socket_excursion_m=np.abs(moved).max(axis=0).tolist(),
                ideal_lateral_allowance_m=shape["radius_m"]-CLOSE_M)


@contextmanager
def install():
    from gazebo_msgs.msg import LinkStates
    from rclpy.qos import qos_profile_sensor_data
    from task_vla_rollout import quaternion, xyz
    from task_vla_wire import Action
    from .stem_transport_centered import CenteredRollout

    original = CenteredRollout.execute

    def monitored(self,action):
        if action!=Action.CLOSE:
            return original(self,action)
        arm = self.arm
        before,commands = [],[]
        wanted = {f"hil_ackermann::{s}":s for s in PARTS}|{self.model+"::fruit":"fruit"}
        send = arm.send_samples

        def state(message):
            links = {wanted[n]:[*xyz(p.position),*quaternion(p.orientation)]
                     for n,p in zip(message.name,message.pose,strict=True) if n in wanted}
            if len(links)==len(wanted):
                before.append(dict(wall_ns=time.monotonic_ns(),receipt_clock_ns=arm.get_clock().now().nanoseconds,
                                   links=links))

        def send_with_receipt(names,samples,delays):
            if (len(samples)==41 and len(names)==8 and max(abs(v-CLOSE_M) for v in samples[-1][-2:])<1e-8):
                commands.append(dict(wall_ns=time.monotonic_ns(),issued_clock_ns=arm.get_clock().now().nanoseconds,
                                     joint_names=list(names),from_jaws_m=np.asarray(samples[0])[-2:].tolist(),
                                     to_jaws_m=np.asarray(samples[-1])[-2:].tolist()))
            return send(names,samples,delays)

        sub = arm.create_subscription(LinkStates,"/gazebo/link_states",state,qos_profile_sensor_data)
        arm.send_samples = send_with_receipt
        try:
            return original(self,action)
        finally:
            arm.send_samples = send
            arm.destroy_subscription(sub)
            # No blocking service, signal injection or estimator use during the native close.
            save(arm.output_dir/"closure_link_packets.json",dict(schema=SCHEMA,model=self.model,
                 packets=before,ramps=commands,scope="Headerless, single-link-state packets with receipt clocks only. "
                 "Ground truth for offline diagnostics; not queried by any decision."))

    CenteredRollout.execute = monitored
    try:
        yield
    finally:
        CenteredRollout.execute = original


def freeze(negative,positive,out):
    negative_file = negative/"audited/verified.json"
    positive_file = positive/"audited/verified.json"
    negative_proof,positive_proof = read(negative_file),read(positive_file)
    n, = [r for r in negative_proof["rows"] if r["job"]["id"]=="shallower"]
    g, = [r for r in positive_proof["rows"] if r["park_id"]=="t10009_010" and r["job"]["role"]=="learned"]
    if (n["full_task"] or "simultaneous stem contact" not in n["error"] or not g["full_task"] or
            (n["job"]["site"],n["job"]["tree"])!=(g["job"]["site"],g["job"]["tree"])):
        raise ValueError("Use same fruit, a real V60 one-pad failure and the V59 verified loaded exit")
    signed = negative_proof["inputs"]|positive_proof["inputs"]|fingerprints([negative_file,positive_file,Path(__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False,parents=True)
    cases = []
    for case,source,r in (("shallower_park",negative,n),("wider_park",positive/g["park_id"],g)):
        doc = source/"protocol.json"
        p = read(doc)
        j = r["job"]
        old = Path(j["branch"])
        leaf = Path(f"tree_{j['tree']:03d}")/METHOD
        files = old/"comparison.json",old/leaf/"cohort.json",old/leaf/"trial.json"
        c,h,t = map(read,files)
        branch = out/case/old.name
        (branch/leaf).mkdir(parents=True)
        locks = branch/"comparison.json",branch/leaf/"cohort.json",branch/leaf/"trial.json"
        kin = signed|p["inputs"]|fingerprints([doc,*files])
        save(locks[0],c|dict(inputs=kin,contact_trace_schema=SCHEMA))
        save(locks[1],h)
        save(locks[2],t|dict(inputs=t["inputs"]|kin|fingerprints(locks[:2])))
        j = j|dict(id=case,branch=str(branch),inputs=fingerprints(locks))
        case_protocol = out/case/"protocol.json"
        save(case_protocol,p|dict(inputs=kin,jobs=[j],contact_trace_schema=SCHEMA,
             scope="Repeat unchanged controller under contact instrumentation, evaluation-only ground truth."))
        cases.append(str(case_protocol))
    save(out/"roster.json",dict(inputs=signed|fingerprints(map(Path,cases)),cases=cases,schema=SCHEMA))


def cases(root):
    p = read(root/"roster.json")
    require_hashes(p["inputs"])
    if p["schema"]!=SCHEMA:
        raise ValueError("Use the locked closure diagnostic repeats")
    return [Path(f).parent for f in p["cases"]]


def report(root,output):
    result,signed = [],fingerprints([root/"roster.json",Path(__file__)])
    for where in cases(root):
        terrain.audit(where,where/"audited")
        signed_proof = where/"audited/verified.json"
        doc = read(signed_proof)
        row, = doc["rows"]
        run = out_path(row["job"])
        packet,trace,world,raw = [run/name for name in ("closure_link_packets.json","closing_feedback.jsonl", "scene/world.sdf","harvest.json")]
        signed |= doc["inputs"]|fingerprints([signed_proof])
        base = dict(id=where.name,error=row.get("error"),full_task=row["full_task"])
        if not packet.is_file():
            result.append(base|dict(status="did_not_measure_native_close"))
            continue
        k = read(packet)
        ramp, = k["ramps"]
        e = read(raw)["events"]
        close = unique(e,"task_policy_step",action="CLOSE",guard_state="at_stem",accepted=True)
        if not (close and close["model"]==k["model"] and close["policy"]=="SmolVLA"):
            raise ValueError("The observed close was not the original native decision")
        obs = matched_close(run,close)
        proof = unique(e,"native_optical_joint_sync",frame=obs["path"],accepted=True)
        require_hashes({obs["path"]:proof["sha256"]})
        shape = geometry(world,k["model"])
        measured = closure_summary(k["packets"],ramp,shape)
        seen = measured["last_pre_ramp"]["links"]
        # Unpose the link-state shell and map the measured stem to the earlier, signed image's shell.
        shell = seen[TOOL]
        tcp_world = [*(np.array(shell[:3])+Rotation.from_quat(shell[3:]).apply(TCP)),*shell[3:]]
        axis = frame_transform(measured["pre_ramp"]["finite_axis_m"],tcp_world,[0.,0.,0.,0.,0.,0.,1.],obs["tcp"],obs["base"])
        intercept = line_at(axis,0.).tolist()
        metrics = unique(e,"paper_stem_post_vla_recheck")["estimate"]
        with trace.open() as f:
            samples = [json.loads(line) for line in f]
        match = k["model"]+"::fruit::grasp_stem"
        counts = {"finger"+str(i):sum(any(match in pair for pair in r["pairs"])
                    for r in samples if r["topic"]=="finger"+str(i) and r["stamp_ns"]>=ramp["issued_clock_ns"]) for i in (1,2)}
        bilateral = unique(e,"stem_contacts_confirmed")
        signed |= fingerprints([packet,trace,world,raw])|{obs["path"]:proof["sha256"]}
        result.append(base|dict(status="measured",ramp=ramp,geometry=shape,measured=measured,observation=obs["path"],
                    at_image_pose_from_pre_ramp_m=intercept,optical_y_m=metrics["offset_m"],
                    raw_pad_messages=counts,native_bilateral=bool(bilateral),raw=str(packet)))
    require_hashes(signed)
    output.mkdir(exist_ok=False,parents=True)
    save(output/"contact_geometry.json",dict(inputs=signed,rows=result,scope=("Private, headerless Gazebo link packets with "
         "recorded callback time; a pre-ramp vs. camera comparison, not timestamps for collision causality.")))
    print(json.dumps([dict(id=r["id"],status=r["status"],full_task=r["full_task"],
                           contact=r.get("raw_pad_messages"),y=r.get("at_image_pose_from_pre_ramp_m")) for r in result]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","negative","positive","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.negative,a.positive,a.root)
    elif a.command=="batch":
        mobile.__spec__ = __spec__
        for case in cases(a.root):
            mobile.batch(case)
    elif a.command=="run":
        if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1") or
                read(a.root/"protocol.json")["contact_trace_schema"]!=SCHEMA):
            raise RuntimeError("Contact geometry logger is only for the isolated sandbox")
        with install():
            reserve.run(a.root,a.job)
    else:
        report(a.root,a.output)
