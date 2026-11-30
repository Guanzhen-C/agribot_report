"""Use the measured-angle token without changing the established Gazebo action checks."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .. import continuous_joint_policy_wire as wire
from ..continuous_joint_observation import MODES, TCP_AND_JOINTS, JointLayout, contract, live_state
from . import continuous_orchard_live as live, continuous_sim_finger_roundoff as simulator
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read,save


class ObservedPacket:
    def __init__(self, observation):
        self.stamp,self.joint_stamp,self.camera_stamps, q,self.anchor,self.views = observation
        self.state = live_state(self.stamp,self.joint_stamp,self.camera_stamps,self.anchor,q)
        self.requests = 0

    def infer(self, views, anchor, text, predict):
        if views is not self.views or not np.array_equal(anchor,self.anchor):
            raise RuntimeError("Do not associate a newer joint sample with different camera images or TCP")
        result = predict(views,self.state,text)
        self.requests += 1
        return result

    def evidence(self):
        return dict(stamp_ns=self.stamp,feedback_ns=self.joint_stamp,camera_ns=self.camera_stamps,
                    arm_positions_rad=self.state[8:].tolist(),wire_requests=self.requests)


def receipt(root):
    result,protocol = read(root/"result.json"),read(root/"protocol.json")
    mission = read(root/"scene/rdk/mission.json")
    model, = mission["pickup_stops"][0]["target_models"]
    trace = root/"stem_trace.jsonl"
    events = []
    if trace.is_file():
        with trace.open() as stream:
            events = [row for line in stream if line.endswith("\n") and (row:=json.loads(line)).get("fruit")==model]
    gripped = next((row for row in events if row["event"]=="established_grip"),None)
    broken = next((row for row in events if row["event"]=="break" and row["left"] and row["right"]
                   and gripped and row["sim_s"]>gripped["sim_s"]),None)
    decisions = []
    for path in sorted(root.glob("chunk_????_candidates.json")):
        checked = read(path)
        observation = checked["joint_observation"]
        if observation["wire_requests"]!=checked["count"]:
            raise ValueError("Native action selection must come from the same measured camera packet")
        decisions.append(checked)
    denied = Counter(c["rejected"].split(":")[0].split(" for [")[0]
                     for row in decisions for c in row["kinematic"] if c.get("rejected"))
    completed = result["status"]=="closed_loop_complete"
    if completed and not (broken and result.get("stow_verified") and live.stable_tray(result["tray"])):
        raise ValueError("Closed-loop completion needs real grip, break, stable tray and restow")
    return dict(site=protocol["site"],mode=protocol["input_contract"]["mode"],state_dim=protocol["input_contract"]["state_dim"],
                park=protocol["park"],checkpoint=protocol["checkpoint"],status=result["status"],error=result.get("error"),
                action_chunks_issued=result["issued_chunks"],decision_batches=len(decisions),
                candidate_count=sum(row["count"] for row in decisions),
                no_certified_batch=sum(row["selected"] is None for row in decisions),ik_denials=sum(n for s,n in denied.items() if "IK" in s),
                kinematic_denials=dict(denied),physically_gripped=bool(gripped),physically_broken=bool(broken),
                stable_deposit=live.stable_tray(result["tray"]),stow_verified=result.get("stow_verified",False),
                closed_loop_complete=completed,run=str(root))


def run(args):
    fit = read(args.fit)
    entry = fit["results"][args.mode]
    layout = JointLayout.from_document(entry["input_contract"]["layout"])
    expected = contract(layout,args.mode)
    if entry["input_contract"]!=expected:
        raise ValueError("The selected observation variant did not match the paired fit")
    require_hashes({entry["weights"]:entry["weights_sha256"]})
    raw_sample, raw_factory, raw_read, emit = live.synchronized,live.observed_arm,live.read,live.save
    packet = None

    def observe(*args,**kwargs):
        nonlocal packet
        sample = raw_sample(*args,**kwargs)
        packet = ObservedPacket(sample)
        return sample

    def factory(engine):
        class WithInitialFeedback(raw_factory(engine)):
            def wait_joint_goal(self,target,seconds):
                if not self.measured:
                    self.wait_observation()
                return super().wait_joint_goal(target,seconds)

        return WithInitialFeedback

    def selected(path):
        if path==args.fit:
            return dict(results=dict(native_flow=entry))
        return raw_read(path)

    @contextmanager
    def connect(checkpoint,log,digest):
        if JointLayout.from_urdf(args.output/"scene"/"vehicle.urdf")!=layout:
            raise ValueError("The mounted arm limits must match the training normalizer")
        with wire.connect(checkpoint,log,digest,layout,args.mode) as infer:
            def predict(views,anchor,text):
                if packet is None:
                    raise RuntimeError("No actual source-stamped joint and camera observation")
                return packet.infer(views,anchor,text,infer)

            yield predict

    def record(path,data):
        if path.name=="protocol.json":
            data |= dict(input_contract=expected,inputs=data["inputs"]|fingerprints([
                Path(__file__), Path(wire.__file__), Path(live_state.__code__.co_filename)]),
                actor_inputs=["wrist RGB","chassis RGB","measured TCP/jaw","text"]+
                    (["six timestamp-matched actual arm angles"] if args.mode==TCP_AND_JOINTS else []),
                arm_output="same native 16x7 action chunks, same independent controller and collision checks")
        elif path.name.startswith("chunk_") and packet is not None:
            data |= dict(joint_observation=packet.evidence())
        return emit(path,data)

    with (patch.object(live,"synchronized",observe),patch.object(live,"observed_arm",factory),
          patch.object(live,"read",selected),patch.object(live,"connect",connect),patch.object(live,"save",record)):
        simulator.run(args)
    proof = receipt(args.output)
    save(args.output/"joint_state_trial.json",proof | dict(inputs=fingerprints([
        args.output/"protocol.json",args.output/"result.json",*(args.output.glob("chunk_????_candidates.json"))])))
    print(json.dumps(proof),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128,metavar="1..128")
    run(p.parse_args())
