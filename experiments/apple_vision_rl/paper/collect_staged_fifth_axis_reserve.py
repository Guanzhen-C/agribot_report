"""Collect fifth-axis recovery on original training trees, never in the VLA rollout."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_staged_wrist_reserve as common
from .approach_capture import fingerprints
from .joint_stations import read


AXIS = 4
FREE = np.array([0,1,2,3,5])
SCHEMA = "original-physical-staged-fifth-axis-recovery-v1"
RECEIPT = "original_fifth_axis_reserve"
pinch = common.pinch


def variants(arm,rows,fruit,grip):
    usable = []
    for t,r in rows.items():
        q = np.asarray(r["measured_joints"])
        gap = common.gap(q,arm)
        distance = np.linalg.norm(np.asarray(r["measured"][:3])-fruit)
        if (not .175<=gap[AXIS]<1.25 or gap.min()<.035 or not .075<=distance<=.38 or
                not 650_000_000<=grip-t<=16_500_000_000 or q[-2:].sum()<.015 or
                not age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)):
            continue
        side = 1 if arm.upper[AXIS]-q[AXIS] < q[AXIS]-arm.lower[AXIS] else -1
        rank = abs(distance-.145)+.12*abs(gap[AXIS]-.37)
        usable.append((rank,t,q,side))
    for _,t,q,side in sorted(usable,key=lambda x:(x[0],x[1]))[:30]:
        xyz,R = arm.pose(q[:6])
        choices = []
        for reserve,offset in ((.043,.009),(.033,-.008),(.063,.010)):
            pose = q[:6].copy()
            pose[AXIS] = arm.upper[AXIS]-reserve if side>0 else arm.lower[AXIS]+reserve
            aimed = xyz+R.apply([offset,0.,0.])

            def residual(raw):
                trial = pose.copy()
                trial[FREE] = raw
                p,_ = arm.pose(trial)
                return np.r_[p-aimed,.018*(raw-q[FREE])]

            low,high = np.maximum(arm.lower[FREE]+.025,q[FREE]-.57),np.minimum(arm.upper[FREE]-.025,q[FREE]+.57)
            opt = least_squares(residual,q[FREE],bounds=(low,high),max_nfev=60)
            pose[FREE] = opt.x
            where,orient = arm.pose(pose)
            displacement = R.inv().apply(where-xyz)
            spin = (R.inv()*orient).magnitude()
            if (.005<=np.linalg.norm(displacement)<=.016 and .265<=spin<=1.30 and
                    np.linalg.norm(where-fruit)>=.060 and common.gap(pose,arm).min()>=.025):
                choices.append(dict(joints=pose.tolist(),offset_m=float(displacement[0]),displacement_m=displacement.tolist(),
                    roll_deg=float(np.rad2deg(spin)*side),wrist_margin_mrad=1000.*reserve))
        if choices:
            return t,q,choices
    raise ValueError("No physically plausible nearby fifth-axis start in this pre-contact demonstration")


def register(a):
    old = common.save

    def registered(path,doc):
        if path.name=="protocol.json":
            doc |= dict(joint_axis=AXIS+1,inputs=doc["inputs"]|fingerprints([Path(__file__)]),
                tasks=[r|dict(key=r["site"]+"_fifth_reserve") for r in doc["tasks"]])
        return old(path,doc)

    with (patch.object(common,"SCHEMA",SCHEMA),patch.object(common,"variants",variants),patch.object(common,"save",registered)):
        common.register(a)


def worker(a):
    config = read(a.root/"protocol.json")
    if config.get("joint_axis")!=AXIS+1 or config.get("reserve_schema")!=SCHEMA:
        raise ValueError("Require the original collision-checked fifth-axis teaching roster")
    original = pinch.visited.verify

    def witnessed(folder,trial):
        outcome = original(folder,trial)
        arm = NativeChunk(folder/"scene/vehicle.urdf").arm
        begin,end = (folder/k for k in ("visited_stage.json","joint_pose_correction.json"))
        start,finish = map(read,(begin,end))
        a0,b = common.gap(start["joints"],arm),common.gap(finish["terminal_joints"],arm)
        track = Path(outcome["episode"])/"samples.jsonl"
        states = [r["measured_joints"] for t,r in index_frames(track).items() if start["ready_ns"]<=t<=finish["stamp_ns"]]
        if (len(states)<4 or not .022<=a0[AXIS]<.086 or b[AXIS]-a0[AXIS]<.12 or
                min(a0.min(),b.min(),common.gap(states,arm).min())<.020):
            raise ValueError("The measured path failed to restore the fifth-axis reserve without crossing the original margin")
        signed = outcome["signed"]|fingerprints([begin,end,track,Path(__file__)])
        evidence = dict(schema=SCHEMA,joint=AXIS+1,start_ns=start["ready_ns"],end_ns=finish["stamp_ns"],
                        start_rad=float(a0[AXIS]),end_rad=float(b[AXIS]),observed_min_rad=float(common.gap(states,arm).min()))
        return outcome|dict(signed=signed,**{RECEIPT:evidence})

    with patch.object(pinch.visited,"verify",witnessed):
        pinch.worker(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    for k in ("root","manifest","observer","fixed-plugin","urdf"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--proof",type=lambda s:Path(s).resolve(),action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="campaign":
        with patch.object(pinch,"__spec__",__spec__):
            pinch.campaign(a)
    else:
        dict(register=register,worker=worker)[a.mode](a)
