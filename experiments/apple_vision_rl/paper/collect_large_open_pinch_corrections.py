"""Collect original-tree large-angle open-jaw recovery before actual harvest."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_pinch_pose_variants as base
from .approach_capture import fingerprints
from .joint_stations import read


SCHEMA = "verified-original-near-orthogonal-open-pinch-recovery-v1"
PROFILES = ((89.,.009),(80.,.010),(74.,.008),(68.,.007))


def alternatives(arm,seed,preferred):
    p,R = arm.pose(seed)
    options = []
    for angle,shift in PROFILES:
        for sign in (preferred,-preferred):
            target = p+R.apply([sign*shift,0.,0.])
            aiming = R*Rotation.from_rotvec([0.,0.,np.deg2rad(sign*angle)])
            try:
                q = arm.solve(target,aiming,seed)
            except (RuntimeError,ValueError):
                continue
            spatial,rot = arm.pose(q)
            if (min(np.r_[q-arm.lower,arm.upper-q])<.035 or np.max(abs(q-seed))>1.9 or
                    np.linalg.norm(spatial-target)>.001 or (aiming.inv()*rot).magnitude()>.012):
                continue
            options.append(dict(roll_deg=sign*angle,offset_m=sign*shift,joints=q.tolist()))
    return options


def pinch_error(rot,ref):
    d = abs(float(rot.apply([0.,1.,0.])@ref.apply([0.,1.,0.])))
    return float(np.rad2deg(np.arccos(np.clip(d,0.,1.))))


def register(a):
    original, save = base.held.enrolled,base.save

    def near(spec):
        spec.distance = .105
        return original(spec)

    def signed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(large_pinch_recovery=SCHEMA,inputs=doc["inputs"]|fingerprints([Path(__file__)]),
                        scope="Training-only physical orthogonal-jaw recovery on the original exact scene. "
                        "Staged starts are not observed policy errors. Existing collision limits and physical custody checks apply.")
        return save(path,doc)

    with (patch.object(base.held,"enrolled",near),patch.object(base,"alternatives",alternatives),
          patch.object(base,"save",signed)):
        base.register(a)


def worker(a):
    if read(a.root/"protocol.json").get("large_pinch_recovery")!=SCHEMA:
        raise ValueError("Not a preregistered large-angle training-only recovery episode")
    original = base.visited.verify

    def verify(folder,trial):
        proof = original(folder,trial)
        staged,corrected,pick = (folder/name for name in (
            "visited_stage.json","joint_pose_correction.json","physical_pick.json"))
        stage,finish,event = map(read,(staged,corrected,pick))
        tape = Path(proof["episode"])/"samples.jsonl"
        samples = index_frames(tape)
        moment = round(event["grip"]["sim_s"]*1.e9)
        frame = max((r for t,r in samples.items() if 0<=moment-t<=125_000_000 and
                     age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),key=lambda r:r["feedback_ns"])
        urdf = folder/"scene/vehicle.urdf"
        arm = NativeChunk(urdf).arm
        p,R = arm.pose(stage["joints"][:6])
        goal = np.asarray(frame["measured"])
        ref = Rotation.from_quat(goal[3:7])
        _,end = arm.pose(finish["terminal_joints"][:6])
        d, initial, final = float(np.linalg.norm(p-goal[:3])),pinch_error(R,ref),pinch_error(end,ref)
        if (not .065<=d<=.165 or not 60.<=initial<=90. or final>25. or initial-final<35. or
                min(sum(stage["joints"][-2:]),sum(finish["terminal_joints"][-2:]))<.015 or
                not stage["ready_ns"]<finish["stamp_ns"]<moment):
            raise ValueError("The physical open-jaw start, rotation correction and grip must all be measured")
        return proof | dict(signed=proof["signed"]|fingerprints([Path(__file__),staged,corrected,pick,tape,urdf]),
            large_open_pinch=dict(schema=SCHEMA,start_m=d,initial_axis_deg=initial,recovered_axis_deg=final,
                                  ready_ns=stage["ready_ns"],recovered_ns=finish["stamp_ns"]))

    with patch.object(base.visited,"verify",verify):
        base.worker(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    for k in ("root","teacher","manifest","observer"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="campaign":
        with patch.object(base,"__spec__",__spec__):
            base.campaign(a)
    else:
        dict(register=register,worker=worker)[a.mode](a)
