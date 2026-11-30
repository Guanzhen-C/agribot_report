"""Measure whether an unchanged native VLA can sample a way out of recorded stops."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import orchard_overview_panorama as optics
from .continuous_chunk import MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .continuous_time_scaling import compile_timed_prefix
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .native_joint_policy_wire import cert_solver,check_certificate
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .paper.limit_guarded_native_vla import RECOVER_RAD,RESERVE_RAD,reserves
from .parked_scene import FINGERS,JOINTS
from .wrist_conditioned_native_actor import SCHEMA as WRIST_SCHEMA,WristConditionedNativeVLA


TEMPERATURES=(1.,1.35)


def read_bounds(path):
    joints={r.get("name"):r.find("limit") for r in ET.parse(path).findall("joint")}
    return tuple(np.asarray([float(joints[k].get(what)) for k in JOINTS+FINGERS])
                 for what in ("lower","upper","velocity"))


def restore_packet(run):
    route = run/"verified_route_vla.json"
    if route.is_file():
        protocol=run/"capture_protocol.json"
        report=read(route)
        if report["route_vla_pass"] or len(report["requested_sites"])!=1:
            raise ValueError("Input must be a single original failed VLA route stop")
        site,=report["requested_sites"]
        folder=run/"episodes"/site
        terminal=folder/"route_stop_result.json"
        stopped=read(terminal)
        base=stopped["parked_base_in_world"]
        scene=run/"scene"
    else:
        route,terminal=run/"joint_state_trial.json",run/"native_joint_lineage.json"
        protocol=run/"protocol.json"
        report=read(route)
        site,folder,scene=report["site"],run,run/"scene"
        recorded=run/"audit_actual_base_pose.json"
        base=read(recorded)["base_in_world"]
        stopped=read(terminal)
        if report["closed_loop_complete"] or not stopped["certified_native_requests"] or report["physically_gripped"]:
            raise ValueError("Only independently certified failed parked policy runs may be used")
    guard=read(protocol)
    if guard["native_joint_reserve"]["reserve_rad"]!=RESERVE_RAD:
        raise ValueError("Use the same native original movement and collision requirements")
    ledger=sorted(folder.glob("chunk_????_candidates.json"))[-1]
    packet_file=ledger.with_name(ledger.name.replace("_candidates.json",".npz"))
    candidate=read(ledger)
    if candidate["selected"] is not None or not candidate["reserve_axes"] or candidate["count"]!=8:
        raise ValueError("Require the actual terminal VLA stop with no originally admitted candidate")
    with np.load(packet_file,allow_pickle=False) as measured:
        stamp=int(measured["sampled_ns"])
        raw=folder/"panorama_sources"/f"{stamp}.npz"
        with np.load(raw,allow_pickle=False) as cameras:
            ns=cameras["stamps_ns"]
            x=np.stack((cameras["wrist"],optics.project({k:cameras[k] for k in optics.CAMERA_YAW})))
            if (stamp!=candidate["joint_observation"]["stamp_ns"] or not np.array_equal(x,measured["observations"]) or
                    len(ns)!=4 or max(ns)-min(ns)>MAX_STEREO_SKEW_NS or any(not 0<=stamp-n<=MAX_CAMERA_AGE_NS for n in ns)
                    or not 0<=stamp-int(measured["joint_ns"])<=MAX_JOINT_AGE_NS or
                    measured["camera_ns"].tolist()!=[int(ns[0]),int(min(ns[1:]))]):
                raise ValueError("The corresponding original pose and real camera rays must be timestamped")
            state=np.r_[measured["measured"],measured["joints"][:6]]
            feedback=measured["joints"]
    arm_env=folder/"arm_environment.json" if folder!=run else scene/"rdk/arm_environment.json"
    urdf=scene/"vehicle.urdf"
    pins = report["inputs"]|guard["inputs"]|stopped.get("inputs",{})|fingerprints([route,terminal,protocol,ledger,
        packet_file,raw,urdf,arm_env,scene/"world.sdf",scene/"rdk/mission.json",scene/"rdk/arm_moveit.yaml"])
    if folder==run:
        pins |= fingerprints([recorded])
    record=dict(site=site,run=str(run),terminal=str(ledger),frame=str(packet_file),scene=str(scene),
        measured_base=base,arm_environment=str(arm_env),wrist_axes=candidate["reserve_axes"],stamp_ns=stamp,
        state=state.tolist(),feedback=feedback.tolist(),urdf=str(urdf),originally_admitted=0)
    return x,state,record,pins


def has_inward(samples,q,bounds,axes):
    width=lambda x:np.minimum(x-bounds[0][:6],bounds[1][:6]-x)
    clearance,start=width(samples),width(q)
    return (np.all(clearance>=np.minimum(start,RESERVE_RAD)-1.e-8) and
            np.all(clearance[-1,axes]>=start[axes]+RECOVER_RAD))


@torch.inference_mode()
def sample(model,example,state,record,count):
    bounds=read_bounds(Path(record["urdf"]))
    axis=np.asarray(record["wrist_axes"],dtype=int)-1
    feedback=np.asarray(record["feedback"])
    if np.any(feedback<bounds[0]) or np.any(feedback>bounds[1]):
        raise ValueError("Require original feedback within the arm's recorded joint limits")
    rng=torch.Generator().manual_seed(55371)
    shape=(count,model.policy.config.chunk_size,model.policy.config.max_action_dim)
    noise=torch.randn(shape,generator=rng)
    tables=[]
    for temperature in TEMPERATURES:
        admitted,stats=[],Counter()
        reserve_only=0
        for start in range(0,count,6):
            z=(noise[start:start+6]*temperature).to(model.actor.device)
            s=np.repeat(state[None,:],len(z),axis=0)
            x=np.repeat(example[None,:],len(z),axis=0)
            batch=model.batch(x,s,[PROMPT]*len(z))
            with model.condition(x),model.actor.autocast():
                predictions=model.policy.predict_action_chunk(batch,noise=z).float().cpu().numpy()
            for j,forecast in enumerate(predictions,start):
                action,q,_=model.native.decode(state,forecast)
                stats["model_samples"]+=1
                # Check a native prefix only if at least its first raw endpoint respects the reserve.
                begin=np.minimum(state[8:]-bounds[0][:6],bounds[1][:6]-state[8:])
                first=np.minimum(q[0]-bounds[0][:6],bounds[1][:6]-q[0])
                if np.any(first<np.minimum(begin,RESERVE_RAD)-1.e-8):
                    stats["first_endpoint_exhausts_reserve"]+=1
                    continue
                if float((first[axis]-begin[axis]).min())>=RECOVER_RAD:
                    stats["first_endpoint_moves_inward"]+=1
                check_certificate(model.native,state,action,q)
                try:
                    timed=compile_timed_prefix(state[:8],action,1,1,feedback,*bounds,
                         cert_solver(state[:8],action,q),lambda _:True,model.native.arm.pose)
                except (ValueError,RuntimeError):
                    stats["timing_or_joint_refused"]+=1
                    continue
                now,minimum,terminal,allowed=reserves(timed,bounds)
                if not allowed:
                    stats["retimed_prefix_exhausts_reserve"]+=1
                    continue
                reserve_only+=1
                inward=bool(has_inward(timed.samples[1:,:6],timed.samples[0,:6],bounds,axis))
                if inward:
                    stats["retimed_moves_inward"]+=1
                gain=float((terminal[axis]-now[axis]).min())
                admitted.append(dict(sample=j,minimum_rad=minimum.tolist(),terminal_rad=terminal.tolist(),
                    gain_rad=gain,retimed_steps=len(timed.segments),inward=inward,actions=action.tolist(),joints=q.tolist()))
        if stats["model_samples"]!=count:
            raise ValueError("The model did not consume the scheduled noise bank")
        top=sorted(admitted,key=lambda j:(not j["inward"],-j["gain_rad"],-j["retimed_steps"],j["sample"]))[:8]
        tables.append(dict(temperature=temperature,counts=dict(stats)|dict(retimed_reserve_ok=reserve_only),
                           shortlist=top))
    return tables


def run(a):
    raw=read(a.training)
    layout=JointLayout.from_document(raw["layout"])
    args=tuple(restore_packet(r) for r in a.run)
    pins=fingerprints([a.training,*a.fit,Path(__file__)])
    for _x,_s,record,proof in args:
        trees={r["tree"] for r in raw["rows"] if r["site"]==record["site"]}
        if not trees or any(r["split"]=="train" and r["tree"] in trees for r in raw["rows"]):
            raise ValueError("Never use an archive with model-visited test data in the training partition")
        pins |= proof
    checks=[]
    common=Path(args[0][2]["urdf"])
    if any(sha256(Path(record["urdf"]))!=sha256(common) for _x,_s,record,_proof in args):
        raise ValueError("The arm model must not change across the audited physical stops")
    for fit in a.fit:
        d=read(fit)["results"][TCP_AND_JOINTS]
        receipt=fit.parent/"protocol.json"
        inherited=read(receipt)["inputs"]
        if (d["mounted_urdf_sha256"]!=sha256(common) or d["image_only_context"]!=SCHEMA or
                inherited.get(str(a.training))!=pins[str(a.training)]):
            raise ValueError("A comparison must use matched training split, cameras and mounted arm")
        pins |= inherited|{d["weights"]:d["weights_sha256"]}|fingerprints([receipt])
        checks.append((fit.parent.name,Path(d["weights"]),d.get("wrist_readiness_context")==WRIST_SCHEMA))
    require_hashes(pins)
    storage=[]
    for name,checkpoint,added in checks:
        ctor=WristConditionedNativeVLA if added else GroundedNativeJointVLA
        model=ctor(a.device,layout,common)
        model.restore(checkpoint)
        model.policy.eval()
        for x,s,rec,_proof in args:
            gauges=sample(model,x,s,rec,a.samples)
            storage.append(dict(model=name,stop=rec,samples_per_bank=a.samples,banks=gauges))
            print(json.dumps(dict(model=name,archive=rec["run"],site=rec["site"],
                bank=[{k:v for k,v in row.items() if k!="shortlist"} for row in gauges])),flush=True)
        del model
        if a.device=="cuda":
            torch.cuda.empty_cache()
    require_hashes(pins)
    save(a.output,dict(checks=storage,inputs=pins,scope="Model proposals are original; kinematics and reserves were tested. "
                                       "Native obstacle queries and actual actuation have not run."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("training","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    for key in ("run","fit"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--samples",type=int,choices=(32,64,96,128),default=96)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    run(p.parse_args())
