"""Index actual jaw-axis alignment and closure in signed original orchard tapes."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .build_orchard_panorama import joined
from .build_visible_wrist_approach import metrics
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M,MAX_JOINT_AGE_NS,PERIOD_NS
from .continuous_dataset import age_allowed,sha256
from .continuous_joint_observation import index_frames
from .export_visited_harvest_training import SCHEMA as VISITED_SCHEMA
from .native_joint_chunk import NativeChunk
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import physical_witness,strong_closing


SCHEMA="reference-physics-pinch-axis-course-v1"
EARLY={"launch","approach","curved_approach","approach_recovery"}


def axes(rotation,reference):
    forward=float(np.dot(rotation.apply([0,0,1]),reference.apply([0,0,1])))
    pinch=abs(float(np.dot(rotation.apply([0,1,0]),reference.apply([0,1,0]))))
    return np.degrees(np.arccos(np.clip([pinch,forward],-1.,1.)))


def nominate(plant,state,sequence,pose,stage,when,grip):
    if not grip-12e9<=when<grip or state[7]<.72*MAX_GAP_M:
        return None
    goal=np.asarray(pose[:3])
    expected=Rotation.from_quat(pose[3:7])
    start=Rotation.from_quat(state[3:7])
    before=axes(start,expected)
    distance,_heading,visible=metrics(state[:3],start,goal)
    if distance>.225:
        return None
    action,path,_=plant.decode(state,sequence)
    tip,orient=plant.arm.pose(path[EXECUTE_STEPS-1])
    after=axes(orient,expected)
    newer,_heading,_vis=metrics(tip,orient,goal)
    gain=before-after
    width=action[:EXECUTE_STEPS,6]
    if (stage=="close" and when+EXECUTE_STEPS*PERIOD_NS<=grip+100_000_000
            and distance<.060 and max(before)<16. and strong_closing(state[7],width)):
        group="close_when_aligned"
    elif (stage in EARLY and when+EXECUTE_STEPS*PERIOD_NS<grip and distance>.026
            and before[0]>=12. and gain[0]>=2.7 and gain[1]>=-9. and newer-distance<=.010
            and width.min()>=state[7]-.001 and state[7]>=.82*MAX_GAP_M):
        group="hold_open_and_align"
    else:
        return None
    return dict(kind=group,distance_mm=float(1000.*distance),reference_inside_frustum=bool(visible),
                initial_pinch_deg=float(before[0]),initial_forward_deg=float(before[1]),pinch_gain_deg=float(gain[0]),
                reference_rotation_xyzw=np.asarray(pose[3:7]).tolist())


def contact_pose(number,samples):
    compatible=[r for ns,r in samples.items() if 0<=number-ns<=125_000_000
                and age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)]
    if not compatible:
        raise ValueError("No contemporaneous measured robot pose at the independent opposed contact witness")
    return max(compatible,key=lambda r:r["feedback_ns"])["measured"]


def build(a):
    manifest=a.data/"manifest.json"
    roster,joined_labels,recorded=map(read,(manifest,a.labels,a.admission))
    if (Path(joined_labels["source_manifest"])!=manifest or joined_labels["inputs"].get(str(a.urdf))!=sha256(a.urdf)
            or not joined_labels.get("jaw_closure_projection")):
        raise ValueError("The original actions must be signed to the frozen corpus and real robot plant")
    held={r["tree"] for r in roster["rows"] if r["split"]!="train"}
    train={(r["site"],r["tree"]) for r in roster["rows"] if r["split"]=="train"}-{
        (r["site"],r["tree"]) for r in roster["rows"] if r["tree"] in held}
    inputs=joined_labels["inputs"]|recorded["inputs"]|fingerprints([manifest,a.labels,a.admission,a.urdf,Path(__file__)])
    require_hashes(inputs)
    plant=NativeChunk(a.urdf)
    out_rows,registered=set(),[]
    refs={}

    def retain(origin,idx,row,state,actions,grip,pose):
        if (row["site"],row["tree"]) not in train:
            raise ValueError("A reserved tree cannot influence alignment or timing training")
        timing=row["time_ns"]
        visual=nominate(plant,state,actions,pose,row["stage"],timing,grip)
        if visual is not None:
            key=origin,idx
            if key in out_rows:
                raise ValueError("One physical window must not vote twice")
            out_rows.add(key)
            registered.append(visual|dict(source=origin,index=idx,site=row["site"],tree=row["tree"],time_ns=timing))

    archives={r["recording"]:r for r in recorded["recordings"]
              if r.get("physical_scope","complete") in ("complete","pretransfer_only")}
    with np.load(a.data/"actions.npz",allow_pickle=False) as raw,np.load(joined_labels["arrays"],allow_pickle=False) as bank:
        state,actions,good=raw["state"],bank["labels"],bank["eligible"]
    for i,row in enumerate(roster["rows"]):
        key=row["tape"]
        if not (good[i] and row["split"]=="train" and row["scope"]==SCOPE and
                key in archives and row["stage"] in EARLY|{"close"}):
            continue
        tape=Path(key)
        if key not in refs:
            samples,side,grip,_,proof,proof_path=physical_witness(tape.parents[1],archives[key])
            inputs|=proof|fingerprints([proof_path,tape/"samples.jsonl",tape/"side_lenses.jsonl"])
            refs[key]=samples,side,grip,contact_pose(grip,samples)
        samples,side,grip,pose=refs[key]
        t=row["time_ns"]
        if not grip-12e9<=t<grip:
            continue
        original=samples[t]
        images=joined(original,side[t],t)
        if (images is None or not np.allclose(state[i],np.r_[original["measured"],original["measured_joints"][:6]],
                                             rtol=0.,atol=1.e-7)
                or any(str(tape/n) not in inputs for n in (original["wrist"],original["overview"],*images.values()))):
            raise ValueError("A training patch cannot be separated from its four source frames")
        retain("portable",i,row,state[i],actions[i],grip,pose)
    for archive in a.visited:
        d=read(archive)
        if d["schema"]!=VISITED_SCHEMA or d["inputs"].get(str(manifest))!=inputs[str(manifest)]:
            raise ValueError("The recovery data must use this original frozen tree partition")
        require_hashes(d["inputs"])
        inputs|=d["inputs"]|fingerprints([archive])
        with np.load(d["arrays"],allow_pickle=False) as bank:
            state,actions=bank["state"],bank["actions"]
        for i,row in enumerate(d["rows"]):
            if row["stage"] not in EARLY|{"close"}:
                continue
            key=row["proof"]
            if key not in refs:
                source=Path(key)
                doc=read(source)
                physical=read(source.parent/"physical_pick.json")
                if doc["site"]!=row["site"] or doc["tree"]!=row["tree"]:
                    raise ValueError("A recovery pose refers to a different independently recorded fruit")
                tape=Path(doc["episode"])/"samples.jsonl"
                grip=round(physical["grip"]["sim_s"]*1e9)
                refs[key]=grip,contact_pose(grip,index_frames(tape))
                inputs|=fingerprints([source,tape,source.parent/"physical_pick.json"])
            grip,pose=refs[key]
            retain(str(archive),i,row,state[i],actions[i],grip,pose)
    counts=Counter(r["kind"] for r in registered)
    trees={k:len({r["tree"] for r in registered if r["kind"]==k}) for k in counts}
    broad=sum(r["kind"]=="hold_open_and_align" and r["initial_pinch_deg"]>=35. for r in registered)
    require_hashes(inputs)
    save(a.output,dict(schema=SCHEMA,manifest=str(manifest),rows=registered,counts=dict(counts),trees=trees,
        open_axis_error_at_least_35_deg=broad,inputs=inputs,
        scope="The eventual observed physical closure frame is an offline teacher reference, not a VLA observation."))
    print(json.dumps(dict(counts=counts,trees=trees,large_angle_windows=broad)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","admission","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",default=[])
    build(p.parse_args())
