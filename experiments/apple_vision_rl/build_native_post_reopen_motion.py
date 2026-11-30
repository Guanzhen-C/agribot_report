"""Distill actually executed safe-stow and fruit-reentry motion after a real reopening."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .build_native_empty_reopen_windows import SOURCE
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, MAX_JOINT_AGE_NS, PERIOD_NS
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames
from .export_visited_harvest_training import SCHEMA as FULL
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .parked_scene import STOW


SCHEMA = "observed-native-open-jaw-stow-and-fruit-reentry-v1"
KINDS = ("back_to_stow","reacquire_and_approach")


def observed_direction(s0,s1,q0,q1,stem,before_reentry):
    if min(s0[7],s1[7])<.82*MAX_GAP_M:
        return None
    if before_reentry:
        gain = np.linalg.norm(q0-STOW)-np.linalg.norm(q1-STOW)
        if gain>=.035:
            return KINDS[0]
        return None
    acquired = wrist_pixel(s0,stem) is None and wrist_pixel(s1,stem) is not None
    gain = np.linalg.norm(stem-s0[:3])-np.linalg.norm(stem-s1[:3])
    if (acquired and gain>=-.005) or gain>=.006:
        return KINDS[1]
    return None


def merged(pins,source):
    if any(pins[k]!=source[k] for k in pins.keys() & source.keys()):
        raise ValueError("The actual source receipt changed between acquisition and use")
    pins.update(source)


def proof_geometry(path,pins):
    proof = read(path)
    directory = path.parent
    opening = Path(proof["opening"])
    required = (directory/"harvest.json",directory/"physical_pick.json",opening)
    extra = fingerprints([path,*required])
    for source in (proof["signed"],extra):
        merged(pins,source)
    require_hashes(pins)
    if proof["empty_jaw_recovery"]!=SOURCE or len(proof["tray_witnesses"])!=5:
        raise ValueError("Require a true measured reopening and full same-fruit custody")
    events,physical,open_state = map(read,required)
    start = open_state["opened_ns"]
    turn, = (round(r["sim_time"]*1.e9) for r in events["events"] if r["event"]=="grasp_rehearsed_with_loaded_path")
    contact = round(physical["grip"]["sim_s"]*1.e9)
    samples_path = Path(proof["episode"])/"samples.jsonl"
    if not start<turn<contact or str(samples_path) not in proof["signed"]:
        raise ValueError("Recovery, reacquisition and final contact must be recorded in physical order")
    samples = index_frames(samples_path)
    nearest = max((r for t,r in samples.items() if 0<=contact-t<=125_000_000 and
                   age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),key=lambda r:r["feedback_ns"])
    target = np.asarray(nearest["measured"][:3])
    if not np.isfinite(target).all():
        raise ValueError("Use the actual same-fruit grasp witness, not a supplied Cartesian plan")
    return proof,samples,start,turn,contact,target,open_state["origin"]


def run(a):
    pins = fingerprints([a.manifest,a.urdf,Path(__file__)])
    case = read(a.manifest)["rows"]
    held = {r["tree"] for r in case if r["split"]!="train"}
    permitted = {(r["site"],r["tree"]) for r in case if r["split"]=="train" and r["tree"] not in held}
    native = NativeChunk(a.urdf)
    history,all_rows,x,s,y,seen = {},[],[],[],[],set()
    for dataset in a.visited:
        d = read(dataset)
        arrays = Path(d["arrays"])
        if (d["schema"]!=FULL or str(arrays) not in d["inputs"] or
                any(d["inputs"].get(str(p))!=pins[str(p)] for p in (a.manifest,a.urdf))):
            raise ValueError("Use the complete native action export with its original camera and joint layout")
        merged(pins,d["inputs"])
        merged(pins,fingerprints([dataset]))
        require_hashes(pins)
        with np.load(arrays,allow_pickle=False) as z:
            image,state,actions = (z[k] for k in ("images","state","actions"))
        counts = defaultdict(list)
        for index,row in enumerate(d["rows"]):
            stamp = row["time_ns"]
            name = row["proof"]
            if (row["site"],row["tree"]) not in permitted or name not in pins or (name,stamp) in seen:
                raise ValueError("Do not enroll a duplicated or held orchard recording")
            seen.add((name,stamp))
            if row["stage"]!="approach_recovery":
                continue
            if name not in history:
                history[name] = proof_geometry(Path(name),pins)
            p,samples,opened,turn,contact,stem,_ = history[name]
            u = stamp+EXECUTE_STEPS*PERIOD_NS
            if (row["site"],row["tree"])!=(p["site"],p["tree"]):
                raise ValueError("A signed physical grasp cannot supervise another fruit")
            if not opened<=stamp<u<contact or stamp<turn<=u or u not in samples:
                continue
            later = samples[u]
            if not age_allowed(later,"feedback_ns",MAX_JOINT_AGE_NS):
                continue
            s1 = np.asarray(later["measured"])
            q1 = np.asarray(later["measured_joints"][:6])
            _,path,_ = native.decode(state[index],actions[index])
            if np.max(abs(q1-path[EXECUTE_STEPS-1]))>.050:
                continue
            kind = observed_direction(state[index,:8],s1,state[index,8:],q1,stem,stamp<turn)
            if kind:
                counts[(name,kind)].append(index)
        for (name,kind),indices in sorted(counts.items()):
            for i in np.linspace(0,len(indices)-1,min(len(indices),28),dtype=int):
                k = indices[i]
                all_rows.append(d["rows"][k]|dict(kind=kind,origin=history[name][-1]))
                x.append(image[k]); s.append(state[k]); y.append(actions[k])
    totals = {k:Counter(r["tree"] for r in all_rows if r["kind"]==k) for k in KINDS}
    natural = {k:sum(r["origin"]=="actual_empty_close" and r["kind"]==k for r in all_rows) for k in KINDS}
    print(json.dumps(dict(counts=totals,natural=natural)),flush=True)
    if any(len(c)<a.minimum_trees or min(c.values(),default=0)<4 for c in totals.values()) or min(natural.values())<4:
        raise ValueError("Require both actually measured motion phases, including genuine native failure data")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    out = a.output/"native_after_empty_reopen.npz"
    np.savez_compressed(out,images=np.stack(x),state=np.stack(s),actions=np.stack(y))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=all_rows,counts=totals,natural=natural,arrays=str(out),
         inputs=pins|fingerprints([out]),scope="Actual open-jaw retreat and reentry after a witnessed empty opening. "
               "No fruit point, phase, or expert command is received at inference."))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","urdf","output"):
        parser.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--visited",type=lambda p:Path(p).resolve(),action="append",required=True)
    parser.add_argument("--minimum-trees",type=int,choices=(1,2,3),default=2)
    run(parser.parse_args())
