"""Index causal RGB history and measure old observations without changing action labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .continuous_chunk import MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_orchard_approach_progress import registered_point
from .paper.audit_physical_wrist_alignment import score
from .paper.joint_stations import read, save


SCHEMA = "causal-native-orchard-rgb-history-v1"
LAGS_NS = (400_000_000, 800_000_000, 1_600_000_000, 3_200_000_000)
TOLERANCE_NS = 150_000_000


def slots(stamps):
    t = np.asarray(stamps,dtype=np.int64)
    if t.ndim!=1 or not len(t) or np.any(t<=0) or np.any(np.diff(t)<=0):
        raise ValueError("A history stream must have distinct ascending physical timestamps")
    target = t[:,None]-np.asarray(LAGS_NS)
    right = np.searchsorted(t,target).clip(0,len(t)-1)
    left = (right-1).clip(min=0)
    i = np.where(np.abs(t[left]-target)<=np.abs(t[right]-target),left,right)
    use = (np.abs(t[i]-target)<=TOLERANCE_NS) & (t[i]<t[:,None])
    return np.where(use,i,-1)


def bind(rows, proof_key=None):
    groups = defaultdict(list)
    for n,r in enumerate(rows):
        key = proof_key if proof_key is not None else r["proof"]
        groups[key].append((int(r["time_ns"]),n))
    indices = np.full((len(rows),len(LAGS_NS)),-1,dtype=np.int64)
    age = np.zeros_like(indices)
    for group in groups.values():
        group.sort()
        t,offset = np.asarray(group,dtype=np.int64).T
        linked = slots(t)
        valid = linked>=0
        indices[offset] = np.where(valid,offset[linked],-1)
        age[offset] = np.where(valid,t[:,None]-t[linked],0)
    return indices,age


def build(a):
    admission = read(a.full)
    if admission["approved"] is not True or len(admission["trees"])<2:
        raise ValueError("The whole-task course must be independently admitted first")
    full = Path(admission["dataset"])
    pins = admission["inputs"] | fingerprints([a.full, full, a.manifest, Path(__file__)])
    manifest = read(a.manifest)["rows"]
    allowed = {(r["tree"],r["site"]) for r in manifest if r["split"]=="train"}
    held = {r["tree"] for r in manifest if r["split"]!="train"}
    sources, counts, index = [], {}, {}
    for label, path in (("complete",full), ("direct_auxiliary",a.direct)):
        if path is None:
            continue
        doc = read(path)
        if label=="direct_auxiliary" and (doc["complete_custody"] is not False or
                doc["standalone_training_admission"] is not False or doc["actual_stem_detachment"] is not True):
            raise ValueError("The early clip cannot provide any later task outcomes")
        rows = doc["rows"]
        if any(r["tree"] in held or (r["tree"],r["site"]) not in allowed for r in rows):
            raise ValueError("Held fruits cannot supply training history")
        raw = doc["inputs"]
        if (any(pins[k]!=raw[k] for k in pins.keys()&raw.keys()) or
                raw.get(str(a.manifest))!=pins[str(a.manifest)] or doc["arrays"] not in raw):
            raise ValueError("Each native history must share the exact original tree split and image evidence")
        pins |= raw | fingerprints([path])
        offsets, ages = bind(rows, str(path) if label=="direct_auxiliary" else None)
        index[label+"_indices"],index[label+"_ages_ns"] = offsets,ages
        coverage = Counter(int(n) for n in (offsets>=0).sum(axis=1))
        available = [r for r,n in zip(rows,(offsets>=0).sum(axis=1),strict=True) if n>=2]
        counts[label] = dict(frames=len(rows), valid_slots=dict(coverage),
              early_trees=sorted({r["tree"] for r in available if r.get("stage")=="approach_recovery"}))
        sources.append(dict(kind=label, dataset=str(path), arrays=doc["arrays"]))
    if len(counts["complete"]["early_trees"])<2:
        raise ValueError("Need genuine motion history across multiple complete training episodes")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    data = a.output/"causal_indices.npz"
    np.savez_compressed(data,**index)
    save(a.output/"dataset.json",dict(schema=SCHEMA,counts=counts,sources=sources,index=str(data),lags_ns=LAGS_NS,
        inputs=pins|fingerprints([data]),scope="Only earlier recorded frames in the same episode. Zero age and -1 means missing."))
    print(json.dumps(counts),flush=True)


def compare(a):
    pins, observations, seen = fingerprints([*a.alignment,Path(__file__)]), [], set()
    for ref in a.alignment:
        witness = read(ref)
        prior = witness["inputs"]
        if any(prior[k]!=pins[k] for k in prior.keys()&pins.keys()):
            raise ValueError("Held runs do not refer to the same immutable orchard")
        pins |= prior
        original = witness["teacher"]
        for run in witness["comparisons"]:
            root = Path(run["run"])
            if root in seen:
                continue
            seen.add(root)
            case = root/"episodes"/witness["site"]
            terminal = case/"route_stop_result.json"
            base = read(terminal)["parked_base_in_world"]
            target = registered_point(original["tcp"][:3],original["base"],base)
            grip = Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(original["base"][3:])*Rotation.from_quat(original["tcp"][3:])
            stamps, measures = [], []
            paths = sorted(case.glob("chunk_????.npz"))
            for path in paths:
                with np.load(path,allow_pickle=False) as f:
                    t = int(f["sampled_ns"])
                    raw = case/"panorama_sources"/f"{t}.npz"
                    with np.load(raw,allow_pickle=False) as channels:
                        ns = [int(n) for n in channels["stamps_ns"]]
                        panorama = optics.project({k:channels[k] for k in optics.CAMERA_YAW})
                        if (not np.array_equal(f["observations"],np.stack((channels["wrist"],panorama))) or
                                len(ns)!=4 or max(ns)-min(ns)>MAX_STEREO_SKEW_NS or
                                any(not 0<=t-n<=MAX_CAMERA_AGE_NS for n in ns) or
                                not 0<=t-int(f["joint_ns"])<=MAX_JOINT_AGE_NS):
                            raise ValueError("A historical camera sample must match the original causal exposure")
                    stamps.append(t)
                    measures.append(f["measured"])
                pins |= fingerprints([path,raw])
            if len(paths)!=run["frames"]:
                raise ValueError("Require the complete original held observation sequence")
            d,_tool,_jaw,current = score(np.stack(measures),target,grip)
            history = slots(stamps)
            prior = current[history] & (history>=0)
            previous = (~current)&prior.any(axis=1)
            near = d<=.225
            observations.append(dict(run=str(root),n=len(stamps),present_in_geometric_frustum=int(current.sum()),
                hidden_now_with_prior_geometric_frustum=int(previous.sum()), near_with_prior_geometric_frustum=int((near&previous).sum()),
                per_slot_hidden_now=[int(v) for v in ((~current)[:,None]&prior).sum(axis=0)],
                median_observation_interval_ns=int(np.median(np.diff(stamps)))))
            pins |= fingerprints([terminal])
    require_hashes(pins)
    save(a.output,dict(lags_ns=LAGS_NS,results=observations,inputs=pins,
         scope="Geometric wrist frustum only; not proof of apple visibility, occlusion, or harvest. No inference inputs changed."))
    print(json.dumps(observations),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode",required=True)
    path = lambda s:Path(s).resolve()
    build_p = sub.add_parser("build")
    for key in ("full","direct","manifest","output"):
        build_p.add_argument("--"+key,type=path,required=key!="direct")
    audit_p = sub.add_parser("audit")
    audit_p.add_argument("--alignment",type=path,action="append",required=True)
    audit_p.add_argument("--output",type=path,required=True)
    a = p.parse_args()
    (build if a.mode=="build" else compare)(a)
