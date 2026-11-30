"""Export measured transitions from a visible chassis bearing into a real wrist image."""

import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_native_shift_action_pairs import exposure, physical
from .build_orchard_panorama import joined,packed_rgb
from .build_panorama_visible_contacts import local_pixel,supported
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M,MAX_JOINT_AGE_NS,PERIOD_NS
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames
from .native_joint_chunk import NativeChunk,SCHEMA as NATIVE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


SCHEMA = "observed-original-camera-handoff-under-actual-action-v1"
EARLY = {"launch","approach","curved_approach"}


def verdict(start,after,wrist0,wrist1,from_pano,point):
    if min(start[7],after[7])<.82*MAX_GAP_M or not from_pano:
        return None
    d0,d1 = np.linalg.norm(point-start[:3]),np.linalg.norm(point-after[:3])
    if not wrist0 and wrist1 and d1<=d0+.010:
        return "measured_acquisition"
    if wrist0 and wrist1 and d1<=d0-.004:
        return "measured_hold_and_approach"
    return None


def run(a):
    manifest,rec = a.data/"manifest.json",a.data/"panorama_admission.json"
    native,doc,baseline,admission = map(read,(a.labels,manifest,a.baseline,rec))
    if (native["schema"]!=NATIVE or Path(native["source_manifest"])!=manifest or doc["layout"]!=baseline["layout"] or
            doc.get("overview_panorama")!=optics.document()):
        raise ValueError("Use the frozen physical orchard datasets and original camera transform")
    pins = fingerprints([a.labels,manifest,rec,a.baseline,a.urdf,Path(__file__)]) | {str(a.data/p):h for p,h in doc["bundles"].items()}
    for part in (native["inputs"],admission["inputs"]):
        if any(pins[k]!=part[k] for k in pins.keys()&part.keys()):
            raise ValueError("Source actuator and image provenance disagree")
        pins |= part
    require_hashes(pins)
    held = {r["tree"] for r in baseline["rows"] if r["split"]!="train"}
    permitted = {(r["site"],r["tree"]) for r in baseline["rows"] if r["split"]=="train"}
    portable = {r["recording"]:r for r in admission["recordings"] if r.get("physical_scope","complete")=="complete"}
    with np.load(a.data/"actions.npz",allow_pickle=False) as r, np.load(native["arrays"],allow_pickle=False) as s:
        state,offsets,controls,keep = r["state"],r["offsets"],s["labels"],s["eligible"]
    groups = defaultdict(list)
    for i,(r,valid) in enumerate(zip(doc["rows"],keep,strict=True)):
        if valid and (r["split"]=="train" and r["tape"] in portable and r["scope"]==optics.SCOPE and r["stage"] in EARLY):
            groups[r["tape"]].append(i)
    arm = NativeChunk(a.urdf)
    rows,x,y,s = [],[],[],[]
    with (a.data/"camera_jpeg.bin").open("rb") as stream:
        for tap,indices in sorted(groups.items()):
            original,path = portable[tap],Path(tap)
            site,tree = original["site"],original["tree"]
            if tree in held or (site,tree) not in permitted:
                raise ValueError("Do not label the original held orchard inspection views")
            _,pickup,point,base,new = physical(original)
            pins |= new
            sample,side = (path/n for n in ("samples.jsonl","side_lenses.jsonl"))
            tape,lenses = index_frames(sample),index_frames(side)
            pins |= fingerprints([sample,side])
            grip = round(pickup["grip"]["sim_s"]*1.e9)
            pano = local_pixel(point,base,base)
            last = defaultdict(lambda:-10**12)
            for i in indices:
                row = doc["rows"][i]
                if (row["site"],row["tree"])!=(site,tree):
                    raise ValueError("Frame name and original scenario differ")
                t,u = row["time_ns"],row["time_ns"]+EXECUTE_STEPS*PERIOD_NS
                if u>=grip or t not in lenses or u not in lenses or u not in tape or state[i,7]<.82*MAX_GAP_M:
                    continue
                now,after = tape[t],tape[u]
                if not age_allowed(after,"feedback_ns",MAX_JOINT_AGE_NS):
                    continue
                original_views,future_views = joined(now,lenses[t],t),joined(after,lenses[u],u)
                if original_views is None or future_views is None:
                    continue
                stay = np.asarray(after["measured"])
                initial = np.asarray(now["measured"])
                if not np.allclose(np.r_[initial,now["measured_joints"][:6]],state[i],rtol=0.,atol=1.e-7):
                    raise ValueError("The trained packet and real historical wrist no longer agree")
                before,behind = wrist_pixel(initial,point),wrist_pixel(stay,point)
                if behind is None:
                    continue
                paths = tuple(path/r["wrist"] for r in (now,after))
                if any(str(v) not in new for v in paths):
                    raise ValueError("Both before and after images must be signed original exposures of this run")
                pictures = exposure(stream,offsets[i])
                has_start = before is not None and supported(pictures[0],before)
                has_after = supported(packed_rgb(paths[1]),behind)
                outcome = verdict(initial,stay,has_start,has_after,supported(pictures[1],pano),point)
                if outcome is None or t-last[outcome]<2*PERIOD_NS:
                    continue
                _,axes,_ = arm.decode(state[i],controls[i])
                joints_after = np.asarray(after["measured_joints"][:6])
                if np.max(abs(axes[EXECUTE_STEPS-1]-joints_after))>.050:
                    continue
                last[outcome] = t
                rows.append(dict(site=site,tree=tree,kind=outcome,recording=tap,stamp_ns=t,after_ns=u,
                                 point_for_training_score_only=point.tolist()))
                x.append(pictures)
                y.append(controls[i])
                s.append(state[i])
    kinds = sorted({r["kind"] for r in rows})
    counts = {k:Counter(r["tree"] for r in rows if r["kind"]==k) for k in kinds}
    report = dict(frames=len(rows),by_kind=counts)
    print(json.dumps(report),flush=True)
    if (set(kinds)!={"measured_acquisition","measured_hold_and_approach"} or min(len(c) for c in counts.values())<3
            or min(sum(c.values()) for c in counts.values())<6):
        raise ValueError("Camera reacquisition is not adequately represented across distinct certified training trees")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    dest = a.output/"native_actual_handoff.npz"
    np.savez_compressed(dest,images=np.stack(x),state=np.stack(s),actions=np.stack(y))
    save(a.output/"dataset.json",dict(report|dict(schema=SCHEMA,rows=rows,arrays=str(dest),inputs=pins|fingerprints([dest]),
         scope="Observed start and actual measured end; geometric projection and nearby color corroborate the view, not pixel identity. "
              "The true contact is permitted in supervised losses only and excluded from any runtime input.")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","baseline","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
