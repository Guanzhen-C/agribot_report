"""Select closed gripper windows with certified same-fruit physical custody."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_shift_action_pairs import exposure, physical
from .continuous_chunk import HORIZON, MAX_GAP_M, PERIOD_NS
from .native_joint_chunk import SCHEMA as NATIVE
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "actual-native-closed-gripper-positive-custody-v1"


def has_custody(row,state,commands,begin,end):
    t = row["time_ns"]
    gaps = (1.+commands[:,6])*.5*MAX_GAP_M
    return (row["stage"] in ("twist","carry") and begin+100_000_000<=t and t+HORIZON*PERIOD_NS<end and
            .001<=state[7]<=.008 and np.isfinite(gaps).all() and gaps.max()<=.008)


def run(a):
    manifest,records = a.data/"manifest.json",a.data/"panorama_admission.json"
    base,corpus,physical_sources,labels = map(read,(a.baseline,manifest,records,a.labels))
    if (labels["schema"]!=NATIVE or Path(labels["source_manifest"])!=manifest or base["layout"]!=corpus["layout"] or
            corpus["overview_panorama"]!=optics.document() or base["overview_panorama"]!=optics.document()):
        raise ValueError("Custody contrast must use the same native plant and cameras")
    pins = fingerprints([a.baseline,manifest,records,a.labels,a.urdf,Path(__file__)])
    for group in (labels["inputs"],physical_sources["inputs"],{str(a.data/k):v for k,v in corpus["bundles"].items()}):
        if any(pins[k]!=group[k] for k in pins.keys() & group.keys()):
            raise ValueError("Original custody and native commands disagree")
        pins |= group
    if labels["inputs"].get(str(a.urdf))!=pins[str(a.urdf)]:
        raise ValueError("Use the exact registered vehicle description")
    require_hashes(pins)
    held = {r["tree"] for r in base["rows"] if r["split"]!="train"}
    allowed = {(r["site"],r["tree"]) for r in base["rows"] if r["split"]=="train" and r["tree"] not in held}
    sources = {r["recording"]:r for r in physical_sources["recordings"] if r.get("physical_scope","complete")=="complete"}
    index = defaultdict(list)
    with np.load(a.data/"actions.npz",allow_pickle=False) as f, np.load(labels["arrays"],allow_pickle=False) as z:
        s,offsets,y,eligible = f["state"],f["offsets"],z["labels"],z["eligible"]
    for i,row in enumerate(corpus["rows"]):
        if eligible[i] and row["tape"] in sources and row["scope"]==optics.SCOPE and row["stage"] in ("twist","carry"):
            if row["split"]!="train" or (row["site"],row["tree"]) not in allowed:
                continue
            index[row["tape"]].append(i)
    rows,x,states,actions = [],[],[],[]
    with (a.data/"camera_jpeg.bin").open("rb") as stream:
        for tape,ids in sorted(index.items()):
            src = sources[tape]
            site,tree = src["site"],src["tree"]
            if (site,tree) not in allowed:
                raise ValueError("No independent test tree can supervise grip context")
            _,p,_,_,evidence = physical(src)
            if any(pins[k]!=evidence[k] for k in pins.keys() & evidence.keys()):
                raise ValueError("The actual same-fruit record changed")
            pins |= evidence
            lower,upper = (round(p[k]["sim_s"]*1.e9) for k in ("grip","opening"))
            if not lower<round(p["break_event"]["sim_s"]*1.e9)<upper:
                raise ValueError("Only verified physical custody and intentional release can label a hold")
            accepted = []
            for i in ids:
                r = corpus["rows"][i]
                if (r["site"],r["tree"])!=(site,tree):
                    raise ValueError("A physical track cannot label images of another fruit")
                if has_custody(r,s[i],y[i],lower,upper):
                    accepted.append(i)
            for k in np.linspace(0,len(accepted)-1,min(len(accepted),24),dtype=int):
                i = accepted[k]
                r = corpus["rows"][i]
                rows.append(dict(site=site,tree=tree,proof=src["proof"],stamp_ns=r["time_ns"]))
                x.append(exposure(stream,offsets[i]))
                states.append(s[i])
                actions.append(y[i])
    counts = Counter(r["tree"] for r in rows)
    if len(counts)<3 or min(counts.values())<6:
        raise ValueError("Insufficient directly observed holding context across trees")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    result = a.output/"physical_closed_holds.npz"
    np.savez_compressed(result,images=np.stack(x),state=np.stack(states),actions=np.stack(actions))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=counts,arrays=str(result),
        inputs=pins|fingerprints([result]),scope="Only fully witnessed grasp to release windows; the class and reference actions are not actor inputs."))
    print(json.dumps(dict(frames=len(rows),trees=counts)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","baseline","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
