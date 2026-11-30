"""Match real open-approach actions to independently proven pre-grip closures."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M,PERIOD_NS
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import physical_witness,strong_closing


KINDS = frozenset(("launch","approach","curved_approach"))
SCHEMA = "native-four-lens-same-stop-closure-contrast-v1"


def open_candidate(state,actions):
    now,feel = state[7],actions[:EXECUTE_STEPS]
    return (now>=.72*MAX_GAP_M and feel[:,6].min()>=.90*MAX_GAP_M and
            now-feel[:,6].min()<.0007 and np.linalg.norm(feel[:,:3].sum(axis=0))>=.002)


def match(positives,others,state,ticks):
    ready = np.ascontiguousarray(positives,dtype=int)
    approaching = np.ascontiguousarray(others,dtype=int)
    if not len(ready) or not len(approaching):
        return []
    picks = []
    difference = state[approaching,:3][None,:]-state[ready,:3][:,None]
    meters = np.linalg.norm(difference,axis=2)
    radians = 2.*np.arccos(np.clip(np.abs(state[ready,3:7]@state[approaching,3:7].T),0.,1.))
    jaws = np.abs(state[ready,7,None]-state[approaching,7][None,:])
    delay = (ticks[ready,None]-ticks[approaching][None,:])/1.e9
    admissible = (jaws<=.0015)&(delay>=.45)&(delay<=10.)
    for close,low,high,turn,mode in ((.045,.008,.120,.35,"near"),(.240,.120,.46,.90,"far")):
        options = admissible&(meters>=low)&(meters<high)&(radians<=turn)
        errors = np.abs(meters-close)+.035*radians+.006*np.abs(jaws/.0015)
        ranked = [(float(errors[i,j]),i,j) for i,j in zip(*np.nonzero(options),strict=True)]
        used_near,used_ready = [],[]
        for _,i,j in sorted(ranked):
            clip,wait = int(ready[i]),int(approaching[j])
            if (wait in used_near or clip in used_ready or
                    any(abs(ticks[wait]-ticks[k])<2*PERIOD_NS for k in used_near) or
                    any(abs(ticks[clip]-ticks[k])<2*PERIOD_NS for k in used_ready)):
                continue
            used_near.append(wait)
            used_ready.append(clip)
            picks.append(dict(ready=clip,earlier=wait,separation_m=float(meters[i,j]),
                rotation_rad=float(radians[i,j]),gap_difference_m=float(jaws[i,j]),kind=mode))
    return picks


def build(a):
    manifest = a.data/"manifest.json"
    source,label,registry = map(read,(manifest,a.labels,a.admission))
    if Path(label["source_manifest"])!=manifest or not label.get("jaw_closure_projection"):
        raise ValueError("Use the verified native closure labels and their exact frozen image bank")
    pins = label["inputs"]|registry["inputs"]|fingerprints([manifest,a.labels,a.admission,Path(__file__)])
    pins |= {str(a.data/p):h for p,h in source["bundles"].items()}
    require_hashes(pins)
    with np.load(a.data/"actions.npz",allow_pickle=False) as f,np.load(label["arrays"],allow_pickle=False) as g:
        state,actions,eligible = f["state"],f["actions"],g["eligible"]
    held = {r["tree"] for r in source["rows"] if r["split"]!="train"}
    witnesses = {r["recording"]:r for r in registry["recordings"]
        if r.get("physical_scope","complete") in ("complete","pretransfer_only")}
    pools = defaultdict(list)
    ticks = np.asarray([r["time_ns"] for r in source["rows"]],dtype=np.int64)
    for i,(r,training) in enumerate(zip(source["rows"],eligible,strict=True)):
        if training and r["split"]=="train" and r["scope"]==SCOPE and r["tape"] in witnesses:
            pools[r["tape"]].append(i)
    pairs = []
    for tape,indices in sorted(pools.items()):
        item = witnesses[tape]
        if item["tree"] in held or any((source['rows'][i]['site'],source['rows'][i]['tree'])!=(item['site'],item['tree']) for i in indices):
            raise ValueError("A matched training group must be bound to its physical tree")
        _,_,grip,restricted,signed,path = physical_witness(Path(tape).parents[1],item)
        close = [i for i in indices if source["rows"][i]["stage"]=="close" and
            ticks[i]+EXECUTE_STEPS*PERIOD_NS<grip and (restricted is None or ticks[i] in restricted)
            and strong_closing(state[i,7],actions[i,:,6])]
        open_only = [i for i in indices if source["rows"][i]["stage"] in KINDS and
                     ticks[i]+EXECUTE_STEPS*PERIOD_NS<grip and open_candidate(state[i],actions[i])]
        selected = match(close,open_only,state,ticks)
        if selected:
            pins |= signed|fingerprints([path])
            pairs.extend(x|dict(tree=item["tree"],site=item["site"],tape=tape,grip_ns=grip) for x in selected)
    by_kind = Counter(p["kind"] for p in pairs)
    if min(by_kind[k] for k in ("near","far"))<4 or len({p["tree"] for p in pairs})<5:
        raise ValueError(f"Too few measured matched closure pairs: {by_kind}")
    require_hashes(pins)
    save(a.output,dict(schema=SCHEMA,pairs=pairs,kind_counts=dict(by_kind),inputs=pins,
        scope="Two authentic image/encoder/action observations from the same physical stop. No simulator pose enters inference."))
    print(json.dumps(dict(pairs=len(pairs),trees=len({p["tree"] for p in pairs}),by_kind=by_kind)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","admission","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
