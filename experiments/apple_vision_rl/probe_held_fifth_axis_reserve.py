"""Compare raw proposals and unchanged joint guards on an actual held fifth-axis stop."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import probe_held_sampled_pinch_progress as stock
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M
from .continuous_time_scaling import Denied, compile_timed_prefix
from .native_joint_policy_wire import cert_solver
from .paper.approach_capture import fingerprints, require_hashes
from .paper.limit_guarded_native_vla import RECOVER_RAD, WATCH_RAD, reserves
from .parked_scene import FINGERS, JOINTS


AXIS = 4


def measured_feedback(q,low,high):
    # Match the live nanometre finger-stop rule without importing ROS into this CPU audit.
    if (not np.isfinite(q).all() or np.any(q[:6]<low[:6]) or np.any(q[:6]>high[:6]) or
            not np.array_equal(low[6:],[0.,0.]) or not np.array_equal(high[6:],[MAX_GAP_M/2.]*2)):
        return q
    fingers = np.clip(q[6:],low[6:],high[6:])
    return np.r_[q[:6],fingers] if np.max(abs(fingers-q[6:]))<=1.e-8 else q


def guard(q,path,bounds):
    start,least,end,accepted = reserves(path,bounds)
    if abs(start[AXIS]-min(q[AXIS]-bounds[0][AXIS],bounds[1][AXIS]-q[AXIS]))>1.e-8:
        raise ValueError("The original observed and timed prefixes do not have the same start")
    return dict(admitted=accepted,initial_rad=float(start[AXIS]),minimum_rad=float(least[AXIS]),
                terminal_rad=float(end[AXIS]),inward_rad=float(end[AXIS]-start[AXIS]),
                requested_inward=bool(end[AXIS]-start[AXIS]>=RECOVER_RAD),timed_segments=len(path.segments))


def enrolled(terminal,proof,urdf):
    joints = {j.get("name"):j.find("limit") for j in ET.parse(urdf).getroot().findall("joint")}
    bounds = [np.asarray([float(joints[n].get(k)) for n in JOINTS+FINGERS]) for k in ("lower","upper","velocity")]
    near,far,entries = [],[],{}
    for p in sorted(terminal.glob("chunk_????.npz")):
        if str(p) not in proof["inputs"]:
            raise ValueError("Preselect only actual previously signed original observation packets")
        i = int(p.stem.split("_")[-1])
        with np.load(p,allow_pickle=False) as f:
            q,t = f["joints"], int(f["sampled_ns"])
        d = float(min(q[AXIS]-bounds[0][AXIS],bounds[1][AXIS]-q[AXIS]))
        entries[i] = (q,t)
        (near if d<=WATCH_RAD+1.e-8 else far).append(i)
    if len(near)<4 or len(far)<2:
        raise ValueError("Require both real encountered near-limit and ordinary held frames")
    choose = lambda g,k: [g[i] for i in np.linspace(0,len(g)-1,min(k,len(g)),dtype=int)]
    group = dict.fromkeys(choose(near,6),"near_fifth_limit")|dict.fromkeys(choose(far,2),"ordinary_reference")
    return group,entries,bounds


@torch.inference_mode()
def sampled(actor,images,states,entries,group,bounds):
    rows = []
    for seed in stock.SEEDS:
        actions = actor.predict_native(images,states,[stock.PROMPT]*len(states),
                                       generator=torch.Generator().manual_seed(seed))
        for i,s,(command,raw,_) in zip(stock.BATCHES,states,actions,strict=True):
            q,t = entries[i]
            if not np.array_equal(q[:6],s[8:]):
                raise ValueError("Timed mechanical replay must start at its own measured state")
            stock.check_certificate(actor.native,s,command,raw)
            initial = min(q[AXIS]-bounds[0][AXIS],bounds[1][AXIS]-q[AXIS])
            ending = min(raw[EXECUTE_STEPS-1,AXIS]-bounds[0][AXIS],bounds[1][AXIS]-raw[EXECUTE_STEPS-1,AXIS])
            row = dict(frame=i,cohort=group[i],seed=seed,raw_inward_rad=float(ending-initial),
                       raw_open_prefix=bool(np.min(command[:EXECUTE_STEPS,6])>=.014))
            try:
                exact = measured_feedback(q,*bounds[:2])
                mechanically = compile_timed_prefix(s[:8],command,t,t,exact,*bounds,cert_solver(s[:8],command,raw),
                                                  lambda _:True,actor.native.arm.pose)
            except (Denied,ValueError) as exc:
                row.update(rejected=str(exc))
            else:
                row.update(guard(q,mechanically,bounds))
            rows.append(row)
    counts = {}
    for cohort in sorted(set(group.values())):
        data = [r for r in rows if r["cohort"]==cohort]
        valid = [r for r in data if r.get("admitted")]
        counts[cohort] = dict(samples=len(data),timed_admitted=len(valid),
            inward_after_guard=sum(r["requested_inward"] for r in valid),
            median_raw_inward_rad=float(np.median([r["raw_inward_rad"] for r in data])),
            refused=dict(Counter(r["rejected"] for r in data if "rejected" in r)))
    return dict(samples=rows,counts=counts)


def run(a):
    proof = stock.read(a.alignment)
    group,entries,bounds = enrolled(a.route/"episodes"/proof["site"],proof,a.urdf)
    save = stock.save

    def invoke(actor,images,states,_point,_axis):
        return sampled(actor,images,states,entries,group,bounds)

    def signed(path,doc):
        roundoff = Path(__file__).parent/"paper/continuous_sim_finger_roundoff.py"
        doc |= dict(inputs=doc["inputs"]|fingerprints([Path(__file__),roundoff]),cohorts=group,joint=AXIS+1,
                    scope="Read-only unmodified proposals with native rate/position/corridor guards. No collision "
                          "queries, physical grasps or movement claimed; age zero at each archived decision epoch.")
        require_hashes(doc["inputs"])
        return save(path,doc)

    with (patch.object(stock,"BATCHES",tuple(sorted(group))),patch.object(stock,"sample",invoke),
          patch.object(stock,"save",signed)):
        stock.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("alignment","route","training","urdf","before","after","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
