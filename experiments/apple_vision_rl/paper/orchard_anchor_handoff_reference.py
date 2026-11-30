"""Lock a new matched native stage using observations from two pre-motion vetoes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .chain_sweep import PREGRASP_DISTANCE
from .joint_stations import read, save
from .orchard_anchor_native_handoff import ROLES, SCHEMA
from .orchard_anchor_route_bank import STAGE_M
from .stem_match_plan import comparable, pose_gap


def frame_before_veto(path, role):
    ledger = path/(role+".json")
    here = path/role
    h = here/"harvest.json"
    e = read(h)["events"]
    reason, = [x["error"] for x in e if x["event"]=="native_anchor_failed"]
    a, = [x for x in e if (x["event"],x.get("action"),x.get("guard_state"),x.get("accepted")) ==
          ("task_policy_step","ADVANCE","pregrasp",True)]
    if (read(ledger)["process_exit"]==0 or reason!="Native stage differs from the registered acquisition pose" or
            any(x["event"] in {"native_anchor_route_measured","native_anchor_ramp_issued","fruit_deposited"} for x in e)):
        raise ValueError("A reference may only use stopped cases with no view action or contact outcome")
    matched = []
    for file in (here/"whole_task/raw").glob(f"step_{a['step']:02d}*.npz"):
        with np.load(file,allow_pickle=False) as src:
            if int(src["depth_stamp_ns"])==a["wrist_stamp_ns"]:
                matched.append((src["tcp_in_base"],src["base_in_world"],file))
    (tcp, base, frame), = matched
    return tcp,base,fingerprints([h,frame,ledger])


def middle(pairs):
    p = np.asarray(pairs)
    return [*np.mean(p[:,:3],axis=0),*Rotation.from_quat(p[:,3:]).mean().as_quat()]


def freeze(previous, out):
    old = read(previous/"protocol.json")
    if old["schema"]!=SCHEMA or tuple(old["roles"])!=ROLES or old.get("native_reference_reissue"):
        raise ValueError("Use the unmodified initial same-fruit native trial")
    a,b = [frame_before_veto(previous,r) for r in ROLES]
    if not comparable(a[0],a[1],b[0],b[1]):
        raise ValueError("The two native starts are not physically matched")
    taken = old["inputs"]|a[2]|b[2]|fingerprints([previous/"protocol.json",Path(__file__)])
    require_hashes(taken)
    pre = middle([a[0],b[0]])
    base = middle([a[1],b[1]])
    w = Rotation.from_quat(pre[3:]).apply([0.,0.,1.])
    actual = dict(base=base,origin=[*(pre[:3]+STAGE_M*w),*pre[3:]],
                  terminal=[*(pre[:3]+PREGRASP_DISTANCE*w),*pre[3:]])
    diffs = {k:pose_gap(v,old["expected"][k]) for k,v in actual.items()}
    if max(v[0] for v in diffs.values())>.008 or max(v[1] for v in diffs.values())>.035:
        raise ValueError("This is not a small measured stage transition")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",old|dict(inputs=taken,expected=actual,native_reference_reissue=True,
         departure_from_acquisition=diffs,starting_pair=dict(tcp=pose_gap(a[0],b[0]),base=pose_gap(a[1],b[1])),
         scope="Stationary postdiagnostic transfer to a jointly matched native pregrasp pose. No closure labels "
               "used for enrollment, no change to the actual pose-matching tolerance, timer or contact path."))
    print(json.dumps(dict(reference_differences=diffs,starting_pair=pose_gap(a[0],b[0]))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    freeze(a.previous,a.output)
