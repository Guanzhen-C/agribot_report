"""Keep the actual wrist depth behind each independently qualified physical progress frame."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import native_orchard_progress_probe as probe
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save


SCHEMA = "native-orchard-raw-progress-v168"
RAW_ROSTER = (
    ("train","p36",0.,0),("train","p38",0.,1),("train","p41",0.,0),("train","p42",0.,1),
    ("validation","p33",.11,0),("validation","p37",.09,1),
)


def freeze(survey, fit, out):
    with patch.object(probe,"PROFILES",tuple(r[1:] for r in RAW_ROSTER)):
        probe.freeze(survey,fit,out)
    plan = out/"protocol.json"
    jobs = read(plan)["jobs"]
    save(out/"raw_roster.json",dict(schema=SCHEMA, roles={j["id"]:r[0] for r,j in zip(RAW_ROSTER,jobs,strict=True)},
         inputs=fingerprints([plan,Path(__file__),Path(probe.__file__)]),
         scope="Actual unchanged wrist camera, more of its depth field retained. Training and validation start "
               "from distinct predefined poses and keep original fruit 6 out of all fitting and selection."))


def capture_depth(source, folder, job):
    from simulate import nsec
    from task_vla_rollout import WholePick

    old = WholePick.observe
    paths = {}

    def observe(pick,step,*args,**kwargs):
        answer = old(pick,step,*args,**kwargs)
        if step!=72:
            return answer
        stamp = answer[2]
        raw = pick.arm.depth
        if (raw is None or nsec(raw.header.stamp)!=stamp or raw.encoding!="32FC1" or
                (raw.height,raw.width)!=(480,640)):
            raise RuntimeError("Full depth must come from the very same calibrated wrist frame")
        dt = ">f4" if raw.is_bigendian else "<f4"
        depth = np.frombuffer(raw.data,dtype=dt).reshape(raw.height,raw.step//4)[:,:raw.width].astype(np.float32)
        path = pick.directory/f"depth_{stamp}.npz"
        if stamp in paths:
            raise RuntimeError("The same depth frame cannot witness two distinct stops")
        np.savez_compressed(path,depth_m=depth,stamp_ns=stamp)
        paths[stamp] = path
        return answer

    with patch.object(WholePick,"observe",observe):
        measured = probe.sample(source,folder,job)
    ready = measured["verified"] and len(paths)==len(probe.FRAME_ROLES)
    aligned = ([e|dict(depth=str(paths[e["wrist_ns"]])) for e in measured["frames"]] if ready else [])
    result = measured|dict(verified=ready,frames=aligned,
               inputs=measured["inputs"]|fingerprints([folder/"partial_result.json",*paths.values()]))
    save(folder/"raw_result.json",result)
    return result


def collect(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("94","1"):
        raise RuntimeError("Use domain-94 loopback software-only simulation")
    eligibility, plan = root/"raw_roster.json",root/"protocol.json"
    reg, protocol = read(eligibility),read(plan)
    if reg["schema"]!=SCHEMA or protocol["schema"]!=probe.SCHEMA:
        raise ValueError("Expected the original raw acquisition registry")
    signed = reg["inputs"]|protocol["inputs"]|fingerprints([eligibility])
    require_hashes(signed)
    outcomes = []
    with simulation_slot():
        for job in protocol["jobs"]:
            folder = root/"episodes"/job["id"]
            path = folder/"raw_result.json"
            result = read(path) if path.is_file() else capture_depth(Path(protocol["source"]),folder,job)
            if result["job"]!=job:
                raise ValueError("Do not replace any assigned acquisition")
            require_hashes(result["inputs"])
            signed |= result["inputs"] | fingerprints([path])
            outcomes.append(result|dict(split=reg["roles"][job["id"]]))
    counts = Counter(f"{r['split']}_{'verified' if r['verified'] else 'veto'}" for r in outcomes)
    save(root/"verified_raw_progress.json",dict(schema=SCHEMA,source=protocol["source"],fit=protocol["fit"],
               rows=outcomes,counts=counts,inputs=signed))
    print(json.dumps(dict(registered=len(outcomes),counts=counts)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","record"))
    for key in ("root","survey","fit"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="root")
    args = p.parse_args()
    freeze(args.survey,args.fit,args.root) if args.mode=="freeze" else collect(args.root)
