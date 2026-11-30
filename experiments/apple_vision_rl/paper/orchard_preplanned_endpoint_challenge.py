"""Test switch recovery by ending the actual switched motion 3.2 mm short."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import orchard_endpoint_challenge as challenge
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "native-preplanned-endpoint-challenge-v2"


def preplanned_backoff(base):
    from scipy.spatial.transform import Rotation

    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import plan_duration
    from .orchard_endpoint_repair import REPAIR_M, FINAL_RAD, within
    from .stem_match_plan import pose_gap

    class Backoff(base):
        def sniff(self):
            checks = self.paper_chain.checks
            original = checks.check
            arm = self.arm

            def offset_switch(*angle):
                proof = original(*angle)
                if proof["labels"] != [1]*4 or checks.last_staging is None:
                    return proof
                trajectory, target, direction, quat = checks.last_staging
                exact = finish_state(trajectory,checks.start)
                offset = np.asarray(target)-challenge.BACKOFF_M*np.asarray(direction)
                goal = arm.ik(offset,quat,exact)
                path = arm.plan(checks.start,goal)
                end = finish_state(path,checks.start)
                reached,rotation = checks.fk(end)
                axial = Rotation.from_quat(quat).inv().apply(reached-np.asarray(target))
                err = pose_gap([*reached,*rotation.as_quat()],[*target,*quat])
                if (not checks.valid(end).valid or not within(err,REPAIR_M,FINAL_RAD) or
                        abs(axial[2]+challenge.BACKOFF_M)>.0006 or np.linalg.norm(axial[:2])>.0006):
                    raise RuntimeError("Planned perturbation is not a certified bounded axial offset")
                arm.event("orchard_preplanned_backoff",requested_m=challenge.BACKOFF_M,
                          predicted_axial_m=axial.tolist(),expected_tcp=[*target,*quat],
                          predicted_tcp=[*reached,*rotation.as_quat()],
                          nominal_s=plan_duration(trajectory),perturbed_s=plan_duration(path))
                checks.last_staging = (path,target,direction,quat)
                return proof

            checks.check = offset_switch
            try:
                return super().sniff()
            finally:
                checks.check = original

    return Backoff


def freeze(source,root):
    challenge.freeze(source,root)
    p = root/"comparison.json"
    cfg = read(p)
    r, = cfg["rows"]
    case = root/f"tree_{r['tree']:03d}/learned/trial.json"
    spec = root/"preplanned.json"
    save(spec,dict(schema=SCHEMA,backoff_m=challenge.BACKOFF_M,inputs=fingerprints([Path(__file__),p,case]),
                   scope="Isolated motor displacement diagnostic; no candidate tolerance or freshness change"))


def run(root,output):
    cfg = read(root/"preplanned.json")
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA or cfg["backoff_m"]!=challenge.BACKOFF_M:
        raise ValueError("Unknown challenge")
    original = challenge.challenge
    try:
        challenge.challenge = preplanned_backoff
        challenge.trial(root,output)
    finally:
        challenge.challenge = original


def batch(root):
    cfg = read(root/"preplanned.json")
    require_hashes(cfg["inputs"])
    row, = read(root/"comparison.json")["rows"]
    slug = f"tree_{row['tree']:03d}"
    folder = root/slug/"learned/runs"
    folder.mkdir()
    out = folder/f"{slug}_{challenge.WRIST_MODE}"
    av = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(out)]
    with out.with_suffix(".log").open("x",buffering=1) as fp:
        code = subprocess.run(av,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
    save(out.with_suffix(".exit.json"),dict(argv=av,tree=row["tree"],mode=challenge.WRIST_MODE,code=code))
    print(json.dumps(dict(tree=row["tree"],code=code)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for name in ("root","source","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    a = p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply the signed control source or the isolated output")


if __name__=="__main__":
    main()
