"""Re-record genuine visited states when the direct grasp rehearsal cannot start."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import collect_visited_full_harvest as visited
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


REFUSAL="No physically checkable grasp angle reaches the original tray without an uncontrolled wrist turn"


def register(a):
    before=a.prior/"protocol.json"
    old=read(before)
    if old.get("full_visited_schema")!=visited.SCHEMA:
        raise ValueError("Only an original visited-state collection can provide reshoots")
    pins=old["inputs"]|fingerprints([before,a.prior/"summary.json",Path(__file__)])
    attempts=[]
    for case in old["tasks"]:
        key=case["key"]
        result=a.prior/"results"/f"{key}.json"
        log=result.with_suffix(".log")
        stage=a.prior/"trials"/key/"visited_stage.json"
        status=read(result)
        if status["proof"] or status["returncode"]!=1 or not stage.is_file() or REFUSAL not in log.read_text():
            continue
        evidence=read(stage)
        if evidence["source"]!=case["from_archive"]:
            raise ValueError("The rejected and requested stages are not the same physical posture")
        pins|=evidence["inputs"]|fingerprints([stage,result,log])
        attempts.append(case)
    if not attempts:
        raise ValueError("No direct-path refusal with physical off-target staging is available")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",old|dict(tasks=attempts,inputs=pins,offline_retract_only=True,
        scope="Record a stock MoveIt-checked recovery to the original safe posture, then actual fruit custody. "
              "No synthetic RGB, actions or fruit poses enter the runtime VLA."))
    print(json.dumps(dict(reshoots=[r["key"] for r in attempts])),flush=True)


def worker(a):
    stock=visited.rehearsed.trial.select

    def from_safe(arm,fruit,angles,depth):
        if not arm.parking_engaged or arm.report.get("physical_can") is not False:
            raise RuntimeError("Retraction is limited to the private offline recorder")
        initial=visited.recover.joints(arm)
        safe=visited.stock.STOW[:6].copy()
        if np.max(np.abs(initial[:6]-safe))<.22:
            raise RuntimeError("Refuse to pass an ordinary stow launch off as a recovery")
        arm.environment(arm.wait_observation())
        arm.event("offline_visited_retract_started",joints=initial.tolist())
        goal=arm.state([*safe,*initial[-2:]])
        arm.execute(arm.plan(arm.state(),goal))
        visited.recover.checked_jaw(arm,.0089)
        actual=visited.recover.joints(arm)
        if np.max(np.abs(actual[:6]-safe))>.024:
            raise RuntimeError("The observed recovery did not return to the genuine safe pose")
        arm.event("offline_visited_retract_verified",joints=actual.tolist())
        return stock(arm,fruit,angles,depth)

    with patch.object(visited.rehearsed.trial,"select",from_safe):
        visited.worker(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    for name in ("prior","root"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    p.add_argument("--key")
    a=p.parse_args()
    if a.mode=="campaign":
        with patch.object(visited,"__spec__",__spec__):
            visited.campaign(a)
    else:
        (register if a.mode=="register" else worker)(a)
