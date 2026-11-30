"""Check the frozen standard-imitation arms against the original apple-6 veto."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import native_orchard_pregrasp_control as control, native_orchard_transfer as native
from . import original_orchard_bulk_fit as bulk
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def replay(training, reference, out):
    p = bulk.plan(training)
    fit = training/"verified_standard_bulk.json"
    physical = reference/"verified_pregrasp_control.json"
    study, proof = read(fit), read(physical)
    if (study["schema"]!=bulk.SCHEMA or proof["schema"]!=control.SCHEMA or
            proof["target"]!=p["held_out"] or not proof["control_physically_completed"]):
        raise ValueError("Require frozen fit and independent physical confirmation in the original scene")
    inputs = study["inputs"]|proof["inputs"]
    require_hashes(inputs)
    prior = Path(read(reference/"protocol.json")["reference"])
    trial = prior/"mobile/episode/trial"
    log = trial/"harvest.json"
    early = native.event(read(log)["events"],"task_policy_step",step=2,guard_state="pregrasp",action="CLOSE")
    observation = trial/early["model_input"]
    demo = reference/"parked/whole_task/demonstration.npz"
    out.mkdir(parents=True,exist_ok=False)
    variants = {}
    for role,filename in study["variants"].items():
        adapter = Path(filename)
        if str(adapter) not in inputs:
            raise ValueError("Replay accepts only pre-registered frozen weights")
        folder = out/role
        folder.mkdir()
        old,teacher = control.score(adapter,demo,observation,folder)
        variants[role] = dict(early=old,teacher=teacher,
              exact_early_pass=old["action"]=="ADVANCE" and old["margin"]>=.12,
              teacher_correct=sum(r["action"]==r["executed_teacher"] and r["margin"]>=.12 for r in teacher))
    frozen = variants["frozen"]["early"]
    if not np.allclose(frozen["scores"],early["scores"],atol=.002,rtol=0):
        raise ValueError("The frozen baseline does not reproduce the previously observed veto")
    candidate = study["diagnostic_adapter"]
    expanded = variants["expanded_native"]
    ready = (candidate==study["variants"]["expanded_native"] and expanded["exact_early_pass"] and
             expanded["teacher_correct"]==len(expanded["teacher"]))
    save(out/"verified_bulk_replay.json",dict(schema=bulk.SCHEMA,target=p["held_out"],frozen_candidate=candidate,
         results=variants,ready_for_full_route=ready,assay=read(prior/"protocol.json")["assay"],
         inputs=inputs|fingerprints([fit,physical,log,observation,demo,Path(__file__)]),
         scope="Offline actions only. The separately recorded teacher completed the physical pick; no tested "
               "checkpoint receives credit for that pick."))
    print(json.dumps(dict(ready_for_full_route=ready,results={role:{"early":r["early"]["action"],
          "margin":r["early"]["margin"],"teacher_correct":r["teacher_correct"],"teacher_total":len(r["teacher"])}
          for role,r in variants.items()})),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("training","reference","output"):
        parser.add_argument("--"+flag,type=lambda s:Path(s).resolve(),required=True)
    args = parser.parse_args()
    replay(args.training,args.reference,args.output)
