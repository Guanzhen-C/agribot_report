"""Replay frozen phase checkpoints on original apple 6, then permit a guarded retest."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import native_orchard_assay_transfer as drive, native_orchard_identity_transfer as identity
from . import native_orchard_phase_capture as capture, native_orchard_phase_fit as fit
from . import native_orchard_pregrasp_control as control, native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-target6-frozen-phase-retest-v164"
LEGACY_MARGIN = .12


def shadow(train, reference, out):
    selected = train/"verified_phase_fit.json"
    physical = reference/"verified_pregrasp_control.json"
    weights, original = read(selected),read(physical)
    if (weights["schema"] != fit.SCHEMA or original["schema"] != control.SCHEMA or
            not original["control_physically_completed"] or original["target"] in capture.FRUITS):
        raise ValueError("Require previously frozen training roles and separate original apple-6 evidence")
    cfg = fit.plan(train)
    labels = [r["fruit"] for r in cfg["legacy"]["train"]+cfg["legacy"]["holdout"]+cfg["learn"]+
              [r for r in cfg["validation"] if "fruit" in r]]
    if set(labels) != set(capture.FRUITS):
        raise ValueError("Held-out fruit-6 images may not supply fitting or model selection labels")
    require_hashes(weights["inputs"] | original["inputs"])
    spec = read(reference/"protocol.json")
    past = Path(spec["reference"])
    route = past/"mobile/episode/trial"
    early = native.event(read(route/"harvest.json")["events"],"task_policy_step",step=2,action="CLOSE")
    input_path = route/early["model_input"]
    demo = reference/"parked/whole_task/demonstration.npz"
    source = past/"protocol.json"
    approved = Path(read(source)["assay"])
    replay, calls = {},[]
    out.mkdir(parents=True,exist_ok=False)
    for role,path in weights["variants"].items():
        folder = out/role
        folder.mkdir(exist_ok=False)
        advance, teacher = control.score(Path(path),demo,input_path,folder)
        how = dict(advance=advance,observations=teacher,
                   exact_early_pass=advance["action"]=="ADVANCE" and advance["margin"]>=LEGACY_MARGIN,
                   all_teacher_pass=all(r["action"]==r["executed_teacher"] and r["margin"]>=LEGACY_MARGIN for r in teacher))
        replay[role] = how
        calls.append(dict(role=role,exact_early=(advance["action"],advance["margin"]),all_teacher=how["all_teacher_pass"]))
    if (replay["frozen"]["advance"]["action"] != "CLOSE" or
            not np.allclose(replay["frozen"]["advance"]["scores"],early["scores"],atol=.002,rtol=0)):
        raise ValueError("The same frozen original checkpoint must reproduce the observed veto")
    chosen = weights["selected"]
    ready = bool(chosen is not None and replay[chosen]["exact_early_pass"] and replay[chosen]["all_teacher_pass"])
    signed = weights["inputs"] | original["inputs"] | fingerprints([selected,physical,source,input_path,demo,Path(__file__)])
    save(out/"verified_frozen_replay.json",dict(schema=SCHEMA,inputs=signed,selection_before_replay=chosen,
         causal_poses=original["measured"],assay=str(approved),replay=replay,
         adapter=str(weights["variants"][chosen]) if ready else None,ready_for_full_route=ready,
         scope="Previously diagnosed fruit 6: diagnostic screening only, not selection, learning, or successful execution."))
    print(json.dumps(dict(chosen_before_apple6=chosen,ready_for_full_route=ready,results=calls)),flush=True)


def mobile(root, out):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("94","1"):
        raise RuntimeError("The original full simulation accepts only loopback domain 94")
    receipt = root/"verified_frozen_replay.json"
    verdict = read(receipt)
    if verdict["schema"] != SCHEMA or not verdict["ready_for_full_route"]:
        raise RuntimeError("No model qualified independently for a live original orchard run")
    require_hashes(verdict["inputs"])
    spec, row, _, locked = drive.validate(Path(verdict["assay"]))
    survey = Path(spec["survey"])
    adapter = Path(verdict["adapter"])
    out.mkdir(parents=True,exist_ok=False)
    authority = out/"protocol.json"
    save(authority,dict(schema=SCHEMA,role=verdict["selection_before_replay"],case=row["case"],adapter=str(adapter),
                       inputs=locked | verdict["inputs"] | fingerprints([receipt,adapter,Path(__file__)])))

    def use_selected(path):
        data = read(path)
        return data | dict(adapter=str(adapter)) if path==survey/"protocol.json" else data

    route = out/"route"
    with patch.object(identity,"read",use_selected):
        try:
            identity.run(survey,route,row["rank"])
        except Exception:
            if not (route/"failure.json").is_file():
                raise
    trial = route/"episode/trial"
    signed = read(route/"protocol.json")
    execution = read(trial/"mission.json")
    final = route/"verified_heldout_fruit.json"
    if (signed["case"]!=row["case"] or signed["adapter"]!=str(adapter) or
            execution["vla"]["adapter_sha256"]!=fingerprints([adapter])[str(adapter)]):
        raise ValueError("The original task did not actually run the independently selected adapter at the qualified park")
    artifacts = [p for p in (final,trial/"mission.json",trial/"harvest.json",trial/"nav_truth.jsonl",
                             route/"failure.json",route/"protocol.json") if p.is_file()]
    evidence = read(final) if final.is_file() else None
    save(out/"verified_phase_transfer.json",dict(schema=SCHEMA,passed=bool(evidence and evidence["passed"]),
         target=row["case"]["target"],status=execution["status"],failure=execution.get("error"),
         result=evidence and str(final),inputs=fingerprints([authority,*artifacts]),
         scope="One prospective original-scene run on the previously diagnosed but unfitted original fruit. "
               "Needed to verify physical efficacy; not a broader generalization claim."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("shadow","mobile"))
    for key in ("train","reference","output","replay"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    a = parser.parse_args()
    shadow(a.train,a.reference,a.output) if a.mode=="shadow" else mobile(a.replay,a.output)
