"""Test both learned adapters with unmodified current sensors in native Gazebo."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_native_scout_choice as native
from . import orchard_stationary_world_transfer as stationary
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_depth_edge_control import SUMMARY, border_support
from .orchard_wrist_consistency_fit import MODES, SCHEMA


REVISION = "measured-native-wrist-adapter-confirmation-v87"


def freeze(old,fit,root,mode):
    source,check,register,trial=(old/"protocol.json",old/"verified_fixed_world.json",
                                fit/"frozen_models.json",fit/"plan.json")
    cfg,d,trained,p = map(read,(source,check,register,trial))
    if (cfg.get("stationary_world_revision")!=stationary.REVISION or cfg.get("summary_control") or
            p["schema"]!=SCHEMA or mode not in MODES or any(r["complete"] for r in d["rows"])):
        raise ValueError("Test the new native adapter at the original ungated stationary failure")
    tree=cfg["job"]["tree"]
    if tree in {r["job"]["tree"] for r in p["cases"]}:
        raise ValueError("Do not train or select using this diagnostic tree")
    chosen=Path(trained["models"][mode])
    weights=read(chosen)
    adapter=Path(weights["path"])
    if weights["mode"]!=mode or weights["sha256"]!=file_hash(adapter):
        raise ValueError("Use the exact archived comparison weights")
    signed=cfg["inputs"] | d["inputs"] | trained["inputs"] | fingerprints([source,check,register,trial,chosen,
                                                                        adapter,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg | dict(inputs=signed,adapter=str(adapter),wrist_live_revision=REVISION,
          learned_variant=mode,baseline=str(old),scope="Same two development cases, native learned adapter only. "
          "No runtime filtering, counterfactual inputs, lowered threshold, or claim of full mobile generalization."))


def worker(root,role,out):
    cfg=read(root/"protocol.json")
    if cfg.get("wrist_live_revision")!=REVISION:
        raise ValueError("Only the registered phase adapter comparison")
    stationary.worker(root,role,out)


def audit(root):
    stationary.audit(root)
    proof=root/"verified_fixed_world.json"
    data=read(proof)
    cfg=read(root/"protocol.json")
    outputs=[]
    signed=data["inputs"] | fingerprints([root/"protocol.json",proof,Path(__file__)])
    sha=cfg["inputs"][cfg["adapter"]]
    for result in data["rows"]:
        folder=root/result["profile"]
        harvest=read(folder/"harvest.json")
        close=unique(harvest["events"],"task_policy_step",action="CLOSE",guard_state="at_stem")
        ramp=unique(harvest["events"],"native_anchor_ramp_issued")
        if harvest["vla"]["adapter_sha256"]!=sha:
            raise ValueError("Different native weights in the running Gazebo episode")
        entry={k:result[k] for k in ("profile","complete","bilateral","choice","failure")}
        entry["runtime_original_summary"] = None
        if close:
            file=folder/close["model_input"]
            with np.load(file,allow_pickle=False) as obs:
                support,edge=border_support(obs["views"][1,0])
                entry.update(runtime_original_summary=obs["state"][SUMMARY].tolist(),support=support,edge=edge,
                             accepted=close["accepted"],margin=close["margin"])
            signed |= fingerprints([file])
        entry["ramp_issued"]=ramp is not None
        outputs.append(entry)
    require_hashes(signed)
    save(root/"verified_learned_native.json",dict(inputs=signed,mode=cfg["learned_variant"],rows=outputs,
         scope="Gazebo stationary same-tree diagnostic with current images, physically verified native actions."))
    print(json.dumps(outputs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","worker","audit"))
    for k in ("root","old","fit","output"):
        parser.add_argument("--"+k,type=lambda x:Path(x).resolve(),required=k=="root")
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--role",choices=native.SIDES)
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.fit,a.root,a.mode)
    elif a.command=="batch":
        with patch.object(native,"__spec__",__spec__):
            native.batch(a.root)
    elif a.command=="worker":
        worker(a.root,a.role,a.output)
    else:
        audit(a.root)
