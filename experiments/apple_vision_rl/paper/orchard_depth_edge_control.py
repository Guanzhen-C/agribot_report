"""Compare a current-frame depth-summary reliability control in private Gazebo."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from task_vla_wire import RESEARCH_SCHEMA
from . import orchard_native_scout_choice as native
from . import orchard_stationary_world_transfer as stationary
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


REVISION = "reject-border-only-depth-summary-v87"
SUMMARY = slice(26,28)
BORDER = 8


def border_support(depth):
    _, cols = np.nonzero(depth)
    if not len(cols):
        return None,False
    width = depth.shape[1]
    lo,hi = int(cols.min()),int(cols.max())
    return [lo,hi,int(len(cols))],hi < BORDER or lo >= width-BORDER


def gate(images,state):
    support,edge = border_support(images[1,0])
    before = state[SUMMARY].tolist()
    if edge and before[1]>0.:
        state = state.copy()
        state[SUMMARY] = 0.
    return state,dict(columns=support,edge_only=edge,summary_before=before,
                      summary_after=state[SUMMARY].tolist())


def digest(images,state):
    recorder = hashlib.sha256(images.tobytes())
    recorder.update(state.tobytes())
    return recorder.hexdigest()


def wrap(old,out):
    def encode(raw,images,feedback,schema,**options):
        x,s = old(raw,images,feedback,schema,**options)
        if schema!=RESEARCH_SCHEMA:
            raise ValueError("This independent research control requires the frozen relative-feedback schema")
        s,proof = gate(x,s)
        with (out/"edge_summary.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(proof | dict(encoded_sha256=digest(x,s)))+"\n")
        return x,s

    return encode


def freeze(old,channels,root):
    protocol, diagnostic = old/"protocol.json",old/"verified_fixed_world.json"
    cfg, previous, parts = map(read,(protocol,diagnostic,channels))
    if cfg.get("stationary_world_revision")!=stationary.REVISION or cfg.get("summary_control"):
        raise ValueError("Need the paired V86 stationary contrast")
    if any(r["complete"] or not r["choice"] or "CLOSE" not in r["failure"] for r in previous["rows"]):
        raise ValueError("Qualify two existing terminal-stage vetoes")
    if (set(cfg["roles"])!={r["profile"] for r in parts["rows"]} or
            not all(r["restore_individual"]["depth_summary"]>=.12 and
                    r["old_summary"]==[0.,0.] for r in parts["rows"])):
        raise ValueError("Register only the measured candidate nuisance feature")
    signed = cfg["inputs"] | previous["inputs"] | parts["inputs"] | fingerprints(
        [protocol,diagnostic,channels,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg | dict(inputs=signed,summary_control=REVISION,
          original_without_control=str(old),border_px=BORDER,
          scope="Diagnostic on the previously observed stationary pose. Original images, weights and action checks."))


def worker(root,role,out):
    import task_vla_rollout as task

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("summary_control")!=REVISION or cfg["border_px"]!=BORDER:
        raise ValueError("Expected the registered local edge case")
    with patch.object(task,"encode_feedback",wrap(task.encode_feedback,out)):
        stationary.worker(root,role,out)


def audit(root):
    stationary.audit(root)
    k = root/"verified_fixed_world.json"
    evidence = read(k)
    cfg = read(root/"protocol.json")
    signed = evidence["inputs"] | fingerprints([k,Path(__file__)])
    prior = Path(cfg["original_without_control"])
    rows = []
    for row in evidence["rows"]:
        role = row["profile"]
        out = root/role
        ledger = out/"harvest.json"
        log = out/"edge_summary.jsonl"
        events = read(ledger)["events"]
        close = unique(events,"task_policy_step",action="CLOSE",guard_state="at_stem")
        result = dict(profile=role,complete=row["complete"],choice=row["choice"],error=row["failure"])
        if close is not None:
            file = out/close["model_input"]
            with np.load(file,allow_pickle=False) as a:
                x,s = a["views"],a["state"]
            target = digest(x,s)
            with log.open() as f:
                items = [v for l in f if (v:=json.loads(l))["encoded_sha256"]==target]
            if not items or any(v!=items[0] for v in items):
                raise ValueError("No unambiguous current-frame summary evidence for the native vote")
            rule = items[0]
            support,edge = border_support(x[1,0])
            if (rule["columns"]!=support or rule["edge_only"]!=edge or rule["summary_after"]!=s[SUMMARY].tolist() or
                    edge and s[SUMMARY].tolist()!=[0.,0.]):
                raise ValueError("Native input did not match the declared current-frame reliability test")
            old = unique(read(prior/role/"harvest.json")["events"],"task_policy_step",action="CLOSE",guard_state="at_stem")
            result.update(original_margin=old["margin"],new_margin=close["margin"],accepted=close["accepted"],
                          summary=rule,model_input=str(file))
            signed |= fingerprints([file,log])
        rows.append(result)
    require_hashes(signed)
    save(root/"verified_edge_control.json",dict(inputs=signed,rows=rows,
         scope="Gazebo development control on prior observed poses, not a trained or blinded result."))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","worker","audit"))
    for key in ("root","old","channels","output"):
        parser.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=key=="root")
    parser.add_argument("--role",choices=native.SIDES)
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.channels,a.root)
    elif a.command=="batch":
        with patch.object(native,"__spec__",__spec__):
            native.batch(a.root)
    elif a.command=="worker":
        worker(a.root,a.role,a.output)
    else:
        audit(a.root)
