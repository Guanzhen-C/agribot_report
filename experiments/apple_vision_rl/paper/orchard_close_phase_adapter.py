"""Preserve post-contact behavior while testing a new closed-loop close expert."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import orchard_depth_edge_control as edge
from . import orchard_native_scout_choice as native
from . import orchard_stationary_world_transfer as stationary
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


REVISION = "physically-gated-close-only-adaptation-v87"


def freeze(old,learned,baseline,root):
    paths = [old/"protocol.json", learned/"protocol.json",learned/"verified_learned_native.json",
             baseline/"verified_edge_control.json"]
    cfg,changed,treated,rule = map(read,paths)
    if (cfg.get("summary_control") or cfg.get("wrist_live_revision") or changed.get("learned_variant")!="paired_flow" or
            not all(r["accepted"] and r["edge"] and all(r["bilateral"]) and "DETACH" in r["failure"]
                    for r in treated["rows"]) or not all(r["complete"] for r in rule["rows"])):
        raise ValueError("Register only after both native close milestones and the independent transfer control")
    signed = cfg["inputs"] | changed["inputs"] | treated["inputs"] | rule["inputs"] | fingerprints([*paths,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    new = dict(close_phase_revision=REVISION,close_adapter=changed["adapter"],inputs=signed,
               scope="Fixed routing: adapted model only for the original at_stem state. Original edge-aware VLA "
                     "for every other phase. No threshold, action-law or mechanical check changes.")
    save(root/"protocol.json",cfg | new)


def connect_two(old,path,bank):
    @contextmanager
    def connect(adapter,log,**kwargs):
        with old(adapter,log,**kwargs) as normal, old(path,log.with_name("close_adapter.log"),**kwargs) as close:
            if (normal.metadata["view_schema"]!=close.metadata["view_schema"] or
                    normal.metadata["min_margin"]!=.12 or close.metadata["min_margin"]!=.12):
                raise RuntimeError("Both native model workers must share the original action and margin contract")
            bank["normal"],bank["close"]=normal,close
            yield normal
    return connect


def actor_factory(old, bank, out):
    def factory(*args):
        build=old(*args)

        def actor(*args):
            from task_vla_wire import RESEARCH_SCHEMA
            import task_vla_rollout as task

            parent=build(*args)

            class RoutedClose(parent):
                def request_action(self,step,images,state,suffix=""):
                    arm=self.arm
                    use_close = self.phase=="at_stem"
                    phase=self.phase
                    active=bank["close" if use_close else "normal"]
                    previous=arm.policy
                    original=task.encode_feedback

                    def encode(raw,x,feedback,schema,**options):
                        xx,k=original(raw,x,feedback,schema,**options)
                        if schema!=RESEARCH_SCHEMA:
                            raise RuntimeError("A native policy has an incompatible observed state schema")
                        result, witness = edge.gate(xx,k) if not use_close else (
                            k,dict(summary_before=k[edge.SUMMARY].tolist(),summary_after=k[edge.SUMMARY].tolist()))
                        with (out/"phase_encoder.jsonl").open("a",encoding="utf-8") as f:
                            f.write(json.dumps(witness | dict(step=step,phase=phase,adapter=active.metadata["adapter_sha256"],
                                                   encoded_sha256=edge.digest(xx,result)))+"\n")
                        return xx,result

                    arm.policy=active
                    try:
                        with patch.object(task,"encode_feedback",encode):
                            action,evidence=super().request_action(step,images,state,suffix)
                        return action,evidence | dict(active_adapter_sha256=active.metadata["adapter_sha256"],
                                                       active_adapter_role="close_only" if use_close else "original")
                    finally:
                        arm.policy=previous

            return RoutedClose
        return actor
    return factory


def worker(root,role,out):
    import vla_wire

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("close_phase_revision")!=REVISION:
        raise ValueError("Use the signed stage routing only in the private simulator")
    bank={}
    with (patch.object(vla_wire,"connect_vla",connect_two(vla_wire.connect_vla,Path(cfg["close_adapter"]),bank)),
          patch.object(stationary.fixed,"actor_factory",actor_factory(stationary.fixed.actor_factory,bank,out))):
        stationary.worker(root,role,out)


def audit(root):
    stationary.audit(root)
    result=root/"verified_fixed_world.json"
    cfg,data=read(root/"protocol.json"),read(result)
    signed=data["inputs"] | fingerprints([result,root/"protocol.json",Path(__file__)])
    checked=[]
    for r in data["rows"]:
        re=r["profile"]
        out=root/re
        ledger=read(out/"harvest.json")["events"]
        phases=[]
        trace=out/"phase_encoder.jsonl"
        entries=[] if not trace.is_file() else [json.loads(x) for x in trace.read_text().splitlines()]
        if trace.is_file():
            signed |= fingerprints([trace])
        for event in ledger:
            if event["event"]!="task_policy_step":
                continue
            phase=event["guard_state"]
            key = "close_adapter" if phase=="at_stem" else "adapter"
            if event["active_adapter_sha256"]!=cfg["inputs"][cfg[key]]:
                raise ValueError("A native phase used the wrong learned or original model")
            file=out/event["model_input"]
            with np.load(file,allow_pickle=False) as inp:
                coded=edge.digest(inp["views"],inp["state"])
                summary=inp["state"][edge.SUMMARY].tolist()
            support=[x for x in entries if x["encoded_sha256"]==coded and x["step"]==event["step"] and x["phase"]==phase
                     and x["adapter"]==event["active_adapter_sha256"] and x["summary_after"]==summary]
            if not support or phase=="at_stem" and any(x["summary_before"]!=summary for x in support):
                raise ValueError("A logged live decision lacks the original phase encoder witness")
            phases.append(dict(phase=phase,action=event["action"],margin=event["margin"],accepted=event["accepted"],
                               adapter=event["active_adapter_role"],summary=summary))
            signed |= fingerprints([file])
        if r["complete"] and not all(unique([x | dict(event="phase") for x in phases],
                  "phase",action=action,accepted=True) for action in ("CLOSE","DETACH","RELEASE","STOW","FINISH")):
            raise ValueError("Incomplete native phase execution evidence")
        checked.append(dict(profile=re,complete=r["complete"],contact=r["bilateral"],failure=r["failure"],phases=phases))
    save(root/"verified_phase_adapter.json",dict(inputs=signed,rows=checked,
         scope="Stationary paired diagnostic only; no autonomous departure or independent cohort result."))
    print(json.dumps(checked),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","worker","audit"))
    for name in ("old","learned","baseline","root","output"):
        parser.add_argument("--"+name,type=lambda v:Path(v).resolve(),required=name=="root")
    parser.add_argument("--role",choices=native.SIDES)
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.old,a.learned,a.baseline,a.root)
    elif a.command=="worker":
        worker(a.root,a.role,a.output)
    elif a.command=="batch":
        with patch.object(native,"__spec__",__spec__):
            native.batch(a.root)
    else:
        audit(a.root)
