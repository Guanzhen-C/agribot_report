"""Separate comparison-only VLA queries from the closed-loop depth verification clock."""

import argparse
import base64
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import time

import numpy as np

from . import orchard_guarded_anchor_schedule as anchors, orchard_guarded_mobile as study
from . import orchard_guarded_validation_scene as scene, orchard_single_terminal_path as single
from . import orchard_terrain_spawn_diagnostic as terrain
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_oblique_mobile import METHOD, out_path
from .stem_match_plan import pose_gap


SCHEMA = "pregrasp_deferred_observational_inference_v56"
ROLES = ("synchronous_reference","deferred_depth")


@contextmanager
def install():
    # Only the phase-specific, comparison-only request is deferred. The original
    # trigger and actual terminal action still call their live VLA.
    from task_vla_wire import encode_feedback
    from .contact_trial import socket

    original = study.phase

    def capture(*args,**kwargs):
        class DepthDuringMotion(original(*args,**kwargs)):
            def retry_view(self,step,tag,sample,goal):
                arm = self.arm
                images,state,wrist,overview = sample[:4]
                f = self.frame((step,tag,wrist,overview))
                clock = self.retry_clock(wrist)
                body = pose_gap(f["base"],self.retry_base)
                p,q = pose_gap(f["tcp"],goal)
                measured = arm.wait_observation()
                if (p>.0015 or q>.012 or body[0]>.004 or body[1]>.015 or
                        pose_gap(self.current(),f["tcp"])[0]>.0015 or
                        math.dist(socket(measured,self.model),self.retry_socket)>.001):
                    raise RuntimeError("The new frame does not match the checked view and target")
                self.retry_tick()
                images,state = encode_feedback(state,images,self.feedback,arm.policy.metadata["view_schema"])
                path = self.directory/f"step_{step:02d}{tag}_deferred_vla.npz"
                np.savez(path,views=images,state=state,instruction=self.instruction)
                evidence = dict(step=step,wrist_ns=wrist,overview_ns=overview,tcp=f["tcp"],base=f["base"],
                                raw=f["path"],encoded=str(path),clock=clock,live_vla_query=False,
                                runtime_scope="depth only; save exact VLA inputs for offline diagnostic")
                arm.event("phase_gate_side_input_deferred",**evidence)
                self.retry_tick()
                return None,None,evidence

        return DepthDuringMotion

    study.phase = capture
    try:
        yield
    finally:
        study.phase = original


def freeze(prior,out):
    root,verified,ready = prior/"protocol.json",prior/"audited/verified.json",prior/"audited/spawn_verified.json"
    p,q,s = map(read,(root,verified,ready))
    j, = [r for r in p["jobs"] if r["id"]=="plus_learned"]
    v, = [r for r in q["rows"] if r["job"]["id"]==j["id"]]
    if (p["terrain_spawn_schema"]!=terrain.SCHEMA or not v["stages"]["target"] or
            v["error"]!="The pregrasp observation budget has expired"):
        raise ValueError("The registered target must have an actual timed-out side view after driving")
    trace = out_path(j)/"harvest.json"
    plus = read(trace)["events"]
    if len([e for e in plus if e["event"]=="phase_gate_vote"])!=2:
        raise ValueError("Require two visible comparison-only queries in the original slow case")
    left = Path(j["branch"])
    key = Path(f"tree_{j['tree']:03d}")/METHOD
    raw = left/"comparison.json",left/key/"cohort.json",left/key/"trial.json"
    signed = (p["inputs"]|q["inputs"]|s["inputs"]|fingerprints([root,verified,ready,trace,Path(__file__),
              Path(terrain.__file__),Path(single.__file__),Path(anchors.__file__),*raw]))
    require_hashes(signed)
    c0,h0,t0 = map(read,raw)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    # This is one post-diagnostic pair. Both use the same newly allowed sole-path
    # continuation and the same independent final contact gate if reached.
    for role in ROLES[::-1]:
        branch = out/role/left.name
        (branch/key).mkdir(parents=True)
        c,h,t = branch/"comparison.json",branch/key/"cohort.json",branch/key/"trial.json"
        save(c,c0|dict(inputs=signed,deferred_view_schema=SCHEMA,observation_arm=role))
        save(h,h0)
        save(t,t0|dict(inputs=t0["inputs"]|fingerprints([c,h])))
        jobs.append(j|dict(id=role,arm="sole_path",observation_arm=role,branch=str(branch),inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",p|dict(inputs=signed,jobs=jobs,deferred_view_schema=SCHEMA,
         scope="Same new-to-V51 central-leader tree/post-diagnostic pair. Only comparison-side VLA queries deferred; "
               "original trigger, depth checks, required frame timing, terminal decision and physical end unchanged."))


def run(root,ident):
    q = read(root/"protocol.json")
    j, = [x for x in q["jobs"] if x["id"]==ident]
    if q["deferred_view_schema"]!=SCHEMA or j["observation_arm"] not in ROLES:
        raise ValueError("Unknown deferred treatment")
    with ExitStack() as stack:
        for module in (scene.private_validation,terrain.install,anchors.install,single.install):
            stack.enter_context(module())
        if j["observation_arm"]=="deferred_depth":
            stack.enter_context(install())
        study.run(root,ident)


def audit(root,out):
    from vla_wire import connect_vla

    terrain.audit(root,out)
    cfg = read(root/"protocol.json")
    signed = read(out/"verified.json")["inputs"]|fingerprints([root/"protocol.json",out/"spawn_verified.json"])
    rows = []
    with ExitStack() as stack:
        model = None
        for j in cfg["jobs"]:
            run = out_path(j)
            source = run/"harvest.json"
            if not source.is_file():
                rows.append(dict(id=j["id"],raw_pairs=0,prelaunch=True))
                continue
            trace = read(source)["events"]
            phases = [r for r in trace if r["event"] in ("phase_gate_side_input_deferred","phase_gate_vote")]
            inputs = []
            start = unique(trace,"guarded_handoff_trigger")
            permit = unique(trace,"guarded_handoff_permit")
            for e in phases:
                deferred = e["event"]=="phase_gate_side_input_deferred"
                if deferred!=(j["observation_arm"]=="deferred_depth") or (deferred and e["live_vla_query"]):
                    raise ValueError("Live and counterfactual VLA authority cannot be mixed")
                observation = unique(trace,"native_optical_joint_sync",frame=e["raw"],accepted=True)
                if not observation or observation["depth_stamp_ns"]!=e["wrist_ns"]:
                    raise ValueError("The diagnostic input lacks its original camera/joint time")
                sig = {e["raw"]:observation["sha256"]}
                require_hashes(sig)
                path = Path(e["encoded"])
                if not path.is_relative_to(run/"whole_task"):
                    raise ValueError("Unexpected saved VLA input path")
                signed |= sig|fingerprints([path])
                row = dict(raw=e["raw"],encoded=str(path),wrist_ns=e["wrist_ns"],native=not deferred)
                if deferred:
                    if model is None:
                        model = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"offline_vla.log",whole_task=True))
                        if model.metadata["adapter_sha256"]!=signed[cfg["adapter"]]:
                            raise ValueError("The offline observer replay must use the same VLA")
                    with np.load(path,allow_pickle=False) as f:
                        msg = dict(views=base64.b64encode(f["views"].tobytes()).decode("ascii"),
                                   state=f["state"].tolist(),instruction=str(f["instruction"].item()))
                    since = time.monotonic()
                    row["offline"] = model.request(msg)
                    row["elapsed_wall_s"] = time.monotonic()-since
                else:
                    row["live_action"] = e["action"]
                    row["margin"] = e["margin"]
                inputs.append(row)
            rows.append(dict(id=j["id"],raw_pairs=len(inputs),views=inputs,
                             time_to_permit_s=(permit["effective_ns"]-start["initial_ns"])*1e-9 if start and permit else None,
                             stopped=(unique(trace,"failed") or {}).get("error")))
    require_hashes(signed)
    save(out/"deferred_verified.json",dict(inputs=signed,rows=rows,schema=SCHEMA,
          scope="All replayed side votes are strictly offline comparisons, never contact or motion authority."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","prior","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.prior,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        run(a.root,a.job)
    else:
        audit(a.root,a.output)
