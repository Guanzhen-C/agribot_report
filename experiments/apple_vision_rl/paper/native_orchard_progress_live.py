"""Run the verified history VLA on the original route, with unchanged action guards."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from task_vla_wire import STATE_DIMS
from . import native_orchard_assay_transfer as selected_stop, native_orchard_identity_transfer as instance
from . import native_orchard_progress as features, native_orchard_progress_fit as training
from . import native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-measured-history-mobile-v170"
CONTEXT = "_original_orchard_measured_history"
OBSERVATION = "_original_orchard_measured_observation"


@contextmanager
def connect(adapter, log, *, whole_task=False):
    from vla_wire import SmolVLAClient

    if not whole_task:
        raise ValueError("The history checkpoint is only for the original whole-pick task")
    repo = native.REPO
    deps = os.environ.get("APPLE_RL_VLA_DEPS",str(repo/".local/apple_vision_rl/vla/deps"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((deps,str(repo),str(repo/"experiments/apple_vision_rl"))),
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    with log.open("w") as errors:
        worker = subprocess.Popen([os.environ.get("APPLE_RL_VLA_PYTHON","python3.12"),"-m",__spec__.name,
                                   "serve","--adapter",str(adapter)],env=env,stderr=errors,stdout=subprocess.PIPE,
                                  stdin=subprocess.PIPE,text=True)
        try:
            client = SmolVLAClient(worker)
            if client.metadata["view_schema"] != features.SCHEMA or client.metadata["min_margin"] != .12:
                raise ValueError("Model did not preserve the declared action and confidence contracts")
            client.metadata.update(adapter=str(adapter),adapter_sha256=fingerprints([adapter])[str(adapter.resolve())])
            yield client
        finally:
            try:
                worker.stdin.close()
                worker.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                worker.terminate()
                try:
                    worker.wait(timeout=3.)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
            finally:
                worker.stdout.close()


def raw_depth(pick,wrist):
    from simulate import nsec

    msg = pick.arm.depth
    if msg is None or nsec(msg.header.stamp)!=wrist or msg.encoding!="32FC1":
        raise ValueError("Raw depth must be the very same freshly sampled wrist frame")
    dtype = ">f4" if msg.is_bigendian else "<f4"
    return np.frombuffer(msg.data,dtype=dtype).reshape(msg.height,msg.step//4)[:,:msg.width].astype(np.float32)


@contextmanager
def sensed_history(urdf):
    import full_local as engine
    import task_vla_rollout as rollout

    actor = rollout.WholePick
    exec_, read_ = actor.execute,actor.observe
    encode_ = rollout.encode_feedback

    def executed(pick,action):
        result = exec_(pick,action)
        if action.name=="PREGRASP":
            setattr(pick,CONTEXT,dict(history=features.History(urdf),base=None,wrist=None,
                    after_motion_ns=pick.arm.get_clock().now().nanoseconds))
        elif action.name=="CLOSE":
            setattr(pick,CONTEXT,None)
        return result

    def observed(pick,index,*args,**kwargs):
        values = read_(pick,index,*args,**kwargs)
        x,s,w,o,base,_ = values
        current = getattr(pick,CONTEXT,None)
        encoded = np.zeros(3,dtype=np.float32)
        if current is not None:
            if w<=current["after_motion_ns"] or (current["wrist"] is not None and w<=current["wrist"]):
                raise RuntimeError("No fresh camera exposure after the measured approach motion")
            pos = base["base_in_world"]
            old = current["base"]
            if old is not None:
                change = selected_stop.recorded_pose_gap(old,pos)
                if change["position_m"]>.005 or change["angle_rad"]>.015:
                    raise RuntimeError("The base moved during the nominally local wrist approach")
            depth = raw_depth(pick,w)
            history = current["history"]
            f = history.frame(x,s,depth)
            if history.anchor is None:
                history.anchor = f
                current["base"] = pos
            current["wrist"] = w
            encoded,witness = history.measure(f,use_depth=True)
            path = pick.directory/f"native_history_{w}.npz"
            np.savez_compressed(path,depth_m=depth,views=x,state=s,stamp_ns=w,overview_ns=o,base=pos)
            pick.arm.event("native_measured_advance_history",step=index,model=pick.model,
                           data=str(path.relative_to(pick.arm.output_dir)),wrist_stamp_ns=w,
                           history_values=encoded.tolist(),**witness)
        setattr(pick.feedback,OBSERVATION,encoded)
        return values

    def encode(state, images, grip, schema, **other):
        if schema!=features.SCHEMA:
            return encode_(state,images,grip,schema,**other)
        x,s = encode_(state,images,grip,features.BASE_SCHEMA,**other)
        extra = getattr(grip,OBSERVATION,None)
        if extra is None:
            raise RuntimeError("No real observation supplied for this history inference")
        return x,training.augment(s,extra,"axis_and_depth")

    with (patch.dict(STATE_DIMS,{features.SCHEMA:features.STATE_SIZE}),
          patch.object(engine,"connect_vla",connect),patch.object(actor,"observe",observed),
          patch.object(actor,"execute",executed),patch.object(rollout,"encode_feedback",encode)):
        yield


def audit_history(urdf, trial, events, measured):
    h = features.History(urdf)
    records = []
    for row in measured:
        sent = native.event(events,"task_policy_step",step=row["step"],wrist_stamp_ns=row["wrist_stamp_ns"])
        original,sent_file = trial/row["data"],trial/sent["model_input"]
        with (np.load(original,allow_pickle=False) as obs,np.load(sent_file,allow_pickle=False) as request):
            if int(obs["stamp_ns"])!=row["wrist_stamp_ns"] or not np.array_equal(obs["views"],request["views"]):
                raise ValueError("A different wrist camera observation was sent to the inference callback")
            frame = h.frame(obs["views"],obs["state"],obs["depth_m"])
            if h.anchor is None:
                h.anchor = frame
            recomputed,witness = h.measure(frame,use_depth=True)
            if (not np.allclose(recomputed,row["history_values"],atol=1e-6,rtol=0) or
                    not np.allclose(recomputed,request["state"][-3:],atol=1e-6,rtol=0)):
                raise ValueError("A logged policy input did not contain the actual measured advance history")
            records.append(dict(wrist_ns=row["wrist_stamp_ns"],action=sent["action"],input=sent["model_input"],
                                **witness))
    return records


def mobile(training_root, assay, out):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("94","1"):
        raise RuntimeError("The original route only runs in the isolated loopback simulation")
    path = training_root/"verified_history_fit.json"
    score = read(path)
    if score["schema"]!=training.SCHEMA or score["selected"] is None:
        raise ValueError("No independently validated two-channel checkpoint")
    cfg = training.plan(training_root)
    require_hashes(score["inputs"])
    stock,row,_,visual = selected_stop.validate(assay)
    survey = Path(stock["survey"])
    adapter = Path(score["selected"])
    urdf = Path(cfg["urdf"])
    out.mkdir(parents=True,exist_ok=False)
    ticket = out/"protocol.json"
    timestamps = visual|score["inputs"]|fingerprints([path,adapter,urdf,Path(__file__)])
    save(ticket,dict(schema=SCHEMA,inputs=timestamps,case=row["case"],checkpoint=str(adapter),
                    scope="Original map, trees, fruit identities and route. Only the VLA input gains "
                          "measured history. Each dispatch is still the original checked model action."))

    def use_adapter(p):
        r = read(p)
        return r|dict(adapter=str(adapter)) if p==survey/"protocol.json" else r

    run = out/"observed"
    with patch.object(instance,"read",use_adapter),sensed_history(urdf):
        try:
            instance.run(survey,run,row["rank"])
        except Exception:
            if not (run/"failure.json").is_file():
                raise
    trial = run/"episode/trial"
    archive = trial/"harvest.json"
    execution = read(trial/"mission.json")
    if (execution["vla"]["adapter_sha256"]!=timestamps[str(adapter)] or
            execution["vla"]["view_schema"]!=features.SCHEMA):
        raise ValueError("The actual model did not receive the registered new input contract")
    reported = read(archive)["events"] if archive.is_file() else []
    measured = [x for x in reported if x["event"]=="native_measured_advance_history"]
    native_receipt = run/"verified_heldout_fruit.json"
    success = native_receipt.is_file()
    checked = audit_history(urdf,trial,reported,measured) if success else []
    if success and (len(measured)<2 or not any(x.get("active") and x["axis_travel_m"]>=.071 for x in measured)):
        raise ValueError("Cannot certify a physical success without live measured history")
    trace = [trial/n for n in ("mission.json","harvest.json","nav_truth.jsonl")]
    files = [ticket,native_receipt,run/"failure.json",*trace,*(trial/r["data"] for r in measured)]
    proof = dict(schema=SCHEMA,passed=success,native_receipt=str(native_receipt) if success else None,
                 target=row["case"]["target"],error=execution.get("error"),history=measured,audited_inputs=checked,
                 inputs=fingerprints([p for p in files if p.is_file()])|timestamps,
                 scope="A full software-only run at one already studied original fruit. No scripted replacement "
                       "of a policy action and no published evidence of a broader learning improvement by itself.")
    save(out/"verified_progress_leaf_to_tray.json",proof)
    print(json.dumps(dict(passed=success, error=proof["error"], observed=len(measured),target=proof["target"])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("serve","mobile"))
    for k in ("adapter","training","assay","output"):
        p.add_argument("--"+k,type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.mode=="serve":
        from task_vla_policy import serve

        with patch.dict(STATE_DIMS,{features.SCHEMA:features.STATE_SIZE}):
            serve(argparse.Namespace(adapter=a.adapter,device="cpu"))
    else:
        mobile(a.training,a.assay,a.output)
