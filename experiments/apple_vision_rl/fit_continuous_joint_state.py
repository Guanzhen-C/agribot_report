"""Matched 7-vs-13 state-channel SmolVLA training on the verified orchard recordings."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import fit_continuous_custody_mix as custody
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .continuous_dataset import images_for, sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import (JOINT_INPUT_DIM, MODES, TCP_DIM, TCP_AND_JOINTS,
                                           JointLayout, contract, recorded_state)
from .fit_continuous_limit_recovery import audited_limit_examples
from .parked_scene import MountedArm
from .retimed_continuous_study import read, verify, write
from .score_continuous_holdout import compare


SEED = 40237


def assemble(pairs):
    windows,prompts = zip(*pairs,strict=True)
    return (np.stack([images_for(w) for w in windows]),np.stack([recorded_state(w) for w in windows]),
            list(prompts),np.stack([w.actions for w in windows]))


def score_cases(model,windows,phases,instruction,batch_size):
    generator = torch.Generator().manual_seed(2026)
    rows = []
    for i in range(0,len(windows),batch_size):
        batch = windows[i:i+batch_size]
        images,state,text,_ = assemble([(w,instruction) for w in batch])
        native = model.predict(images,state,text,generator=generator)
        for w,actions in zip(batch,native,strict=True):
            phase = next((p for t,p in reversed(phases) if t<=w.stamp_ns),"START")
            row = compare(w,actions,phase)
            row["teacher_travel_mm"] = float(1000.*np.linalg.norm(w.actions[:EXECUTE_STEPS,:3],axis=-1).sum())
            rows.append(row)
    return rows


def load_sources(args):
    train,test,_,pins = custody.contact.expanded(args)
    ordinary,_ = custody.contact.make_pools(train)
    correction,held,pinned = custody.recover.corrections(args.recovery,args.recovery_hold)
    origins = {row["source"] for row in read(args.recovery)["cases"]}
    extra,pinned_extra = audited_limit_examples(args.near_limit,origins)
    correction += extra
    pins |= pinned | pinned_extra
    inventory = read(Path(read(args.manifest)["inventory"]))
    trees = {row["site"]:row["tree"] for row in inventory["rows"]}
    physical = []
    for entries in (args.physical_train,args.physical_test):
        if len(set(entries))!=len(entries):
            raise ValueError("Do not duplicate a physical demonstration in a data split")
        loaded = []
        for entry in entries:
            case,loc = custody.audited_case(entry,trees)
            pins |= loc
            loaded.append(case)
        physical.append(loaded)
    custody_train,custody_hold = physical
    held_trees = {r["tree"] for r in custody_hold}
    train_trees = {r["tree"] for r in custody_train}
    route_test = {r["tree"] for r in test}
    if (held_trees != {trees["background_140"],trees["background_585"]} or
            {r["site"] for r in custody_hold} != {"background_140","background_585"} or
            train_trees & (held_trees|route_test|{114}) or held_trees & {r["tree"] for r in train} or
            {r["twist_sign"] for r in custody_train} != {-1,1} or len(train_trees)<4):
        raise ValueError("The physical holdout trees must be separate from all ordinary and custody training")
    partial,proof = custody.common_phase_rows(args.phases,held_trees|route_test|{114})
    pins |= proof
    return (dict(ordinary=ordinary,route_test=test,recovery=correction,recovery_hold=held,physical=custody_train,
                 physical_hold=custody_hold,partial=partial,physical_trees=train_trees,held_trees=held_trees), pins)


def audit_observations(data,plant,layout,pins):
    required = [w for states in data["ordinary"].values() for cases in states.values() for w,_ in cases]
    required += [w for r in data["route_test"] for w in r["windows"]]
    required += [w for r in (*data["physical"],*data["physical_hold"]) for group in r["groups"].values() for w in group]
    required += [w for r in (*data["recovery"],*data["recovery_hold"]) for w in r["all_windows"]]
    required += [w for stage in data["partial"].values() for ws in stage.values() for w in ws]
    by_source,seen = {},set()
    for window in required:
        raw = (window.tracks[0].parent/"samples.jsonl").resolve()
        key = raw,window.stamp_ns
        if key in seen:
            continue
        state = recorded_state(window)
        layout.normalize(state[8:])
        if raw not in by_source:
            pos,rotation = plant.pose(state[8:])
            if np.linalg.norm(pos-state[:3])>1.e-6 or (rotation*Rotation.from_quat(state[3:7]).inv()).magnitude()>1.e-5:
                raise ValueError(f"The archived arm joint ordering disagrees with the recorded TCP in {raw}")
            pins[str(raw)] = sha256(raw)
            by_source[raw] = 0
        by_source[raw] += 1
        seen.add(key)
    return dict(unique_windows=len(seen),recordings=len(by_source),
                windows_by_source={str(name):n for name,n in sorted(by_source.items())})


def summarize(model,data):
    with (patch.object(custody.launch,"infer_cases",score_cases),patch.object(custody.recover,"infer_cases",score_cases),
          patch.object(custody.stem,"infer_cases",score_cases)):
        route = custody.launch.scores(model,data["route_test"])
        return dict(route=custody.contact.exact_metrics(route,data["route_test"]),
            recovery=custody.recover.score_recovery(model,data["recovery_hold"]),
            custody={item["site"]:custody.stem.score_custody(model,item) for item in data["physical_hold"]})


def run(args):
    data,pins = load_sources(args)
    layout = JointLayout.from_urdf(args.urdf)
    plant = MountedArm(ET.parse(args.urdf).getroot())
    initial = read(args.weights_reference)["results"]["tree_balanced_custody"]
    start = Path(initial["weights"])
    for source in (Path(__file__),args.urdf,args.weights_reference,Path(recorded_state.__code__.co_filename),
                   Path(JointStateSmolVLA.__init__.__code__.co_filename)):
        pins[str(source.resolve())] = sha256(source)
    pins[str(start)] = initial["weights_sha256"]
    verify(pins)
    audit = audit_observations(data,plant,layout,pins)
    native = custody.group_windows(data["physical"])
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/"protocol.json",dict(inputs=pins,layout=layout.document(),horizon=HORIZON,
        sources=audit,starting_weights=initial,train_trees=sorted(data["physical_trees"]),
        held_trees=sorted(data["held_trees"]),route_validation_trees=sorted({r["tree"] for r in data["route_test"]}),
        train_picks=[r["verified"] for r in data["physical"]],held_picks=[r["verified"] for r in data["physical_hold"]],
        variants={mode:contract(layout,mode) for mode in MODES},steps=args.steps,learning_rate=args.lr,seed=SEED,
        scope="Same dual RGB, held trees, action labels, weights and cadence. Attribution only to measured arm-angle state."))
    print(json.dumps(dict(audited_frames=audit["unique_windows"],recordings=audit["recordings"],
                          physical_picks=len(data["physical"]),held_trees=sorted(data["held_trees"]))),flush=True)
    schedule = list(custody.training_batches(data["ordinary"],data["recovery"],native,data["partial"],args.steps))
    probe_x,probe_state,probe_text,_ = assemble(schedule[0])
    results,metrics,comparison = {},{},None
    for mode in MODES:
        policy = JointStateSmolVLA(args.device,layout,mode)
        policy.initialize(start)
        out = policy.predict(probe_x,probe_state,probe_text,generator=torch.Generator().manual_seed(SEED))
        if comparison is None:
            comparison = out
        elif not np.allclose(out,comparison,atol=1.e-6,rtol=0.):
            raise RuntimeError("The added channels did not start from the same model output as TCP-only")
        params = list(policy.actor.weights.values())
        optimizer = torch.optim.AdamW(params,lr=args.lr)
        observed_gradient,losses = False,[]
        with patch.object(custody.contact,"losses_on_clean",custody.stem.directed_losses):
            for step,pairs in enumerate(schedule,1):
                torch.manual_seed(SEED+step)
                policy.policy.train()
                optimizer.zero_grad(set_to_none=True)
                val = custody.contact.constrained_flow(policy,*assemble(pairs))
                if not bool(torch.isfinite(val)):
                    raise RuntimeError("Non-finite matched flow objective")
                val.backward()
                grad = policy.policy.model.state_proj.weight.grad[:,TCP_DIM:JOINT_INPUT_DIM]
                observed_gradient = observed_gradient or bool(torch.count_nonzero(grad))
                torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
                optimizer.step()
                losses.append(val.item())
                if step%40==0 or step==args.steps:
                    print(json.dumps(dict(mode=mode,steps=step,recent_loss=float(np.mean(losses)),
                                          received_measured_joint_gradient=observed_gradient)),flush=True)
                    losses.clear()
        if observed_gradient != (mode==TCP_AND_JOINTS):
            raise RuntimeError("The state ablation did not isolate the six extra observation channels")
        del optimizer,val,grad,params
        checkpoint = args.output/f"{mode}.safetensors"
        policy.checkpoint(checkpoint)
        policy.restore(checkpoint)
        results[mode] = dict(weights=str(checkpoint),weights_sha256=sha256(checkpoint),
                             input_contract=contract(layout,mode),joint_channel_gradient=observed_gradient)
        metrics[mode] = summarize(policy,data)
        write(args.output/f"{mode}_metrics.json",metrics[mode])
        del policy
    verify(pins)
    concise = lambda z:{k:v for k,v in z.items() if k!="records"}
    summary = {mode:dict(route=m["route"],recovery={k:concise(v) for k,v in m["recovery"].items()},
        custody={site:{k:concise(v) for k,v in stages.items()} for site,stages in m["custody"].items()}) for mode,m in metrics.items()}
    write(args.output/"comparison.json",dict(inputs=pins,results=results,metrics=summary,horizon=HORIZON,
        initial_outputs_equal=True,scope="Matched offline prediction only; live custody requires separate closed-loop evidence."))
    print(json.dumps(dict(offline_finished=True, modes=list(results))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda p:Path(p).resolve()
    for key in ("manifest","initial","slow-route","action-reference","recovery","near-limit","phases","urdf",
                "weights-reference","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--hold",type=path,action="append",nargs=2,required=True)
    for key in ("admit","physical-train","physical-test"):
        p.add_argument("--"+key,type=path,action="append",required=True)
    p.add_argument("--recovery-hold",nargs=2,required=True)
    p.add_argument("--steps",type=int,choices=range(80,361),default=240,metavar="80..360")
    p.add_argument("--lr",type=float,default=1.5e-5)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if not 0<a.lr<=3.e-5:
        p.error("Use the bounded matched fine-tuning rate")
    torch.set_num_threads(2)
    run(a)
