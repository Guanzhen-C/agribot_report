"""Compare matched flow adaptation with multiple signed physical stow-to-tray trees."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import fit_continuous_contact_balance as contact, fit_continuous_launch_balance as launch
from . import fit_continuous_recovery_balance as recover, fit_continuous_stem_custody as stem
from .continuous_chunk import HORIZON
from .continuous_dataset import read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble
from .retimed_continuous_study import read, verify, write


METHODS = ("single_park_control", "tree_balanced_custody")
SEED = 35317
SCHEDULE = ("approach", "close", "twist", "carry", "open", "return", "twist", "close", "carry", "open")


def audited_case(path, inventory):
    path = path.resolve()
    native_dir = path.parent
    if path.name == "verified_stow_to_tray.json":
        admission = read(path)
        if admission["schema"] != "original-orchard-independent-stow-to-box-v1" or admission["complete_route"]:
            raise ValueError("A stationary capture must retain its actual supervision scope")
        verify(admission["signed"])
        if Path(admission["episode"]) != native_dir/"continuous"/admission["site"]:
            raise ValueError("Episode provenance differs from the physical stow verification")
    elif path.name != "physical_carry_verified.json":
        raise ValueError("Only signed physical custody evidence is accepted")
    result, pins = stem.physical_pool(native_dir,inventory)
    if path.name == "verified_stow_to_tray.json" and admission["tree"] != result["tree"]:
        raise ValueError("The same original tree must be used in all split and evidence files")
    events = read(native_dir/"harvest.json")["events"]
    twists = [r for r in events if r["event"] in ("expert_stem_twist_checked", "continuous_grip_twist_checked")]
    if len(twists)!=1 or abs(twists[0]["angle_rad"]) != .30:
        raise ValueError("Require the original physical stem twist supervision")
    result.update(verified=str(path),twist_sign=1 if twists[0]["angle_rad"]>0 else -1)
    return result,pins | {str(path):sha256(path)}


def common_phase_rows(path, reserved):
    clip = read(path)
    if clip["schema"] != "actual-orchard-incomplete-pick-stage-supervision-v1":
        raise ValueError("Phase-only evidence must explicitly exclude incomplete custody")
    verify(clip["inputs"])
    output = defaultdict(lambda: defaultdict(list))
    for r in clip["cases"]:
        if r["tree"] in reserved or r["complete_route"] or r["successful_pick"]:
            raise ValueError("Refuse split leakage or incorrect attribution of a partial demonstration")
        data,_ = read_windows(Path(r["tape"]),HORIZON)
        observed = {w.stamp_ns:w for w in data}
        for stage,indices in r["windows"].items():
            if stage not in ("approach","close","hold","twist","retreat"):
                raise ValueError("No unsupported release or carry label is permitted")
            output[stage][r["tree"]].extend(observed[i] for i in indices)
    return output, clip["inputs"] | {str(path):sha256(path)}


def group_windows(cases):
    rows = defaultdict(lambda: defaultdict(list))
    for clip in cases:
        for action,windows in clip["groups"].items():
            for w in windows:
                rows[action][clip["tree"]].append(w)
    if set(rows) != set(stem.FAMILIES):
        raise ValueError("Complete stow-to-tray supervision must contain every motion family")
    return rows


def one(groups, key, rng):
    trees = sorted(groups[key])
    windows = groups[key][trees[int(rng.integers(len(trees)))]]
    return windows[int(rng.integers(len(windows)))], launch.PROMPT


def training_batches(route, corrections, native, partial, steps):
    rng, rng_partial = np.random.default_rng(SEED), np.random.default_rng(SEED+201)
    for i,pair in enumerate(recover.training_batches(route,corrections,steps,True)):
        if i%4 in (1,3):
            pair[1] = one(native,SCHEDULE[(i//2)%len(SCHEDULE)],rng)
        elif i%8==6:
            subset = sorted(partial)
            pair[1] = one(partial,subset[(i//8)%len(subset)],rng_partial)
        yield pair


def evaluate_gate(stats, baseline):
    pre, control, new = (stats[key] for key in ("starting_q342",*METHODS))
    eligible = set(pre["custody"]) == set(control["custody"]) == set(new["custody"])
    progression, closure, per_tree = [],[],[]
    for site, result in new["custody"].items():
        before = pre["custody"][site]
        matched = control["custody"][site]
        twist, older, same = (r["twist"] for r in (result,before,matched))
        advanced = (twist["directed_rotation"] >= max(older["directed_rotation"],same["directed_rotation"]) and
                    twist["angular_mrad"] <= 1.06*min(older["angular_mrad"],same["angular_mrad"]))
        improve = twist["angular_mrad"] <= .98*min(older["angular_mrad"],same["angular_mrad"])
        jaws = all(result[k]["jaw_error_mm"] <= before[k]["jaw_error_mm"]+.65 for k in ("close","open"))
        progression.append(advanced)
        closure.append(jaws)
        per_tree.append(dict(site=site,reproduces_twist_direction=advanced,improved_twist=improve,jaw_within_reference=jaws))
    ordinary, prior = new["route"]["all"],pre["route"]["all"]
    normal = (ordinary["valid_with_jaw_limit"]==ordinary["n"] and
              ordinary["post_limit_endpoint_mean_mm"]<=1.10*prior["post_limit_endpoint_mean_mm"] and
              ordinary["jaw_mean_mm"]<=prior["jaw_mean_mm"]+.60)
    corrections = all(new["recovery"][direction]["onset"]["directed"]>=baseline[direction]["onset"]["directed"] and
        new["recovery"][direction]["whole"]["mean_error_mm"]<=baseline[direction]["whole"]["mean_error_mm"] for direction in recover.REGIONS)
    return dict(allow_limited_sim=eligible and all(progression) and any(r["improved_twist"] for r in per_tree)
                and all(closure) and normal and corrections, per_tree=per_tree, ordinary=normal, supported_onset=corrections)


def fit(a):
    train, tests, _, pins = contact.expanded(a)
    ordinary,_ = contact.make_pools(train)
    correction, held_recovery, rec_pins = recover.corrections(a.recovery,a.recovery_hold)
    earlier = read(a.recovery_fit)
    seed = earlier["results"]["recovery_balanced"]
    inventory = {r["site"]:r["tree"] for r in read(Path(read(a.manifest)["inventory"]))["rows"]}
    new_train,new_test = [],[]
    for args, dest in ((a.physical_train,new_train),(a.physical_test,new_test)):
        if len(set(args))!=len(args):
            raise ValueError("Do not count identical evidence as independent data")
        for path in args:
            doc, local = audited_case(path,inventory)
            dest.append(doc)
            pins |= local
    base = {r["tree"] for r in train}
    used_trees, held_trees = ({r["tree"] for r in z} for z in (new_train,new_test))
    validation = {r["tree"] for r in tests}
    if (len(held_trees)<2 or len(used_trees)<a.min_trees or held_trees & (used_trees|base|validation|{114}) or
        used_trees & (validation|{114,47}) or {r["twist_sign"] for r in new_train}!={-1,1}):
        raise ValueError("Require both real twist signs and disjoint held-out trees across all observation sources")
    partial,phase_pins = common_phase_rows(a.phases,held_trees|validation|{114,47})
    control, = [r for r in new_train if Path(r["verified"])==a.control]
    pins |= rec_pins | phase_pins | {seed["weights"]:seed["weights_sha256"],str(a.recovery_fit):sha256(a.recovery_fit)}
    pins |= {str(p):sha256(p) for p in (Path(__file__).resolve(),Path(stem.__file__).resolve())}
    verify(pins)
    native = {METHODS[0]:group_windows([control]),METHODS[1]:group_windows(new_train)}
    a.output.mkdir(parents=True,exist_ok=False)
    brief = lambda z:[{k:v for k,v in item.items() if k!="groups"} | dict(families={k:len(v) for k,v in item["groups"].items()}) for item in z]
    write(a.output/"protocol.json",dict(inputs=pins,horizon=HORIZON,steps=a.steps,train=brief(new_train),holdout=brief(new_test),
          train_trees=sorted(used_trees), held_trees=sorted(held_trees), common_partial_phase_counts={k:sum(map(len,v.values())) for k,v in partial.items()},
          ordinary_route_validation_trees=sorted(validation), matched_seed=SEED,custody_fraction=.25,
          scope="Training inputs are images, measured joint-derived TCP/jaw and instruction; stage only balances supervision."))

    actor = ContinuousSmolVLA(a.device)

    def score(method):
        frames = launch.scores(actor,tests)
        local = dict(route=contact.exact_metrics(frames,tests),recovery=recover.score_recovery(actor,held_recovery),
                     custody={x["site"]:stem.score_custody(actor,x) for x in new_test})
        write(a.output/f"{method}_predictions.json",local|dict(route_records=frames))
        return local

    actor.restore(Path(seed["weights"]))
    metrics = {"starting_q342":score("starting_q342")}
    outputs = {}
    for method in METHODS:
        actor.restore(Path(seed["weights"]))
        params = list(actor.actor.weights.values())
        solver = torch.optim.AdamW(params,lr=3e-5)
        running = []
        with patch.object(contact,"losses_on_clean",stem.directed_losses):
            for step,batch in enumerate(training_batches(ordinary,correction,native[method],partial,a.steps),1):
                torch.manual_seed(SEED+step)
                actor.policy.train()
                solver.zero_grad(set_to_none=True)
                loss = contact.constrained_flow(actor,*assemble(batch))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite native flow loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
                solver.step()
                running.append(loss.item())
                if step%40==0 or step==a.steps:
                    print(json.dumps(dict(method=method,step=step,mean_loss=float(np.mean(running)))),flush=True)
                    running.clear()
        del solver,loss
        checkpoint = a.output/f"{method}.safetensors"
        actor.checkpoint(checkpoint)
        actor.restore(checkpoint)
        pins[str(checkpoint)] = sha256(checkpoint)
        outputs[method] = dict(weights=str(checkpoint),weights_sha256=pins[str(checkpoint)])
        metrics[method] = score(method)
    verify(pins)
    gate = evaluate_gate(metrics,earlier["metrics"]["starting_q325"]["recovery"])
    short = lambda r: {x:{k:v for k,v in d.items() if k!="records"} for x,d in r.items()}
    summary = {method:dict(route=score["route"],recovery=short(score["recovery"]),
                           custody={site:short(rows) for site,rows in score["custody"].items()}) for method,score in metrics.items()}
    report = a.output/"comparison.json"
    write(report,dict(inputs=pins,results=outputs,metrics=summary,gate=gate,
                      scope="Independent held-out trees, offline prediction only; no completed autonomous harvest claim."))
    if gate["allow_limited_sim"]:
        write(a.output/"limited_live_selection.json",dict(results=dict(native_flow=outputs[METHODS[1]]),
            report=str(report), report_sha256=sha256(report), selected=METHODS[1],
            scope="Use only a quarantined fresh software-only trial with the existing native actuator and collision checks."))
    print(json.dumps(gate),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    p = lambda s:Path(s).resolve()
    for field in ("manifest","initial","slow-route","action-reference","recovery","recovery-fit","control","phases","output"):
        parser.add_argument("--"+field,type=p,required=True)
    parser.add_argument("--hold",type=p,action="append",nargs=2,required=True)
    for group in ("admit","physical-train","physical-test"):
        parser.add_argument("--"+group,type=p,action="append",required=True)
    parser.add_argument("--recovery-hold",nargs=2,required=True)
    parser.add_argument("--steps",type=int,choices=range(80,361),default=240,metavar="80..360")
    parser.add_argument("--min-trees",type=int,choices=range(4,21),default=4,metavar="4..20")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    fit(parser.parse_args())
