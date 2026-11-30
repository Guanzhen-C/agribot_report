"""Controlled native-head study using camera-visible full-route demonstrations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import HORIZON, PERIOD_NS
from .continuous_dataset import audit_recording, read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .continuous_visual_pair import candidate_pairs, losses
from .fit_continuous_smolvla import assemble, split
from .retimed_continuous_study import read, task_events, verify, write
from .score_continuous_prefix_pair import collection_summary, infer_cases, paired_coverage
from .train_continuous_prefix_pair import SEED, schedule


TRAIN = ("background_158","background_780")
HOLDOUT = "background_538"
METHODS = ("native_flow","paired_visual_flow")
PROMPT = "Pick a reachable apple by its stem, put it in the tray, and stow the arm."
PAIR_FLOW_WEIGHT = .50
CONTRAST_WEIGHT = .35


def tree_roles(roster, chosen, hold, reserved):
    names = (*chosen,hold)
    if len(chosen) != 2 or len(set(names)) != 3 or not all(site in roster for site in names):
        raise ValueError("Select two known training fruit and one different original holdout fruit")
    trees = {roster[s] for s in names}
    if len(trees) != 3 or trees & reserved:
        raise ValueError("Use fully separate original trees in both train and held-out roles")
    return names


def corpus(args):
    selected, holdout = tuple(args.train_site or TRAIN),args.holdout_site
    base, qualified = read(args.baseline), read(args.replay)
    if qualified.get("status") != "complete_route" or qualified.get("dense_status") != "verified":
        raise ValueError("Do not run a visual pair experiment on a partial or unaudited route")
    proof = Path(qualified["snapshot"])
    if proof != args.replay.parent/"verified_snapshot.json":
        raise ValueError("The recorded visual route does not own its signed independent proof")
    bound = read(proof)["inputs"]
    verify(bound)
    settings = read(args.manifest)
    roster_path = Path(settings["inventory"])
    roster = {r["site"]:r["tree"] for r in read(roster_path)["rows"]}
    data, pins = split(args.manifest,HORIZON)
    old = {r["tree"] for group in data.values() for r in group}
    locked = {r["tree"] for group in base["datasets"].values() for r in group}
    if (old != locked or base["horizon"] != HORIZON
            or base["inputs"].get(str(args.manifest)) != sha256(args.manifest)):
        raise ValueError("The native reference recordings and starting weights must match")
    names = tree_roles(roster,selected,holdout,old|set(base["prospective_test_trees"])|{318})
    for key in ("retimed_replay", "retimed_manifest"):
        if not getattr(args,key).is_file():
            raise ValueError("Retain the exact auditable 83/613 grasp curriculum for both variants")
    low_speed = read(args.retimed_replay)
    verify(low_speed["inputs"])
    reviewed = list(read(args.retimed_manifest)["train"])
    nearby = {r["episode"]:r for r in reviewed if r["episode"] in low_speed["added"]}
    if not nearby:
        raise ValueError("The previous slow route did not yield any validated new windows")
    for folder, record in nearby.items():
        path = Path(folder)
        site, sources = audit_recording(path,Path(record["proof"]))
        keep = set(low_speed["added"][folder]["anchors_ns"])
        windows = [w for w in read_windows(path,HORIZON)[0] if w.stamp_ns in keep]
        if len(windows) != len(keep) or roster[site] not in {r["tree"] for r in data["train"]}:
            raise ValueError("The previously authorized slow segments do not match their provenance")
        data["train"].append(dict(site=site,tree=roster[site],instruction=PROMPT,windows=windows))
        pins |= {str(p):sha256(p) for p in [*sources,*(i for w in windows for i in w.tracks)]}
    picked = {}
    for site in names:
        folder = Path(qualified["dense"][site]["folder"])
        s, evidence = audit_recording(folder,proof)
        if site != s:
            raise ValueError("The original physical fruit identity changed")
        motion_file = next(f for f in evidence if f.name=="harvest.json")
        footage = read(motion_file)["events"]
        proposals, = [r for r in footage if r["event"]=="vla_target_proposals"]
        target, = [r["model"] for r in footage if r["event"]=="task_policy_step" and r["action"]=="PREGRASP"]
        detected = next((x for x in proposals["choices"] if x["model"]==target and x["red_pixels"]>=16),None)
        if detected is None:
            raise ValueError(f"{site} did not actually appear in the initial camera image")
        windows, stats = read_windows(folder,HORIZON)
        phase = task_events(motion_file)
        times = {act:t for t,act in phase}
        early = [w for w in windows if times["PREGRASP"]<=w.stamp_ns and
                 w.stamp_ns+HORIZON*PERIOD_NS<times["ADVANCE"]]
        if not early:
            raise ValueError(f"{site} provides no complete H-step approach windows")
        picked[site] = dict(site=site,tree=roster[site],early=early,stats=stats,viewport=detected,phase=phase,
            instruction=PROMPT,windows=windows if site==holdout else early)
        pins |= qualified["dense"][site]["evidence"] | {str(p):sha256(p) for p in [*evidence,
            *(i for w in picked[site]["windows"] for i in w.tracks)]}

    pairs = candidate_pairs(*(picked[s]["early"] for s in selected))
    if len(pairs) < 4:
        raise ValueError("Return to data acquisition: fewer than four distinct real matched visual pairs")
    data["train"].extend(picked[s] for s in selected)
    lhs = base["results"]["native_flow"]
    weights = Path(lhs["weights"])
    pins |= {str(weights):lhs["weights_sha256"]}
    pins |= {str(p):sha256(p) for p in (args.manifest,args.baseline,args.replay,args.retimed_replay,
        args.retimed_manifest,Path(__file__),Path(candidate_pairs.__code__.co_filename),Path(losses.__code__.co_filename),
        Path(ContinuousSmolVLA.predict.__code__.co_filename))}
    verify(pins)
    args.output.mkdir(parents=True,exist_ok=False)
    details = dict(inputs=pins,base=str(weights),update_count=args.steps,test_site=holdout,test_tree=roster[holdout],
        train_trees=sorted({r["tree"] for r in data["train"]}), frame_pairs_ns=[[a.stamp_ns,b.stamp_ns] for a,b in pairs],
        first_view={s:picked[s]["viewport"] for s in picked}, objectives=dict(common_pair_weight=PAIR_FLOW_WEIGHT,
        paired_visual_weight=CONTRAST_WEIGHT),scope="Physical camera and command evidence only; stage labels are offline selection metadata.")
    write(args.output/"preregistered.json",details)
    print(json.dumps({k:v for k,v in details.items() if k!="inputs"}),flush=True)
    return data["train"],pairs,picked[holdout],weights,pins


def run(args):
    training,pairs,hold,reference,inputs = corpus(args)
    torch.set_num_threads(2)
    report, verdicts = {},{}
    for mode in METHODS:
        model = ContinuousSmolVLA(args.device,HORIZON)
        model.restore(reference)
        optimizer = torch.optim.AdamW(model.actor.weights.values(),lr=8.e-5)
        chooser = np.random.default_rng(SEED)
        stats = []
        for step,batch in enumerate(schedule(training,args.steps,2),1):
            optimizer.zero_grad(set_to_none=True)
            model.policy.train()
            torch.manual_seed(SEED+step)
            first = model.train_loss(*assemble(batch))
            if not torch.isfinite(first):
                raise RuntimeError("Nonfinite native training signal")
            first.backward()
            pair = pairs[chooser.integers(len(pairs))]
            flow,contrast = losses(model,*assemble([(w,PROMPT) for w in pair]))
            second = PAIR_FLOW_WEIGHT*flow+(CONTRAST_WEIGHT*contrast if mode=="paired_visual_flow" else 0.)
            if not torch.isfinite(second):
                raise RuntimeError("Nonfinite matched RGB pair loss")
            second.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.weights.values(),5.,error_if_nonfinite=True)
            optimizer.step()
            if step%64==0 or step==args.steps:
                progress = dict(step=step,native=float(first.detach()),paired_native=float(flow.detach()),
                                contrast=float(contrast.detach()))
                stats.append(progress)
                print(json.dumps(dict(method=mode,**progress)),flush=True)
        weights = args.output/f"{mode}.safetensors"
        model.checkpoint(weights)
        inputs[str(weights)] = sha256(weights)
        pred = infer_cases(model,hold["windows"],hold["phase"],PROMPT,4)
        verdicts[mode] = pred
        first_stamps = {w.stamp_ns for w in hold["early"]}
        report[mode] = dict(weights=str(weights),weights_sha256=inputs[str(weights)],steps=args.steps,
           training=stats,summary=collection_summary(pred),early=collection_summary([r for r in pred if r["t_ns"] in first_stamps]))
        del first, second, flow, contrast, optimizer, model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    verify(inputs)
    left, right = (verdicts[m] for m in METHODS)
    pairs_all = paired_coverage(left,right)
    pairs_early = paired_coverage([r for r in left if r["t_ns"] in first_stamps],
                                  [r for r in right if r["t_ns"] in first_stamps])
    payload = dict(inputs=inputs,results=report,held_out_site=hold["site"],tree=hold["tree"],all_paired=pairs_all,
                   early_paired=pairs_early,records=verdicts,scope="Comparisons of offline chunks, not executed picks.")
    write(args.output/"comparison.json",payload)
    print(json.dumps({k:payload[k] for k in ("held_out_site","tree","all_paired","early_paired")}),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","baseline","replay","retimed-replay","retimed-manifest","output"):
        p.add_argument("--"+name,type=lambda v:Path(v).resolve(),required=True)
    p.add_argument("--steps",type=int,default=320)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--train-site",action="append",default=[])
    p.add_argument("--holdout-site",default=HOLDOUT)
    a = p.parse_args()
    if a.steps < 1:
        p.error("Training requires at least one optimizer update")
    run(a)
