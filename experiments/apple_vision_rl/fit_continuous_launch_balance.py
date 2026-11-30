"""Separate data coverage at the measured arm launch from ordinary flow training."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_STEP_M, PERIOD_NS
from .continuous_dataset import audit_recording, read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble, split
from .retimed_continuous_study import read, task_events, verify, write
from .score_continuous_prefix_pair import collection_summary, infer_cases
from .train_continuous_prefix_pair import SEED, schedule


METHODS = ("native_flow","launch_balanced")
PROMPT = "Pick a reachable apple by its stem, put it in the tray, and stow the arm."
INVALID_MM = 2.*EXECUTE_STEPS*MAX_STEP_M*1000.


def launch_anchors(tape, windows, phases):
    t = {name:stamp for stamp,name in phases}
    q = np.asarray(tape[0]["measured"])
    r = Rotation.from_quat(q[3:7]).inv()
    departure = next((x["t_ns"] for x in tape if t["PREGRASP"] <= x["t_ns"] < t["ADVANCE"] and
        (np.linalg.norm(q[:3]-x["measured"][:3]) >= .004 or
         (Rotation.from_quat(x["measured"][3:7])*r).magnitude() >= .045)), None)
    if departure is None:
        return set()
    return {w.stamp_ns for w in windows if departure-450_000_000<=w.stamp_ns<=departure+900_000_000
            and w.stamp_ns<t["ADVANCE"] and float(np.linalg.norm(w.actions[:EXECUTE_STEPS,:3],axis=1).sum())>=.004}


def episode(folder, proof, trees, before_detach=False, score=False):
    site, sources = audit_recording(folder,proof)
    digest = read(proof)["inputs"]
    verify(digest)
    phases = task_events(next(f for f in sources if f.name=="harvest.json"))
    windows, stats = read_windows(folder,HORIZON)
    if before_detach:
        finish, = [timestamp for timestamp,act in phases if act=="DETACH"]
        windows = [w for w in windows if w.stamp_ns+HORIZON*PERIOD_NS<finish]
    with (folder/"samples.jsonl").open() as stream:
        tape = [json.loads(line) for line in stream]
    starts = launch_anchors(tape,windows,phases)
    if score:
        indices = np.linspace(0,len(windows)-1,min(32,len(windows)),dtype=int)
        admitted = {windows[i].stamp_ns for i in indices} | starts
        windows = [w for w in windows if w.stamp_ns in admitted]
    stamps = {r["t_ns"] for r in tape}
    if not windows or any(w.stamp_ns not in stamps for w in windows):
        raise ValueError(f"No bona fide continuous windows at {site}")
    pins = {str(f):sha256(f) for f in {*sources,*(f for w in windows for f in w.tracks)}}
    return dict(site=site,tree=trees[site],instruction=PROMPT,phases=phases,stats=stats,windows=windows,
                launch=starts,folder=folder),pins


def corpus(a):
    settings, reference, extra = map(read,(a.manifest,a.initial,a.slow_route))
    inv = Path(settings["inventory"])
    trees = {r["site"]:r["tree"] for r in read(inv)["rows"]}
    base, pins = split(a.manifest,HORIZON)
    groups = {r["tree"] for records in base.values() for r in records}
    permitted = {r["site"] for r in base["train"]}
    checkpoint = Path(reference["results"]["native_flow"]["weights"])
    digest = reference["results"]["native_flow"]["weights_sha256"]
    proof = a.slow_route.parent/"verified_snapshot.json"
    if (reference["horizon"]!=HORIZON or extra.get("status")!="complete_route" or
            extra.get("dense_status")!="verified" or extra["snapshot"]!=str(proof)):
        raise ValueError("Use only the independently complete source of slow demonstrations")
    train, tests = [],[]
    for row in settings["train"]:
        record, sealed = episode(Path(row["episode"]),Path(row["proof"]),trees)
        train.append(record)
        pins |= sealed
    for site,row in extra["dense"].items():
        if site not in permitted:
            continue
        record,sealed = episode(Path(row["folder"]),proof,trees,before_detach=True)
        if record["site"] != site or not record["launch"]:
            raise ValueError("A slow clip did not contain its own recorded launch trajectory")
        train.append(record)
        pins |= sealed | row["evidence"]
    seen = set(groups)
    for folder, receipt in a.hold:
        record,sealed = episode(Path(folder).resolve(),Path(receipt).resolve(),trees,score=True)
        if record["tree"] in seen:
            raise ValueError("Freeze all distinct original test trees away from the training sources")
        seen.add(record["tree"])
        tests.append(record)
        pins |= sealed
    if len(tests)<3 or sum(bool(r["launch"]) for r in tests)<3 or len(train)<=len(base["train"]):
        raise ValueError("Require genuinely new launch windows and at least three independently measured test launches")
    source = Path(__file__).resolve().parent
    pins |= {str(f):sha256(f) for f in (a.manifest,a.initial,a.slow_route,inv,Path(__file__),
        *(source/name for name in ("continuous_chunk.py","continuous_dataset.py","continuous_smolvla.py",
                                   "train_continuous_prefix_pair.py","score_continuous_prefix_pair.py")))}
    pins[str(checkpoint)] = digest
    verify(pins)
    return train,tests,checkpoint,pins


def selected_batches(train, steps, emphasis):
    rng = np.random.default_rng(SEED + 492)
    starts = [[(w,r["instruction"]) for w in r["windows"] if w.stamp_ns in r["launch"]] for r in train if r["launch"]]
    if not starts:
        raise ValueError("Launch emphasis needs real measured departure windows")
    for n,batch in enumerate(schedule(train,steps,2)):
        if emphasis and n%2==0:
            # Slot 0 is the moving slot in the matched native sampling schedule.
            active = starts[int(rng.integers(len(starts)))]
            batch[0] = active[int(rng.integers(len(active)))]
        yield batch


def scores(model, tests):
    results = {}
    for case in tests:
        rows = infer_cases(model,case["windows"],case["phases"],case["instruction"],4)
        launch = []
        for w,row in zip(case["windows"],rows,strict=True):
            if row["t_ns"] in case["launch"]:
                actual = np.asarray(row["predicted"])[:EXECUTE_STEPS,:3].sum(axis=0)
                wanted = w.actions[:EXECUTE_STEPS,:3].sum(axis=0)
                row["launch_projection_mm"] = float(1000.*actual.dot(wanted)/max(1.e-8,np.linalg.norm(wanted)))
                launch.append(row)
        results[case["site"]] = dict(tree=case["tree"],all=collection_summary(rows),
            launch=collection_summary(launch)["overall"],records=rows)
    return results


def totals(results):
    rows = [row for v in results.values() for row in v["records"] if "launch_projection_mm" in row]
    error = [INVALID_MM if r["prefix_endpoint_error_mm"] is None else r["prefix_endpoint_error_mm"] for r in rows]
    return dict(windows=len(rows),valid=sum(r["prefix_endpoint_error_mm"] is not None for r in rows),
        penalized_mm=float(np.mean(error)),toward=sum(r["launch_projection_mm"]>0. for r in rows))


def run(a):
    train, tests, reference, pins = corpus(a)
    a.output.mkdir(parents=True,exist_ok=False)
    summary = lambda group:[dict(site=r["site"],tree=r["tree"],folder=str(r["folder"]),windows=len(r["windows"]),
                                  launch_stamps_ns=sorted(r["launch"])) for r in group]
    write(a.output/"protocol.json",dict(inputs=pins,training=summary(train),holdout=summary(tests),steps=a.steps,
        paired_methods=METHODS,exposure_fraction=.25,scope="Labels only shape the offline draw; same native 16x7 flow inputs."))
    model = ContinuousSmolVLA(a.device,HORIZON)
    model.restore(reference)
    metrics = {"starting_model":scores(model,tests)}
    trained = {}
    for method in METHODS:
        model.restore(reference)
        optimizer = torch.optim.AdamW(model.actor.weights.values(),lr=8.e-5)
        recent = []
        for i,batch in enumerate(selected_batches(train,a.steps,method=="launch_balanced"),1):
            model.policy.train()
            torch.manual_seed(SEED+i)
            optimizer.zero_grad(set_to_none=True)
            loss = model.train_loss(*assemble(batch))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite native flow update")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.weights.values(),5.,error_if_nonfinite=True)
            optimizer.step()
            recent.append(loss.item())
            if i%64==0 or i==a.steps:
                print(json.dumps(dict(method=method,updates=i,loss=float(np.mean(recent)))),flush=True)
                recent.clear()
        weight = a.output/f"{method}.safetensors"
        model.checkpoint(weight)
        pins[str(weight)] = sha256(weight)
        trained[method] = dict(weights=str(weight),weights_sha256=pins[str(weight)])
        model.restore(weight)
        metrics[method] = scores(model,tests)
        del optimizer,loss
    verify(pins)
    combined = {method:totals(result) for method,result in metrics.items()}
    write(a.output/"comparison.json",dict(inputs=pins,results=trained,aggregate_launch=combined,by_site=metrics,
          invalid_endpoint_penalty_mm=INVALID_MM,scope="Signed whole-route observations, offline inference only."))
    print(json.dumps(combined,allow_nan=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","initial","slow-route","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--hold",nargs=2,action="append",required=True,metavar=("RECORDING","PROOF"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--steps",type=int,choices=range(64,513),default=256,metavar="64..512")
    torch.set_num_threads(2)
    run(p.parse_args())
