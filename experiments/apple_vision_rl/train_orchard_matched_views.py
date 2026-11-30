"""Test RGB attribution in the native action head using no orchard coordinates."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import fit_continuous_contact_balance as contact
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout
from .continuous_visual_pair import PREFIXES, losses
from .fit_continuous_stem_custody import directed_losses
from .train_coordinate_free_orchard import Portable


METHODS = ("same_data_control", "matched_view_contrast")
STAGES = frozenset(("launch", "approach", "curved_approach"))
PHYSICAL = frozenset(("physical_complete", "certified_pretransfer_only"))
SEED = 418690


def matched_pairs(data, subset, cap):
    candidates = np.array([i for i, r in enumerate(data.rows)
                           if r["split"] == subset and r["stage"] in STAGES and r["scope"] in PHYSICAL])
    if len(candidates) < 2:
        return np.empty((0, 2), dtype=np.int64)
    state = data.state[candidates].astype(np.float64)
    quats = state[:, 3:7] / np.linalg.norm(state[:, 3:7], axis=1, keepdims=True)
    prefixes = data.action[candidates, :, :3].cumsum(axis=1)[:, np.array(PREFIXES)-1]
    trees = np.array([data.rows[i]["tree"] for i in candidates])
    query = np.arange(len(candidates))
    options = []
    for i, anchor in enumerate(state):
        nearby = np.linalg.norm(state[:, :3] - anchor[:3], axis=1) <= .010
        admissible = ((query > i) & nearby & (trees != trees[i])
                      & (np.abs(state[:, 7] - anchor[7]) <= .0006)
                      & (np.max(np.abs(state[:, 8:] - anchor[8:]), axis=1) <= .06)
                      & (np.abs(quats @ quats[i]) >= np.cos(.065/2)))
        visiting = query[admissible]
        if len(visiting) == 0:
            continue
        gap = np.linalg.norm(prefixes[visiting] - prefixes[i], axis=2).max(axis=1)
        for k in np.flatnonzero(gap >= .019):
            j = visiting[k]
            if np.array_equal(data.offsets[candidates[i]], data.offsets[candidates[j]]):
                continue
            options.append((-float(gap[k]), int(candidates[i]), int(candidates[j])))
    used, last, per_tree_pair, selected = set(), {}, Counter(), []
    for _, i, j in sorted(options):
        ai, aj = data.rows[i], data.rows[j]
        tree_key = tuple(sorted((ai["tree"], aj["tree"])))
        picks = (ai, aj)
        if (i in used or j in used or per_tree_pair[tree_key] >= 5 or
                any(any(abs(row["time_ns"]-t) < 600_000_000 for t in last.get(row["tape"], ())) for row in picks)):
            continue
        used.update((i, j))
        for row in picks:
            last.setdefault(row["tape"], []).append(row["time_ns"])
        per_tree_pair[tree_key] += 1
        selected.append((i, j))
        if len(selected) == cap:
            break
    return np.asarray(selected, dtype=np.int64).reshape(-1, 2)


def metrics(prediction, truth):
    predicted = prediction[..., :3].cumsum(axis=2)[:, :, np.array(PREFIXES)-1]
    expert = truth[..., :3].cumsum(axis=2)[:, :, np.array(PREFIXES)-1]
    difference, desired = predicted[:, 0] - predicted[:, 1], expert[:, 0] - expert[:, 1]
    appropriate = np.linalg.norm(desired, axis=2) >= .009
    correct = np.linalg.norm(predicted-expert, axis=3)
    swapped = np.linalg.norm(predicted-expert[:, ::-1], axis=3)
    margin = (swapped-correct).mean(axis=1)
    return dict(pair_count=len(truth), matched_endpoint_mm=(correct.mean(axis=(0, 1))*1000).tolist(),
                visual_contrast_mm=(np.linalg.norm(difference, axis=2).mean(axis=0)*1000).tolist(),
                teacher_contrast_mm=(np.linalg.norm(desired, axis=2).mean(axis=0)*1000).tolist(),
                prefer_matching_views=int(np.sum(margin[:, -1] > 0)),
                direction_votes=int(np.sum((np.sum(difference*desired, axis=2) > 0) & appropriate)),
                directional_cases=int(appropriate.sum()))


def evaluate(model, data, pairs, batch):
    model.policy.eval()
    left, right, truth = [], [], []
    with torch.no_grad():
        for start in range(0, len(pairs), batch):
            group = pairs[start:start+batch]
            x, s, text, y = data.batch(group[:, 0])
            z, _, _, w = data.batch(group[:, 1])
            # Both streams get the same exact measured robot state and diffusion noise.
            for images, sink in ((x, left), (z, right)):
                sink.append(model.predict(images, s, text, generator=torch.Generator().manual_seed(SEED+start)))
            truth.append(np.stack((y,w),axis=1))
    return metrics(np.stack((np.concatenate(left),np.concatenate(right)),axis=1), np.concatenate(truth))


def report(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(a):
    records = Portable(a.data, checked=True)
    layout = JointLayout.from_document(records.doc["layout"])
    train, val = matched_pairs(records, "train", 140), matched_pairs(records, "validation", 32)
    tree_sets = {s: {r["tree"] for r in records.rows if r["split"] == s}
                 for s in ("train", "validation", "test")}
    if min(len(train),len(val)) < 4 or sum(map(len, tree_sets.values())) != len(set.union(*tree_sets.values())):
        raise ValueError(f"Not enough independent, real, different-view pairs (train={len(train)}, validation={len(val)})")
    print(json.dumps(dict(train_pairs=len(train), validation_pairs=len(val), cpu_index_only=a.index_only)), flush=True)
    if a.index_only:
        return
    source_receipt = json.loads(a.reference.read_text())["results"][TCP_AND_JOINTS]
    starting = Path(source_receipt["weights"])
    if sha256(starting) != source_receipt["weights_sha256"]:
        raise ValueError("Starting weights differ from the verified checkpoint")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    data_source = sha256(a.data / "manifest.json")
    report(a.output / "protocol.json", dict(source=data_source, reference=source_receipt,
        train_indices=train.tolist(), validation_indices=val.tolist(), seeds=SEED,
        steps_each=a.steps, branch_weight=.5, train_trees=sorted(tree_sets["train"]),
        validation_trees=sorted(tree_sets["validation"]), test_trees=sorted(tree_sets["test"]),
        scope="Certified RGB and measured robot feedback; no truth target or operational waypoints."))
    ix = np.array([i for i,r in enumerate(records.rows) if r["split"] == "train"])
    count = Counter(records.rows[i]["stage"] for i in ix)
    tree_frequency = Counter(records.rows[i]["tree"] for i in ix)
    w = np.array([(2.5 if records.rows[i]["stage"] == "curved_approach" else 1.) /
                  math.sqrt(count[records.rows[i]["stage"]]*tree_frequency[records.rows[i]["tree"]]) for i in ix])
    w /= w.sum()
    model = JointStateSmolVLA(a.device,layout,TCP_AND_JOINTS)
    if a.device == "cuda" and not torch.cuda.is_bf16_supported():
        model.policy.float()
        model.actor.autocast = lambda: torch.autocast("cuda", enabled=False)
    model.restore(starting)
    initial = evaluate(model, records, val, a.batch)
    print(json.dumps(dict(method="starting_checkpoint", validation=initial)), flush=True)
    results = {}
    for mode in METHODS:
        model.restore(starting)
        rng = np.random.default_rng(SEED)
        torch.manual_seed(SEED)
        optimizer = torch.optim.AdamW(model.actor.weights.values(), lr=a.lr)
        for step in range(1,a.steps+1):
            model.policy.train()
            optimizer.zero_grad(set_to_none=True)
            with patch.object(contact,"losses_on_clean",directed_losses):
                main = contact.constrained_flow(model,*records.batch(rng.choice(ix,size=a.batch,p=w)))
            main.backward()
            ids = train[rng.integers(len(train))]
            views, states, utterance, expert = records.batch(ids)
            states[:] = states[step % 2]
            paired, contrast = losses(model,views,states,utterance,expert)
            total = .5*paired + (.5*contrast if mode == METHODS[1] else 0.)
            if not bool(torch.isfinite(main) & torch.isfinite(total)):
                raise RuntimeError("Training produced a nonfinite paired action")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.weights.values(),5.,error_if_nonfinite=True)
            optimizer.step()
            print(json.dumps(dict(method=mode,step=step,train_loss=float((main+total).detach()),
                                  contrast=float(contrast.detach()))),flush=True)
        out = (a.output/f"{mode}.safetensors").resolve()
        model.checkpoint(out)
        model.restore(out)
        held = evaluate(model,records,val,a.batch)
        results[mode] = dict(weights=str(out), weights_sha256=sha256(out), input_contract=model.input_contract,
                             validation=held)
        print(json.dumps(dict(method=mode,validation=held)),flush=True)
        del optimizer
    report(a.output/"comparison.json", dict(initial=initial, branches=results, data_sha256=data_source,
        scope="Offline natural-view intervention only; no rollout or harvest success implied."))
    for mode in METHODS:
        report(a.output/f"fit_{mode}.json", dict(results={TCP_AND_JOINTS: results[mode]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","reference","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--steps",type=int,default=480)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--lr",type=float,default=3.e-5)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--index-only",action="store_true")
    args = p.parse_args()
    if min(args.steps,args.batch,args.lr) <= 0:
        p.error("Require a positive native training schedule")
    run(args)
