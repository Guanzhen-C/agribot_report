"""Match pregrasp flow experiments on measured depth repeats and actual jaw shifts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from task_vla_wire import ANNOTATED_INSTRUCTION, Action, RESEARCH_SCHEMA
from vla_wire import DEPTH_ROI
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_phase_probe import MIN_SPACING_NS
from .orchard_pregrasp_scores import SCORED, extract, native_output, pack
from .stem_match_plan import TCP_MATCH_M, pose_gap


SCHEMA = "pregrasp-sparse-depth-consistency-v99"
SPLITS = ("train", "calibration", "test")
METHODS = ("matched_flow", "paired_flow")
METRICS = ("correct_pair", "wrong_consensus", "false_advance", "same_action")
SEED, STEPS, LR, PAIR_WEIGHT = 2759, 120, 2e-5, .45
MIN_MARGIN = .12


def near(depth):
    return np.isfinite(depth) & (depth > .075) & (depth < .18)


def direction(meters):
    if not math.isfinite(meters) or abs(meters) > .0121:
        raise ValueError("The measured lateral error is outside the pregrasp envelope")
    return Action.ADVANCE if abs(meters) < .001 else Action.LEFT if meters > 0 else Action.RIGHT


def measured_pair(first, second, record):
    p, q = first["tcp_in_base"], second["tcp_in_base"]
    dt, dr = pose_gap(p, q)
    db, da = pose_gap(first["base_in_world"], second["base_in_world"])
    if (dt > .0005 or dr > .004 or db > .0005 or da > .004 or
            np.max(np.abs(first["joints"]-second["joints"])) > .001 or
            int(second["depth_ns"])-int(first["depth_ns"]) < MIN_SPACING_NS or
            int(second["overview_ns"]) <= int(first["overview_ns"])):
        raise ValueError("A temporal pair must contain two fresh frames at the same measured pose")
    commanded = record["context"]["jaw_offset_m"]
    jaw = Rotation.from_quat(record["origin"][3:]).apply([0., 1., 0.])
    # Use measured tracking error in both views before confirming the teacher label.
    offsets = [float(commanded+(v[:3]-record["origin"][:3])@jaw) for v in (p, q)]
    action = direction(commanded)
    if any(abs(m-commanded) > TCP_MATCH_M or direction(m) != action for m in offsets):
        raise ValueError("The measured wrist shifts do not support a common teacher action")
    d, e = (f["wrist_depth_m"][DEPTH_ROI] for f in (first, second))
    return dict(action=action.name, offsets_m=offsets, tcp_change_m=dt, base_change_m=db,
                changed_near_cells=int(np.count_nonzero(near(d) != near(e))))


def raw_record(row, signed):
    record = read(Path(row["record"]))
    if record["status"] != "captured" or record["context"] != row["context"]:
        raise ValueError("The context must be acquired in its registered pose")
    shots = record["actions"]["stay"]["frames"]
    if shots != row["shots"] or len(shots) != 2:
        raise ValueError("Only the no-motion acquisition is a same-action temporal pair")
    frames = [extract(f, record["origin"], record, signed) for f in shots]
    return frames, measured_pair(*frames, record)


def freeze(roots, protected, out):
    """Freeze original acquisition records, not frozen-policy predictions as labels."""
    reserved = {r["tree"] for r in read(protected)["cases"]}
    signed = fingerprints([Path(__file__), protected])
    rows, trees = [], {}
    init = None
    for root in roots:
        acquisition, scored = root/"protocol.json", root/"scored/scores.json"
        cfg, data = read(acquisition), read(scored)
        signed |= fingerprints([acquisition, scored])
        if (data["schema"] != SCORED or data["folds"] != cfg["partitions"] or
                data["native_model"]["view_schema"] != RESEARCH_SCHEMA or
                data["native_model"]["min_margin"] != MIN_MARGIN or
                data["native_model"]["adapter"] != cfg["adapter"] or
                init is not None and init != cfg["adapter"]):
            raise ValueError("The acquisition cohorts must use the same native action expert and margin")
        init = cfg["adapter"]
        signature = data["native_model"]["adapter_sha256"]
        if init in signed and signed[init] != signature:
            raise ValueError("The native expert changed between source cohorts")
        signed[init] = signature
        jobs = {r["tree"]: r for r in cfg["jobs"]}
        for old in data["rows"]:
            tree, fold = old["tree"], old["fold"]
            job = jobs[tree]
            ctx = old["context"]
            if (tree in reserved or tree not in data["folds"][fold] or job["fold"] != fold or
                    trees.setdefault(tree, fold) != fold or job["site"] != old["site"] or ctx not in job["contexts"]):
                raise ValueError("A reserved tree or incompatible acquisition entered the experiment")
            record = root/job["id"]/f"context_{ctx['index']:02d}"/"record.json"
            signed[str(record)] = data["inputs"][str(record)]
            require_hashes({str(record): signed[str(record)]})
            row = dict(tree=tree, site=job["site"], fold=fold, context=ctx, record=str(record),
                       shots=old["options"]["stay"]["raw"], original_votes=old["options"]["stay"]["votes"])
            _, proof = raw_record(row, signed)
            rows.append(row|proof)
    ids = {(r["tree"], r["context"]["index"]) for r in rows}
    if len(ids) != len(rows) or any(len({t for t, f in trees.items() if f == fold}) < 2 for fold in SPLITS):
        raise ValueError("Need unique contexts on disjoint acquisition trees in each fold")
    counts = {fold: dict(trees=sorted(t for t, f in trees.items() if f == fold),
                        contexts=sum(r["fold"] == fold for r in rows),
                        near_changes=sum(r["fold"] == fold and r["changed_near_cells"] > 0 for r in rows))
              for fold in SPLITS}
    require_hashes(signed)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"plan.json", dict(schema=SCHEMA, inputs=signed, init=init, rows=rows, counts=counts,
         seed=SEED, steps=STEPS, lr=LR, paired_weight=PAIR_WEIGHT, min_margin=MIN_MARGIN,
         primary="Separate-tree natural same-pose pairs and wrong accepted ADVANCE on real lateral shifts.",
         secondary="Two artificial depth dropouts per stress frame; never used as live measurements.",
         novelty_scope="Test real submillimeter same-pose depth turnover without erasing signed millimeter wrist changes. "
         "The optimization uses existing flow matching and same-noise consistency, not a new general VLA architecture."))
    print(json.dumps(counts), flush=True)


def four_neighbors(roi):
    return np.stack((roi[:-2, 1:-1], roi[2:, 1:-1], roi[1:-1, :-2], roi[1:-1, 2:]), axis=0)


def depth_variant(frame, rng=None, count=2):
    """With rng, inject only sparse near-to-far loss; otherwise repair bounded pinholes."""
    depth = frame["wrist_depth_m"].copy()
    roi = depth[DEPTH_ROI]
    around = four_neighbors(roi)
    supported = np.all(near(around), axis=0)
    center = roi[1:-1, 1:-1]
    if rng is not None:
        candidates = np.flatnonzero(supported & near(center))
        far = roi[np.isfinite(roi) & (roi > .18)]
        if len(candidates) < count or not len(far):
            raise ValueError("Sparse stress requires a measured near patch and far background")
        chosen = rng.choice(candidates, count, replace=False)
        center[np.unravel_index(chosen, center.shape)] = rng.choice(far, count)
    else:
        ys, xs = np.nonzero(supported & ~near(center))
        values = around[:, ys, xs]
        bounded = np.ptp(values, axis=0) <= .006
        center[ys[bounded], xs[bounded]] = np.median(values[:, bounded], axis=0)
    return frame|dict(wrist_depth_m=depth)


def materialize(cfg, fold):
    evidence = []
    for row in cfg["rows"]:
        if row["fold"] != fold:
            continue
        frames, proof = raw_record(row, {})
        if any(row[k] != v for k, v in proof.items()):
            raise ValueError("A registered same-pose pair or teacher label changed")
        images = tuple(pack(f, RESEARCH_SCHEMA) for f in frames)
        evidence.append((row, frames, images))
    return evidence


def batches(data, steps, seed):
    groups = defaultdict(dict)
    for row, frames, encoded in data:
        if row["tree"] in groups[row["action"]]:
            raise ValueError("The training roster must have one measured pair per tree and action")
        groups[row["action"]][row["tree"]] = (row, frames, encoded)
    actions = Action.LEFT, Action.RIGHT, Action.ADVANCE
    trees = sorted(set.intersection(*(set(groups[a.name]) for a in actions)))
    if len(trees) < 3 or any(set(groups[a.name]) != set(trees) for a in actions):
        raise ValueError("Every training tree must contain a measured aligned, left, and right context")
    rng = np.random.default_rng(seed)
    for step in range(steps):
        action = actions[step % len(actions)]
        tree = int(rng.choice(trees))
        row, frames, encoded = groups[action.name][tree]
        synthetic = step % 2 == 1
        count = (1, 2, 4)[(step//2) % 3] if synthetic else 0
        first, second = encoded
        if synthetic:
            second = pack(depth_variant(frames[1], rng, count), RESEARCH_SCHEMA)
        yield (np.stack([first[0], second[0]]), np.stack([first[1], second[1]]), action,
               (tree, row["context"]["index"], action.name, count))


def fit(root, device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses, model_for, task_adapter_metadata
    from vla_policy import BASE_REVISION

    path = root/"plan.json"
    cfg = read(path)
    require_hashes(cfg["inputs"])
    if cfg["schema"] != SCHEMA or cfg["min_margin"] != MIN_MARGIN:
        raise ValueError("Use the registered phase-local equal-data experiment")
    training = materialize(cfg, "train")
    init = Path(cfg["init"])
    meta = task_adapter_metadata(init)
    torch.set_num_threads(2)
    model = model_for(device, RESEARCH_SCHEMA)
    signed = cfg["inputs"]|fingerprints([path, Path(__file__)])
    trained = {}
    for method in METHODS:
        output = root/method
        output.mkdir(exist_ok=False)
        model.restore(init)
        model.policy.train()
        torch.manual_seed(cfg["seed"])
        optim = torch.optim.AdamW(model.weights.values(), lr=cfg["lr"], fused=device == "cuda")
        history, losses, schedule = [], [], []
        for i, (x, s, action, receipt) in enumerate(batches(training, cfg["steps"], cfg["seed"]), 1):
            batch = model.batch(x, s, [ANNOTATED_INSTRUCTION]*len(x))
            y = torch.full((len(x),), int(action), device=device, dtype=torch.long)
            batch[ACTION] = torch.nn.functional.one_hot(y, len(Action)).float().unsqueeze(1)*2.-1.
            optim.zero_grad(set_to_none=True)
            with model.autocast():
                flow, paired = flow_losses(model.policy, batch, paired=True)
                loss = flow+cfg["paired_weight"]*paired if method == "paired_flow" else flow
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite sparse-depth training outcome")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
            optim.step()
            losses.append([float(t.detach()) for t in (loss,flow,paired)])
            schedule.append(list(receipt))
            if i % 30 == 0 or i == cfg["steps"]:
                progress = dict(method=method, step=i, total_flow_pair=np.mean(losses, axis=0).tolist())
                history.append(progress)
                print(json.dumps(progress), flush=True)
                losses.clear()
        checkpoint = output/"candidate_task.safetensors"
        save_file({k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in model.weights.items()},
                  checkpoint, metadata=dict(base_revision=BASE_REVISION, view_schema=RESEARCH_SCHEMA,
                  supports_annotated_target=meta["supports_annotated_target"]))
        metadata = output/"fit.json"
        save(metadata, dict(model=str(checkpoint), steps=cfg["steps"], schedule=schedule, history=history))
        trained[method] = str(metadata)
        signed |= fingerprints([checkpoint, metadata])
        del optim
    if len({json.dumps(read(f)["schedule"]) for f in map(Path, trained.values())}) != 1:
        raise ValueError("The two methods did not consume the same ordered samples")
    save(root/"fit.json", dict(inputs=signed, methods=trained, scope="Phase-local checkpoints; all other phases frozen."))


def pair_result(label, votes):
    a, b = votes
    same = a["action"] == b["action"]
    accepted_pair = same and a["accepted"] and b["accepted"]
    return dict(correct_pair=accepted_pair and a["action"] == label,
                wrong_consensus=accepted_pair and a["action"] != label,
                false_advance=label != "ADVANCE" and accepted_pair and a["action"] == "ADVANCE",
                same_action=same, correct_frames=sum(v["accepted"] and v["action"] == label for v in votes))


def summarize(rows, condition):
    by_tree = defaultdict(list)
    outcomes = Counter()
    by_action = defaultdict(Counter)
    for row in rows:
        result = row[condition]["result"]
        outcomes.update(result)
        by_action[row["action"]].update(result|{"pairs": 1})
        by_tree[row["tree"]].append(result)
    weighted = {k: float(np.mean([np.mean([r[k] for r in v]) for v in by_tree.values()])) for k in METRICS}
    both_signs = sum({r["action"] for r in rows if r["tree"] == t and r[condition]["result"]["correct_pair"]}
                     >= {"LEFT", "RIGHT"} for t in by_tree)
    return dict(outcomes, pairs=len(rows), trees=len(by_tree), trees_with_both_lateral_actions=both_signs,
                tree_weighted=weighted, by_action=dict(by_action))


def observation_result(model, item, rng, repair):
    row, raw, encoded = item
    if repair:
        encoded = tuple(pack(depth_variant(v), RESEARCH_SCHEMA) for v in raw)
    stress = depth_variant(raw[1], rng)
    stressed = pack(depth_variant(stress) if repair else stress, RESEARCH_SCHEMA)
    scores = [model.scores(x[None], s[None], [ANNOTATED_INSTRUCTION])[0] for x,s in (*encoded, stressed)]
    votes = [native_output(v, MIN_MARGIN) for v in scores]
    result = {key: dict(votes=[votes[0], votes[i]], result=pair_result(row["action"], [votes[0], votes[i]]))
              for i, key in enumerate(("measured", "stress"), 1)}
    return dict(tree=row["tree"], site=row["site"], action=row["action"], context=row["context"],
                changed_near_cells=row["changed_near_cells"], paths=[v["path"] for v in row["shots"]], **result)


def evaluate(root, device):
    import torch
    from task_vla_policy import model_for

    plan, proof = root/"plan.json", root/"fit.json"
    cfg, fitted = read(plan), read(proof)
    require_hashes(fitted["inputs"])
    model = model_for(device, RESEARCH_SCHEMA)
    battery = {fold: materialize(cfg, fold) for fold in SPLITS[1:]}
    methods = {"frozen": cfg["init"], "spatial_repair": cfg["init"]} | {
        k: read(Path(v))["model"] for k, v in fitted["methods"].items()}
    results, full = {}, {}
    with torch.inference_mode():
        for method, checkpoint in methods.items():
            model.restore(Path(checkpoint))
            model.policy.eval()
            results[method], full[method] = {}, {}
            for fold, items in battery.items():
                rng = np.random.default_rng(cfg["seed"]+64)
                rows = [observation_result(model, item, rng, method == "spatial_repair") for item in items]
                if method == "frozen":
                    for row, item in zip(rows, items, strict=True):
                        native = item[0]["original_votes"]
                        if not all(np.allclose(a["scores"], b["scores"], atol=.005, rtol=.005)
                                   for a,b in zip(row["measured"]["votes"], native, strict=True)):
                            raise ValueError("The replay no longer matches frozen inference on its exact input")
                counts = {mode: summarize(rows, mode) for mode in ("measured", "stress")}
                full[method][fold] = rows
                results[method][fold] = counts
                print(json.dumps(dict(method=method, fold=fold, counts=counts)), flush=True)
    save(root/"comparison.json", dict(inputs=fitted["inputs"]|fingerprints([proof, Path(__file__)]),
         results=results, rows=full, scope="Offline only. Measured wrist shifts establish directional labels, not contact "
         "or completion. Preserve all false ADVANCE and other wrong consensus outcomes; never reduce the live margin."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "fit", "evaluate"))
    p.add_argument("--source", nargs=2, type=lambda v: Path(v).resolve())
    p.add_argument("--protected", type=lambda v: Path(v).resolve())
    p.add_argument("--root", required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.action == "freeze":
        if a.source is None or a.protected is None:
            p.error("Both signed acquisition cohorts and the reserved mobile roster are required")
        freeze(a.source, a.protected, a.root)
    elif a.action == "fit":
        fit(a.root, a.device)
    else:
        evaluate(a.root, a.device)
