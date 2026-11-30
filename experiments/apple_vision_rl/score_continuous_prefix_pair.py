"""Score locked flow variants on the next physically complete 23-waypoint collection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS
from .continuous_dataset import audit_recording, images_for, read_windows, sha256
from .continuous_prefix_objective import HOLD_DISTANCE_M
from .continuous_smolvla import ContinuousSmolVLA
from .score_continuous_holdout import compare, summarize
from .train_continuous_prefix_pair import METHODS


def cohorts(proof, episode_root, inventory, sites, expected_trees):
    verified = json.loads(proof.read_text())
    full = [run for run in verified["passes"] if run["state"] == "complete_route" and
            [w["waypoint"] for w in run["waypoint_passes"]] == list(range(1, 24))]
    seen = {site for run in full for site in run["picks"]}
    trees = {r["site"]: r["tree"] for r in json.loads(inventory.read_text())["rows"]}
    if {trees[name] for name in sites} != set(expected_trees) or len(set(sites)) != len(expected_trees):
        raise ValueError("The proposed test set does not match the locked distinct tree list")
    admitted, omitted = [], []
    for site in sites:
        if site not in seen:
            omitted.append(dict(site=site, reason="No complete-route audited pick"))
            continue
        folder = episode_root / site
        if not (folder / "recording.json").is_file():
            omitted.append(dict(site=site, reason="No terminal continuous recording"))
            continue
        verified_site, sources = audit_recording(folder, proof)
        if verified_site != site:
            raise ValueError("Mismatched accepted original fruit")
        harvest = next(p for p in sources if p.name == "harvest.json")
        phases = [(round(r["sim_time"]*1.e9), r["action"]) for r in json.loads(harvest.read_text())["events"]
                  if r["event"] == "task_policy_step"]
        admitted.append(dict(site=site, tree=trees[site], episode=folder, sources=sources, phases=phases))
    return admitted, omitted


def infer_cases(model, windows, phases, instruction, batch_size):
    seed = torch.Generator().manual_seed(2026)
    records = []
    for first in range(0, len(windows), batch_size):
        group = windows[first:first+batch_size]
        predictions = model.predict(np.stack([images_for(w) for w in group]), np.stack([w.measured for w in group]),
                                    [instruction]*len(group), generator=seed)
        for w, action in zip(group, predictions, strict=True):
            phase = next((p for t, p in reversed(phases) if t <= w.stamp_ns), "START")
            row = compare(w, action, phase)
            distance = np.linalg.norm(w.actions[:EXECUTE_STEPS, :3], axis=1).sum()
            row["teacher_travel_mm"] = float(distance * 1000)
            records.append(row)
    return records


def collection_summary(rows):
    return dict(overall=summarize(rows),
                moving=summarize([r for r in rows if r["teacher_travel_mm"] > HOLD_DISTANCE_M * 1000]),
                near_still=summarize([r for r in rows if r["teacher_travel_mm"] <= HOLD_DISTANCE_M * 1000]),
                close=summarize([r for r in rows if r["teacher_action_at_anchor"] == "CLOSE"]))


def paired_coverage(left, right):
    if len(left) != len(right) or any(x["t_ns"] != y["t_ns"] for x, y in zip(left, right, strict=True)):
        raise ValueError("Paired rollout errors must refer to identical observations")
    rows = [(x["prefix_endpoint_error_mm"], y["prefix_endpoint_error_mm"])
            for x, y in zip(left, right, strict=True) if x["prefix_endpoint_error_mm"] is not None
            and y["prefix_endpoint_error_mm"] is not None]
    if not rows:
        return dict(common_windows=0)
    mean = np.asarray(rows).mean(axis=0)
    return dict(common_windows=len(rows), native_error_mm=float(mean[0]), prefix_error_mm=float(mean[1]),
                prefix_minus_native_mm=float(mean[1]-mean[0]))


def score(args):
    fit = json.loads(args.fit.read_text())
    requested = {r["tree"] for groups in fit["datasets"].values() for r in groups}
    if requested.intersection(fit["prospective_test_trees"]) or set(fit["results"]) != set(METHODS):
        raise ValueError("Target trees were exposed or the matched methods are missing")
    pinned = {str(p): sha256(p) for p in (args.fit, args.proof, args.inventory, Path(__file__).resolve())}
    candidates = {}
    for key in METHODS:
        row = fit["results"][key]
        path = Path(row["weights"])
        if sha256(path) != row["weights_sha256"]:
            raise ValueError("Locked weights do not match the preregistered run")
        pinned[str(path)] = row["weights_sha256"]
        candidates[key] = path
    eligible, omitted = cohorts(args.proof, args.episodes, args.inventory, args.site, fit["prospective_test_trees"])
    data = []
    for item in eligible:
        windows, stats = read_windows(item["episode"], fit["horizon"])
        if not windows:
            omitted.append(dict(site=item["site"], reason="No causal in-envelope continuous action chunks"))
            continue
        for p in [*item["sources"], *(image for w in windows for image in w.tracks)]:
            pinned[str(p)] = sha256(p)
        data.append(dict(site=item["site"], tree=item["tree"], windows=windows, phases=item["phases"], stats=stats))
    results = {}
    if data:
        model = ContinuousSmolVLA(args.device, fit["horizon"])
        for key, path in candidates.items():
            model.restore(path)
            for item in data:
                r = results.setdefault(item["site"], dict(tree=item["tree"], dataset=item["stats"], methods={}))
                windows = infer_cases(model, item["windows"], item["phases"], args.instruction, args.batch_size)
                r["methods"][key] = dict(summary=collection_summary(windows), records=windows)
    for site, item in results.items():
        pair = [item["methods"][key]["records"] for key in METHODS]
        item["paired"] = paired_coverage(*pair)
        print(json.dumps({"site": site, "paired": item["paired"], "overall":
                          {key: item["methods"][key]["summary"]["overall"] for key in METHODS}}, allow_nan=False),
              flush=True)
    if any(sha256(Path(path)) != h for path, h in pinned.items()):
        raise RuntimeError("A prospective comparison artifact changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(inputs=pinned, results=results, omitted=omitted, instruction=args.instruction,
                       scope="Only numerical offline prediction on admitted stock trajectories; not executed control"),
                  stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "proof", "episodes", "inventory", "output"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--site", action="append", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch size must be positive")
    torch.set_num_threads(2)
    score(args)
