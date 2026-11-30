"""Test parking decisions from a single view transported into candidate base frames."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .chain_features import bake_observation, candidate_features
from .chain_learning import Scorer
from .chain_sweep import PROBE_FOV, SweepView, shoulder_in_base
from .collect import read


def transport(view, source, destination):
    """Keep the measured rays fixed in the orchard; change the physical base frame."""
    centered, cloud, camera = view
    previous, following = Rotation.from_quat(source[3:]), Rotation.from_quat(destination[3:])
    turn = following.inv()*previous
    origin = following.inv().apply(np.asarray(source[:3])-np.asarray(destination[:3]))
    viewpoint = np.r_[turn.apply(camera[:3])+origin, (turn*Rotation.from_quat(camera[3:])).as_quat()]
    return turn.apply(centered)+origin, turn.apply(cloud)+origin, viewpoint, following.inv().apply([0., 0., 1.])


def proposal_view(dataset, job):
    with np.load(dataset / "records" / f"{job['id']}.npz", allow_pickle=False) as artifact:
        rgb, depth, camera, uv = [artifact[key] for key in ("rgb", "depth_m", "camera_in_base", "target_uv")]
    center, cloud, evidence = bake_observation(rgb, depth, uv, camera, PROBE_FOV)
    return (center, cloud, camera), (rgb, depth, evidence)


def transported_features(rgbd, view, source, destination, shoulder, angles, sweep=True):
    center, cloud, camera, up = transport(view, source, destination)
    rgb, depth, evidence = rgbd
    profile = SweepView(rgb, depth, camera, PROBE_FOV, center, cloud) if sweep else None
    features = []
    for az, el in angles:
        raw = candidate_features(center, cloud, evidence, shoulder, up, az, el)
        features.append(profile.features(raw, shoulder, up, az, el) if profile is not None else raw)
    return np.stack(features), float(np.linalg.norm(center-shoulder))


def has_view(record):
    return record["rgbd"] and any(c["x"] is not None for c in record["candidates"])


def site_records(dataset, protocol, folds):
    sites = defaultdict(list)
    for job in protocol["jobs"]:
        if job["split"] not in folds:
            continue
        record = read(dataset / "records" / f"{job['id']}.json")
        if any(job[k] != record.get(k) for k in job) or [c["angle"] for c in record["candidates"]] != protocol["angles"]:
            raise ValueError("Record does not match the frozen station/angle schedule")
        sites[job["site"]].append(record)
    return sites


def resulting_plan(record, order, budget):
    for i, index in enumerate(order[:budget], 1):
        if record["candidates"][index]["labels"] == [1, 1, 1, 1]:
            return dict(complete=True, candidates_checked=i)
    return dict(complete=False, candidates_checked=min(budget, len(order)))


def fallback_decision(initial, alternatives, records, budget):
    if initial["complete"]:
        return {name: dict(initial, moved=False) for name in ("stay_retry", "reach_retry", "transport_retry")}

    def after_move(choice):
        if choice is None:
            return dict(initial, moved=False)
        return dict(choice, moved=True, candidates_checked=initial["candidates_checked"]+choice["candidates_checked"])

    stay = dict(resulting_plan(records[initial["id"]], initial["angular_order"], 2*budget), moved=False)
    reach = min(alternatives, key=lambda c: (abs(c["reach_m"]-.38), c["displacement_m"]), default=None)
    score = max(alternatives, key=lambda c: (c["max_score"], -c["displacement_m"]), default=None)
    return dict(stay_retry=stay, reach_retry=after_move(reach), transport_retry=after_move(score))


def run(args):
    protocol_file = args.dataset / "protocol.json"
    protocol = read(protocol_file)
    fit = read(args.fit / "training.json")
    model_name = "sweep_budget"
    model_path = args.fit / f"{model_name}.npz"
    calibration = fit["sweep_urdf"]
    path = Path(calibration["path"])
    if (fit["protocol_sha256"] != file_hash(protocol_file) or fit["pilot"] or
            file_hash(model_path) != fit["variants"][model_name]["weights_sha256"] or file_hash(path) != calibration["sha256"]):
        raise ValueError("Need a frozen sweep model and matching vehicle calibration")
    source_digest = file_hash(model_path)
    fitted = args.transport_fit
    if fitted is not None:
        adapted = read(fitted / "parking_fit.json")
        model_path = fitted / (args.variant+".npz")
        if (adapted["source_model_sha256"] != source_digest or adapted["protocol_sha256"] != file_hash(protocol_file) or
                adapted["max_shift_m"] != args.max_shift or file_hash(model_path) != adapted["variants"][args.variant]["sha256"]):
            raise ValueError("The transported fit uses a different frozen cohort or motion cap")
    model, shoulder = Scorer(model_path), shoulder_in_base(path)
    if model.angles != protocol["angles"] or not 1 <= args.budget <= len(model.angles):
        raise ValueError("Invalid shared candidate directions or budget")
    sites = site_records(args.dataset, protocol, (args.split,))
    report = []
    for site, records in sites.items():
        first = next((row for row in records if has_view(row)), None)
        trial = dict(site=site, tree=records[0]["tree"], source=first["id"] if first is not None else None,
                     available=False, choices={}, fallback={}, stations=[])
        if first is not None:
            view, rgbd = proposal_view(args.dataset, first)
            candidates = []
            for row in records:
                movement = math.dist(row["base"][:2], first["base"][:2])
                if movement > args.max_shift:
                    continue
                inputs, reach = transported_features(rgbd, view, first["base"], row["base"], shoulder, model.angles, model.sweep)
                scores_i = model.score(inputs)
                order = np.argsort(-scores_i, kind="stable").tolist()
                result = resulting_plan(row, order, args.budget)
                reference = any(c["labels"] == [1, 1, 1, 1] for c in row["candidates"])
                candidates.append(dict(id=row["id"], displacement_m=movement, max_score=float(scores_i[order[0]]),
                                       reach_m=reach, angular_order=order, reference_feasible=reference, **result))
            trial["available"], trial["stations"] = True, candidates
            trial["choices"] = {
                "stay": next(c for c in candidates if c["id"] == first["id"]),
                "reach_midrange": min(candidates, key=lambda c: (abs(c["reach_m"]-.38), c["displacement_m"])),
                "transported_full_chain_score": max(candidates, key=lambda c: (c["max_score"], -c["displacement_m"])),
            }
            trial["fallback"] = fallback_decision(trial["choices"]["stay"],
                [c for c in candidates if c["id"] != first["id"]], {row["id"]: row for row in records}, args.budget)
        report.append(trial)
    names = ("stay", "reach_midrange", "transported_full_chain_score")
    result = dict(fold=args.split, protocol_sha256=file_hash(protocol_file), model_sha256=file_hash(model_path),
                  method=args.variant if fitted is not None else "direct_view_training_zero_shot",
                  angular_budget=args.budget, max_shift_m=args.max_shift, sites=len(report),
                  sites_with_view=sum(row["available"] for row in report),
                  sites_with_alternative=sum(len(row["stations"]) > 1 for row in report),
                  sites_with_feasible_reference=sum(any(c["reference_feasible"] for c in row["stations"]) for row in report),
                  complete_by_method={name: sum(bool(row["choices"].get(name, {}).get("complete")) for row in report) for name in names},
                  complete_after_fallback={name: sum(bool(row["fallback"].get(name, {}).get("complete")) for row in report)
                                           for name in ("stay_retry", "reach_retry", "transport_retry")},
                  trials=report, scope="Retrospective planner-label test. No destination images, vehicle drive or executed harvest.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "trials"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "fit", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--split", default="test_unseen_tree", choices=("validation", "test_unseen_tree"))
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--max-shift", type=float, default=.60)
    parser.add_argument("--transport-fit", type=Path)
    parser.add_argument("--variant", choices=("transport_chain", "transport_park"), default="transport_park")
    args = parser.parse_args()
    if not 0. < args.max_shift <= 2.:
        parser.error("Choose a finite nearby parking radius within 2 m")
    run(args)


if __name__ == "__main__":
    main()
