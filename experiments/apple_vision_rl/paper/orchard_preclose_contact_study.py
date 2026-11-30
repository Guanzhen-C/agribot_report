"""Fit and audit a preterminal contact ranker on the local Gazebo evidence."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from parked_scene import JOINTS
from . import orchard_preclose_contact as endpoint
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_bank import SCHEMA as CONTACT_BANK
from .orchard_contact_value import CORRIDOR_MM, physical_probability
from .orchard_cylindrical_center import load_fit, mapped
from .orchard_gripper_tolerance_cross import SCHEMA as TOLERANCES, shifted_terminal
from .stem_axis import fit_visible
from .stem_match_plan import pose_gap
from .stem_transport_data import input_only, rgbd


def joint_chain(robot):
    by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
    chain, names = [], []
    link = "manipulator_tcp"
    seen = set()
    while link != "base_link":
        if link in seen or link not in by_child:
            raise ValueError("No unique base-to-TCP chain")
        seen.add(link)
        joint = by_child[link]
        link = joint.find("parent").get("link")
        name = joint.get("name")
        kind = joint.get("type")
        pose = joint.find("origin")
        xyz = np.fromstring("0 0 0" if pose is None else pose.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring("0 0 0" if pose is None else pose.get("rpy", "0 0 0"), sep=" ")
        axis = None
        if kind in ("continuous", "revolute"):
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if not np.isclose(np.linalg.norm(axis), 1.):
                raise ValueError("Non-unit URDF joint axis")
            names.append(name)
        elif kind != "fixed":
            raise ValueError(f"Unexpected joint type on the TCP chain: {kind}")
        chain.append((name, xyz, Rotation.from_euler("xyz", rpy), axis))
    if names[::-1] != JOINTS:
        raise ValueError("Arm controller and URDF joint order differ")
    return chain[::-1]


def fk(chain, names, angles):
    positions = dict(zip(names, angles, strict=True))
    if not np.isfinite(angles).all():
        raise ValueError("Non-finite joint goal")
    xyz, rotation = np.zeros(3), Rotation.identity()
    for name, offset, attitude, axis in chain:
        xyz += rotation.apply(offset)
        rotation = rotation*attitude
        if axis is not None:
            rotation = rotation*Rotation.from_rotvec(axis*positions[name])
    return [*xyz.tolist(), *rotation.as_quat().tolist()]


def planned_command(trajectory, after, before):
    candidates = [(line, q) for line, q in trajectory if after < q["sim_time_ns"] < before and
                  q["joint_names"] == JOINTS and q["positions"]]
    if len(candidates) != 1:
        raise ValueError(f"Expected one arm-only target between the second and terminal frames, got {len(candidates)}")
    return candidates[0]


def terminal_optics(frame, optics):
    _, _, late = optics
    view, = mapped([input_only(frame, None)], *late)
    mark = fit_visible(view["prob"], view["xyz"], view["roi"], view["cutoff"])
    return float(mark["offset_m"]*1000.) if mark["valid"] else None


def bank_rows(audit, optics, signed):
    grouping = {tree: name for name, group in audit["groups"].items() for tree in group}
    if audit["schema"] != CONTACT_BANK or len(grouping) != sum(map(len, audit["groups"].values())):
        raise ValueError("Use the disjoint V66 acquisition")
    commands = {}
    rows = []
    for source in audit["rows"]:
        tree, index = source["tree"], source["index"]
        row = dict(tree=tree, key=f"{source['station']}:{index:02d}", fold=source["fold"],
                   status=source["status"])
        rows.append(row)
        if grouping[tree] != source["fold"]:
            raise ValueError("Recorded tree changed its declared fold")
        if source["status"] != "usable":
            continue
        path = Path(source["receipt"]).parents[1]
        command_file, moveit = path / "arm_commands.jsonl", path / "scene/rdk/arm_moveit.yaml"
        if command_file not in commands:
            signed.update(fingerprints([command_file, moveit]))
            robot = yaml.safe_load(moveit.read_text())["/**"]["ros__parameters"]["robot_description"]
            with command_file.open(encoding="utf-8") as raw:
                commands[command_file] = list(enumerate(map(json.loads, raw), 1)), joint_chain(ET.fromstring(robot))
        sequence, chain = commands[command_file]
        early, middle, terminal = [rgbd(Path(f["path"])) for f in source["camera"]]
        if not early["stamp"] < middle["stamp"] < terminal["stamp"]:
            raise ValueError("Probe observations are not causal")
        line, command = planned_command(sequence, middle["stamp"], terminal["stamp"])
        with np.load(middle["path"], allow_pickle=False) as sample:
            names = sample["joint_names"].tolist()
            angles = sample["joints"]
            check = pose_gap(fk(chain, names, angles), middle["tcp"])
            if max(check) > 2e-6 or tuple(names[:6]) != tuple(JOINTS):
                raise ValueError("URDF FK cannot independently reproduce measured middle TCP")
        planned = fk(chain, command["joint_names"], command["positions"][-1])
        gap = pose_gap(planned, terminal["tcp"])
        if not math.isclose(source["physical_capture_limit_mm"], CORRIDOR_MM, abs_tol=.01):
            raise ValueError("Unexpected nominal pad corridor on the contact bank")
        row.update(features=endpoint.describe((early, middle), planned, middle["base"], 0., optics),
                   optical_mm=terminal_optics(terminal, optics), physical_mm=source["measured_mm"],
                   contact=source["label"] == "bilateral", allowance_mm=CORRIDOR_MM,
                   planned=planned, target_log=str(command_file), target_line=line, planned_stamp_ns=command["sim_time_ns"],
                   images=[early["path"], middle["path"]], feature_stamp_ns=middle["stamp"],
                   label_optical_image=terminal["path"], label_contact_file=source["pad_file"],
                   planned_to_reached=gap)
    return rows


def mobile_pairs(files, optics, signed):
    seen = set()
    for file in files:
        data = read(file)
        if data["schema"] != TOLERANCES:
            raise ValueError("Expected the verified pad-tolerance evidence")
        runs = {r["id"]: r for r in data["rows"]}
        for p in data["comparisons"]:
            cases = [runs[r] for r in p["attempts"]]
            context = f"{file.parent.name}:{p['tree']}:{p['bias_m']:+.6f}:{p['repeat']}"
            if context in seen or not all(r["tree"] == p["tree"] and r["bias_m"] == p["bias_m"] for r in cases):
                raise ValueError("Pair changed its registered tree or pad")
            seen.add(context)
            output = dict(context=context, tree=p["tree"], mode=p["mode"],
                          eligible=p["physical_contrast"], comparisons=p, rows=[])
            if p["physical_contrast"]:
                # Fixed order: the early observations of the lower action, independent of outcome.
                source = cases[0]
                goal = source["goal"]
                if source["trim_m"] != min(r["trim_m"] for r in cases):
                    raise ValueError("Expected the lower registered trim as the common exposure")
                directory = Path(source["run"])
                paths = [directory / f"anchor_{i}.npz" for i in range(2)]
                signed.update(fingerprints(paths))
                frames = [rgbd(f) for f in paths]
                if frames[0]["stamp"] != source["first"]["stamp"]:
                    raise ValueError("The registered early frames are from another run")
                for run in cases:
                    aim = shifted_terminal(goal["nominal"], run["trim_m"])
                    output["rows"].append(dict(
                        key=run["id"], tree=p["tree"], contact=run["contact"], retained=run["loaded"],
                        allowance_mm=CORRIDOR_MM, physical_mm=run["physical"]["relative_error_m"]*1000.,
                        optical_mm=run["optical_offset_m"]*1000., command_trim_mm=run["trim_m"]*1000.,
                        planned=aim, features=endpoint.describe(frames, aim, frames[-1]["base"],
                                                                p["bias_m"]*1000., optics)))
                output["images"] = list(map(str, paths))
            yield output


def baseline(rows, use, sigma, calibrated):
    return [physical_probability(r["features"][use] - (r["features"]["pad_mm"] if calibrated else 0.),
                                 sigma) for r in rows]


def fit_models(fit_set, folder):
    folder.mkdir()
    variants = {}
    for target in ("contact", "optical"):
        variants[target] = []
        for seed in endpoint.SEEDS:
            fitted = endpoint.train(fit_set, target, seed)
            model, mean, scale = fitted
            np.savez_compressed(folder / f"{target}_{seed}.npz", mean=mean.numpy(), scale=scale.numpy(),
                                **{key: v.detach().numpy() for key, v in model.state_dict().items()})
            variants[target].append(fitted)
    reference = np.array([r["features"]["cylinder_mm"] - r["physical_mm"] for r in fit_set])
    sigma = float(np.clip(np.sqrt(np.mean(reference**2)), .08, 2.))
    save(folder / "training.json", dict(keys=[r["key"] for r in fit_set],
                                        trees=sorted({r["tree"] for r in fit_set}),
                                        seeds=list(endpoint.SEEDS), steps=endpoint.N_STEPS, geometry_width_mm=sigma))
    return variants, sigma


def score(rows, models, sigma):
    if not rows:
        return {}
    result = dict(surface=baseline(rows, "surface_mm", sigma, False),
                  calibrated_surface=baseline(rows, "surface_mm", sigma, True),
                  calibrated_cylinder=baseline(rows, "cylinder_mm", sigma, True))
    for name, mode, calibration in (("learned_contact", "contact", True), ("learned_optical", "optical", False),
                                    ("learned_optical_calibrated", "optical", True)):
        seeds = [[r["score"] for r in endpoint.predict(rows, fit, mode, calibrated=calibration)]
                 for fit in models[mode]]
        result[name] = np.mean(seeds, axis=0).tolist()
    return result


def evaluate(rows, scores):
    target = np.array([r["contact"] for r in rows], dtype=float)
    return {k: dict(brier=float(np.mean((target - v)**2)),
                    balanced_per_tree_brier=float(np.mean([
                        np.mean((target[np.array([r["tree"] == tree for r in rows])] -
                                 np.asarray(v)[np.array([r["tree"] == tree for r in rows])])**2)
                        for tree in sorted({r["tree"] for r in rows})])))
            for k, v in scores.items()}


def rank_pair(rows, scores):
    verdict = {}
    for k, v in scores.items():
        if len(v) != 2:
            raise ValueError("Rank exactly two actions on the same image pair")
        if abs(v[0]-v[1]) <= 1e-6:
            verdict[k] = dict(outcome="tie")
        else:
            chosen = rows[int(np.argmax(v))]
            verdict[k] = dict(action=chosen["key"], outcome="contact" if chosen["contact"] else "miss")
    return verdict


def study(bank, tolerance, optics_path, out):
    torch.set_num_threads(2)
    files = [bank, optics_path, *tolerance]
    data = read(bank)
    signed = data["inputs"] | fingerprints([*files, Path(__file__), Path(endpoint.__file__)])
    for path in tolerance:
        signed.update(read(path)["inputs"])
    require_hashes(signed)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", dict(schema=endpoint.SCHEMA, inputs=signed, fold="V66 original",
         features=list(endpoint.FEATURES), seeds=list(endpoint.SEEDS),
         mobile_source="registered lower action early frames, both command alternatives, audit-only comparison",
         mobile_fit="all qualified V66 development trees except each evaluated V90 tree",
         no_live_authority=True))
    optics = load_fit(optics_path)
    rows = bank_rows(data, optics, signed)
    save(out / "causal_corpus.json", dict(inputs=signed, rows=rows))
    support = [r for r in rows if r.get("features") is not None]
    fitted = [r for r in support if r["fold"] == "train"]
    tested = [r for r in support if r["fold"] == "test"]
    models, sigma = fit_models(fitted, out / "original_train")
    tested_scores = score(tested, models, sigma)
    results, folds = [], {}
    for pair in mobile_pairs(tolerance, optics, signed):
        exposed = pair["rows"]
        if exposed and all(r["features"] is not None for r in exposed):
            train = [r for r in support if r["tree"] != pair["tree"]]
            trees = tuple(sorted({r["tree"] for r in train}))
            if trees not in folds:
                folds[trees] = fit_models(train, out / f'exclude_{pair["tree"]}')
            active, width = folds[trees]
            scores = score(exposed, active, width)
            pair.update(predictions=scores, decisions=rank_pair(exposed, scores),
                        training_trees=list(trees))
        results.append(pair)
    counts = {}
    for fold in data["groups"]:
        group = [r for r in rows if r["fold"] == fold]
        counts[fold] = Counter(r["status"] for r in group) | Counter(
            early_supported=sum(r.get("features") is not None for r in group),
            signed_optical_supported=sum(r.get("features") is not None and r.get("optical_mm") is not None
                                         for r in group))
    require_hashes(signed)
    methods = list(tested_scores)
    rank = {k: Counter(p.get("decisions", {}).get(k, {}).get("outcome", "unavailable") for p in results
                       if p["eligible"]) for k in methods}
    save(out / "verified_preclose_training.json", dict(
        schema=endpoint.SCHEMA, inputs=signed, counts=counts, rows=rows, test_keys=[r["key"] for r in tested],
        test_scores=tested_scores, test_metrics=evaluate(tested, tested_scores), pairs=results, rank=rank,
        scope="Preterminal diagnostic replay on prior development trees, not an independent orchard or online claim. "
              "Non-actuated actions have no contact label. V65 is not opened. No runtime authority."))
    print(json.dumps(dict(counts=counts, rank=rank, test=evaluate(tested, tested_scores))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("bank", "optics", "output"):
        p.add_argument("--" + argument, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--tolerance", type=lambda s: Path(s).resolve(), action="append", required=True)
    args = p.parse_args()
    study(args.bank, args.tolerance, args.optics, args.output)
