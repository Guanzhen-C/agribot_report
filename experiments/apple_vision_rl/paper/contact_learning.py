"""Forecast persistent stem contact from sensor data recorded before closure ends."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .catalog import file_hash
from .contact_capture import SCHEMA
from .contact_protocol import CLOSE_M, COMMAND_LEAD_SEC, OPEN_M, RAMP_SEC, contact_label, relative
from .joint_stations import read, save


LABELS = {"bilateral": 1, "partial": 0, "empty": 0, "other_contact": 0}
MODES = ("snapshot", "shuffled", "joint_ordered", "vision_ordered", "ordered", "ordered_paired")
SEEDS = (204, 473, 1063)
LAST_INPUT_SEC = .85
MIN_FRAMES = 4


def cells(arr):
    h, w = arr.shape[:2]
    return [part for row in np.array_split(arr[h//4:3*h//4, w//4:3*w//4], 3, axis=0)
            for part in np.array_split(row, 3, axis=1)]


def observations(archive, origin, occluded=False):
    rgb, depth = archive["rgb"][:MIN_FRAMES], archive["depth_m"][:MIN_FRAMES]
    stamps, joint_ns = archive["camera_ns"][:MIN_FRAMES], archive["joint_at_frame_ns"][:MIN_FRAMES]
    joints = archive["joints_at_frame"][:MIN_FRAMES, -2:]
    if (len(rgb) != MIN_FRAMES or rgb.shape[:3] != depth.shape or not np.isfinite(joints).all() or
            np.max(stamps[-1]) > origin+LAST_INPUT_SEC*1e9 or relative(stamps[0, 1], origin) > .01 or
            not np.all(np.diff(stamps[:, 1]) > 0) or np.any(joint_ns > stamps[:, 1]) or np.any(
                stamps[:, 1]-joint_ns > .11e9)):
        raise ValueError("Native wrist and joint data are not causal at the frozen forecast deadline")
    collected, gaps = [], []
    for image, ranges, gap, stamp in zip(rgb, depth, joints, joint_ns, strict=True):
        rgb_summary = [v for part in cells(image) for v in part.mean(axis=(0, 1))/255.]
        depth_summary = []
        for part in cells(ranges):
            valid = (part > .015) & (part < .8)
            depth_summary.extend([float(valid.mean()), float(np.mean(part[valid])) if valid.any() else 0.])
        frame = np.asarray([*rgb_summary, *depth_summary]) if not occluded else np.zeros(len(rgb_summary)+len(depth_summary))
        fraction = float(np.clip((relative(stamp, origin)-COMMAND_LEAD_SEC)/RAMP_SEC, 0., 1.))
        nominal = OPEN_M+(CLOSE_M-OPEN_M)*fraction
        gaps.append(gap-nominal)
        collected.append(np.r_[frame, gap, gap-nominal])
    return np.asarray(collected, dtype=np.float32), float(min(gaps[-1]))


def load_data(root):
    source = root/"protocol.json"
    plan = read(source)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("The frozen closure protocol changed")
    cohorts = {name: [] for name in plan["groups"]}
    counts, hashes = {}, {str(source): file_hash(source)}
    for name, trees in plan["groups"].items():
        if set(trees).intersection(t for key, others in plan["groups"].items() if name != key for t in others):
            raise ValueError("Tree IDs overlap between training, calibration and test")
        counts[name] = Counter()
    for job in plan["jobs"]:
        split = job["split"]
        path = root/"attempts"/f"{job['id']}.json"
        result = read(path)
        if result["job"] != job or job["tree"] not in plan["groups"][split]:
            raise ValueError("An attempt differs from the frozen assignment")
        hashes[str(path)] = file_hash(path)
        counts[split]["scheduled_stations"] += 1
        counts[split]["finished_stations"] += result["exit_code"] == 0
        counts[split]["unmeasured"] += len(plan["expected_offsets_mm"])-len(result["trials"])
        for trial in result["trials"]:
            code = trial["label"]
            counts[split][code] += 1
            if code not in LABELS:
                continue
            provenance = trial["source_sha256"]
            if (any(file_hash(Path(p)) != sha for p, sha in provenance.items()) or
                    trial["site"] != job["site"] or trial["offset_mm"] != plan["expected_offsets_mm"][trial["index"]] or
                    trial["socket_drift_m"] > .003):
                raise ValueError("A measured close or the original sensor file changed")
            hashes.update(provenance)
            raw = read(Path(trial["sensor_file"]))
            if contact_label(raw["contacts"], raw["command_ns"], raw["model"])["label"] != code:
                raise ValueError("Recorded label does not follow the native finger sensor stream")
            with np.load(trial["wrist_file"], allow_pickle=False) as archive:
                if not np.array_equal(raw["camera_ns"], archive["camera_ns"]):
                    raise ValueError("Original synchronized camera stamps disagree")
                try:
                    if trial["camera_error"]:
                        raise ValueError(trial["camera_error"])
                    features, jaw = observations(archive, raw["command_ns"])
                    masked, _ = observations(archive, raw["command_ns"], True)
                except ValueError:
                    counts[split]["forecast_unusable"] += 1
                    continue
            cohorts[split].append(dict(id=f"{job['id']}:{trial['index']}", tree=job["tree"], station=job["id"],
                                     variant=job["variant"], label=code, wanted=LABELS[code], jaw=jaw,
                                     features=features, masked=masked))
    return cohorts, counts, hashes


def matrix(rows, mode, seed, key):
    features = np.stack([r[key] for r in rows])
    if mode == "joint_ordered":
        features[..., :-4] = 0.
    elif mode == "vision_ordered":
        features[..., -4:] = 0.
    last = features[:, -1, :]
    history = features[:, :-1]-last[:, None, :]
    if mode == "snapshot":
        history.fill(0.)
    elif mode == "shuffled":
        for row, r in zip(history, rows, strict=True):
            salt = int.from_bytes(hashlib.sha256(f"{seed}:{r['id']}".encode()).digest()[:8], "big")
            order = np.random.default_rng(salt).permutation(len(row))
            row[:] = row[order if not np.array_equal(order, np.arange(len(row))) else [1, 2, 0]]
    return np.c_[last, history.reshape((len(rows), -1))].astype(np.float32)


def comparable(rows):
    return [(i, j) for i, a in enumerate(rows) for j, b in enumerate(rows)
            if a["station"] == b["station"] and a["wanted"] == 1 and b["wanted"] == 0]


def fit(train, mode, seed):
    torch.manual_seed(seed)
    x = matrix(train, mode, seed, "features")
    median, sigma = np.median(x, axis=0), np.maximum(np.std(x, axis=0), 1e-4)
    xi = torch.from_numpy((x-median)/sigma)
    wanted = torch.tensor([r["wanted"] for r in train], dtype=torch.float32)
    groups = Counter((r["tree"], r["wanted"]) for r in train)
    weights = torch.tensor([1./groups[(r["tree"], r["wanted"])] for r in train], dtype=torch.float32)
    pairs = comparable(train)
    plus, minus = zip(*pairs, strict=True) if pairs else ([], [])
    model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.1)
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xi).flatten()
        error = nn.functional.binary_cross_entropy_with_logits(logits, wanted, weight=weights/weights.mean())
        if mode == "ordered_paired" and plus:
            error += .35*nn.functional.softplus(.6-(logits[list(plus)]-logits[list(minus)])).mean()
        error.backward()
        optimizer.step()
    return model.eval(), median, sigma


def infer(model, mean, sd, rows, mode, seed, key):
    with torch.no_grad():
        return model(torch.from_numpy((matrix(rows, mode, seed, key)-mean)/sd)).flatten().sigmoid().numpy()


def cutoff(rows, scores, default):
    false = [float(s) for row, s in zip(rows, scores, strict=True) if row["wanted"] == 0]
    if not false:
        raise ValueError("A threshold requires actual negative calibration examples")
    return max(default, float(np.nextafter(max(false), np.inf)))


def metrics(rows, scores, threshold):
    traces = [dict(id=r["id"], tree=r["tree"], actual=r["label"], positive=bool(r["wanted"]),
                   result=float(value), authorize=float(value) >= threshold)
              for r, value in zip(rows, scores, strict=True)]
    pairs = comparable(rows)
    ranking = [(float(scores[a] > scores[b])+.5*float(scores[a] == scores[b])) for a, b in pairs]
    return dict(total=len(traces), positives=sum(x["positive"] for x in traces),
                authorize_positive=sum(x["authorize"] and x["positive"] for x in traces),
                authorize_negative=sum(x["authorize"] and not x["positive"] for x in traces),
                within_station_pairs=len(ranking), within_station_accuracy=float(np.mean(ranking)) if ranking else None,
                traces=traces)


def analysis_plan(root):
    source = root/"protocol.json"
    return dict(capture=str(root), capture_protocol_sha256=file_hash(source),
                analysis_file_sha256=file_hash(Path(__file__)), modes=MODES, seeds=SEEDS,
                latest_input_sec=LAST_INPUT_SEC,
                gate="Maximum calibration-negative score excluded; test labels do not choose the threshold.",
                endpoints=("positive authorizations", "negative authorizations", "matched within-station ranking"))


def run(args):
    registered = analysis_plan(args.capture.resolve())
    if args.register:
        save(args.output, registered)
        print(json.dumps(dict(registered=True, output=str(args.output))), flush=True)
        return
    if args.plan is None or read(args.plan) != json.loads(json.dumps(registered)):
        raise ValueError("Declare the analysis before evaluation; the registered protocol or evaluator changed")
    cohorts, counts, hashes = load_data(args.capture.resolve())
    hashes[str(args.plan.resolve())] = file_hash(args.plan)
    scope = dict(forecast_no_later_sec=LAST_INPUT_SEC, source_counts=counts, inputs=hashes,
                 purpose="Offline replay at fixed time before closure completes. No actuator or VLA policy change.")
    print(json.dumps(dict(study_counts=counts)), flush=True)
    if any({r["wanted"] for r in cohorts[part]} != {0, 1} for part in ("train", "calibration", "test")):
        save(args.output, scope | dict(status="insufficient_label_support",
             eligible_counts={k: dict(Counter(r["label"] for r in v)) for k, v in cohorts.items()}))
        return
    torch.set_num_threads(2)
    train, calibration, test = (cohorts[x] for x in ("train", "calibration", "test"))
    results = {}
    threshold = cutoff(calibration, [r["jaw"] for r in calibration], 0.)
    results["jaw_rule"] = dict(threshold=threshold, test=metrics(test, [r["jaw"] for r in test], threshold))
    for mode in MODES:
        models = []
        for seed in SEEDS:
            model, mean, sd = fit(train, mode, seed)
            path = args.output.with_name(f"{args.output.stem}_{mode}_{seed}.npz")
            with path.open("xb") as stream:
                np.savez_compressed(stream, mean=mean, sd=sd, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
            expected = infer(model, mean, sd, calibration, mode, seed, "features")
            chosen = cutoff(calibration, expected, .5)
            scored = {stress: metrics(test, infer(model, mean, sd, test, mode, seed, key), chosen)
                      for stress, key in (("native", "features"), ("masked_camera", "masked"))}
            models.append(dict(seed=seed, threshold=chosen, calibration=metrics(calibration, expected, chosen),
                               weights=str(path), weights_sha256=file_hash(path), **scored))
        results[mode] = models
    save(args.output, scope | dict(status="complete", modes=results))
    for mode in MODES:
        print(json.dumps(dict(mode=mode, scores=[{k: row["native"][k] for k in (
            "total", "positives", "authorize_positive", "authorize_negative", "within_station_accuracy")}
            for row in results[mode]])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register", action="store_true")
    group.add_argument("--plan", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
