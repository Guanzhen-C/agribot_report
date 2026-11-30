"""Fit development models and audit a diagnostic pilot, separate from the reserved test."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .catalog import file_hash
from .contact_learning import LABELS, MODES, SEEDS, cutoff, fit, infer, load_data, metrics, observations
from .contact_protocol import contact_label
from .joint_stations import read, save


def run(args):
    root = args.capture.resolve()
    cohorts, counts, inputs = load_data(root)
    study = read(root/"protocol.json")
    formal = root/"forecast.json"
    if read(formal)["status"] != "insufficient_label_support":
        raise ValueError("Pilot replay is reserved for a development-only diagnostic")
    inputs[str(formal)] = file_hash(formal)
    pilot = args.pilot.resolve()/"probe_summary.json"
    cases = read(pilot)
    catalog = read(Path(study["catalogue"]))
    tree, = [s["tree"] for s in catalog["sites"] if s["site"] == cases["site"]]
    if any(tree in trees for trees in study["groups"].values()):
        raise ValueError("Diagnostic pilot overlaps the frozen cohorts")
    inputs[str(pilot)] = file_hash(pilot)
    test = []
    for trial in cases["trials"]:
        if trial["label"] not in LABELS or trial.get("camera_error"):
            continue
        hashes = trial["source_sha256"]
        if any(file_hash(Path(p)) != sha for p, sha in hashes.items()):
            raise ValueError("The original pilot evidence changed")
        inputs.update(hashes)
        sensor = read(Path(trial["sensor_file"]))
        code = contact_label(sensor["contacts"], sensor["command_ns"], sensor["model"])["label"]
        if code != trial["label"]:
            raise ValueError("Pilot label does not match sensor records")
        with np.load(trial["wrist_file"], allow_pickle=False) as frames:
            data, jaw = observations(frames, sensor["command_ns"])
        test.append(dict(id=f"pilot:{trial['index']}", tree=tree, station=cases["site"],
                         label=code, wanted=LABELS[code], features=data, jaw=jaw))
    train, calibration = cohorts["train"], cohorts["calibration"]
    if any({r["wanted"] for r in group} != {0, 1} for group in (train, calibration, test)):
        raise ValueError("A diagnostic group does not contain positive and negative observations")
    torch.set_num_threads(2)
    threshold = cutoff(calibration, [r["jaw"] for r in calibration], 0.)
    results = dict(jaw_rule=dict(threshold=threshold, pilot=metrics(test, [r["jaw"] for r in test], threshold)))
    for mode in MODES:
        results[mode] = []
        for seed in SEEDS:
            model, mean, scale = fit(train, mode, seed)
            weights = args.output.with_name(f"{args.output.stem}_{mode}_{seed}.npz")
            with weights.open("xb") as stream:
                np.savez_compressed(stream, mean=mean, sd=scale, **{k: v.detach().numpy()
                                    for k, v in model.state_dict().items()})
            cal_pred = infer(model, mean, scale, calibration, mode, seed, "features")
            threshold = cutoff(calibration, cal_pred, .5)
            replay = metrics(test, infer(model, mean, scale, test, mode, seed, "features"), threshold)
            results[mode].append(dict(seed=seed, threshold=threshold, pilot=replay,
                                      calibration=metrics(calibration, cal_pred, threshold),
                                      weights=str(weights.resolve()), weights_sha256=file_hash(weights)))
        print(json.dumps(dict(mode=mode, pilot=[(x["pilot"]["authorize_positive"], x["pilot"]["authorize_negative"],
                          x["pilot"]["within_station_accuracy"]) for x in results[mode]])), flush=True)
    save(args.output, dict(status="development_only", pilot_tree=tree, modes=results, frozen_counts=counts,
         training_labels=Counter(r["label"] for r in train), calibration_labels=Counter(r["label"] for r in calibration),
         pilot_labels=Counter(r["label"] for r in test), source_inputs=inputs,
         scope="The pilot informed collector development. These are not independent held-out outcomes or active authorizations."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "pilot", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
