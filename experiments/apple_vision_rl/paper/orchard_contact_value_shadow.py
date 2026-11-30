"""Replay the stationary contact head on signed mobile episodes without changing control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_contact_value import Clearance, MODES, SCHEMA, infer, sensor_features
from .orchard_cylindrical_center import load_fit


def checkpoint(path):
    with np.load(path, allow_pickle=False) as files:
        mean, scale = files["mean"].copy(), files["scale"].copy()
        model = Clearance(len(mean))
        model.load_state_dict({k:torch.from_numpy(files[k].copy()) for k in model.state_dict()})
    return model.eval(), mean, scale


def run(scores, optics_path, closures, output):
    torch.set_num_threads(2)
    fit = read(scores)
    if fit["schema"] != SCHEMA:
        raise ValueError("Load the sealed, stationary-only contact head")
    inputs = fit["inputs"] | fingerprints([scores, optics_path, Path(__file__)])
    if fit["inputs"].get(str(optics_path)) != inputs[str(optics_path)]:
        raise ValueError("Do not change the frozen wrist segmentation heads for a transfer check")
    require_hashes(inputs)
    networks = {mode:[(e["seed"], e["threshold"], checkpoint(Path(e["checkpoint"])))
                      for e in fit["results"][mode]] for mode in MODES}
    optics = load_fit(optics_path)
    rows = []
    for path in closures:
        proof = read(path)
        require_hashes(proof["inputs"])
        inputs |= proof["inputs"] | fingerprints([path])
        for case in proof["rows"]:
            if case["status"] != "measured":
                continue
            result = dict(source=str(path), case=case["id"], verified_full_task=case["full_task"],
                          native_bilateral=case["native_bilateral"],
                          measured_mm=1000*case["measured"]["pre_ramp"]["intercept_m"][1])
            raw = Path(case["raw"]).with_name("harvest.json")
            if str(raw) not in proof["inputs"]:
                raise ValueError("Need the actual fresh-anchor and jaw events")
            events = read(raw)["events"]
            extracted = [unique(events, "guarded_fresh_anchor_observed", index=i, detected=True) for i in range(2)]
            if any(q is None for q in extracted):
                rows.append(result | dict(status="missing_two_fresh_anchors"))
                continue
            frames = [q["frame"] for q in extracted] + [case["observation"]]
            if any(p not in proof["inputs"] for p in frames):
                raise ValueError("A mobile sensor frame is not independently signed")
            # The fitted collector assumed a 75 mm early view; log the shift instead
            # of adapting the weights or claiming matched acquisition.
            result["actual_anchor_distances_m"] = [q["distance_m"] for q in extracted]
            features = sensor_features(frames, optics)
            if features is None:
                rows.append(result | dict(status="phase_inputs_unavailable", frames=frames))
                continue
            row = dict(key="shadow", features=features)
            predictions = {}
            for mode, heads in networks.items():
                p = []
                for seed, threshold, model in heads:
                    v = infer([row], mode, model).get("shadow")
                    p.append(dict(seed=seed, prediction=v, threshold=threshold,
                                  would_admit=bool(v is not None and threshold is not None and v["p"] >= threshold)))
                predictions[mode] = p
            rows.append(result | dict(status="predicted", frames=frames, estimates=features["baselines"],
                                      optical_veto=features["optical_veto"], predictions=predictions))
    require_hashes(inputs)
    save(output, dict(inputs=inputs, rows=rows, scope="Read-only transfer probe on known driven diagnostics. "
         "Uses unchanged scheduled phase model, not new contact labels or a mobile policy improvement."))
    print(json.dumps([{k:r[k] for k in ("case", "status", "native_bilateral", "verified_full_task")} for r in rows]),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "optics", "output"):
        p.add_argument("--"+k, required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--closures", required=True, action="append", type=lambda v: Path(v).resolve())
    a = p.parse_args()
    run(a.scores, a.optics, a.closures, a.output)
