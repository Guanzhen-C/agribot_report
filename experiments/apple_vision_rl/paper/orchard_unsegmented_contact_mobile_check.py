"""Check the actual fitted contact head on frozen mobile episodes as read-only evidence."""

import argparse
import json
from pathlib import Path

import torch

from . import orchard_unsegmented_contact_value as model
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import infer
from .orchard_contact_value_shadow import checkpoint
from .orchard_cylindrical_center import load_fit


def replay(source, weights, optics, output):
    mobile, fit = map(read, (source, weights))
    current = fingerprints([source, weights, optics, Path(__file__)])
    if fit["schema"] != model.SCHEMA or fit["inputs"].get(str(optics)) != current[str(optics)]:
        raise ValueError("Require the fitted missing-mask policy with the same segmentation")
    signed = mobile["inputs"] | fit["inputs"] | current
    require_hashes(signed)
    torch.set_num_threads(2)
    sensor = load_fit(optics)
    nets = [(a["seed"], a["threshold"], checkpoint(Path(a["checkpoint"]))) for a in fit["learned"]]
    if not nets:
        raise ValueError("There are no learned heads to replay")
    rows = []
    for row in mobile["rows"]:
        context = {k:row[k] for k in ("source","case","native_bilateral","verified_full_task","measured_mm")}
        if row["status"] != "predicted":
            rows.append(context | dict(status=row["status"]))
            continue
        frames = row["frames"]
        if any(p not in mobile["inputs"] for p in frames):
            raise ValueError("The physical input was not fingerprinted with the mobile episode")
        features = model.describe(frames, sensor)
        entry = dict(key="only", features=features)
        learned = []
        for seed, gate, tensors in nets:
            p = infer([entry], model.MODE, tensors).get("only")
            learned.append(dict(seed=seed, prediction=p, threshold=gate,
                                would_admit=p is not None and gate is not None and p["p"] >= gate))
        rows.append(context | dict(status="read_only", frames=frames, learned=learned,
             observations=row["actual_anchor_distances_m"], previous_sensor_estimates=row["estimates"],
             raw_support=features["raw_points"], two_anchor_mm=features["baselines"][model.GEOMETRY]))
    save(output, dict(inputs=signed, rows=rows, scope="Fitted contact forecasts from original mobile images at "
         "known diagnostic parks. No authority to close, no new live action, no independent test split."))
    print(json.dumps([dict(case=x["case"], bilateral=x["native_bilateral"],
                           decision=[r["would_admit"] for r in x.get("learned",[])]) for x in rows]), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "optics", "output"):
        p.add_argument("--"+name, required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    replay(a.source, a.weights, a.optics, a.output)
