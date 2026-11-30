"""Forecast contact with a missing terminal mask without treating it as approval."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_contact_value as head
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_bank import SCHEMA as BANK
from .orchard_contact_value_evidence import paired
from .stem_axis import STEM_RADIUS_M
from .stem_transport import line_at, persistent


SCHEMA = "two-views-with-unsegmented-depth-contact-risk-v67"
MODE = "anchor_risk"
GEOMETRY = "two_anchor_geometry"


def surface(last, axis):
    xyz = last["xyz"][last["roi"]]
    a, b = np.asarray(axis)
    direction = (b-a)/np.linalg.norm(b-a)
    delta = xyz-a
    r = np.linalg.norm(delta-(delta@direction)[:, None]*direction, axis=1)
    profile, n = [], 0
    for lo, hi in zip(head.SLABS_M[:-1], head.SLABS_M[1:], strict=True):
        here = (xyz[:, 0] >= lo) & (xyz[:, 0] < hi)
        in_tube = here & (r < STEM_RADIUS_M+.003)
        on_surface = in_tube & (np.abs(r-STEM_RADIUS_M) < .00085)
        total, nearby, count = (int(m.sum()) for m in (here, in_tube, on_surface))
        n += count
        if nearby:
            y = xyz[in_tube, 1]-(a[1]+(xyz[in_tube, 0]-a[0])*direction[1]/direction[0])
            bias_mm = 1000*float(np.median(y))
            radial_error = 1000*float(np.median(np.abs(r[in_tube]-STEM_RADIUS_M)))
        else:
            bias_mm = radial_error = 0.
        profile.extend([np.log1p(total)*.3, np.log1p(nearby)*.3, count/max(1, nearby), bias_mm, radial_error])
    return profile, n


def describe(frames, optics):
    early, middle, last = [head.rgbd(Path(p)) for p in frames]
    depth = head.FULL_M-head.progress(early, middle)
    results = dict(baselines={GEOMETRY:None}, networks={}, terminal_mask=False, raw_points=0)
    if not .018 <= depth < head.FULL_M:
        return results
    network, cutoff, terminal = optics
    observed = head.mapped([head.input_only(early, head.FULL_M), head.input_only(middle, depth)], network, cutoff)
    current, = head.mapped([head.input_only(last, None)], *terminal)
    stages = [head.sensed(v, cutoff) for v in observed]
    prior = persistent(stages, current, fragment=False)
    if not prior["valid"]:
        return results
    old = head.choose_pair(stages, current)
    center = 1000*prior["offset_m"]
    z = line_at(prior["axis"], 0.)[2]
    raw, points = surface(current, prior["axis"])
    profile = []
    for v in observed:
        part, _ = head.slabs(v, current)
        profile.extend(part)
    agreement = np.ptp(prior["transported_offsets_m"])*1000
    x = [*profile, *raw, center, 1000*(z-head.TCP[2]), agreement, float(old["valid"])]
    return dict(baselines={GEOMETRY:center}, networks={MODE:dict(x=x, prior_mm=center)},
                terminal_mask=bool(old["valid"]), raw_points=points)


def evaluate(corpus, previous, optics_path, output):
    data, baseline = map(read, (corpus, previous))
    if (data["schema"] != BANK or baseline["schema"] != head.SCHEMA or
            baseline["inputs"].get(str(corpus)) != fingerprints([corpus])[str(corpus)] or
            baseline["inputs"].get(str(optics_path)) != fingerprints([optics_path])[str(optics_path)]):
        raise ValueError("Reuse the same signed raw exposures and optical checkpoint")
    sig = data["inputs"] | baseline["inputs"] | fingerprints([corpus, previous, optics_path, Path(__file__)])
    require_hashes(sig)
    torch.set_num_threads(2)
    model = head.load_fit(optics_path)
    groups = {k:[] for k in data["groups"]}
    taken = {t:k for k, v in data["groups"].items() for t in v}
    if len(taken) != sum(map(len, data["groups"].values())):
        raise ValueError("Stay disjoint by tree")
    for row in data["rows"]:
        if row["status"] != "usable":
            continue
        if taken[row["tree"]] != row["fold"]:
            raise ValueError("A previously scheduled probe changed its test fold")
        features = describe([f["path"] for f in row["camera"]], model)
        groups[row["fold"]].append(row | dict(key=f'{row["station"]}:{row["index"]:02d}', features=features))
    output.mkdir(parents=True, exist_ok=False)
    measurements = output/"features.json"
    save(measurements, dict(inputs=sig, groups=groups))
    fit, cal, test = (groups[k] for k in ("train", "calibration", "test"))

    def score(calibration, evaluated):
        cut = head.calibrate(cal, calibration)
        return dict(threshold=cut, calibration=head.statistics(cal, calibration, cut),
                    test=head.statistics(test, evaluated, cut))

    sigma = head.analytic_scale(fit, GEOMETRY)
    geom = score(head.analytic(cal, GEOMETRY, sigma), head.analytic(test, GEOMETRY, sigma))
    controls = {GEOMETRY:geom, "late_mask_guarded":baseline["results"]["paired_surface"]}
    scores = []
    for seed in head.SEEDS:
        weights = head.train(fit, MODE, seed)
        if weights is None:
            continue
        m, a, b = weights
        file = output/f"{MODE}_{seed}.npz"
        np.savez_compressed(file, mean=a, scale=b, **{k:v.detach().numpy() for k, v in m.state_dict().items()})
        sig |= fingerprints([file])
        result = score(head.infer(cal, MODE, weights), head.infer(test, MODE, weights))
        scores.append(result | dict(seed=seed, checkpoint=str(file),
                     paired_to_geometry=paired(geom["test"], result["test"])))
    save(output/"scores.json", dict(schema=SCHEMA, inputs=sig | fingerprints([measurements]),
         controls=controls, learned=scores, counts=data["counts"],
         scope="Post-diagnostic development replay, not a new untouched test. No closing authority. "
               "The comparison must include the same analytic two-anchor variant to isolate learning."))
    def short(x):
        return {k:x["test"][k] for k in ("supported", "positives", "true_admissions", "false_admissions",
                                        "centered_mae_mm", "brier")}
    print(json.dumps(dict(controls={k:short(x) for k,x in controls.items()}, trained=[short(x) for x in scores])),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "previous", "optics", "output"):
        p.add_argument("--"+k, required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    evaluate(a.corpus, a.previous, a.optics, a.output)
