"""Replay independent wrist fragments against a physical cylinder, never command motion."""

import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import orchard_preclose_contact_study as archive
from . import orchard_preclose_contact as endpoint
from . import orchard_radius_holdout as early
from . import stem_transport as transport
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "fragment-supported-visibility-replay-v133"
STRICT, TRIMMED, ANCHORED = "two_axes", "robust_slabs", "anchor_two_surfaces"
METHODS = (STRICT, TRIMMED, ANCHORED)
VIEW_NAMES = ("short", "long")
INLIER_M = .0022
MIN_FRACTION = .75


def slabs(frame, cutoff):
    xyz, mask = frame["xyz"], frame["prob"]
    good = frame["roi"] & np.isfinite(mask) & (mask >= cutoff)
    groups = [xyz[good & (xyz[..., 0] >= lo) & (xyz[..., 0] < hi)]
              for lo, hi in zip(transport.STRIPS[:-1], transport.STRIPS[1:], strict=True)]
    return np.array([np.median(q, axis=0) for q in groups
                    if len(q) >= 11 and np.ptp(q[:, 1]) < .009 and np.ptp(q[:, 2]) < .012])


def robust_axis(points):
    """Require the same physical strip span and residual after deterministic consensus."""
    if len(points) < 4 or np.ptp(points[:, 0]) < transport.MIN_SPAN_M:
        return None
    needed = max(4, math.ceil(MIN_FRACTION * len(points)))
    results = []
    for a, b in combinations(points, 2):
        dx = b[0] - a[0]
        if dx < transport.MIN_SPAN_M:
            continue
        slope = (b[1:] - a[1:]) / dx
        if np.abs(slope).max() > .68:
            continue
        error = np.linalg.norm(points[:, 1:] - a[1:] - (points[:, 0, None] - a[0]) * slope, axis=1)
        i = error <= INLIER_M
        if i.sum() < needed or np.ptp(points[i, 0]) < transport.MIN_SPAN_M:
            continue
        pts = points[i]
        slope, intercept = np.polyfit(pts[:, 0], pts[:, 1:], 1)
        residual = np.linalg.norm(pts[:, 1:] - intercept - pts[:, 0, None]*slope, axis=1)
        if max(residual) > INLIER_M or max(abs(slope)) > .68 or abs(intercept[0]) > .017:
            continue
        xs = np.array([pts[0, 0], pts[-1, 0]])
        line = np.column_stack((xs, xs[:, None]*slope + intercept))
        results.append(((-int(i.sum()), float(np.mean(residual ** 2))), line))
    return min(results, key=lambda r: r[0])[1] if results else None


def fit_profile(groups, seed):
    good = []
    for radius in early.GRID_MM:
        result = endpoint.cylinder.solve(groups, seed, radius / 1000.)
        if not result["valid"]:
            continue
        views = result["fit"]
        loss = float(np.mean([r["median_mm"] ** 2 + .15*(1.-r["in_band"]/r["n"]) for r in views]))
        good.append(dict(radius_mm=radius, center_mm=result["offset_m"]*1000., loss=loss,
                         fit=views, normal_support=result["normal_support"]))
    return sorted(good, key=lambda r: (r["loss"], r["radius_mm"]))


def evaluate(frames, planned, base, optics):
    a, b = frames
    dist = [endpoint.stand_off(f, planned, base) for f in frames]
    if (not 0 < b["stamp"] - a["stamp"] <= 8_000_000_000 or endpoint.pose_gap(a["tcp"], b["tcp"])[0] < .012 or
            any(endpoint.pose_gap(f["base"], base)[0] > .008 or endpoint.pose_gap(f["base"], base)[1] > .03 for f in frames) or
            any(not .018 <= d <= .087 for d in dist)):
        return dict(available={k: None for k in METHODS}, reason="original freshness, baseline or pose rule")
    net, cutoff, _ = optics
    raw = endpoint.cylinder.mapped([endpoint.prior.input_only(f, d) for f, d in zip(frames, dist, strict=True)], net, cutoff)
    observed = [endpoint.prior.sensed(f, cutoff) for f in raw]
    centers = [slabs(f, cutoff) for f in raw]
    masks = {}
    original_axes = [r["axis"] if r else None for r in observed]
    for method in METHODS:
        axes = original_axes.copy()
        if method == TRIMMED:
            axes[:] = [a if a is not None else robust_axis(p) for a, p in zip(axes, centers, strict=True)]
        if all(a is not None for a in axes):
            use = (0, 1)
        elif method == ANCHORED and axes[0] is not None:
            use = (0,)
        else:
            masks[method] = None
            continue
        try:
            lines = [transport.frame_transform(axes[i], raw[i]["tcp"], raw[i]["base"], planned, base) for i in use]
            hits = np.stack([[transport.line_at(ax, x) for x in (-.01, .005)] for ax in lines])
            if len(hits) == 2 and abs(hits[0, :, 1]-hits[1, :, 1]).max() > transport.MAX_CHANGE_M:
                masks[method] = None
                continue
            seed = hits.mean(0)
            groups = [endpoint.cylinder.samples(f, dict(tcp=planned, base=base), seed) for f in raw]
            profile = fit_profile(groups, seed)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            profile = []
        if not profile:
            masks[method] = None
            continue
        best = profile[0]
        second = profile[1]["loss"] if len(profile) > 1 else best["loss"] + 1.
        x = [float(abs(dist[0] - dist[1])*1000.), float(len(use)), best["radius_mm"], best["normal_support"],
             second-best["loss"], float(np.ptp([p["radius_mm"] for p in profile]))]
        x += [math.log1p(q["n"]) for q in best["fit"]] + [q["in_band"]/q["n"] for q in best["fit"]]
        x += [q["median_mm"] for q in best["fit"]]
        masks[method] = dict(geometry=best, profile=profile, x=x, full_axes=len(use))
    return dict(available=masks, original_axes=[r is not None for r in observed], slabs=[len(p) for p in centers])


def run(banks, optics, output):
    torch.set_num_threads(2)
    allowed = {early.envelope.dense.SCHEMA, early.cross.SCHEMA, early.cross.base.pair.STUDY}
    data = [read(p) for p in banks]
    if {a["schema"] for a in data} != allowed or len(data) != len(allowed):
        raise ValueError("Use the complete two-view physical training and size-contrast banks")
    signed = fingerprints([*banks, optics, Path(__file__), Path(endpoint.__file__), Path(transport.__file__)])
    for a in data:
        signed |= a["inputs"]
    require_hashes(signed)
    output.mkdir(exist_ok=False, parents=True)
    plan = output / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, methods=METHODS, grid_mm=early.GRID_MM,
                    min_slab_fraction=MIN_FRACTION, slab_residual_m=INLIER_M,
                    scope="Offline only. Use the unchanged physically witnessed label once per original closure. "
                          "Every method sees the same causal image pairs and observed robot coordinates."))
    model = archive.load_fit(optics)
    rows, ids = [], set()
    for bank in data:
        for r in bank["rows"]:
            if r["status"] != "usable" or r["key"] in ids or type(r["contact"]) is not bool:
                raise ValueError("Only use the original complete, uniquely labelled closures from this bank")
            ids.add(r["key"])
            first, middle = [archive.rgbd(Path(f["path"])) for f in r["camera"][:2]]
            short = archive.rgbd(Path(r["short_view"]["path"]))
            profiles = {k: evaluate((first, f), r["planned"], r["camera"][1]["base"], model)
                        for k, f in zip(VIEW_NAMES, (short, middle), strict=True)}
            legacy_supported = all(r["features_by_baseline"].values())
            for name in VIEW_NAMES:
                if (profiles[name].get("original_axes") == [True, True]) != bool(r["features_by_baseline"][name]):
                    raise ValueError("Replayed frames do not preserve the known two-axis visibility evidence")
            rows.append(dict(key=r["key"], tree=r["tree"], physical_mm=r["physical_mm"], contact=r["contact"],
                             source=bank["schema"], legacy_supported=legacy_supported, profiles=profiles))
    counts = {k: dict(Counter(sum(r["profiles"][n]["available"][k] is not None for n in VIEW_NAMES) for r in rows))
              for k in METHODS}
    signed |= fingerprints([plan])
    require_hashes(signed)
    save(output / "verified_profiles.json", dict(schema=SCHEMA, inputs=signed, rows=rows, counts=counts,
         scope="Two measured frames still required for a fitted shape. Methods differ in how they use fragments "
               "from an imperfect independent axis. No runtime safety gate is modified."))
    print(json.dumps(dict(probes=len(rows), supported_views_per_probe=counts,
          weak={r["key"]: {k: [r["profiles"][n]["available"][k] is not None for n in VIEW_NAMES] for k in METHODS}
                for r in rows if not r["legacy_supported"]})), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", action="append", required=True, type=lambda x: Path(x).resolve())
    p.add_argument("--optics", required=True, type=lambda x: Path(x).resolve())
    p.add_argument("--output", required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    run(a.bank, a.optics, a.output)
