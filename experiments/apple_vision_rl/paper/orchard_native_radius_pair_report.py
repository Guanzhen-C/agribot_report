"""Distinguish real native outcomes, matched viewing poses and same-input scores."""

import argparse
import json
from pathlib import Path

from . import orchard_native_radius_comparison as trial
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_match_plan import comparable, pose_gap


def report(root, out):
    source, outcome = root / "verified_native.json", root / "verified_comparison.json"
    native, study = map(read, (source, outcome))
    if study["schema"] != trial.SCHEMA or native["pending"] or len(native["rows"]) != len(trial.ORDER):
        raise ValueError("Report all completed native assignments")
    choices = {r["id"]: r for r in study["rows"]}
    signed, pairs = native["inputs"] | study["inputs"] | fingerprints([source, outcome, Path(__file__)]), []
    for width in trial.RADII_MM:
        actual = [r for r in native["rows"] if r["radius_mm"] == width]
        if len(actual) != 2 or len({r["tree"] for r in actual}) != 1 or {r["selector"] for r in actual} != {trial.CONTROL, trial.LEARNED}:
            raise ValueError("Only pair the same fruit and physical radius across the original selectors")
        snapshots, results = [], []
        for r in actual:
            d = r.get("decision")
            if d:
                files = list(map(Path, d["frames"]))
                snapshots.append([trial.LIVE.rgbd(f) for f in files])
                signed |= fingerprints(files)
            drive = (r.get("mobility") or {}).get("drive_commands") or {}
            results.append(choices[r["id"]] | dict(trim_m=d["candidates"][d["choice"]]["trim_m"]
                if d and d["choice"] is not None else None, actual_contact_offset_m=(r.get("physical") or {}).get("relative_error_m"),
                loaded_distance_m=drive.get("mobile_with_cargo", {}).get("movement_m"),
                terminal_exposure_s=(r.get("route") or {}).get("elapsed_s")))
        views = []
        if len(snapshots) == 2:
            views = [dict(base_gap=pose_gap(a["base"], b["base"]), tool_gap=pose_gap(a["tcp"], b["tcp"]),
                      matched=comparable(a["tcp"], a["base"], b["tcp"], b["base"]))
                     for a, b in zip(*snapshots, strict=True)]
        matched = len(views) == 2 and all(r["matched"] for r in views)
        contrast = (matched and all(r.get("native_ramp") and r["contact"] is not None for r in actual) and
                    len({r["trim_m"] for r in results}) == 2 and len({r["contact"] for r in actual}) == 2)
        pairs.append(dict(radius_mm=width, results=results, matching=views, motion_pose_matched=matched,
                          independent_matched_contact_contrast=contrast))
    require_hashes(signed)
    save(out, dict(schema="separate-motion-pairs-and-same-input-v131", rows=pairs, inputs=signed,
         scope="New mobile task outcomes remain valid even when actual approach poses differ. Only a matched "
               "pair with two distinct executed actions, two physical closures and different pad results proves "
               "a contact contrast. Scoring archived images proves none of those unexecuted outcomes."))
    print(json.dumps([dict(radius_mm=r["radius_mm"], matched=r["motion_pose_matched"],
                          contrast=r["independent_matched_contact_contrast"]) for r in pairs]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--output", required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    report(a.root, a.output)
