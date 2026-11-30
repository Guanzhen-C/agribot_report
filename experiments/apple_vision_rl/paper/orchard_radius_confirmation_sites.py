"""Freeze new mobile stem-contact sites without looking at grasp or ranking outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import orchard_cross_stage_assay as assay
from . import orchard_radius_holdout as model
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE, LAYOUTS


SCHEMA = "independent-radius-mobile-site-enrollment-v124"
MAX_TERRAIN_RAD = .115
PREVIOUS = (
    "20261122_preterminal_confirmation_v92/roster.json",
    "20261122_native_rank_disagreement_v108/roster.json",
    "20261122_disjoint_forward_observation_v119/roster.json",
)


def admissions(routes, stations, layout, excluded):
    return sorted((r | dict(worst_predicted_view=min(stations[r["park_id"]]["parks"][r["park_id"]]["vision_by_arrival"]))
                   for r in routes if r["layout"] == layout and r["tree"] not in excluded and not r["route_vetoes"]
                   and r["terrain_demand_rad"] <= MAX_TERRAIN_RAD),
                  key=lambda r: (r["tree"], -r["worst_predicted_view"], r["terrain_demand_rad"], r["park_id"]))


def freeze(lab, trained, out):
    study = trained / "verified_radius_holdout.json"
    fit_records = sorted(trained.glob("exclude_*/fit.json"))
    proof = read(study)
    if proof["schema"] != model.SCHEMA or len(fit_records) != len(proof["heldout"]):
        raise ValueError("Use the complete previously witnessed radius-shift experiment")
    trees = {tree for p in fit_records for tree in read(p)["trees"]}
    prior = [lab / s for s in PREVIOUS]
    verified = [read(p) for p in prior]
    excluded = trees | {r["tree"] for s in verified for r in s["cases"]}
    existing = lab / "20261122_solver_transfer_v95"
    routes = existing / "blocked_assignments/roster.json"
    source = existing / "proposals/admission_proposals.json"
    nomination, screened = map(read, (source, routes))
    signed = proof["inputs"] | screened["inputs"] | nomination["inputs"] | fingerprints([
        study, source, routes, *prior, *fit_records, Path(__file__), Path(assay.__file__)])
    for data in verified:
        signed |= data["inputs"]
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    selected, paths = {}, []
    for label in LAYOUTS:
        source_path, = [Path(s) for s in nomination["nominations"] if Path(s).parent.parent.name == label]
        p = read(source_path)
        by_park = {tag: r for r in p["rows"] for tag in r["selected"][FIXED_RULE]}
        good = admissions(screened["screened"], by_park, label, excluded)
        per_tree = {}
        for c in good:
            per_tree.setdefault(c["tree"], []).append(c["park_id"])
        if not per_tree or any(len(ids) > p["park_budget"] for ids in per_tree.values()):
            raise ValueError("Retain the original per-tree station budget and both orchard layouts")
        rows = []
        for tags in per_tree.values():
            row = by_park[tags[0]]
            rows.append(row | dict(parks={tag: row["parks"][tag] for tag in tags},
                        selected={k: tags if k == FIXED_RULE else [] for k in p["policies"]}))
        root = out / label
        root.mkdir()
        lock = root / "nominations.json"
        paths.append(lock)
        loc = signed | p["inputs"] | fingerprints([source_path, Path(p["catalogue"])])
        require_hashes(loc)
        save(lock, p | dict(rows=rows, inputs=loc, study=SCHEMA, candidates=good,
             scope="Pre-enrolled park candidates on unseen trees. Camera and MoveIt feasibility on five original poses; "
                   "no contact, online scoring, scene effect, or claim of a measured stop."))
        selected[label] = good
    save(out / "enrollment.json", dict(schema=SCHEMA, inputs=signed | fingerprints(paths), training_trees=sorted(trees),
         excluded_trees=sorted(excluded), options=selected, max_terrain_rad=MAX_TERRAIN_RAD,
         scope="Every map/radius/geometry-eligible original nomination of the two layouts in the fixed terrain band. "
               "No selection by candidate labels. A drive or actual close is not authorized by a nominal result."))
    print(json.dumps({k: [r["park_id"] for r in v] for k, v in selected.items()}), flush=True)


def summarize(root):
    p = root / "enrollment.json"
    locked = read(p)
    if locked["schema"] != SCHEMA:
        raise ValueError("Only summarize the preregistered new trees")
    signed = locked["inputs"] | fingerprints([p])
    rows = []
    for label, nominations in locked["options"].items():
        path = root / label / "verified.json"
        report = read(path)
        signed |= report["inputs"] | fingerprints([path])
        if {r["park_id"] for r in nominations} != report["parks"].keys():
            raise ValueError("Retain the full original nominal screening denominator")
        rows.extend(r | dict(evidence=report["parks"][r["park_id"]]) for r in nominations)
    require_hashes(signed)
    save(root / "verified_screen.json", dict(schema=SCHEMA, inputs=signed, rows=rows,
         scope="Nominal view+arm admission is a necessary engineering screen only, not a live eligibility claim. "
               "Exact views and arm alternatives will be rechecked on independently observed parked poses."))
    status = Counter((r["evidence"]["first_view"], r["evidence"]["nominal_arm_pair"]) for r in rows)
    print(json.dumps(dict(candidates=len(rows), nominal=[r["park_id"] for r in rows if r["evidence"]["nominal_joint"]],
          robust=[r["park_id"] for r in rows if r["evidence"]["robust_joint"]], strata={str(k): v for k, v in status.items()})),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "capture", "arm", "report", "summarize"))
    for k in ("root", "lab", "trained"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.lab, a.trained, a.root)
    elif a.command == "summarize":
        summarize(a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": assay.capture, "arm": assay.arm, "report": assay.report}[a.command](a.root)
    else:
        raise ValueError("Only run the pre-enrolled stations")
