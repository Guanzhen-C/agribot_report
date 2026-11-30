"""Pre-screen new test trees with the original mounted camera and MoveIt oracle."""

import argparse
import json
from pathlib import Path

from . import orchard_cross_stage_assay as assay
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE, LAYOUTS


SCHEMA = "independent-development-park-visibility-v114"
PARKS_PER_LAYOUT = 2
MAX_TERRAIN_RAD = .09


def choose(candidates):
    result = []
    for c in sorted(candidates, key=lambda q: (-q["worst_predicted_view"], q["terrain_demand_rad"], q["park_id"])):
        if len(result) == PARKS_PER_LAYOUT:
            break
        if c["tree"] not in {r["tree"] for r in result}:
            result.append(c)
    return result


def freeze(study, fitted, out):
    lab = study / "20261122_solver_transfer_v95"
    roads = lab / "blocked_assignments/roster.json"
    proposals = lab / "proposals/admission_proposals.json"
    excluded_sources = (study / "20261122_preterminal_confirmation_v92/roster.json",
                        study / "20261122_native_rank_disagreement_v108/roster.json",
                        study / "20261122_new_contact_test_park_v113/verified.json")
    prior = [read(p) for p in excluded_sources]
    fit, trained = fitted / "native_replay/fit.json", fitted / "verified_fit.json"
    exclude = set(read(fit)["trees"]) | {r["tree"] for p in prior for r in p["parks"].values()}
    routes = read(roads)
    options = read(proposals)
    signed = routes["inputs"] | options["inputs"] | read(trained)["inputs"] | fingerprints([
        roads, proposals, fit, trained, *excluded_sources, Path(__file__), Path(assay.__file__)])
    for p in prior:
        signed |= p["inputs"]
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    opened = {}
    for label in LAYOUTS:
        path, = [Path(s) for s in options["nominations"] if Path(s).parent.parent.name == label]
        data = read(path)
        original = {tag: row for row in data["rows"] for tag in row["selected"][FIXED_RULE]}
        candidates = []
        for r in routes["screened"]:
            if (r["layout"] != label or r["tree"] in exclude or r["route_vetoes"] or
                    r["terrain_demand_rad"] > MAX_TERRAIN_RAD):
                continue
            park = original[r["park_id"]]["parks"][r["park_id"]]
            candidates.append(r | dict(worst_predicted_view=min(park["vision_by_arrival"])))
        selected = choose(candidates)
        if len(selected) != PARKS_PER_LAYOUT:
            raise ValueError("Not enough distinct candidate routes with the original motion checks")
        rows = []
        for r in selected:
            tag, row = r["park_id"], original[r["park_id"]]
            rows.append(row | dict(parks={tag: row["parks"][tag]},
                        selected={k: [tag] if k == FIXED_RULE else [] for k in data["policies"]}))
        folder = out / label
        folder.mkdir()
        loc = signed | data["inputs"] | fingerprints([path, Path(data["catalogue"])])
        require_hashes(loc)
        save(folder / "nominations.json", data | dict(rows=rows, inputs=loc, study=SCHEMA, candidates=candidates,
             scope="Select by original pre-policy terrain and predicted visibility. Both later passive camera "
                   "and exact arm checks use all original pose profiles. No route execution or contact evaluation."))
        opened[label] = [r["park_id"] for r in selected]
    print(json.dumps(opened), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "capture", "arm", "report"))
    for k in ("root", "source", "fitted"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.fitted, a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": assay.capture, "arm": assay.arm, "report": assay.report}[a.command](a.root)
    else:
        raise ValueError("Only run the previously frozen screen")
