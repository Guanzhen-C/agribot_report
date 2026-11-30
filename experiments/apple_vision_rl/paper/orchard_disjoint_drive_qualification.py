"""Require repeated actual arrivals before admitting a new contact test park."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_contact_confirmation as native
from . import orchard_cross_stage_assay as assay
from . import orchard_disjoint_visible_park_screen as nomination
from . import orchard_measured_park_screen as measured
from . import orchard_solver_transfer as transfer
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "disjoint-native-repeat-arrival-v115"
TAG, LAYOUT = "t53008_001", "central_leader"


def freeze(survey, precedent, root):
    folder = survey / LAYOUT
    proposal, check = (folder / k for k in ("nominations.json", "verified.json"))
    p, verified, original = map(read, (proposal, check, precedent))
    if p.get("study") != nomination.SCHEMA or not verified["parks"][TAG]["robust_joint"]:
        raise ValueError("Use the already fixed independent camera-and-arm qualified candidate")
    signed = p["inputs"] | verified["inputs"] | original["inputs"] | fingerprints([
        proposal, check, precedent, Path(__file__), Path(transfer.__file__), Path(measured.__file__)])
    cfg, grid, sites, catalogue, more = native.load_layout(dict(checks={LAYOUT: str(folder)}), LAYOUT)
    tree, item, station = sites[TAG]
    paths, vetoes = native.route(station, cfg, grid)
    if vetoes:
        raise ValueError("Do not change the previously registered route to the new stop")
    old_native = Path(original["stationary"])
    template = read(old_native)
    signed |= more | template["inputs"] | fingerprints([old_native])
    require_hashes(signed)
    root.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    for index in (1, 2):
        ident = f"{TAG}_{index}_50"
        r = dict(id=ident, layout=LAYOUT, park_id=TAG, tree=tree, site=item, iterations=transfer.LOW, repeat=index, mode="legacy")
        out = root / ident
        out.mkdir()
        context, job = out / "native.json", out / "protocol.json"
        save(context, template | dict(inputs=signed, job=template["job"] | dict(id=TAG, tree=tree, site=item,
             park=station["park"], split="test"), catalogue=str(catalogue), physical_profiles={"natural": {"twig": False}}))
        save(job, original | cfg | dict(inputs=signed | fingerprints([context]), paths=paths, park=station["park"],
             stationary=str(context), qualified_station=TAG, assignment=r, iteration_transfer=transfer.SCHEMA,
             frame_probe=transfer.wheel.SCHEMA))
        cases.append(r)
        files += [context, job]
    save(root / "roster.json", dict(schema=transfer.SCHEMA, stage=SCHEMA, inputs=signed | fingerprints(files),
         source=str(proposal), cases=cases,
         scope="Two fresh original iterations-50 simulator arrivals, no arm or station constraint. Require both "
               "actual stop receipts before repeating exact camera/arm checks on the measured bases."))


def audit(root):
    native_file = root / "verified_drive.json"
    transfer.audit(root, native_file)
    roster, truth = map(read, (root / "roster.json", native_file))
    if truth["pending"] or len(truth["rows"]) != 2:
        raise ValueError("Keep both original arrival repetitions in the qualification denominator")
    valid = [r for r in truth["rows"] if r["passed"]]
    if len(valid) < 2:
        print(json.dumps(dict(admitted=False, independently_passed=len(valid))), flush=True)
        return
    src = Path(roster["source"])
    p = read(src)
    row, = [r for r in p["rows"] if TAG in r["parks"]]
    bases, signed = [], truth["inputs"] | p["inputs"] | fingerprints([src, native_file, Path(__file__)])
    for r in valid:
        pose, witness = measured.base_at_end(root / r["id"] / "trial", r)
        signed |= witness
        bases.append(pose)
    require_hashes(signed)
    out = root / "measured"
    out.mkdir()
    park = row["parks"][TAG] | dict(base=bases[0], bases=bases)
    save(out / "nominations.json", p | dict(study=SCHEMA, inputs=signed, rows=[row | dict(parks={TAG: park})],
         scope="Only here replace forecast parking poses by the two independently observed original arrivals. "
               "No ranker data, scope change, or authorisation to close."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit", "capture", "arm", "report"))
    for k in ("root", "survey", "precedent"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    wheel = transfer.wheel
    if a.command == "freeze":
        freeze(a.survey, a.precedent, a.root)
    elif a.command == "worker":
        transfer.worker(a.root)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, 2)
    elif a.command == "audit":
        audit(a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": assay.capture, "arm": assay.arm, "report": assay.report}[a.command](a.root)
    else:
        raise ValueError("Only perform sensor checks at the original measured stop pair")
