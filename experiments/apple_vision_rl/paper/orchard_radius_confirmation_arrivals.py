"""Independently drive the enrolled camera-and-arm parks without actuating the arm."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_contact_confirmation as native
from . import orchard_disjoint_solver_diagnostic as witnessed
from . import orchard_measured_park_screen as measured
from . import orchard_radius_confirmation_sites as enrollment
from . import orchard_radius_frozen_rankers as rankers
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "new-radius-study-witnessed-arrivals-v126"
TRANSFER = witnessed.transfer
REPEATS = (1, 2)


def eligible(screen):
    return [r for r in screen["rows"] if r["evidence"]["nominal_joint"]]


def freeze(survey, fit, precedent, plugin, out):
    evidence, reference = survey / "verified_screen.json", fit / "verified_frozen_fit.json"
    survey_result, fitted, donor = map(read, (evidence, reference, precedent))
    if (survey_result["schema"] != enrollment.SCHEMA or fitted["schema"] != rankers.SCHEMA or
            donor["decision_schema"] != native.SCHEMA or not plugin.is_file()):
        raise ValueError("Use newly enrolled geometry and previously qualified no-motion witness")
    selected = eligible(survey_result)
    if not selected:
        raise ValueError("No new nominal camera+exact-arm eligible park, no drive authorizes harvest")
    base = Path(donor["stationary"])
    plan = read(base)
    signed = survey_result["inputs"] | fitted["inputs"] | donor["inputs"] | plan["inputs"] | fingerprints([
        evidence, reference, precedent, plugin, base, Path(__file__), Path(witnessed.__file__), Path(measured.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    assignments, files, sources = [], [], {}
    for layout in sorted({r["layout"] for r in selected}):
        folder = survey / layout
        source = folder / "nominations.json"
        sources[layout] = str(source)
        cfg, grid, places, catalogue, hashes = native.load_layout(dict(checks={layout: str(folder)}), layout)
        signed |= hashes
        for row in selected:
            if row["layout"] != layout:
                continue
            tag = row["park_id"]
            tree, fruit, station = places[tag]
            if (tree, fruit) != (row["tree"], row["site"]) or tree not in read(fit / "plan.json")["test_trees"]:
                raise ValueError("Stop evidence and the frozen unused tree must identify the same fruit")
            segments, vetoes = native.route(station, cfg, grid)
            if vetoes:
                raise ValueError("The original planned ingress and egress must pass the physical footprint checks")
            for repeat in REPEATS:
                r = dict(id=f"{tag}_{repeat}_ode{TRANSFER.HIGH}", park_id=tag, tree=tree, site=fruit, layout=layout,
                         iterations=TRANSFER.HIGH, repeat=repeat, mode="legacy")
                target = out / r["id"]
                target.mkdir()
                native_file, proto = target / "native.json", target / "protocol.json"
                save(native_file, plan | dict(inputs=signed, catalogue=str(catalogue), physical_profiles={"natural": {"twig": False}},
                     job=plan["job"] | dict(id=tag, tree=tree, site=fruit, park=station["park"], split="test")))
                save(proto, donor | cfg | dict(stage=SCHEMA, inputs=signed | fingerprints([native_file]), paths=segments,
                     park=station["park"], stationary=str(native_file), qualified_station=tag, witness=str(plugin),
                     iteration_transfer=TRANSFER.SCHEMA, frame_probe=TRANSFER.wheel.SCHEMA, assignment=r))
                files.extend((native_file, proto))
                assignments.append(r)
    require_hashes(signed)
    save(out / "roster.json", dict(schema=TRANSFER.SCHEMA, stage=SCHEMA, source_by_layout=sources,
         cases=assignments, inputs=signed | fingerprints(files), scope="Two independently measured passive stops per park. "
         "Nominal checks do not confer close authority; no fruit contact or online scoring here."))
    print(json.dumps(dict(parks=len(selected), assignments=len(assignments))), flush=True)


def worker(directory):
    p = read(directory / "protocol.json")
    trial = p["assignment"]
    if (p.get("stage") != SCHEMA or trial["mode"] != "legacy" or trial["iterations"] != TRANSFER.HIGH or
            trial["repeat"] not in REPEATS or trial["id"] != directory.name):
        raise ValueError("Only the declared passive repeated-stop assignment can run")
    require_hashes(p["inputs"])
    with patch.object(TRANSFER.wheel, "modify", witnessed.instrument(TRANSFER.wheel.modify, p["witness"])):
        TRANSFER.worker(directory)


def audit(out):
    raw = out / "verified_drive.json"
    lock = out / "roster.json"
    TRANSFER.audit(out, raw)
    prior, stopped = map(read, (lock, raw))
    if prior.get("stage") != SCHEMA or stopped["pending"] or len(stopped["rows"]) != len(prior["cases"]):
        raise ValueError("A completed data prefix is not the registered arrival set")
    signed = stopped["inputs"] | fingerprints([lock, raw, Path(__file__)])
    by_park, rows = {}, []
    for r in stopped["rows"]:
        force, hashes = witnessed.forces(out / r["id"], r)
        supported = bool(force and force["available"] and force["max_penetration_m"] <= witnessed.tangent.MAX_DEPTH_M)
        signed |= hashes
        r = r | dict(force_supported=supported, tire_force=force)
        rows.append(r)
        by_park.setdefault(r["park_id"], []).append(r)
    admitted = {}
    for tag, trials in by_park.items():
        if tuple(r["repeat"] for r in trials) != REPEATS:
            raise ValueError("Both original attempts must remain in every park denominator")
        if all(r["passed"] and r["force_supported"] for r in trials):
            poses = []
            for r in trials:
                pose, hashes = measured.base_at_end(out / r["id"] / "trial", r)
                poses.append(pose)
                signed |= hashes
            admitted[tag] = dict(poses=poses, assignments=[r["id"] for r in trials], layout=trials[0]["layout"],
                                 tree=trials[0]["tree"], site=trials[0]["site"])
    require_hashes(signed)
    facts = out / "verified_arrivals.json"
    save(facts, dict(schema=SCHEMA, inputs=signed, rows=rows, admissible=admitted,
         scope="Original repeated stop, encoder/body residuals and independent contact coverage. No harvest claim."))
    for layout, source in prior["source_by_layout"].items():
        tags = {tag: r for tag, r in admitted.items() if r["layout"] == layout}
        if not tags:
            continue
        original = read(Path(source))
        additions = []
        for r in original["rows"]:
            parks = {tag: park | dict(base=tags[tag]["poses"][0], bases=tags[tag]["poses"]) for tag, park in r["parks"].items()
                     if tag in tags and (r["tree"], r["site"]) == (tags[tag]["tree"], tags[tag]["site"])}
            if parks:
                additions.append(r | dict(parks=parks, selected={k: [t for t in v if t in parks] for k, v in r["selected"].items()}))
        root = out / "measured" / layout
        root.mkdir(exist_ok=False, parents=True)
        save(root / "nominations.json", original | dict(study=SCHEMA, rows=additions,
             inputs=original["inputs"] | signed | fingerprints([Path(source), facts]),
             scope="Recheck passive front visibility and identical arm directions on both actual parked poses."))
    print(json.dumps(dict(assigned=len(rows), passed=sum(r["passed"] for r in rows),
          admissible=list(admitted), retention=dict(Counter(r["force_supported"] for r in rows)))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit", "capture", "arm", "report"))
    for k in ("root", "screen", "fit", "precedent", "plugin"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.screen, a.fit, a.precedent, a.plugin, a.root)
    elif a.command == "worker":
        worker(a.root)
    elif a.command == "record":
        lock = read(a.root / "roster.json")
        if lock.get("stage") != SCHEMA:
            raise ValueError("Only record the witnessed stop qualification assignments")
        with patch.object(TRANSFER.wheel.runner, "__spec__", __spec__):
            TRANSFER.wheel.runner.record(a.root, len(lock["cases"]))
    elif a.command == "audit":
        audit(a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": enrollment.assay.capture, "arm": enrollment.assay.arm, "report": enrollment.assay.report}[a.command](a.root)
    else:
        raise ValueError("Only recheck actual parked poses")
