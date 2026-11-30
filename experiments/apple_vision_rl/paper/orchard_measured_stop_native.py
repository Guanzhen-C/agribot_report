"""Move the frozen three-model comparison to development poses measured after driving."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_contact_confirmation as reference
from . import orchard_measured_park_screen as screen
from . import orchard_solver_transfer as transfer
from . import orchard_station_qualification as station
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_station_reissue import replacement


SCHEMA = "whole-task-after-measured-development-stop-v98"


def freeze(screened, solver, original, out):
    measured = screened/"protocol.json"
    roster_path, reserve = solver/"roster.json", original/"roster.json"
    context, driving, frozen = map(read, (measured, roster_path, reserve))
    if (context["schema"], driving["schema"], frozen["schema"]) != (screen.SCHEMA, transfer.SCHEMA, reference.SCHEMA):
        raise ValueError("Use only actual development-stop witnesses and the frozen original models")
    baseline = Path(frozen["previous"])
    old = read(baseline)
    native_path = Path(old["stationary"])
    native = read(native_path)
    hashes = context["inputs"] | driving["inputs"] | old["inputs"] | native["inputs"] | fingerprints([
        measured, roster_path, reserve, baseline, native_path, Path(__file__), Path(station.__file__),
    ])
    reserved = {p["tree"] for p in frozen["parks"].values()}
    approved, ledger = {}, {}
    for tag, p in context["parks"].items():
        base = screened/p["layout"]
        result, nominations = base/"verified.json", base/"nominations.json"
        checked, cfg = map(read, (result, nominations))
        s = checked["parks"][tag]
        if s["tree"] in reserved or (s["tree"],s["site"]) != (p["tree"],p["site"]):
            raise ValueError("Development admission may not touch a V92 comparison target")
        hashes |= checked["inputs"] | cfg["inputs"] | fingerprints([result,nominations])
        ledger[tag] = s
        if not s["robust_joint"]:
            continue
        logged, = [q for q in cfg["rows"] if tag in q["parks"]]
        pose = logged["parks"][tag]
        if not pose["bases"] == p["poses"] or not pose["base"] == p["poses"][0]:
            raise ValueError("Run the exact station reconstructed from measured arrivals")
        proof_path = Path(s["arm_proof"])
        proof = read(proof_path)
        arm = reference.check_arm(proof, p["tree"], p["site"], pose)
        approach = reference.approach(proof, pose, p | dict(arm=arm))
        r, = [r for r in driving["cases"] if r["park_id"] == tag and r["iterations"] == 50 and r["repeat"] == 1]
        mobility = solver/r["id"]/"protocol.json"
        m = read(mobility)
        if pose["park"] != m["park"]:
            raise ValueError("Do not replan a different mobility route from the selected stop")
        hashes |= fingerprints([proof_path,mobility])
        approved[tag] = p, cfg["catalogue"], approach, m
    if not approved:
        raise RuntimeError("No driven development station cleared both independent modalities")
    require_hashes(hashes)
    out.mkdir(parents=True, exist_ok=False)
    cases, files = [], []
    for tag, policy in reference.plan_order({k: v[0] for k,v in approved.items()}):
        context_park, catalog, goal, mobility = approved[tag]
        row = dict(id=f"{tag}_{policy}", park_id=tag, tree=context_park["tree"],site=context_park["site"],
            layout=context_park["layout"], mode="mobile", fixture="natural", side=reference.SIDE, bias_m=0.,trim_m=0.,policy=policy)
        case = out/row["id"]
        case.mkdir()
        new, cfg = case/"native.json", case/"protocol.json"
        job = native["job"] | dict(tree=row["tree"],site=row["site"],id=tag,park=mobility["park"],split="test")
        save(new, native | dict(inputs=hashes, job=job, catalogue=catalog,
             expected=dict(base=goal["base"],origin=goal["origin"],terminal=goal["nominal"]),
             approach_angle=goal["angle"], reference_world_origin=goal["reference_world_origin"],
             physical_profiles={"natural": {"twig": False}}))
        route_fields = {k: mobility[k] for k in ("paths","park","full_map","crop","footprint","wood_projection",
                                                "minimum_turning_radius_m","padding_m")}
        save(cfg, old | route_fields | dict(inputs=hashes | fingerprints([new]), stationary=str(new), case=row,
             decision_schema=reference.SCHEMA, development_schema=SCHEMA, policy=policy,
             side=reference.SIDE, forced_view=reference.SIDE, trim_menu_m=list(reference.MENU_M),
             fixture="natural", profiles=["natural"], bias_m=0.,trim_m=0.,world_approach=goal["world_approach"],
             qualified_station=tag))
        files.extend((new,cfg))
        cases.append(row)
    save(out/"roster.json",dict(schema=reference.SCHEMA, development=SCHEMA, inputs=hashes|fingerprints(files),
         previous=str(baseline), methods=list(reference.live.POLICIES), cases=cases, parks=ledger,
         scope="Development tests following measured mobility, front and arm admission. No result is transferred "
               "to V92. Keep 50 iterations, native VLA and contact policy, existing motion and custody guards, "
               "and the same private initial Z clearance rule as the earlier drive-only trials."))
    print(json.dumps(dict(admitted=sorted(approved),excluded=sorted(set(ledger)-set(approved)),attempts=len(cases))),flush=True)


def worker(case):
    p = read(case/"protocol.json")
    if p["development_schema"] != SCHEMA:
        raise ValueError("Private development park required")
    with (patch.object(reference.tolerance.mobile,"modelled_spawn",station.initial_height),
          patch.object(station,"save",replacement(case,"trial"))):
        reference.worker(case)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker","audit"))
    for k in ("root","solver","screened","original","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.screened,a.solver,a.original,a.root)
    elif a.command == "record":
        with patch.object(reference.tolerance.cross,"__spec__",__spec__):
            reference.tolerance.cross.record(a.root,3)
    elif a.command == "worker":
        worker(a.root)
    else:
        if read(a.root/"roster.json").get("development") != SCHEMA:
            raise ValueError("Audit only development records here")
        reference.audit(a.root,a.output)
