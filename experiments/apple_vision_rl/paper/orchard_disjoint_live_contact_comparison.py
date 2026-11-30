"""Compare frozen action rankers on a new park with witnessed numerical recovery."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_disjoint_solver_diagnostic as stops
from . import orchard_native_pair_training_regression as regression
from . import orchard_solver_transfer as transfer
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "disjoint-live-frozen-rankers-v118"
PARK, TREE = stops.prior.TAG, 53008
METHODS = (regression.previous.CONTACT, regression.fitted.CONSISTENT, regression.fitted.PLAIN, regression.fitted.CYLINDER)
MENU_M = (-.00004, .00052)
NATIVE, LIVE = regression.NATIVE, regression.LIVE


def freeze(stop, precedent, fit, root):
    witnesses = stop / "verified_witnessed.json"
    qualified, candidate = stop / "measured/verified.json", stop / "measured/nominations.json"
    fitted, refit = fit / "verified_fit.json", fit / "native_replay"
    evidence, enough, setup, trained = map(read, (witnesses, qualified, candidate, fitted))
    source = enough["parks"][PARK]
    if (evidence["schema"] != stops.SCHEMA or not evidence["high_candidate_for_sensor_checks"] or
            setup.get("study") != stops.SCHEMA or not source["robust_joint"] or source["tree"] != TREE or
            TREE in read(refit / "fit.json")["trees"] or trained["schema"] != regression.fitted.SCHEMA):
        raise ValueError("Require two original physical stop, front-view and exact-arm passes on a disjoint tree")
    passed = [r for r in evidence["rows"] if r["iterations"] == transfer.HIGH and r["passed"] and r["force_supported"]]
    if len(passed) != 2 or any(r["park_id"] != PARK or r["tree"] != TREE for r in passed):
        raise ValueError("Do not transfer a stable arrival from a different trajectory")
    pfile = stop / passed[0]["id"] / "protocol.json"
    route, base = map(read, (pfile, precedent))
    nominal, = [r for r in setup["rows"] if PARK in r["parks"] and r["tree"] == TREE]
    station = nominal["parks"][PARK]
    arm_proof = Path(source["arm_proof"])
    check = read(arm_proof)
    arm = NATIVE.reference.check_arm(check, TREE, source["site"], station)
    pose = NATIVE.reference.approach(check, station, source | dict(arm=arm))
    if route["park"] != station["park"] or base.get("decision_schema") != NATIVE.reference.SCHEMA:
        raise ValueError("No new route parameters or model family may be substituted after qualification")
    original = Path(base["stationary"])
    template = read(original)
    signed = (evidence["inputs"] | enough["inputs"] | setup["inputs"] | trained["inputs"] | base["inputs"] |
              route["inputs"] | template["inputs"] | fingerprints([witnesses, qualified, candidate, fitted, pfile,
                  precedent, original, arm_proof, refit / "fit.json", *regression.model_files(refit), Path(__file__),
                  Path(regression.__file__), Path(stops.__file__), Path(transfer.__file__)]))
    require_hashes(signed)
    root.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    geometry = {k: route[k] for k in ("paths", "park", "full_map", "crop", "footprint", "wood_projection",
                                     "minimum_turning_radius_m", "padding_m")}
    for mode in METHODS:
        row = dict(id=f"{PARK}_{mode}", park_id=PARK, tree=TREE, site=source["site"], layout=stops.prior.LAYOUT,
                   mode="mobile", fixture="natural", side=NATIVE.reference.SIDE, bias_m=0., trim_m=0.,
                   policy=regression.previous.CONTACT, selector=mode, sensor="rolling", iterations=transfer.HIGH)
        folder = root / row["id"]
        folder.mkdir()
        case, scene = folder / "protocol.json", folder / "native.json"
        job = template["job"] | dict(id=PARK, tree=TREE, site=source["site"], park=station["park"], split="test")
        save(scene, template | dict(inputs=signed, job=job, catalogue=setup["catalogue"],
              expected=dict(base=pose["base"], origin=pose["origin"], terminal=pose["nominal"]),
              approach_angle=pose["angle"], reference_world_origin=pose["reference_world_origin"],
              physical_profiles={"natural": {"twig": False}}))
        save(case, base | geometry | dict(case=row, stage=SCHEMA, inputs=signed | fingerprints([scene]),
             stationary=str(scene), refit=str(refit), world_approach=pose["world_approach"],
             qualified_station=PARK, witness=route["witness"], policy=row["policy"], side=row["side"],
             forced_view=row["side"], trim_menu_m=list(MENU_M), bias_m=0., trim_m=0.,
             deadline_ns=[LIVE.T_SIM_NS, LIVE.T_WALL_NS]))
        cases.append(row)
        files.extend((case, scene))
    save(root / "roster.json", dict(schema=NATIVE.reference.SCHEMA, stage=SCHEMA, methods=list(METHODS),
         cases=cases, parks={PARK: source}, inputs=signed | fingerprints(files),
         scope="One genuinely disjoint tree; four independently started actual vehicle and arm trials. "
               "Same native gates, sensor data contract and nominal scene, all at the already qualified 150 iterations. "
               "The diagnostic menu is fixed using earlier work, before observing any closure or pre-action scores here."))


def prepare(original, witness):
    def scene_setup(asset, args, scene):
        result = original(asset, args, scene)
        stops.instrument(lambda *_: None, witness)(scene, "legacy")
        target = scene / "world.sdf"
        doc = ET.parse(target)
        transfer.solver.apply_iterations(doc)
        doc.write(target, encoding="utf-8")
        return result
    return scene_setup


def worker(case):
    from . import mobile_trial

    p = read(case / "protocol.json")
    r = p["case"]
    if (p.get("stage") != SCHEMA or r["id"] != case.name or r["park_id"] != PARK or r["tree"] != TREE or
            r["selector"] not in METHODS or tuple(p["trim_menu_m"]) != MENU_M or r["iterations"] != transfer.HIGH or
            p["deadline_ns"] != [LIVE.T_SIM_NS, LIVE.T_WALL_NS]):
        raise ValueError("Only the already observed private numeric setting and original time and motion limits are eligible")
    regression.execute(case, p, ((mobile_trial, "prepare_mobile", prepare(mobile_trial.prepare_mobile, p["witness"])),))


def audit(root):
    name = "verified_live_comparison.json"
    regression.verify(root, SCHEMA, METHODS, name,
         "One new development-departure tree held out from fitting. Also compare choices on each same live "
         "pre-action record, without treating shadows as executed actions. No claim about all trees or real hardware.")
    raw = read(root / "verified_native.json")
    study = read(root / name)
    check, signed = [], study["inputs"] | fingerprints([root / name, Path(__file__)])
    for r in raw["rows"]:
        path = Path(r["run"]) / "scene/world.sdf"
        if not path.is_file():
            check.append(dict(id=r["id"], solver_observed=False))
            continue
        physics = ET.parse(path).find("world/physics")
        if (int(physics.findtext("ode/solver/iters")) != transfer.HIGH or float(physics.findtext("max_step_size")) != .001):
            raise ValueError("Native comparison did not use the qualified mechanical integration setting")
        check.append(dict(id=r["id"], solver_observed=True, iterations=transfer.HIGH,
                          residual=r.get("physical"), optical=r.get("optical")))
        signed |= fingerprints([path])
    require_hashes(signed)
    save(root / "verified_physics_and_rank.json", dict(schema=SCHEMA, inputs=signed, physics=check, rows=study["rows"],
         matched_pre_action=study["matched_pre_action"], scope=study["scope"]))
    print(json.dumps(dict(solver_verified=sum(v["solver_observed"] for v in check), matched=study["matched_pre_action"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "stop", "precedent", "fit"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.stop, a.precedent, a.fit, a.root)
    elif a.command == "record":
        with patch.object(NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            NATIVE.reference.tolerance.cross.record(a.root, len(METHODS))
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
