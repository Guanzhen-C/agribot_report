"""Run a physical mobile comparison at the new independently measured stop."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_disjoint_live_contact_comparison as running
from . import orchard_live_radius_rank as scoring
from . import orchard_native_contact_boundary as boundary
from . import orchard_radius_adaptive_rest as arrivals
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


SCHEMA = "prospective-mobile-hidden-stem-width-v130"
RADII_MM = (1.65, 1.95)
CONTROL, LEARNED = scoring.models.UNBIASED, scoring.models.envelope.PAIRED
ORDER = ((RADII_MM[0], CONTROL), (RADII_MM[0], LEARNED), (RADII_MM[1], LEARNED), (RADII_MM[1], CONTROL))
MENU_M = running.MENU_M
REG, NATIVE, LIVE = running.regression, running.NATIVE, running.LIVE
FORWARD = "forward"


def freeze(stops, checkpoints, replay_path, out):
    lock, received = stops / "roster.json", stops / "verified_adaptive_stop.json"
    archive = checkpoints / "verified_frozen_fit.json"
    p, raw, fit, replay = map(read, (lock, received, archive, replay_path))
    if (p.get("rest_study") != arrivals.SCHEMA or not raw["admitted"] or len(raw["rows"]) != 2 or
            not all(r["passed"] and r["adaptive"] for r in raw["rows"]) or
            fit["schema"] != scoring.models.SCHEMA or replay["schema"] != scoring.SCHEMA or len(replay["rows"]) != 3):
        raise ValueError("Use both independently certified simulator arrivals and the exactly replayed models")
    a, b = raw["rows"]
    tag, tree, fruit, layout = (a[k] for k in ("park_id", "tree", "site", "layout"))
    if any(a[k] != b[k] for k in ("park_id", "tree", "site", "layout")) or tree in read(checkpoints / "plan.json")["train_trees"]:
        raise ValueError("Do not reuse a training tree or transfer parked poses across sites")
    source = stops / "measured" / layout
    nom, checked = source / "nominations.json", source / "verified.json"
    geometries, screen = map(read, (nom, checked))
    row, = [r for r in geometries["rows"] if r["tree"] == tree and tag in r["parks"]]
    station, physical = row["parks"][tag], screen["parks"][tag]
    if not physical["robust_joint"] or station["bases"] != [r["adaptive"]["interval"]["end_pose"] for r in (a, b)]:
        raise ValueError("Only use exact front/arm checks on both independently parked poses")
    arm = Path(physical["arm_proof"])
    details = read(arm)
    cert = NATIVE.reference.check_arm(details, tree, fruit, station)
    pose = NATIVE.reference.approach(details, station, physical | dict(arm=cert))
    proto = stops / a["id"] / "protocol.json"
    donor = read(proto)
    native_file = Path(donor["stationary"])
    template = read(native_file)
    signed = p["inputs"] | raw["inputs"] | fit["inputs"] | replay["inputs"] | screen["inputs"] | donor["inputs"] | fingerprints([
        lock, received, archive, replay_path, nom, checked, arm, proto, native_file, Path(__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    for radius, selector in ORDER:
        case = dict(id=f"{tag}_{round(radius*100)}_{selector}", park_id=tag, tree=tree, site=fruit, layout=layout,
                    mode="mobile", fixture="natural", side=FORWARD, bias_m=0., trim_m=0., policy=REG.previous.CONTACT,
                    selector=selector, radius_mm=radius, sensor="rolling", iterations=running.transfer.HIGH)
        folder = out / case["id"]
        folder.mkdir()
        scene, target = folder / "native.json", folder / "protocol.json"
        save(scene, template | dict(inputs=signed, expected=dict(base=pose["base"], origin=pose["origin"], terminal=pose["nominal"]),
             approach_angle=pose["angle"], reference_world_origin=pose["reference_world_origin"]))
        save(target, donor | dict(case=case, stage=SCHEMA, inputs=signed | fingerprints([scene]), stationary=str(scene),
             radius_fit=str(archive), world_approach=pose["world_approach"], qualified_station=tag, radius_mm=radius,
             policy=case["policy"], side=FORWARD, forced_view=FORWARD, trim_menu_m=list(MENU_M),
             deadline_ns=[LIVE.T_SIM_NS, LIVE.T_WALL_NS]))
        files.extend((scene, target))
        cases.append(case)
    save(out / "roster.json", dict(schema=NATIVE.reference.SCHEMA, stage=SCHEMA, cases=cases,
         inputs=signed | fingerprints(files), parks={tag: physical}, scope="Hidden, interpolated simulated stem radii not "
         "in fitting; two active selectors on a single new tree. Same causal observations, VLA votes, navigation, "
         "collision, final optical and fruit-custody checks. Other methods score the same archived frames only."))


def verify_case(case, roster):
    row, = [r for r in roster["cases"] if r["id"] == case.name]
    p = read(case / "protocol.json")
    if (roster.get("stage") != SCHEMA or [(r["radius_mm"], r["selector"]) for r in roster["cases"]] != list(ORDER) or
            p.get("stage") != SCHEMA or p["case"] != row or p["radius_mm"] != row["radius_mm"] or
            p["side"] != FORWARD or tuple(p["trim_menu_m"]) != MENU_M or p["deadline_ns"] != [LIVE.T_SIM_NS, LIVE.T_WALL_NS]):
        raise ValueError("No substitution of the ordered selector, hidden radius or original gates")
    require_hashes(p["inputs"])
    return p


def worker(case):
    from . import chain_runtime, mobile_trial

    p = verify_case(case, read(case.parent / "roster.json"))
    settings = read(Path(p["radius_fit"]))
    loaded = scoring.models.load_interval(Path(settings["fitted"]))
    rank = scoring.ranker(loaded, settings["calibration"])
    prepare = running.prepare(mobile_trial.prepare_mobile, p["witness"])
    old_shape = chain_runtime.fruit_object
    intervention = scoring.models.earlier.cross
    target = None

    def alter(asset, args, folder):
        nonlocal target
        pair = prepare(asset, args, folder)
        target, = read(folder / "rdk/mission.json")["pickup_stops"][0]["target_models"]
        path = folder / "world.sdf"
        if path.is_symlink() or path.resolve().parent != folder.resolve():
            raise ValueError("The variant must never alter the reusable orchard assets")
        with patch.object(intervention, "RADII_MM", RADII_MM):
            intervention.mutate_world(path, target, p["radius_mm"])
        return pair

    def shape(name, *args, **kw):
        obj = old_shape(name, *args, **kw)
        if name == target:
            obj.primitives[1].dimensions[1] = p["radius_mm"] / 1000.
        return obj

    bundle = p | dict(refit=settings["fitted"])
    with (patch.object(REG, "get_refit", lambda *_: loaded), patch.object(REG, "ranked", lambda *_: rank),
          patch.object(boundary.fixed, "arrival", boundary.adaptive_arrival), patch.object(chain_runtime, "fruit_object", shape)):
        REG.execute(case, bundle, ((mobile_trial, "prepare_mobile", alter),))


def audit(root):
    lock = root / "roster.json"
    roster = read(lock)
    specs = {r["id"]: verify_case(root / r["id"], roster) for r in roster["cases"]}
    settings = read(Path(next(iter(specs.values()))["radius_fit"]))
    loaded = scoring.models.load_interval(Path(settings["fitted"]))
    path = root / "verified_native.json"
    with patch.object(LIVE, "rank", scoring.ranker(loaded, settings["calibration"])):
        NATIVE.reference.audit(root, path)
    result = read(path)
    if result["pending"] or len(result["rows"]) != len(ORDER):
        raise ValueError("Keep all preregistered whole-task attempts")
    REG.previous.verify_stability(result)
    signed, rows = result["inputs"] | fingerprints([path, lock, Path(__file__)]), []
    for r in result["rows"]:
        run = Path(r["run"])
        world = run / "scene/world.sdf"
        if world.is_file():
            cfg = read(run / "scene/rdk/mission.json")
            target, = cfg["pickup_stops"][0]["target_models"]
            dom = ET.parse(world)
            link = dom.find(f"world/model[@name='{target}']/link[@name='fruit']")
            for tag in ("visual[@name='scanned_stem']", "collision[@name='grasp_stem']"):
                if not math.isclose(1000. * float(link.findtext(tag + "/geometry/cylinder/radius")), r["radius_mm"], abs_tol=1e-8):
                    raise ValueError("Executed contact did not use the registered physical shape")
            if int(dom.findtext("world/physics/ode/solver/iters")) != running.transfer.HIGH:
                raise ValueError("Unexpected solver settings in the hidden-size comparison")
            signed |= fingerprints([world, run / "scene/rdk/mission.json"])
        mission = run / "mission.json"
        if mission.is_file():
            m = read(mission)
            e = unique(m["events"], "fixed_world_station_rechecked", phase=boundary.hold.trial.PHASE)
            if e:
                trace = run / "nav_truth.jsonl"
                boundary.replay_arrival(e, unique(m["events"], "adaptive_station_rest"), running.transfer.wheel.records(trace))
                signed |= fingerprints([mission, trace])
            elif r["full"] or r.get("decision"):
                raise ValueError("A mobile pick cannot be credited without measured rest")
        v = r.get("decision")
        rows.append(dict(id=r["id"], radius_mm=r["radius_mm"], selector=r["selector"], full=r["full"], contact=r["contact"],
                         stage=r["decision_stage"], selected=v and v["choice"], error=r["error"], same_input_choices={
                             mode: scoring.choice(v["candidates"], mode) for mode in scoring.METHODS} if v else {}))
    require_hashes(signed)
    save(root / "verified_comparison.json", dict(schema=SCHEMA, inputs=signed, rows=rows,
         scope="One disjoint mobile tree and two explicitly simulated radii. Only executed paths yield physical "
               "labels; any pre-ranking failure is not a grasp outcome."))
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "stops", "checkpoints", "replay"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.stops, a.checkpoints, a.replay, a.root)
    elif a.command == "record":
        with patch.object(NATIVE.reference.tolerance.cross, "__spec__", __spec__):
            NATIVE.reference.tolerance.cross.record(a.root, len(ORDER))
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
