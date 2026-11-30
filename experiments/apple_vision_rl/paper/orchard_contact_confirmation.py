"""Run the frozen V91 decision methods on the independent V65 orchard layouts."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import zip_longest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from . import orchard_gripper_tolerance_audit as proof
from . import orchard_gripper_tolerance_cross as tolerance
from . import orchard_preclose_contact_live as live
from .approach_capture import fingerprints, require_hashes
from .chain_collect import mesh_cache
from .chain_sweep import PREGRASP_DISTANCE
from .heldout_results import unique
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_anchor_route_bank import STAGE_M
from .orchard_confirmation_progress import check_arm
from .orchard_confirmation_qualification import FIXED_RULE, LAYOUTS
from .orchard_preclose_contact import SEEDS
from .orchard_preclose_contact_summary import contact_outcome
from .terminal_view_capture import compose


SCHEMA = "prospective-native-contact-confirmation-v92"
MENU_M = (-.00018, .00018)
SIDE = "aimed_plus"


def plan_order(accepted):
    groups = [sorted((k for k, row in accepted.items() if row["layout"] == layout),
                     key=lambda k: (accepted[k]["tree"], k)) for layout in LAYOUTS]
    for i, tag in enumerate(k for group in zip_longest(*groups) for k in group if k is not None):
        methods = live.POLICIES[i % len(live.POLICIES):] + live.POLICIES[:i % len(live.POLICIES)]
        if i % 2:
            methods = methods[::-1]
        for method in methods:
            yield tag, method


def load_layout(qualification, label):
    plan = Path(qualification["checks"][label]) / "nominations.json"
    p = read(plan)
    signed = fingerprints([plan])
    catalogue = Path(p["catalogue"])
    c = read(catalogue)
    source = Path(c["source"])
    map_path = catalogue.parent / "map_protocol.json"
    map_info = read(map_path)
    grid = Grid.read(Path(map_info["full_map"]))
    base = Grid.read(source / "rdk/map.yaml")
    crop = grid.verify_parent(base)
    if fingerprints([grid.path, grid.image_path]) != {
            str(grid.path): map_info["map_yaml_sha256"], str(grid.image_path): map_info["map_image_sha256"]}:
        raise ValueError("Do not move an independently nominated orchard to a different navigation map")
    nav_file = source / "rdk/nav2.yaml"
    nav = yaml.safe_load(nav_file.read_text())
    planner = nav["planner_server"]["ros__parameters"]["GridBased"]
    footprint = json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    if (planner["motion_model_for_search"] != "DUBIN" or footprint != p["footprint"] or
            planner["minimum_turning_radius"] != p["radius_m"]):
        raise ValueError("Planner, footprint and Ackermann radius must remain unchanged")
    vertices, faces = mesh_cache(source, Path(c["wood_cache"]))
    mask, wood = grid.collision_projection(vertices, faces, (-.12, .36))
    params = dict(full_map=str(grid.path), crop=crop, footprint=footprint, wood_projection=wood,
                  minimum_turning_radius_m=p["radius_m"], padding_m=p["padding_m"])
    sites = {}
    for row in p["rows"]:
        for ident in row["selected"][FIXED_RULE]:
            if ident in sites:
                raise ValueError("A park cannot be used twice in a layout")
            sites[ident] = row["tree"], row["site"], row["parks"][ident]
    return params, replace(grid, pixels=mask), sites, catalogue, c["fingerprints"] | signed | fingerprints([
        catalogue, map_path, grid.path, grid.image_path, base.path, base.image_path, nav_file,
    ])


def route(station, cfg, grid):
    hull = footprint_rectangle(cfg["footprint"], pad=cfg["padding_m"])
    path, failures = {}, []
    for name, park_index in (("ingress", -1), ("egress", 0)):
        chosen = station[name]["selected"]
        sample = chosen["path"]
        reserves = tolerance.parking.reserves(grid, cfg, chosen)
        if not np.allclose(sample[park_index], station["park"], atol=1e-9, rtol=0):
            raise ValueError("A V65 route no longer ends or starts at the locked park")
        if not all(reserves.values()) or blocked_segment(grid, sample, hull) is not None:
            failures.append(name)
        path[name] = dict(chosen=chosen, reserves=reserves)
    return path, failures


def approach(proof_arm, station, row):
    check = check_arm(proof_arm, row["tree"], row["site"], station)
    common = check["common_directions"]
    if not check["robust_arm_pair"] or check != row["arm"]:
        raise ValueError("Use the original successful exact-arm certificate")
    options = proof_arm["whole_nominal"]["selected"]["actions"]
    index = min(common, key=lambda i: (options[i]["approach_duration_s"], i))
    option = options[index]
    terminal = option["poses"]["terminal"]["tcp"]
    toward = Rotation.from_quat(terminal[3:]).apply([0., 0., 1.])
    origin = [*(np.asarray(terminal[:3]) - (PREGRASP_DISTANCE-STAGE_M)*toward), *terminal[3:]]
    return dict(index=index, nominal=terminal, origin=origin, angle=option["angle"], base=station["base"],
                world_approach=proof_arm["nominal_world_directions"][index],
                reference_world_origin=compose(station["base"], origin))


def freeze(progress_path, previous, root):
    progress = read(progress_path)
    q_file = Path(progress["qualification"]) / "protocol.json"
    qualifications = read(q_file)
    ref_roster = previous / "roster.json"
    reference = previous / "repeat_1_learned_contact/protocol.json"
    old = read(reference)
    if read(ref_roster)["schema"] != live.SCHEMA:
        raise ValueError("Start from the unchanged V91 fitted methods")
    src = Path(old["stationary"])
    original = read(src)
    code = Path(__file__).parent
    run_inputs = old["weight_sources"] | fingerprints([
        reference, src, Path(__file__), Path(live.__file__), Path(tolerance.__file__),
        code / "orchard_mobile_scout.py", code / "orchard_routed_mobile_transfer.py",
        code / "orchard_preclose_contact.py", Path(old["wheel_plugin"]), Path(old["fixed_plugin"]),
        Path(original["adapter"]), Path(original["chain"]), Path(original["calibration"]),
    ])
    if len(progress["parks"]) != 48 or any(r["status"] == "pending_arm" for r in progress["parks"].values()):
        raise ValueError("Finish and retain every prespecified camera/arm qualification")
    signed = progress["inputs"] | run_inputs | fingerprints([progress_path, q_file, ref_roster])
    benchmarks = {key: load_layout(qualifications, key) for key in LAYOUTS}
    for *_, inputs in benchmarks.values():
        signed |= inputs
    require_hashes(signed)

    rows, known, tasks = {}, {}, {}
    accepted = {}
    training_trees = set(read(Path(old["model_config"]))["trees"])
    for tag, row in progress["parks"].items():
        params, grid, sites, catalogue, checked = benchmarks[row["layout"]]
        tree, site, station = sites[tag]
        if (tree, site) != (row["tree"], row["site"]):
            raise ValueError("Qualification park, site or tree changed")
        if tree in training_trees:
            raise ValueError("Held-out catalogs must stay out of the endpoint fit")
        rows[tag] = row | dict(park=station["park"], admission="rejected_by_qualification",
                               road_vetoes=[], direction=None)
        if row["status"] != "qualified":
            continue
        paths, failures = route(station, params, grid)
        if failures:
            rows[tag].update(admission="registered_route_reserve_veto", road_vetoes=failures)
            continue
        receipt = Path(row["receipt"])
        pose = approach(read(receipt), station, row)
        rows[tag].update(admission="scheduled", direction=pose)
        accepted[tag] = row
        task_inputs = run_inputs | checked | fingerprints([receipt])
        job = original["job"] | dict(tree=tree, site=site, park=station["park"], split="test", id=tag)
        known[tag] = original | dict(job=job, catalogue=str(catalogue), inputs=task_inputs,
            expected=dict(base=pose["base"], terminal=pose["nominal"], origin=pose["origin"]),
            approach_angle=pose["angle"], reference_world_origin=pose["reference_world_origin"])
        tasks[tag] = params | dict(schema=tolerance.mobile.SCHEMA, bias_m=0., trim_m=0., fixture="natural",
            side=SIDE, profiles=["natural"], study_mode="mobile", forced_view=SIDE, park=station["park"], paths=paths,
            tolerance_schema=tolerance.SCHEMA, decision_schema=SCHEMA, trim_menu_m=list(MENU_M),
            world_approach=pose["world_approach"], qualified_station=tag,
            weight_sources=old["weight_sources"], model_paths=old["model_paths"], model_config=old["model_config"],
            wheel_plugin=old["wheel_plugin"], fixed_plugin=old["fixed_plugin"])
    root.mkdir(parents=True, exist_ok=False)
    paths, cases = [], []
    for tag, method in plan_order(accepted):
        spec = accepted[tag]
        row = dict(id=f"{tag}_{method}", park_id=tag, layout=spec["layout"], tree=spec["tree"], site=spec["site"],
                   fixture="natural", side=SIDE, mode="mobile", trim_m=0., bias_m=0., policy=method)
        case = root / row["id"]
        case.mkdir()
        source, target = case / "native.json", case / "protocol.json"
        save(source, known[tag])
        save(target, tasks[tag] | dict(inputs=known[tag]["inputs"] | fingerprints([source]), case=row,
                                      stationary=str(source), policy=method))
        paths.extend((source, target))
        cases.append(row)
    save(root / "roster.json", dict(schema=SCHEMA, inputs=signed | fingerprints(paths),
         cases=cases, parks=rows, previous=str(reference), methods=list(live.POLICIES),
         primary="same annotated fruit verified in the tray after a measured loaded exit",
         scope="Prospective nominal-pad natural-canopy comparison; no synthetic occluders, bias or scenery "
               "changes. All 48 park qualifications and route reserve vetoes remain in the denominator. "
               "A test outcome cannot change a training checkpoint, route, park or action menu."))
    print(json.dumps(dict(park_admission=Counter(r["admission"] for r in rows.values()),
                          layout_schedule=Counter(r["layout"] for r in cases), attempts=len(cases))), flush=True)


def worker(case):
    from . import stem_view_trial

    tolerance.measured.isolated()
    p = read(case / "protocol.json")
    if (p["decision_schema"] != SCHEMA or p["study_mode"] != "mobile" or p["bias_m"] != 0. or p["trim_m"] != 0. or
            tuple(p["trim_menu_m"]) != MENU_M or p["policy"] not in live.POLICIES):
        raise ValueError("Only use a sealed natural-canopy V65 assignment")
    require_hashes(p["inputs"])
    torch.set_num_threads(2)
    fitted, original = live.weights(p), tolerance.factory
    with (patch.object(tolerance, "factory",
                       lambda orig, cfg, out, optics, p: live.actor(orig, cfg, out, optics, p, fitted, original)),
          patch.object(stem_view_trial, "light_private_world", lambda *_: None)):
        tolerance.worker(case)


def stage(row, h):
    if row["full"]:
        return "same_fruit_loaded"
    if row.get("native_ramp"):
        return "closed_no_loaded_exit"
    if row.get("decision") and row["decision"]["choice"] is not None:
        return "ranked_no_close"
    if row.get("decision"):
        return "rank_abstention"
    if any(e["event"] == "pregrasp_advance_consensus" for e in h):
        return "native_advance_or_early_observation"
    if unique(h, "tolerance_natural_approach"):
        return "arm_chain_or_pregrasp"
    if row.get("mobility") and row["mobility"].get("rest"):
        return "arrived_no_pregrasp"
    return "startup_or_ingress"


def audit(root, out):
    lock = root / "roster.json"
    roster = read(lock)
    if roster["schema"] != SCHEMA:
        raise ValueError("This is not the original precommitted holdout evaluation")
    torch.set_num_threads(2)
    signed = roster["inputs"] | fingerprints([lock, Path(__file__)])
    result, pending, models = [], [], {}
    for assigned in roster["cases"]:
        case = root / assigned["id"]
        if not (case / "exit.json").is_file():
            pending.append(assigned)
            continue
        p = read(case / "protocol.json")
        stationary = read(Path(p["stationary"]))
        if not models:
            models.update(fitted=live.weights(p), optics=live.load_fit(Path(stationary["calibration"])))
        with patch.object(proof.native, "frames", lambda out, events, row, cfg:
                          live.assess_frames(out, events, row, cfg, p, models["fitted"], models["optics"])):
            row, more = proof.native.episode(case, assigned)
        trial = Path(row["run"])
        harvest = trial / "harvest.json"
        events = read(harvest)["events"] if harvest.is_file() else []
        row["contact"] = contact_outcome(row, events)
        if row.get("native_ramp"):
            row["physical"] = proof.physical(trial, row)
            more |= fingerprints([trial / "closure_link_packets.json"])
        if (trial / "scene/pad_geometry.json").is_file():
            more |= proof.geometry(trial / "scene", p)
        row["decision_stage"] = stage(row, events)
        signed |= more
        result.append(row)
    require_hashes(signed)
    observed = Counter((r["policy"], r["decision_stage"]) for r in result)
    counts = {method: {stage: n for (role, stage), n in observed.items() if role == method}
              for method in live.POLICIES}
    save(out, dict(schema=SCHEMA, inputs=signed, total_parks=len(roster["parks"]), counts=counts,
                   rows=result, pending=pending, parks=roster["parks"],
                   scope="Keep common qualification, route reserve rejection, completed assignment and unrun "
                         "assignment separate. Do not report a partial prefix as the final holdout rate."))
    print(json.dumps(dict(finished=len(result), pending=len(pending), by_method=counts)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "progress", "previous", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=key == "root")
    p.add_argument("--limit", type=int, default=6)
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.progress, args.previous, args.root)
    elif args.command == "record":
        with patch.object(tolerance.cross, "__spec__", __spec__):
            tolerance.cross.record(args.root, args.limit)
    elif args.command == "worker":
        worker(args.root)
    else:
        audit(args.root, args.output)
