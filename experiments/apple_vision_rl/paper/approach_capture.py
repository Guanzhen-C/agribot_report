"""Freeze, run and audit the measured approach roster without reassigning trees."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .approach_plan import MAX_ERROR_M, MAX_SOCKET_DRIFT_M, SCHEMA, schedule
from .catalog import file_hash
from .collect import EXPERIMENT, simulation_slot
from .contact_protocol import contact_label
from .grip_capture import candidates
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid
from .paired_collect import shifted


PAPER = Path(__file__).resolve().parent
LAUNCH = PAPER/"run_approach_trial.sh"
FOLDS = ("train", "calibration", "test")
LABELS = {"bilateral", "partial", "empty", "other_contact", "unknown"}
SCREEN_SCHEMA = "approach-native-terrain-screen-v1"


def fingerprints(files):
    return {str(Path(p).resolve()): file_hash(Path(p)) for p in files}


def require_hashes(hashes):
    if any(file_hash(Path(p)) != sha for p,sha in hashes.items()):
        raise ValueError("A frozen approach or source artifact changed")


def freeze(args):
    catalog = read(args.catalogue)
    require_hashes(catalog["fingerprints"])
    known = read(args.previous_fit)
    used_trees = {r["tree"] for k in ("old_train", "train", "calibration", "live", "source_selection", "outcomes")
                  for r in known[k]}
    tree_by_site = {r["site"]:r["tree"] for r in catalog["sites"]}
    cal_files = [Path(p) for p in known["old_cal"]]
    for path in cal_files:
        with np.load(path, allow_pickle=False) as data:
            site = str(data["selected_site" if "selected_site" in data.files else "selected"].item())
            used_trees.add(tree_by_site[site])
    contact = read(args.contact_roster)
    used_trees.update(j["tree"] for j in contact["jobs"])
    timing = read(args.timing_roster)
    used_trees.update(r["tree"] for part in ("train", "calibration", "test_teacher", "tests") for r in timing[part])
    groups = {k:getattr(args, k) for k in FOLDS}
    ordered = [t for k in FOLDS for t in groups[k]]
    if len(ordered) != len(set(ordered)) or set(groups["test"]) & used_trees:
        raise ValueError("Calibration and test trees must be disjoint, and test must be new to the previous timing study")
    rows, geom = candidates(args.repeat, args.joint, file_hash(args.catalogue))
    grid = Grid.read(Path(geom["full_map"]))
    if (file_hash(grid.path), file_hash(grid.image_path)) != (geom["map_yaml_sha256"], geom["map_image_sha256"]):
        raise ValueError("Native map changed")
    wood_path = Path(catalog["wood_cache"])
    wood = read(wood_path)
    grid = replace(grid, pixels=grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    hull = footprint_rectangle(geom["footprint"], geom["padding_m"])
    rows.sort(key=lambda r:(not r["route_clear"], -r["passes"], r["nominal_id"]))
    for path in args.witness:
        archived = read(path)
        if archived.get("physical_can") is not False or not any(r["label"] == "bilateral" for r in archived["trials"]):
            raise ValueError("A training witness must be a recorded simulated bilateral closure")
        tree = tree_by_site[archived["site"]]
        if tree not in groups["train"]:
            raise ValueError("Only training stations may be prioritized by observed contact")
        rows.insert(0, dict(site=archived["site"], tree=tree, park=archived["park"], proof=str(path.resolve())))
    screen_sources, screened = [], {}
    if args.screen is not None:
        result = read(args.screen)
        source = Path(result["protocol"])
        protocol = read(source)
        if (result["schema"] != SCREEN_SCHEMA or file_hash(source) != result["protocol_sha256"] or
                protocol["catalogue_sha256"] != file_hash(args.catalogue) or
                set(groups["test"]) != {r["tree"] for r in protocol["jobs"]}):
            raise ValueError("The geometry-only cohort must match the declared test trees")
        require_hashes(protocol["inputs"])
        screen_sources = [args.screen, source]
        for item in result["records"]:
            if tree_by_site[item["site"]] != item["tree"]:
                raise ValueError("Wrong orchard site in feasibility screen")
            screened.setdefault(item["tree"], []).append(item | dict(proof=str(args.screen.resolve()),
                         qualified="passed" in item["plan"]))
        for items in screened.values():
            items.sort(key=lambda item:(not item["qualified"],-item["passes"],not item["route_clear"],
                                         item["priority"],item["site"],item["index"]))
    jobs = []
    for fold, ids in groups.items():
        for tree in ids:
            confirmed = screened.get(tree, []) if fold == "test" else []
            possible = [r for r in confirmed or rows if r["tree"] == tree and grid.covers_footprint(r["park"], hull)]
            if not possible:
                raise ValueError(f"Tree {tree} had no listed, footprint-checked pose")
            chosen = possible[0]
            stations = [chosen | dict(pose_source="terrain screen" if confirmed else "nominal")]
            if fold == "test":
                order = [r | dict(pose_source="terrain screen" if confirmed else "distinct prior park")
                         for r in possible[1:] if confirmed or r["site"] == chosen["site"]]
                if not confirmed:
                    order += [chosen | dict(park=shifted(chosen["park"],dx,0.,0.), pose_source="registered offset")
                              for dx in (.055,-.055)]
                stations += [r for r in order if np.linalg.norm(np.subtract(r["park"][:2], chosen["park"][:2])) >= .035
                             and grid.covers_footprint(r["park"], hull)][:1]
            for i,station in enumerate(stations):
                name = f"{station['site']}_p{i}"
                jobs.append(dict(id=name, site=station["site"], tree=tree, split=fold, park=station["park"], footprint_clear=True,
                                 proof=station["proof"], pose_source=station["pose_source"],
                                 geometry_full_plan=station.get("qualified"), geometry_perturbed_plans=station.get("passes"),
                                 probes=schedule(args.seed,tree,i)))
    inputs = fingerprints([args.catalogue,args.chain,args.previous_fit,args.contact_roster,args.timing_roster,
        args.repeat/"protocol.json",args.joint/"protocol.json",grid.path,grid.image_path,wood_path,*cal_files,*screen_sources,
        *[r["proof"] for r in jobs],LAUNCH,Path(__file__),PAPER/"approach_plan.py",PAPER/"approach_trial.py",
        PAPER/"contact_trial.py",PAPER/"contact_protocol.py",EXPERIMENT/"full_local.py",EXPERIMENT/"task_vla_rollout.py"])
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"protocol.json", dict(schema=SCHEMA, groups=groups, jobs=jobs, inputs=inputs, seed=args.seed,
        catalogue=str(args.catalogue.resolve()), chain=str(args.chain.resolve()), previous_timing_and_vla_trees=sorted(used_trees),
        scope="Physically measured stopped Gazebo probes, paired open states and native contact. Do not use test outcomes to choose models."))
    print(json.dumps(dict(groups=groups, stations={k:sum(x["split"]==k for x in jobs) for k in FOLDS},
                          samples=sum(len(r["probes"]) for r in jobs))), flush=True)


def record(args, plan):
    root, attempts = args.output.resolve(), args.output.resolve()/"attempts"
    attempts.mkdir(exist_ok=True)
    jobs = [r for r in plan["jobs"] if (not args.split or r["split"] in args.split) and (not args.job or r["id"] in args.job)]
    if not jobs:
        raise ValueError("No matching registered stations")
    with simulation_slot():
        for job in jobs:
            name = job["id"]
            evidence = attempts/f"{name}.json"
            if evidence.exists():
                continue
            if shutil.disk_usage(root).free < 2*(1 << 30):
                raise RuntimeError("Less than 2 GiB available for camera archives")
            dest = root/name
            command = ["bash",str(LAUNCH),"--plan",str(root/"protocol.json"),"--job",name,"--output",str(dest)]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", ROS_LOG_DIR=str(root/"ros_logs"))
            with dest.with_suffix(".log").open("x") as log:
                child = subprocess.run(command, cwd=EXPERIMENT.parents[1], env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            outcome = sorted(dest.glob("probe_*/outcome.json"))
            diag = dest/"harvest.json"
            error = [e["error"] for e in read(diag)["events"] if e["event"]=="approach_capture_failed"] if diag.is_file() else []
            complete = dest/"probe_summary.json"
            recorded = [dest/"staging.json",diag,complete,*outcome]
            row = dict(job=job, argv=command, exit_code=child.returncode, reason=error[-1] if error else None,
                outcomes=[str(p) for p in outcome], evidence=fingerprints(p for p in recorded if p.is_file()))
            save(evidence, row)
            print(json.dumps(dict(job=name, split=job["split"], exit=row["exit_code"], reason=row["reason"],
                                  labels=dict(Counter(read(p)["label"] for p in outcome)))), flush=True)
            if not (dest/"scene/rdk/mission.json").is_file():
                raise RuntimeError(f"The research scene failed to start: {dest.with_suffix('.log')}")


def audit(args, plan):
    root = args.output.resolve()
    totals = {k:Counter() for k in FOLDS}
    rows, hashes = [], fingerprints((root/"protocol.json",))
    for job in plan["jobs"]:
        name, split = job["id"], job["split"]
        counts = totals[split]
        counts["stations_scheduled"] += 1
        counts["probes_scheduled"] += len(job["probes"])
        ledger = root/"attempts"/f"{name}.json"
        if not ledger.is_file():
            counts["station_not_run"] += 1
            continue
        hashes.update(fingerprints((ledger,)))
        attempt = read(ledger)
        if attempt["job"] != job:
            raise ValueError("The executed job differs from its registration")
        require_hashes(attempt["evidence"])
        hashes.update(attempt["evidence"])
        counts["stations_completed"] += attempt["exit_code"] == 0
        counts["probes_unmeasured"] += len(job["probes"])-len(attempt["outcomes"])
        if not attempt["outcomes"]:
            continue
        anchor = read(root/name/"staging.json")
        require_hashes({anchor["path"]:anchor["sha256"]})
        hashes[anchor["path"]] = anchor["sha256"]
        for file in attempt["outcomes"]:
            row = read(Path(file))
            code, i = row["label"], row["index"]
            if any(row[k]!=v for k,v in job["probes"][i].items()) or row["site"] != job["site"] or row["model"] != anchor["model"]:
                raise ValueError("Measured probe identity changed")
            counts[code] += 1
            obs = row["observation"]
            if obs is None or code not in LABELS:
                continue
            if obs["tcp_error_m"] > MAX_ERROR_M or row.get("socket_drift_m",1.) > MAX_SOCKET_DRIFT_M:
                counts["unusable_measurements"] += 1
                continue
            hashes_to_check = {obs["path"]:obs["sha256"], **row["source_sha256"]}
            require_hashes(hashes_to_check)
            hashes.update(hashes_to_check)
            raw = read(Path(row["sensor_file"]))
            if (raw["model"] != row["model"] or raw["command_ns"] <= max(obs["matched_ns"]) or
                    contact_label(raw["contacts"], raw["command_ns"], raw["model"])["label"] != code):
                raise ValueError("Pre-closure sensor timestamps or independently reproduced contact label differ")
            counts["causal_observations"] += 1
            rows.append(dict(id=f"{name}:{i}", station=name, tree=job["tree"], split=split, name=row["name"],
                preclose=obs["path"], anchor=anchor["path"], observed_outcome=code, trial_record=file,
                close_feedback=row["sensor_file"], closure_wrist=row["wrist_file"]))
    save(args.result, dict(schema=SCHEMA, totals=totals, rows=rows, inputs=hashes,
                          limitations="Parked annotated fruit. Ineligible or missing samples remain explicitly unmeasured."))
    print(json.dumps(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for mode in ("freeze", "record", "audit"):
        sub = modes.add_parser(mode)
        sub.add_argument("--output", type=Path, required=True)
        if mode == "freeze":
            for key in ("catalogue", "repeat", "joint", "chain", "previous-fit", "contact-roster", "timing-roster"):
                sub.add_argument("--"+key, type=Path, required=True)
            for key in FOLDS:
                sub.add_argument("--"+key, type=int, nargs="+", required=True)
            sub.add_argument("--witness", type=Path, action="append", default=[])
            sub.add_argument("--screen", type=Path)
            sub.add_argument("--seed", type=int, default=20261121)
        elif mode == "record":
            sub.add_argument("--split", action="append", choices=FOLDS)
            sub.add_argument("--job", action="append")
        else:
            sub.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
    else:
        plan = read(args.output/"protocol.json")
        if plan["schema"] != SCHEMA:
            raise ValueError("Unexpected registry")
        require_hashes(plan["inputs"])
        require_hashes(read(Path(plan["catalogue"]))["fingerprints"])
        (record if args.command == "record" else audit)(args, plan)


if __name__ == "__main__":
    main()
