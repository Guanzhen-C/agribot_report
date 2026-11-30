"""Freeze and record same-fruit, different-parking demonstrations in domain 96."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil

from .catalog import file_hash, near_pose
from .collect import EVIDENCE, execute_trial, park_xy_yaw, read, save, simulation_slot


SCHEMA = "orchard-paired-parking-episodes-v1"
OFFSETS = (
    ("train", "center", 0., 0., 0.),
    ("train", "left", -.020, .055, .10),
    ("train", "right", .035, -.045, -.10),
    ("validation", "cross", -.055, .025, -.24),
    ("test_unseen_pose", "rotate", .015, -.040, .32),
    ("test_unseen_pose", "forward", .143, .055, .02),
)


def shifted(park, dx, dy, heading):
    x, y, yaw = park
    c, s = math.cos(yaw), math.sin(yaw)
    return [x+dx*c-dy*s, y+dx*s+dy*c, math.remainder(yaw+heading, math.tau)]


def schedule(seeds):
    trials = []
    for seed in seeds:
        for index, (split, name, dx, dy, dh) in enumerate(OFFSETS):
            park = shifted(seed["park"], dx, dy, dh)
            trials.append(dict(id=f"{seed['site']}_{name}", site=seed["site"], tree=seed["tree"],
                               split=split, index=index, park=park, context=None))
        local = trials[-len(OFFSETS):]
        training = [row["park"] for row in local if row["split"] == "train"]
        if any(near_pose(row["park"], train) for row in local if row["split"] == "test_unseen_pose" for train in training):
            raise ValueError(f"Held-out nominal parking overlaps training for {seed['site']}")
    return trials


def measured_seed(log, catalogue):
    data = read(log)
    if data["status"] not in ("demonstration_captured", "parked_arm_test_succeeded", "mission_succeeded"):
        raise ValueError(f"Anchor was not observed to finish: {log}")
    events = data["events"]
    (target,) = [item for item in events if item["event"] == "paper_target_preselected"]
    (observed,) = [item for item in events if item["event"] == "paper_parking_observed"]
    if data["harvested"] != [target["model"]] or not set(EVIDENCE[1:]) <= {item["event"] for item in events}:
        raise ValueError(f"Anchor lacks contact-to-stow evidence: {log}")
    row = catalogue[target["site"]]
    if row["split"] != "train":
        raise ValueError(f"Held-out tree cannot be a training anchor: {row['tree']}")
    return dict(site=row["site"], tree=row["tree"], park=observed["requested_xy_yaw"],
                measured=park_xy_yaw(observed["base_in_world"]), scope="physical_gazebo_harvest",
                source=str(log.resolve()), sha256=file_hash(log))


def nominal_seeds(root, catalogue, used_trees, limit):
    if not limit:
        return []
    protocol = read(root / "protocol.json")
    choices = []
    for job in protocol["jobs"]:
        if job["split"] != "train" or job["tree"] in used_trees:
            continue
        record = root / "records" / f"{job['id']}.json"
        result = read(record)
        if any(result.get(key) != value for key, value in job.items()):
            raise ValueError(f"Nominal anchor differs from frozen geometry: {record}")
        row = catalogue[job["site"]]
        if row["split"] != "train" or row["tree"] != job["tree"]:
            raise ValueError("Nominal anchor crosses the native orchard fold")
        good = sum(item["labels"] == [1, 1, 1, 1] and item["x"] is not None for item in result["candidates"])
        if good:
            choices.append((good, job, record))
    seeds = []
    for good, job, record in sorted(choices, key=lambda item: (-item[0], item[1]["id"])):
        if job["tree"] not in used_trees:
            seeds.append(dict(site=job["site"], tree=job["tree"], park=park_xy_yaw(job["base"]),
                              scope="nominal_moveit_plan_not_a_demonstration", full_reference_options=good,
                              source=str(record.resolve()), sha256=file_hash(record)))
            used_trees.add(job["tree"])
        if len(seeds) == limit:
            break
    return seeds


def prepare(args):
    catalog = args.catalog.resolve()
    by_site = {row["site"]: row for row in read(catalog)["sites"]}
    seeds = [measured_seed(log, by_site) for log in args.anchor]
    if len({row["site"] for row in seeds}) != len(seeds):
        raise ValueError("Each fruit needs one reference parking anchor")
    if args.nominal:
        if read(args.nominal / "protocol.json")["catalog_sha256"] != file_hash(catalog):
            raise ValueError("Nominal anchors belong to a different orchard catalogue")
        seeds += nominal_seeds(args.nominal, by_site, {row["tree"] for row in seeds}, args.nominal_count)
    jobs = schedule(seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.weights.resolve()
    with simulation_slot():
        destination = args.output / "paired_protocol.json"
        if destination.exists():
            raise FileExistsError("The paired parking schedule is already frozen")
        save(destination, dict(schema=SCHEMA, catalog=str(catalog), catalog_sha256=file_hash(catalog),
                               weights=str(weights), weights_sha256=file_hash(weights), budget=args.budget,
                               seeds=seeds, jobs=jobs))
    print(json.dumps(dict(sites=len(seeds), trees=len({row["tree"] for row in seeds}),
                          scheduled=Counter(row["split"] for row in jobs))), flush=True)


def load_protocol(root):
    protocol = read(root / "paired_protocol.json")
    if protocol["schema"] != SCHEMA or protocol["jobs"] != schedule(protocol["seeds"]):
        raise ValueError("Paired parking protocol version or trial schedule changed")
    catalog = Path(protocol["catalog"])
    if file_hash(catalog) != protocol["catalog_sha256"] or file_hash(Path(protocol["weights"])) != protocol["weights_sha256"]:
        raise ValueError("The frozen orchard or checkpoint has changed")
    data = read(catalog)
    for file, digest in data["fingerprints"].items():
        if file_hash(Path(file)) != digest:
            raise ValueError(f"The orchard assets or calibration changed: {file}")
    return protocol, data


def record(args):
    protocol, catalog = load_protocol(args.output)
    sites = {row["site"]: row for row in catalog["sites"]}
    results = args.output / "paired_records"
    results.mkdir(exist_ok=True)
    with simulation_slot():
        jobs = [job for job in protocol["jobs"] if job["split"] == args.split
                and not (results / f"{job['id']}.json").exists()]
        # Spread initial captures across trees before taking nearby variations of each anchor.
        jobs.sort(key=lambda row: row["index"])
        for job in jobs[:args.limit]:
            if shutil.disk_usage(args.output).free < 2*(1 << 30):
                raise RuntimeError("Less than 2 GiB free in the research output volume")
            result = execute_trial(args.output, catalog, sites[job["site"]], job, job["index"], 0,
                                   chain_weights=protocol["weights"], chain_budget=protocol["budget"])
            save(results / f"{job['id']}.json", dict(job=job, result=result))
            print(json.dumps(dict(id=job["id"], status=result["status"], reason=result.get("reason"))), flush=True)


def freeze_inputs(args):
    protocol, _ = load_protocol(args.output)
    prior = read(args.prior)
    paths = {key: [str(Path(path).resolve()) for path in prior[key]] for key in ("train", "holdout")}
    exclusions, added = [], Counter()
    for job in protocol["jobs"]:
        split = job["split"]
        if split not in ("train", "validation"):
            continue
        record = read(args.output / "paired_records" / f"{job['id']}.json")
        if record["job"] != job:
            raise ValueError("An observation does not match the frozen job")
        result = record["result"]
        if result["status"] == "accepted":
            paths["train" if split == "train" else "holdout"].append(str(Path(result["data"]).resolve()))
            added[split] += 1
        else:
            exclusions.append(dict(id=job["id"], split=split, status=result["status"], reason=result["reason"]))
    if not added["train"] or not added["validation"]:
        raise ValueError("Need physically verified captures from both train and validation")
    all_paths = paths["train"]+paths["holdout"]
    if len(set(all_paths)) != len(all_paths) or not all(Path(path).is_file() for path in all_paths):
        raise ValueError("Missing or duplicate demonstration in the input list")
    result = dict(**paths, new_verified=dict(added), exclusions=exclusions,
                  prior_sha256=file_hash(args.prior), protocol_sha256=file_hash(args.output / "paired_protocol.json"))
    with (args.output / "paired_fit_inputs.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(verified_added=dict(added), excluded=len(exclusions))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("prepare")
    init.add_argument("--catalog", type=Path, required=True)
    init.add_argument("--weights", type=Path, required=True)
    init.add_argument("--anchor", type=Path, action="append", required=True)
    init.add_argument("--nominal", type=Path, help="Supplement only training trees from a frozen chain dataset")
    init.add_argument("--nominal-count", type=int, default=3)
    init.add_argument("--budget", type=int, choices=range(1, 15), default=6)
    init.set_defaults(run=prepare)
    collect = sub.add_parser("record")
    collect.add_argument("--split", choices=("train", "validation"), required=True)
    collect.add_argument("--limit", type=int)
    collect.set_defaults(run=record)
    inputs = sub.add_parser("fit-inputs", help="Freeze all accepted captures and the fixed prior input list")
    inputs.add_argument("--prior", type=Path, required=True, help="Earlier adaptation.json for legacy input files")
    inputs.set_defaults(run=freeze_inputs)
    for command in (init, collect, inputs):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.action == "record" and args.limit is not None and args.limit < 1 or
            args.action == "prepare" and args.nominal_count < 0):
        parser.error("Invalid trial count")
    args.run(args)


if __name__ == "__main__":
    main()
