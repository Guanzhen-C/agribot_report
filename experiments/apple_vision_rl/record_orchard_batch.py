"""Record verified orchard demonstrations from a list of parked fruit stations."""

import argparse
import json
from pathlib import Path
import re
import subprocess


def save_results(output, records):
    accepted = [row for row in records if row["status"] == "accepted"]
    training = sorted({row["site"] for row in accepted if row["split"] == "train"})
    holdout = sorted({row["site"] for row in accepted if row["split"] == "holdout"})
    report = dict(attempts=len(records), accepted=len(accepted),
                  distinct_fruit=len(set(training) | set(holdout)),
                  train_sites=training, holdout_sites=holdout,
                  overlapping_fruit=sorted(set(training) & set(holdout)), episodes=records)
    path = output / "collection.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2)+"\n")
    tmp.replace(path)


def record(args):
    jobs = json.loads(args.jobs.read_text())
    prefixes = [job["name"] for job in jobs]
    if len(prefixes) != len(set(prefixes)) or any(not re.fullmatch(r"[a-z0-9_]+", name) for name in prefixes):
        raise ValueError("Job names must be unique lowercase ASCII identifiers")
    for job in jobs:
        if (job["split"] not in ("train", "holdout") or job["side"] not in ("left", "right") or
                len(job["park"]) != 3 or ("pair" in job) == ("background" in job)):
            raise ValueError(f"Invalid orchard recording job: {job['name']}")
    launcher = Path(__file__).with_name("run_full_local.sh").resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    index = output / "collection.json"
    records = json.loads(index.read_text())["episodes"] if args.resume and index.exists() else []
    complete = {row["name"]: row for row in records}
    supplied = {job["name"]: job for job in jobs}
    if any(name not in supplied or any(row.get(k) != v for k, v in supplied[name].items())
           for name, row in complete.items()):
        raise ValueError("The resumed job list does not match previously recorded jobs")
    for job in jobs:
        name = job["name"]
        if name in complete:
            continue
        episode = output / name
        retry = 1
        while episode.exists() or (output / f"{episode.name}.log").exists():
            retry += 1
            episode = output / f"{name}_attempt{retry}"
        command = ["bash", str(launcher), "--source", str(args.source.resolve()), "--output", str(episode),
                   "--arm-only", "--record-vla-task", "--task-side", job["side"],
                   "--test-offset-mm", str(job["offset_mm"]), "--park-pose", *map(str, job["park"])]
        pair_flag = "--task-pair" if "pair" in job else "--promote-background"
        command.extend([pair_flag, *map(str, job.get("pair") or job["background"])])
        if "camera_origin" in job:
            command.extend(["--task-camera-origin", *map(str, job["camera_origin"])])
        if args.wood_cache:
            command.extend(["--training-wood-cache", str(args.wood_cache.resolve())])
        with (output / f"{episode.name}.log").open("x") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        row, mission = dict(job, status="rejected", directory=str(episode)), {}
        try:
            mission = json.loads((episode / "mission.json").read_text())
            harvest = json.loads((episode / "harvest.json").read_text())
            data = episode / "whole_task/demonstration.npz"
            selected = next(event for event in harvest["events"] if event["event"] == "vla_target_selected")
            if process.returncode or mission["status"] != "demonstration_captured" or not data.is_file():
                raise RuntimeError(mission.get("error", "No complete grasp-to-stow demonstration"))
            evidence = {event["event"] for event in harvest["events"]}
            if not {"stem_contacts_confirmed", "stem_detached_from_tree", "fruit_deposited", "arm_stowed"} <= evidence:
                raise RuntimeError("Missing contact, detach, deposit or stow evidence")
            manifest = mission["manifest"]
            stem = manifest["fruit_socket_to_branch_m"][selected["model"]]
            row.update(status="accepted", site=selected["site"], model=selected["model"], stem_m=stem,
                       demonstration=str(data))
        except (OSError, StopIteration, KeyError, RuntimeError) as error:
            row["reason"] = str(error) or mission.get("error", "No selected fruit")
        records.append(row)
        save_results(output, records)
        print(json.dumps({k: row[k] for k in ("name", "status", "site", "reason") if k in row}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wood-cache", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume unrecorded jobs, preserving prior attempts")
    record(parser.parse_args())


if __name__ == "__main__":
    main()
