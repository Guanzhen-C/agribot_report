"""Collect and admit synchronized demonstrations from the parked RGB-D teacher."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


INSTRUCTION = "Pick the apple by its stem and place it in the tray."
PERIOD_NS = 100_000_000
HORIZON = 16


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def training_jobs(split, sites):
    groups = read(split)["groups"]
    withheld = {row["tree"] for name in ("validation", "test") for row in groups[name]}
    jobs = {}
    for row in groups["training"]:
        site = row["site"]
        if not row.get("run") or row["tree"] in withheld or (sites and site not in sites) or site in jobs:
            continue
        run = Path(row["run"])
        reference = run / "episodes" / site / "accepted.json"
        snapshot = run.parent / "verified_snapshot.json"
        if not (reference.is_file() and snapshot.is_file()):
            continue
        if any(entry["run"] == str(run) and entry["state"] == "complete_route" and site in entry["picks"]
               and [w["waypoint"] for w in entry["waypoint_passes"]] == list(range(1, 24))
               for entry in read(snapshot).get("passes", ())):
            jobs[site] = dict(site=site, tree=row["tree"], reference=str(reference))
    if sites:
        missing = set(sites) - jobs.keys()
        if missing:
            raise ValueError(f"No verified training reference for {sorted(missing)}")
        return [jobs[site] for site in sites]

    # Spread the first pass across trees before sampling additional fruit on a tree.
    tree_counts = {}
    ordered = []
    for job in sorted(jobs.values(), key=lambda row: (row["tree"], row["site"])):
        tree = job["tree"]
        ordinal = tree_counts.get(tree, 0)
        tree_counts[tree] = ordinal + 1
        ordered.append((ordinal, tree, job))
    return [job for _, _, job in sorted(ordered, key=lambda item: item[:2])]


def previous_tray_hints(index):
    hints = {}
    if index is None:
        return hints
    for row in read(index)["attempts"]:
        if row["status"] != "accepted":
            continue
        archive = index.parent / Path(row["archive"]).name
        carry = read(archive / "result.json")["carry"]
        rotation = carry["rotvec_rad"] if "rotvec_rad" in carry else [0., 0., carry["yaw"]]
        hint = (*carry["slot"], *rotation)
        choices = hints.setdefault(row["site"], [])
        if hint not in choices:
            choices.append(hint)
    return hints


def admit(run, site, jaw_extension_mm=None, *, require_stable_grip=False):
    from experiments.apple_vision_rl.continuous_dataset import read_windows, sha256

    result = read(run / "result.json")
    capture = result.get("teacher_capture", {})
    if result["phase"] != "tray_and_stow_verified" or "error" in result or capture.get("site") != site:
        raise ValueError(result.get("error", "No verified visual harvest"))
    model = capture["fruit"]
    grip, detach, release = (result[key] for key in ("grip", "detach", "release"))
    if not (grip["fruit"] == detach["fruit"] == release["fruit"] == model and detach["left"] and detach["right"]
            and grip["sim_s"] < detach["sim_s"] < release["sim_s"] and release["stem_broken"]):
        raise ValueError("No ordered bilateral grasp, detachment and release of the same fruit")
    tray = result["tray"]
    if (len(tray) != 5 or not all(row["inside_tray"] and row["model"] == model for row in tray)
            or not all(a["sim_s"] < b["sim_s"] for a, b in zip(tray, tray[1:]))
            or not result["tray_after_stow"]["inside_tray"] or result["tray_after_stow"]["model"] != model):
        raise ValueError("No stable tray deposit after stowing")
    if not (len(result["wrist"]) >= 3 and all(row["stem"] for row in result["wrist"][-3:])
            and result["wrist"][-1]["stamp_ns"] < grip["sim_s"] * 1e9):
        raise ValueError("No fresh wrist stem track leading to the grasp")
    raw = run / "continuous" / site
    receipt = read(raw / "recording.json")
    windows, stats = read_windows(raw, HORIZON)
    if (not receipt["terminal_hold_observed"] or receipt["samples"] != stats["control_ticks"]
            or receipt["camera_samples"] != stats["with_images"]):
        raise ValueError("The recorder did not cover the terminal arm state")
    times = [window.stamp_ns / 1e9 for window in windows]
    contact_windows = sum(t <= grip["sim_s"] <= t + HORIZON * PERIOD_NS / 1e9 for t in times)
    carry_windows = sum(detach["sim_s"] <= t < release["sim_s"] for t in times)
    if len(windows) < HORIZON or not (contact_windows and carry_windows):
        raise ValueError("Insufficient synchronized action windows around closing or carrying")
    trace = run / "stem_trace.jsonl"
    proofs = [run / "result.json", trace, raw / "recording.json", raw / "samples.jsonl"]
    gripper = result.get("gripper")
    installed_extension = gripper.get("extension_mm") if gripper else 0
    if jaw_extension_mm is not None and installed_extension != jaw_extension_mm:
        raise ValueError("The run did not use the requested jaws")
    if gripper:
        geometry = run / "gripper.json"
        if read(geometry) != gripper:
            raise ValueError("Jaw geometry does not match the run result")
        if gripper.get("extension_mm"):
            with trace.open() as stream:
                criteria = json.loads(stream.readline())
            if (criteria["event"] != "criteria" or
                    not math.isclose(criteria["tcp_z_m"], gripper["tcp_in_shell_m"][2], abs_tol=1e-8)):
                raise ValueError("The contact model did not use the staged tool center")
        proofs.append(geometry)
    stability = {}
    if require_stable_grip:
        from grip_audit import audit

        if not gripper or not gripper.get("finger_actuator_sha256"):
            raise ValueError("The run did not load the research finger effort actuator")
        grip_motion = run / "grip_motion.jsonl"
        stability["grip_stability"] = audit(grip_motion, result)
        proofs.append(grip_motion)
    if gripper and gripper.get("custody_model") == "measured_stem_contact":
        from continuous_pick_audit import MAX_PAUSE_S, command_timing, contact_and_camera

        commands = run / "arm_commands.jsonl"
        timing = command_timing(commands, detach["sim_s"])
        if timing["max_pause_s"] > MAX_PAUSE_S:
            raise ValueError(f"Idle interval between actions exceeded {MAX_PAUSE_S:.0f} s "
                             f"({timing['max_pause_s']:.2f} s)")
        stability["timing"] = timing
        stability["stem_custody"] = contact_and_camera(run, raw, result)
        proofs.extend((commands, run / "scene/world.sdf"))
    return dict(schema=receipt["schema"], raw=str(raw.relative_to(run)), instruction=INSTRUCTION,
                stats=stats, contact_windows=contact_windows, carry_windows=carry_windows,
                gripper=gripper or {"tool": "lite6_stock"},
                hashes={str(path.relative_to(run)): sha256(path) for path in proofs}, **stability)


def archived_outcome(output, index, job):
    archive = output / f"{index:03d}-{job['site']}"
    outcome = read(archive / "admission.json")
    if (any(outcome.get(key) != value for key, value in job.items())
            or outcome.get("archive") != str(archive)
            or outcome.get("status") not in ("accepted", "rejected")):
        raise ValueError(f"Episode {index} does not match the collection queue")
    return outcome


def restore_progress(output, queue, settings, plan):
    summary = read(output / "index.json")
    if summary["status"] not in ("paused", "running", "low_disk_space"):
        raise ValueError(f"Cannot resume a batch with status {summary['status']}")
    if any(summary.get(key) != value for key, value in settings.items()):
        raise ValueError("The restored settings differ from the recorded batch")
    if summary.get("collection_plan", plan) != plan:
        raise ValueError("The original collection queue or runner options changed")
    attempts = summary["attempts"]
    if len(attempts) > len(queue):
        raise ValueError("The batch checkpoint has more entries than its queue")
    for index, outcome in enumerate(attempts, 1):
        if archived_outcome(output, index, queue[index-1]) != outcome:
            raise ValueError(f"Episode {index} differs from its saved admission")
    # The archive is committed before the index, so recover a complete episode
    # if power was lost between the two writes.
    while len(attempts) < len(queue):
        index = len(attempts) + 1
        job = queue[index-1]
        archive = output / f"{index:03d}-{job['site']}"
        if not archive.exists():
            break
        if not (archive / "admission.json").is_file():
            interrupted = Path(tempfile.mkdtemp(prefix=".interrupted-", dir=output))
            archive.rename(interrupted / archive.name)
            break
        attempts.append(archived_outcome(output, index, job))
    accepted = [row for row in attempts if row["status"] == "accepted"]
    summary.update(status="running", collection_plan=plan, accepted=len(accepted),
                   usable_windows=sum(row["stats"]["usable"] for row in accepted))
    summary.pop("next_attempt", None)
    return summary


def capture_attempt(args, job, index, hints):
    source = Path(__file__).resolve().parent
    site = job["site"]
    stage = Path(tempfile.mkdtemp(prefix="agribot-visual-episode-", dir="/tmp"))
    run = stage / "run"
    archive = args.output / f"{index:03d}-{site}"
    command = ["timeout", "--signal=INT", "--kill-after=15s", "240s", "bash",
               str(args.report / "experiments/orbot_baseline/run.sh"),
               "--reference", job["reference"], "--bench", str(args.bench),
               "--fixed-plugin", str(args.fixed_plugin), "--output", str(run),
               "--pick", "--record-episode", "--shadow-fallback"]
    profile = job.get("capture_profile", {})
    if job.get("policy_fit"):
        command += ["--recover-from-policy", "--policy-fit", job["policy_fit"],
                    "--policy-chunks", str(job["policy_chunks"])]
    if site == "background_641" and args.layout:
        command += ["--layout", str(args.layout)]
        yaw, drop = -.32, .017
    else:
        command.append("--fruit-fill")
        yaw, drop = (-.95 if site == "background_66" else -.32), .010
    command += ["--right-yaw", str(profile.get("right_yaw_rad", yaw)),
                "--stem-drop-m", str(profile.get("stem_drop_m", drop))]
    alternate = args.retry_alternate_views and job["round"] > 1
    if args.wide_wrist_scout or alternate or profile.get("wide_wrist_scout"):
        command.append("--wide-wrist-scout")
    if args.reference_view or alternate or profile.get("reference_view"):
        command.append("--reference-view")
    if profile.get("approach_hint") is not None:
        command += ["--approach-hint", *map(str, profile["approach_hint"])]
    if profile.get("approach_joints") is not None:
        command += ["--approach-joints", *map(str, profile["approach_joints"])]
    if profile.get("carry_speed_m_s") is not None:
        command += ["--carry-speed-m-s", str(profile["carry_speed_m_s"])]
    if profile.get("finger_damping") is not None:
        command += ["--finger-damping", str(profile["finger_damping"])]
    if args.jaw_extension_mm:
        command += ["--jaw-extension-mm", str(args.jaw_extension_mm)]
        for hint in hints.get(site, ())[:3]:
            command += ["--tray-hint", *map(str, hint)]
    environment = dict(os.environ, AGRIBOT_VISION_PYTHON=str(source / "camera_entry.sh"),
                       ROS_HOME=str(stage / "ros"), XDG_CACHE_HOME=str(stage / "cache"))
    with (stage / "worker.log").open("x") as log:
        status = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
    try:
        if not (run / "result.json").exists():
            raise ValueError(f"No terminal result, runner exit code {status}")
        admitted = admit(run, site, args.jaw_extension_mm, require_stable_grip=bool(args.jaw_extension_mm))
        if status:
            raise ValueError(f"Runner exited with status {status}")
    except (OSError, KeyError, TypeError, ValueError) as failure:
        outcome = job | dict(status="rejected", reason=str(failure), archive=str(archive))
    else:
        outcome = job | dict(status="accepted", archive=str(archive), **admitted)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=args.output) as pending:
        bundle = Path(pending) / archive.name
        if run.is_dir():
            shutil.copytree(run, bundle, symlinks=True)
        else:
            bundle.mkdir()
        shutil.copy2(stage / "worker.log", bundle / "worker.log")
        write(bundle / "admission.json", outcome)
        bundle.rename(archive)
    shutil.rmtree(stage)
    return outcome


def run_queue(args, queue, hints, summary):
    completed = len(summary["attempts"])
    preview = summary["attempts"][:args.preview_repetitions]
    if len(preview) == args.preview_repetitions and sum(row["status"] == "accepted" for row in preview) < args.preview_minimum:
        summary["status"] = "validation_failed"
        write(args.output / "index.json", summary)
        return
    write(args.output / "index.json", summary)
    for index, job in enumerate(queue[completed:], completed + 1):
        if shutil.disk_usage(args.output).free < 5 * 1024**3 or shutil.disk_usage("/tmp").free < 5 * 1024**3:
            summary["status"] = "low_disk_space"
            break
        outcome = capture_attempt(args, job, index, hints)
        if outcome["status"] == "accepted":
            summary["accepted"] += 1
            summary["usable_windows"] += outcome["stats"]["usable"]
        summary["attempts"].append(outcome)
        write(args.output / "index.json", summary)
        print(json.dumps(outcome, ensure_ascii=False), flush=True)
        if index == args.preview_repetitions and summary["accepted"] < args.preview_minimum:
            summary["status"] = "validation_failed"
            write(args.output / "index.json", summary)
            break
    else:
        summary["status"] = "finished"
    write(args.output / "index.json", summary)


def collect(args):
    jobs = training_jobs(args.split, args.site)
    if not jobs:
        raise ValueError("No eligible training references")
    trees = {job["tree"] for job in jobs}
    print(json.dumps({"registered_sites": len(jobs), "registered_trees": len(trees)}), flush=True)
    if args.list_only:
        return
    hints = previous_tray_hints(args.previous_batch)
    pilot = training_jobs(args.split, args.pilot_site) if args.pilot_site else []
    queue = [job | dict(round=0) for job in pilot]
    queue += [job | dict(round=number) for number in range(1, args.rounds + 1) for job in jobs]
    queue = queue[:args.limit]
    if args.preview_repetitions > len(queue):
        raise ValueError("The initial validation requires more jobs than the requested queue")
    settings = dict(split=str(args.split), instruction=INSTRUCTION, expected_attempts=len(queue),
                    jaw_extension_mm=args.jaw_extension_mm,
                    previous_batch=str(args.previous_batch) if args.previous_batch else None,
                    registered_sites=len(jobs), registered_trees=len(trees))
    plan = dict(jobs=queue, options={key: str(value) if isinstance(value, Path) else value
                                    for key, value in vars(args).items() if key not in ("resume", "list_only")})
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.report))
    with (args.output / ".collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This batch already has a running collector") from error
        if args.resume:
            summary = restore_progress(args.output, queue, settings, plan)
            print(json.dumps({"resuming_at": len(summary["attempts"]) + 1,
                              "previously_accepted": summary["accepted"]}), flush=True)
        else:
            summary = dict(settings, attempts=[], accepted=0, usable_windows=0, status="running",
                           collection_plan=plan)
        run_queue(args, queue, hints, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for name in ("bench", "fixed-plugin", "output", "split"):
        parser.add_argument(f"--{name}", required=True, type=path)
    parser.add_argument("--report", type=path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--layout", type=path)
    parser.add_argument("--previous-batch", type=path, help="Use verified release poses as planning hints")
    parser.add_argument("--site", action="append", default=[])
    parser.add_argument("--pilot-site", action="append", default=[])
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--preview-repetitions", type=int, default=0)
    parser.add_argument("--preview-minimum", type=int, default=0)
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted batch in its existing output path")
    parser.add_argument("--wide-wrist-scout", action="store_true")
    parser.add_argument("--reference-view", action="store_true")
    parser.add_argument("--retry-alternate-views", action="store_true",
                        help="Use the historical approach and wider wrist survey after the first round")
    parser.add_argument("--jaw-extension-mm", type=int, choices=(0, 5, 10), default=5,
                        help="0 uses the stock gripper. The default is the 5 mm tapered jaw.")
    args = parser.parse_args()
    if min(args.limit, args.rounds) < 1 or not 0 <= args.preview_minimum <= args.preview_repetitions:
        parser.error("Use positive queue sizes and a valid validation count")
    collect(args)


if __name__ == "__main__":
    main()
