"""Replace each legacy demonstration with a distinct, newly admitted capture."""

import argparse
from collections import Counter, defaultdict, deque
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from continuous_pick_audit import MAX_CONTACT_DRIFT_M, MAX_PAUSE_S, MIN_STEM_VISIBLE_FRACTION
from export_teacher_windows import export
from grip_audit import MAX_REVERSAL_M, MAX_STEP_M
from visual_batch import INSTRUCTION, admit, capture_attempt, previous_tray_hints, read, training_jobs, write


def admitted_new(item):
    if item.get("status") != "accepted" or item.get("gripper", {}).get("custody_model") != "measured_stem_contact":
        return False
    timing = item["timing"]
    stem = item["stem_custody"]
    grip = item["grip_stability"]
    return (timing["max_pause_s"] <= MAX_PAUSE_S
            and stem["max_contact_drift_m"] <= MAX_CONTACT_DRIFT_M
            and stem["wrist_frames"] >= 5
            and stem["wrist_frames_on_stem"] / stem["wrist_frames"] >= MIN_STEM_VISIBLE_FRACTION
            and grip["max_reversal_m"] <= MAX_REVERSAL_M
            and grip["max_step_m"] <= MAX_STEP_M)


def replacements(targets, candidates):
    buckets, used = defaultdict(deque), set()
    for row in candidates:
        if not admitted_new(row):
            continue
        digest = row["hashes"][str(Path(row["raw"]) / "samples.jsonl")]
        if digest not in used:
            buckets[row["site"], row["tree"]].append(row)
            used.add(digest)
    matched, missing = [], []
    for target in targets:
        bucket = buckets[target["site"], target["tree"]]
        if bucket:
            matched.append((target, bucket.popleft()))
        else:
            missing.append(target)
    return matched, missing


def validation_candidates(primary, trees):
    for archive in sorted(primary.parent.parent.glob("validation-*")):
        if not (archive / "admission.json").is_file():
            continue
        item = read(archive / "admission.json")
        site = read(archive / "result.json")["teacher_capture"]["site"]
        if site in trees:
            yield item | dict(site=site, tree=trees[site], archive=str(archive), status="accepted")


def report(output, status, targets, matched, missing, attempts):
    write(output / "progress.json",
          dict(status=status, target=len(targets), matched=len(matched), missing=len(missing),
               attempts=len(attempts),
               replacements=[dict(old=old["archive"], new=new["archive"], site=old["site"])
                             for old, new in matched],
               missing_by_site=dict(Counter(row["site"] for row in missing)),
               recent_attempts=[{key: row[key] for key in ("site", "status", "capture_profile", "reason") if key in row}
                                for row in attempts[-5:]]))
    print(f"{status}: {len(matched)}/{len(targets)} eligible replacements, {len(attempts)} supplemental attempts",
          flush=True)


def approach_profile(site, count):
    drop = .017 if site == "background_641" else .010
    yaw = -.95 if site == "background_66" else -.32
    variants = ((.002, 0., True, False), (-.002, 0., False, True),
                (.004, 0., False, True), (0., -.12, True, True),
                (-.004, 0., True, True), (.005, .12, False, True),
                (-.001, .18, True, True), (0., 0., False, False))
    delta, yaw_delta, reference, wide = variants[count % len(variants)]
    return dict(stem_drop_m=round(min(.018, max(0., drop + delta)), 3),
                right_yaw_rad=round(yaw + yaw_delta, 3), reference_view=reference, wide_wrist_scout=wide)


def recover_teardown_captures(output, attempts):
    recovered = []
    for row in attempts:
        if row.get("reason") != "Runner exited with status 124":
            continue
        archive = Path(row["archive"])
        last_lines = (archive / "worker.log").read_text().splitlines()[-18:]
        if not any("stop_group(process)" in line for line in last_lines) or last_lines[-1] != "KeyboardInterrupt":
            continue
        try:
            evidence = admit(archive, row["site"], 5, require_stable_grip=True)
        except (ValueError, KeyError, OSError):
            continue
        recovered.append({k: v for k, v in row.items() if k != "reason"} | evidence |
                         dict(status="accepted", recovery="verified_data_before_gazebo_shutdown_timeout"))
    if recovered:
        write(output / "recovered_admissions.json", recovered)
    return recovered


def witnessed_approach(row):
    from experiments.apple_vision_rl.parked_scene import MountedArm

    archive = Path(row["archive"])
    result = read(archive / "result.json")
    stamp = result["grip"]["sim_s"] - .12
    raw = archive / "continuous" / row["site"] / "samples.jsonl"
    first_wrist = result["wrist"][-3]["stamp_ns"]
    with raw.open() as stream:
        samples = list(map(json.loads, stream))
    measured = min(samples, key=lambda sample: abs(sample["t_ns"] / 1e9 - stamp))
    initial = min(samples, key=lambda sample: abs(sample["t_ns"] - first_wrist))
    forward = Rotation.from_quat(measured["measured"][3:7]).apply([0., 0., 1.])
    base = read(archive / "measured_base.json")["base_in_world"]
    up = Rotation.from_quat(base[3:]).inv().apply([0., 0., 1.])
    arm = MountedArm(ET.parse(archive / "scene/vehicle.urdf").getroot())
    shoulder = sum((part[0] for part in arm.parts[:2]), np.zeros(3))
    tangent = np.asarray(result["wrist"][-1]["nominal"]) - shoulder
    tangent -= (tangent @ up) * up
    vertical = float(np.clip(forward @ up, -1., 1.))
    direction = forward - vertical * up
    azimuth = math.atan2(up @ np.cross(tangent, direction), tangent @ direction)
    return [round(azimuth, 2), round(math.asin(vertical), 2)], initial["measured_joints"][:6]


def refined_profile(site, number, history, legacy_rows):
    for row in reversed(history):
        if row.get("status") == "accepted" and row.get("capture_profile", {}).get("approach_joints") is not None:
            return row["capture_profile"].copy()
    complete = []
    for row in history:
        proof = Path(row["archive"]) / "result.json"
        if not proof.is_file() or read(proof).get("phase") != "tray_and_stow_verified":
            continue
        reason = row.get("reason", "")
        recoil = re.search(r"([0-9.]+) mm reversal", reason)
        score = 0. if row["status"] == "accepted" else float(recoil[1]) if recoil else .15
        if reason.startswith("Idle interval"):
            score -= .01
        complete.append((score, row))
    ranked = [row for _, row in sorted(complete, key=lambda item: item[0])]
    i = number - 8
    seed = ranked[i % len(ranked)] if ranked else legacy_rows[i % len(legacy_rows)]
    profile = approach_profile(site, number)
    profile.update(seed.get("capture_profile", {}))
    angles, joints = witnessed_approach(seed)
    profile.update(approach_hint=angles, approach_joints=joints, reference_view=False,
                   carry_speed_m_s=(.040, .035, .030, .044)[i % 4],
                   finger_damping=(12., 16., 8., 18.)[i % 4])
    profile["stem_drop_m"] = min(.018, max(0., round(profile["stem_drop_m"] + (0., 0., -.002, .002)[i % 4], 3)))
    return profile


def publish(output, matched):
    batch = output / "batch"
    batch.mkdir(exist_ok=True)
    items = []
    for old, new in matched:
        archive = batch / Path(old["archive"]).name
        actual = Path(new["archive"]).resolve(strict=True)
        if archive.is_symlink():
            if archive.resolve(strict=True) != actual:
                raise ValueError(f"Replacement archive changed for {archive.name}")
        else:
            archive.symlink_to(actual, target_is_directory=True)
        items.append(new | dict(archive=str(archive), replaces=old["archive"], capture_archive=str(actual)))
    write(batch / "index.json", dict(status="finished", instruction=INSTRUCTION,
                                     attempts=items, accepted=len(items), expected_attempts=len(items),
                                     usable_windows=sum(row["stats"]["usable"] for row in items)))
    export(batch, output / "train.json")


def collect(legacy, primary, output, retry_passes):
    targets = [row for row in read(legacy)["attempts"] if row["status"] == "accepted"]
    if not targets:
        raise ValueError("No original demonstrations to replace")
    trees = {row["site"]: row["tree"] for row in targets}
    original = read(primary)
    options = dict(original["collection_plan"]["options"])
    paths = ("report", "split", "bench", "fixed_plugin", "layout")
    for field in paths:
        if options.get(field):
            options[field] = Path(options[field])
    options.update(output=output / "captures", reference_view=False, wide_wrist_scout=False,
                   retry_alternate_views=False)
    args = SimpleNamespace(**options)
    sys.path.insert(0, str(args.report))
    jobs = {row["site"]: row for row in training_jobs(args.split, list(trees))}
    if any(jobs[site]["tree"] != tree for site, tree in trees.items()):
        raise ValueError("A legacy fruit is associated with a different training tree")

    args.output.mkdir(exist_ok=True)
    attempts = [read(path) for path in sorted(args.output.glob("[0-9]*-*/admission.json"))]
    validations = list(validation_candidates(primary, trees))
    recoveries = recover_teardown_captures(output, attempts)
    while True:
        source = read(primary)
        matched, missing = replacements(targets, [*source["attempts"], *validations, *attempts, *recoveries])
        if source["status"] == "finished" or not missing:
            break
        report(output, "waiting_for_current_batch", targets, matched, missing, attempts)
        time.sleep(30)

    previous = previous_tray_hints(legacy)
    for site, proven in previous_tray_hints(primary).items():
        previous[site] = list(dict.fromkeys([*proven, *previous.get(site, ())]))
    trials = Counter(row["site"] for row in attempts)
    while missing:
        pending = {row["site"] for row in missing if trials[row["site"]] < retry_passes}
        if not pending:
            report(output, "remaining_sites_need_refinement", targets, matched, missing, attempts)
            return
        if min(shutil.disk_usage(output).free, shutil.disk_usage("/tmp").free) < 5 * 1024**3:
            report(output, "low_disk_space", targets, matched, missing, attempts)
            return
        site = min(pending, key=lambda key: (trials[key], jobs[key]["tree"], key))
        number = trials[site]
        profile = approach_profile(site, number)
        if number >= 8:
            profile = refined_profile(site, number, [row for row in attempts if row["site"] == site],
                                      [row for row in targets if row["site"] == site])
        job = jobs[site] | dict(round=1 + number, capture_profile=profile)
        report(output, "collecting", targets, matched, missing, attempts)
        row = capture_attempt(args, job, len(attempts) + 1, previous)
        trials[site] += 1
        attempts.append(row)
        matched, missing = replacements(targets, [*source["attempts"], *validations, *attempts, *recoveries])
    publish(output, matched)
    report(output, "finished", targets, matched, missing, attempts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "primary", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    parser.add_argument("--retry-passes", type=int, default=8)
    args = parser.parse_args()
    if args.retry_passes < 1:
        parser.error("A site needs at least one supplemental attempt")
    with (args.output / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.legacy, args.primary, args.output, args.retry_passes)


if __name__ == "__main__":
    main()
