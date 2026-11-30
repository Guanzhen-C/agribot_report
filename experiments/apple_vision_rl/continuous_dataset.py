"""Build visual anchors and action windows from the passive orchard recorder."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .continuous_chunk import (MAX_CAMERA_AGE_NS, MAX_CMD_AGE_NS, MAX_JOINT_AGE_NS,
                               MAX_STEREO_SKEW_NS, PERIOD_NS, SCHEMA, check_horizon,
                               pose_array, relative_actions, safe_actions)


@dataclass(frozen=True)
class Window:
    tracks: tuple[Path, Path]
    stamp_ns: int
    measured: np.ndarray
    actions: np.ndarray


def age_allowed(row, field, limit):
    value = row.get(field)
    return type(value) is int and value > 0 and 0 <= row["t_ns"] - value <= limit


def read_windows(folder, horizon):
    check_horizon(horizon)
    with (folder / "samples.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if any(type(row.get("t_ns")) is not int or row["t_ns"] <= 0
           or row["t_ns"] % PERIOD_NS or not age_allowed(row, "command_ns", MAX_CMD_AGE_NS)
           or not age_allowed(row, "feedback_ns", MAX_JOINT_AGE_NS) for row in rows):
        raise ValueError("Invalid control or joint-feedback timestamps in the simulation episode")
    stamps = [row["t_ns"] for row in rows]
    if any(a >= b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Control samples must be strictly ordered")
    if not rows:
        return [], dict(control_ticks=0, with_images=0, usable=0, broken=0, out_of_bounds=0)
    measured = pose_array([row["measured"] for row in rows])
    targets = pose_array([row["target"] for row in rows])
    names = [(row.get("wrist"), row.get("overview")) for row in rows]
    windows, broken, out_of_bounds = [], 0, 0
    for i, (paths, row) in enumerate(zip(names, rows, strict=True)):
        if paths == (None, None):
            continue
        if (paths != (f"{row['t_ns']}_wrist.jpg", f"{row['t_ns']}_overview.jpg")
                or not age_allowed(row, "wrist_ns", MAX_CAMERA_AGE_NS)
                or not age_allowed(row, "overview_ns", MAX_CAMERA_AGE_NS)
                or abs(row["wrist_ns"] - row["overview_ns"]) > MAX_STEREO_SKEW_NS):
            raise ValueError("Images must be a synchronized observation of both actual cameras")
        images = tuple(folder / name for name in paths)
        if not all(path.is_file() for path in images):
            raise ValueError("A recorded camera frame is missing")
        stop = i + horizon
        if stop >= len(rows) or stamps[stop] - stamps[i] != horizon * PERIOD_NS:
            broken += 1
            continue
        actions = relative_actions(measured[i], targets[i+1:stop+1])
        try:
            actions = safe_actions(actions).astype(np.float32)
        except ValueError:
            out_of_bounds += 1
            continue
        windows.append(Window(images, stamps[i], measured[i], actions))
    return windows, dict(control_ticks=len(rows), with_images=sum(w is not None for w, _ in names),
                         usable=len(windows), broken=broken, out_of_bounds=out_of_bounds)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_recording(folder, proof):
    receipt_file = folder / "recording.json"
    record = json.loads(receipt_file.read_text())
    run, site = Path(record["source"]), record["site"]
    if (record["schema"], record["period_ns"], record["terminal_hold_observed"], folder.name) != (
            SCHEMA, PERIOD_NS, True, site):
        raise ValueError("The recorder must witness the complete manipulation window")
    if proof != run.parent / "verified_snapshot.json":
        raise ValueError("The training proof must be the independent audit of this recorder's route")
    verified = json.loads(proof.read_text())
    routes = [p for p in verified["passes"] if p["run"] == str(run) and p["state"] == "complete_route"
              and site in p["picks"] and [w["waypoint"] for w in p["waypoint_passes"]] == list(range(1, 24))]
    if len(routes) != 1:
        raise ValueError("This original apple has no independently verified 23-point completion")
    accepted_path = run / "episodes" / site / "accepted.json"
    accepted = json.loads(accepted_path.read_text())
    if accepted["site"] != site or any(sha256(Path(p)) != h for p, h in accepted["inputs"].items()):
        raise ValueError("The approved pick evidence is missing or was modified")
    harvest_file = run / "episodes" / site / "harvest.json"
    events = json.loads(harvest_file.read_text())["events"]
    policy_times = [event["sim_time"] for event in events if event["event"] == "task_policy_step"]
    first, last, total = None, None, 0
    with (folder / "samples.jsonl").open() as stream:
        for line in stream:
            total += 1
            stamp = json.loads(line)["t_ns"] / 1e9
            first = stamp if first is None else first
            last = stamp
    if (not policy_times or total != record["samples"] or first is None or first > policy_times[0] + .35
            or last < policy_times[-1] - .40):
        raise ValueError("The continuous recording does not cover the independently audited expert pick")
    return site, [receipt_file, folder / "samples.jsonl", proof, accepted_path, harvest_file]


def letterbox(frame, size=256):
    frame = frame.convert("RGB")
    frame.thumbnail((size, size), getattr(Image, "Resampling", Image).LANCZOS)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(frame, ((size-frame.width)//2, (size-frame.height)//2))
    return np.asarray(canvas).transpose(2, 0, 1)


def image_for(path, size=256):
    with Image.open(path) as frame:
        return letterbox(frame, size)


def images_for(window, size=256):
    return np.stack([image_for(path, size) for path in window.tracks])
