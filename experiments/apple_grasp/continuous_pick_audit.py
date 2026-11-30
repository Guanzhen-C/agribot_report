"""Measure inter-command pauses and confirm the carried stem in original wrist images."""

import bisect
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


MAX_PAUSE_S = 4.0
MAX_CONTACT_DRIFT_M = .003
MIN_STEM_VISIBLE_FRACTION = .85


def items(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def command_timing(path, detach_s):
    commands = items(path)
    if len(commands) < 2:
        raise ValueError("No recorded sequence of arm and jaw commands")
    times = np.asarray([row["sim_time_ns"] / 1e9 for row in commands])
    lengths = np.asarray([sum(row["delays_sec"]) for row in commands])
    if not (np.isfinite(times).all() and np.isfinite(lengths).all()
            and np.all(np.diff(times) >= 0) and np.all(lengths >= 0)):
        raise ValueError("Invalid arm command timing")
    gaps = np.maximum(0., np.diff(times) - lengths[:-1])
    carry_gaps = gaps[times[1:] >= detach_s]
    if not len(carry_gaps):
        raise ValueError("No arm commands after stem detachment")
    return dict(max_pause_s=float(gaps.max()), max_after_detach_s=float(carry_gaps.max()))


def wrist_projection(world, points, tcp):
    sensor = ET.parse(world).find(".//sensor[@name='apple_rl_wrist']")
    x, y, z, roll, pitch, yaw = map(float, sensor.findtext("pose").split())
    width = int(sensor.findtext("camera/image/width"))
    height = int(sensor.findtext("camera/image/height"))
    f = width / (2 * math.tan(float(sensor.findtext("camera/horizontal_fov")) / 2))
    pn = Rotation.from_euler("xyz", [roll, pitch, yaw]).inv().apply(points + tcp - [x, y, z])
    lx, ly, lz = pn.T
    with np.errstate(invalid="ignore", divide="ignore"):
        pixels = np.column_stack((width / 2 - .5 - f * ly / lx, height / 2 - .5 - f * lz / lx))
    valid = (lx >= float(sensor.findtext("camera/clip/near"))) & np.isfinite(pixels).all(axis=1)
    return pixels, valid


def image_contains_stem(path, x, y):
    with Image.open(path) as image:
        if not (4 <= x < image.width - 4 and 4 <= y < image.height - 4):
            return False
        r, g, b = np.asarray(image.crop((x-3, y-3, x+4, y+4)).convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    # The native orchard stem is dark brown. The green pads and red fruit are
    # chromatically distinct even when the stem is in shadow.
    brown = (r >= 24) & (r >= g + 6) & (g >= b + 6) & (3 * g >= 2 * r)
    return np.count_nonzero(brown) >= 7


def contact_and_camera(run, raw, result):
    model = result["detach"]["fruit"]
    start, end = result["detach"]["sim_s"], result["release_command_sim_s"]
    rows = items(run / "stem_trace.jsonl")
    if not rows[0].get("contact_custody"):
        raise ValueError("The Gazebo stem was not held at its measured pinch point")
    anchor = [row for row in rows if row["event"] == "pinch_anchor" and row.get("fruit") == model]
    keep = [row for row in rows if row["event"] == "pinch_custody" and row.get("fruit") == model
            and start <= row["sim_s"] < end]
    if len(anchor) != 1 or abs(anchor[0]["sim_s"] - start) > .004 or len(keep) < 5:
        raise ValueError("No complete stem contact trajectory after detachment")
    times = [row["sim_s"] for row in keep]
    errors = np.asarray([row["error_m"] for row in keep])
    gap = np.diff([start, *times, end])
    if np.any(gap < 0.) or max(gap) > .13 or not np.isfinite(errors).all():
        raise ValueError("Incomplete measured stem contact during tray transfer")
    peak = float(errors.max())
    if peak > MAX_CONTACT_DRIFT_M:
        raise ValueError(f"The carried stem moved {peak*1000:.2f} mm out of its pinch origin")
    pixels, valid = wrist_projection(run / "scene/world.sdf",
                                     np.asarray([row["point_in_tcp_m"] for row in keep]),
                                     np.asarray(result["gripper"]["tcp_in_shell_m"]))
    visible = checked = 0
    for row in items(raw / "samples.jsonl"):
        if not row.get("wrist"):
            continue
        stamp = row["wrist_ns"] / 1e9
        if not start + .08 <= stamp <= end - .08:
            continue
        i = bisect.bisect_left(times, stamp)
        options = range(max(0, i-1), min(i+1, len(times)))
        nearest = min(options, key=lambda j: abs(times[j] - stamp))
        checked += 1
        if valid[nearest] and abs(times[nearest] - stamp) <= .07:
            x, y = np.rint(pixels[nearest]).astype(int)
            visible += image_contains_stem(raw / row["wrist"], x, y)
    if checked < 5 or visible / checked < MIN_STEM_VISIBLE_FRACTION:
        raise ValueError(f"Rendered wrist imagery confirms the pinch in only {visible}/{checked} carried frames")
    return dict(max_contact_drift_m=peak, wrist_frames=checked, wrist_frames_on_stem=int(visible))
