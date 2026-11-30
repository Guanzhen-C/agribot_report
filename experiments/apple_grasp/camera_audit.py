"""Compare the recorded RGB-D with the staged apple, for offline scoring only."""

import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def project_sphere(center, radius, shape, hfov):
    """Return pixel coordinates and axial front-surface depth, before viewport clipping."""
    h, w = shape
    f = .5 * w / math.tan(.5 * hfov)
    x, y, z = center
    if x <= radius:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])
    u, v = .5 * w - .5 - f * y / x, .5 * h - .5 - f * z / x
    ru = f * radius * (1. + abs(y) / x) / (x - radius)
    rv = f * radius * (1. + abs(z) / x) / (x - radius)
    row, col = np.meshgrid(np.arange(math.floor(v - rv), math.ceil(v + rv) + 1),
                           np.arange(math.floor(u - ru), math.ceil(u + ru) + 1), indexing="ij")
    rays = np.stack((np.ones(row.shape), (.5 * w - .5 - col) / f, (.5 * h - .5 - row) / f), axis=-1)
    scale = np.einsum("...i,...i->...", rays, rays)
    dot = rays @ center
    discriminant = dot**2 - scale * (center @ center - radius**2)
    hit = discriminant >= 0.
    return row[hit], col[hit], (dot[hit] - np.sqrt(discriminant[hit])) / scale[hit]


def compare(rgb, depth, center, radius, hfov, margin=.018):
    if rgb.shape != (*depth.shape, 3):
        raise ValueError("Expected aligned RGB-D sensor output")
    h, w = depth.shape
    row, col, expected = project_sphere(center, radius, depth.shape, hfov)
    inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    actual = depth[row[inside], col[inside]]
    diff = actual - expected[inside]
    valid = np.isfinite(actual) & (actual > 0.)
    close = valid & (abs(diff) <= margin)
    r, g, b = rgb[row[inside], col[inside]].astype(np.int16).T
    red = (r >= 34) & (r - g >= 17) & (r - b >= 12) & (g * 5 <= r * 3)
    return dict(projected_pixels=len(row), in_frame=int(inside.sum()), depth_support=int(close.sum()),
                foreground=int((valid & (diff < -margin)).sum()), missing_depth=int((~valid).sum()),
                red_with_depth_support=int((red & close).sum()))


def report(run, base_z):
    result = json.loads((run / "result.json").read_text())
    mission = json.loads((run / "scene/rdk/mission.json").read_text())
    active, = mission["pickup_stops"][0]["target_models"]
    doc = ET.parse(run / "scene/world.sdf")
    body = doc.find(f".//model[@name='{active}']")
    collision = body.find("link/collision[@name='fruit_body']")
    socket = np.fromstring(body.findtext("pose"), sep=" ")
    local = np.fromstring(collision.findtext("pose"), sep=" ")
    center = socket[:3] + Rotation.from_euler("xyz", socket[3:]).apply(local[:3])
    radius = float(collision.findtext("geometry/sphere/radius"))
    base_file = run / "measured_base.json"
    if base_file.is_file():
        base = np.asarray(json.loads(base_file.read_text())["base_in_world"])
        position, heading = base[:3], Rotation.from_quat(base[3:])
        pose_source = "settled measured base"
    else:
        x, y, yaw = result["staged_parking"]
        position, heading = np.array([x, y, base_z]), Rotation.from_euler("z", yaw)
        pose_source = "nominal parked pose; approximate reprojection"
    expected = heading.inv().apply(center - position)
    cameras = {}
    for p in sorted(run.glob("overview_*.npz")):
        with np.load(p, allow_pickle=False) as raw:
            transform = raw["camera_in_base"]
            optical = Rotation.from_quat(transform[3:]).inv().apply(expected - transform[:3])
            cameras[p.stem] = compare(raw["rgb"], raw["depth_m"], optical, radius, raw["hfov"].item())
    if not cameras:
        raise ValueError("No RGB-D archive in this run")
    points = [np.asarray(item["point"]) for item in result["overview"]]
    return dict(site=mission["paper_target_site"], pose_source=pose_source, cameras=cameras,
                detection_errors_xy_m=[float(np.linalg.norm(p[:2] - expected[:2])) for p in points],
                detection_errors_3d_m=[float(np.linalg.norm(p - expected)) for p in points],
                scope="Offline scoring only; SDF target geometry is not used by the detector or the robot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--assumed-base-z", type=float, default=.085)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.assumed_base_z), indent=2))
