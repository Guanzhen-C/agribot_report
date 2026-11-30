"""Depth-shape fallback for dim red fruit; consumes RGB-D and calibration only."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Fruit:
    center: np.ndarray
    radius: float
    pixels: int
    residual: float


def saturated_red(rgb):
    """Separate red fruit skin from the less saturated red-brown bark."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    keep = (r >= 48) & (g * 100 <= r * 37) & (b * 100 <= r * 53)
    return np.where(keep[..., None], rgb, 0)


def find_shadow_fruit(rgb, depth, origin, rotation, hfov):
    if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected aligned RGB and metric depth")
    h, w = depth.shape
    focal = .5 * w / math.tan(.5 * hfov)
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    valid = np.isfinite(depth) & (depth > .12) & (depth < 1.22)
    hue = (r >= 5) & (g * 5 <= r * 2) & (b * 5 <= r * 3)
    weak_red = valid & hue & (r < 34)
    dark = np.max(rgb, axis=2) <= 12
    support = valid & (hue | dark)
    structure = np.ones((3, 3))
    seed_labels, count = label(weak_red, structure=structure)
    ordered = np.argsort(-np.bincount(seed_labels.ravel(), minlength=count + 1)[1:]) + 1
    covered = np.zeros(depth.shape, dtype=bool)
    for index in ordered[:80]:
        row, col = np.nonzero((seed_labels == index) & ~covered)
        if len(row) < 5:
            continue
        z = float(np.median(depth[row, col]))
        reach = int(np.ceil(.080 * focal / z))
        i, j = int(np.median(row)), int(np.median(col))
        t, l = max(0, i - reach), max(0, j - reach)
        view = np.s_[t:min(h, i + reach + 1), l:min(w, j + reach + 1)]
        tile, distance = support[view], depth[view]
        labels, _ = label(tile & (distance > z - .028) & (distance < z + .048), structure=structure)
        in_patch = (row >= t) & (row < t + labels.shape[0]) & (col >= l) & (col < l + labels.shape[1])
        ids = labels[row[in_patch] - t, col[in_patch] - l]
        if not len(ids):
            continue
        votes = np.bincount(ids)
        votes[0] = 0
        which = int(votes.argmax())
        if votes[which] < 5:
            continue
        selected = labels == which
        rows, cols = np.nonzero(selected)
        count_pixels = len(rows)
        if count_pixels < 40 or int(weak_red[view][selected].sum()) < max(8, .025 * count_pixels):
            continue
        covered[view] |= selected
        d = distance[selected]
        coords = np.column_stack((d, (.5 * w - .5 - cols - l) * d / focal,
                                   (.5 * h - .5 - rows - t) * d / focal))
        width = np.ptp(np.quantile(coords[:, 1:], [.10, .90], axis=0), axis=0)
        if min(width) < .021 or max(width) > .077:
            continue
        coords = coords[::max(1, count_pixels // 500)]
        surface = np.median(coords, axis=0)
        guess = surface + .033 * surface / np.linalg.norm(surface)

        def residual(parameters):
            xyz, radius = parameters[:3], parameters[3]
            return np.r_[np.linalg.norm(coords - xyz, axis=1) - radius, 2.5 * (radius - .033)]

        fit = least_squares(residual, [*guess, .033], loss="soft_l1", f_scale=.0025,
                            bounds=([*(guess - .027), .027], [*(guess + .027), .040]), max_nfev=45)
        error = np.abs(residual(fit.x)[:-1])
        planar = np.linalg.svd(coords - coords.mean(axis=0), full_matrices=False)[1][-1] / np.sqrt(len(coords))
        if (float(np.median(error)) > .0035 or np.mean(error < .007) < .80 or planar < .0016):
            continue
        yield Fruit(origin + rotation.apply(fit.x[:3]), float(fit.x[3]), count_pixels, float(np.median(error)))


def inspect(files):
    output = {}
    for file in files:
        with np.load(file, allow_pickle=False) as raw:
            transform = raw["camera_in_base"]
            found = find_shadow_fruit(raw["rgb"], raw["depth_m"], transform[:3],
                                      Rotation.from_quat(transform[3:]), raw["hfov"].item())
            output[str(file)] = [dict(center_in_base=f.center.tolist(), radius_m=f.radius, pixels=f.pixels,
                                      fit_error_m=f.residual) for f in found]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, nargs="+")
    print(json.dumps(inspect(parser.parse_args().frames), indent=2))
