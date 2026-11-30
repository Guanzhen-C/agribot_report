"""Calibrated RGB-D apple and peduncle geometry; no simulator objects or poses."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    rotation: Rotation
    hfov: float

    def points(self, row, col, depth, shape):
        h, w = shape
        f = w / (2 * math.tan(self.hfov / 2))
        optical = np.column_stack((depth, (w / 2 - .5 - col) * depth / f,
                                   (h / 2 - .5 - row) * depth / f))
        return self.origin + self.rotation.apply(optical)


@dataclass(frozen=True)
class Fruit:
    center: np.ndarray
    radius: float
    pixels: int
    residual: float


def apples(rgb, depth, camera, *, near=.035, far=1.6, red_skin=False):
    """Segment the red variety rendered in the existing orchard, then fit its surface."""
    if rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected aligned uint8 RGB and metric depth")
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
    # Keep red fruit separate from adjacent red-brown bark before fitting the depth surface.
    chromaticity = green * 3 <= red if red_skin else green * 5 <= red * 3
    # The scan is nearly black in tree shade; require chroma as well as depth/shape.
    marked = valid & (red >= 25) & (red - green >= 12) & (red - blue >= 8) & chromaticity
    components, count = label(marked, structure=np.ones((3, 3)))
    for i in range(1, count + 1):
        row, col = np.nonzero(components == i)
        if len(row) < 16:
            continue
        ranges = depth[row, col]
        good = np.abs(ranges - np.median(ranges)) < .043
        if good.sum() < max(16, .6 * len(row)):
            continue
        xyz = camera.points(row[good], col[good], ranges[good], depth.shape)
        # Projected width rejects small red specks and large red backgrounds.
        extent = np.quantile(xyz, .9, axis=0) - np.quantile(xyz, .1, axis=0)
        if not .010 <= extent.max() <= .090:
            continue
        xyz = xyz[::max(1, len(xyz) // 500)]
        surface = np.median(xyz, axis=0)
        ray = surface - camera.origin
        seed = surface + .031 * ray / np.linalg.norm(ray)

        def residual(p):
            return np.r_[np.linalg.norm(xyz - p[:3], axis=1) - p[3],
                         2.0 * (p[3] - .032)]

        fit = least_squares(residual, [*seed, .032], loss="soft_l1", f_scale=.0025,
                            bounds=([*(seed - .024), .024], [*(seed + .024), .040]), max_nfev=30)
        error = float(np.median(np.abs(residual(fit.x)[:-1])))
        if error < .0055 and np.linalg.norm(fit.x[:3] - seed) < .035:
            yield Fruit(fit.x[:3], float(fit.x[3]), int(good.sum()), error)


def reacquire(candidates, anchor, maximum=.060):
    ranked = sorted(((float(np.linalg.norm(f.center - anchor)), i, f)
                     for i, f in enumerate(candidates)), key=lambda t: t[:2])
    if not ranked or ranked[0][0] > maximum:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .012:
        return None
    return ranked[0][2]


def stem(depth, camera, fruit, up):
    """Fit a narrow visible stem above the RGB-D fruit; reject ambiguous support."""
    row, col = np.nonzero(np.isfinite(depth) & (depth > .028) & (depth < .55))
    xyz = camera.points(row, col, depth[row, col], depth.shape)
    relative = xyz - fruit.center
    height = relative @ up
    transverse = relative - height[:, None] * up
    eligible = ((height > fruit.radius + .003) & (height < fruit.radius + .045)
                & (np.linalg.norm(transverse, axis=1) < .018))
    rel, vertical = relative[eligible], height[eligible]
    if len(rel) < 9:
        return None
    # A stem is a short, nearly upright narrow track, not a planar leaf or thick branch.
    ref = fruit.radius + .021
    tangent = rel - vertical[:, None] * up
    basis = np.arange(3)[np.argmin(np.abs(up))]
    a = np.cross(up, np.eye(3)[basis])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    xy = tangent @ np.stack((a, b), axis=1)
    seeds = np.unique(np.round(xy / .002).astype(int), axis=0) * .002
    ranked = []
    for seed in seeds:
        mask = np.linalg.norm(xy - seed, axis=1) < .0038
        if mask.sum() < 9 or np.ptp(vertical[mask]) < .011:
            continue
        points = rel[mask]
        mean = points.mean(0)
        _, s, axes = np.linalg.svd(points - mean, full_matrices=False)
        axis = axes[0] * (1 if axes[0] @ up >= 0 else -1)
        if axis @ up < .80 or s[0] <= 2.8 * s[1]:
            continue
        location = mean + (ref - mean @ up) / (axis @ up) * axis
        if (abs(vertical[mask] - ref)).min() > .004:
            continue
        ranked.append((mask.sum() - 400 * np.linalg.norm(location - ref * up), location, axis, int(mask.sum())))
    if not ranked:
        return None
    ranked.sort(key=lambda p: -p[0])
    _, location, axis, count = ranked[0]
    if any(other[0] >= .85 * ranked[0][0] and np.linalg.norm(other[1] - location) > .006 for other in ranked[1:]):
        return None
    # The visible surface is toward the camera. Correct only by the typical stem radius.
    reach = fruit.center + location - camera.origin
    reach -= (reach @ axis) * axis
    reach /= max(1.e-6, np.linalg.norm(reach))
    return fruit.center + location + .0018 * reach, axis, count


def track_stem(depth, camera, anchor, axis):
    """Check live depth along the previous optical stem when jaws hide the fruit."""
    row, col = np.nonzero(np.isfinite(depth) & (depth > .026) & (depth < .36))
    xyz = camera.points(row, col, depth[row, col], depth.shape)
    rel = xyz - anchor
    along = rel @ axis
    lateral = rel - along[:, None] * axis
    mask = ((along >= -.014) & (along <= .010) & (np.linalg.norm(lateral, axis=1) <= .0055))
    if mask.sum() < 20 or np.ptp(along[mask]) < .011:
        return None
    correction = np.median(lateral[mask], axis=0)
    ray = anchor - camera.origin
    ray -= (ray @ axis) * axis
    correction += .0018 * ray / max(1.e-6, np.linalg.norm(ray))
    if np.linalg.norm(correction) > .004:
        return None
    return anchor + correction, axis, int(mask.sum())
