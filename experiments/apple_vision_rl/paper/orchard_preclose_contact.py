"""Rank a planned open-jaw endpoint using only preceding wrist observations."""

import math

import numpy as np
import torch
from torch import nn

from . import orchard_contact_value as prior, orchard_cylindrical_center as cylinder
from .orchard_anchor_route_audit import stand_off
from .stem_match_plan import pose_gap
from .stem_transport import MAX_CHANGE_M, frame_transform, line_at


SCHEMA = "two-early-wrist-action-contact-v91"
ORIGINAL_LIMIT_MM = .40
SEEDS = prior.SEEDS
N_STEPS = 180
FEATURES = (
    "separation_mm", "mean_xz_miss_mm", "view_y_agreement_mm", "view_z_agreement_mm",
    "slope_disagreement", "cylinder_correction_mm", "cylinder_supported",
    "log_support_first", "log_support_second", "median_shell_error_first_mm",
    "median_shell_error_second_mm",
)


def describe(frames, planned, base, pad_mm, optics):
    """No contact, terminal camera, actual reached endpoint, or target identity is an input."""
    a, b = frames
    if (not 0 < b["stamp"] - a["stamp"] <= 8_000_000_000 or
            pose_gap(a["tcp"], b["tcp"])[0] < .012 or
            any(pose_gap(f["base"], base)[0] > .008 or pose_gap(f["base"], base)[1] > .03
                for f in frames)):
        return None
    if not np.isfinite(pad_mm):
        raise ValueError("Pad calibration must be known before motion")
    distance = [stand_off(f, planned, base) for f in frames]
    if not all(.018 <= d <= .087 for d in distance):
        return None
    net, cutoff, _ = optics
    measured = cylinder.mapped([prior.input_only(f, d) for f, d in zip(frames, distance, strict=True)], net, cutoff)
    observed = [prior.sensed(ob, cutoff) for ob in measured]
    if not all(observed):
        return None
    axes = [frame_transform(ob["axis"], ob["tcp"], ob["base"], planned, base) for ob in observed]
    try:
        hits = [np.stack([line_at(ax, x) for x in (-.01, .005)]) for ax in axes]
        disagreement = np.max(abs(hits[0] - hits[1]), axis=0)
        if disagreement[1] > MAX_CHANGE_M:
            return None
        seed = np.mean(hits, axis=0)
        y, z = line_at(seed, 0.)[1:]
        shell = dict(tcp=planned, base=base)
        points = [cylinder.samples(ob, shell, seed) for ob in measured]
        fit = cylinder.solve(points, seed)
        analytic = fit["offset_m"] if fit["valid"] else y
        p = cylinder.axis_parameters(seed)
        error = []
        for sample, _ in points:
            if len(sample):
                _, radius = cylinder.radial(sample*1000., p)
                error.append(float(np.median(abs(radius - 1000*cylinder.STEM_RADIUS_M))))
            else:
                error.append(4.)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    x = [1000.*abs(distance[0]-distance[1]), 1000.*(z-prior.TCP[2]),
         *(1000.*disagreement[1:]), float(np.linalg.norm((hits[0][1] - hits[0][0]) -
                                                       (hits[1][1] - hits[1][0]))/.015),
         1000.*(analytic-y), float(fit["valid"]), *(math.log1p(len(v)) for v, _ in points), *error]
    if len(x) != len(FEATURES) or not np.isfinite(x).all():
        return None
    return dict(x=list(map(float, x)), surface_mm=1000.*float(y), pad_mm=float(pad_mm),
                cylinder_mm=1000.*float(analytic), cylinder_supported=bool(fit["valid"]))


def targets(row, target):
    if target == "contact":
        return row["physical_mm"], row["contact"], row["allowance_mm"]
    if target == "optical":
        found = row["optical_mm"]
        return found, found is not None and abs(found) <= ORIGINAL_LIMIT_MM, ORIGINAL_LIMIT_MM
    raise ValueError(f"Unknown supervision: {target}")


def probability(center, width, limit):
    z = math.sqrt(2.)*width
    return (.5*(torch.erf((limit-center)/z) - torch.erf((-limit-center)/z))).clamp(1e-5, 1.-1e-5)


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES), 8), nn.Tanh(), nn.Linear(8, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, axis, pad, limit):
        offset, width = self.net(z).T
        center = axis - pad + .80*offset.tanh()
        scale = .08 + .92*(width-1.4).sigmoid()
        return center, scale, probability(center, scale, limit)


def arrays(rows, target, *, calibrated=False):
    xx = torch.tensor([r["features"]["x"] for r in rows], dtype=torch.float32)
    axis = torch.tensor([r["features"]["cylinder_mm"] for r in rows], dtype=torch.float32)
    physical = target == "contact" or calibrated
    pad = torch.tensor([r["features"]["pad_mm"] if physical else 0. for r in rows], dtype=torch.float32)
    limit = torch.tensor([prior.CORRIDOR_MM if physical else ORIGINAL_LIMIT_MM]*len(rows), dtype=torch.float32)
    return xx, axis, pad, limit


def train(rows, target, seed):
    # Both targets use the same samples. An unavailable optical fit is an optical veto.
    if len({r["tree"] for r in rows}) < 2:
        raise ValueError("At least two independent trees are needed to fit")
    y, success, _ = zip(*(targets(r, target) for r in rows), strict=True)
    if len(set(success)) < 2:
        raise ValueError(f"No positive/negative contrast for {target}")
    torch.manual_seed(seed)
    xx, axis, pad, limit = arrays(rows, target)
    mean = xx.mean(0)
    scale = xx.std(0, unbiased=False).clamp(min=.12)
    z = ((xx-mean)/scale).clamp(-5., 5.)
    y = torch.tensor([v if v is not None else 0. for v in y], dtype=torch.float32)
    signed = torch.tensor([r["optical_mm"] is not None for r in rows], dtype=torch.float32)
    success = torch.tensor(success, dtype=torch.float32)
    counts = {t:sum(r["tree"] == t for r in rows) for t in {r["tree"] for r in rows}}
    w = torch.tensor([1./counts[r["tree"]] for r in rows], dtype=torch.float32)
    model = Endpoint()
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.05)
    for _ in range(N_STEPS):
        opt.zero_grad(set_to_none=True)
        center, width, score = model(z, axis, pad, limit)
        residual = center-y
        l1 = nn.functional.smooth_l1_loss(center, y, reduction="none", beta=.25)
        nll = width.log() + .5*(residual/width).square()
        binary = nn.functional.binary_cross_entropy(score, success, reduction="none")
        ((signed*(l1 + .15*nll) + .50*binary)*w).sum().div(w.sum()).backward()
        opt.step()
    return model.eval(), mean, scale


def predict(rows, fit, target, *, calibrated=False):
    if not rows:
        return []
    model, mean, scale = fit
    xx, axis, pad, limit = arrays(rows, target, calibrated=calibrated)
    with torch.no_grad():
        center, width, score = model(((xx-mean)/scale).clamp(-5., 5.), axis, pad, limit)
    return [dict(center_mm=float(c), scale_mm=float(s), score=float(p)) for c, s, p in
            zip(center, width, score, strict=True)]
