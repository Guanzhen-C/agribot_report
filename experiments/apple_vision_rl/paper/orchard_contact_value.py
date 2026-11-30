"""Learn a physical clearance distribution from causal wrist observations."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch
from torch import nn

from parked_scene import TCP
from .adaptive_stem_views import choose_pair
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_bank import SCHEMA as CAPTURE
from .orchard_cylindrical_center import estimate, load_fit, mapped
from .stem_axis import fit_visible
from .stem_transport import frame_transform
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import sensed


SCHEMA = "sensor-only-learned-clearance-risk-v66"
SEEDS = (137, 811, 1607)
BASELINES = ("late_surface", "paired_surface", "cylinder_guard")
MODES = ("single_view", "transported_views")
CORRIDOR_MM = .50
SLABS_M = (-.024, -.011, -.002, .008)


def physical_probability(center, scale):
    z = math.sqrt(2.)*scale
    if isinstance(center, torch.Tensor):
        return (.5*(torch.erf((CORRIDOR_MM-center)/z) -
                     torch.erf((-CORRIDOR_MM-center)/z))).clamp(1e-5, 1.-1e-5)
    return float(np.clip(ndtr((CORRIDOR_MM-center)/scale)-ndtr((-CORRIDOR_MM-center)/scale), 1e-5, 1.-1e-5))


def slabs(frame, last):
    good = frame["roi"] & (frame["prob"] >= frame["cutoff"])
    points = frame["xyz"][good]
    if frame is not last:
        points = frame_transform(points, frame["tcp"], frame["base"], last["tcp"], last["base"])
    points = points[np.isfinite(points).all(axis=1) & (abs(points[:, 1]) < .012) &
                    (abs(points[:, 2]-TCP[2]) < .012)]
    values, support = [], 0
    for lo, hi in zip(SLABS_M[:-1], SLABS_M[1:], strict=True):
        part = points[(points[:, 0] >= lo) & (points[:, 0] < hi)]
        support += len(part)
        if len(part) < 4:
            values += [0., 0., 0., 0.]
            continue
        y20, y50, y80 = np.quantile(part[:, 1], [.2, .5, .8])
        values += [math.log1p(len(part))*.3, 1000*y50, 1000*(np.median(part[:, 2])-TCP[2]),
                   1000*(y80-y20)]
    return values, support


def sensor_features(paths, optics):
    """No outcome, wheel/park identity, intervention or simulator pose enters this API."""
    first, cutoff, late = optics
    early, middle, end = [rgbd(Path(p)) for p in paths]
    distance = FULL_M-progress(early, middle)
    if not .015 < distance < FULL_M:
        return None
    pair = mapped([input_only(early, FULL_M), input_only(middle, distance)], first, cutoff)
    last, = mapped([input_only(end, None)], *late)
    legacy = choose_pair([sensed(v, cutoff) for v in pair], last)
    cylinder = estimate(pair, last, legacy)
    current = fit_visible(last["prob"], last["xyz"], last["roi"], last["cutoff"])
    guarded = cylinder if cylinder["valid"] else legacy
    cut = {k:1000*d["offset_m"] if d["valid"] else None
           for k, d in zip(BASELINES, (current, legacy, guarded), strict=True)}
    views, sizes = zip(*(slabs(v, last) for v in [*pair, last]), strict=True)
    terminal = views[-1]
    branches = {}
    for mode in MODES:
        if sizes[-1] < 18 or (mode == "transported_views" and min(sizes[:2]) < 12):
            continue
        fallback = float(np.median([terminal[i+1] for i in (0, 4, 8) if terminal[i] > 0]))
        nominal = cut["late_surface"] if mode == "single_view" else cut["cylinder_guard"]
        if nominal is None:
            nominal = cut["late_surface"] if cut["late_surface"] is not None else fallback
        x = list(terminal) if mode == "single_view" else [q for v in views for q in v]
        used = ("late_surface",) if mode == "single_view" else BASELINES
        x.extend(q for name in used for q in (0. if cut[name] is None else cut[name], float(cut[name] is not None)))
        branches[mode] = dict(x=x, prior_mm=nominal)
    return dict(baselines=cut, networks=branches, points=sizes, optical_veto=not legacy["valid"],
                used_cylinder=cylinder["valid"])


class Clearance(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(width, 12), nn.Tanh(), nn.Linear(12, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, prior):
        residual, variance = self.head(x).T
        center = prior+1.25*residual.tanh()
        scale = .07+1.23*(variance-1.6).sigmoid()
        return center, scale, physical_probability(center, scale)


def select_arrays(rows, mode):
    ready = [r for r in rows if mode in r["features"]["networks"]]
    x = [r["features"]["networks"][mode] for r in ready]
    return ready, np.asarray([v["x"] for v in x], np.float32), np.asarray([v["prior_mm"] for v in x], np.float32)


def train(rows, mode, seed):
    ready, x, prior = select_arrays(rows, mode)
    if len({r["tree"] for r in ready}) < 2 or {r["label"] == "bilateral" for r in ready} != {False, True}:
        return None
    torch.manual_seed(seed)
    mean, scale = x.mean(0), np.maximum(x.std(0), .22)
    z = torch.from_numpy(((x-mean)/scale).clip(-6, 6))
    prior = torch.from_numpy(prior)
    truth = torch.tensor([r["measured_mm"] for r in ready], dtype=torch.float32)
    target = torch.tensor([r["label"] == "bilateral" for r in ready], dtype=torch.float32)
    count = Counter(r["tree"] for r in ready)
    w = torch.tensor([1./count[r["tree"]] for r in ready], dtype=torch.float32)
    model = Clearance(x.shape[1])
    solver = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.04)
    for _ in range(210):
        solver.zero_grad(set_to_none=True)
        mu, sigma, p = model(z, prior)
        error = mu-truth
        distance = nn.functional.smooth_l1_loss(mu, truth, reduction="none", beta=.20)
        normal = torch.log(sigma)+.5*(error/sigma)**2
        contact = nn.functional.binary_cross_entropy(p, target, reduction="none")
        loss = ((distance+.18*normal+.50*contact)*w).sum()/w.sum()
        loss.backward()
        solver.step()
    return model.eval(), mean, scale


def infer(rows, mode, fitted):
    model, mean, scale = fitted
    ready, x, z = select_arrays(rows, mode)
    if not ready:
        return {}
    with torch.no_grad():
        mu, sigma, prob = model(torch.from_numpy(((x-mean)/scale).clip(-6, 6)), torch.from_numpy(z))
    vals = torch.stack([mu, sigma, prob], dim=1).tolist()
    return {r["key"]:dict(center_mm=a, scale_mm=b, p=c) for r, (a, b, c) in zip(ready, vals, strict=True)}


def analytic_scale(rows, mode):
    residual = {}
    for row in rows:
        center = row["features"]["baselines"][mode]
        if center is not None:
            residual.setdefault(row["tree"], []).append((center-row["measured_mm"])**2)
    return float(np.clip(math.sqrt(np.mean([np.mean(v) for v in residual.values()])), .07, 3.)) if residual else None


def analytic(rows, mode, scale):
    if scale is None:
        return {}
    return {r["key"]:dict(center_mm=x, scale_mm=scale, p=physical_probability(x, scale))
            for r in rows if (x := r["features"]["baselines"][mode]) is not None}


def calibrate(rows, pred):
    negative = [pred[r["key"]]["p"] for r in rows if r["label"] != "bilateral" and r["key"] in pred]
    return max(.50, math.nextafter(max(negative), math.inf)) if negative else None


def statistics(rows, pred, threshold):
    values, scored = [], []
    for row in rows:
        p = pred.get(row["key"])
        bilateral = row["label"] == "bilateral"
        yes = p is not None and threshold is not None and p["p"] >= threshold
        entry = dict(key=row["key"], tree=row["tree"], bilateral=bilateral, admitted=yes,
                     measured_mm=row["measured_mm"], prediction=p)
        values.append(entry)
        if p is not None:
            scored.append(entry)
    errors = {}
    for v in scored:
        errors.setdefault(v["tree"], []).append(abs(v["measured_mm"]-v["prediction"]["center_mm"]))
    pairs = [(v["prediction"]["p"], u["prediction"]["p"])
             for v in scored if v["bilateral"] for u in scored if not u["bilateral"] and u["tree"] == v["tree"]]
    return dict(usable=len(rows), supported=len(scored), positives=sum(v["bilateral"] for v in values),
                true_admissions=sum(v["bilateral"] and v["admitted"] for v in values),
                false_admissions=sum(not v["bilateral"] and v["admitted"] for v in values),
                centered_mae_mm=float(np.mean([np.mean(y) for y in errors.values()])) if errors else None,
                brier=float(np.mean([(v["prediction"]["p"]-v["bilateral"])**2 for v in scored])) if scored else None,
                pairs=len(pairs), ranked=float(np.mean([float(a > b)+.5*(a == b) for a, b in pairs])) if pairs else None,
                records=values)


def freeze(capture, optics, output):
    conf = read(capture)
    if conf["schema"] != CAPTURE:
        raise ValueError("Analysis must be sealed against the original scheduled bank")
    optical = read(optics)
    sources = conf["inputs"] | optical["plan"] | fingerprints([capture, optics, Path(__file__)])
    require_hashes(sources)
    save(output, dict(schema=SCHEMA, inputs=sources, capture=str(capture), optics=str(optics), seeds=SEEDS,
                      models=MODES, geometry=BASELINES, corridor_mm=CORRIDOR_MM,
                      calibration="Fixed .50 minimum with all supported calibration negatives excluded. "
                                  "No calibration support means no authorization score."))


def evaluate(registered, audit_file, out):
    spec, data = map(read, (registered, audit_file))
    capture = Path(spec["capture"])
    if (spec["schema"] != SCHEMA or data["schema"] != CAPTURE or
            spec["inputs"][str(capture)] != data["inputs"][str(capture)]):
        raise ValueError("Do not fit a different or postselected capture roster")
    signatures = data["inputs"] | spec["inputs"] | fingerprints([registered, audit_file])
    require_hashes(signatures)
    torch.set_num_threads(2)
    optics = load_fit(Path(spec["optics"]))
    groups = {k:[] for k in data["groups"]}
    sources = {t:k for k, v in data["groups"].items() for t in v}
    if len(sources) != sum(map(len, data["groups"].values())):
        raise ValueError("Development folds overlap")
    for row in data["rows"]:
        if row["fold"] != sources[row["tree"]]:
            raise ValueError("A contact case moved between folds")
        if row["status"] != "usable":
            continue
        x = sensor_features([r["path"] for r in row["camera"]], optics)
        groups[row["fold"]].append(row | dict(key=f'{row["station"]}:{row["index"]:02d}',
                        features=x if x is not None else dict(baselines={k:None for k in BASELINES}, networks={})))
    a, b, c = (groups[k] for k in ("train", "calibration", "test"))
    out.mkdir(parents=True, exist_ok=False)
    save(out/"features.json", dict(groups=groups, counts=data["counts"], inputs=signatures))
    results = {}

    def scores(cal, test):
        t = calibrate(b, cal)
        return dict(threshold=t, calibration=statistics(b, cal, t), test=statistics(c, test, t))

    for mode in BASELINES:
        scale = analytic_scale(a, mode)
        results[mode] = scores(analytic(b, mode, scale), analytic(c, mode, scale))
    for mode in MODES:
        trained = []
        for seed in SEEDS:
            params = train(a, mode, seed)
            if params is None:
                continue
            model, mean, scale = params
            path = out/f"{mode}_{seed}.npz"
            np.savez_compressed(path, mean=mean, scale=scale, **{k:v.detach().numpy() for k, v in model.state_dict().items()})
            signatures |= fingerprints([path])
            trained.append(scores(infer(b, mode, params), infer(c, mode, params)) | dict(seed=seed, checkpoint=str(path)))
        results[mode] = trained
    save(out/"scores.json", dict(schema=SCHEMA, inputs=signatures | fingerprints([out/"features.json"]),
         counts=data["counts"], results=results,
         scope="Independent physical contact labels in a stationary development collection. "
               "Outputs are predictions, not new closures or authority to close."))
    print(json.dumps({m:[{k:z["test"][k] for k in ("supported", "positives", "true_admissions", "false_admissions",
                                  "centered_mae_mm", "ranked")}
                       for z in (r if isinstance(r, list) else [r])] for m, r in results.items()}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "fit"))
    for name in ("capture", "optics", "registered", "audit", "output"):
        p.add_argument("--"+name, required=name == "output", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.capture, a.optics, a.output)
    else:
        evaluate(a.registered, a.audit, a.output)
