"""Compare physically verified contact outcomes with frozen shadow scores."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

from . import orchard_contact_value as head, orchard_cylindrical_center as cylinder
from . import orchard_gripper_tolerance_cross as study
from . import orchard_unsegmented_contact_value as learned
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import stand_off
from .orchard_cylindrical_center import load_fit
from .stem_match_plan import pose_gap
from .stem_transport import MAX_CHANGE_M, frame_transform, line_at
from .stem_transport_data import input_only, rgbd


METHODS = ("optical", "calibrated_geometry", "calibrated_cylinder", "calibrated_legacy_learned")
PRE_ACTION = ("early_optical", "early_calibrated", "early_cylinder_calibrated")
GREEN, RED = "#247064", "#ac412e"


def load_models(items):
    result = {}
    for r in items:
        name = Path(r["checkpoint"])
        with np.load(name, allow_pickle=False) as file:
            mean, scale = file["mean"], file["scale"]
            model = head.Clearance(len(mean))
            model.load_state_dict({k: torch.from_numpy(file[k]) for k in model.state_dict()})
        result[str(r["seed"])] = (model.eval(), mean, scale)
    return result


def scores(paths, nominal, base, bias, apparent, optics, models):
    # Read only the photographed state and predeclared calibration; no measured contact or fruit link state.
    f, g, last = [rgbd(Path(p)) for p in paths]
    x, cutoff, tail = optics
    distances = [stand_off(v, nominal, base) for v in (f, g)]
    result = dict(optical=abs(apparent), calibrated_geometry=abs(apparent - bias),
                  calibrated_cylinder=None, calibrated_legacy_learned=None, trained_seeds={})
    if all(.018 <= d <= .087 for d in distances):
        early = cylinder.mapped([input_only(q, d) for q, d in zip((f, g), distances, strict=True)], x, cutoff)
        end, = cylinder.mapped([input_only(last, None)], *tail)
        baseline = head.choose_pair([head.sensed(q, cutoff) for q in early], end)
        got = cylinder.estimate(early, end, baseline)
        if got["valid"]:
            result["calibrated_cylinder"] = abs(got["offset_m"] - bias)
    features = learned.describe(paths, optics)
    probe = [dict(key="preclose", features=features)]
    for k, model in models.items():
        row = head.infer(probe, learned.MODE, model).get("preclose")
        if row:
            result["trained_seeds"][k] = 1. - head.physical_probability(row["center_mm"] - 1000 * bias, row["scale_mm"])
    if len(result["trained_seeds"]) == len(models) and models:
        result["calibrated_legacy_learned"] = float(np.mean(list(result["trained_seeds"].values())))
    return result


def early_geometry(paths, nominal, base, optics):
    # Transport the two independently measured axes to a planned frame. No terminal frame is read.
    if len(paths) != 2 or len(set(paths)) != 2:
        raise ValueError("A pretrim forecast needs two independent original views")
    a, b = list(map(lambda path: rgbd(Path(path)), paths))
    fields = [a, b]
    model, cut, _ = optics
    distances = [stand_off(r, nominal, base) for r in fields]
    if (not a["stamp"] < b["stamp"] <= a["stamp"] + 8_000_000_000 or not all(.018 <= d <= .087 for d in distances) or
            pose_gap(a["tcp"], b["tcp"])[0] < study.cross.MIN_PAIR_M - .001):
        return None
    mapped = cylinder.mapped([input_only(r, d) for r, d in zip(fields, distances, strict=True)], model, cut)
    early = [head.sensed(r, cut) for r in mapped]
    if not all(early):
        return None
    try:
        axis = [frame_transform(r["axis"], r["tcp"], r["base"], nominal, base) for r in early]
        hits = [np.stack([line_at(r, x) for x in (-.01, .005)]) for r in axis]
        if np.max(abs(hits[0][:, 1] - hits[1][:, 1])) > MAX_CHANGE_M:
            return None
        seed = np.mean(hits, axis=0)
        surface = float(line_at(seed, 0.)[1])
        shell = dict(tcp=nominal, base=base)
        formed = cylinder.solve([cylinder.samples(r, shell, seed) for r in mapped], seed)
    except ValueError:
        return None
    return dict(surface_m=surface, cylinder_m=formed["offset_m"] if formed["valid"] else None)


def examine(rows, models, inputs):
    records = {}
    for r in rows:
        if not r.get("native_ramp") or not r.get("optical") or r["contact"] is None:
            continue
        folder = Path(r["run"])
        cfg = read(folder.parent / "protocol.json")
        base = read(Path(cfg["stationary"])) if r["mode"] == "mobile" else cfg
        optic = Path(base["calibration"])
        gates = [p for p in read(folder / "harvest.json")["events"] if p["event"] == "native_anchor_gate"]
        stage = gates[-1]
        inputs |= fingerprints([optic, *[Path(p) for p in (*stage["anchor_frames"], stage["frame"])]])
        settings = load_fit(optic)
        rank = scores([*stage["anchor_frames"], stage["frame"]], r["goal"]["nominal"], r["first"]["base"],
                      r["bias_m"], r["optical_offset_m"], settings, models)
        early = early_geometry(stage["anchor_frames"], r["goal"]["nominal"], r["first"]["base"], settings)
        records[r["id"]] = dict(id=r["id"], tree=r["tree"], mode=r["mode"], scores=rank,
             contact=r["contact"], retained=r["loaded"], physical_mm=r["physical"]["relative_error_m"] * 1000,
             optical_mm=r["optical_offset_m"] * 1000, bias_mm=r["bias_m"] * 1000,
             actual_trim_mm=r["signed_terminal_trim_m"] * 1000, assigned_trim_mm=r["trim_m"] * 1000,
             fruit_before_close=r["physical"]["world_sample"]["links"]["fruit"], original_frame=stage["frame"],
             independent_early_frames=stage["anchor_frames"], early_geometry=early)
    return records


def pretrim(source, measured):
    prior = source["early_geometry"]
    if not prior:
        return None
    bias = .001 * source["bias_mm"]
    return dict(early_optical=abs(prior["surface_m"] - measured),
                early_calibrated=abs(prior["surface_m"] - measured - bias),
                early_cylinder_calibrated=None if prior["cylinder_m"] is None else abs(prior["cylinder_m"] - measured - bias))


def compare(records, pairs):
    evidence = []
    for p in pairs:
        if not p["physical_contrast"]:
            continue
        rows = [records[id_] for id_ in p["attempts"]]
        assigned = rows[1]["assigned_trim_mm"] - rows[0]["assigned_trim_mm"]
        executed = rows[1]["actual_trim_mm"] - rows[0]["actual_trim_mm"]
        dx, dr = pose_gap(rows[0]["fruit_before_close"], rows[1]["fruit_before_close"])
        if not (assigned > 0 and abs(assigned - executed) <= .25 * assigned and dx <= .00025 and dr <= .015):
            raise ValueError("The measured micro-action difference or fixed fruit pose does not corroborate the pair")
        decisions = {}
        for method in METHODS:
            if any(r["scores"][method] is None for r in rows):
                decisions[method] = None
                continue
            first, second = sorted(rows, key=lambda r: r["scores"][method])
            if abs(first["scores"][method] - second["scores"][method]) < 1e-10:
                decisions[method] = dict(tie=True)
            else:
                decisions[method] = dict(choice=first["id"], would_contact=first["contact"],
                                         verified_loaded_outcome=first["retained"])
        before_action = {}
        for source in rows:
            hypotheses = [pretrim(source, .001 * r["assigned_trim_mm"]) for r in rows]
            table = {}
            for k in PRE_ACTION:
                if any(h is None or h[k] is None for h in hypotheses):
                    table[k] = None
                    continue
                x, y = [h[k] for h in hypotheses]
                if abs(x - y) < 1e-10:
                    table[k] = dict(tie=True)
                else:
                    attempt = rows[int(y < x)]
                    table[k] = dict(choice=attempt["id"], would_contact=attempt["contact"], scores=[x, y])
            before_action[source["id"]] = table
        evidence.append(dict(tree=p["tree"], attempts=p["attempts"], decisions=decisions, pretrim=before_action,
                             actual_contact=[r["contact"] for r in rows], fruit_initial_gap_m=dx,
                             assigned_trim_contrast_mm=assigned, observed_trim_contrast_mm=executed))
    return evidence


def figure(records, pairs, output):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.25))
    for frame in records.values():
        color = GREEN if frame["contact"] else RED
        mark = "o" if frame["mode"] == "mobile" else "^"
        a.scatter(abs(frame["optical_mm"]), abs(frame["physical_mm"]), c=color, marker=mark, s=56,
                  edgecolors="white", alpha=.86, zorder=2)
    a.axvline(.4, color="#494f56", linestyle="--", linewidth=1.1)
    a.axhline(.5, color="#494f56", linestyle=":", linewidth=1.1)
    a.set(xlabel="Optical offset magnitude (mm)", ylabel="Physical stem-to-pad midpoint error (mm)",
          title="A  Native closure attempts")
    controls = [plt.Line2D([0], [0], color=c, marker="o", lw=0, label=l)
                for c, l in ((GREEN, "Verified bilateral"), (RED, "No bilateral verification"))]
    controls += [plt.Line2D([0], [0], color="#494f56", ls=sty, lw=1, label=label)
                 for sty, label in (("--", "Original optical limit"), (":", "Nominal capture extent"))]
    a.legend(handles=controls, loc="best", fontsize=7.5, frameon=False)
    informative = [p for p in pairs if p["physical_contrast"]]
    for i, p in enumerate(informative):
        first, second = [records[key] for key in p["attempts"]]
        for row in (first, second):
            color = GREEN if row["contact"] else RED
            values = [abs(row["optical_mm"]), abs(row["physical_mm"])]
            b.plot(values, [i - .12, i + .12], color=color, lw=1.7, alpha=.75)
            b.scatter(values, [i - .12, i + .12], color=color, marker="o" if row["contact"] else "x", s=43)
    if informative:
        b.set_yticks(range(len(informative)), [f"Tree {p['tree']} | pair {i+1}" for i, p in enumerate(informative)])
        b.set(ylim=(-.42, len(informative) - .58), xlabel="Lateral offset magnitude (mm)")
    else:
        b.text(.5, .5, "No matched, optically approved contact contrast", transform=b.transAxes,
               ha="center", va="center", fontsize=10)
        b.set_yticks([])
    b.set_title("B  Optical (lower point) vs physical (upper point)")
    for ax in (a, b):
        ax.grid(alpha=.20, zorder=0)
    fig.suptitle("Seeded pad calibration: physical contacts cannot be read from optical alignment alone",
                 fontsize=13.5, x=.06, ha="left")
    fig.subplots_adjust(left=.11, right=.97, top=.82, bottom=.16, wspace=.42)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def report(old, inversion, learned_scores):
    torch.set_num_threads(2)
    raw = [p / "verified_tolerances.json" for p in (old, inversion)]
    a, b, fit = map(read, (*raw, learned_scores))
    if a["schema"] != study.SCHEMA or b["schema"] != a["schema"] or fit["schema"] != learned.SCHEMA:
        raise ValueError("Use the signed calibration outcomes and the frozen V67 predictors")
    inputs = a["inputs"] | b["inputs"] | fit["inputs"] | fingerprints([*raw, learned_scores, Path(__file__),
                               *[Path(r["checkpoint"]) for r in fit["learned"]]])
    rows, pairs = a["rows"] + b["rows"], a["comparisons"] + b["comparisons"]
    log = examine(rows, load_models(fit["learned"]), inputs)
    comparisons = compare(log, pairs)
    counts = {key: Counter("missing" if p["decisions"][key] is None else "tie" if p["decisions"][key].get("tie") else
              "contact" if p["decisions"][key]["would_contact"] else "no_contact" for p in comparisons) for key in METHODS}
    require_hashes(inputs)
    save(old / "verified_shadow_ranks.json", dict(inputs=inputs, cases=log, compared=comparisons, counts=counts,
         scope="Endpoint scores use separately photographed states after both actions. Pretrim replay uses only "
               "two shared early views and registered candidates. No method sees the independent physical sample "
               "as input or has physical authority. No model refit or threshold use."))
    figure(log, pairs, old / "visibility_vs_physical_contact.png")
    print(json.dumps(dict(outcomes=len(log), rankings=counts, matched_pairs=comparisons)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inversion", "learned-scores"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    o = p.parse_args()
    report(o.root, o.inversion, o.learned_scores)
