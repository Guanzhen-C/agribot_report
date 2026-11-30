"""Summarize verified driven paths and compare the selectors on each same live input."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .live_mechanical_wrist import sensor_reprojected_click
from .orchard_guarded_handoff import choose
from .orchard_routed_mobile_transfer import ARMS, PARKS, SCHEMA, SELECTOR
from .wrist_view_geometry import depth_cue


LABELS = dict(zip(ARMS, ("Geometry + original VLA", "Learned view + original VLA", "Learned view + routed expert")))
COLORS = dict(zip(ARMS, ("#2a6773", "#a34532", "#395696")))
LEGS = ("mobile_to_pickup", "mobile_with_cargo")


def shadow(weights, events, role):
    observed = unique(events, "guarded_handoff_choice")
    if observed is None:
        return None
    trigger = unique(events, "guarded_handoff_trigger")
    if not trigger:
        raise ValueError("Cannot compare actions without the original decision clock")
    gap, wall = observed["decision_ns"] - trigger["initial_ns"], observed["wall_ns"]
    answers = {selector: choose(selector, weights, observed["options"], gap, wall)[0]
               for selector in ("geometry", "learned")}
    if observed["label"] != answers[role]:
        raise ValueError("Shadow replay failed to reproduce the actual selection")
    return dict(actual=observed["label"], geometry=answers["geometry"], learned=answers["learned"],
                differs=answers["geometry"] != answers["learned"], original_reason=trigger["reason"],
                admitted_paths_s=observed["plans"], sim_elapsed_s=gap / 1e9, wall_elapsed_s=wall / 1e9)


def observed_paths(records, events):
    ts = np.array([r["sim_time_sec"] for r in records])
    xy = np.array([r["pose"][:2] for r in records]).reshape(-1, 2)
    result = {}
    for phase in LEGS:
        start = unique(events, "following", phase=phase)
        end = unique(events, "mobile_leg_observed", phase=phase)
        if start is None or end is None:
            continue
        seg = xy[(ts >= start["sim_time"]) & (ts <= end["sim_time"])]
        if len(seg) < 2:
            raise ValueError("A verified drive window needs at least two measured positions")
        result[phase] = dict(xy_m=seg.tolist(), path_length_m=float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()),
                             displacement_m=end["travel_displacement_m"], pose_error_m=end["position_error_m"],
                             yaw_error_rad=end["angle_error_rad"], elapsed_s=end["sim_time"] - start["sim_time"])
    return result


def mounted_cue(folder, trail, events, records):
    path = folder / "whole_task/visual_target_frame.npz"
    if not path.is_file():
        return None
    exact = unique(events, "native_checked_wrist_cue")
    with np.load(path, allow_pickle=False) as f:
        t = int(f["stamp_ns"]) / 1e9
        camera, raw, fov = f["camera_in_base"], f["depth_m"], float(f["fov"])
    if exact:
        poses = [(0., exact["base"])]
    else:
        around = [sorted([r for r in records if (r["sim_time_sec"] - t) * s >= 0.],
                         key=lambda r: abs(r["sim_time_sec"] - t)) for s in (-1, 1)]
        poses = [(r[0]["sim_time_sec"] - t, r[0]["pose"]) for r in around
                 if r and abs(r[0]["sim_time_sec"] - t) <= .15]
    patches = []
    for dt, base in poses:
        pixel, prior = sensor_reprojected_click(camera, base, trail["archive"])
        u, v = pixel
        if exact and list(exact["pixel"]) != pixel:
            raise ValueError("Cannot reproduce the original mounted-camera cue")
        if not (12 <= u < 628 and 12 <= v < 468):
            continue
        patch = raw[v-2:v+3, u-2:u+3]
        good = patch[np.isfinite(patch) & (patch > .07) & (patch < 1.25)]
        d = None
        try:
            estimate = depth_cue(raw, camera, fov, pixel)
            d = float(np.linalg.norm(estimate - prior))
        except ValueError:
            pass
        patches.append(dict(pixel=pixel, nav_time_offset_s=dt, valid_samples=len(good),
                       depth_spread_m=float(np.quantile(good, .8) - np.quantile(good, .2)) if len(good) else None,
                       approved=d is not None and d <= .045, measured_prior_error_m=d))
    return dict(frame=str(path), timestamp_s=t, pose_source="exact live cue" if exact else "bracketed nav truth",
                patches=patches)


def cue_figure(rows, output):
    selected = [r for r in rows if r["park"] == "wider_park" and r["cue"] and r["cue"]["patches"]]
    if not selected:
        return
    fig, axes = plt.subplots(2, len(selected), figsize=(3.6 * len(selected), 6.15), squeeze=False)
    lo, hi = .21, .76
    for (color_ax, depth_ax), row in zip(axes.T, selected):
        q = row["cue"]["patches"][0]
        u, v = q["pixel"]
        xs, ys = slice(u-26, u+27), slice(v-26, v+27)
        with np.load(row["cue"]["frame"], allow_pickle=False) as f:
            color_ax.imshow(f["rgb"][ys, xs])
            image = depth_ax.imshow(f["depth_m"][ys, xs], vmin=lo, vmax=hi, cmap="viridis")
        color_ax.set_title(LABELS[row["arm"]], fontsize=9)
        for ax in (color_ax, depth_ax):
            ax.add_patch(plt.Rectangle((23.5, 23.5), 5, 5, fill=False, lw=1.1, color="#f8a364"))
            ax.axis("off")
        if q["depth_spread_m"] is not None:
            depth_ax.text(.5, -.045, f"{u}, {v} | depth spread {q['depth_spread_m'] * 1000:.1f} mm",
                          transform=depth_ax.transAxes, ha="center", va="top", fontsize=8)
    fig.suptitle("Wider park: the original mounted-camera cue before any arm decision", fontsize=13)
    fig.subplots_adjust(top=.87, left=.045, right=.91, bottom=.085, wspace=.13, hspace=.07)
    fig.colorbar(image, cax=fig.add_axes((.925, .20, .013, .44))).set_label("Native depth (m)", fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def figure(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 6.4), sharex=False, sharey=False)
    for i, (ax, park) in enumerate(zip(axes, PARKS)):
        trials = [r for r in rows if r["park"] == park]
        totals = sum(r["full"] for r in trials)
        ax.set_title(f"{chr(65 + i)}  {park.replace('_', ' ').capitalize()} | {totals}/{len(trials)} full tasks",
                     loc="left", fontsize=11)
        ax.set_xlabel("World x (m)")
        ax.set_ylabel("World y (m)")
        ax.grid(alpha=.20)
        for r in trials:
            paths = r["paths"]
            for leg, linestyle in zip(LEGS, ("-", "--")):
                if leg not in paths:
                    continue
                xy = np.asarray(paths[leg]["xy_m"])
                ax.plot(*xy.T, linestyle, color=COLORS[r["arm"]], lw=1.6, alpha=.89)
                ax.scatter(*xy[-1], color=COLORS[r["arm"]], s=16, marker="s" if leg == LEGS[0] else "o")
        ax.set_aspect("equal", adjustable="datalim")
    meanings = [Line2D([0], [0], color=COLORS[a], lw=2, label=LABELS[a]) for a in ARMS]
    means = [Line2D([0], [0], color="#343434", lw=1.6, marker=m, linestyle=ls, label=l)
             for m, ls, l in (("s", "-", "Measured ingress and park"), ("o", "--", "Measured departure and final pose"))]
    fig.legend(handles=meanings, ncol=3, loc="lower center", bbox_to_anchor=(.5, .058), fontsize=8, frameon=False)
    fig.legend(handles=means, ncol=2, loc="lower center", bbox_to_anchor=(.5, .016), fontsize=8, frameon=False)
    fig.suptitle("Mobile apple harvest: same fruit, two parked headings", x=.06, ha="left", fontsize=15)
    fig.text(.06, .90, "Unmodified drive controller; independently observed simulator pose. Same tree in both panels.",
             ha="left", fontsize=9)
    fig.subplots_adjust(left=.10, right=.97, top=.82, bottom=.19, wspace=.34)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def analyze(root):
    source = root / "verified_mobile_transfer.json"
    audit = read(source)
    if audit["schema"] != SCHEMA:
        raise ValueError("Expected the paired mobile transfer audit")
    signed = audit["inputs"] | fingerprints([source, Path(__file__)])
    reports = []
    for row in audit["rows"]:
        folder = Path(row["run"])
        paths = folder / "mission.json", folder / "harvest.json", folder / "nav_truth.jsonl"
        configured = root / f"{row['park']}_{row['arm']}" / "protocol.json"
        p = read(configured)
        weights_path = Path(p["model"])
        weights = read(weights_path)["models"]["x"]
        mission, harvest, truth = paths
        events = read(harvest)["events"] if harvest.is_file() else []
        decisions = shadow(weights, events, SELECTOR[row["arm"]])
        trace = [json.loads(l) for l in truth.read_text().splitlines()] if truth.is_file() else []
        drives = observed_paths(trace, read(mission)["events"]) if mission.is_file() else {}
        trial_path = folder.parents[1] / "trial.json"
        trail, = read(trial_path)["trials"]
        cue = mounted_cue(folder, trail, events, trace)
        if row["full"] and set(drives) != set(LEGS):
            raise ValueError("Missing raw route samples in a verified full-task episode")
        if cue:
            signed |= fingerprints([Path(cue["frame"]), Path(trail["archive"]["front_path"])])
        signed |= fingerprints([p for p in (*paths, configured, weights_path, trial_path) if p.is_file()])
        close = next((q for q in row.get("phases", []) if q["phase"] == "at_stem"), None)
        reports.append(dict(park=row["park"], arm=row["arm"], full=row["full"], status=row["status"],
                            decision=decisions, close=close, paths=drives, cue=cue))
    order = [(r["park"], r["arm"]) for r in reports]
    if Counter(order) != Counter((p, a) for p in PARKS for a in ARMS):
        raise ValueError("Incomplete analyzed matched rollout set")
    require_hashes(signed)
    save(root / "measured_route_analysis.json", dict(schema=SCHEMA, rows=reports, inputs=signed,
         scope="Two selectors can be re-ranked on a fixed live decision; the unexecuted alternative is not a rollout."))
    figure(reports, root / "measured_routes.png")
    cue_figure(reports, root / "mounted_cue_comparison.png")
    for row in reports:
        print(json.dumps({k: v for k, v in row.items() if k != "paths"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=lambda v: Path(v).resolve(), required=True)
    analyze(p.parse_args().root)
