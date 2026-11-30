"""Audit a local terrain forecast of the full settled pose, by held-out tree."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .arrival_error import COMPONENTS, angles, apply_residual, residual
from .catalog import file_hash
from .joint_stations import read, save
from .settled_pose_study import SCHEMA, only
from .terrain_replay import registered_mesh, support


def support_plane(mesh, offsets, x, y, yaw):
    """Fit the local wheel support plane; not a tire force/suspension model."""
    heights = support(mesh, offsets, x, y, yaw)["wheel_ground_m"]
    design = np.column_stack([offsets, np.ones(len(offsets))])
    gradients, _, rank, _ = np.linalg.lstsq(design, heights, rcond=None)
    if rank != 3:
        raise ValueError("Wheel support is degenerate")
    sx, sy, height = gradients
    normal = np.asarray([-sx, -sy, 1.])/math.hypot(sx, sy, 1.)
    return np.array([height, -math.asin(normal[1]), math.atan2(normal[0], normal[2])])


def predicted_pose(mesh, offsets, initial, target, planar):
    """Transport current z/tilt by the ground-plane difference, retaining measured bias."""
    arrived = apply_residual(target, [planar[0], planar[1], 0., 0., 0., planar[2]])
    from_ground = support_plane(mesh, offsets, *initial[:2], angles(initial)[2])
    to_ground = support_plane(mesh, offsets, *arrived[:2], angles(arrived)[2])
    return apply_residual(arrived, [0., 0., *(to_ground-from_ground), 0.])


def summarize(rows):
    return {method: dict(mae=np.abs(errors).mean(axis=0).tolist(),
                         rmse=np.sqrt(np.square(errors).mean(axis=0)).tolist())
            for method in rows[0]["errors"] for errors in [np.array([r["errors"][method] for r in rows])]}


def run(args):
    plan = read(args.study)
    if plan["schema"] != SCHEMA:
        raise ValueError("Begin with the registered short-leg study")
    by_tree = defaultdict(list)
    for row in plan["short_legs"]:
        by_tree[row["tree"]].append([row["error"][i] for i in (0, 1, 5)])
    if len(by_tree) < 3:
        raise ValueError("Need at least three measured trees for held-out-tree evaluation")
    medians = {t: np.median(values, axis=0) for t, values in by_tree.items()}
    assets, tracks, terrains = {}, {}, {}
    rows = []
    for row in plan["short_legs"]:
        tree, run = row["tree"], Path(row["run"])
        mission, world = run / "mission.json", run / "scene/world.sdf"
        if run not in terrains:
            source, ground, offsets = registered_mesh(world)
            terrains[run] = ground, offsets
            tracks[run] = read(mission)["events"]
            assets.update({str(p): file_hash(p) for p in (source, mission, world)})
            if assets[str(mission)] != plan["inputs"][str(mission)]:
                raise ValueError("Short-leg source mission was changed")
        phase, target, actual = row["phase"], row["nominal"], row["observed"]
        tag = "repark" if phase == "mobile_repark" else "active_observe"
        started = (only(tracks[run], tag+"_short_drive_started") if phase == "mobile_repark" else
                   only(tracks[run], tag+"_short_drive_started", phase=phase))
        initial = [*started["start"][:2], *target[2:]]
        drift = np.median([v for t, v in medians.items() if t != tree], axis=0)
        poses = dict(nominal=target, planar=apply_residual(target, [drift[0], drift[1], 0., 0., 0., drift[2]]),
                     terrain=predicted_pose(*terrains[run], initial, target, drift))
        rows.append(dict(tree=tree, run=str(run), phase=phase, training_trees=sorted(set(by_tree)-{tree}),
                         first_pose=initial, actual=actual, forecasts=poses,
                         errors={method: residual(predicted, actual) for method, predicted in poses.items()}))
    stats = {str(tree): summarize([r for r in rows if r["tree"] == tree]) for tree in sorted(by_tree)}
    save(args.output, dict(study_sha256=file_hash(args.study), assets=assets, components=COMPONENTS,
         scope="Leave-one-tree-out diagnostic on previously recorded drives; known Gazebo wheel geometry only.",
         per_tree=stats, pooled_trials=summarize(rows), records=rows))
    print(json.dumps(summarize(rows)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
