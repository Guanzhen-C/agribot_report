"""Rank complete grasps from one wrist observation before moving the arm again."""

import numpy as np
from scipy.spatial.transform import Rotation


def priority(trial):
    return -trial["margin_passes"], trial["joint_travel_rad"], trial["index"]


def travel(trajectory):
    q = np.asarray([point.positions for point in trajectory.points])
    if len(q) < 2 or not np.isfinite(q).all():
        raise RuntimeError("Expected a complete finite joint trajectory")
    return float(np.abs(np.diff(q, axis=0)).sum())


def endpoint(arm, start, motion):
    from agribot_hil_apple.harvest import FINGERS, JOINTS

    if list(motion.joint_names) != JOINTS or not motion.points:
        raise RuntimeError("Planning did not return the ordered arm joints")
    joints = dict(zip(start.joint_state.name, start.joint_state.position, strict=True))
    return arm.state([*motion.points[-1].positions, *(joints[name] for name in FINGERS)])


def pregrasp_plans(arm, current, point, q, seeded):
    from agribot_hil_apple.harvest import FINGERS, JOINTS, STOW

    if seeded:
        # MoveIt's generic IK may return an equivalent wrist branch with much longer travel.
        measured = dict(zip(current.joint_state.name, current.joint_state.position, strict=True))
        seeds = ([measured[name] for name in JOINTS], STOW[:len(JOINTS)])
        for seed in seeds:
            try:
                candidate = arm.plant.solve(point, Rotation.from_quat(q),
                                            np.clip(seed, arm.plant.lower, arm.plant.upper))
                yield arm.plan(current, arm.state([*candidate, *(measured[name] for name in FINGERS)]))
            except (RuntimeError, TimeoutError):
                continue
    yield arm.plan(current, arm.ik(point, q, current))


def choose(arm, fruit, up, baseline, output, log, attempt, *, screened_only=False, max_scout_views=1):
    from agribot_hil_apple.harvest import pose
    from experiments.orbot_baseline import run as robot

    original = list(baseline(arm, fruit, up))
    stem = None
    views = 0
    for index, (p, _, q) in enumerate(original):
        try:
            start = arm.state()
            path = arm.plan(start, arm.ik(p, q, start))
        except (RuntimeError, TimeoutError):
            continue
        arm.execute(path)
        views += 1
        try:
            rgb, depth, stamp = arm.fresh_wrist()
            xyz, rot = robot.tool_pose(arm)
            cam = robot.wrist_camera(arm, xyz, rot)
            suffix = "" if views == 1 else f"_view{views}"
            np.savez_compressed(output / f"scout_{attempt}{suffix}.npz", rgb=rgb, depth_m=depth, stamp_ns=stamp,
                                camera_in_base=np.r_[cam.origin, cam.rotation.as_quat()], hfov=cam.hfov)
            visible = robot.reacquire(robot.apples(rgb, depth, cam, far=.45), fruit.center)
            stem = robot.stem(depth, cam, fruit if visible is None else visible, up)
            reason = "No reliable stem in the scout frame"
        except (RuntimeError, TimeoutError) as error:
            reason = str(error)
        if stem is not None:
            break
        log(dict(event="scout_view_refused", attempt=attempt, view=views, index=index, reason=reason))
        if views >= max_scout_views:
            break
    if not views:
        log(dict(event="no_scout_pose", attempt=attempt, fruit=fruit.center.tolist()))
        return
    if stem is None:
        log(dict(event="no_execution" if screened_only else "fallback", attempt=attempt, reason=reason))
        if not screened_only:
            yield from original
        return
    point, axis, support = stem
    log(dict(event="scout", attempt=attempt, index=index, view=views, stamp_ns=stamp, fruit=fruit.center.tolist(),
             stem=point.tolist(), support=support))

    trials = []
    current = arm.state()
    forecast = getattr(arm, "forecast_transfer", None) if screened_only else None
    for i, (_, direction, q) in enumerate(original):
        pregrasp = point - .100 * direction
        row = dict(event="candidate", attempt=attempt, index=i, feasible=False)
        try:
            refusal = "No checked pregrasp"
            for transit in pregrasp_plans(arm, current, pregrasp, q, seeded=forecast is not None):
                try:
                    prestate = endpoint(arm, current, transit)
                    approach = arm.strict_cartesian(prestate, pose(point, q))
                    end_joints = np.asarray(approach.points[-1].positions)
                    reached, _ = arm.plant.pose(end_joints)
                    if np.linalg.norm(reached - point) > .002:
                        raise RuntimeError("Screened approach did not reach the observed stem")
                    effort = travel(transit) + travel(approach)
                    if forecast is not None:
                        row["transfer_forecast"] = forecast(end_joints, fruit.center, point, axis, direction)
                    break
                except (RuntimeError, TimeoutError) as error:
                    refusal = str(error)
            else:
                raise RuntimeError(refusal)
        except (RuntimeError, TimeoutError) as error:
            log(row | dict(reason=str(error)))
            continue
        side = np.cross(axis, direction)
        side /= max(np.linalg.norm(side), 1.e-9)
        # Nearby terminal paths are a conservative ranking signal, not a mesh clearance distance.
        margins = 0
        for unit in (axis, -axis, side, -side):
            try:
                arm.strict_cartesian(prestate, pose(point + .003 * unit, q))
            except (RuntimeError, TimeoutError):
                continue
            margins += 1
        row.update(feasible=True, margin_passes=margins, joint_travel_rad=effort)
        log(row)
        trials.append((row, (pregrasp, direction, q), transit))

    ranked = sorted(trials, key=lambda trial: priority(trial[0]))
    if screened_only and not ranked:
        log(dict(event="no_execution", attempt=attempt, reason="No collision-checked grasp"))
        return
    tried = set()
    for row, frame, transit in ranked:
        tried.add(row["index"])
        if forecast is not None:
            arm.remember_ranked_pregrasp(frame[0], frame[2], transit)
        log(dict(event="execute_ranked", attempt=attempt, index=row["index"],
                 margin_passes=row["margin_passes"], joint_travel_rad=row["joint_travel_rad"]))
        yield frame
        if screened_only:
            return
    if len(tried) < len(original):
        log(dict(event="fallback", attempt=attempt, reason="No screened candidate completed the fresh wrist check"))
        for i, frame in enumerate(original):
            if i not in tried:
                yield frame
