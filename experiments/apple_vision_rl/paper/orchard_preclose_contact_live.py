"""Try the two-frame ranking policies in the original guarded mobile harvest."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_gripper_tolerance_cross as reference, orchard_preclose_contact as endpoint
from . import orchard_gripper_tolerance_audit as proof
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_route_bank import STAGE_M, T_SIM_NS, T_WALL_NS, routes
from .orchard_cylindrical_center import load_fit
from .orchard_optical_rank_inversion import BIAS_M, TRIMS_M
from .orchard_preclose_contact_study import baseline
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


SCHEMA = "live-preterminal-contact-comparison-v91"
POLICIES = ("learned_contact", "learned_optical_calibrated", "calibrated_cylinder")


def freeze(source, training, root):
    file = source / "roster.json"
    roster, results = read(file), read(training)
    if roster["schema"] != reference.SCHEMA or results["schema"] != endpoint.SCHEMA:
        raise ValueError("Use the frozen physical two-trim protocol and the matched training")
    low, = [q for q in roster["cases"] if q["tree"] == 329 and q["repeat"] == 1 and q["trim_m"] == min(TRIMS_M)]
    origin = source / low["id"] / "protocol.json"
    cfg = read(origin)
    stationary = Path(cfg["stationary"])
    if cfg["study_mode"] != "mobile" or cfg["bias_m"] != BIAS_M:
        raise ValueError("Keep the verified driving route and the same low/high candidates")
    training_folders = list(training.parent.glob("exclude_*"))
    folder, = (f for f in training_folders if 329 not in read(f / "training.json")["trees"])
    model_config = folder / "training.json"
    model_paths = {target: [str(folder / f"{target}_{seed}.npz") for seed in endpoint.SEEDS]
                   for target in ("contact", "optical")}
    paths = [Path(p) for paths in model_paths.values() for p in paths]
    weight_sources = fingerprints([model_config, *paths])
    signed = results["inputs"] | roster["inputs"] | cfg["inputs"] | weight_sources | fingerprints([
        file, origin, training, stationary, Path(__file__), Path(reference.__file__),
    ])
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    cases, configs = [], []
    for repeat, policies in enumerate((POLICIES, POLICIES[::-1]), 1):
        for policy in policies:
            row = low | dict(id=f"repeat_{repeat}_{policy}", repeat=repeat)
            config = root / row["id"] / "protocol.json"
            config.parent.mkdir()
            save(config, cfg | dict(inputs=signed, case=row, decision_schema=SCHEMA, policy=policy,
                  trim_menu_m=list(TRIMS_M), weight_sources=weight_sources, model_paths=model_paths,
                  model_config=str(model_config)))
            configs.append(config)
            cases.append(row)
    save(root / "roster.json", dict(schema=SCHEMA, cases=cases, inputs=signed | fingerprints(configs),
         purpose="Known native route integration, two simulations per policy. Not a held-out orchard test. "
                 "Both terminal plans and the same calibration are available to all rankers. "
                 "A ranking does not authorize closing or override a native VLA action."))


def weights(p):
    require_hashes(p["weight_sources"])
    declaration = read(Path(p["model_config"]))
    if declaration["seeds"] != list(endpoint.SEEDS) or p["case"]["tree"] in declaration["trees"]:
        raise ValueError("Test tree must not enter the ranked action checkpoint")
    out = {}
    for target, paths in p["model_paths"].items():
        models = []
        for path in paths:
            with np.load(path, allow_pickle=False) as f:
                net = endpoint.Endpoint()
                net.load_state_dict({k: torch.from_numpy(f[k]) for k in net.state_dict()})
                models.append((net.eval(), torch.from_numpy(f["mean"]), torch.from_numpy(f["scale"])))
        out[target] = models
    return out, declaration["geometry_width_mm"]


def rank(p, frames, nominal, base, optics, fitted):
    values, width = fitted
    candidates = [dict(trim_m=v, target=reference.shifted_terminal(nominal, v)) for v in p["trim_menu_m"]]
    for c in candidates:
        c["features"] = endpoint.describe(frames, c["target"], base, p["bias_m"] * 1000., optics)
    if not all(c["features"] is not None for c in candidates):
        return candidates, None
    if p["policy"] == "calibrated_cylinder":
        scores = baseline(candidates, "cylinder_mm", width, True)
    else:
        mode = "contact" if p["policy"] == "learned_contact" else "optical"
        scores = np.mean([[v["score"] for v in endpoint.predict(candidates, f, mode, calibrated=True)]
                          for f in values[mode]], axis=0).tolist()
    for c, score in zip(candidates, scores, strict=True):
        c["score"] = float(score)
    return candidates, int(np.argmax(scores)) if abs(scores[0] - scores[1]) > 1e-6 else None


def actor(original, cfg, out, optics, p, fitted, factory):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .chain_sweep import PREGRASP_DISTANCE
    from .orchard_deadline_harvest import matching_state, plan_duration

    measured = reference.measured
    role = p["side"]

    class LiveRanker(factory(original, cfg, out, optics, p)):
        def advance(self):
            arm = self.arm
            base = arm.wait_observation()["base_in_world"]
            nominal = [*(self.target + PREGRASP_DISTANCE*self.direction), *self.q]
            origin = [*(self.target + STAGE_M*self.direction), *self.q]
            locked = cfg["expected"]
            if any(not comparable(t, base, locked[k], locked["base"]) for t, k in
                   ((nominal, "terminal"), (origin, "origin"))):
                raise RuntimeError("The measured park differs from the frozen grasp envelope")
            self.verified_pose([*self.target, *self.q], base)
            checks = self.paper_chain.checks

            def checked():
                state = arm.state()
                if not checks.valid(state).valid:
                    raise RuntimeError("No collision-free current state for the open-jaw route")
                return state

            def plan(state, goal):
                path = arm.cartesian(state, pose(goal[:3], goal[3:]))
                return path, plan_duration(path)

            def drive(state, path):
                if not matching_state(state, checked()):
                    raise RuntimeError("A checked route did not start at the observed joints")
                arm.execute(path)

            def collect(index, target, after):
                self.verified_pose(target, base)
                file = out / f"anchor_{index}.npz"
                data = snapshot(self, file, target[:3], after)
                return rgbd(file), data["matched_ns"]

            state = checked()
            drive(state, plan(state, origin)[0])
            self.verified_pose(origin, base)
            points = routes(origin, nominal)[role][:2]
            clock = lambda: arm.get_clock().now().nanoseconds
            begin, wall = clock(), time.monotonic_ns()

            def budget(seconds, frames, segment):
                used = clock() - begin
                reserve = measured.reserve_s(seconds, frames)
                slack = (T_SIM_NS - used)*1e-9 - reserve
                arm.event("native_observation_budget", role=role, segment=segment,
                          elapsed_s=used*1e-9, reserve_s=reserve, slack_s=slack)
                if used < 0 or slack < 0. or time.monotonic_ns() - wall >= T_WALL_NS:
                    raise RuntimeError("Unchanged observation horizon has insufficient time")

            forecast, state = [], checked()
            for i, point in enumerate(points):
                if i == 0 and role == "forward":
                    forecast.append(None)
                else:
                    path, duration = plan(state, point)
                    forecast.append(duration)
                    state = finish_state(path, state)
            longest = max(plan(state, reference.shifted_terminal(nominal, trim))[1] for trim in p["trim_menu_m"])
            forecast.append(longest)
            budget(forecast, 3, -1)

            frames, stamp = [], (-1, -1)
            for i, point in enumerate(points):
                if i == 0 and role == "forward":
                    budget(forecast[1:], 3, i)
                else:
                    state = checked()
                    path, duration = plan(state, point)
                    budget([duration, *forecast[i+1:]], 3-i, i)
                    drive(state, path)
                frame, stamp = collect(i, point, stamp)
                frames.append(frame)
            state = checked()
            ranking, choice = rank(p, frames, nominal, base, optics, fitted)
            fixed_paths = [plan(state, c["target"]) for c in ranking]
            budget([max(s for _, s in fixed_paths)], 1, 2)
            arm.event("preclose_rank", policy=p["policy"], frames=[f["path"] for f in frames], nominal=nominal,
                      base=base, bias_m=p["bias_m"], checks=[s for _, s in fixed_paths],
                      decision_stamp_ns=clock(), choice=choice, candidates=ranking)
            if choice is None:
                raise RuntimeError("No unique two-frame terminal action was supported")
            action = ranking[choice]
            target = action["target"]
            arm.event("tolerance_terminal_goal", side=role, trim_m=action["trim_m"], nominal=nominal,
                      planned=target, horizon_ns=T_SIM_NS, prior_camera_positions=points)
            drive(state, fixed_paths[choice][0])
            final, stamp = collect(2, target, stamp)
            elapsed = max(stamp) - begin
            if not 0 < elapsed <= T_SIM_NS or time.monotonic_ns() - wall > T_WALL_NS:
                raise RuntimeError("The terminal exposure exceeded the original horizon")
            error, angle = pose_gap(final["tcp"], target)
            if error > .0015 or angle > .012:
                raise RuntimeError("The open tool did not reach the proposed action")
            self.anchor_frames = tuple(frames)
            arm.event("native_anchor_route_measured", role=role, elapsed_s=elapsed*1e-9,
                      frames=[f["path"] for f in [*frames, final]])
            self.verify_axis(final)
            arm.event("tolerance_terminal_measured", frame=final["path"], actual=final["tcp"],
                      error_m=error, error_rad=angle)
            self.phase = "at_stem"
            return False

    return LiveRanker


def worker(case):
    reference.measured.isolated()
    p = read(case / "protocol.json")
    if (p["decision_schema"] != SCHEMA or p["study_mode"] != "mobile" or
            p["policy"] not in POLICIES or tuple(p["trim_menu_m"]) != TRIMS_M or p["bias_m"] != BIAS_M):
        raise ValueError("Use the unchanged lock for the native mobile simulator")
    require_hashes(p["inputs"])
    torch.set_num_threads(2)
    fitted, original = weights(p), reference.factory
    with patch.object(reference, "factory", lambda orig, cfg, out, optics, p:
                      actor(orig, cfg, out, optics, p, fitted, original)):
        reference.worker(case)


def assess_frames(out, events, row, cfg, p, fitted, optics):
    decision = unique(events, "preclose_rank")
    goal = unique(events, "tolerance_terminal_goal")
    if not decision:
        if goal or unique(events, "native_anchor_ramp_issued"):
            raise ValueError("A physical trim or ramp was issued without a recorded decision")
        return proof.frames(out, events, row, cfg)
    paths = [out / f"anchor_{i}.npz" for i in range(2)]
    frames = [rgbd(f) for f in paths]
    values, choice = rank(p, frames, decision["nominal"], decision["base"], optics, fitted)
    if (decision["frames"] != list(map(str, paths)) or decision["bias_m"] != p["bias_m"] or
            decision["policy"] != p["policy"] or choice != decision["choice"] or
            values != decision["candidates"] or max(f["stamp"] for f in frames) >= decision["decision_stamp_ns"]):
        raise ValueError("Cannot reproduce the runtime rank from the two preceding original files")
    if (choice is None) != (goal is None) or (goal and goal["trim_m"] != values[choice]["trim_m"]):
        raise ValueError("Native execution changed the selected action")
    intent = row | dict(trim_m=values[choice]["trim_m"]) if goal else row
    return proof.frames(out, events, intent, cfg) | dict(decision=decision)


def audit(root):
    path = root / "roster.json"
    roster = read(path)
    if roster["schema"] != SCHEMA:
        raise ValueError("Not the matched comparison")
    signed = roster["inputs"] | fingerprints([path, Path(__file__)])
    torch.set_num_threads(2)
    rows = []
    cache = {}
    for row in roster["cases"]:
        case = root / row["id"]
        p = read(case / "protocol.json")
        old = read(Path(p["stationary"]))
        key = old["calibration"]
        if key not in cache:
            cache[key] = load_fit(Path(key))
        with patch.object(proof.native, "frames", lambda out, events, info, cfg:
                          assess_frames(out, events, info, cfg, p, weights(p), cache[key])):
            result, inputs = proof.native.episode(case, row)
        if result.get("native_ramp") and result["contact"] is None and result["error"] == proof.ALL_PADS_FAILURE:
            result["contact"] = False
        if result.get("native_ramp"):
            result["physical"] = proof.physical(Path(result["run"]), result)
        if (Path(result["run"]) / "scene/pad_geometry.json").is_file():
            inputs |= proof.geometry(Path(result["run"]) / "scene", p)
        signed |= inputs
        rows.append(result | dict(policy=p["policy"]))
        print(json.dumps(dict(policy=p["policy"], stage=result["stage"], contact=result["contact"],
                              loaded=result["loaded"], error=result["error"])), flush=True)
    require_hashes(signed)
    save(root / "verified_live_contact.json", dict(schema=SCHEMA, rows=rows, inputs=signed,
         scope="Known-site native integration. Recomputed causal decisions, original optical/SmolVLA/physical "
               "contact checks, and original navigation. Unexecuted or pre-close failures are not contact misses."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for name in ("root", "prior", "training"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=name == "root")
    p.add_argument("--limit", type=int, default=6)
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.prior, args.training, args.root)
    elif args.command == "record":
        with patch.object(reference.cross, "__spec__", __spec__):
            reference.cross.record(args.root, args.limit)
    elif args.command == "worker":
        worker(args.root)
    else:
        audit(args.root)
