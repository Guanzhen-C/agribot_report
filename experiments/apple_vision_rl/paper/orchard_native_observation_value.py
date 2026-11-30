"""Exercise optional forward observation inside the guarded native Gazebo workflow."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_native_radius_comparison as native
from . import orchard_native_radius_contrast as paired
from . import orchard_observation_value as value
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session
from .stem_match_plan import comparable, pose_gap


SCHEMA = "native-checked-observation-value-integration-v142"
DONOR = "t63003_005_195_assigned_0"
TREATMENTS = ("short_only", "learned_value", "always_long", "geometry_uncertainty")
EXTRA_M = .026
SCOUT = "adaptive_short.npz"
LIVE, REG = native.LIVE, native.REG
ARCHIVE = native.boundary.ARCHIVE
STABILITY = native.boundary.STABILITY
FRAMES = ("anchor_0.npz", SCOUT, "anchor_1.npz", "anchor_2.npz")


def direct_paths(data):
    if isinstance(data, dict):
        for k, item in data.items():
            if k not in ("inputs", "audit_inputs"):
                yield from direct_paths(item)
    elif isinstance(data, (list, tuple)):
        for item in data:
            yield from direct_paths(item)
    elif isinstance(data, str) and data.startswith("/") and "\n" not in data and len(data) < 2048:
        p = Path(data)
        if p.is_file():
            yield p


def freeze(source, checkpoint, root):
    previous, donor, evidence = source / "roster.json", source / DONOR / "protocol.json", source / "verified_native.json"
    model = checkpoint / "verified_training.json"
    registry, old, complete, trained = map(read, (previous, donor, evidence, model))
    found, = [r for r in complete["rows"] if r["id"] == DONOR]
    if (registry["stage"] != paired.SCHEMA or not found["full"] or old["case"] not in registry["cases"] or
            trained["schema"] != value.SCHEMA or old["case"]["tree"] in trained["training_trees"] or
            old["side"] != native.FORWARD or old["bias_m"] != 0.):
        raise ValueError("Use the verified native baseline and a policy trained on other trees")
    original_native = Path(old["stationary"])
    station = read(original_native)
    fitted = [checkpoint / "model.json", *(checkpoint / f"head_{s}.npz" for s in value.SEEDS)]
    model_hashes = fingerprints(fitted)
    if any(trained["inputs"].get(k) != v for k, v in model_hashes.items()):
        raise ValueError("The observation weights must already be frozen")
    archive = registry["inputs"] | complete["inputs"] | old["inputs"] | trained["inputs"]
    direct = fingerprints([previous, donor, evidence, model, original_native,
                           Path(__file__), Path(native.__file__), Path(value.__file__), Path(LIVE.__file__),
                           *fitted, *direct_paths(old), *direct_paths(station)])
    require_hashes(archive | direct)
    root.mkdir(parents=True, exist_ok=False)
    cases, files = [], []
    for method in TREATMENTS:
        row = old["case"] | dict(id=f"{old['case']['park_id']}_{method}", observer=method)
        row = {k: v for k, v in row.items() if k not in ("assigned_action", "assigned_trim_m", "action_protocol")}
        case = root / row["id"]
        case.mkdir()
        private = case / "native.json"
        save(private, station | dict(inputs=direct))
        path = case / "protocol.json"
        save(path, old | dict(stage=SCHEMA, case=row, stationary=str(private), inputs=direct | fingerprints([private]),
                              observation_checkpoint=str(checkpoint), observer=method, extra_observation_m=EXTRA_M))
        files.extend((private, path))
        cases.append(row)
    save(root / "roster.json", dict(schema=native.NATIVE.reference.SCHEMA, stage=SCHEMA, cases=cases,
         parks={old["case"]["park_id"]: registry["parks"][old["case"]["park_id"]]}, inputs=direct | fingerprints(files),
         audit_inputs=archive, scope="Prior-tested single park for closed-loop integration, not an independent efficacy test. "
         "Observer may request one checked exposure; same original trim rank, motion, VLA, optical and custody."))
    print(json.dumps(dict(cases=len(cases), park=old["case"]["park_id"], methods=TREATMENTS)), flush=True)


def verify_case(case, roster):
    row, = [r for r in roster["cases"] if case.name == r["id"]]
    path = case / "protocol.json"
    require_hashes({str(path): roster["inputs"][str(path)]})
    p = read(path)
    if (roster["stage"] != SCHEMA or tuple(r["observer"] for r in roster["cases"]) != TREATMENTS or
            p["stage"] != SCHEMA or p["case"] != row or row["observer"] != p["observer"] or
            p["side"] != native.FORWARD or p["extra_observation_m"] != EXTRA_M or
            p["deadline_ns"] != [LIVE.T_SIM_NS, LIVE.T_WALL_NS]):
        raise ValueError("No substitute observation policy, route or deadline is allowed")
    require_hashes(p["inputs"])
    return p


def choose(p, fitted, optics, bundle, far, short, nominal, base, reserve=None, measure=None):
    ranking, index = LIVE.rank(p, [far, short], nominal, base, optics, fitted)
    if index is None:
        desc = dict(available={value.ROBUST: None})
    else:
        desc = value.F.evaluate((far, short), ranking[index]["target"], base, optics)
    if measure is not None:
        reserve = measure()
    allowed = value.eligible(reserve["sim_room_s"], reserve["wall_room_s"], reserve["sim_extra_s"],
                             reserve["wall_extra_s"], reserve["route_checked"])
    decision = value.select(p["observer"], desc, bundle, allowed, reserve["sim_extra_s"])
    return dict(method=p["observer"], budget=reserve, allowed=allowed, inspect=decision, short_choice=index,
                frames=[far["path"], short["path"]], nominal=nominal, base=base)


def actor(original, cfg, out, optics, p, fitted, factory):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import matching_state, plan_duration

    bundle = value.load_bundle(Path(p["observation_checkpoint"]))
    measure = LIVE.reference.measured

    class Observe(factory(original, cfg, out, optics, p)):
        def advance(self):
            arm = self.arm
            base = arm.wait_observation()["base_in_world"]
            nominal = [*(self.target + value.PREGRASP_DISTANCE*self.direction), *self.q]
            origin = [*(self.target + LIVE.STAGE_M*self.direction), *self.q]
            lock = cfg["expected"]
            if not all(comparable(q, base, lock[k], lock["base"]) for q, k in
                       ((nominal, "terminal"), (origin, "origin"))):
                raise RuntimeError("Measured pose is outside the original mobile grasp envelope")
            self.verified_pose([*self.target, *self.q], base)
            checks = self.paper_chain.checks

            def current():
                state = arm.state()
                if not checks.valid(state).valid:
                    raise RuntimeError("A collision-free open tool state is required")
                return state

            def plan(state, goal):
                path = arm.cartesian(state, pose(goal[:3], goal[3:]))
                return path, plan_duration(path)

            def execute(state, path):
                if not matching_state(state, current()):
                    raise RuntimeError("The checked motion no longer starts at the observed state")
                arm.execute(path)

            def capture(name, target, after):
                self.verified_pose(target, base)
                file = out / name
                found = snapshot(self, file, target[:3], after)
                return LIVE.rgbd(file), found["matched_ns"]

            def worst_tail(state):
                return max(plan(state, LIVE.reference.shifted_terminal(nominal, trim))[1] for trim in p["trim_menu_m"])

            state = current()
            execute(state, plan(state, origin)[0])
            self.verified_pose(origin, base)
            clock = lambda: arm.get_clock().now().nanoseconds
            begin, start_wall = clock(), time.monotonic_ns()
            a, b = LIVE.routes(origin, nominal)[native.FORWARD][:2]
            later = [*(np.array(origin[:3]) + EXTRA_M*self.direction), *self.q]

            def budget(durations, count, segment):
                elapsed = (clock()-begin)*1e-9
                reserve = measure.reserve_s(durations, count)
                slack = LIVE.T_SIM_NS*1e-9 - elapsed - reserve
                arm.event("native_observation_budget", role=native.FORWARD, segment=segment,
                          elapsed_s=elapsed, reserve_s=reserve, slack_s=slack)
                if elapsed < 0. or slack < 0. or time.monotonic_ns()-start_wall >= LIVE.T_WALL_NS:
                    raise RuntimeError("Unchanged observation horizon has insufficient time")

            state = current()
            preplan, first_leg = plan(state, b)
            tail = worst_tail(finish_state(preplan, state))
            budget([first_leg, tail], 3, -1)
            budget([first_leg, tail], 3, 0)
            far, stamp = capture("anchor_0.npz", a, (-1, -1))
            state = current()
            short_path, actual_duration = plan(state, b)
            budget([actual_duration, tail], 2, 1)
            execute(state, short_path)
            short, stamp = capture(SCOUT, b, stamp)

            state = current()
            standard_tail = measure.reserve_s([worst_tail(state)], 1)
            proposed, planning_reason, extra_s = None, None, bundle["extra_upper_s"]
            try:
                proposed, extra_path_s = plan(state, later)
                tail_after_extra = worst_tail(finish_state(proposed, state))
                extra_s = max(extra_s, measure.reserve_s([extra_path_s, tail_after_extra], 2) - standard_tail)
            except (RuntimeError, ValueError, TimeoutError) as error:
                planning_reason = f"{type(error).__name__}: {error}"
            def measure_reserve():
                sim_elapsed = (clock()-begin)*1e-9
                wall_elapsed = (time.monotonic_ns()-start_wall)*1e-9
                return dict(route_checked=proposed is not None and planning_reason is None,
                            sim_room_s=LIVE.T_SIM_NS*1e-9-sim_elapsed-standard_tail,
                            wall_room_s=LIVE.T_WALL_NS*1e-9-wall_elapsed-1.5*standard_tail,
                            sim_elapsed_s=sim_elapsed, wall_elapsed_s=wall_elapsed, terminal_reserve_s=standard_tail,
                            sim_extra_s=extra_s, wall_extra_s=1.5*extra_s, planning_reason=planning_reason)

            decision = choose(p, fitted, optics, bundle, far, short, nominal, base, measure=measure_reserve)
            decision_at = clock()
            if not max(far["stamp"], short["stamp"]) < decision_at:
                raise RuntimeError("The observation decision did not follow both short input images")
            arm.event("native_adaptive_observation_choice", **decision, decision_stamp_ns=decision_at, begin_ns=begin)
            if decision["inspect"]["request"]:
                budget([extra_path_s, tail_after_extra], 2, "optional")
                execute(state, proposed)
                second, stamp = capture("anchor_1.npz", later, stamp)
                selected = later
            else:
                # The audit ties the canonical selected image to the actual short capture receipt.
                alias = out / "anchor_1.npz"
                with Path(short["path"]).open("rb") as raw, alias.open("xb") as destination:
                    shutil.copyfileobj(raw, destination)
                second, selected = LIVE.rgbd(alias), b

            state = current()
            frames = [far, second]
            ranking, choice = LIVE.rank(p, frames, nominal, base, optics, fitted)
            starts = [plan(state, candidate["target"]) for candidate in ranking]
            budget([max(duration for _, duration in starts)], 1, 2)
            arm.event("preclose_rank", policy=p["policy"], frames=[f["path"] for f in frames], nominal=nominal,
                      base=base, bias_m=p["bias_m"], checks=[s for _, s in starts], decision_stamp_ns=clock(),
                      choice=choice, candidates=ranking)
            if choice is None:
                raise RuntimeError("No unique two-frame terminal action was supported")
            result = ranking[choice]
            target = result["target"]
            arm.event("tolerance_terminal_goal", side=native.FORWARD, trim_m=result["trim_m"], nominal=nominal,
                      planned=target, horizon_ns=LIVE.T_SIM_NS, prior_camera_positions=[a, selected])
            execute(state, starts[choice][0])
            final, stamp = capture("anchor_2.npz", target, stamp)
            elapsed = max(stamp)-begin
            if not 0 < elapsed <= LIVE.T_SIM_NS or time.monotonic_ns() - start_wall > LIVE.T_WALL_NS:
                raise RuntimeError("The terminal exposure exceeded the original horizon")
            error, angle = pose_gap(final["tcp"], target)
            if error > .0015 or angle > .012:
                raise RuntimeError("The open tool did not reach the proposed action")
            self.anchor_frames = tuple(frames)
            arm.event("native_anchor_route_measured", role=native.FORWARD, elapsed_s=elapsed*1e-9,
                      frames=[f["path"] for f in [*frames, final]])
            self.verify_axis(final)
            arm.event("tolerance_terminal_measured", frame=final["path"], actual=final["tcp"],
                      error_m=error, error_rad=angle)
            self.phase = "at_stem"
            return False

    return Observe


def worker(case):
    run = REG.execute

    def wrap(c, p, extra=()):
        with patch.object(ARCHIVE, "FRAMES", FRAMES):
            return run(c, p, (*extra, (LIVE, "actor", STABILITY.tracked_pose_factory(actor))))

    with (patch.object(REG, "execute", wrap), patch.object(native, "verify_case", verify_case)):
        native.worker(case)


def observations(row, protocol, fitted, optics, archive):
    folder = Path(row["run"])
    harvest = folder / "harvest.json"
    events = read(harvest)["events"] if harvest.is_file() else []
    choice = unique(events, "native_adaptive_observation_choice")
    requested = choice and choice["inspect"]["request"]
    planned_names = FRAMES if not choice or requested else ("anchor_0.npz", SCOUT, "anchor_2.npz")
    with patch.object(ARCHIVE, "FRAMES", planned_names):
        originals = ARCHIVE.raw_receipts(folder, events, "stored")
    proofs = [e for e in events if e["event"] == "native_shared_stability"]
    clocks = [e for e in events if e["event"] == "native_anchor_clock_window" and e["passed"]]
    if len(proofs) != len(clocks) or len(proofs) > len(originals) or (row.get("decision") and len(proofs) != len(originals)):
        raise ValueError("Every admitted adaptive camera frame needs the original measured stop and clock proof")
    for r, w, c in zip(originals[:len(proofs)], proofs, clocks, strict=True):
        path = Path(r["path"])
        STABILITY.receipt(path, w, r, "rolling")
        if (c["path"] != r["path"] or c["body_ns"] != w["samples"][-1]["ns"] or
                c["depth_ns"] != r["matched_ns"][0] or not 0 <= c["depth_ns"]-c["body_ns"] <= STABILITY.WRIST_GAP_NS):
            raise ValueError("Adaptive path did not retain the original causal acquisition rule")
    if not choice and row.get("decision"):
        raise ValueError("An observed trim requires a preceding extra-view decision")
    method, extra_time = protocol["observer"], None
    archive.update(fingerprints(Path(r["path"]) for r in originals))
    if choice:
        far, short = [LIVE.rgbd(folder / f) for f in planned_names[:2]]
        if choice["decision_stamp_ns"] <= max(far["stamp"], short["stamp"]):
            raise ValueError("The observation policy saw a future frame")
        bundle = value.load_bundle(Path(protocol["observation_checkpoint"]))
        room = choice["budget"]
        slack = (LIVE.T_SIM_NS*1e-9-room["sim_elapsed_s"]-room["terminal_reserve_s"],
                 LIVE.T_WALL_NS*1e-9-room["wall_elapsed_s"]-1.5*room["terminal_reserve_s"])
        if (slack != (room["sim_room_s"], room["wall_room_s"]) or room["sim_extra_s"] < bundle["extra_upper_s"] or
                room["wall_extra_s"] != 1.5*room["sim_extra_s"]):
            raise ValueError("The optional view must keep the registered sim and wall reserves")
        calc = choose(protocol, fitted, optics, bundle, far, short, choice["nominal"], choice["base"], choice["budget"])
        if any(choice[k] != v for k, v in calc.items()):
            raise ValueError("The action must replay from the actual short evidence")
        final_pair = folder / "anchor_1.npz"
        if final_pair.is_file():
            archive.update(fingerprints([final_pair]))
            if requested:
                last = LIVE.rgbd(final_pair)
                if not choice["decision_stamp_ns"] < last["stamp"]:
                    raise ValueError("The long view must be acquired after deciding to move")
                extra_time = (last["stamp"]-short["stamp"])*1e-9
            elif archive[str(final_pair)] != archive[str(folder / SCOUT)]:
                raise ValueError("A skipped observation cannot substitute pixels into the selected near frame")
    b = [e for e in events if e["event"] == "native_observation_budget"]
    for e in b:
        if not math.isclose(e["slack_s"], LIVE.T_SIM_NS*1e-9 - e["elapsed_s"] - e["reserve_s"], rel_tol=0., abs_tol=1e-10):
            raise ValueError("Observation changed the original simulation deadline")
    return dict(id=row["id"], method=method, actual_scout=len(originals) >= 2, requested=requested,
                observed_long=extra_time is not None, extra_exposure_sim_s=extra_time, full=row["full"],
                contact=row["contact"], terminal_time_s=row["route"]["elapsed_s"] if row.get("route") else None,
                stage=row["decision_stage"], error=row["error"])


def audit(root):
    lock = root / "roster.json"
    roster = read(lock)
    require_hashes(roster["inputs"] | roster["audit_inputs"])
    first = verify_case(root / roster["cases"][0]["id"], roster)
    fit = read(Path(first["radius_fit"]))
    exported = native.scoring.models.load_interval(Path(fit["fitted"]))
    optics = LIVE.load_fit(Path(read(Path(first["stationary"]))["calibration"]))
    rows, signed = [], roster["inputs"] | fingerprints([lock, Path(__file__)])

    def preserve_choices(data):
        for row in data["rows"]:
            p = verify_case(root / row["id"], roster)
            rows.append(observations(row, p, exported, optics, signed))

    with (patch.object(native, "verify_case", verify_case), patch.object(native, "ORDER", TREATMENTS),
          patch.object(REG.previous, "verify_stability", preserve_choices)):
        native.audit(root)
    basis = root / "verified_native.json"
    signed |= read(basis)["inputs"] | fingerprints([basis, root / "verified_comparison.json"])
    require_hashes(signed)
    counts = Counter((r["method"], r["stage"]) for r in rows)
    save(root / "verified_observation_integrations.json", dict(schema=SCHEMA, inputs=signed, rows=rows,
         scope="Original actual mobile outcomes on one previously exposed park. Separate cold starts and one "
               "repetition per role cannot establish learning benefit, causal time saving or generalization."))
    print(json.dumps(dict(rows=rows, finished=sum(counts.values()))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "source", "checkpoint"):
        parser.add_argument("--" + k, type=lambda v: Path(v).resolve(), required=k == "root")
    a = parser.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        if a.command == "freeze":
            freeze(a.source, a.checkpoint, a.root)
        else:
            LIVE.reference.measured.isolated()
            if a.command == "record":
                require_hashes(read(a.root / "roster.json")["inputs"])
                with patch.object(native.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
                    native.NATIVE.reference.tolerance.cross.record(a.root, len(TREATMENTS))
            elif a.command == "worker":
                worker(a.root)
            else:
                audit(a.root)
