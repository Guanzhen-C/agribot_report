"""Run the frozen native mobile task with raw or verified route-normalized retreat feedback."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from task_vla_wire import RESEARCH_SCHEMA
from . import orchard_native_observation_value as obs, retreat_progress as progress
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "verified-short-retreat-native-handoff-v152"
PARK = "t63003_005"
ORDER = ("raw", "normalized", "normalized", "raw")
HANDOFF = "retreat_handoff_inputs.npz"
WITNESS = "retreat_handoff_witness.json"


def freeze(original, diagnostic, root):
    lock = original / "roster.json"
    p = read(lock)
    handoff = read(diagnostic)
    plan_path = original / (PARK+"_short_only") / "protocol.json"
    template = obs.verify_case(plan_path.parent, p)
    station = Path(template["stationary"])
    stationary = read(station)
    adapter = Path(stationary["adapter"])
    found, = [r for r in handoff["native_diagnostic"]["normalized_travel"] if r["case"] == PARK+"_learned_value"]
    same, = [r for r in handoff["native_diagnostic"]["frozen"] if r["case"] == found["case"]]
    if (handoff["schema"] != "matched-retreat-travel-coverage-v151" or not found["passed"] or same["passed"] or
            found["normalized"] != "normalized_physical_travel" or template["case"]["park_id"] != PARK):
        raise ValueError("Only the known originally feasible short retreat may motivate this development comparison")
    native = original / "verified_native.json"
    inherited = p["audit_inputs"] | read(native)["inputs"] | handoff["inputs"]
    direct = p["inputs"] | fingerprints([lock, plan_path, station, adapter, diagnostic, native,
                                        Path(__file__), Path(progress.__file__)])
    require_hashes(direct)  # Historical ancestors are checked once in the final audit, not at boot.
    root.mkdir(exist_ok=False, parents=True)
    cases, saved = [], []
    for i, role in enumerate(ORDER, 1):
        row = template["case"] | dict(id=f"{PARK}_{i}_{role}", retreat_input=role, retreat_branch=list(progress.SHORT))
        folder = root / row["id"]
        folder.mkdir()
        case = folder / "protocol.json"
        save(case, template | dict(stage=SCHEMA, case=row, inputs=direct, retreat_input=role,
              adapter_sha256=direct[str(adapter)], original_short_case=str(plan_path), retreat_branch=list(progress.SHORT)))
        cases.append(row)
        saved.append(case)
    save(root / "roster.json", p | dict(stage=SCHEMA, cases=cases, inputs=direct | fingerprints(saved),
         audit_inputs=inherited, scope="Four cold starts at one previously exposed mobile park. "
         "Use the same original admitted short branch and the same short observation in both roles. "
         "Do not distinguish modes until after real stopped short retreat with the same held fruit."))
    print(json.dumps(dict(registered=len(cases), order=ORDER, branch=progress.SHORT)), flush=True)


def verify_case(case, roster):
    row, = [r for r in roster["cases"] if r["id"] == case.name]
    path = case / "protocol.json"
    require_hashes({str(path): roster["inputs"][str(path)]})
    p = read(path)
    if (roster["stage"] != SCHEMA or p["stage"] != SCHEMA or p["case"] != row or
            tuple(r["retreat_input"] for r in roster["cases"]) != ORDER or p["retreat_input"] != row["retreat_input"] or
            tuple(p["retreat_branch"]) != progress.SHORT or row["park_id"] != PARK or
            p["observer"] != "short_only" or p["deadline_ns"] != [obs.LIVE.T_SIM_NS, obs.LIVE.T_WALL_NS]):
        raise ValueError("The registered route, observation policy, and original timing must be unchanged")
    restore = read(Path(p["original_short_case"]))
    permitted = {"stage", "case", "inputs", "retreat_input", "adapter_sha256", "original_short_case", "retreat_branch"}
    if {k: v for k,v in p.items() if k not in permitted} != {k: v for k,v in restore.items() if k not in permitted}:
        raise ValueError("A registered route dependency changed between treatment and control")
    require_hashes(p["inputs"])
    return p


def as_pose(p):
    return [p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]


def tracked_retreat(original):
    def retreat(self, model):
        arm = self.arm
        stem, branch = self.exit_at_close
        if tuple(branch) != progress.SHORT:
            raise RuntimeError("The measured pre-close check did not admit the assigned original short branch")
        motion = dict(model=model, stem=list(map(float, stem)), branch=list(branch), plan_q=None)
        prior_fk, prior_cart, prior_execute = arm.fk, arm.cartesian, arm.execute
        trajectory = None

        def fk(*a, **kw):
            pose = prior_fk(*a, **kw)
            if "start" not in motion:
                if a or kw or not arm.observation:
                    raise RuntimeError("The original short plan requires measured initial TCP and base feedback")
                motion.update(start=as_pose(pose), base_start=list(arm.observation["base_in_world"]))
            return pose

        def cartesian(start, goal):
            nonlocal trajectory
            if trajectory is not None:
                raise RuntimeError("Capture exactly the checked retreat trajectory")
            trajectory = prior_cart(start, goal)
            if not trajectory.points:
                raise RuntimeError("No checked retreat endpoint exists")
            motion.update(goal=as_pose(goal), joint_goal=dict(zip(trajectory.joint_names,
                trajectory.points[-1].positions, strict=True)), plan_q=dict(zip(start.joint_state.name,
                start.joint_state.position, strict=True)))
            return trajectory

        def execute(planned):
            if planned is not trajectory or "goal" not in motion:
                raise RuntimeError("The handoff witness cannot be applied to another motion")
            motion["dispatch_ns"] = arm.get_clock().now().nanoseconds
            prior_execute(planned)
            motion["finished_ns"] = arm.get_clock().now().nanoseconds
            motion["finished_wall_ns"] = time.monotonic_ns()

        arm._retreat_handoff_motion = None
        with (patch.object(arm, "fk", fk), patch.object(arm, "cartesian", cartesian),
              patch.object(arm, "execute", execute)):
            result = original(self, model)
        if not motion.get("finished_ns"):
            raise RuntimeError("No original measured loaded retreat completed")
        arm._retreat_handoff_motion = motion
        arm.event("native_short_retreat_motion", **motion)
        return result
    return retreat


def tracked_observe(original):
    def observe(self, step, suffix="", after=None):
        result = original(self, step, suffix, after=after)
        if self.phase == "clear":
            arm = self.arm
            _, _, wrist, overview, observed, _ = result
            motion = getattr(arm, "_retreat_handoff_motion", None)
            raw = self.directory / "raw" / f"step_{step:02d}{suffix}.npz"
            with np.load(raw, allow_pickle=False) as packet:
                tcp = packet["tcp_in_base"].tolist()
                joints = dict(zip(packet["joint_names"].tolist(), packet["joint_positions"].tolist(), strict=True))
                if wrist != int(packet["depth_stamp_ns"]) or observed["base_in_world"] != packet["base_in_world"].tolist():
                    raise RuntimeError("Do not substitute a different wrist or body receipt at the handoff")
            contacts = arm.stem_matches(self.model, motion["finished_ns"]*1e-9 if motion else 0.)
            window = getattr(arm, "_anchor_window", None)
            query = dict(step=step, model=self.model, requested=self.model, held=arm.report.get("held_fruit"),
                deposited=bool(arm.report["harvested"]), parked=arm.parking_engaged, unrestrained=arm.transit_status is False,
                wrist_ns=wrist, overview_ns=overview, decision_ns=arm.get_clock().now().nanoseconds,
                wall_ns=time.monotonic_ns(), joint_wall_ns=round(arm.joint_receipt*1e9),
                body_ns=round(observed["stamp"]*1e9), tcp=tcp, joints=joints, base=observed["base_in_world"],
                body_packets=list(window.rows) if window else [], raw=str(raw),
                contact={str(k): [[round(t*1e9), list(p)] for t,p in seq] for k,seq in contacts.items()})
            self._retreat_handoff = dict(query=query, motion=motion, certificate=progress.assess(motion, query))
        return result
    return observe


def routed_request(original, task, registered):
    def request(self, step, photos, state, suffix=""):
        if self.phase != "clear":
            return original(self, step, photos, state, suffix)
        witness = self._retreat_handoff
        if witness["query"]["step"] != step or self.recording or self.arm.policy.metadata["min_margin"] != .12:
            raise RuntimeError("An unrelated or stale query cannot trigger measured normalization")
        original_encode = task.encode_feedback
        wrote = False

        def encode(raw, images, feedback, schema, **kw):
            nonlocal wrote
            if wrote or schema != RESEARCH_SCHEMA:
                raise RuntimeError("Only the original one-decision schema may use the variant")
            views, features = original_encode(raw, images, feedback, schema, **kw)
            copy, reason = progress.qualify(features, witness["certificate"])
            changed = registered["retreat_input"] == "normalized" and reason == "normalized_physical_travel"
            np.savez_compressed(self.directory / HANDOFF, views=views, raw=features, normalized=copy,
                                instruction=self.instruction)
            save(self.directory / WITNESS, witness | dict(mode=registered["retreat_input"],
                 transformed=changed, feature_reason=reason))
            wrote = True
            return views, copy if changed else features

        with patch.object(task, "encode_feedback", encode):
            action, evidence = original(self, step, photos, state, suffix)
        if not wrote:
            raise RuntimeError("Missing actual full-vocabulary query at clear phase")
        return action, evidence
    return request


@contextmanager
def instrument(p):
    import task_vla_rollout as task
    from paper import chain_oracle, chain_runtime

    actual = chain_runtime.ChainChecks
    if actual is not chain_oracle.ChainChecks or progress.SHORT not in chain_oracle.RETREATS:
        raise ValueError("No additional branch or different execution namespace may be installed")
    previous = actual.check_current_grasp

    def check(self, state):
        with patch.object(chain_oracle, "RETREATS", (progress.SHORT,)):
            result = previous(self, state)
        if result["labels"] == [1, 1, 1, 1] and result["details"]["selected_retreat_m"] != list(progress.SHORT):
            raise ValueError("The already installed native planner did not check the specified short path")
        return result

    with (patch.object(actual, "check_current_grasp", check),
          patch.object(chain_runtime.LiveChain, "retreat", tracked_retreat(chain_runtime.LiveChain.retreat)),
          patch.object(task.WholePick, "observe", tracked_observe(task.WholePick.observe)),
          patch.object(task.WholePick, "request_action", routed_request(task.WholePick.request_action, task, p))):
        yield


def worker(case):
    p = verify_case(case, read(case.parent / "roster.json"))
    with instrument(p), patch.object(obs, "verify_case", verify_case):
        obs.worker(case)


def verify_handoff(row, p):
    run = Path(row["run"])
    harvest = run / "harvest.json"
    events = read(harvest)["events"] if harvest.is_file() else []
    plan, done = (unique(events, k) for k in ("chain_preclose_verified", "native_short_retreat_motion"))
    at = unique(events, "task_policy_step", guard_state="clear")
    result = dict(id=row["id"], role=p["retreat_input"], closed=row.get("contact"), reached=bool(done),
                  stage=row["decision_stage"], retained=row["full"], error=row["error"])
    wpath, data = (run / "whole_task" / n for n in (WITNESS, HANDOFF))
    if plan and plan["labels"] == [1, 1, 1, 1] and plan["details"]["selected_retreat_m"] != list(progress.SHORT):
        raise ValueError("Do not count a different planned retreat")
    if not at:
        if row["full"]:
            raise ValueError("A completed trial cannot omit the native handoff decision")
        return result | dict(clear=None), {}
    w = read(wpath)
    md, q, evidence = w["motion"], w["query"], w["certificate"]
    raw = Path(q["raw"])
    actual = run / at["model_input"]
    moved = unique(events, "task_action_executed", action="RETREAT", guard_state_after="clear")
    dropped = unique(events, "fruit_deposited")
    if (progress.assess(md, q) != evidence or not done or not moved or not plan or
            any(done[k] != v for k,v in md.items()) or moved["step"]+1 != at["step"] or
            moved["model"] != at["model"] or at["model"] != q["model"] or
            q["wrist_ns"] != at["wrist_stamp_ns"] or q["overview_ns"] != at["overview_stamp_ns"] or
            w["mode"] != p["retreat_input"] or at["active_adapter_sha256"] != p["adapter_sha256"] or
            (dropped and dropped["model"] != at["model"]) or row["full"] and not dropped):
        raise ValueError("Handoff evidence must come from the executed original short route and held fruit")
    with (np.load(data, allow_pickle=False) as both, np.load(actual, allow_pickle=False) as chosen,
          np.load(raw, allow_pickle=False) as packet):
        replayed, reason = progress.qualify(both["raw"], evidence)
        use = w["mode"] == "normalized" and reason == "normalized_physical_travel"
        if (w["feature_reason"] != reason or use != w["transformed"] or q["joints"] !=
                dict(zip(packet["joint_names"].tolist(), packet["joint_positions"].tolist(), strict=True)) or
                q["tcp"] != packet["tcp_in_base"].tolist() or q["base"] != packet["base_in_world"].tolist() or
                q["wrist_ns"] != int(packet["depth_stamp_ns"]) or
                not np.array_equal(replayed, both["normalized"]) or not np.array_equal(both["views"], chosen["views"]) or
                chosen["instruction"].item() != both["instruction"].item() or
                not np.array_equal(chosen["state"], both["normalized" if use else "raw"])):
            raise ValueError("The actual model query must use only the registered fresh observation")
    return result | dict(clear=dict(model=at["model"], action=at["action"], accepted=at["accepted"],
           scores=at["scores"], margin=at["margin"], certificate=evidence, transformed=w["transformed"],
           feature_reason=w["feature_reason"], deposited=bool(dropped), frame=str(data))), fingerprints([wpath, data, raw, actual])


def audit(root):
    lock = root / "roster.json"
    roster = read(lock)
    first = verify_case(root / roster["cases"][0]["id"], roster)
    settings = read(Path(first["radius_fit"]))
    models = obs.native.scoring.models
    fitted = models.load_interval(Path(settings["fitted"]))
    rank = obs.native.scoring.ranker(fitted, settings["calibration"])
    with patch.object(obs, "verify_case", verify_case), patch.object(obs.LIVE, "rank", rank):
        obs.audit(root)
    native, vision = root / "verified_native.json", root / "verified_observation_integrations.json"
    actual = read(native)
    traces = read(vision)
    if actual["pending"] or len(actual["rows"]) != len(ORDER):
        raise ValueError("Keep all terminal outcomes and earlier vetoes in the registered denominator")
    rows = []
    signed = actual["inputs"] | traces["inputs"] | fingerprints([native, vision, lock, Path(__file__)])
    for row in actual["rows"]:
        p = verify_case(root / row["id"], roster)
        result, files = verify_handoff(row, p)
        signed |= files
        rows.append(result)
    require_hashes(signed)
    counts = Counter((r["role"], r["stage"]) for r in rows)
    save(root / "verified_retreat_handoffs.json", dict(schema=SCHEMA, inputs=signed, rows=rows,
         scope="Actual isolated mobile outcomes at the same known park. Do not treat selected short-path cold starts "
               "as independent orchard-wide evidence; physical and model-phase events are separate."))
    print(json.dumps(dict(stages={str(k): v for k,v in counts.items()}, rows=rows)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "original", "diagnostic"):
        p.add_argument("--"+k,type=lambda v: Path(v).resolve(), required=k == "root")
    p.add_argument("--limit", type=int, default=len(ORDER))
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.original, a.diagnostic, a.root)
        elif a.mode == "worker":
            obs.LIVE.reference.measured.isolated()
            worker(a.root)
        elif a.mode == "record":
            with patch.object(obs.native.NATIVE.reference.tolerance.cross, "__spec__", __spec__):
                obs.native.NATIVE.reference.tolerance.cross.record(a.root, a.limit)
        else:
            audit(a.root)
