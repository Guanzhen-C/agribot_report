"""Teach actual stem twist, retained carry and tray release to the native VLA head."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import fit_continuous_contact_balance as contact, fit_continuous_launch_balance as launch
from . import fit_continuous_recovery_balance as recover
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M, integrate, safe_actions
from .continuous_dataset import read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble
from .retimed_continuous_study import read, verify, write
from .score_continuous_prefix_pair import infer_cases


FAMILIES = ("approach", "close", "twist", "carry", "open", "return")
SCHEDULE = ("twist", "close", "twist", "open", "carry", "approach", "open", "return")
METHODS = ("prefix_control", "stem_custody_flow")
SEED = 34517


def physical_pool(folder, inventory):
    proof_path = folder/"physical_pick.json"
    carry_path = folder/"physical_carry_verified.json"
    proof, carry = read(proof_path), read(carry_path)
    pins = proof["evidence"] | proof["inputs"] | carry["inputs"]
    verify(pins)
    site = proof["site"]
    tree = inventory[site]
    events_file, raw_file = folder/"harvest.json", folder/"stem_trace.jsonl"
    raw = [json.loads(line) for line in raw_file.read_text().splitlines()]
    events = read(events_file)["events"]
    event_time = lambda key: next(r["sim_time"] for r in events if r["event"] == key)
    grip, brk, opened = (proof[key] for key in ("grip", "break_event", "opening"))
    intentional = event_time("intentional_tray_release_command")
    samples = carry["tray_witnesses"]
    if (carry["site"] != site or carry["release"]["sim_time"] != intentional or
        any(r not in raw or r["fruit"] != proof["model"] for r in (grip, brk, opened)) or
        not (brk["left"] and brk["right"] and grip["sim_s"] < brk["sim_s"] < intentional <= opened["sim_s"]) or
        any(r.get("fruit") == proof["model"] and r["event"] in ("opened_grip", "grip_slipped") and
            brk["sim_s"] < r["sim_s"] < intentional for r in raw) or
        samples != proof["tray_positions"] or len(samples) != 5 or
        any(not (-.15 < x < .03 and abs(y) < .14 and .22 < z < .32 and opened["sim_s"] < t)
            for t, (x,y,z) in samples)):
        raise ValueError("Only actual retained, intentionally released and deposited stem picks may supervise")
    tape = folder/"continuous"/site
    meta = read(tape/"recording.json")
    if meta["terminal_hold_observed"] is not True or meta["site"] != site or Path(meta["source"]) != folder:
        raise ValueError("Require the original mounted cameras and same episode's terminal hold")
    windows, stats = read_windows(tape, HORIZON)
    twist, stow = event_time("expert_traction_motion"), event_time("stowing_arm")
    grouped = {key: [] for key in FAMILIES}
    for w in windows:
        t, actions = w.stamp_ns/1.e9, w.actions[:EXECUTE_STEPS]
        d = np.linalg.norm(actions[:, :3].sum(axis=0))
        r = np.linalg.norm(actions[:, 3:6].sum(axis=0))
        lower = w.measured[7] - actions[:, 6].min()
        higher = actions[:, 6].max() - w.measured[7]
        key = None
        if t < twist and lower > .001:
            key = "close"
        elif twist-.30 <= t < brk["sim_s"]+.20 and r > .005:
            key = "twist"
        elif brk["sim_s"]+.20 <= t < intentional-.30 and d > .003:
            key = "carry"
        elif intentional-.25 <= t < intentional+2. and higher > .001:
            key = "open"
        elif t < grip["sim_s"] and d > .004:
            key = "approach"
        elif stow <= t and d > .003:
            key = "return"
        if key:
            grouped[key].append(w)
    if min(map(len, grouped.values())) < 5:
        raise ValueError("The physical recording must cover all six actual motion families")
    inputs = {str(p): sha256(p) for p in {proof_path, carry_path, tape/"recording.json", tape/"samples.jsonl",
              *(p for group in grouped.values() for w in group for p in w.tracks)}}
    return dict(site=site, tree=tree, groups=grouped, stats=stats, source=str(folder)), pins | inputs


def batches(pools, corrections, picked, steps, use_physical):
    rng, matched = np.random.default_rng(SEED), np.random.default_rng(SEED+1)
    for i, pair in enumerate(recover.training_batches(pools, corrections, steps, True)):
        next_group = SCHEDULE[(i//2) % len(SCHEDULE)]
        if i % 4 == 1 or i % 4 == 3:
            items = picked[next_group]
            physical = items[int(rng.integers(len(items)))], launch.PROMPT
            # The primary orbit of ordinary action families is identical for both methods.
            if use_physical:
                pair[1] = physical
        if i % 4 == 2:
            kind = recover.REGIONS[(i//4)%2]
            choices = [clip["early"] for clip in corrections if clip["region"] == kind]
            take = choices[int(matched.integers(len(choices)))]
            pair[1] = take[int(matched.integers(len(take)))], launch.PROMPT
        yield pair


def directed_losses(velocity, teacher, noise, time):
    xyz, jaw, limit = contact_base_losses(velocity, teacher, noise, time)
    clean = teacher + time[:, None, None]*(noise-teacher-velocity)
    expected, actual = (a[:, :EXECUTE_STEPS, :3].sum(dim=1) for a in (teacher, clean))
    length = torch.linalg.vector_norm(expected, dim=1)
    toward = (actual*expected).sum(dim=1)/length.clamp_min(1.e-5)
    moving = length >= .10
    direction_error = (F.relu(.45*length-toward).square()*moving).sum()/moving.sum().clamp_min(1)
    angle_error = (clean[:, :EXECUTE_STEPS, 3:6]-teacher[:, :EXECUTE_STEPS, 3:6]).cumsum(dim=1)
    angular = F.huber_loss(angle_error, torch.zeros_like(angle_error), delta=.20)
    return xyz + .30*direction_error + .50*angular, jaw, limit


contact_base_losses = contact.losses_on_clean


def score_custody(actor, hold):
    result = {}
    for group, all_windows in hold["groups"].items():
        windows = [all_windows[i] for i in np.linspace(0, len(all_windows)-1, min(28, len(all_windows)), dtype=int)]
        data = []
        for w, p in zip(windows, infer_cases(actor, windows, [], launch.PROMPT, 4), strict=True):
            predicted = np.asarray(p["predicted"][:EXECUTE_STEPS])
            predicted[:, 6] = np.clip(predicted[:, 6], 0., MAX_GAP_M)
            target = w.actions[:EXECUTE_STEPS]
            exact = integrate(w.measured, target)
            angular_target = w.actions[:EXECUTE_STEPS, 3:6].sum(axis=0)
            angular_prediction = predicted[:, 3:6].sum(axis=0)
            try:
                path = integrate(w.measured, safe_actions(predicted))
            except ValueError:
                err, angle = recover.PENALTY_MM, 1000.
                correct = False
            else:
                err = float(np.linalg.norm(path[-1, :3]-exact[-1, :3])*1000.)
                angle = float((Rotation.from_quat(path[-1, 3:7])*Rotation.from_quat(exact[-1, 3:7]).inv()).magnitude()*1000.)
                correct = bool(angular_target@angular_prediction > 0.)
            data.append(dict(t_ns=w.stamp_ns, endpoint_mm=err, angular_mrad=angle, rotation_direction=correct,
                             jaw_error_mm=float(np.mean(np.abs(target[:,6]-predicted[:,6]))*1000),
                             raw=p["predicted"]))
        result[group] = dict(n=len(data), endpoint_mm=float(np.mean([r["endpoint_mm"] for r in data])),
            angular_mrad=float(np.mean([r["angular_mrad"] for r in data])),
            directed_rotation=sum(r["rotation_direction"] for r in data),
            jaw_error_mm=float(np.mean([r["jaw_error_mm"] for r in data])), records=data)
    return result


def decision(metrics, original_recovery):
    baseline, control, candidate = (metrics[key] for key in ("starting_q342", *METHODS))
    stage = lambda m: m["custody"]["twist"]
    twist = (stage(candidate)["directed_rotation"] >= stage(baseline)["directed_rotation"] and
             stage(candidate)["angular_mrad"] <= .98*min(stage(baseline)["angular_mrad"],stage(control)["angular_mrad"]))
    jaw = all(candidate["custody"][key]["jaw_error_mm"] <= baseline["custody"][key]["jaw_error_mm"]+.70
              for key in ("close", "open"))
    route, old = candidate["route"]["all"], baseline["route"]["all"]
    route_ok = (route["n"] == route["valid_with_jaw_limit"] and route["post_limit_endpoint_mean_mm"] <= 1.10*old["post_limit_endpoint_mean_mm"]
                and route["jaw_mean_mm"] <= old["jaw_mean_mm"]+.60)
    recover_ok = all(candidate["recovery"][region]["onset"]["directed"] >= original_recovery[region]["onset"]["directed"] and
                     candidate["recovery"][region]["whole"]["mean_error_mm"] <= original_recovery[region]["whole"]["mean_error_mm"]
                     for region in recover.REGIONS)
    return dict(allow_parked_check=twist and jaw and route_ok and recover_ok, twist_transfer=twist,
                retained_jaw_precision=jaw, ordinary_route=route_ok, both_recovery_directions=recover_ok)


def run(a):
    corpus, tests, _, pins = contact.expanded(a)
    pools, _ = contact.make_pools(corpus)
    clips, recovery_hold, sources = recover.corrections(a.recovery, a.recovery_hold)
    previous = read(a.recovery_fit)
    weights = previous["results"]["recovery_balanced"]
    initial = Path(weights["weights"])
    inventory = {r["site"]: r["tree"] for r in read(Path(read(a.manifest)["inventory"]))["rows"]}
    training, p1 = physical_pool(a.native_train, inventory)
    validation, p2 = physical_pool(a.native_hold, inventory)
    if validation["tree"] in {r["tree"] for r in corpus} | {training["tree"], 114} or training["tree"] == 114:
        raise ValueError("Hold the native physical test on a tree not used in either training cohort")
    pins |= sources | p1 | p2 | {str(initial): weights["weights_sha256"], str(a.recovery_fit): sha256(a.recovery_fit),
                                   str(Path(__file__).resolve()): sha256(Path(__file__))}
    verify(pins)
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    describe = lambda x: (x | dict(groups={k: len(v) for k, v in x["groups"].items()}))
    write(out/"protocol.json", dict(inputs=pins, horizon=HORIZON, steps_per_method=a.steps,
        training=describe(training), validation=describe(validation), locked_blind_tree=114,
        custody_fraction=.25, correction_fraction=.25, seed=SEED,
        scope="Action labels only shape sampling; inference still uses raw cameras, measured TCP/jaw, and text."))
    actor = ContinuousSmolVLA(a.device)

    def score(name):
        ordinary = launch.scores(actor, tests)
        summary = dict(route=contact.exact_metrics(ordinary, tests), recovery=recover.score_recovery(actor, recovery_hold),
                       custody=score_custody(actor, validation))
        write(out/f"{name}_predictions.json", summary | dict(route_records=ordinary))
        return summary

    actor.restore(initial)
    metrics, fits = {"starting_q342": score("starting_q342")}, {}
    for name in METHODS:
        actor.restore(initial)
        params = list(actor.actor.weights.values())
        optimizer = torch.optim.AdamW(params, lr=3.e-5)
        trace = []
        with patch.object(contact, "losses_on_clean", directed_losses):
            for i, batch in enumerate(batches(pools, clips, training["groups"], a.steps, name == METHODS[1]), 1):
                torch.manual_seed(SEED+i)
                actor.policy.train()
                optimizer.zero_grad(set_to_none=True)
                loss = contact.constrained_flow(actor, *assemble(batch))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite native fit")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
                optimizer.step()
                trace.append(loss.item())
                if i%32 == 0 or i == a.steps:
                    print(json.dumps(dict(method=name, step=i, loss=float(np.mean(trace))),allow_nan=False),flush=True)
                    trace.clear()
        del optimizer, loss
        checkpoint = out/f"{name}.safetensors"
        actor.checkpoint(checkpoint)
        actor.restore(checkpoint)
        pins[str(checkpoint)] = sha256(checkpoint)
        fits[name] = dict(weights=str(checkpoint),weights_sha256=pins[str(checkpoint)])
        metrics[name] = score(name)
    verify(pins)
    gate = decision(metrics, previous["metrics"]["starting_q325"]["recovery"])
    concise = {name: dict(route=m["route"], **{kind: {group: {k:v for k,v in row.items() if k != "records"}
              for group,row in m[kind].items()} for kind in ("recovery", "custody")}) for name,m in metrics.items()}
    comparison = out/"comparison.json"
    write(comparison, dict(inputs=pins, results=fits, metrics=concise, gate=gate,
                           scope="Offline predictions on actual recorded motion; no rollout or readiness claim."))
    if gate["allow_parked_check"]:
        write(out/"limited_live_selection.json", dict(results=dict(native_flow=fits[METHODS[1]]),
            report=str(comparison), report_sha256=sha256(comparison), selected=METHODS[1],
            scope="Eligible for one isolated Gazebo run under the same native actuator checks."))
    print(json.dumps(gate,allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).resolve()
    for name in ("manifest", "initial", "slow-route", "action-reference", "recovery", "recovery-fit",
                 "native-train", "native-hold", "output"):
        p.add_argument("--"+name, type=path, required=True)
    p.add_argument("--hold", type=path, action="append", nargs=2, required=True)
    p.add_argument("--admit", type=path, action="append", required=True)
    p.add_argument("--recovery-hold", required=True, nargs=2)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--steps", type=int, choices=range(64,257), default=160, metavar="64..256")
    torch.set_num_threads(2)
    run(p.parse_args())
