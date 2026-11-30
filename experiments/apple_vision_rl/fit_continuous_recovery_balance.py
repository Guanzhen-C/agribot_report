"""Match native flow updates with and without measured deviation recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import fit_continuous_contact_balance as contact, fit_continuous_launch_balance as launch
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M, PERIOD_NS, safe_actions
from .continuous_dataset import read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble
from .retimed_continuous_study import read, verify, write
from .score_continuous_prefix_pair import infer_cases


SEED = 34217
REGIONS = ("descent", "ascent")
METHODS = ("route_replay", "recovery_balanced")
PENALTY_MM = 160.


def corrections(report, held):
    audit = read(report)
    pins = audit["inputs"].copy()
    verify(pins)
    train, tests, seen = [], [], set()
    for row in audit["cases"]:
        if row["status"] != "captured":
            continue
        name, region = row["episode"], row["region"]
        if (Path(name).name != name or name in seen or region not in REGIONS or
                row["goal_position_error_m"] > .012 or row["goal_orientation_error_rad"] > .06):
            raise ValueError("Only verified physical correction episodes may be used")
        seen.add(name)
        folder = report.parent/"continuous"/name
        clock, stats = read_windows(folder, HORIZON)
        start, end = row["began_ns"], row["completed_ns"]
        windows = [w for w in clock if start-350_000_000 <= w.stamp_ns < end-350_000_000]
        files = {folder/"recording.json", folder/"samples.jsonl", *(p for w in windows for p in w.tracks)}
        if (len(windows) != row["windows"] or stats != row["statistics"] or start >= end or
                not all(str(f.resolve()) in pins for f in files) or
                read(folder/"recording.json")["terminal_hold_observed"] is not True):
            raise ValueError("Recovery labels must match the audited causal recording")
        moving = [w for w in windows if np.linalg.norm(w.actions[:EXECUTE_STEPS, :3].sum(axis=0)) >= .003]
        if len(moving) < 24:
            raise ValueError("A useful episode must contain real measured corrective motion")
        early_limit = moving[0].stamp_ns + 15*PERIOD_NS
        early = [w for w in moving if w.stamp_ns <= early_limit]
        if len(early) < 4:
            raise ValueError("The recording did not cover the onset of its recovery")
        sampled = sorted({w.stamp_ns for w in early} | {moving[i].stamp_ns for i in
            np.linspace(0, len(moving)-1, 36, dtype=int)})
        case = dict(name=name, region=region, count=len(windows), early=early,
                    moving=moving, all_windows=windows, evaluation=[w for w in moving if w.stamp_ns in sampled])
        (tests if name in held else train).append(case)
    if ({r["name"] for r in tests} != set(held) or len(tests) != 2 or
        any(sum(r["region"] == region for r in tests) != 1 or
            sum(r["region"] == region for r in train) < 2 for region in REGIONS)):
        raise ValueError("Hold back one entire recording from each direction, with two train episodes each")
    return train, tests, pins | {str(report): sha256(report)}


def training_batches(pools, train, steps, use_recovery):
    random = np.random.default_rng(SEED)
    grouped = {region: [r for r in train if r["region"] == region] for region in REGIONS}
    for i, route in enumerate(contact.batches(pools, steps)):
        # Substitute the second slot for half the batches. The first slot is identical.
        if use_recovery and i % 2 == 0:
            cases = grouped[REGIONS[(i//2) % len(REGIONS)]]
            case = cases[int(random.integers(len(cases)))]
            windows = case[("early", "moving", "all_windows")[(i//4) % 3]]
            route[1] = windows[int(random.integers(len(windows)))], launch.PROMPT
        yield route


def score_recovery(model, tests):
    results = {}
    for case in tests:
        windows = case["evaluation"]
        early = {w.stamp_ns for w in case["early"]}
        predictions = infer_cases(model, windows, [], launch.PROMPT, 4)
        rows = []
        for w, prediction in zip(windows, predictions, strict=True):
            prefix = np.asarray(prediction["predicted"][:EXECUTE_STEPS])
            raw_jaw = bool(np.logical_or(prefix[:, 6] < 0., prefix[:, 6] > MAX_GAP_M).any())
            prefix[:, 6] = np.clip(prefix[:, 6], 0., MAX_GAP_M)
            desired = w.actions[:EXECUTE_STEPS]
            wanted = desired[:, :3].sum(axis=0)
            issued = prefix[:, :3].sum(axis=0)
            try:
                safe_actions(prefix)
            except ValueError:
                endpoint, projection = None, None
            else:
                endpoint = float(1000.*np.linalg.norm(issued-wanted))
                projection = float(1000.*issued.dot(wanted)/np.linalg.norm(wanted))
            rows.append(dict(t_ns=w.stamp_ns, early=w.stamp_ns in early, endpoint_error_mm=endpoint,
                directed_progress_mm=projection, raw_jaw_outside=raw_jaw,
                bounded_jaw_mean_error_mm=float(1000.*np.mean(np.abs(prefix[:, 6]-desired[:, 6]))), **dict(
                raw_actions=prediction["predicted"])))
        def summarize(items):
            n = len(items)
            return dict(n=n, directed=sum(r["directed_progress_mm"] is not None and r["directed_progress_mm"] > 0 for r in items),
                raw_jaw_outside=sum(r["raw_jaw_outside"] for r in items),
                mean_error_mm=float(np.mean([r["endpoint_error_mm"] if r["endpoint_error_mm"] is not None
                                             else PENALTY_MM for r in items])),
                jaw_mean_error_mm=float(np.mean([r["bounded_jaw_mean_error_mm"] for r in items])))
        results[case["region"]] = dict(episode=case["name"], whole=summarize(rows),
                                       onset=summarize([r for r in rows if r["early"]]), records=rows)
    return results


def judge(stats):
    start, control, candidate = (stats[n] for n in ("starting_q325", *METHODS))
    withstand = [dict(region=region, scope=part,
        pass_gate=(candidate["recovery"][region][part]["directed"] >= start["recovery"][region][part]["directed"] and
                   candidate["recovery"][region][part]["mean_error_mm"] <= 1.10*start["recovery"][region][part]["mean_error_mm"]))
        for region in REGIONS for part in ("whole", "onset")]
    stable = candidate["route"]["all"]
    previous = start["route"]["all"]
    ordinary = (stable["valid_with_jaw_limit"] == stable["n"] == previous["n"] and
        stable["post_limit_endpoint_mean_mm"] <= 1.12*previous["post_limit_endpoint_mean_mm"] and
        stable["jaw_mean_mm"] <= previous["jaw_mean_mm"]+.60 and
        candidate["route"]["close"]["jaw_mean_mm"] <= start["route"]["close"]["jaw_mean_mm"]+.65)
    wins = [region for region in REGIONS
            if all(candidate["recovery"][region]["whole"]["mean_error_mm"] <= .95*m["recovery"][region]["whole"]["mean_error_mm"]
                   for m in (start, control))]
    return dict(allow_parked_check=ordinary and all(r["pass_gate"] for r in withstand) and bool(wins),
                ordinary_route_envelope=ordinary, recovery_gates=withstand, improved_against_both=wins)


def run(a):
    corpus, tests, _, pins = contact.expanded(a)
    pools, excluded = contact.make_pools(corpus)
    train, held, sources = corrections(a.recovery, a.recovery_hold)
    comparison = read(a.starting_fit)
    initial = comparison["results"]["balanced_native_flow"]
    if sorted(r["tree"] for r in tests) != sorted(entry["tree"] for entry in comparison["by_site"]["balanced_native_flow"].values()):
        raise ValueError("Guard the same independently recorded routine route test trees")
    pins |= sources | {str(a.starting_fit): sha256(a.starting_fit), initial["weights"]: initial["weights_sha256"],
                       str(Path(__file__).resolve()): sha256(Path(__file__))}
    verify(pins)
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    describe = lambda rows: [dict(episode=r["name"], region=r["region"], windows=r["count"],
                                early=len(r["early"]), moving=len(r["moving"]), evaluation=len(r["evaluation"])) for r in rows]
    write(out/"protocol.json", dict(inputs=pins, seed=SEED, steps_per_method=a.steps, horizon=HORIZON,
        train=describe(train), holdout=describe(held), held_original_route_trees=sorted(r["tree"] for r in tests),
        untouched_blind_tree=114, route_train_trees=sorted({r["tree"] for r in corpus}),
        excluded_route_intervals=excluded, recovery_exposure=.25, invalid_prefix_penalty_mm=PENALTY_MM,
        scope="Recovery split by complete recording at one site; this is not proof of generalization to new fruit."))
    model = ContinuousSmolVLA(a.device)

    def score(name):
        records = launch.scores(model, tests)
        recovery = score_recovery(model, held)
        summary = dict(route=contact.exact_metrics(records, tests), recovery=recovery)
        write(out/f"{name}_predictions.json", summary | dict(route_records=records))
        return summary

    model.restore(Path(initial["weights"]))
    scores = {"starting_q325": score("starting_q325")}
    fits = {}
    for method in METHODS:
        model.restore(Path(initial["weights"]))
        params = list(model.actor.weights.values())
        optimizer = torch.optim.AdamW(params, lr=3.e-5)
        losses = []
        for i, batch in enumerate(training_batches(pools, train, a.steps, method == METHODS[1]), 1):
            torch.manual_seed(SEED+i)
            model.policy.train()
            optimizer.zero_grad(set_to_none=True)
            loss = contact.constrained_flow(model, *assemble(batch))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite matched native flow loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if i % 32 == 0 or i == a.steps:
                print(json.dumps(dict(method=method, step=i, recent_loss=float(np.mean(losses))), allow_nan=False), flush=True)
                losses.clear()
        path = out/f"{method}.safetensors"
        model.checkpoint(path)
        pins[str(path)] = sha256(path)
        fits[method] = dict(weights=str(path), weights_sha256=pins[str(path)])
        del optimizer, loss
        model.restore(path)
        scores[method] = score(method)
    verify(pins)
    gate = judge(scores)
    concise = {name: dict(route=value["route"], recovery={r: {k: x for k, x in data.items() if k != "records"}
               for r, data in value["recovery"].items()}) for name, value in scores.items()}
    result = out/"comparison.json"
    write(result, dict(inputs=pins, starting=initial, results=fits, metrics=concise, gate=gate, horizon=HORIZON,
                       scope="Offline comparison only. No collision validation, autonomous pick, or route completion claimed."))
    if gate["allow_parked_check"]:
        write(out/"limited_live_selection.json", dict(results=dict(native_flow=fits[METHODS[1]]),
            report=str(result), report_sha256=sha256(result), selected=METHODS[1],
            scope="One quarantined software-only native feasibility run; not a readiness decision."))
    print(json.dumps(dict(metrics=concise, gate=gate), allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).resolve()
    for key in ("manifest", "initial", "slow-route", "action-reference", "recovery", "starting-fit", "output"):
        p.add_argument("--"+key, type=path, required=True)
    p.add_argument("--hold", type=path, nargs=2, action="append", required=True)
    p.add_argument("--admit", type=path, action="append", required=True)
    p.add_argument("--recovery-hold", required=True, nargs=2, metavar=("DESCENT", "ASCENT"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--steps", type=int, choices=range(64, 257), default=160, metavar="64..256")
    torch.set_num_threads(2)
    run(p.parse_args())
