"""Compare matched short-retreat supervision with measured path-normalized feedback."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA
from . import orchard_custody_fit as fit
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "matched-retreat-travel-coverage-v151"
SHORT = (.035, -.007)
REFERENCE_LENGTH_M = math.hypot(.05, .03)
SOURCE_WINDOW = (0.80, 1.20)
# GripFeedback divides positions stored as twice the measured TCP by 0.20.
TRAVEL_SCALE_M = .10


def normalized(state, branch, displacement):
    """Only re-express actual measured completion of the already checked short route."""
    if tuple(branch) != SHORT:
        return state, "original_branch"
    if state.shape != (30,):
        return state, "unqualified_measurement"
    current = state[25]*TRAVEL_SCALE_M
    expected = math.hypot(*SHORT)
    fraction = displacement/expected
    if (not np.isfinite(state).all() or not math.isfinite(displacement) or
            not SOURCE_WINDOW[0] <= fraction <= SOURCE_WINDOW[1] or
            state[22] != 4. or state[23] != 0. or state[24] != 2. or
            abs(current-displacement) > .012 or abs(state[29]-min(3., 4.*state[25])) > 1e-6):
        return state, "unqualified_measurement"
    result = state.copy()
    result[25] = (current + (REFERENCE_LENGTH_M-expected)*fraction)/TRAVEL_SCALE_M
    result[29] = min(3., 4.*result[25])
    return result, "normalized_physical_travel"


def alternate(schedule, sources, candidates):
    """Use both measured paths at an enrolled park without changing count or stage weights."""
    seen, swapped = Counter(), Counter()
    all_sources = sources + list(candidates.values())
    indices = {r["capture"]: i for i, r in enumerate(all_sources)}
    reference = {name: fit.transfer_start(fit.labels(entry["path"])) for name, entry in candidates.items()}
    shifted = []
    for u in schedule:
        first, local = u["indices"][0]
        original = sources[first]
        name = original["capture"]
        data = candidates.get(name)
        if not u["paired"] or not data:
            shifted.append(u)
            continue
        a = fit.TRANSFER.index(Action[u["actions"][0]])
        next_sample = u["indices"][1]
        if a >= 2 or tuple(next_sample) != (first, local+1):
            raise ValueError("Only the registered actual adjacent transfer can be replaced")
        seen[name, a] += 1
        if seen[name, a] % 2 == 0:
            shifted.append(u)
            continue
        swap, i = indices[data["capture"]], reference[name]+a
        shifted.append(u | dict(indices=[(swap, i), (swap, i+1), *u["indices"][2:]]))
        swapped[name] += 1
    fit.check_schedules(schedule, shifted)
    return all_sources, shifted, swapped


def freeze(earlier, routes, crossed, out):
    base = fit.verify(earlier)
    afile, bfile = routes / "verified_retreat_pairs.json", routes / "verified_runtime_reissue.json"
    pairs, proof = map(read, (afile, bfile))
    source = Path(base["source"])
    if proof["attempts"] != str(afile) or pairs["schema"] != "paired-original-short-retreat-capture-v149":
        raise ValueError("The short route must be physically observed through the verified native runtime")
    prior = read(earlier / "frozen_models.json")
    endpoints = read(crossed)
    require_hashes(pairs["inputs"] | proof["inputs"] | prior["inputs"] | endpoints["inputs"])
    sig = base["inputs"] | prior["inputs"] | fingerprints([afile, bfile, crossed, earlier / "plan.json",
                 earlier / "frozen_models.json", routes / "protocol.json", Path(__file__)])
    candidates = {}
    for row in pairs["rows"]:
        j = row["job"]
        if j["split"] != "train" or not row["trace"] or not row["trace"]["matched"]:
            continue
        short = Path(row["short_data"])
        direct = fingerprints([short])
        if any(pairs["inputs"].get(k) != v for k, v in direct.items()):
            raise ValueError("A new training example must be its originally verified short route")
        sig |= direct
        candidates[j["id"]] = dict(tree=j["tree"], path=str(short), origin="measured", capture=j["id"]+"__short")
    eligible = len({r["tree"] for r in candidates.values()}) >= 2
    frozen = read(earlier / "schedule.json")
    samples, schedule, swapped = alternate(frozen["measured"], base["rehearsal_examples"], candidates if eligible else {})
    if (eligible and not swapped) or {r["tree"] for r in samples} & {j["tree"] for j in base["test_jobs"]}:
        raise ValueError("Require distinct short training exposure with no teacher holdout trees")
    require_hashes(sig)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "schedule.json", dict(legacy=frozen["legacy"], measured=schedule))
    save(out / "plan.json", base | dict(inputs=sig | fingerprints([out / "schedule.json"]), stage=SCHEMA,
         rehearsal_examples=samples, short_source=str(routes), earlier=str(earlier), crossing=str(crossed),
         source=str(source), matched_replacements=swapped, eligible=eligible, matched_training_candidates=candidates,
         scope="Same original initialization, fixed optimization, and same targets and number of updates. "
               "For matched training parks only, alternate the original downward and physically checked short branch "
               "at their same transfer labels. Same early rehearsal in every arm. Test both branches by held-out tree."))
    save(out / "seal.json", dict(inputs=fingerprints([out / "plan.json"])))
    print(json.dumps(dict(matched_training_parks=len(candidates), eligible=eligible, swapped_update_pairs=swapped)), flush=True)


def bench(root, out, device):
    import torch
    from task_vla_policy import model_for, read_episode

    p = fit.verify(root)
    if p.get("stage") != SCHEMA or out.exists():
        raise ValueError("Use the registered paired comparison and a new output")
    previous, short, main = (Path(p[k]) for k in ("earlier", "short_source", "source"))
    old, fitted = (read(r / "frozen_models.json") for r in (previous, root))
    physical = read(short / "verified_retreat_pairs.json")
    crossing = read(Path(p["crossing"]))
    sig = p["inputs"] | old["inputs"] | fitted["inputs"] | physical["inputs"] | crossing["inputs"]
    roster = {r["job"]["id"]: r for r in physical["rows"] if r["job"]["split"] == "test"}
    evaluations = {}
    for name, directory in (("downward", main), ("short", short)):
        receipt = directory / "verified_custody.json"
        captured = read(receipt)
        sig |= captured["inputs"] | fingerprints([receipt])
        rows = [r for r in captured["cases"] if r["job"]["split"] == "test"]
        if [r["job"] for r in rows] != p["test_jobs"]:
            raise ValueError("All test slots must remain in the comparison")
        evaluations[name] = [(r, read_episode(Path(r["data"]), RESEARCH_SCHEMA, True) if r["data"] else None) for r in rows]
    native = read(Path(p["diagnosis"]))
    sig |= native["inputs"] | fingerprints([Path(p["diagnosis"])])
    native_frames = [r for r in native["rows"] if r["clear"]]
    require_hashes(sig)
    checkpoints = {name: read(Path(artifact))["adapter"] for name, artifact in old["models"].items()
                   if name.startswith("measured_")}
    checkpoints = {"frozen": p["init"], "normalized_travel": p["init"]} | checkpoints
    checkpoints |= {name.replace("measured_", "short_measured_", 1): read(Path(artifact))["adapter"]
                    for name, artifact in fitted["models"].items()}
    torch.set_num_threads(2)
    model = model_for(device, RESEARCH_SCHEMA)
    result, counts, diagnostics = {}, {}, {}
    with torch.no_grad():
        for arm, adapter in checkpoints.items():
            model.restore(Path(adapter))
            reports, summary = {}, {}
            analytic = arm == "normalized_travel"
            for branch, rows in evaluations.items():
                reports[branch] = []
                for row, data in rows:
                    response = []
                    reason = None
                    if data is not None:
                        for views, state, expected, text in zip(*data, strict=True):
                            if analytic and Action(int(expected)) == Action.MOVE_TO_TRAY:
                                travel = row["evidence"]["physical_step_m"][0]
                                route = SHORT if branch == "short" else (.05,.03)
                                state, reason = normalized(state, route, travel)
                            response.append(fit.score(model, views, state, text, Action(int(expected))))
                    clear = next((r for r in response if r["expected"] == "MOVE_TO_TRAY"), None)
                    stages = [r for r in response if Action[r["expected"]] in fit.TRANSFER]
                    reports[branch].append(dict(job=row["job"], status=row["status"], clear=clear, transfer=stages,
                                                full_on_input=bool(response) and all(r["passed"] for r in response),
                                                all_scores=response, normalized=reason))
                summaries = reports[branch]
                summary[branch] = dict(enrolled=len(summaries), observed=sum(r["clear"] is not None for r in summaries),
                     matched=sum(bool(roster[r["job"]["id"]]["trace"] and roster[r["job"]["id"]]["trace"]["matched"])
                                 for r in summaries),
                     clear_legal=sum(bool(r["clear"] and r["clear"]["passed"]) for r in summaries),
                     transfer_legal=sum(bool(r["transfer"]) and all(t["passed"] for t in r["transfer"]) for r in summaries),
                     full_on_input=sum(r["full_on_input"] for r in summaries))
            stress = []
            for row in native_frames:
                trace = row["clear"]
                with np.load(trace["path"], allow_pickle=False) as data:
                    views, state, text = data["views"], data["state"], data["instruction"].item()
                target = row["case"].split("_", 2)[-1]
                physical_trace = crossing["measured_motion"].get(target)
                reason = None
                if analytic and physical_trace:
                    state, reason = normalized(state, physical_trace["branch"], physical_trace["displacement_m"])
                stress.append(dict(case=row["case"], normalized=reason,
                                   **fit.score(model, views, state, text, Action.MOVE_TO_TRAY)))
            counts[arm], result[arm], diagnostics[arm] = summary, reports, stress
            print(json.dumps(dict(arm=arm, **summary, diagnostic_legal=sum(s["passed"] for s in stress))), flush=True)
    sig |= fingerprints([root / "frozen_models.json", root / "plan.json", short / "verified_retreat_pairs.json", Path(__file__)])
    require_hashes(sig)
    save(out, dict(schema=SCHEMA, inputs=sig, summary=counts, eligible_for_refit=p["eligible"],
                   teacher_same_input=result, native_diagnostic=diagnostics,
                   scope="No new live model action or route is issued. Teacher holdout and exposed native diagnostic remain "
                         "separate. Normalized history uses actual archived motion and a previously admissible route. "
                         "Any prospective online version needs a causal measured route endpoint obligation."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "fit", "evaluate"))
    for key in ("root", "earlier", "routes", "crossing", "output"):
        parser.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=key == "root")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    with sealed_hash_session():
        if args.mode == "freeze":
            freeze(args.earlier, args.routes, args.crossing, args.root)
        elif args.mode == "fit":
            plan = fit.verify(args.root)
            if plan.get("stage") != SCHEMA:
                raise ValueError("Use the preregistered matched branch schedule")
            if plan["eligible"]:
                with patch.object(fit, "MODES", ("measured_flow", "measured_contrast")):
                    fit.fit(args.root, args.device)
            else:
                receipt = args.root / "frozen_models.json"
                if receipt.exists():
                    raise FileExistsError(receipt)
                reason = "Fewer than two physically matched short-retreat training trees. No new optimizer updates."
                save(receipt, dict(models={}, inputs=fingerprints([args.root / "plan.json"]), skipped=reason))
                print(reason, flush=True)
        else:
            bench(args.root, args.output, args.device)
