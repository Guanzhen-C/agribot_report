"""Train the same continuous flow head with new audited near-stem examples, then score one blind tree."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .continuous_chunk import HORIZON, PERIOD_NS
from .continuous_dataset import audit_recording, read_windows, sha256


def read(path):
    return json.loads(path.read_text())


def verify(pins):
    if any(sha256(Path(p)) != value for p, value in pins.items()):
        raise ValueError("A frozen input has changed")


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def task_events(path):
    return [(round(r["sim_time"]*1.e9), r["action"]) for r in read(path)["events"]
            if r["event"] == "task_policy_step"]


def pre_detach_windows(windows, events, horizon):
    time = {action: stamp for stamp, action in events}
    if not time["ADVANCE"] < time["CLOSE"] < time["DETACH"]:
        raise ValueError("The recorded approach, closure and detach events are out of order")
    return [w for w in windows if time["ADVANCE"] <= w.stamp_ns
            and w.stamp_ns + horizon * PERIOD_NS < time["DETACH"]]


def prepare(args):
    settings, base, result, blind = map(read, (args.manifest, args.baseline, args.replay, args.holdout))
    base_trees = {r["site"]: r["tree"] for r in base["datasets"]["train"]}
    used = {r["tree"] for examples in base["datasets"].values() for r in examples}
    if (base["horizon"] != HORIZON or blind["tree"] in used or result.get("dense_status") != "verified"
            or result.get("status") != "complete_route"):
        raise ValueError("Need a complete audited slow run and a previously unexposed test tree")
    proof, pins, new = Path(result["snapshot"]), {}, {}
    if proof != args.replay.parent/"verified_snapshot.json":
        raise ValueError("The outcome does not own its reported proof")
    verify(blind["inputs"])
    proof_data = read(proof)
    verify(proof_data["inputs"])
    for site, record in sorted(result["dense"].items()):
        if site not in base_trees:
            continue  # Never fold a previous validation orchard tree into training.
        folder = Path(record["folder"])
        audited_site, reviewed = audit_recording(folder, proof)
        events = next(f for f in reviewed if f.name == "harvest.json")
        if site != audited_site:
            raise ValueError("The slow recording differs from the deposited original fruit")
        windows, _ = read_windows(folder, HORIZON)
        times = task_events(events)
        keep = pre_detach_windows(windows, times, HORIZON)
        cutoff = dict((name, t) for t, name in times)["CLOSE"]
        if not keep:
            continue
        instruction, = [r["instruction"] for r in settings["train"] if Path(r["episode"]).name == site]
        settings["train"].append(dict(episode=str(folder), proof=str(proof), instruction=instruction, vision_reviewed=True))
        pins |= record["evidence"] | {str(p):sha256(p) for p in reviewed}
        new[str(folder)] = dict(site=site, anchors_ns=[w.stamp_ns for w in keep],
                                close=sum(w.stamp_ns >= cutoff for w in keep))
    if not new or not any(row["close"] for row in new.values()):
        raise ValueError("No fully observed slow closure chunk before the simulated fixture transfer")
    settings["prospective_test_trees"] = sorted({*base["prospective_test_trees"], blind["tree"]})
    pins |= {str(p):sha256(p) for p in (Path(__file__), args.manifest, args.baseline, args.replay, args.holdout)}
    verify(pins)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.output/"manifest.json"
    write(manifest, settings)
    protocol = dict(inputs=pins | {str(manifest):sha256(manifest)}, added=new, blind_tree=blind["tree"],
                    fixed_steps=base["train_steps"], scope="Nowhere after expert fixture detachment is added to training.")
    write(args.output/"preregistered.json", protocol)
    print(json.dumps(dict(added={row["site"]:dict(windows=len(row["anchors_ns"]), close=row["close"])
                                 for row in new.values()}, blind_tree=blind["tree"])), flush=True)
    return manifest, protocol


def fit(args, manifest, protocol):
    import torch

    from . import train_continuous_prefix_pair as matched

    original = matched.split

    def prune(path, horizon):
        data, pins = original(path, horizon)
        for row in data["train"]:
            added = protocol["added"].get(str(row["folder"]))
            if added is not None:
                kept = set(added["anchors_ns"])
                row["windows"] = [w for w in row["windows"] if w.stamp_ns in kept]
                if len(row["windows"]) != len(kept):
                    raise ValueError("The signed new action windows are unavailable")
                row["stats"]["filtered_pre_detach"] = len(kept)
        return data, pins | protocol["inputs"]

    torch.set_num_threads(2)
    with patch.object(matched, "METHODS", ("native_flow",)), patch.object(matched, "split", prune):
        matched.fit(SimpleNamespace(manifest=manifest, output=args.output/"fit", steps=protocol["fixed_steps"],
                                    batch_size=2, learning_rate=1.e-4, device=args.device))


def blind_score(args):
    import torch

    from .continuous_smolvla import ContinuousSmolVLA
    from .score_continuous_prefix_pair import collection_summary, infer_cases, paired_coverage

    torch.set_num_threads(2)
    frozen = read(args.holdout)
    folder, proof = Path(frozen["recording"]), Path(frozen["proof"])
    audit_recording(folder, proof)
    windows, stats = read_windows(folder, HORIZON)
    if stats != frozen["stats"]:
        raise ValueError("The prospective motion cohort changed")
    events = task_events(Path(read(folder/"recording.json")["source"])/"episodes"/frozen["site"]/"harvest.json")
    new_fit = args.output/"fit/comparison.json"
    saved = [read(p) for p in (args.baseline, new_fit)]
    peers = ("baseline", "retimed_data")
    results, raw = {}, []
    pins = frozen["inputs"] | {str(p):sha256(p) for p in (args.holdout, new_fit, args.baseline, Path(__file__))}
    model = ContinuousSmolVLA(args.device, HORIZON)
    instruction = "Pick a reachable apple by its stem, put it in the tray, and stow the arm."
    for name, run in zip(peers, saved, strict=True):
        if frozen["tree"] in {r["tree"] for g in run["datasets"].values() for r in g}:
            raise ValueError("A candidate was trained on the independent orchard tree")
        item = run["results"]["native_flow"]
        path = Path(item["weights"])
        if sha256(path) != item["weights_sha256"]:
            raise ValueError("The checkpoint has changed")
        pins[str(path)] = item["weights_sha256"]
        model.restore(path)
        predictions = infer_cases(model, windows, events, instruction, 4)
        raw.append(predictions)
        results[name] = collection_summary(predictions)
    verify(pins)
    outcome = dict(inputs=pins, tree=frozen["tree"], site=frozen["site"], paired=paired_coverage(*raw),
                   summary=results, records=dict(zip(peers, raw, strict=True)),
                   scope="Prospective offline comparisons on the same original station. No closed-loop success claim.")
    write(args.output/"blind_score.json", outcome)
    print(json.dumps({k:v for k,v in outcome.items() if k in ("site", "tree", "paired", "summary")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "baseline", "replay", "holdout", "output"):
        parser.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    source, signed = prepare(args)
    fit(args, source, signed)
    blind_score(args)
