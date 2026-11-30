"""Compare frozen results by tree and replay the exposed V98 pregrasp failure safely."""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA, STATE_DIM, VIEW_SHAPE, visual_feedback
from vla_wire import connect_vla, views
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_temporal_handoff import AdvanceConsensus, sample_file
from .orchard_pregrasp_scores import native_output
from .orchard_sparse_depth_fit import MIN_MARGIN, depth_variant


def paired_effect(first, second, metric):
    """Bootstrap paired tree means, not images or scenarios within a tree."""
    groups = defaultdict(list)
    if not first or len(first) != len(second):
        raise ValueError("Both models must predict every observation pair")
    for a, b in zip(first, second, strict=True):
        if any(a[k] != b[k] for k in ("tree", "site", "context", "paths", "action")):
            raise ValueError("Predictions use different measured tree contexts")
        groups[a["tree"]].append(int(b["measured"]["result"][metric])-int(a["measured"]["result"][metric]))
    delta = np.asarray([np.mean(groups[t]) for t in sorted(groups)])
    rng = np.random.default_rng(6599)
    resampled = rng.choice(delta, (12000, len(delta))).mean(axis=1)
    return dict(tree_weighted_delta=float(np.mean(delta)), interval=np.quantile(resampled, [.025,.975]).tolist(),
                positive_trees=int(sum(delta > 0)), zero_trees=int(sum(delta == 0)), negative_trees=int(sum(delta < 0)))


def repair(x, s, raw):
    """Change only encoded depth and the two corresponding current-frame statistics."""
    with np.load(raw, allow_pickle=False) as f:
        data = {k: f[k] for k in ("wrist_rgb", "wrist_depth_m")}
    encoded = x.copy()
    encoded[1] = views(data["wrist_rgb"], data["wrist_depth_m"], require_stem=False)[1]
    native, stats = visual_feedback(encoded, np.zeros(STATE_DIM, np.float32))
    stats[-2] *= 2.5
    if not np.array_equal(native, x) or not np.array_equal(stats[-2:], s[26:28]):
        raise ValueError("Raw depth and packed input do not reproduce the original frame")
    encoded[1] = views(data["wrist_rgb"], depth_variant(data)["wrist_depth_m"], require_stem=False)[1]
    encoded, stats = visual_feedback(encoded, np.zeros(STATE_DIM, np.float32))
    s = s.copy()
    s[26:28] = stats[-2:]*np.array([2.5, 1.], np.float32)
    return encoded, s


def footage(source, audit, case):
    trial = source/case["id"]/"trial"
    path, protocol = trial/"harvest.json", trial.parent/"protocol.json"
    log, p = read(path), read(protocol)
    history = log["events"]
    original = [e for e in history if e["event"] == "pregrasp_advance_consensus"]
    if not original:
        e, = (e for e in history if e["event"] == "task_policy_step" and e["guard_state"] == "pregrasp")
        original = [e | dict(raw_action=e["action"], raw_frame=str(trial/"whole_task"/"raw"/Path(e["model_input"]).name))]
    if (p["case"] != case or any(e["step"] != original[0]["step"] for e in original) or
            read(trial/"mission.json")["physical_can"] or not 1 <= len(original) <= 3):
        raise ValueError("Use the audited private development trace alone")
    signed = fingerprints([path, protocol, trial/"mission.json"])
    rows = []
    for r in original:
        encoded, raw = trial/r["model_input"], Path(r["raw_frame"])
        expected = {str(f): audit["inputs"].get(str(f)) for f in (encoded, raw)}
        # The audited model inputs and raw observations are captured on the same simulator clock.
        signed |= fingerprints([encoded, raw])
        if any(sig is not None and sig != signed[f] for f, sig in expected.items()):
            raise ValueError("A replayed observation differs from its development audit")
        sample = sample_file(raw)
        if r.get("stamps", list(sample[0])) != list(sample[0]):
            raise ValueError("A replayed score belongs to a different camera exposure")
        with np.load(encoded, allow_pickle=False) as f:
            x, s, text = f["views"], f["state"], f["instruction"].item()
        if x.shape != VIEW_SHAPE or x.dtype != np.uint8 or s.shape != (30,) or not np.isfinite(s).all():
            raise ValueError("The saved observation is not in the original VLA wire format")
        rows.append((r, encoded, raw, sample, (x,s,text)))
    return rows, signed


def audit(root, source):
    comparison, fit, plan = [root/k for k in ("comparison.json", "fit.json", "plan.json")]
    c, f, p = map(read, (comparison, fit, plan))
    roster, proof = source/"roster.json", source/"verified.json"
    r, a = read(roster), read(proof)
    signed = c["inputs"] | a["inputs"] | fingerprints([Path(__file__), comparison, fit, plan, roster, proof])
    require_hashes(signed)
    trees = {item["tree"] for item in p["rows"]}
    if trees & {case["tree"] for case in r["cases"]} or r.get("development") != "whole-task-after-measured-development-stop-v98":
        raise ValueError("The exposed development challenge must remain out of the fit and comparison trees")
    sources = {}
    for case in r["cases"]:
        row, = [row for row in a["rows"] if row["id"] == case["id"]]
        inputs, digest = footage(source, a, case)
        sources[case["id"]] = (inputs, row)
        signed |= digest
    methods = {"frozen": p["init"], "spatial_repair": p["init"]} | {
        k: read(Path(v))["model"] for k,v in f["methods"].items()}
    scores = {}
    for method, checkpoint in methods.items():
        with connect_vla(Path(checkpoint), root/f"development_{method}.log", whole_task=True) as model:
            if (model.metadata["view_schema"] != RESEARCH_SCHEMA or model.metadata["min_margin"] != MIN_MARGIN or
                    model.metadata["adapter_sha256"] != signed[checkpoint]):
                raise ValueError("The replay client must use the signed native schema, adapter and margin")
            scores[method] = results = {}
            for key, (rows, row) in sources.items():
                decision = AdvanceConsensus(MIN_MARGIN)
                entries = []
                for old, packed, raw, sample, (x,s,text) in rows:
                    if method == "spatial_repair":
                        x,s = repair(x,s,raw)
                    reply = model.request(dict(views=base64.b64encode(x.tobytes()).decode("ascii"),
                                               state=s.tolist(), instruction=text))
                    vector = np.asarray(reply["scores"], dtype=np.float32)
                    if method == "frozen" and (not np.allclose(vector, old["scores"], atol=1e-5, rtol=0)):
                        raise ValueError("Exact original native pregrasp inference failed to reproduce")
                    vote = native_output(vector, MIN_MARGIN)
                    voted = decision.add(sample, vote["action"], vote|dict(model_input=str(packed)))
                    margin = float(vector[int(Action.ADVANCE)]-np.max(np.delete(vector,int(Action.ADVANCE))))
                    entries.append(dict(packed=str(packed), raw=str(raw), signed_advance_margin=margin,
                                        confirmed=voted, **vote))
                results[key] = dict(nominal_branch=row["full"], original_error=row["error"],
                                    exposures=entries, supported_two_forwards=any(row["confirmed"] for row in entries))
    grouped = {}
    for original, intervention in (("frozen", "matched_flow"), ("frozen", "paired_flow"), ("matched_flow", "paired_flow")):
        grouped[f"{intervention}_minus_{original}"] = {metric: paired_effect(
            c["rows"][original]["test"], c["rows"][intervention]["test"], metric) for metric in ("correct_pair", "false_advance")}
    save(root/"development_replay.json", dict(inputs=signed, baseline_source=str(source), modes=scores, tree_effects=grouped,
         scope="Replay of original exposed V98 frames, never a live input; a missing second observation is not a pass. "
         "Paired tree bootstrap is descriptive for the 13 offline test trees only."))
    print(json.dumps(dict(tree_effects=grouped, support={k: {j: v["supported_two_forwards"] for j,v in m.items()}
                                                     for k,m in scores.items()})), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "source"):
        parser.add_argument("--"+option, required=True, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    audit(args.root, args.source)
