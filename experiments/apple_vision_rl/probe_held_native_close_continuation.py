"""Compare executable jaw prefixes on archived held observation packets."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from . import export_native_close_continuation as close
from .continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS, index_frames, recorded_state
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_native_close_order import read_lines
from .paper.joint_stations import read, save
from .wrist_conditioned_native_actor import SCHEMA, WristConditionedNativeVLA


def examples(a):
    manifest, prior = read(a.training), read(a.held)
    archived_manifest, = [Path(s) for s in prior["inputs"] if s.endswith("/manifest.json")]
    pins = prior["inputs"] | fingerprints([a.training, a.held, a.urdf, Path(__file__)])
    if prior["schema"] != "held-measured-panorama-approach-only-v1":
        raise ValueError("Use the original reserved-tree four-camera benchmark")
    require_hashes(pins)
    original_split = read(archived_manifest)
    if original_split["layout"] != manifest["layout"]:
        raise ValueError("Do not compare gripper states with a different joint layout")
    mentioned = {r["tree"] for bank in (manifest, original_split) for r in bank["rows"] if r["split"] == "train"}
    data, enrolled = [], set()
    for path in sorted(Path(s) for s in prior["inputs"] if s.endswith("arm_clock_grip_probe.json")):
        trial = path.parent
        config = trial.parents[1]/"protocol.json"
        cfg = read(config)
        case, = [r for r in cfg["tasks"] if r["key"] == trial.name]
        tree, site = case["tree"], case["site"]
        if (tree in mentioned or tree in enrolled or tree not in prior["trees"] or
                cfg["purpose"] != "held_original_evaluation_only" or str(config) not in pins):
            raise ValueError("A held continuation frame cannot come from a training or duplicate tree")
        receipt = read(path)
        require_hashes(receipt["inputs"])
        physical = trial/"stem_trace.jsonl"
        raw = trial/"continuous"/site
        servo, stereo = raw/"samples.jsonl", raw/"side_lenses.jsonl"
        if not receipt["confirmed_hold"] or any(str(p) not in pins for p in (physical, servo, stereo)):
            raise ValueError("Missing the previously pinned held-tree grip and camera receipt")
        witnesses = [e for e in read_lines(physical) if e["event"] == "established_grip"]
        grip, = [round(e["sim_s"]*1.e9) for e in witnesses if not e["stem_broken"]]
        sources, sides = map(index_frames, (servo, stereo))
        for window in close.read_windows(raw, HORIZON)[0]:
            t = window.stamp_ns
            if not grip-1_200_000_000 <= t < grip-20_000_000 or t not in sides:
                continue
            label = close.continuation(window.measured[7], np.asarray([
                sources[t+(i+1)*PERIOD_NS]["command_joints"] for i in range(HORIZON)]))
            if label is None:
                continue
            frames = close.joined(sources[t], sides[t], t)
            if frames is None:
                continue
            wrist, center = window.tracks
            camera = dict(center=center, left=raw/frames["left"], right=raw/frames["right"])
            image = np.stack([close.packed_rgb(wrist), close.optics.project({
                k: close.packed_rgb(p) for k,p in camera.items()})])
            pins |= fingerprints([wrist, *camera.values()])
            data.append((dict(tree=tree, site=site, time_ns=t), image, recorded_state(window), window.actions[:, 6]))
        enrolled.add(tree)
    coverage = Counter(r[0]["tree"] for r in data)
    if len(coverage) < 3 or sum(coverage.values()) < 6:
        raise ValueError(f"Not enough independent held half-closures: {coverage}")
    require_hashes(pins)
    return data, pins


@torch.inference_mode()
def compare(model, records):
    outputs = []
    for row, image, state, expect in records:
        # Four repeated observations vary only in the initial flow-sampling noise.
        x = np.repeat(image[None], 4, axis=0)
        s = np.repeat(state[None], 4, axis=0)
        packet = model.batch(x, s, [PROMPT]*len(x))
        cfg = model.policy.config
        rng = torch.Generator().manual_seed(61348 + int(row["tree"])*17 + row["time_ns"]//PERIOD_NS)
        noise = torch.randn((len(x), cfg.chunk_size, cfg.max_action_dim), generator=rng).to(model.actor.device)
        with model.condition(x), model.actor.autocast():
            predicted = model.policy.predict_action_chunk(packet, noise=noise).float().cpu().numpy()
        for i, proposal in enumerate(predicted):
            tx, _, _ = model.native.decode(state, proposal)
            widths = tx[:EXECUTE_STEPS, 6]
            observed = expect[:EXECUTE_STEPS]
            outputs.append(row | dict(draw=i, first_four_mm=(1000.*widths).tolist(),
                                      recorded_first_four_mm=(1000.*observed).tolist(),
                                      four_step_mae_mm=float((1000.*abs(widths-observed)).mean()),
                                      final_gap_mm=float(1000.*widths[-1]),
                                      last_setpoint_too_open_mm=float(1000.*max(0., widths[-1]-observed[-1]))))
    return outputs


def run(a):
    data, pins = examples(a)
    coverage = Counter(r[0]["tree"] for r in data)
    print(json.dumps(dict(held_archival_frames=dict(coverage))), flush=True)
    if a.preflight:
        return
    if len(a.fit) != 2 or a.output is None:
        raise ValueError("Compare two frozen checkpoints on precisely the same held inputs")
    model = WristConditionedNativeVLA(a.device, JointLayout.from_document(read(a.training)["layout"]), a.urdf)
    versions = {}
    for path in a.fit:
        entry = read(path)["results"][TCP_AND_JOINTS]
        recipe = read(path.parent/"protocol.json")
        if (entry["wrist_readiness_context"] != SCHEMA or entry["mounted_urdf_sha256"] != pins[str(a.urdf)] or
                recipe["inputs"].get(str(a.training)) != pins[str(a.training)] or path.parent.name in versions):
            raise ValueError("Unchanged native arm, camera inputs and training partition are required")
        pins |= fingerprints([path, path.parent/"protocol.json"]) | {
            entry["weights"]: entry["weights_sha256"]} | recipe["inputs"]
        require_hashes(pins)
        model.restore(Path(entry["weights"]))
        model.policy.eval()
        rows = compare(model, data)
        errors = {key: float(np.mean([np.mean([r[key] for r in rows if r["tree"] == tree]) for tree in coverage]))
                  for key in ("four_step_mae_mm", "final_gap_mm", "last_setpoint_too_open_mm")}
        versions[path.parent.name] = dict(summary=errors, trials=rows)
        print(json.dumps({path.parent.name: errors}), flush=True)
    require_hashes(pins)
    save(a.output, dict(models=versions, inputs=pins, trees=dict(coverage),
        scope="Diagnostic camera/arm packets from previously held trees. No simulated motion, contact claims, or deployment."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("held", "training", "urdf", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=key!="output")
    p.add_argument("--fit", type=lambda s: Path(s).resolve(), action="append", default=[])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--preflight", action="store_true")
    torch.set_num_threads(2)
    run(p.parse_args())
