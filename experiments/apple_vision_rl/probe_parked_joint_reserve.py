"""Re-evaluate native proposals on frozen park recordings without arm actuation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import orchard_overview_panorama as optics
from .continuous_chunk import EXECUTE_STEPS, MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import SCHEMA as NATIVE_SCHEMA
from .native_joint_policy_wire import check_certificate
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .paper.limit_guarded_native_vla import RECOVER_RAD, RESERVE_RAD, clearance, reserves
from .wrist_conditioned_native_actor import SCHEMA as WRIST_SCHEMA, WristConditionedNativeVLA


SEEDS = tuple(range(53512, 53520))


def load_packets(folder, site, axis, batches, layout):
    protocol, summary = folder/"protocol.json", folder/"joint_state_trial.json"
    recorded, terminal = read(protocol), read(summary)
    if (recorded["site"] != site or terminal["site"] != site or
            terminal["closed_loop_complete"] or not terminal["no_certified_batch"] or
            terminal["decision_batches"] - 1 != batches[-1] or
            recorded["native_joint_reserve"]["reserve_rad"] != RESERVE_RAD or
            recorded["wrist_readiness_context"] != WRIST_SCHEMA):
        raise ValueError("Require a terminal held park recording with the original joint guard")
    pins = fingerprints([protocol, summary])
    frames, states, starts = [], [], []
    for batch in batches:
        chunk = folder/f"chunk_{batch:04d}.npz"
        decision = folder/f"chunk_{batch:04d}_candidates.json"
        with np.load(chunk, allow_pickle=False) as previous:
            stamp = int(previous["sampled_ns"])
            raw = folder/"panorama_sources"/f"{stamp}.npz"
            with np.load(raw, allow_pickle=False) as source:
                times = source["stamps_ns"]
                images = np.stack((source["wrist"], optics.project({k: source[k] for k in optics.CAMERA_YAW})))
            if (len(times) != 4 or not np.array_equal(images, previous["observations"]) or
                    any(not 0 <= stamp - int(t) <= MAX_CAMERA_AGE_NS for t in times) or
                    int(max(times)-min(times)) > MAX_STEREO_SKEW_NS or
                    not 0 <= stamp - int(previous["joint_ns"]) <= MAX_JOINT_AGE_NS or
                    previous["camera_ns"].tolist() != [int(times[0]), int(min(times[1:]))]):
                raise ValueError(f"Park batch {batch} does not reproduce its four original RGB sources")
            state = np.r_[previous["measured"], previous["joints"][:6]]
        room = min(state[8+axis] - layout.lower[axis], layout.upper[axis] - state[8+axis])
        evidence = read(decision)
        starts_logged = [row["start_rad"][axis] for row in evidence["kinematic"] if "start_rad" in row]
        if (not RESERVE_RAD <= room <= .15 or not starts_logged or
                not np.allclose(starts_logged, room, atol=1.e-7, rtol=0)):
            raise ValueError(f"Park batch {batch} does not match the recorded near-limit arm")
        if batch == batches[-1] and (evidence["selected"] is not None or axis+1 not in evidence["reserve_axes"] or
                any(row["collision_queried"] for row in evidence["collision"])):
            raise ValueError("The final frozen batch must show a refusal at the original reserve gate")
        frames.append(images)
        states.append(state)
        starts.append(float(room))
        pins |= fingerprints([chunk, raw, decision])
    return np.stack(frames), np.stack(states), starts, pins


@torch.inference_mode()
def probe(actor, axis, images, states):
    bounds = np.asarray((actor.native.arm.lower, actor.native.arm.upper))
    rows = []
    for seed in SEEDS:
        predicted = actor.predict_native(images, states, [PROMPT]*len(states),
                                         generator=torch.Generator().manual_seed(seed))
        for i, ((action, path, _contracted), q) in enumerate(zip(predicted, states, strict=True)):
            joints = check_certificate(actor.native, q, action, path)[:EXECUTE_STEPS]
            samples = np.vstack([q[8:14], joints[:, :6]])
            start, _least, _end, allowed = reserves(SimpleNamespace(samples=samples), bounds)
            margin = clearance(samples, bounds)[1:, axis]
            rows.append(dict(observation=i, seed=seed, reserve_rad=margin.tolist(),
                             first_safe=bool(margin[0] >= RESERVE_RAD),
                             all_four_safe=bool(margin.min() >= RESERVE_RAD),
                             all_axes_admitted=allowed,
                             fourth_step_recovers=bool(margin[-1] >= start[axis]+RECOVER_RAD)))
    return rows


def run(a):
    manifest = read(a.training)
    rows = manifest["rows"]
    trees = {r["tree"] for r in rows if r["site"] == a.site and r["split"] != "train"}
    if not trees or trees.intersection(r["tree"] for r in rows if r["split"] == "train"):
        raise ValueError("The measured park tree must be held out from training")
    layout = JointLayout.from_document(manifest["layout"])
    x, s, start, pins = load_packets(a.park, a.site, a.axis-1, a.batch, layout)
    frozen = fingerprints([a.training, a.urdf, Path(__file__)])
    pins |= frozen
    models = {}
    for mode, fit in (("before", a.before), ("after", a.after)):
        params = read(fit)["results"][TCP_AND_JOINTS]
        protocol = fit.parent/"protocol.json"
        source = read(protocol)["inputs"]
        if (params["mounted_urdf_sha256"] != frozen[str(a.urdf)] or params["image_only_context"] != NATIVE_SCHEMA or
                params["wrist_readiness_context"] != WRIST_SCHEMA or source.get(str(a.training)) != frozen[str(a.training)] or
                any(pins[k] != source[k] for k in pins.keys() & source.keys())):
            raise ValueError("Checkpoints must share the mounted arm, RGB contract and split")
        pins |= source | fingerprints([fit, protocol]) | {params["weights"]: params["weights_sha256"]}
        models[mode] = Path(params["weights"])
    require_hashes(pins)
    actor = WristConditionedNativeVLA("cpu", layout, a.urdf)
    results = {}
    for mode, weights in models.items():
        actor.restore(weights)
        actor.policy.eval()
        metrics = probe(actor, a.axis-1, x, s)
        counts = {k: sum(r[k] for r in metrics) for k in
                  ("first_safe", "all_four_safe", "all_axes_admitted", "fourth_step_recovers")}
        results[mode] = dict(counts=counts, rows=metrics)
    require_hashes(pins)
    save(a.output, dict(inputs=pins, site=a.site, held_trees=sorted(trees), joint=a.axis, decision_batches=a.batch,
                        start_reserve_rad=start, seeds=SEEDS, results=results,
                        scope="Native model knot margins only; no retiming, collision, actuation or harvest proof."))
    print(json.dumps({mode: r["counts"] for mode, r in results.items()}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("park", "training", "urdf", "before", "after", "output"):
        p.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--axis", type=int, choices=range(1, 7), required=True)
    p.add_argument("--batch", type=int, nargs="+", required=True)
    torch.set_num_threads(2)
    a = p.parse_args()
    if len(a.batch) < 4 or sorted(set(a.batch)) != a.batch:
        p.error("Select at least four distinct archived batches in order")
    run(a)
