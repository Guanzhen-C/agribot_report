"""Record native candidate preferences from real training-tree observations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import train_sampled_native_pinch as course
from .continuous_chunk import EXECUTE_STEPS, integrate
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .native_joint_policy_wire import check_certificate
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .wrist_conditioned_native_actor import SCHEMA as WRIST_SCHEMA, WristConditionedNativeVLA


SCHEMA = "physically-demonstrated-native-prefix-ranking-v1"
CANDIDATES = 8
SEED = 65528
CALIBRATION_TREES = frozenset((42, 232))


def cost(observed, original, proposed):
    offset = proposed[:, :3]-original[:, :3]
    attitude = (Rotation.from_quat(original[:, 3:7]).inv()*Rotation.from_quat(proposed[:, 3:7])).magnitude()
    aperture = np.abs(proposed[:, 7]-original[:, 7])
    desired = original[-1, :3]-observed[:3]
    square = float(desired@desired)
    progress = (max(0., .8-float((proposed[-1,:3]-observed[:3])@desired)/square) if square > .006**2 else 0.)
    weight = np.array((.15, .20, .27, .38))
    parts = np.array((weight@np.linalg.norm(offset, axis=1)/.024, weight@attitude/.24,
                      weight@aperture/.005, progress))
    return float(parts@np.array((.42, .26, .24, .08)))


def select(opened, closed, count):
    for tree in sorted(opened):
        for rows in (opened[tree], closed[tree]):
            ordered = sorted(rows, key=lambda x: (x["distance_mm"], x["time_ns"], x["index"]))
            for i in np.linspace(0, len(ordered)-1, min(count, len(ordered)), dtype=int):
                yield ordered[i]


@torch.inference_mode()
def derive(a, opened, closed, get):
    protocol = a.fit.parent/"protocol.json"
    signed = read(protocol)["inputs"]
    weights = read(a.fit)["results"][TCP_AND_JOINTS]
    fixed = [a.fit, protocol, a.urdf, a.data/"manifest.json", Path(__file__)]
    inputs = fingerprints(fixed)
    if (weights["wrist_readiness_context"] != WRIST_SCHEMA or
            weights["mounted_urdf_sha256"] != inputs[str(a.urdf)] or
            signed[str(fixed[3])] != inputs[str(fixed[3])]):
        raise ValueError("Ensure policy and teaching observations use the same original plant and tree splits")
    inputs |= signed | {weights["weights"]: weights["weights_sha256"]}
    require_hashes(inputs)
    layout = JointLayout.from_document(read(fixed[3])["layout"])
    model = WristConditionedNativeVLA(a.device, layout, a.urdf)
    model.restore(Path(weights["weights"]))
    model.policy.eval()
    generator = torch.Generator().manual_seed(SEED)
    raw_images, raw_states, native_actions, motion_goals, scores, rows = [], [], [], [], [], []
    rejected = []
    for i, lesson in enumerate(select(opened, closed, a.per_phase)):
        image, state, taught = get(lesson)
        teacher, joints, contracted = model.native.decode(state, taught)
        check_certificate(model.native, state, teacher, joints)
        if contracted:
            rejected.append(dict(site=lesson["site"], time_ns=lesson["time_ns"], reason="teacher contraction"))
            continue
        plans = model.predict_native(np.repeat(image[None], CANDIDATES, axis=0), np.repeat(state[None], CANDIDATES, axis=0),
                                     [PROMPT]*CANDIDATES, generator=generator)
        target = integrate(state[:8], teacher)[:EXECUTE_STEPS]
        bank, native, ranks = [], [], []
        for actions, joints, _ in plans:
            check_certificate(model.native, state, actions, joints)
            prefix = integrate(state[:8], actions)[:EXECUTE_STEPS]
            bank.append(actions[:EXECUTE_STEPS])
            native.append(joints[:EXECUTE_STEPS])
            ranks.append(cost(state[:8], target, prefix))
        raw_images.append(image)
        raw_states.append(state)
        native_actions.append(bank)
        motion_goals.append(native)
        scores.append(ranks)
        rows.append({k: lesson[k] for k in ("site", "tree", "source", "index", "time_ns", "kind")} |
                    dict(split="calibration" if lesson["tree"] in CALIBRATION_TREES else "train",
                         cost_span=float(np.ptp(ranks))))
        if i == 0 or (i+1) % 8 == 0:
            print(json.dumps(dict(frames=i+1, tree=lesson["tree"], candidate_cost_span=float(np.ptp(ranks)))), flush=True)
    return dict(images=np.stack(raw_images), state=np.stack(raw_states), tcp_actions=np.stack(native_actions),
                joint_goals=np.stack(motion_goals), cost=np.asarray(scores, dtype=np.float32)), rows, inputs, rejected


def run(a):
    opened, closed, pinned, get = course.bank(a)
    if len(set(opened) & CALIBRATION_TREES) != 2 or len(set(opened) - CALIBRATION_TREES) < 5:
        raise ValueError("The candidate ranker requires tree-disjoint calibration within the training orchard")
    arrays, rows, inputs, rejected = derive(a, opened, closed, get)
    kept = {(r["tree"], r["kind"]) for r in rows}
    for kind in course.pinch.GROUPS:
        trees = {tree for tree, phase in kept if phase == kind}
        if trees & CALIBRATION_TREES != CALIBRATION_TREES or len(trees-CALIBRATION_TREES) < 5:
            raise ValueError("Both approach and closure must retain complete training and calibration coverage")
    if any(inputs[k] != pinned[k] for k in inputs.keys() & pinned.keys()):
        raise ValueError("The policy and preference supervision disagree about signed inputs")
    inputs |= pinned
    require_hashes(inputs)
    a.output.mkdir(parents=True, exist_ok=False)
    output = a.output/"native_rank_samples.npz"
    np.savez_compressed(output, **arrays)
    counts = dict(Counter(r["split"] for r in rows))
    useful = sum(r["cost_span"] > .10 for r in rows)
    save(a.output/"dataset.json", dict(schema=SCHEMA, inputs=inputs | fingerprints([output]),
         arrays=str(output), rows=rows, split_frames=counts, useful_preference_frames=useful, excluded=rejected,
         scope="Only physically witnessed training action prefixes give labels. No held target coordinates, "
               "inference annotations, collision decisions or new arm commands."))
    print(json.dumps(dict(frames=len(rows), candidates=len(rows)*CANDIDATES, split=counts,
                          useful_preference_frames=useful)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("axis", "data", "labels", "urdf", "fit", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--visited", type=lambda s: Path(s).resolve(), action="append", required=True)
    p.add_argument("--per-phase", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if not 1 <= a.per_phase <= 10:
        p.error("Use a bounded set of original recorded frames per phase and tree")
    torch.set_num_threads(2)
    run(a)
