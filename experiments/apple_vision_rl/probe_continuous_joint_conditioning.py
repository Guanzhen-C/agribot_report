"""Offline only: measure how strongly the fitted actor uses the added state channels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS, live_state


def deltas(ref, variant):
    difference = variant[:, :EXECUTE_STEPS] - ref[:, :EXECUTE_STEPS]
    return np.column_stack((1000. * np.linalg.norm(difference[:, :, :3].sum(axis=1), axis=-1),
                            1000. * np.linalg.norm(difference[:, :, 3:6], axis=-1).mean(axis=1),
                            1000. * np.abs(difference[:, :, 6]).mean(axis=1)))


def probe(fit, cases):
    entry = json.loads(fit.read_text())["results"][TCP_AND_JOINTS]
    checkpoint = Path(entry["weights"])
    if sha256(checkpoint) != entry["weights_sha256"]:
        raise ValueError("Offline probe did not receive the tested checkpoint")
    layout = JointLayout.from_document(entry["input_contract"]["layout"])
    policy = JointStateSmolVLA("cuda", layout, TCP_AND_JOINTS)
    policy.restore(checkpoint)
    midpoint = (np.asarray(layout.lower) + np.asarray(layout.upper)) / 2.
    rows = []
    for case in cases:
        inputs = sorted(case.glob("chunk_????.npz"))
        if len(inputs) < 8:
            raise ValueError(f"Need eight actual observed decisions in {case}")
        frames = [inputs[i] for i in np.linspace(0, len(inputs) - 1, 8, dtype=int)]
        for batch in (frames[:4], frames[4:]):
            images, states, prompts = [], [], []
            for path in batch:
                with np.load(path, allow_pickle=False) as frame:
                    images.append(frame["observations"])
                    prompts.append(str(frame["instruction"].item()))
                    states.append(live_state(int(frame["sampled_ns"]), int(frame["joint_ns"]),
                                             frame["camera_ns"].tolist(), frame["measured"], frame["joints"]))
            images, states = np.stack(images), np.stack(states)
            masked = states.copy()
            masked[:, 8:] = midpoint  # Exactly zero after normalization; not sent to Gazebo.

            def predict(state, seed):
                return policy.predict(images, state, prompts, generator=torch.Generator().manual_seed(seed))

            actual = predict(states, 2026)
            joint_change = deltas(actual, predict(masked, 2026))
            noise_change = deltas(actual, predict(states, 2027))
            for path, joint, noise in zip(batch, joint_change, noise_change, strict=True):
                rows.append(dict(frame=str(path), frame_sha256=sha256(path), joint_mask=joint.tolist(), noise=noise.tolist()))
    names = ("prefix_endpoint_mm", "mean_axis_angle_step_mrad", "mean_jaw_step_mm")
    medians = {k: dict(zip(names, np.median([r[k] for r in rows], axis=0).tolist(), strict=True))
               for k in ("joint_mask", "noise")}
    return dict(scope="Offline sensitivity at fixed recorded observations; mask may be physically inconsistent. No commands.",
                weights_sha256=entry["weights_sha256"], columns=names, rows=rows, median=medians)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--case", type=Path, nargs="+", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    report = probe(a.fit, a.case)
    with a.output.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report["median"], allow_nan=False))
