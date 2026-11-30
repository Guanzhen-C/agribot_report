"""Test language subtask conditioning on recorded orchard observations without driving a robot."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, integrate
from ..continuous_dataset import sha256
from ..continuous_joint_observation import JointLayout, live_state


PROMPTS = {
    "drive": "Move the base to view the apple. Keep the arm and gripper still.",
    "align": "Align the open gripper with the apple stem. Do not close.",
    "pinch": "Hold the arm still and close the gripper around the apple stem.",
    "deposit": "Put the held apple in the tray and open the gripper.",
}


def observation(path):
    with np.load(path, allow_pickle=False) as row:
        packet = live_state(int(row["sampled_ns"]), int(row["joint_ns"]), row["camera_ns"].tolist(),
                            row["measured"], row["joints"])
        return row["observations"], packet, str(row["instruction"].item())


def run(a):
    import torch
    from ..grounded_native_joint_actor import SCHEMA as GROUNDED_SCHEMA
    from ..native_joint_policy_wire import check_certificate
    from ..orchard_overview_panorama import document
    from ..wrist_conditioned_native_actor import SCHEMA as WRIST_SCHEMA, WristConditionedNativeVLA

    item = json.loads(a.fit.read_text())["results"]["tcp_and_measured_joints"]
    weights = Path(item["weights"])
    if sha256(weights) != item["weights_sha256"] or sha256(a.urdf) != item["mounted_urdf_sha256"]:
        raise ValueError("The trained policy and the recorded robot embodiment must match")
    torch.set_num_threads(2)
    layout = JointLayout.from_document(item["input_contract"]["layout"])
    if (item.get("image_only_context") != GROUNDED_SCHEMA
            or item.get("wrist_readiness_context") != WRIST_SCHEMA
            or item.get("overview_panorama") != document()):
        raise ValueError("The replay requires the trained orchard panorama and wrist adapters")
    actor = WristConditionedNativeVLA(a.device, layout, a.urdf)
    actor.restore(weights)
    actor.policy.eval()
    cases = []
    with torch.inference_mode():
        for path in a.observation:
            images, state, task = observation(path)
            rows = {}
            for stage, prompt in {"task": task, **PROMPTS}.items():
                # Reset the diffusion/flow initial noise so only language differs within a case.
                generator = torch.Generator().manual_seed(2026)
                start = time.perf_counter()
                (actions, joints, _), = actor.predict_native(images[None], state[None], [prompt],
                                                             generator=generator)
                timing = time.perf_counter() - start
                check_certificate(actor.native, state, actions, joints)
                end = integrate(state[:8], actions[:EXECUTE_STEPS])[-1]
                rows[stage] = dict(prompt=prompt, forward_inference_s=timing,
                                   tcp_prefix_delta_mm=(1000 * (end[:3] - state[:3])).tolist(),
                                   jaw_prefix_delta_mm=float(1000 * (end[7] - state[7])),
                                   window=actions.tolist(), joints_rad=joints.tolist())
            cases.append(dict(source=str(path), measured_jaw_mm=float(1000 * state[7]), results=rows))
            print(json.dumps(dict(source=path.name, completed_prompts=list(rows))), flush=True)
    report = dict(model="local fine-tuned NativeJointSmolVLA", reference="pi0.7-style subtask prompts only",
                  pi07_weights_used=False, command_sent=False, base_action_channels=0,
                  diagnostics="Same recorded images, proprioception, and noise per case. "
                              "Offline joint/rate validation only; no collision or harvest outcome.",
                  weights_sha256=item["weights_sha256"], action_window=[HORIZON, 7],
                  prefix_steps=EXECUTE_STEPS, cases=cases)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "urdf", "output"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--observation", action="append", required=True, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(p.parse_args())
