"""Local ABI bridge: only the two RGB images, measured TCP and text reach the flow actor."""

import argparse
import base64
from contextlib import contextmanager, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys

import numpy as np

from .continuous_chunk import ACTION_DIM, HORIZON, SCHEMA, pose_array


VIEW_SHAPE = (2, 3, 256, 256)


def encode(views, measured, instruction):
    if views.dtype != np.uint8 or views.shape != VIEW_SHAPE or pose_array(measured).shape != (8,):
        raise ValueError("Use two recorded RGB views and one measured TCP/jaw pose")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The actor requires an instruction")
    return dict(views=base64.b64encode(np.ascontiguousarray(views)).decode("ascii"),
                measured=list(measured), instruction=instruction)


def decode(message):
    if set(message) != {"views", "measured", "instruction"}:
        raise ValueError("No fruit pose, annotation, stage or scripted target is part of the actor contract")
    pixels = base64.b64decode(message["views"], validate=True)
    view = np.frombuffer(pixels, dtype=np.uint8).reshape(VIEW_SHAPE)
    pose = pose_array(message["measured"])
    text = message["instruction"]
    if pose.shape != (8,) or not isinstance(text, str) or not text.strip():
        raise ValueError("Invalid continuous actor inputs")
    return view, pose, text


def window(result):
    a = np.asarray(result["actions"], dtype=float)
    if a.shape != (HORIZON, ACTION_DIM) or not np.isfinite(a).all():
        raise ValueError("The actor must provide a finite native 16 by 7 action chunk")
    return a


def receive(child, seconds):
    with selectors.DefaultSelector() as select:
        select.register(child.stdout, selectors.EVENT_READ)
        if not select.select(seconds):
            raise TimeoutError("Timed out waiting for the local continuous action actor")
    line = child.stdout.readline()
    if not line:
        raise RuntimeError("Continuous action actor exited; inspect continuous_actor.log")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


@contextmanager
def connect(checkpoint, log, expected_hash, *, goal_conditioned=False):
    root = Path(__file__).resolve().parents[2]
    deps = os.environ.get("APPLE_RL_VLA_DEPS", str(root/".local/apple_vision_rl/vla/deps"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), deps)),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    command = [os.environ.get("APPLE_RL_VLA_PYTHON", "python3.12"), "-u", "-m", __name__, "--checkpoint",
               str(checkpoint), "--expected-sha256", expected_hash]
    if goal_conditioned:
        command.append("--goal-conditioned")
    with log.open("x") as stream, subprocess.Popen(command, cwd=root, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stream, text=True) as child:
        try:
            if receive(child, 120.) != dict(schema=SCHEMA, horizon=HORIZON, checkpoint_sha256=expected_hash):
                raise RuntimeError("The running process did not load the signed continuous action head")

            def predict(views, pose, text, *, body_goal=None):
                message = encode(views, pose, text)
                if goal_conditioned:
                    goal = np.asarray(body_goal, dtype=float)
                    if goal.shape != (3,) or not np.isfinite(goal).all():
                        raise ValueError("Expected a finite target observed by parked RGB-D")
                    message["body_rgbd_goal"] = goal.tolist()
                child.stdin.write(json.dumps(message, allow_nan=False)+"\n")
                child.stdin.flush()
                return window(receive(child, 15.))

            yield predict
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def serve(checkpoint, expected, *, goal_conditioned=False):
    import torch

    from .continuous_smolvla import ContinuousSmolVLA

    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError("The continuous checkpoint bytes do not match the registration")
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        actor = ContinuousSmolVLA("cuda", HORIZON, goal_conditioned=goal_conditioned)
        actor.restore(checkpoint)
    rng = torch.Generator().manual_seed(2026)
    print(json.dumps(dict(schema=SCHEMA, horizon=HORIZON, checkpoint_sha256=digest)), flush=True)
    for line in sys.stdin:
        try:
            packet = json.loads(line)
            if goal_conditioned:
                goal = np.asarray(packet.pop("body_rgbd_goal", None), dtype=float)
                if goal.shape != (3,) or not np.isfinite(goal).all():
                    raise ValueError("Missing live RGB-D goal in the model packet")
            views, measured, instruction = decode(packet)
            if goal_conditioned:
                measured = np.r_[measured, goal]
            with redirect_stdout(sys.stderr):
                result = actor.predict(views[None], measured[None], [instruction], generator=rng)
            message = dict(actions=result[0].tolist())
            window(message)
        except (ValueError, RuntimeError) as error:
            message = dict(error=str(error))
        print(json.dumps(message, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--goal-conditioned", action="store_true")
    a = p.parse_args()
    serve(a.checkpoint, a.expected_sha256, goal_conditioned=a.goal_conditioned)
