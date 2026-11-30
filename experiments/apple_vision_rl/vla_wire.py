"""Common SmolVLA wrist observation encoding for training and local inference."""

import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess

import numpy as np


INSTRUCTION = "Pick the apple by its stem"
VIEW_SHAPE = (2, 3, 256, 256)
CROP = (slice(48, 304), slice(192, 448))
DEPTH_ROI = (slice(80, 165), slice(229, 411))
VIEW_SCHEMA = "lite6-rgb-and-stem-depth-v2"


def views(rgb, depth, *, require_stem=True):
    if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
        raise ValueError("SmolVLA expects synchronized 640x480 wrist RGB and depth")
    region = depth[DEPTH_ROI].astype(np.float32)
    valid = np.isfinite(region) & (region > .075) & (region < .18)
    if require_stem and np.count_nonzero(valid) < 200:
        raise ValueError("Insufficient near-field depth in the wrist image")
    # Preserve a dense depth image for the VLA; no centroid or action is computed here.
    proximity = np.where(valid, 100.+155.*(.18-region)/.105, 0.).astype(np.uint8)
    rows = np.arange(VIEW_SHAPE[-2])*len(region)//VIEW_SHAPE[-2]
    cols = np.arange(VIEW_SHAPE[-1])*region.shape[1]//VIEW_SHAPE[-1]
    proximity = proximity[rows[:, None], cols]
    return np.stack((rgb[CROP].transpose(2, 0, 1), np.broadcast_to(proximity, VIEW_SHAPE[1:])))


class SmolVLAClient:
    def __init__(self, child):
        self.child = child
        self.metadata = self.read(60.)
        if self.metadata.get("ready") is not True or self.metadata.get("policy") != "SmolVLA":
            raise RuntimeError("SmolVLA worker did not announce readiness")

    def read(self, seconds):
        with selectors.DefaultSelector() as selector:
            selector.register(self.child.stdout, selectors.EVENT_READ)
            if not selector.select(seconds):
                raise TimeoutError("Local SmolVLA inference timed out; see smolvla.log")
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError("Local SmolVLA process exited; see smolvla.log")
        payload = json.loads(line)
        if "error" in payload:
            raise RuntimeError("SmolVLA: " + payload["error"])
        return payload

    def predict(self, rgb, depth, opening, path):
        encoded = views(rgb, depth)
        np.savez_compressed(path, views=encoded, opening=opening, instruction=INSTRUCTION)
        payload = dict(views=base64.b64encode(encoded.tobytes()).decode("ascii"),
                       opening=opening, instruction=INSTRUCTION)
        result = self.request(payload)
        action = result.get("action")
        if type(action) is not int or action not in (0, 1, 2):
            raise RuntimeError("SmolVLA provided an invalid wrist action")
        return result

    def request(self, payload):
        self.child.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.child.stdin.flush()
        return self.read(12.)


@contextmanager
def connect_vla(adapter, log, *, whole_task=False):
    worker = Path(__file__).with_name("task_vla_policy.py" if whole_task else "vla_policy.py")
    default_deps = worker.resolve().parents[2] / ".local/apple_vision_rl/vla/deps"
    # ROS Humble uses a separate Python ABI; never pass its site-packages to this worker.
    env = dict(os.environ, PYTHONPATH=os.environ.get("APPLE_RL_VLA_DEPS", str(default_deps)),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    digest = hashlib.sha256()
    with adapter.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    with log.open("w") as errors:
        child = subprocess.Popen([os.environ.get("APPLE_RL_VLA_PYTHON", "python3.12"),
            str(worker), "serve", "--adapter", str(adapter)], env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            client = SmolVLAClient(child)
            client.metadata.update(adapter=str(adapter), adapter_sha256=digest.hexdigest())
            yield client
        finally:
            try:
                child.stdin.close()
                child.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            finally:
                child.stdout.close()
