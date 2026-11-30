"""Private local bridge for dual-RGB, language and timestamp-matched measured arm state."""

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import continuous_policy_wire as legacy
from .continuous_chunk import HORIZON, SCHEMA
from .continuous_dataset import sha256
from .continuous_joint_observation import MODES, PACKET_DIM, JointLayout, contract, pack


JOINT_FIELD = "joint_position_rad"


def encode(views, packet, text):
    state = np.asarray(packet,dtype=float)
    if state.shape != (PACKET_DIM,):
        raise ValueError("Joint worker requires the exact fourteen raw numbers")
    checked = pack(state[:8],state[8:])
    return legacy.encode(views,checked[:8],text) | {JOINT_FIELD:checked[8:].tolist()}


def decode(doc):
    if set(doc) != {"views", "measured", "instruction", JOINT_FIELD}:
        raise ValueError("Only sensor RGB, TCP/jaw, measured arm joints and language are allowed")
    images, pose, text = legacy.decode({name:doc[name] for name in ("views", "measured", "instruction")})
    return images,pack(pose,doc[JOINT_FIELD]),text


def ready(digest, layout, mode):
    return dict(action_schema=SCHEMA,horizon=HORIZON,checkpoint_sha256=digest,input_contract=contract(layout,mode))


@contextmanager
def connect(checkpoint,log,digest,layout,mode):
    root = Path(__file__).resolve().parents[2]
    deps = os.environ.get("APPLE_RL_VLA_DEPS",str(root/".local/apple_vision_rl/vla/deps"))
    env = dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),deps)),HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    cmd = [os.environ.get("APPLE_RL_VLA_PYTHON","python3.12"),"-u","-m",__name__,"--checkpoint",str(checkpoint),
           "--digest",digest,"--layout",json.dumps(layout.document()),"--mode",mode]
    with log.open("x") as stream, subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=stream,text=True) as child:
        try:
            if legacy.receive(child,120.) != ready(digest,layout,mode):
                raise RuntimeError("The actor did not confirm its dimensions, normalization and checkpoint")

            def predict(views,packet,text):
                child.stdin.write(json.dumps(encode(views,packet,text),allow_nan=False)+"\n")
                child.stdin.flush()
                return legacy.window(legacy.receive(child,15.))

            yield predict
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def serve(path,digest,layout,mode):
    import torch

    from .continuous_joint_actor import JointStateSmolVLA

    if sha256(path) != digest:
        raise RuntimeError("Incorrect checkpoint bytes for measured-joint inference")
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        model = JointStateSmolVLA("cuda",layout,mode)
        model.restore(path)
    rng = torch.Generator().manual_seed(2026)
    print(json.dumps(ready(digest,layout,mode)),flush=True)
    for line in sys.stdin:
        try:
            view,state,text = decode(json.loads(line))
            with redirect_stdout(sys.stderr):
                action = model.predict(view[None],state[None],[text],generator=rng)[0]
            doc = dict(actions=action.tolist())
            legacy.window(doc)
        except (ValueError,RuntimeError) as error:
            doc = dict(error=str(error))
        print(json.dumps(doc,allow_nan=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    a = p.parse_args()
    serve(a.checkpoint,a.digest,a.layout,a.mode)
