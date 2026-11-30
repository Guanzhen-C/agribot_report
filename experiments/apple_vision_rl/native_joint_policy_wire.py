"""Private VLA IPC for the same TCP actions plus their independently testable joint witness."""

import argparse
from contextlib import contextmanager,redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import continuous_joint_policy_wire as measured, continuous_policy_wire as wire
from .continuous_chunk import HORIZON,integrate
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .native_joint_chunk import NativeChunk, SCHEMA


def check_certificate(plant,packet,actions,joints):
    path = np.asarray(joints,dtype=np.float64)
    valid = plant.positions(path)
    if path.shape!=(HORIZON,6) or not np.array_equal(path,valid):
        raise ValueError("The policy's exact joint endpoint certificate is not inside the stock bounds")
    prev = np.vstack([plant.positions(packet[8:]),path[:-1]])
    if np.any(np.abs(path-prev)>plant.rate_step+1.e-8):
        raise ValueError("The native predicted sequence violates the joint rate envelope")
    endpoints = integrate(packet[:8],actions)
    for q,desired in zip(path,endpoints,strict=True):
        pos,r = plant.arm.pose(q)
        if (np.linalg.norm(pos-desired[:3])>1.e-8 or
                abs(float(r.as_quat()@desired[3:7]))<1.-1.e-10):
            raise ValueError("The independently recomputed TCP endpoint differs from the VLA wire action")
    return path


def cert_solver(anchor,actions,q):
    goals = integrate(anchor,actions)
    index = 0

    def solve(xyz,quat,_previous):
        nonlocal index
        if (index>=len(goals) or np.linalg.norm(goals[index,:3]-xyz)>1.e-8 or
                abs(float(goals[index,3:7]@quat))<1.-1.e-10):
            raise ValueError("The timed compiler requested an endpoint not emitted by the native VLA")
        result = q[index].copy()
        index += 1
        return result
    return solve


def ready(digest,layout,arm_sha):
    return measured.ready(digest,layout,TCP_AND_JOINTS)|dict(native_latent=SCHEMA,mounted_urdf_sha256=arm_sha)


@contextmanager
def connect(weights,log,digest,layout,urdf):
    root = Path(__file__).resolve().parents[2]
    deps = os.environ.get("APPLE_RL_VLA_DEPS",str(root/".local/apple_vision_rl/vla/deps"))
    env = dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),deps)),HF_HUB_OFFLINE="1",
             TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    sha = sha256(urdf)
    plant = NativeChunk(urdf)
    cmd = [os.environ.get("APPLE_RL_VLA_PYTHON","python3.12"),"-u","-m",__name__,
           "--checkpoint",str(weights),"--digest",digest,"--layout",json.dumps(layout.document()),"--urdf",str(urdf)]
    with log.open("x") as stream, subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.PIPE,
           stdout=subprocess.PIPE,stderr=stream,text=True) as child:
        try:
            if wire.receive(child,120.)!=ready(digest,layout,sha):
                raise RuntimeError("Unexpected native joint action head or mounted arm")

            def predict(images,packet,text):
                child.stdin.write(json.dumps(measured.encode(images,packet,text),allow_nan=False)+"\n")
                child.stdin.flush()
                result = wire.receive(child,15.)
                if set(result)!={"actions","native_joints","contractions"}:
                    raise ValueError("No original six-joint prediction accompanies the action")
                action = wire.window(result)
                goal = check_certificate(plant,packet,action,result["native_joints"])
                return action,goal,result["contractions"]

            yield predict
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def serve(a):
    import torch

    from .native_joint_actor import NativeJointSmolVLA

    if sha256(a.checkpoint)!=a.digest:
        raise ValueError("The checkpoint changed")
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        actor = NativeJointSmolVLA("cuda",a.layout,a.urdf)
        actor.restore(a.checkpoint)
        actor.policy.eval()
    rng = torch.Generator().manual_seed(2026)
    print(json.dumps(ready(a.digest,a.layout,actor.mounted_urdf_sha256)),flush=True)
    for line in sys.stdin:
        try:
            images,packet,text = measured.decode(json.loads(line))
            with torch.no_grad(),redirect_stdout(sys.stderr):
                (actions,joints,scaled), = actor.predict_native(images[None],packet[None],[text],generator=rng)
            result = dict(actions=actions.tolist(),native_joints=joints.tolist(),contractions=scaled)
        except (ValueError,RuntimeError) as error:
            result = dict(error=str(error))
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--urdf",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    serve(p.parse_args())
