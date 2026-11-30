"""Batch untouched native flow samples from the same original sensor contract."""

import argparse
from contextlib import contextmanager,redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import continuous_joint_policy_wire as measured,continuous_policy_wire as lines,native_joint_policy_wire as stock
from .continuous_chunk import HORIZON
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout
from .native_joint_chunk import NativeChunk
from .wrist_conditioned_native_wire import CONTEXT_SCHEMA


SAMPLING_ABI="bounded-native-flow-noise-v1"
WIDE_SIGMA=1.35
BATCH_MAX=6


def settings(count,sigma):
    if type(count) is not int or type(sigma) not in (int,float):
        raise ValueError("Invalid sampler controls")
    if (count==1 and sigma==1.) or (2<=count<=BATCH_MAX and sigma==WIDE_SIGMA):
        return count,sigma
    raise ValueError("Sampler controls exceed the registered baseline or widened batch")


def greeting(digest,layout,sha):
    return stock.ready(digest,layout,sha)|dict(sampling=SAMPLING_ABI,wrist_context=CONTEXT_SCHEMA)


@contextmanager
def connect(weights,log,digest,layout,urdf):
    root=Path(__file__).resolve().parents[2]
    deps=os.environ.get("APPLE_RL_VLA_DEPS",str(root/".local/apple_vision_rl/vla/deps"))
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),deps)),HF_HUB_OFFLINE="1",
             TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    plant=NativeChunk(urdf)
    cmd=[os.environ.get("APPLE_RL_VLA_PYTHON","python3.12"),"-u","-m",__name__,"--checkpoint",str(weights),
         "--digest",digest,"--layout",json.dumps(layout.document()),"--urdf",str(urdf)]
    with log.open("x") as stream, subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.PIPE,
           stdout=subprocess.PIPE,stderr=stream,text=True) as child:
        try:
            if lines.receive(child,120.)!=greeting(digest,layout,sha256(urdf)):
                raise RuntimeError("Unexpected bounded native sampler or mounted arm")

            def bank(images,packet,text,count=BATCH_MAX,sigma=WIDE_SIGMA,*,timeout=15.):
                count,sigma=settings(count,sigma)
                message=dict(sensor=measured.encode(images,packet,text),samples=count,noise_sigma=sigma)
                child.stdin.write(json.dumps(message,allow_nan=False)+"\n")
                child.stdin.flush()
                result=lines.receive(child,timeout)
                if set(result)!={"candidates"} or len(result["candidates"])!=count:
                    raise ValueError("Require exactly the requested number of certified VLA chunks")
                forecasts=[]
                for row in result["candidates"]:
                    if set(row)!={"actions","native_joints","contractions"}:
                        raise ValueError("Require the native VLA action and joint sequence")
                    action=lines.window(row)
                    joints=stock.check_certificate(plant,packet,action,row["native_joints"])
                    forecasts.append((action,joints,row["contractions"]))
                return forecasts

            def predict(images,packet,text):
                return bank(images,packet,text,1,1.)[0]

            predict.bank=bank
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
    from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA

    if SCHEMA!=CONTEXT_SCHEMA or sha256(a.checkpoint)!=a.digest:
        raise ValueError("The signed wrist checkpoint or its schema changed")
    torch.set_num_threads(2)
    with redirect_stdout(sys.stderr):
        model=WristConditionedNativeVLA("cuda",a.layout,a.urdf)
        model.restore(a.checkpoint)
        model.policy.eval()
    baseline=torch.Generator().manual_seed(2026)
    wider=torch.Generator().manual_seed(55372)
    print(json.dumps(greeting(a.digest,a.layout,model.mounted_urdf_sha256)),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if set(request)!={"sensor","samples","noise_sigma"}:
                raise ValueError("No target, labels or extra fields may enter the sampler")
            count,sigma=settings(request["samples"],request["noise_sigma"])
            images,state,direction=measured.decode(request["sensor"])
            with torch.no_grad(),redirect_stdout(sys.stderr):
                if count==1:
                    batch=model.predict_native(images[None],state[None],[direction],generator=baseline)
                else:
                    rgb=np.repeat(images[None],count,axis=0)
                    proprio=np.repeat(state[None],count,axis=0)
                    packet=model.batch(rgb,proprio,[direction]*count)
                    shape=(count,HORIZON,model.policy.config.max_action_dim)
                    noise=(torch.randn(shape,generator=wider)*sigma).to(model.actor.device)
                    with model.condition(rgb),model.actor.autocast():
                        action=model.policy.predict_action_chunk(packet,noise=noise).float().cpu().numpy()
                    batch=[model.native.decode(state,a) for a in action]
            result=dict(candidates=[dict(actions=u.tolist(),native_joints=q.tolist(),contractions=k) for u,q,k in batch])
        except (ValueError,RuntimeError) as error:
            result=dict(error=str(error))
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--urdf",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    serve(p.parse_args())
