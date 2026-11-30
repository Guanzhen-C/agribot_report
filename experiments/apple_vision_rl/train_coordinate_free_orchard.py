"""Long-running distributed SmolVLA training on a coordinate-free portable dataset."""

import argparse
from collections import Counter
from io import BytesIO
import json
import math
import mmap
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import fit_continuous_contact_balance as contact
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout, contract
from .fit_continuous_launch_balance import PROMPT
from .fit_continuous_stem_custody import directed_losses


class Portable:
    def __init__(self, root, checked):
        self.doc = json.loads((root / "manifest.json").read_text())
        if checked and any(sha256(root / p) != h for p, h in self.doc["bundles"].items()):
            raise ValueError("Transferred arrays or actual RGB data must match the registered dataset")
        self.rows = self.doc["rows"]
        for row in self.rows:
            if set(row) != {"site", "tree", "split", "stage", "scope", "tape", "time_ns"}:
                raise ValueError("No scene target pose or coordinates may reach the learner")
        with np.load(root / "actions.npz", allow_pickle=False) as f:
            if set(f.files) != {"state", "actions", "offsets"}:
                raise ValueError("Only measured robot state, action and RGB byte offsets may be uploaded")
            self.state, self.action, self.offsets = (f[k] for k in ("state", "actions", "offsets"))
        if (self.state.shape, self.action.shape, self.offsets.shape) != ((len(self.rows),14),(len(self.rows),16,7),(len(self.rows),2,2)):
            raise ValueError("Invalid synchronized dataset layout")
        self.stream = (root / "camera_jpeg.bin").open("rb")
        self.rgb = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)

    def batch(self, items):
        out = []
        for item in items:
            views = []
            for start, length in self.offsets[item]:
                with Image.open(BytesIO(self.rgb[start:start + length])) as raw:
                    rgb = raw.convert("RGB")
                    rgb.thumbnail((256, 256), Image.Resampling.LANCZOS)
                    canvas = Image.new("RGB", (256, 256))
                    canvas.paste(rgb, ((256-rgb.width)//2, (256-rgb.height)//2))
                    views.append(np.asarray(canvas).transpose(2, 0, 1))
            out.append(views)
        return np.asarray(out), self.state[items], [PROMPT] * len(items), self.action[items]


class Task(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor, self.policy = actor, actor.policy

    def forward(self, *batch):
        return contact.constrained_flow(self.actor, *batch)


def train(a):
    rank, local, world = (int(os.environ.get(k, d)) for k,d in (("RANK","0"),("LOCAL_RANK","0"),("WORLD_SIZE","1")))
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    data = Portable(a.data, checked=rank==0)
    layout = JointLayout.from_document(data.doc["layout"])
    by_split = {s: {r["tree"] for r in data.rows if r["split"]==s} for s in ("train","validation","test")}
    if any(not v for v in by_split.values()) or sum(map(len, by_split.values())) != len(set.union(*by_split.values())):
        raise ValueError("The split must be disjoint by whole real orchard tree")
    ia = np.asarray([i for i,r in enumerate(data.rows) if r["split"]=="train"])
    iv = np.asarray([i for i,r in enumerate(data.rows) if r["split"]=="validation"])
    frequency = Counter(data.rows[j]["stage"] for j in ia)
    tree_frequency = Counter(data.rows[j]["tree"] for j in ia)
    weights = np.array([(2.5 if data.rows[j]["stage"]=="curved_approach" else 1.) /
               math.sqrt(frequency[data.rows[j]["stage"]] * tree_frequency[data.rows[j]["tree"]]) for j in ia])
    weights /= weights.sum()
    rng = np.random.default_rng(393 + rank)
    torch.manual_seed(393 + rank)
    actor = JointStateSmolVLA(f"cuda:{local}", layout, TCP_AND_JOINTS)
    actor.restore(a.start)
    # Turing cannot execute BF16. Use FP32 there, rather than silently changing the learned action contract.
    if not torch.cuda.is_bf16_supported():
        actor.policy.float()
        actor.actor.autocast = lambda: torch.autocast("cuda", enabled=False)
    task = Task(actor)
    if world > 1:
        task = DistributedDataParallel(task, device_ids=[local], broadcast_buffers=False, find_unused_parameters=True)
    optimizer = torch.optim.AdamW(actor.actor.weights.values(), lr=a.lr)
    def lr_factor(k):
        step = a.start_step + k
        return max(.15, min((step+1)/300, (1+math.cos(math.pi*step/a.steps))*.5))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best = math.inf
    if rank == 0:
        a.output.mkdir(parents=True, exist_ok=False)
        print(json.dumps(dict(ready=True, world=world, batch_per_gpu=a.batch, steps=a.steps, start_step=a.start_step,
                              log_every=a.log_every, data=data.doc["counts"])), flush=True)
    started = time.monotonic()
    validation = iv[np.linspace(0,len(iv)-1,min(len(iv),128),dtype=int)]
    with patch.object(contact, "losses_on_clean", directed_losses):
        for step in range(a.start_step+1, a.steps+1):
            actor.policy.train()
            optimizer.zero_grad(set_to_none=True)
            loss = task(*data.batch(rng.choice(ia, size=a.batch, p=weights)))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite optimization at step {step}, rank {rank}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.actor.weights.values(), 5., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step <= a.start_step+10 or step % a.log_every == 0:
                metric = loss.detach().float().clone()
                if world > 1:
                    dist.all_reduce(metric)
                    metric /= world
                if rank == 0:
                    print(json.dumps(dict(step=step, train_loss=metric.item(),
                                          elapsed_s=round(time.monotonic()-started,1))), flush=True)
            if step == a.steps or step % a.every == 0:
                if rank == 0:
                    actor.policy.eval()
                    errors = []
                    with torch.no_grad():
                        for i in range(0,len(validation),a.batch):
                            x, s, text, y = data.batch(validation[i:i+a.batch])
                            p = actor.predict(x,s,text,generator=torch.Generator().manual_seed(i+2026))
                            errors.extend(np.linalg.norm((p-y)[:, :4, :3].sum(1),axis=1)*1e3)
                    metric = float(np.mean(errors))
                    path = a.output/f"step_{step:06d}.safetensors"
                    actor.checkpoint(path)
                    result = dict(step=step, four_step_endpoint_mm=metric, checkpoint=path.name, sha256=sha256(path),
                                  input_contract=contract(layout,TCP_AND_JOINTS))
                    with (a.output/"validation.jsonl").open("a") as stream:
                        stream.write(json.dumps(result, allow_nan=False)+"\n")
                    print(json.dumps(result, allow_nan=False), flush=True)
                    if metric < best:
                        best = metric
                        tmp = a.output/"best.next"
                        tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
                        tmp.replace(a.output/"best.json")
                if world > 1:
                    dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","start","output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--every", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=5.e-5)
    args = p.parse_args()
    if min(args.steps, args.every, args.batch,args.log_every) <= 0 or args.lr <= 0. or not 0 <= args.start_step < args.steps:
        p.error("Require positive training schedule")
    train(args)
