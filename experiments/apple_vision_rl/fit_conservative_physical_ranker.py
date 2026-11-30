"""Fit a vision ranker that can decline to override the original VLA candidate order."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fit_physical_prefix_ranker as base
from .paper.approach_capture import fingerprints
from .paper.joint_stations import read
from .record_wider_native_pinch_preferences import NEW_CALIBRATION


SCHEMA = "conservative-multitree-native-prefix-order-v1"
OVERRIDE_MARGIN = .027
FOLDS = 3


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, state, actions):
        return torch.stack([m(state, actions) for m in self.models])


def anchored(model, x, action, anchor):
    value = model(x, action)
    return value-value.gather(1, anchor[:, None])


def fit(x, action, cost, train, images, trees, fixed):
    x, action, cost = (torch.tensor(q, dtype=torch.float32) for q in (x, action, cost))
    chosen = torch.as_tensor(fixed, dtype=torch.long)
    if not images:
        x[:, :base.VISUAL_WIDTH] = 0.
    improvement = cost.gather(1, chosen[:, None])-cost
    fruit_trees = sorted(set(trees[train]))
    if len(fruit_trees) < 7:
        raise ValueError("Insufficient independent training trees for agreement calibration")
    ensemble = []
    for member in range(FOLDS):
        torch.manual_seed(66017+member)
        model = base.Ranker()
        held = [fruit_trees[(2*member+i)%len(fruit_trees)] for i in range(2)]
        use = np.flatnonzero(train & ~np.isin(trees, held))
        model.mean.copy_(x[use].mean(dim=0))
        model.scale.copy_(x[use].std(dim=0).clamp_min(.05))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.045)
        rng = np.random.default_rng(66001+member)
        for _ in range(240):
            batch = rng.choice(use, min(len(use),24), replace=False)
            z = anchored(model, x[batch], action[batch], chosen[batch])
            target = improvement[batch]
            decisive = target.abs() >= .045
            regression = F.smooth_l1_loss(z, target, beta=.045)
            direction = F.softplus(-target.sign()*z/.045)
            ranking = (direction*decisive).sum()/decisive.sum().clamp_min(1)
            loss = regression + .030*ranking
            if not bool(loss.isfinite()):
                raise ValueError("Native advantage must remain finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optimizer.step()
        ensemble.append(model.eval())
    result = Ensemble(ensemble).eval()
    with torch.no_grad():
        raw = result(x,action).numpy()
    return result, raw


def choose(predicted, baseline):
    anchored = predicted-np.take_along_axis(predicted, baseline[None,:,None], axis=2)
    bound = anchored.min(axis=0)-.35*anchored.std(axis=0)
    proposed = bound.argmax(axis=1)
    accepted = bound[np.arange(len(proposed)), proposed] >= OVERRIDE_MARGIN
    return np.where(accepted, proposed, baseline)


def evaluate(rows, costs, original, blind, vision):
    methods = dict(original_consensus=original,no_camera_ranker=choose(blind,original),
                   vision_ranker=choose(vision,original))
    results = {}
    for tree in sorted(NEW_CALIBRATION):
        idx = np.array([i for i,r in enumerate(rows) if r["tree"] == tree])
        if not len(idx):
            raise ValueError("No frames from an unseen ranking calibration tree")
        best = costs[idx].min(axis=1)
        old_cost = costs[idx,original[idx]]
        measures = {}
        for mode, selected in methods.items():
            now = costs[idx,selected[idx]]
            measures[mode] = dict(regret=float((now-best).mean()), overrides=int((selected[idx]!=original[idx]).sum()),
                 meaningful_gains=int((old_cost-now>=.015).sum()), meaningful_losses=int((now-old_cost>=.015).sum()))
        results[str(tree)] = dict(frames=len(idx), metrics=measures)
    macro = {k:float(np.mean([r["metrics"][k]["regret"] for r in results.values()])) for k in methods}
    changes = [v["metrics"]["vision_ranker"] for v in results.values()]
    admitted = (macro["original_consensus"]-macro["vision_ranker"] >= .006 and
                macro["no_camera_ranker"]-macro["vision_ranker"] >= .004 and
                sum(c["meaningful_gains"] for c in changes) >= 2 and
                sum(c["meaningful_losses"] for c in changes) == 0)
    return dict(tree=results, macro_regret=macro, improves_blind_control=admitted, override_margin=OVERRIDE_MARGIN)


def run(a):
    data = read(a.dataset)
    trees = np.asarray([r["tree"] for r in data["rows"]])
    with np.load(data["arrays"],allow_pickle=False) as f:
        stock = np.array([base.consensus(bank) for bank in f["tcp_actions"]])
    original_write = base.save

    def fit_member(x, actions, cost, train, use_images):
        return fit(x,actions,cost,train,use_images,trees,stock)

    def certify(path, doc):
        doc["inputs"] |= fingerprints([Path(__file__)])
        doc["all_members_must_agree"] = True
        return original_write(path,doc)

    with (patch.object(base,"fit_ranker",fit_member), patch.object(base,"evaluate",evaluate),
          patch.object(base,"CALIBRATION_TREES",NEW_CALIBRATION), patch.object(base,"SCHEMA",SCHEMA),
          patch.object(base,"save",certify)):
        base.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","manifest","urdf","fit","output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
