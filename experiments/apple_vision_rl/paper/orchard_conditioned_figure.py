"""Show the same native wrist frame with old and conditioned optical evidence."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .approach_capture import require_hashes
from .heldout_results import unique
from .heldout_stem_replay import reference
from .joint_stations import read
from .orchard_terminal_live_replay import ensembles
from .orchard_terminal_live_trial import HEAD, conditional_mask
from .stem_axis import CROP, stem_in_shell, surface_labels
from .stem_axis_benchmark import maps
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import get_terminal


def draw(model, replay, run, output):
    spec, result = read(model),read(replay)
    require_hashes(spec["inputs"]|result["inputs"])
    events = read(run/"harvest.json")["events"]
    early = unique(events,"paper_stem_temporal_anchors")["anchors"]
    first = unique(events,"paper_stem_mobile_axis")
    bound = unique(events,"paper_visual_target_bound")
    proof = next(r for r in result["rows"][HEAD] if r["file"]==first["frame"])
    old_proof = next(r for r in result["rows"]["frozen_unconditioned"] if r["file"]==first["frame"])
    require_hashes({a["path"]:a["sha256"] for a in early}|{first["frame"]:first["frame_sha256"]})
    torch.set_num_threads(2)
    old_head, cutoff = get_terminal(Path(read(Path(spec["stem_fit"]))["late"]))
    image = rgbd(Path(first["frame"]))
    raw = input_only(image,None)
    old, = maps(old_head,"depth_mask",[raw],"cpu")
    updated = conditional_mask(early,raw|dict(prob=old),ensembles(spec)[HEAD])
    true,span,_,_ = reference(run,bound["model"])
    geom = surface_labels(raw["xyz"],raw["roi"],stem_in_shell(true,span,raw["tcp"],raw["base"]))
    area = raw["roi"]&(raw["xyz"][...,0]>=-.026)&(raw["xyz"][...,0]<=-.008)
    a,b = area&(old>=cutoff),area&(updated>=spec["cutoffs"][HEAD])
    assert [(int((f&geom).sum()),int((f&~geom).sum())) for f in (a,b)]==[
        (r["true_px"],r["false_px"]) for r in (old_proof,proof)]
    y,x = np.nonzero(a|b)
    _, grid = a.shape
    h = (slice(max(0,int(y.min())-11),int(y.max())+12),slice(max(0,int(x.min())-11),min(grid,int(x.max())+12)))
    crop = image["rgb"][CROP][h]
    with plt.rc_context({"font.size":10}):
        fig, axs = plt.subplots(1,3,figsize=(10.5,3.00),layout="constrained")
        for ax,label in zip(axs,("Original wrist image","Frozen unconditioned head","Two-view conditioned head")):
            ax.imshow(crop)
            ax.set_title(label)
            ax.axis("off")
        for ax,mask,record in zip(axs[1:],(a,b),(old_proof,proof),strict=True):
            rgba = np.zeros((*mask.shape,4))
            rgba[mask&geom] = [.07,.82,.68,.82]
            rgba[mask&~geom] = [.95,.20,.37,.82]
            ax.imshow(rgba[h],interpolation="nearest")
            ax.set_xlabel(f'{record["true_px"]} stem returns / {record["false_px"]} other points')
            ax.text(.5,-.06,ax.get_xlabel(),transform=ax.transAxes,ha="center",va="top")
        fig.suptitle("Tree 232: same native RGB-D exposure, offline comparison",fontsize=15)
        fig.savefig(output,dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model","replay","run","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    draw(a.model,a.replay,a.run,a.output)


if __name__=="__main__":
    main()
