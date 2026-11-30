"""Show actual mounted-wrist evidence for a depth-verified branch-side contrast."""

import argparse
from pathlib import Path

import numpy as np

from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_same_pose_branch_evidence import VERIFIED


PROFILES = (("clear","No local twig"),("minus","Twig A"),("plus","Twig B"))
VIEWS = (("initial","Initial wrist"),("retreat","Axial retreat"),("aimed_minus","Aim minus"),("aimed_plus","Aim plus"))


def create(verified,out):
    import matplotlib.pyplot as plt

    data = read(verified)
    if data["schema"]!=VERIFIED:
        raise ValueError("The branch comparison must come from measured same-pose evidence")
    require_hashes(data["inputs"])
    cases = [r for r in data["matched"] if r["matched_actual_view"]]
    if not cases:
        raise ValueError("There is no audited same-pose camera comparison")
    case = min(cases,key=lambda c:(not c["two_sided_optical_switch"],c["tree"]))
    rows = {r["profile"]:r for r in data["rows"] if r["tree"]==case["tree"] and
            r["context"]["advance_m"]==case["advance_m"]}
    fig,axes = plt.subplots(3,4,figsize=(13.6,9.2),layout="constrained")
    shown = []
    for i,(key,caption) in enumerate(PROFILES):
        sample = rows[key]
        for j,(method,title) in enumerate(VIEWS):
            ax = axes[i,j]
            record = None
            if method=="initial":
                record = sample["initial"]
                dep = sample["initial_depth"]
                votes = [sample["first"]]
            elif method in sample["options"]:
                record = sample["options"][method]["views"][0]
                dep = sample["view_depth"][method][0]
                votes = sample["options"][method]["votes"]
            if record:
                with np.load(record["path"],allow_pickle=False) as raw:
                    ax.imshow(raw["wrist_rgb"][CROP])
                blocked,total = dep["observed_fixture"],dep["crop_rays"]
                vote_note = " / ".join(f"{v['action']} {v['margin']:.2f}" for v in votes)
                ax.set_xlabel(f"Twig depth: {blocked}/{total}\n{vote_note}",fontsize=8)
                shaded = "#20756a" if sample["outcomes"].get(method) else "#727982"
                for s in ax.spines.values():
                    s.set_color(shaded)
                shown.append(dict(profile=key,view=method,raw=record["path"],depth=dep,votes=votes))
            else:
                ax.text(.50,.50,"Not measured",ha="center",va="center")
            if i==0:
                ax.set_title(title,weight="bold",fontsize=12)
            if j==0:
                ax.set_ylabel(caption,fontsize=10,weight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"Same measured pregrasp, tree {case['tree']} | rendered woody fixture and original action votes",
                 weight="bold",fontsize=14)
    folder = out/"figures"
    folder.mkdir(exist_ok=False)
    image = folder/"branch_optical_contrast.png"
    fig.savefig(image,dpi=145)
    plt.close(fig)
    save(folder/"figure_sources.json",dict(inputs=fingerprints([Path(__file__),verified,image]),case=case,frames=shown))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("verified","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    create(a.verified,a.output)
