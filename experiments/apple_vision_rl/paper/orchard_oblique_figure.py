"""Plot a native wrist-camera contrast at identical measured translation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vla_wire import CROP
from .approach_capture import require_hashes
from .joint_stations import read


def plot(source, image):
    study = read(source)
    require_hashes(study["inputs"])
    row, = [r for r in study["rows"] if r["fold"]=="diagnostic" and r["outcomes"].get("aimed_plus")
            and not r["outcomes"].get("oblique_plus")]
    shots = row["options"]
    specs = [
        ("Initial",row["initial"],[row["first"]]),
        ("Stay",shots["stay"]["views"][0],shots["stay"]["votes"]),
        ("Axial retreat",shots["retreat"]["views"][0],shots["retreat"]["votes"]),
        ("Diagonal / fixed wrist",shots["oblique_plus"]["views"][0],shots["oblique_plus"]["votes"]),
        ("Diagonal / aimed wrist",shots["aimed_plus"]["views"][0],shots["aimed_plus"]["votes"]),
        ("After checked return",shots["aimed_plus"]["returned"],[]),
    ]
    fig, panels = plt.subplots(2,3,figsize=(10.4,7.2),layout="constrained",facecolor="#f7f8f9")
    for ax,(title,obs,votes) in zip(panels.flat,specs,strict=True):
        with np.load(obs["path"],allow_pickle=False) as f:
            ax.imshow(f["wrist_rgb"][CROP])
        ax.set_title(title,fontsize=12,weight="semibold",pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        labels = [f'{v["action"]}  {v["margin"]:.3f}' for v in votes]
        text = " / ".join(labels) if labels else "Fresh canonical exposure (not a vote)"
        good = len(votes)==2 and all(v["action"]=="ADVANCE" and v["accepted"] for v in votes)
        for spine in ax.spines.values():
            spine.set_color("#19704b" if good else "#c0c8cc")
            spine.set_linewidth(2 if good else 1)
        ax.set_xlabel(text,color="#19704b" if good else "#313940",fontsize=9.3,labelpad=5)
    fig.suptitle(f'Native pregrasp views, tree {row["tree"]}\n'
                 'Diagonal poses share translation; votes use the unchanged 0.12 margin',
                 fontsize=15,weight="semibold")
    fig.savefig(image,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--image",required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    plot(a.source,a.image)
