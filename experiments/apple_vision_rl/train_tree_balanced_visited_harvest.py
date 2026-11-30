"""Train the same native VLA while giving each physically recorded tree equal draw weight."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_native_visited_harvest as original
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read


def merge_by_tree(rows,tree_source):
    if not rows or any(k not in tree_source for k in rows):
        return None
    combined=defaultdict(list)
    for origin,windows in rows.items():
        combined[tree_source[origin]].extend(windows)
    return combined


def run(a):
    tree_source={}
    for path in a.visited:
        summary=read(path)
        require_hashes(summary["inputs"])
        for row in summary["rows"]:
            key,tree=row["proof"],row["tree"]
            if tree_source.setdefault(key,tree)!=tree:
                raise ValueError("One original physical proof cannot represent multiple trees")
    actual=set(tree_source.values())
    if len(actual)<4:
        raise ValueError("Require four independent training trees before the balanced fit")
    sampler,write=original.full.stock.choose,original.full.save
    code=fingerprints([Path(__file__),*a.visited])

    def choose(rng,rows):
        balanced=merge_by_tree(rows,tree_source)
        return sampler(rng,rows if balanced is None else balanced)

    def sealed(path,data):
        if path.name=="protocol.json":
            data |= dict(inputs=data["inputs"]|code,visited_tree_balanced=True,visited_original_trees=sorted(actual))
        if path.name=="fit.json":
            require_hashes(code)
            data["results"][original.full.TCP_AND_JOINTS] |= dict(visited_tree_balanced=True,visited_original_trees=len(actual))
        return write(path,data)

    with (patch.object(original.full.stock,"choose",choose),patch.object(original.full,"save",sealed)):
        original.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=520)
    p.add_argument("--lr",type=float,default=9.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("A positive optimization schedule is required")
    torch.set_num_threads(2)
    run(a)
