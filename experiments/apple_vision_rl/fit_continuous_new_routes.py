"""Measure what newly admitted original-route clips add to the continuous launch fit."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import fit_continuous_launch_balance as study
from .continuous_dataset import sha256
from .retimed_continuous_study import read, verify


def extend_corpus(a, base_corpus=study.corpus):
    train, test, checkpoint, pins = base_corpus(a)
    inventory = Path(read(a.manifest)["inventory"])
    trees = {r["site"]:r["tree"] for r in read(inventory)["rows"]}
    reserved = {r["tree"] for r in [*train,*test]} | {43,180,260}
    seen, admitted = set(),[]
    for file in a.admit:
        container = read(file)
        proof = Path(container["latest_verified_route"])
        independent = read(proof)
        verify(independent["inputs"])
        for site, entry in sorted(container["accepted"].items()):
            if (site in seen or Path(entry["proof"]) != proof or site not in independent["summary"]["new_sites"] or
                    trees[site] in reserved):
                raise ValueError("A new original must be owned by its complete route and not borrow a reserved tree")
            verify(entry["inputs"])
            record, sealed = study.episode(Path(entry["episode"]),proof,trees,before_detach=True)
            if record["site"] != site or record["stats"] != entry["stats"] or not record["windows"]:
                raise ValueError("The new motion samples changed after admission")
            pins |= sealed | entry["inputs"]
            train.append(record)
            seen.add(site)
            reserved.add(trees[site])
            admitted.append(dict(site=site,tree=trees[site],pre_detach_windows=len(record["windows"]),
                                 launch_windows=len(record["launch"])))
        pins[str(file)] = sha256(file)
    if len(seen) < 2:
        raise ValueError("Require at least two new whole-route tree sources")
    pins[__file__] = sha256(Path(__file__))
    verify(pins)
    print(json.dumps(dict(new_route_training=admitted),allow_nan=False),flush=True)
    return train,test,checkpoint,pins


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","initial","slow-route","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--admit",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--hold",nargs=2,action="append",required=True,metavar=("RECORDING","PROOF"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--steps",type=int,choices=range(64,513),default=256,metavar="64..512")
    a = p.parse_args()
    torch.set_num_threads(2)
    with patch.object(study,"corpus",extend_corpus):
        study.run(a)
