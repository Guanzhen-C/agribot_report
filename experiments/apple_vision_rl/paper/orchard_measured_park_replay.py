"""Replay the registered occluded pose using the actual fixed-base setup bias."""

import argparse
import math
from pathlib import Path

import numpy as np

from . import orchard_parked_wrist_diagnostic as parked
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read,save
from .mobile_harvest_search import physical_park


def prepare(study,root):
    native=study/"live_reacquisition_native"
    earlier=study/"parked_reacquisition_native/verified_parked.json"
    requested=study/"nominations.json"
    run,roster=map(read,(earlier,requested))
    require_hashes(run["inputs"]|roster["inputs"])
    direct,=[r for r in run["rows"] if r["variant"]=="fresh_front"]
    if not direct["verified_wrist"] or direct["aim_used"]:
        raise ValueError("The prior parked state must have real same-fruit observations")
    cfg=read(native/"protocol.json")
    trace=Path(direct["directory"])/"harvest.json"
    event=unique(read(trace)["events"],"native_checked_wrist_cue")
    actual=physical_park(event["base"])
    row,=[r for r in roster["rows"] if r["tree"]==cfg["tree"]]
    station=row["parks"][cfg["park"]]
    desired=physical_park(station["base"])
    bias=np.subtract(desired,actual)
    bias[2]=math.remainder(bias[2],math.tau)
    if not (np.linalg.norm(bias[:2])<=.075 and abs(bias[2])<=.060):
        raise ValueError("Do not change the viewpoint to a new side or distant station")
    previous=parked.parked_argv
    pose=np.add(station["park"],bias).tolist()
    pose[2]=math.remainder(pose[2],math.tau)

    def matched(argv):
        args=previous(argv)
        i=args.index("--park")+1
        if not np.allclose(list(map(float,args[i:i+3])),station["park"],rtol=0,atol=1e-9):
            raise ValueError("The base must spawn on the same planned parking route")
        args[i:i+3]=list(map(str,pose))
        return args

    try:
        parked.parked_argv=matched
        parked.freeze(native,root)
    finally:
        parked.parked_argv=previous
    save(root/"measured_spawn.json",dict(inputs=fingerprints([Path(__file__),earlier,requested,trace,root/"protocol.json"]),
         target_tree=cfg["tree"],requested=station["park"],previously_measured=actual,expected=desired,
         compensation=bias.tolist(),corrected_command=pose,
         scope="Controlled optical exposure of the same native tree. No test- or route-success claim."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    prepare(a.study,a.output)
