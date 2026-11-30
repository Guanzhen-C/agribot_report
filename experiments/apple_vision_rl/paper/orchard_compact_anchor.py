"""Use the two real refreshed anchors without the redundant alternate midpoint stop."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE
from .stem_match_plan import pose_gap


def freeze(prev,out):
    cfg=read(prev/"comparison.json")
    require_hashes(cfg["inputs"])
    row,=[r for r in cfg["rows"] if r["final_status"]=="scheduled"]
    tree=row["tree"]
    home=prev/f"tree_{tree:03d}"/"learned"
    evidence=home/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"/"harvest.json"
    events=read(evidence)["events"]
    early=unique(events,"canonical_stem_anchors_refreshed")
    late=unique(events,"paper_stem_pre_vla_observation")
    result=unique(events,"paper_bilateral_clearance_verified")
    if not early or not late or result["passed"]:
        raise ValueError("Use the failed refreshed run, not a completed pair")
    elapsed=[(late["stamp_ns"]-s)/1e9 for s in early["stamps"]]
    if not max(elapsed)>10.:
        raise ValueError("No measured age boundary to diagnose")
    out.mkdir(parents=True,exist_ok=False)
    info=fingerprints([prev/"comparison.json",home/"trial.json",evidence,Path(__file__)])|early["source"]
    p=out/"comparison.json"
    save(p,cfg|dict(inputs=cfg["inputs"]|info,age_reference_s=elapsed,
         scope="Exploratory same-tree timing comparison. Preserve two fresh independent canonical landmarks, VLA and the "
               "original late-frame/close criteria. No separate midpoint pause is needed after the checked alternate pregrasp."))
    keep=out/f"tree_{tree:03d}"/"learned"
    keep.mkdir(parents=True)
    c=keep/"cohort.json"
    save(c,read(home/"cohort.json"))
    trial=read(home/"trial.json")
    save(keep/"trial.json",trial|dict(inputs=trial["inputs"]|info|fingerprints([p,c])))
    print(json.dumps(dict(original_age_s=elapsed)),flush=True)


def run(root,out):
    from . import orchard_canonical_anchor as replay

    case,=[x for x in read(root/"comparison.json")["rows"] if x["final_status"]=="scheduled"]
    older=replay.retain

    def attach(base, cfg, bridge):
        class NoSecondPause(base):
            def sniff(self):
                a,b=self.refreshed_canonical
                if (not a or not b or self.phase!="pregrasp" or pose_gap(a["tcp"],b["tcp"])[0]<.013 or
                        not self.arm.parking_engaged or not a["stamp"]<b["stamp"]<self.approach_frame[2]):
                    raise RuntimeError("The two fresh canonical anchors may not replace this midpoint observation")
                self.anchors=[]  # The existing Carry wrapper stores this real pair for closure.
                self.arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,advance_m=pose_gap(a["tcp"],b["tcp"])[0],
                               original_frame=a["path"],middle_frame=b["path"],anchors=[a,b],
                               scope="Verified canonical camera stroke; no alternate midpoint pause")

        return older(NoSecondPause,cfg,bridge)

    try:
        replay.retain=attach
        replay.run(root,case["tree"],"learned",out)
    finally:
        replay.retain=older


def batch(root):
    cfg=read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    n,=[r["tree"] for r in cfg["rows"] if r["final_status"]=="scheduled"]
    directory=root/f"tree_{n:03d}"/"learned"/"runs"
    directory.mkdir()
    f=directory/f"tree_{n:03d}_{WRIST_MODE}"
    cmd=[sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(f)]
    with f.with_suffix(".log").open("x",buffering=1) as log:
        rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
    save(f.with_suffix(".exit.json"),dict(tree=n,mode=WRIST_MODE,code=rc,argv=cmd))
    print(json.dumps(dict(tree=n,code=rc)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.previous,a.root)
    elif a.action=="run":
        run(a.root,a.output)
    else:
        batch(a.root)


if __name__=="__main__":
    main()
