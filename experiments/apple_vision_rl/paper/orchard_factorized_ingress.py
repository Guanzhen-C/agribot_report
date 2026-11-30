"""Recheck original ingress vetoes at the actually recorded pose, without moving the vehicle."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .orchard_ingress_replay import replay


def run(source,out):
    study=read(source)
    require_hashes(study["inputs"])
    evidence=study["inputs"]|fingerprints([source,Path(__file__)])
    checks=[]
    for row in study["rows"]:
        if not (row.get("error") or "").startswith("Forward preview or stop envelope left the clear corridor at "):
            continue
        if row["status"]!="startup_or_ingress" or row["stages"]["park"]:
            raise ValueError("Handle a loaded exit rejection separately from the ingress cohort")
        report=replay(dict(directory=row["run"],variant=f"{row['case']}:{row['role']}"),evidence)
        sample=next(t for t in report["nearby_timestamps"] if t["log_line"]==report["nearest_line"])
        exact=sample["separation_from_veto_m"]<=1e-8
        # Only an exact recorded pose can be compared to the original cap; nearby samples are context.
        hits=([k for k,b in (("padded_preview",sample["preview_footprint_veto"] is not None),
                ("padded_brake",sample["brake_footprint_veto"] is not None),
                ("tracking_corridor",sample["deviation_m"]>sample["deviation_limit_m"]),
                ("outside_park_after_brake",not sample["can_park_after_braking"])) if b] if exact else [])
        checks.append(report|dict(tree=row["tree"],exact_pose=exact,matched_sample=sample,trigger_candidates=hits))
    counts=Counter(k for s in checks for k in s["trigger_candidates"])
    save(out,dict(inputs=evidence,checked=checks,counts=counts,scope="Real native feedback replay at the sparse "
         "logged body pose; overlapping trigger candidates are not randomized causes or successful detours."))
    print(json.dumps(dict(exact=sum(q["exact_pose"] for q in checks),attempts=len(checks),diagnostics=counts)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    run(a.source,a.output)
