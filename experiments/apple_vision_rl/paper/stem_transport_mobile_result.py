"""Check the raw route, VLA, stem and cargo evidence for transport trials."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .stem_axis_mobile_result import trial
from .stem_transport_data import rgbd


def verify(ledger,plan_path,route,mode,code,path):
    result = trial(path,plan_path,ledger["routes"][route],mode,code,verified_payload_contacts=True)
    result["route"] = route
    if not (path/"mission.json").is_file() or not (path/"harvest.json").is_file():
        return result
    events = read(path/"harvest.json")["events"]
    manifest = read(path/"mission.json")
    identity = manifest["stem_alignment_study"]
    if identity["route"]!=route:
        raise ValueError("Route mismatch in mobile ledger")
    points = [e for e in events if e["event"]=="paper_stem_temporal_anchors"]
    if len(points)>1:
        raise ValueError("Unexpected multiple approach observation moves")
    if points:
        point = points[0]
        result["anchors"] = point
        for anchor in point["anchors"]:
            if anchor is None:
                continue
            p = Path(anchor["path"])
            require_hashes({str(p):anchor["sha256"]})
            frame = rgbd(p)
            if frame["stamp"]!=anchor["stamp"] or frame["tcp"]!=anchor["tcp"] or frame["base"]!=anchor["base"]:
                raise ValueError("Anchor does not agree with its archived measured observations")
        paths = [Path(point[k]) for k in ("original_frame","middle_frame") if k in point]
        result["sources"].update(fingerprints(paths))
    keep = [e for e in result["adjustments"] if e["accepted"]]
    if keep and mode=="temporal":
        anchor = points[0]["anchors"]
        if len(anchor)!=2 or any(x is None for x in anchor):
            raise ValueError("A temporal adjustment used an incomplete evidence pair")
        moved, = keep
        before,after = (rgbd(Path(moved[k])) for k in ("frame","after_frame"))
        stamps = [*(v["stamp"] for v in anchor),before["stamp"],after["stamp"]]
        if stamps!=sorted(set(stamps)):
            raise ValueError("Measured correction reports stale or unordered images")
        result["correction_verified_m"] = moved["actual_local_m"][1]
        result["residual_change_m"] = abs(moved["before"]["offset_m"])-abs(moved["after"]["offset_m"])
    result["picked_angles_rad"] = [e["angle"] for e in events if e["event"]=="chain_candidate_verified" and e["labels"]==[1,1,1,1]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--trial",nargs=4,metavar=("ROUTE","MODE","EXIT","DIRECTORY"),action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    plan = read(a.plan)
    require_hashes(plan["inputs"])
    rows = [verify(plan,a.plan,route,mode,int(code),Path(path)) for route,mode,code,path in a.trial]
    if a.output.exists():
        raise FileExistsError(a.output)
    save(a.output,dict(plan=fingerprints([a.plan]),rows=rows,scope="Measured simulator outcomes retained for every registered attempt listed."))
    for row in rows:
        print(json.dumps({k:row.get(k) for k in ("route","mode","status","full_task","error",
                                                 "correction_verified_m","residual_change_m")}))


if __name__=="__main__":
    main()
