"""Combine an exact shared station with fresh, independently supported stops."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .approach_capture import fingerprints,require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD
from .full_orchard_ground_parks import SCHEMA as GROUND
from .full_orchard_grouped_parks import passing_perturbations,station_key
from .full_orchard_hybrid_queue import fill,terrain_offers
from .full_orchard_multilane_queue import SCHEMA as LANES
from .full_orchard_rolling_campaign import FAILURES,same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import read,save


def current_visits(visits):
    done,failed=set(),defaultdict(list)
    for v in visits:
        if v["status"]=="captured_full_route":
            done.add(v["site"])
        if v["status"] in FAILURES:
            failed[v["site"]].append(v["park"]["pose"])
    return done,failed


def shared_members(stop,proof,side,visits):
    done,failed=current_visits(visits)
    key=station_key(stop)
    result=[]
    for row in proof["results"]:
        site=row["site"]
        if site not in stop["sites"] or site in done:
            continue
        if any(same_park(p,stop["pose"]) for p in failed[site]):
            continue
        passing=[p for p in row["passing"] if station_key(p["park"])==key and side in passing_perturbations(p)
                 and p.get("median_forecast",{}).get("labels")==[1]*4]
        if passing:
            result.append(dict(site=site,tree=row["tree"],parks=[passing[0]["park"]|dict(evidence="shared_exact_station",rank=-.3)]))
    return result


def combined_batch(shared,lanes,terrain,size):
    ids={r["site"] for r in shared}
    if len(ids)!=len(shared) or len(shared)>min(size,3) or any(len(r["parks"])!=1 for r in shared):
        raise ValueError("Use a bounded set of distinct sites at one exact stop")
    if len({station_key(p) for r in shared for p in r["parks"]})>1:
        raise ValueError("Shared sites must request the identical position and route station")
    by={}
    for group in (lanes,terrain):
        for row in group:
            if row["site"] in ids:
                continue
            dest=by.setdefault(row["site"],row|dict(parks=[]))
            if dest["tree"]!=row["tree"]:
                raise ValueError("Do not merge different original tree identities")
            for p in row["parks"]:
                if all(station_key(v)!=station_key(p) for v in dest["parks"]):
                    dest["parks"].append(p)
    for row in by.values():
        row["parks"].sort(key=lambda p:p["rank"])
    return fill(shared,list(by.values()),size)


def run(a):
    book_file=a.lanes/"queue/directional_queue.json"
    cover_file=a.lanes/"supported_coverage.json"
    witness_file=a.lanes/"selected_lane_witnesses.json"
    group_plan=a.pair/"hinted/capture_pass.json"
    group_arm=a.pair/"arm_preflight.json"
    lane,cover,witnesses,plan,pair=map(read,(book_file,cover_file,witness_file,group_plan,group_arm))
    if (witnesses["schema"]!=LANES or pair["schema"]!=ARM or len(plan["fixed_waypoints"])!=23 or
            plan["fixed_waypoints"]!=[r["pose"] for r in cover["full_waypoints"]]):
        raise ValueError("Preserve the original full route and sealed planning schemas")
    stops=[r["harvest"] for r in plan["legs"] if r["harvest"]]
    if len(stops)!=1 or len(stops[0]["sites"]) not in (2,3) or set(stops[0]["sites"])!={r["site"] for r in pair["results"]}:
        raise ValueError("Use a named grouping with a single original verified parking request")
    visits,_,signed=past_evidence(a.run,[])
    signed|=fingerprints([book_file,cover_file,witness_file,group_plan,group_arm,Path(__file__)])
    for r in (lane,cover,witnesses,plan,pair):
        require_hashes(r["inputs"])
        signed|=r["inputs"]
    side=lane["bias"]["perturbation"]
    if side not in (0,1):
        raise ValueError("Require witnessed same-side arrival calibration")
    primary=shared_members(stops[0],pair,side,visits)
    lane_poses={(m["site"],tuple(m["request"])) for m in witnesses["rows"]
                if m["witness"] is not None or m["evidence"]=="verified_partial_pick"}
    done,failed=current_visits(visits)
    lane_rows=[]
    for row in lane["selected"]:
        if row["site"] in done:
            continue
        options=[p for p in row["parks"] if (row["site"],tuple(p["pose"])) in lane_poses and
                 not any(same_park(p["pose"],f) for f in failed[row["site"]])]
        if options:
            lane_rows.append(row|dict(parks=options))
    identity=lambda rows:{r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    original=identity(cover["rows"])
    extras=[]
    for proposal,arm_file in a.terrain:
        gp,gc=proposal/"ground_park_hypotheses.json",proposal/"coverage.json"
        ground,reg,arm=map(read,(gp,gc,arm_file))
        digest=fingerprints([gp,gc])
        if (ground["schema"]!=GROUND or arm["schema"]!=ARM or arm.get("basis")!=GROUND or
                identity(reg["rows"])!=original or reg["full_waypoints"]!=cover["full_waypoints"] or
                any(arm["inputs"].get(k)!=v for k,v in digest.items())):
            raise ValueError("Each terrain arm proof must come from its exact original parking registration")
        for r in (arm,ground,reg):
            require_hashes(r["inputs"])
            signed|=r["inputs"]
        signed|=digest|fingerprints([arm_file])
        if ground["bias"]["perturbation"]==side:
            extras.extend(terrain_offers(arm["results"],{r["site"]:r for r in ground["rows"]},visits,side))
    require_hashes(signed)
    selected=combined_batch(primary,lane_rows,extras,a.batch_size)
    for r in selected:
        if r["tree"]!=original[r["site"]][0]:
            raise ValueError("A candidate must remain the same original fruit, in its original tree")
    a.output.mkdir(parents=True,exist_ok=False)
    receipt=a.output/"shared_batch.json"
    pins={r["site"]:r["parks"] for r in selected}
    save(receipt,dict(inputs=signed,sites=list(pins),shared=[r["site"] for r in primary],
        scope="Shared and single candidates for native planning; neither implies real driving or harvest."))
    save(a.output/"coverage.json",cover|dict(inputs=signed|fingerprints([receipt]),rows=[
        r|dict(parks=pins[r["site"]]) if r["site"] in pins else r for r in cover["rows"]]))
    print(json.dumps(dict(sites=list(pins),shared=[r["site"] for r in primary])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda s:Path(s).resolve()
    for key in ("lanes","pair","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--terrain",nargs=2,type=path,action="append",default=[])
    p.add_argument("--run",type=path,action="append",required=True)
    p.add_argument("--batch-size",type=int,choices=range(3,MAX_BATCH_WITH_UNLOAD+1),default=14)
    run(p.parse_args())
