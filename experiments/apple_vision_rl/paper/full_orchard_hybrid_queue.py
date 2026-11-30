"""Fill a full-route batch with independently terrain-certified parks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD
from .full_orchard_ground_parks import SCHEMA as GROUND
from .full_orchard_multilane_queue import SCHEMA as LANES
from .full_orchard_rolling_campaign import FAILURES, same_park, select_batch
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import read, save


SPACING_M = 8.


def fill(lane, terrain, size):
    used = {r["site"] for r in lane}
    if len(used)!=len(lane) or len(lane)>size:
        raise ValueError("Keep one original site per stop within the bounded batch")
    extras = []
    for row in terrain:
        if row["site"] in used:
            continue
        parks = [p for p in row["parks"] if all(abs(p["arc_m"]-q["arc_m"])>=SPACING_M
                                                for r in lane for q in r["parks"])]
        if parks:
            extras.append(row|dict(parks=parks))
    add = select_batch(extras,size-len(lane),SPACING_M)
    return sorted([*lane,*add],key=lambda r:r["parks"][0]["arc_m"])


def terrain_offers(records, registered, visits, side):
    done, failed = set(),defaultdict(list)
    for visit in visits:
        if visit["status"]=="captured_full_route":
            done.add(visit["site"])
        if visit["status"] in FAILURES:
            failed[visit["site"]].append(visit["park"]["pose"])
    extra = []
    for row in records:
        site = row["site"]
        original = registered[site]
        if row["tree"]!=original["tree"]:
            raise ValueError("Do not change a certified original fruit identity")
        if site in done:
            continue
        parks = []
        for choice in row["passing"]:
            p = choice["park"]
            if p not in original["atlas_parks"]:
                raise ValueError("A terrain arm pass does not match its sealed parking hypothesis")
            if (choice["state"]!="complete_chain_found" or choice["median_forecast"]["labels"]!=[1]*4 or
                    choice["perturbations"][side]["labels"]!=[1]*4 or
                    any(same_park(p["pose"],before) for before in failed[site])):
                continue
            parks.append(p|dict(evidence="terrain_common_chain",rank=p["rank_cost"]+.35,robustness=1))
        if parks:
            extra.append(dict(site=site,tree=original["tree"],parks=sorted(parks,key=lambda p:p["rank"])))
    return extra


def run(a):
    decision, lane_meta, lane_cover = (a.lanes/"queue/directional_queue.json",a.lanes/"selected_lane_witnesses.json",
                                      a.lanes/"supported_coverage.json")
    ground_file, ground_cover = a.terrain/"ground_park_hypotheses.json",a.terrain/"coverage.json"
    lane, witnesses, cover, ground, proposed, arm = map(read,(decision,lane_meta,lane_cover,ground_file,ground_cover,a.arm))
    if (witnesses["schema"]!=LANES or ground["schema"]!=GROUND or arm["schema"]!=ARM or arm.get("basis")!=GROUND or
            cover["full_waypoints"]!=proposed["full_waypoints"] or len(cover["full_waypoints"])!=23 or
            any(arm["inputs"].get(k)!=v for k,v in fingerprints([ground_file,ground_cover]).items()) or
            any(cover["inputs"].get(k)!=v for k,v in fingerprints([decision,lane_meta]).items())):
        raise ValueError("Join only exact signed lane and terrain proofs on the original twenty-three points")
    original = lambda rows: {r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    if original(cover["rows"])!=original(proposed["rows"]):
        raise ValueError("The two sources must use the same original fruit positions")
    keys = {(m["site"],tuple(m["request"])) for m in witnesses["rows"]
            if m["witness"] is not None or m["evidence"]=="verified_partial_pick"}
    if any((row["site"],tuple(p["pose"])) not in keys for row in lane["selected"] for p in row["parks"]):
        raise ValueError("Keep the lane witness for every selected lane park")
    visits,_,audited = past_evidence(a.run,[])
    sources = (lane,witnesses,cover,ground,proposed,arm)
    signed = audited|fingerprints([decision,lane_meta,lane_cover,ground_file,ground_cover,a.arm,Path(__file__)])
    for r in sources:
        require_hashes(r["inputs"])
        signed |= r["inputs"]
    require_hashes(signed)
    side=lane["bias"]["perturbation"]
    candidates=terrain_offers(arm["results"],{r["site"]:r for r in ground["rows"]},visits,side) if side==ground["bias"]["perturbation"] else []
    batch=fill(lane["selected"],candidates,a.batch_size)
    a.output.mkdir(parents=True,exist_ok=False)
    chosen = a.output/"hybrid_batch.json"
    pins = {r["site"]:r["parks"] for r in batch}
    save(chosen,dict(inputs=signed,sites=list(pins),lane_sites=lane["sites"],terrain_sites=sorted(set(pins)-set(lane["sites"])),
        scope="Separate measured-lane and modeled terrain proofs. Native route and real pickup unproven."))
    save(a.output/"coverage.json",cover|dict(inputs=signed|fingerprints([chosen]),rows=[
        r|dict(parks=pins[r["site"]]) if r["site"] in pins else r for r in cover["rows"]]))
    print(json.dumps(dict(sites=list(pins),lane=lane["sites"],terrain_added=sorted(set(pins)-set(lane["sites"])))),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    path=lambda s:Path(s).resolve()
    for key in ("lanes","terrain","arm","output"):
        parser.add_argument("--"+key,type=path,required=True)
    parser.add_argument("--run",type=path,action="append",required=True)
    parser.add_argument("--batch-size",type=int,choices=range(1,MAX_BATCH_WITH_UNLOAD+1),default=14)
    run(parser.parse_args())
