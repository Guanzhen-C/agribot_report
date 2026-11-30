"""Recheck original parks using the native teacher's actual approach distance."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import full_orchard_tool_parks as tool, full_orchard_teacher_hints as teacher
from .approach_capture import fingerprints, require_hashes
from .full_orchard_guarded_frontier import inspect_receipt
from .joint_stations import read, save


def staging_distance(approach_options, frame_at_grasp):
    # Use the same installed native entry points as the data collection teacher.
    target, shoulder, stem = map(np.asarray,([.44,.24,.61],[.11,0.,.31],[.03,0.,1.]))
    stem /= np.linalg.norm(stem)
    native = list(approach_options(target,shoulder,stem))
    choose = dict(angle=(.42,-.19),checked_base=[0.,0.,0.,0.,0.,0.,1.])
    hint, *_ = teacher.prioritize(approach_options,frame_at_grasp,[choose],target,shoulder,stem)
    distances = [np.linalg.norm(target-r[2]) for r in [*native,hint]]
    if not native or not np.allclose(distances,.035,atol=1.e-8,rtol=0.):
        raise ValueError("The research offset no longer matches both live approach branches")
    return round(float(distances[0]),6)


def ik_related(records):
    return any(stage["labels"][0] == 0 and stage["details"].get("approach","").startswith("IK code")
               for park in records for probe in park["checks"] for stage in probe["stages"])


def run(a):
    from agribot_hil_apple.harvest import approach_options
    from . import chain_oracle

    geometry_path, previous_path, route_path = (a.scan/p for p in
        ("native_candidates.json","native/evidence.json","route_checks.json"))
    fixed_path, roster_path = (a.campaign/p for p in ("fixed_route.json","route_fruit_inventory.json"))
    geometry, old, route_checks, fixed, roster, cat = map(read,
        (geometry_path,previous_path,route_path,fixed_path,roster_path,a.catalogue))
    current, _, _, accepted = inspect_receipt(a.snapshot)
    by_id = lambda rows:{r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    original = by_id(roster["rows"])
    witnessed = {s for s,_ in accepted.values()}
    screen = {r["site"]:r["state"] for r in route_checks["checks"]}
    offered = {r["site"]:r for r in geometry["rows"]}
    if (len(original)!=1016 or original!=by_id(cat["sites"]) or len(fixed["waypoints"])!=23 or
            [r["pose"] for r in roster["anchors"]]!=fixed["waypoints"] or fixed["source"]!=cat["source"] or
            not screen.keys()==offered.keys()=={r["site"] for r in old["results"]} or
            old["inputs"].get(str(geometry_path)) != fingerprints([geometry_path])[str(geometry_path)]):
        raise ValueError("Only previously examined poses for the same unchanged stock orchard are eligible")
    pins = current["inputs"] | old["inputs"] | route_checks["inputs"] | cat["fingerprints"] | fingerprints([
        Path(__file__),Path(tool.__file__),Path(chain_oracle.__file__),Path(teacher.__file__),
        Path(approach_options.__code__.co_filename),a.snapshot,a.catalogue,geometry_path,previous_path,route_path,
        fixed_path,roster_path])
    require_hashes(pins)
    controls = set(a.control)
    if controls - witnessed or controls-offered.keys():
        raise ValueError("Every positive control must previously have a full-route recorded pick")
    eligible=[]
    for s in offered:
        if s in witnessed or screen[s]!="native_arm_not_qualified":
            continue
        source = a.scan/"native"/f"{s}.json"
        if str(source) not in old["inputs"]:
            raise ValueError("Missing signed prior raw native scan")
        trials = read(source)["results"]
        if any(r["site"] != s for r in trials):
            raise ValueError("Native scan identity changed")
        if ik_related(trials):
            eligible.append(s)
    selected = eligible[:a.sites]
    queue = [offered[s] for s in sorted(controls)] + [offered[s] for s in selected]
    if not queue:
        raise ValueError("No actual old IK-negative parks are available to recheck")
    match = staging_distance(approach_options,chain_oracle.frame_at_grasp)
    a.output.mkdir(parents=True,exist_ok=False)
    register = a.output/"same_native_hypotheses.json"
    save(register,geometry | dict(rows=queue,sites=[r["site"] for r in queue],inputs=pins,
        matched_live_staging_m=match,previous_staging_m=chain_oracle.PREGRASP_DISTANCE,
        remaining_unchecked=eligible[len(selected):],positive_controls=sorted(controls),
        scope="Same poses, same plant and exact native live staging distance; only a planning check."))
    print(json.dumps(dict(candidates=len(selected),remaining=len(eligible)-len(selected),
                          controls=sorted(controls),matched_m=match)),flush=True)
    with patch.object(chain_oracle,"PREGRASP_DISTANCE",match):
        tool.inspect(SimpleNamespace(geometry=register,catalogue=a.catalogue,output=a.output/"native",limit=len(queue)))
    receipt = a.output/"native/evidence.json"
    evidence = read(receipt)
    require_hashes(evidence["inputs"])
    state = {r["site"]:any(test["passed"] for test in r["checks"]) for r in evidence["results"]}
    if set(state) != set(selected) | controls or not all(state[s] for s in controls):
        raise ValueError("Native sample completeness or a real positive control failed")
    new = [s for s,passed in state.items() if passed and s not in controls]
    save(a.output/"summary.json",dict(inputs=pins|evidence["inputs"]|fingerprints([register,receipt]),
         reviewed=len(selected),before_in_this_budget=Counter(screen[s] for s in selected),new_native=new,
         controls={s:state[s] for s in sorted(controls)},remaining_unchecked=eligible[len(selected):],
         scope="New native arm passes only; no navigation authorization or physical sample."))
    print(json.dumps(dict(sites=len(selected),new_native=new)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign","scan","snapshot","catalogue","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--sites",type=int,choices=range(1,475),default=80,metavar="1..474")
    p.add_argument("--control",action="append",default=[])
    run(p.parse_args())
