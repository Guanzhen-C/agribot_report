"""Prefer mechanically sustainable prefixes from the same native VLA action bank."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..continuous_joint_observation import TCP_AND_JOINTS
from .approach_capture import fingerprints


RESERVE_RAD = .020
WATCH_RAD = .080
RECOVER_RAD = .002
TOLERANCE_RAD = 1.e-8


def clearance(samples,bounds):
    q = np.asarray(samples)[:,:6]
    return np.minimum(q-bounds[0][:6],bounds[1][:6]-q)


def reserves(path,bounds):
    available = clearance(path.samples,bounds)
    start,least,end = available[0],available[1:].min(axis=0),available[-1]
    admissible = (np.all(least>=np.minimum(start,RESERVE_RAD)-TOLERANCE_RAD) and
                  np.all(end>=np.minimum(start+RECOVER_RAD,RESERVE_RAD)-TOLERANCE_RAD))
    return start,least,end,bool(admissible)


def measure(path,bounds):
    start,least,end,admitted = reserves(path,bounds)
    return dict(start_rad=start.tolist(),minimum_rad=least.tolist(),terminal_rad=end.tolist(),
                guard_admitted=admitted)


def select(chunks,compile,bounds,order):
    kinematic,checked,paths = [],[],{}
    for i,actions in enumerate(chunks):
        try:
            path = compile(actions,native_collision=False)
        except (RuntimeError,ValueError) as error:
            kinematic.append(dict(candidate=i,rejected=str(error)))
        else:
            paths[i] = path
            kinematic.append(dict(candidate=i,timed_segments=len(path.segments))|measure(path,bounds))
    priority = order(chunks,[(i,len(path.segments)) for i,path in paths.items()])
    baseline = priority[0] if priority else None
    watch = np.zeros(6,dtype=bool)
    if baseline is not None:
        start,least,_end,_ok = reserves(paths[baseline],bounds)
        watch = np.minimum(start,least)<WATCH_RAD
    if watch.any():
        ranks = {i:k for k,i in enumerate(priority)}

        def prefer(i):
            _,least,end,_ = reserves(paths[i],bounds)
            return (-len(paths[i].segments),-min(WATCH_RAD,float(end[watch].min())),
                    -min(WATCH_RAD,float(least[watch].min())),ranks[i])

        priority.sort(key=prefer)
    details = dict(kinematic=kinematic,collision=checked,reserve_ranking=priority,
                   reserve_axes=(np.flatnonzero(watch)+1).tolist(),unfiltered_kinematic_choice=baseline)
    for i in priority:
        if not kinematic[i]["guard_admitted"]:
            checked.append(dict(candidate=i,rejected="Native candidate exhausts the arm joint reserve",
                                collision_queried=False))
            continue
        try:
            path = compile(chunks[i],native_collision=True)
        except (RuntimeError,ValueError) as error:
            checked.append(dict(candidate=i,rejected=str(error),collision_queried=True))
            continue
        margin = measure(path,bounds)
        row = dict(candidate=i,collision_queried=True)|margin
        if margin["guard_admitted"]:
            checked.append(row|dict(collision_checked_segments=len(path.segments)))
            return i,details
        checked.append(row|dict(rejected="A native collision-limited prefix does not restore the joint reserve"))
    return None,details


def run(a):
    from . import continuous_feasible_ensemble as ensemble, continuous_orchard_live as live
    from . import continuous_grounded_joint_panorama_live as parked,full_orchard_native_vla as mobile

    originals = (live.save,mobile.route.save)
    bounds = None

    def select_guarded(chunks,compile):
        nonlocal bounds
        if bounds is None:
            bounds = live.limits(a.output/"scene/vehicle.urdf")
        return select(chunks,compile,bounds,ensemble.candidate_order)

    def signed(write):
        def emit(path,doc):
            if path.name in ("capture_protocol.json","protocol.json"):
                config = dict(reserve_rad=RESERVE_RAD,watch_rad=WATCH_RAD,recovery_rad=RECOVER_RAD,
                              source="Stock joint limits and exact retimed VLA samples; no fruit pose or altered action.")
                doc = doc | dict(inputs=doc["inputs"]|fingerprints([Path(__file__)]),native_joint_reserve=config)
            return write(path,doc)
        return emit

    with (patch.object(ensemble,"select",select_guarded),patch.object(live,"save",signed(originals[0])),
          patch.object(mobile.route,"save",signed(originals[1]))):
        if a.use=="park":
            a.mode = TCP_AND_JOINTS
            a.observer_plugin = Path(__file__).resolve().parents[3]/(
                ".local/apple_vision_rl/build/gripper_observer_449/libapple_research_gripper_observer.so")
            parked.run(a)
        else:
            a.stage_only = False
            mobile.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="use",required=True)
    for form,extra in (("park",("reference",)),("route",("plan","wood"))):
        sub = modes.add_parser(form)
        for key in ("bench","fit","fixed-plugin","output",*extra):
            sub.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
        sub.add_argument("--chunks",type=int,choices=range(1,129),default=128,metavar="1..128")
    run(p.parse_args())
