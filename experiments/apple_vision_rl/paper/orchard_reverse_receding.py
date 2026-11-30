"""Track reverse legs only after a fresh stationary replan and live swept-path check."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import threading
import time
from unittest.mock import patch

import numpy as np
import yaml

from . import orchard_reverse_tracking as base
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment


CORRIDOR_M = .18
REVERSE_OPTIMIZER_M_S = .14
REVERSE_WZ_RAD_S = .10


def capsule_distance(point, points):
    point, points = np.asarray(point),np.asarray(points)
    a,b = points[:-1],points[1:]
    d = b-a
    frac = ((point-a)*d).sum(axis=1)/np.maximum((d*d).sum(axis=1),1.e-10)
    projected = a+np.clip(frac,0.,1.)[:,None]*d
    return float(np.linalg.norm(projected-point,axis=1).min())


@contextmanager
def monitor(bridge, path, grid, footprint):
    end = threading.Event()
    known = np.asarray(path)[:, :2]

    def check():
        while not end.wait(.045):
            row,_ = bridge.sample()
            if not bridge.allowed:
                continue
            if row is None or time.monotonic()-row.received_at > .35:
                reason = "No fresh actual odometry during permitted motion"
            else:
                pose = base.planar(row.pose)
                separation = capsule_distance(pose[:2],known)
                if separation > CORRIDOR_M:
                    reason = f"The live base left the registered corridor by {separation:.3f} m"
                elif not grid.covers_footprint(pose,footprint):
                    reason = "Live chassis footprint intersects an occupied or unknown original cell"
                else:
                    continue
            bridge.inhibit = reason
            bridge.permit(False)
            return

    thread = threading.Thread(target=check,daemon=True)
    thread.start()
    try:
        yield
    finally:
        end.set()
        thread.join(timeout=2.)


def run(fixed, planning, out, case):
    grid = Grid.read(Path(read(fixed)["map"]))
    profile, follow, measure = base.private_profile,base.track,base.measured_check
    footprint, executed, count = None,None,0
    sources = fingerprints([Path(__file__), Path(base.__file__)])

    def tune(config):
        nonlocal footprint
        footprint = profile(config)
        data = yaml.safe_load(config.read_text())
        reverse = data["controller_server"]["ros__parameters"]["BackPath"]
        reverse.update(vx_min=-REVERSE_OPTIMIZER_M_S,wz_max=REVERSE_WZ_RAD_S,wz_std=.035)
        reverse["GoalAngleCritic"].update(cost_weight=4.5,threshold_to_consider=.9)
        reverse["PathAlignCritic"]["cost_weight"] = 5.0
        config.write_text(yaml.safe_dump(data,sort_keys=False))
        return footprint

    def receding(nav, bridge, leg, sign):
        nonlocal executed,count
        nav.wait_active("controller_server")
        observed,_ = bridge.sample()
        if observed is None or bridge.allowed or abs(observed.twist[0])>.020 or abs(observed.twist[1])>.035:
            raise RuntimeError("Fresh native planning must begin with a stopped and disabled base")
        target = base.path_pose(leg.poses[-1])
        source_path = [base.path_pose(p) for p in leg.poses]
        if sign < 0:
            # Preserve the original terminal pose, but replace the stale crossing point with odometry.
            revised = base.split_path(nav.plan([target]))
            if [v for v,_ in revised] != [sign]:
                raise RuntimeError("No same-direction plan from the actual post-shift stationary chassis")
            leg = revised[0][1]
        executed = [base.path_pose(p) for p in leg.poses]
        if (math.dist(executed[-1][:2],target[:2])>.08 or
            any(capsule_distance(p[:2],np.asarray(source_path)[:,:2])>CORRIDOR_M for p in executed) or
            blocked_segment(grid,executed,footprint) is not None):
            raise RuntimeError("Fresh replan changed the waypoint or swept outside the original checked corridor")
        save(out/f"executed_plan_{count:02d}.json",dict(direction=sign,original=source_path,issued=executed,
            measured_start=base.planar(observed.pose),retained_goal=target,stamp_ns=observed.stamp_ns))
        count+=1
        with monitor(bridge,executed,grid,footprint):
            mode = follow(nav,bridge,leg,sign)
        if bridge.inhibit is not None:
            raise RuntimeError(f"Live safety stop: {bridge.inhibit}")
        return mode

    def check(trace, begin, finish, original, sign, field, shape):
        outcome = measure(trace,begin,finish,executed,sign,field,shape)
        # Do not claim wrong-position acceptance after planning from a shifted start.
        observed = [base.planar(r["pose"]) for r in trace if begin<r["sim_time_sec"]<=finish]
        terminal = math.dist(observed[-1][:2],original[-1][:2])
        outcome.update(original_endpoint_error_m=terminal,accepted=outcome["accepted"] and terminal<=base.XY_ERROR_M)
        return outcome

    with (patch.object(base,"private_profile",tune),patch.object(base,"track",receding),
          patch.object(base,"measured_check",check)):
        base.experiment(fixed,planning,out,case)
    receipt = out/"verified_tracking.json"
    result = read(receipt)
    require_hashes(result["inputs"]|sources)
    save(out/"verified_receding_tracking.json",result|dict(inputs=result["inputs"]|sources|fingerprints([
        receipt,*out.glob("executed_plan_*.json")]), optimizer_reverse_speed_mps=REVERSE_OPTIMIZER_M_S,
        monitored_corridor_m=CORRIDOR_M))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fixed","planning","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--case",choices=tuple(base.CASES),required=True)
    a=p.parse_args()
    run(a.fixed,a.planning,a.output,a.case)
