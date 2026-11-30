"""Audit the identity and retention of every intended fruit across a full VLA route."""

import argparse
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import WAYPOINT_RADIUS_M, load_plan, ordered_passages, read_trace
from .full_orchard_native_vla import SCHEMA
from .joint_stations import read, save


def inventory(rows):
    found = {r["model"]: r for r in rows}
    if len(found) != len(rows):
        raise ValueError("A fruit cannot be counted more than once in the tray")
    return found


def checked_pick(pick, episode, expected):
    r = episode["result"]
    if (r["site"] != pick["site"] or r["model"] != expected or pick["model"] != expected or
            r["status"] != "closed_loop_complete" or episode["schema"] != SCHEMA or
            episode["actor_controls_arm_only"] is not True or r["issued_chunks"] < 1):
        raise ValueError("The exact route fruit must be picked by unmodified VLA actions")
    grip, detach, release = [r[k] for k in ("grip", "break", "released")]
    if (any(x["fruit"] != expected for x in (grip, detach, release)) or
            not grip["sim_s"] < detach["sim_s"] < release["sim_s"] or not detach["left"] or not detach["right"]):
        raise ValueError("The same physical fruit must have opposed contact, separation, and release in order")
    stable = r["tray"][-5:]
    if (len(stable) != 5 or any(y["model"] != expected or not y["inside_tray"] for y in stable) or
            max(math.dist(y["center_in_base"], stable[-1]["center_in_base"]) for y in stable) >= .010):
        raise ValueError("Require independent stable retention of the exact fruit at each stop")
    return dict(site=pick["site"], model=expected, executed_chunks=r["issued_chunks"],
                grip_s=grip["sim_s"], break_s=detach["sim_s"], released_s=release["sim_s"])


def run(a):
    spec, sites = load_plan(a.plan)
    authority, result, mission_file, nav = [a.run/p for p in (
        "capture_protocol.json", "verified_route_vla.json", "mission.json", "nav_truth.jsonl")]
    start, verdict, mission = map(read, (authority, result, mission_file))
    if (Path(start["plan"]).resolve() != a.plan or start["unload_mode"] is not None or
            verdict["schema"] != SCHEMA or verdict["requested_sites"] != sites or mission["physical_can"] is not False or
            mission.get("unloads") or set(start["model_for"]) != set(sites)):
        raise ValueError("Do not substitute a different route, actual hardware or simulated unloading")
    models = start["model_for"]
    if len(set(models.values())) != len(sites):
        raise ValueError("A physical orchard object must be unique across stops")
    pins = start["inputs"] | verdict["inputs"] | fingerprints([a.plan, authority, result, mission_file, nav, Path(__file__)])
    raw = read_trace(nav)
    hits = ordered_passages([x for x in raw if x["permitted"]], spec["fixed_waypoints"])
    if hits != verdict["waypoints"]:
        raise ValueError("The original recorded route evidence differs from raw odometry")
    arrived = len(hits) == 23 and mission.get("full_route") is True and bool(raw) and math.dist(
        raw[-1]["pose"][:2], spec["fixed_waypoints"][-1][:2]) <= WAYPOINT_RADIUS_M
    records = mission.get("captures", [])
    picked_sites = [p["site"] for p in records]
    if sorted(picked_sites) != verdict["verified_sites"] or picked_sites != [s for s in sites if s in picked_sites]:
        raise ValueError("The same original fruit identities must have been harvested in the route order")
    detailed = []
    for pick in records:
        receipt = Path(pick["data"]).resolve()
        if receipt != a.run/"episodes"/pick["site"]/"verified_vla_stop.json":
            raise ValueError("Foreign execution evidence cannot count toward this route")
        episode = read(receipt)
        detailed.append(checked_pick(pick, episode, models[pick["site"]]))
        pins |= episode["inputs"] | fingerprints([receipt])
    final = inventory(mission.get("final_cargo", []))
    needed = {models[s] for s in sites}
    retained = set(final) == needed and all(r["inside_tray"] for r in final.values())
    report = dict(waypoints_passed=len(hits), original_route_finished=arrived, enrolled_sites=sites,
        verified_vla_picks=detailed, retained_models=sorted(final), all_enrolled_fruit_retained=retained,
        passed=bool(arrived and retained and picked_sites == sites and verdict["route_vla_pass"]),
        limitations="No inference about any fruit not enrolled in this run.", error=verdict["error"])
    require_hashes(pins)
    save(a.output, report | dict(inputs=pins))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "run", "output"):
        p.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=True)
    run(p.parse_args())
