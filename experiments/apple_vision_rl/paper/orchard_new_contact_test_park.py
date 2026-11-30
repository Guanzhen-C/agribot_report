"""Qualify an untouched test tree using both observed, unrestrained arrivals."""

import argparse
import math
from pathlib import Path

from scipy.spatial.transform import Rotation

from . import orchard_cross_stage_assay as assay
from . import orchard_wheel_friction_axis as wheel
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE


SCHEMA = "independent-contact-learning-native-park-v113"
PARK = "t53004_007"
TREE = 53004


def recover(folder, row, target):
    mission, trace = (folder / "trial" / name for name in ("mission.json", "nav_truth.jsonl"))
    m = read(mission)
    if (not row["passed"] or row["treatment"] != "rigid" or row["iterations"] != 50 or m["physical_can"] or
            m.get("harvested") or m["manifest"]["mobile_research"]["park"] != target):
        raise ValueError("Only the original unrestrained chassis is accepted here")
    event = unique(m["events"], "registered_arc_brake", phase="mobile_to_pickup")
    start = event["source_stamp_sec"]
    records = wheel.passive_window(wheel.records(trace), start, start + wheel.MONITOR_S)
    end = records[-1]
    first = next(r for r in reversed(records) if end["sim_time_sec"] - r["sim_time_sec"] >= wheel.station.WINDOW_S)
    stop = dict(first_s=first["sim_time_sec"], last_s=end["sim_time_sec"], start_pose=first["pose"], end_pose=end["pose"])
    rest = wheel.station.settled(records, stop)
    yaw = Rotation.from_quat(end["pose"][3:]).as_euler("xyz")[2]
    errors = [math.dist(end["pose"][:2], target[:2]), math.remainder(yaw - target[2], math.tau)]
    if (rest != row["rest"] or not rest["passed"] or not math.isclose(errors[0], row["poses"]["xy_error_m"], abs_tol=1e-10) or
            not math.isclose(errors[1], row["poses"]["yaw_error_rad"], abs_tol=1e-10)):
        raise ValueError("Raw parked body trace fails to reproduce the original result")
    return end["pose"], fingerprints([mission, trace])


def freeze(source, model, out):
    stop_root = source / "20261122_terrain_tangent_contact_v97"
    road = source / "20261122_solver_transfer_v95/blocked_assignments/central_leader_t53004_007_1_50/protocol.json"
    registered = source / "20261122_solver_transfer_v95/proposals/nomination/central_leader/evaluation/nominations.json"
    reserve = source / "20261122_preterminal_confirmation_v92/roster.json"
    past = source / "20261122_native_rank_disagreement_v108/roster.json"
    fit, result, old_routes, fitted = model / "native_replay/fit.json", stop_root / "verified_all.json", read(registered), read(model / "verified_fit.json")
    evidence, held, challenge = map(read, (result, reserve, past))
    forbidden = (set(read(fit)["trees"]) | {r["tree"] for r in held["parks"].values()} |
                 {r["tree"] for r in challenge["cases"]})
    if TREE in forbidden or len(evidence["pending"]) != 0:
        raise ValueError("Keep test pose qualification disjoint from all fitting and prior comparisons")
    signed = (old_routes["inputs"] | evidence["inputs"] | fitted["inputs"] |
              fingerprints([registered, result, road, model / "verified_fit.json", reserve, past, fit, Path(__file__)]))
    require_hashes(signed)
    row, = (r for r in old_routes["rows"] if r["tree"] == TREE and PARK in r["selected"][FIXED_RULE])
    park = row["parks"][PARK]
    if read(road)["park"] != park["park"]:
        raise ValueError("Use the route already checked for the nominated park")
    observed = sorted((r for r in evidence["rows"] if r["park_id"] == PARK and r["id"].endswith("_rotating")),
                      key=lambda r: r["repeat"])
    if [r["repeat"] for r in observed] != [1, 2] or any((r["tree"], r["site"]) != (TREE, row["site"]) for r in observed):
        raise ValueError("Retain both original accepted arrivals on the same tree")
    poses = []
    for trial in observed:
        pose, trace = recover(stop_root / trial["id"], trial, park["park"])
        signed |= trace
        poses.append(pose)
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "nominations.json", old_routes | dict(rows=[row | dict(parks={PARK: park | dict(base=poses[0], bases=poses)},
         selected={k: [PARK] if k == FIXED_RULE else [] for k in old_routes["policies"]})],
         study=SCHEMA, inputs=signed, road=str(road), field_model=str(model / "verified_fit.json"),
         scope="Exact passive front and arm checks at both independently measured successful arrivals. "
               "No contact scores, arm execution, or contact labels used to select the park."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "capture", "arm", "report"))
    for k in ("source", "model", "root"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.source, a.model, a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": assay.capture, "arm": assay.arm, "report": assay.report}[a.command](a.root)
    else:
        raise ValueError("Only run the preregistered disjoint park qualification")
