"""Compare archived native VLA rollouts with held physical contact observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point
from .audit_physical_wrist_alignment import score
from .joint_stations import read, save
from .orchard_custody_capture import travel_witness


def reference(path):
    accepted = read(path)
    events_path = path.parent/"harvest.json"
    demo = Path(accepted["data"])
    pins = accepted["inputs"]
    if any(str(p) not in pins for p in (events_path, demo)):
        raise ValueError("The teacher admission must cover the observed contact and archive")
    target, site = accepted["model"], accepted["site"]
    events = [e for e in read(events_path)["events"] if e.get("model") == target]
    close, = [e for e in events if e["event"] == "stem_contacts_confirmed"]
    hold, = [e for e in events if e["event"] == "task_policy_step" and e["action"] == "DETACH"]
    pulled, = [e for e in events if e["event"] == "stem_detached_from_tree"]
    if (hold["guard_state"] != "contact" or not hold["accepted"] or
            not close["sim_time"] < hold["sim_time"] < pulled["sim_time"] or
            any(not any(any(target+"::" in name and "grasp_stem" in name for name in names) and
                        any("manipulator_finger"+finger+"::" in name for name in names)
                        for _, names in close["contacts"][finger]) for finger in ("1", "2"))):
        raise ValueError("The reference must measure a bilateral stem hold before physical detachment")
    raw = Path(accepted["raw"])/f"step_{hold['step']:02d}.npz"
    witness, pixels = travel_witness(raw, hold)
    with np.load(demo, allow_pickle=False) as labels:
        k = hold["step"]
        if (labels["selected"].item() != target or labels["selected_site"].item() != site or
                not np.array_equal(pixels, labels["views"][k]) or
                not np.allclose(witness["tcp"][:3], labels["state"][k, 2:5]*.5, atol=1.e-6, rtol=0)):
            raise ValueError("Physical approach pose must match the signed observations")
    return accepted, witness, pins | fingerprints([raw, path])


def local_measurements(run, accepted, witness, plan):
    protocol, finished = (run/k for k in ("capture_protocol.json", "verified_route_vla.json"))
    cfg, receipt = map(read, (protocol, finished))
    case = run/"episodes"/accepted["site"]
    stop = case/"route_stop_result.json"
    terminal = read(stop)
    if (cfg["plan"] != str(plan) or accepted["site"] not in receipt["requested_sites"] or
            not terminal["issued_chunks"] or terminal["model"] != accepted["model"]):
        raise ValueError("Compare an actual stopped episode for the same qualified orchard fruit")
    base = terminal["parked_base_in_world"]
    delta = np.linalg.norm(np.asarray(base[:3])-np.asarray(witness["base"][:3]))
    rot_current, rot_teacher = (Rotation.from_quat(p[3:7]) for p in (base, witness["base"]))
    if delta > .08 or (rot_current.inv()*rot_teacher).magnitude() > .12:
        raise ValueError("Refuse an unmatched measured parking pair")
    aim = registered_point(witness["tcp"][:3], witness["base"], base)
    grasp = rot_current.inv()*rot_teacher*Rotation.from_quat(witness["tcp"][3:7])
    paths = sorted(case.glob("chunk_????.npz"))
    trace = []
    previous = -1
    for path in paths:
        with np.load(path, allow_pickle=False) as p:
            stamp = int(p["sampled_ns"])
            measured = p["measured"]
            if (stamp <= previous or not 0 <= stamp-int(p["joint_ns"]) <= MAX_JOINT_AGE_NS or
                    any(not 0 <= stamp-int(t) <= MAX_CAMERA_AGE_NS for t in p["camera_ns"]) or
                    measured.shape != (8,) or not np.isfinite(measured).all()):
                raise ValueError("Require genuine synchronized live arm observations")
            trace.append(measured)
            previous = stamp
    trace = np.stack(trace)
    distances, tool, jaw, visible = score(trace, aim, grasp)
    nearest = int(distances.argmin())
    near = distances <= .065
    closing = trace[:,7] <= .008
    return dict(run=str(run), physical_site=accepted["site"], frames=len(trace), issued=terminal["issued_chunks"],
        tray=terminal["tray"], matched_park_delta_mm=1000.*float(delta),
        nearest_frame=paths[nearest].name, closest_mm=1000.*float(distances[nearest]),
        closest_tool_axis_deg=float(tool[nearest]), closest_jaw_axis_deg=float(jaw[nearest]),
        minimum_aperture_mm=1000.*float(trace[:,7].min()), within_65mm=int(near.sum()),
        below_8mm_aperture_frames=int(closing.sum()), near_and_below_8mm=int((near&closing).sum()),
        within_frustum_frames=int(visible.sum())), cfg["inputs"] | fingerprints([protocol, finished, stop, *paths])


def run(args):
    admission = read(args.admission)
    plan = Path(admission["plan"])
    case, = [e for e in admission["evidence"] if e["site"] == args.site]
    accepted_path = Path(case["source_receipt"])
    if not case["teacher_released_and_verified_in_tray"] or str(accepted_path) not in admission["inputs"]:
        raise ValueError("Require a sealed held case, not a manually nominated target")
    accepted, witness, pins = reference(accepted_path)
    pins |= admission["inputs"] | fingerprints([args.admission, Path(__file__)])
    rows = []
    for path in args.run:
        evidence, raw = local_measurements(path, accepted, witness, plan)
        if any(pins[k] != raw[k] for k in pins.keys() & raw.keys()):
            raise ValueError("The archived policy and contact evidence disagree about original inputs")
        rows.append(evidence)
        pins |= raw
    require_hashes(pins)
    save(args.output, dict(site=args.site, held_tree=case["tree"], teacher=witness, comparisons=rows, inputs=pins,
         scope="Offline tool-pose comparison against actual held teacher contact; distance, aperture and frustum are not contact proof."))
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("admission", "run", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True,
                       action="append" if key=="run" else "store")
    p.add_argument("--site", required=True)
    run(p.parse_args())
