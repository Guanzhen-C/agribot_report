"""Compare optical clearance with actual simulator pad geometry and closed-loop custody."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import orchard_contact_truth as truth
from . import orchard_gripper_tolerance_cross as study
from . import orchard_physical_outcome_audit as native
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_route_audit import readout
from .orchard_cylindrical_center import load_fit
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


ALL_PADS_FAILURE = "Visual approach did not yield simultaneous stem contact on both fingers"


def geometry(scene, p):
    world, plan, setup = scene / "world.sdf", scene / "rdk/arm_moveit.yaml", scene / "pad_geometry.json"
    report = read(setup)
    model = ET.parse(world).find("world/model[@name='hil_ackermann']")
    urdf = ET.fromstring(yaml.safe_load(plan.read_text())["/**"]["ros__parameters"]["robot_description"])
    if report["schema"] != study.SCHEMA or any(report[k] != p[k] for k in ("bias_m", "trim_m")):
        raise ValueError("Pad geometry is not the frozen experimental assignment")
    if ET.parse(world).find(f"world/model[@name='{study.capture.FIXTURE_ID}']") is not None:
        raise ValueError("A synthetic twig entered the natural scene comparison")
    for name, declared in report["pads"].items():
        x = declared["original_pose"].copy()
        x[1] += p["bias_m"]
        sdf = model.find(f"link[@name='{name}']")
        shapes = [sdf.find(token) for token in ("collision[@name='stem_soft_pad_collision']",
                                               "visual[@name='stem_soft_pad_visual']")]
        urdf_pad = urdf.find(f"link[@name='{name}']/collision[@name='stem_soft_pad_collision']")
        orient = urdf_pad.find("origin")
        versions = [list(map(float, n.findtext("pose").split())) for n in shapes]
        versions.append(list(map(float, (orient.get("xyz") + " " + orient.get("rpy")).split())))
        dimensions = [list(map(float, n.findtext("geometry/box/size").split())) for n in shapes]
        dimensions.append(list(map(float, urdf_pad.find("geometry/box").get("size").split())))
        if (not all(np.allclose(v, x, atol=1e-10, rtol=0) for v in versions) or
                not all(np.allclose(q, declared["size"], atol=1e-10, rtol=0) for q in dimensions)):
            raise ValueError("Planned, rendered and physical pad faces no longer agree")
    return fingerprints([world, plan, setup])


def frames(out, events, row, cfg):
    goal = unique(events, "tolerance_terminal_goal")
    pose = unique(events, "tolerance_natural_approach")
    achieved = unique(events, "tolerance_terminal_measured")
    route = unique(events, "native_anchor_route_measured", role=row["side"])
    original = unique(events, "task_policy_step", action="ADVANCE", guard_state="pregrasp", accepted=True)
    result = dict(menu=None, intent_assigned=bool(goal), actual_side=bool(route), route=route,
                  first=None, optical=None, goal=goal, measured_terminal=None, signed_terminal_trim_m=None,
                  optical_offset_m=None, stage="before_terminal_route" if not goal else "before_terminal_exposure")
    if goal:
        predicted = study.shifted_terminal(goal["nominal"], row["trim_m"])
        if (not pose or not original or original["policy"] != "SmolVLA" or original["margin"] < .12 or
                goal["trim_m"] != row["trim_m"] or goal["side"] != row["side"] or
                goal["horizon_ns"] != study.cross.T_SIM_NS or not np.allclose(predicted, goal["planned"], atol=1e-10)):
            raise ValueError("A safe native ADVANCE and the registered terminal target must precede motion")
    if not route:
        return result
    names = [out / f"anchor_{i}.npz" for i in range(3)]
    if (not goal or route["frames"] != list(map(str, names)) or not 0 < route["elapsed_s"] <= 8.):
        raise ValueError("The viewed terminal waypoint is not part of the frozen three-exposure trace")
    a, b, end = [rgbd(n) for n in names]
    if (not a["stamp"] < b["stamp"] < end["stamp"] or
            not all(comparable(v["tcp"], v["base"], target, pose["base"])
                    for v, target in zip((a, b, end), [*goal["prior_camera_positions"], goal["planned"]], strict=True)) or
            pose_gap(a["tcp"], b["tcp"])[0] < study.cross.MIN_PAIR_M - .001):
        raise ValueError("Actual optical support did not come from two physically distinct recent poses")
    if achieved and (achieved["frame"] != end["path"] or pose_gap(achieved["actual"], end["tcp"])[0] > 1e-8):
        raise ValueError("The terminal observation and physical trajectory receipt disagree")
    gates = [e for e in events if e["event"] == "native_anchor_gate"]
    optic = load_fit(Path(cfg["calibration"]))
    locked = dict(terminal=goal["nominal"], base=pose["base"])
    for g in gates:
        frame = rgbd(Path(g["frame"]))
        from_depth, _ = readout([a, b, frame], locked, optic)
        valid = bool(from_depth["valid"] and 0 < g["age_s"] <= study.measured.FRESH_NS / 1e9 and
                     abs(from_depth["offset_m"]) <= study.measured.JAW_M)
        if (g["anchor_frames"] != route["frames"][:2] or g["stage_stamp_ns"] != frame["stamp"] or
                g["passed"] != valid or (from_depth["valid"] and abs(
                    g["estimate"]["offset_m"] - from_depth["offset_m"]) > 1e-9)):
            raise ValueError("The optical verdict must reproduce from the actual wrist frames")
    optical = bool(gates and all(g["passed"] for g in gates))
    q = Rotation.from_quat(goal["nominal"][3:])
    accomplished = float(q.inv().apply(np.asarray(end["tcp"][:3]) - goal["nominal"][:3])[1])
    return result | dict(first={k: a[k] for k in ("base", "tcp", "stamp", "path")}, optical=optical,
         measured_terminal=end["tcp"], signed_terminal_trim_m=accomplished,
         optical_offset_m=gates[-1]["estimate"].get("offset_m") if gates else None,
         stage="native_close_not_issued" if optical else "terminal_optical_veto")


def physical(out, result):
    path = out / "closure_link_packets.json"
    if not result.get("native_ramp"):
        return None
    if not path.is_file():
        raise ValueError("A genuine native close requires actual sampled jaw and fruit positions")
    record = read(path)
    [ramp] = record["ramps"]
    if record["schema"] != truth.SCHEMA or record["model"] != result["model"]:
        raise ValueError("The raw closure packets are for a different crop")
    shape = truth.geometry(out / "scene/world.sdf", record["model"])
    witness = truth.closure_summary(record["packets"], ramp, shape)
    hit = witness["pre_ramp"]
    center = float(np.mean([d["inner_center_m"][1] for d in hit["inner_faces"]]))
    effective = float(hit["intercept_m"][1] - center)
    return dict(contact=result.get("contact") is True, interception_m=hit["intercept_m"][1],
                jaw_midpoint_m=center, relative_error_m=effective,
                nominal_allowance_m=witness["ideal_lateral_allowance_m"], receipt_gap_ms=witness["open_to_ramp_ms"],
                world_sample=witness["last_pre_ramp"])


def paired(rows):
    pools = defaultdict(list)
    for r in rows:
        if r["bias_m"]:
            pools[(r["tree"], r["bias_m"], r.get("repeat", 0))].append(r)
    comparisons = []
    for key, r in pools.items():
        a, b = sorted(r, key=lambda v: v["trim_m"])
        first, second = a.get("first"), b.get("first")
        matched = bool(first and second and comparable(first["tcp"], first["base"], second["tcp"], second["base"]))
        optical = bool(a.get("optical") and b.get("optical"))
        both_closed = bool(a.get("native_ramp") and b.get("native_ramp"))
        contacts = [a["contact"], b["contact"]]
        physical_contrast = matched and optical and both_closed and None not in contacts and contacts[0] != contacts[1]
        optical_preferred = (min((a, b), key=lambda q: abs(q["optical_offset_m"])) if optical else None)
        contrasts = dict(tree=key[0], bias_m=key[1], repeat=key[2], mode=a["mode"], first_pair_matched=matched, both_optical=optical,
                         both_closed=both_closed, both_trims=[a["trim_m"], b["trim_m"]],
                         contact=contacts, retained=[a["loaded"], b["loaded"]], physical_contrast=physical_contrast,
                         attempts=[a["id"], b["id"]], optical_preferred=optical_preferred["id"] if optical_preferred else None,
                         optical_rank_missed=bool(physical_contrast and optical_preferred and not optical_preferred["contact"]))
        if first and second:
            contrasts["anchor_gap_m"], contrasts["anchor_gap_rad"] = pose_gap(first["tcp"], second["tcp"])
            contrasts["body_gap_m"], contrasts["body_gap_rad"] = pose_gap(first["base"], second["base"])
        comparisons.append(contrasts)
    return comparisons


def audit(root):
    roster = root / "roster.json"
    p = read(roster)
    if p["schema"] != study.SCHEMA:
        raise ValueError("Use the frozen pad tolerance roster")
    signed = p["inputs"] | fingerprints([Path(__file__), roster])
    rows = []
    with patch.object(native, "frames", frames):
        for r in p["cases"]:
            case = root / r["id"]
            result, inputs = native.episode(case, r)
            out = Path(result["run"])
            if (out / "harvest.json").is_file():
                inputs |= geometry(out / "scene", r)
            witness = physical(out, result)
            if witness:
                inputs |= fingerprints([out / "closure_link_packets.json"])
                if result["contact"] is None and ALL_PADS_FAILURE in (result["error"] or ""):
                    result["contact"] = False
            rows.append(result | dict(physical=witness))
            signed |= inputs
    comparisons = paired(rows)
    require_hashes(signed)
    save(root / "verified_tolerances.json", dict(schema=study.SCHEMA, inputs=signed, rows=rows,
         stages=Counter(r["stage"] for r in rows), comparisons=comparisons,
         scope="Ground truth is a recorded actuation outcome, not an input or a proxy. No orchard prevalence claim."))
    print(json.dumps(dict(comparisons=comparisons, outcomes=[{k: r.get(k) for k in (
        "id", "stage", "error", "optical", "contact", "loaded", "full")} for r in rows])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=lambda p: Path(p).resolve())
    audit(parser.parse_args().root)
