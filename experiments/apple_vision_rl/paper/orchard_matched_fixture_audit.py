"""Verify matched physical camera acquisitions before using them as action-value labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED, frame_receipt, permit, physical_scope
from .orchard_branch_view_design import stem_rays
from .orchard_canonical_observability import clean_stem_pixels
from .orchard_cylindrical_center import load_fit
from .orchard_fixture_feasibility import SIDES, STAGES
from .orchard_matched_fixture_capture import PROFILES, SCHEMA
from .orchard_matched_fixture_reissue import REVISION
from .orchard_stem_evidence_transport import read_camera, target_audit
from .stem_match_plan import TCP_MATCH_M, TCP_MATCH_RAD, pose_gap


AUDIT = "measured-crossed-branch-wrist-outcomes-v74"


def paired_depth(control, shifted, rays):
    original = read_camera(control)
    current = read_camera(shifted)
    shift, angle = pose_gap(original[1],current[1])
    if shift>TCP_MATCH_M or angle>TCP_MATCH_RAD:
        return dict(status="unmatched_view",shift_mm=shift*1000,angle_rad=angle)
    base, _ = clean_stem_pixels(original,rays)
    kept, _ = clean_stem_pixels(current,rays)
    blocked, _ = target_audit(original,current,rays)
    return dict(status="matched_view",shift_mm=shift*1000,angle_rad=angle,
                baseline_stem_rays=len(base),retained_stem_rays=len(kept),foreground_rays=len(blocked))


def audit(root,out):
    import torch

    torch.set_num_threads(2)
    source = root/"protocol.json"
    cfg = read(source)
    if cfg["schema"]!=SCHEMA or cfg.get("revision")!=REVISION:
        raise ValueError("Require the original measured capture revision")
    calibration = Path(cfg["optics"])
    signed = cfg["inputs"]|fingerprints([source,calibration,Path(__file__)])
    require_hashes(signed)
    optics = load_fit(calibration)
    cases, counts = [],Counter()
    for data in cfg["jobs"]:
        job = data["job"]
        d = root/job["id"]
        receipt = d.with_suffix(".json")
        observed = {}
        setup = None
        if receipt.is_file():
            run = read(receipt)
            if run["job"]!=job or data["qualification"]!="qualified":
                raise ValueError("The trial changed the enrolled tree or fixture authorization")
            require_hashes(run["inputs"])
            signed |= run["inputs"]|fingerprints([receipt])
            physical_scope(d,job,signed)
            if (d/"setup.json").is_file():
                setup = read(d/"setup.json")
                if (setup["site"],setup["tree"])!=(job["site"],job["tree"]):
                    raise ValueError("The original fruit or park changed")
            observed = {p:read(f) for p in PROFILES if (f:=d/p/"case.json").is_file()}
        phases = {}
        for profile in PROFILES:
            c = observed.get(profile,{})
            initial = None
            checks = {}
            eligible = data["qualification"]=="qualified"
            if c.get("initial"):
                wanted = data["profiles"].get(profile)
                pos = c.get("physical_fixture")
                if (profile=="natural" and pos is not None or profile!="natural" and (
                        not pos or max(pose_gap(pos,wanted["pose"]))>1e-6)):
                    raise ValueError("The measured Gazebo fixture is not the registered one")
                initial = frame_receipt(c["initial"],setup["origin"],setup["base"],signed)["path"]
            for role in SIDES:
                path = c.get("options",{}).get(role)
                status = c.get("status","not_attempted") if eligible else "not_qualified"
                detail = dict(status=status,useful=False,error=c.get("error"))
                if path:
                    if path not in signed or not initial:
                        raise ValueError("Option missing a signed route or original fixed-start image")
                    option = read(Path(path))
                    detail = {k:option.get(k) for k in ("status","frames","elapsed_s","error","return_error")}
                    if option["status"]==OBSERVED:
                        detail = permit(option,option["goals"],setup,optics,signed)
                    detail = detail|dict(source=path,plan_s=option.get("reserved_s"),goals=option["goals"])
                if profile!="natural" and detail["status"]==OBSERVED:
                    control = phases["natural"]["options"][role]
                    if control["status"]==OBSERVED:
                        rays = stem_rays(setup["stem_pose"][:3],Rotation.from_quat(setup["stem_pose"][3:]),
                                         setup["stem_length_m"])
                        detail["paired_depth"] = {
                            v:paired_depth(Path(control["frames"][v]["path"]),Path(detail["frames"][v]["path"]),rays)
                            for v in STAGES}
                checks[role] = detail
                counts[detail["status"]]+=1
                counts["useful"]+=bool(detail.get("useful"))
            phases[profile] = dict(initial=initial,options=checks,actual_fixture=c.get("physical_fixture"))
        cases.append(dict(tree=job["tree"],site=job["site"],split=job["split"],qualification=data["qualification"],
                          actual_setup=setup,conditions=phases))
    if sum(v for k,v in counts.items() if k!="useful")!=len(cfg["jobs"])*len(PROFILES)*len(SIDES):
        raise RuntimeError("One or more preassigned experimental attempts is missing")
    require_hashes(signed)
    save(out,dict(schema=AUDIT,inputs=signed,counts=counts,cases=cases,
         scope="Optical accuracy on match-checked open actions, never grasp or custody. Ray counts are "
               "in registered crops and can include repeated pixels. No future frame is a decision input."))
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output"):
        p.add_argument("--"+name,required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
