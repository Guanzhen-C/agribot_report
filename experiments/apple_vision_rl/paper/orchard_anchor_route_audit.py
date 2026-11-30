"""Audit physically observed anchor routes and independently measured centering error."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .adaptive_stem_views import MIN_PAIR_M, choose_pair
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M, OPEN_M
from .joint_stations import read, save
from .orchard_anchor_route_bank import MENU, PROFILES, SCHEMA, T_SIM_NS, T_WALL_NS, routes
from .orchard_branch_view_design import stem_rays
from .orchard_canonical_observability import clean_stem_pixels, read_camera
from .orchard_cylindrical_center import load_fit, mapped
from .stem_axis import jaw_intercept, stem_in_shell
from .stem_match_plan import comparable, pose_gap
from .stem_transport import frame_transform
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import sensed

from parked_scene import TCP


VERIFIED = "common-open-terminal-anchor-route-evidence-v68"
ERROR_M = .0004
OBSERVED = "measured"
UNAVAILABLE = ("planner_rejected", "budget_rejected")
STAGES = ("first","second","terminal")


def frame_receipt(obs, goal, base, signed):
    path = Path(obs["path"])
    expect = {str(path):obs["sha256"]}
    require_hashes(expect)
    signed.update(expect)
    with np.load(path,allow_pickle=False) as f:
        d, f0, rgb, joint = (int(f[k]) for k in ("depth_ns","overview_ns","wrist_rgb_ns","joint_ns"))
        if ([d,f0]!=obs["matched_ns"] or min(d,f0,rgb,joint)<=0 or abs(d-rgb)>65_000_000 or
                not 0<=d-joint<=110_000_000 or np.max(np.abs(f["joints"][-2:]-OPEN_M))>.0004 or
                not comparable(f["tcp_in_base"],f["base_in_world"],goal,base)):
            raise ValueError("Raw frame is not a fresh open-jaw exposure at the checked pose")
    return rgbd(path)


def stand_off(camera, command, base):
    p = frame_transform(TCP,command,base,camera["tcp"],camera["base"])
    return float(p[2]-TCP[2])


def readout(observed, setup, optics):
    early, cutoff, late = optics
    dist = [stand_off(q,setup["terminal"],setup["base"]) for q in observed[:2]]
    if any(not .018<=d<=.087 for d in dist):
        return dict(valid=False,reason="anchor lies outside calibrated approach range"), dist
    first = mapped([input_only(v,d) for v,d in zip(observed[:2],dist,strict=True)],early,cutoff)
    final, = mapped([input_only(observed[-1],None)],*late)
    axes = [sensed(q,cutoff) for q in first]
    result = choose_pair(axes,final)
    return result | dict(usable_anchors=sum(a is not None for a in axes)), dist


def permit(option, goals, setup, optics, signed):
    if not np.allclose(option["goals"],goals,atol=1e-9,rtol=0):
        raise ValueError("The recorded plan addresses a different wrist route")
    if not option.get("returned") or option["reached_legs"]!=4:
        raise ValueError("The observation did not restore the common starting state")
    if max(pose_gap(option["restored_pose"],setup["origin"]))>.012:
        raise ValueError("The recorded return is not from the held-out candidate pose")
    if pose_gap(option["restored_pose"],setup["origin"])[0]>.0015:
        raise ValueError("The return changed the next alternative's wrist origin")
    raw = [frame_receipt(option["frames"][s],g,setup["base"],signed)
           for s,g in zip(STAGES,goals[:3],strict=True)]
    t = [q["stamp"] for q in raw]
    if (not option["begin_ns"]<t[0]<t[1]<t[2] or option["frame_end_ns"]!=max(
            option["frames"]["terminal"]["matched_ns"]) or option["frame_end_ns"]-option["begin_ns"]>T_SIM_NS or
            abs(option["elapsed_s"]-(option["frame_end_ns"]-option["begin_ns"])*1e-9)>1e-8 or
            option["elapsed_wall_s"]*1e9>T_WALL_NS or pose_gap(raw[0]["tcp"],raw[1]["tcp"])[0]<MIN_PAIR_M):
        raise ValueError("The measured time and inter-view spacing do not certify two different anchors")
    native = option["truth_at_terminal"]
    dx, dq = pose_gap(native,setup["stem_pose"])
    if dx>.001 or dq>.015:
        raise ValueError("The observed stem moved between the matched views")
    original = stem_in_shell(native,setup["stem_length_m"],raw[2]["tcp"],raw[2]["base"])
    truth = jaw_intercept(original)
    estimate, dist = readout(raw,setup,optics)
    error = abs(estimate["offset_m"]-truth) if estimate["valid"] else None
    rays = stem_rays(native[:3],Rotation.from_quat(native[3:]),setup["stem_length_m"])
    support = [len(clean_stem_pixels(read_camera(Path(v["path"])),rays)[0]) for v in raw]
    return dict(status=OBSERVED,ground_truth_mm=1000*truth,estimate=estimate,depth_support=support,
                view_standoff_m=dist,abs_lateral_error_mm=1000*error if error is not None else None,
                useful=bool(error is not None and error<=ERROR_M),frames=option["frames"],
                elapsed_s=option["elapsed_s"],elapsed_wall_s=option["elapsed_wall_s"])


def physical_scope(directory, job, signed):
    path = directory/"scene/rdk/mission.json"
    h = directory/"harvest.json"
    arm = directory/"arm_commands.jsonl"
    if not path.exists():
        return
    m = read(path)
    signed.update(fingerprints([path,*[f for f in (h,arm) if f.is_file()]]))
    if (m["paper_target_site"]!=job["site"] or m["can_required_for_motion"] or m["hpm6750_enabled"]):
        raise ValueError("This was not the registered test fruit on an isolated software-only station")
    if h.is_file():
        q = read(h)
        if q["harvested"] or any(e["event"] in {"stem_contacts_confirmed","stem_detached_from_tree"} for e in q["events"]):
            raise ValueError("The research probe unexpectedly manipulated the fruit")
    if arm.is_file():
        with arm.open() as f:
            for line in f:
                cmd = json.loads(line)
                if (len(cmd["joint_names"])==8 and np.allclose(cmd["positions"][-1][-2:],CLOSE_M,atol=1e-8,rtol=0)):
                    raise ValueError("An observational route sent a closure command")


def audit(root, optics_path, output):
    import torch

    torch.set_num_threads(2)
    lock = root/"protocol.json"
    protocol, f = read(lock),read(optics_path)
    if protocol["schema"]!=SCHEMA:
        raise ValueError("Expected the original independent anchor route protocol")
    signed = protocol["inputs"]|f["plan"]|fingerprints([lock,optics_path,Path(__file__)])
    require_hashes(signed)
    optics = load_fit(optics_path)
    rows, counts = [], Counter()
    for job in protocol["jobs"]:
        d = root/job["id"]
        report = root/"attempts"/(job["id"]+".json")
        charts, setup = {}, None
        if report.exists():
            r = read(report)
            if r["job"]!=job:
                raise ValueError("Park, fold or option order changed from registration")
            require_hashes(r["inputs"])
            signed |= r["inputs"]|fingerprints([report])
            physical_scope(d,job,signed)
            charts = {Path(p).parent.name:read(Path(p)) for p in r["cases"]}
            if (d/"setup.json").is_file():
                setup = read(d/"setup.json")
                if (setup["tree"],setup["site"])!=(job["tree"],job["site"]):
                    raise ValueError("Receipt belongs to a different tree")
        for profile in job["profiles"]:
            identity = {k:job[k] for k in ("tree","site","split","mechanism_pilot")}
            options = {}
            if profile not in charts or not charts[profile].get("initial"):
                for name in MENU:
                    options[name] = dict(status=(charts.get(profile) or {}).get("status","not_run"))
                counts.update(o["status"] for o in options.values())
                rows.append(identity | dict(profile=profile,options=options,initial=None))
                continue
            c = charts[profile]
            design = setup["branch_design"]["proposals"]
            if (profile=="natural" and c["physical_fixture"] is not None or
                    profile!="natural" and max(pose_gap(c["physical_fixture"],design[profile]["pose"]))>1e-6):
                raise ValueError("Measured occluder does not belong to the preassigned stratum")
            recorded = frame_receipt(c["initial"],setup["origin"],setup["base"],signed)
            menu = routes(setup["origin"],setup["terminal"])
            for name in MENU:
                if name not in c["options"]:
                    options[name] = dict(status="not_run")
                    continue
                op = Path(c["options"][name])
                if str(op) not in signed:
                    raise ValueError("The sampled option has no original acquisition receipt")
                z = read(op)
                result = permit(z,menu[name],setup,optics,signed) if z["status"]==OBSERVED else {
                    k:z[k] for k in ("status","error") if k in z}
                durations = z.get("reserved_s")
                options[name] = result | dict(source=str(op),plan_s=durations,goal=menu[name])
            counts.update(o["status"] for o in options.values())
            counts["useful"] += sum(o.get("useful",False) for o in options.values())
            rows.append(identity | dict(profile=profile,initial=recorded["path"],origin=setup["origin"],
                         terminal=setup["terminal"],base=setup["base"],options=options))
    require_hashes(signed)
    if len(rows)!=len(protocol["jobs"])*len(PROFILES):
        raise ValueError("Preserve all assigned combinations, including aborts")
    save(output,dict(schema=VERIFIED,inputs=signed,groups=protocol["groups"],rows=rows,counts=counts,
                     scope="Collision-checked same-open-terminal observation, not a close, grasp or drive. "
                           "Physical stem pose and ray support are analysis targets only."))
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","optics","output"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    audit(a.root,a.optics,a.output)
