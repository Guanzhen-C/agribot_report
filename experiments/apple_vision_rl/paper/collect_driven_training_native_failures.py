"""Record original training-tree approaches with the exact driven VLA runtime."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from . import full_orchard_native_vla as mobile, resampled_native_route as runtime
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .orchard_physical_pick import witnessed_reference
from .register_latest_policy_handoffs import external_contact
from .route_vla_stop import recorded_commands,verify_publications
from .seal_vla_multi_stop_holdout import NAV_FIELDS


SCHEMA = "original-driven-training-tree-native-diagnostic-v1"


def keep_only(original,site):
    """Keep canonical waypoint legs and the one existing ingress/rejoin chain."""
    spec = {k:original[k] for k in ("schema","full_map","source","start","fixed_waypoints","pass_order","local_only")}
    captured, legs, predecessor = [],[],None
    for old in original["legs"]:
        passes = old["passes"]
        goal = [spec["fixed_waypoints"][i-1] for i in passes]
        pickup = old["harvest"]
        chosen = {k:v for k,v in pickup.items() if k in NAV_FIELDS} if pickup and site in pickup["sites"] else None
        if not goal and chosen is None:
            continue
        if predecessor is not None:
            goal.insert(0,predecessor)
        predecessor = None
        if chosen:
            chosen["sites"] = [site]
            captured.append(chosen)
            if "lead_in" in chosen:
                goal.append(chosen["lead_in"])
            if not goal or goal[-1]!=chosen["pose"]:
                goal.append(chosen["pose"])
            predecessor = chosen.get("rejoin")
        legs.append(dict(goals=goal,passes=passes,harvest=chosen))
    if len(captured)!=1 or predecessor is not None or [n for leg in legs for n in leg["passes"]]!=list(range(1,24)):
        raise ValueError("The derived training run must keep all original waypoints and exactly one original stop")
    return spec|dict(legs=legs,unload_mode=None),captured[0]


def register(a):
    corpus, roster = map(read,(a.admission,a.manifest))
    archive = read(a.teacher_registry)
    train = {(r["site"],r["tree"]) for r in roster["rows"] if r["split"]=="train"}
    excluded = set(archive["excluded"])|{r["tree"] for r in roster["rows"] if r["split"]!="train"}
    nominal, = (r for r in corpus["recordings"] if r["site"]==a.site and
                not r.get("measured_xy_shift_m") and Path(r["proof"]).name=="verified_stow_to_tray.json")
    if nominal["tree"] in excluded or (nominal["site"],nominal["tree"]) not in train:
        raise ValueError("The driven diagnostic is training-only and may not use reserved fruit")
    source = Path(nominal["proof"])
    proof = read(source)
    ref = Path(proof["reference"])
    old = ref.parents[2]/"capture_protocol.json"
    raw_plan = Path(read(old)["plan"])
    confirmed = witnessed_reference(ref,a.bench)
    full,sites = mobile.route.load_plan(raw_plan,allow_unloading=True)
    spec,pick = keep_only(full,a.site)
    if a.site not in sites or not np.allclose(proof["park"],confirmed["park"],rtol=0.,atol=1.e-6):
        raise ValueError("Do not replace the independently measured teacher pose")
    # Re-drive the historical requested pose, not a spawn at its measured arrival.
    arrival = read(ref).get("parking_review") or {}
    nominal_error = math.dist(pick["pose"][:2],confirmed["park"][:2])
    yaw_error = abs(math.remainder(pick["pose"][2]-confirmed["park"][2],math.tau))
    if arrival:
        if (not np.allclose(arrival["actual_pose"],confirmed["park"],rtol=0.,atol=1.e-6) or
                not math.isclose(arrival["nominal_error_m"],nominal_error,abs_tol=1.e-6) or
                not math.isclose(arrival["nominal_yaw_error_rad"],yaw_error,abs_tol=1.e-6)):
            raise ValueError("Archived requested and measured parking geometry do not match the navigation receipt")
    else:
        stock = read(Path(full["source"])/"rdk/mission.json")
        if nominal_error>stock["pickup_position_tolerance_m"] or yaw_error>stock["pickup_yaw_tolerance_rad"]:
            raise ValueError("The original parking receipt did not certify this station")
    data = (corpus["inputs"],archive["inputs"],confirmed["inputs"],proof["signed"],full["inputs"])
    pins = fingerprints([a.admission,a.manifest,a.teacher_registry,a.bench,a.observer,source,old,raw_plan,Path(__file__)])
    for group in data:
        if any(pins[k]!=group[k] for k in group.keys()&pins.keys()):
            raise ValueError("The archived route and physical geometry disagree")
        pins |= group
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    plan = a.output/"capture_pass.json"
    save(plan,spec|dict(inputs=pins,training_driven=SCHEMA,
                        scope="Training-only driven stop on all 23 original waypoints. No teacher arm command."))
    _,sites = mobile.route.load_plan(plan)
    if sites!=[a.site]:
        raise ValueError("Unexpected scope change to the derived route")
    save(a.output/"registration.json",dict(schema=SCHEMA,site=a.site,tree=nominal["tree"],
        observer=str(a.observer),plan=str(plan),nominal=str(source),requested_park=pick["pose"],
        previous_actual_park=confirmed["park"],inputs=pins|fingerprints([plan])))
    print(json.dumps(dict(site=a.site,tree=nominal["tree"],approach_fixed_waypoints=next(
        sum(len(q["passes"]) for q in spec["legs"][:i+1]) for i,q in enumerate(spec["legs"]) if q["harvest"]))),flush=True)


def audit(a,reg):
    episode = a.output/"episodes"/reg["site"]
    terminal, trace, log = map(Path,(episode/"route_stop_result.json",a.output/"native_gripper_contact.jsonl",
                                  a.output/"arm_commands.jsonl"))
    if not terminal.is_file():
        return
    status = read(terminal)
    logs = recorded_commands(log)
    observed = recorded_commands(trace)
    if not observed:
        raise ValueError("The same contact observer must see the real closed-loop start")
    contact = external_contact(observed)
    files = sorted(episode.glob("chunk_????.json"))
    chunks = [read(f) for f in files]
    finished = [(f,c) for f,c in zip(files,chunks,strict=True) if c.get("finished") and c.get("issued")]
    stamps = [c["execution"]["published_ns"] for _,c in finished]
    corresponding = [r for r in logs if r["sim_time_ns"] in stamps]
    issued = verify_publications([c for _,c in finished],corresponding)
    if issued!=status["issued_chunks"]:
        raise ValueError("Cannot count a motion that was not actually published and measured")
    rows, pins = [], reg["inputs"]|fingerprints([terminal,trace,log,Path(__file__),a.output/"capture_protocol.json"])
    for source,summary in finished:
        packet = source.with_suffix(".npz")
        with np.load(packet,allow_pickle=False) as data:
            measured = float(data["measured"][7])
            stamp = int(data["sampled_ns"])
        raw = episode/"panorama_sources"/f"{stamp}.npz"
        if not raw.is_file() or stamp!=summary["stamp_ns"]:
            raise ValueError("The recorded native observation and its actual camera rays disagree")
        rows.append(dict(packet=str(packet),stamp_ns=stamp,aperture_m=measured,
                         low_before_any_observed_contact=(measured<=.008 and (contact is None or stamp<contact-150_000_000))))
        pins |= fingerprints([source,packet,raw])
    require_hashes(pins)
    result = dict(site=reg["site"],tree=reg["tree"],issued=issued,status=status["status"],
                  low_before_contact=sum(r["low_before_any_observed_contact"] for r in rows),
                  min_gap_mm=1000.*min((r["aperture_m"] for r in rows),default=.0178),first_external_contact_ns=contact)
    save(a.output/"driven_training_feedback.json",dict(schema=SCHEMA,result=result,records=rows,inputs=pins,
         scope="Original closed-loop actuator and perception evidence after navigation. An empty pinch is not inferred from an unexecuted proposal."))
    print(json.dumps(result),flush=True)


def live(a):
    reg = read(a.registration)
    if reg["schema"]!=SCHEMA or Path(reg["plan"])!=a.plan:
        raise ValueError("The original frozen training scope is required before running")
    require_hashes(reg["inputs"])
    observer = Path(reg["observer"])
    previous = mobile.prepare_panorama
    old = mobile.route.save

    def witnessed(scene, stem, stiffness):
        previous(scene,stem,stiffness)
        world = scene/"world.sdf"
        tree = ET.parse(world)
        plugin = ET.SubElement(tree.getroot().find("world"),"plugin",name="apple_research_gripper_observer",filename=str(observer))
        ET.SubElement(plugin,"trace").text = str(a.output/"native_gripper_contact.jsonl")
        tree.write(world,encoding="utf-8")

    def write(path,data):
        if path.name=="capture_protocol.json":
            data = data|dict(training_driven_scope=SCHEMA,input_coordinates=False,
                inputs=data["inputs"]|fingerprints([a.registration,observer,Path(__file__)]))
        return old(path,data)

    with patch.object(mobile,"prepare_panorama",witnessed), patch.object(mobile.route,"save",write):
        if a.stage_only:
            mobile.run(a)
            return
        try:
            runtime.run(a)
        finally:
            audit(a,reg)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    freeze, start = modes.add_parser("register"),modes.add_parser("run")
    for sub, names in ((freeze,("admission","manifest","teacher-registry","bench","observer","output")),
                       (start,("registration","plan","wood","bench","fit","fixed-plugin","output"))):
        for k in names:
            sub.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    freeze.add_argument("--site", required=True)
    start.add_argument("--chunks",type=int,choices=range(1,129),default=100)
    start.add_argument("--stage-only",action="store_true")
    a=p.parse_args()
    (register if a.mode=="register" else live)(a)
