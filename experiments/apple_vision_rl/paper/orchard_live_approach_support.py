"""Use measured parked states to diagnose a zero-candidate terminal veto."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from . import orchard_capture_reserve_study as reserve, orchard_guarded_mobile as study
from . import terminal_view_online as online
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_harvest import matching_state
from .orchard_oblique_mobile import METHOD, out_path
from .orchard_single_terminal_path import NO_COMPARISON
from .stem_match_plan import pose_gap
from .stem_transport_data import FULL_M


SCHEMA = "same-midpoint-terminal-approach-support-v58"
FAILURE = "online_terminal_forecast_insufficient_actions"
COMPLETE = [1, 1, 1, 1]
OFFSETS = ((0., .1), (0., -.1), (.18, 0.), (-.18, 0.), (.36, .1), (-.36, .1),
           (.18, .2), (-.18, .2), (.36, .25), (-.36, .25), (.54, .1), (-.54, .1))


def offered(bank):
    main = [tuple(row["actual_angles"]) for row in bank]
    if not main or not all(len(a)==2 and all(math.isfinite(t) for t in a) for a in main):
        raise ValueError("Need the original finite fruit-relative directions")
    ref = main[0]
    extra = [(ref[0]+a,ref[1]+e) for a,e in OFFSETS]
    if not all(abs(a)<=1.2 and -.42<=e<=.25 for a,e in extra):
        raise ValueError("The fixed neighbourhood is outside the registered direction envelope")
    return [list(p) for p in extra if all(math.dist(p,a)>.02 for a in main)]


def freeze(source,out):
    protocol,report = source/"protocol.json",source/"audited/verified.json"
    p,q = read(protocol),read(report)
    if p["camera_reserve_schema"]!=reserve.SCHEMA or len(p["jobs"])!=2:
        raise ValueError("This diagnostic requires the two committed measured-reserve runs")
    original = {r["job"]["id"]:r for r in q["rows"]}
    signed = p["inputs"]|q["inputs"]|fingerprints([protocol,report,Path(__file__)])
    for j in p["jobs"]:
        path = out_path(j)/"harvest.json"
        h = read(path)["events"]
        stopped = unique(h,FAILURE)
        before = unique(h,"chain_candidate_verified")
        if (original[j["id"]]["error"]!=NO_COMPARISON or not stopped or len(stopped["records"])!=3 or
                any(r["labels"]!=[0,None,None,None] for r in stopped["records"]) or
                not original[j["id"]]["handoff"]["stroke"] or not before or before["labels"]!=COMPLETE):
            raise ValueError("The prior zero-direction case must be real and approached from a certified pregrasp")
        signed |= fingerprints([path])
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for i,j in enumerate(p["jobs"]):
        src = Path(j["branch"])
        here = out/j["id"]/src.name
        sub = Path(f"tree_{j['tree']:03d}")/METHOD
        (here/sub).mkdir(parents=True)
        c,h,t = here/"comparison.json",here/sub/"cohort.json",here/sub/"trial.json"
        save(c,read(src/c.name)|dict(inputs=signed,approach_support_schema=SCHEMA))
        save(h,read(src/sub/h.name))
        old_trial = read(src/sub/t.name)
        save(t,old_trial|dict(inputs=old_trial["inputs"]|fingerprints([c,h])))
        order = ["full_scene","planning_without_twig"][::(1 if i==0 else -1)]
        jobs.append(j|dict(branch=str(here),inputs=fingerprints([c,h,t]),diagnostic_order=order))
    save(out/"protocol.json",p|dict(inputs=signed,jobs=jobs,approach_support_schema=SCHEMA,
         scope="Guarded live midpoint; planning-only interventions after an unchanged original zero-direction veto. "
               "Never move an obstacle or execute a diagnostic path."))


def state_values(state):
    return dict(zip(state.joint_state.name,map(float,state.joint_state.position),strict=True))


def check_exact(checks,start,angle,method):
    checks.inspect_start(start)
    return dict(angle=angle,start_valid=bool(checks.start_valid),start_contacts=checks.start_contacts,
                **method(*angle))


def straight_query(owner,checks,start,frame):
    target = np.asarray(owner.target)+FULL_M*np.asarray(owner.direction)
    distance = float(np.linalg.norm(np.asarray(frame["tcp"][:3])-target))
    goal = [*target.tolist(),*map(float,owner.q)]
    row = dict(goal=goal,distance_m=distance,
               grasp_gap_m=float(np.linalg.norm(target-checks.grasp)),labels=[0,None,None,None])
    if not checks.start_valid or not .035<=distance<=.062 or row["grasp_gap_m"]>.0025:
        return row|dict(error="Actual open stroke does not join the existing at-stem pose")
    try:
        at_grasp = checks.cartesian(start,target,owner.q)
    except RuntimeError as error:
        # The native driver may import ChainChecks through the short `paper` package.
        # Record either planner's RuntimeError as a veto; this path never commands motion.
        return row|dict(error=str(error),error_type=type(error).__name__)
    return row|checks.check_current_grasp(at_grasp)|dict(final_joints=state_values(at_grasp))


def actual_twig(arm,ident):
    from gazebo_msgs.srv import GetEntityState
    from task_vla_rollout import quaternion, xyz

    got = arm.call("/gazebo/get_entity_state",GetEntityState,
                   GetEntityState.Request(name=ident,reference_frame="world"))
    if not got.success:
        raise RuntimeError("Missing actual physical fixture for planning-only contrast")
    return [*xyz(got.state.pose.position),*quaternion(got.state.pose.orientation)]


@contextmanager
def mask_one_planning_object(oracle,name):
    from moveit_msgs.msg import CollisionObject, PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene
    from rclpy.serialization import serialize_message

    def items():
        request = GetPlanningScene.Request(components=PlanningSceneComponents(
            components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))
        result = oracle.call("/get_planning_scene",GetPlanningScene,request)
        return {p.id:p for p in result.scene.world.collision_objects}
    original = items()
    twig = original[name]
    fingerprint = {k:serialize_message(v) for k,v in original.items()}
    try:
        oracle.apply(world=[CollisionObject(id=name,header=twig.header,operation=CollisionObject.REMOVE)])
        if set(items())!=set(original)-{name}:
            raise RuntimeError("Changed more than the nominated test fixture")
        yield
    finally:
        oracle.apply(world=[twig])
        snapshot = items()
        if snapshot.keys()!=fingerprint.keys() or any(serialize_message(v)!=fingerprint[k] for k,v in snapshot.items()):
            raise RuntimeError("The private planning objects were not exactly restored")


def survey(owner,job,original,observed):
    arm = owner.arm
    h = arm.report["events"]
    zero = unique(h,FAILURE)
    fixture = unique(h,"guarded_handoff_fixture")
    stroke = unique(h,"guarded_handoff_open_stroke")
    checks = owner.paper_chain.checks
    bank = zero["records"] if zero else []
    if (not stroke or not fixture or len(bank)!=len(observed) or not bank or
            any(q["complete"] for q in bank) or owner.close_stamp is not None or owner.recording or
            not arm.parking_engaged or arm.report.get("held_fruit") or owner.phase!="pregrasp"):
        return
    start = checks.start
    frame = owner.frame(owner.approach_frame)
    park = arm.wait_observation()["base_in_world"]
    if (not matching_state(start,arm.state()) or pose_gap(frame["tcp"],owner.current())[0]>.001 or
            pose_gap(frame["base"],park)[0]>.004):
        raise RuntimeError("This diagnosis needs the measured original zero-bank midpoint")
    for chosen,replay in zip(bank,observed,strict=True):
        if chosen["actual_angles"]!=replay["angle"] or chosen["labels"]!=replay["labels"]:
            raise RuntimeError("The recorded direction result does not reproduce the original veto")
    ident = fixture["fixture_name"]
    body = actual_twig(arm,ident)
    if max(pose_gap(fixture["actual"],body))>1e-6 or not checks.has_world_object(ident):
        raise RuntimeError("The actual and planning fixtures do not agree")
    tick = time.monotonic()
    data = dict(model=owner.model,frame=fingerprints([frame["path"]]),stamp=frame["stamp"],base=park,
                joints=state_values(start),actual_tcp=frame["tcp"],fixture=ident,physical_twig_before=body,
                original=observed,queries={},neighbourhood=[],order=job["diagnostic_order"],authority=False)
    angles = [p["actual_angles"] for p in bank]

    def each():
        queries = [check_exact(checks,start,angle,original) for angle in angles]
        return dict(official=queries,straight=straight_query(owner,checks,start,frame))

    try:
        for label in data["order"]:
            if label=="full_scene":
                data["queries"][label] = each()
            else:
                with mask_one_planning_object(checks,ident):
                    data["queries"][label] = each()
        for angle in offered(bank):
            data["neighbourhood"].append(check_exact(checks,start,angle,original))
    finally:
        data["wall_sec"] = time.monotonic()-tick
        data["physical_twig_after"] = actual_twig(arm,ident)
        data["restored"] = checks.has_world_object(ident)
        data["stationary"] = (arm.parking_engaged and matching_state(start,arm.state()) and
                              pose_gap(owner.current(),frame["tcp"])[0]<=.001 and
                              pose_gap(arm.wait_observation()["base_in_world"],park)[0]<=.004)
        record = owner.directory/"terminal_support.json"
        save(record,data)
        arm.event("orchard_terminal_support_diagnostic",record=str(record),inputs=fingerprints([record]),
                  motion_authority=False,restored=data["restored"],stationary=data["stationary"])


@contextmanager
def install(job):
    previous = online.attach

    def attach(*args,**kwargs):
        class Receipt(previous(*args,**kwargs)):
            def sniff(self):
                checks = self.paper_chain.checks
                original = checks.check
                receipts = []

                def exact(azimuth,elevation):
                    result = original(azimuth,elevation)
                    receipts.append(dict(angle=[azimuth,elevation],start_valid=bool(checks.start_valid),
                                         start_contacts=checks.start_contacts,**result))
                    return result

                checks.check = exact
                try:
                    return super().sniff()
                except RuntimeError as error:
                    if str(error)==NO_COMPARISON:
                        survey(self,job,original,receipts)
                    raise
                finally:
                    checks.check = original

        return Receipt

    online.attach = attach
    try:
        yield
    finally:
        online.attach = previous


def run(root,ident):
    p = read(root/"protocol.json")
    j, = [k for k in p["jobs"] if k["id"]==ident]
    if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1") or
            p["approach_support_schema"]!=SCHEMA):
        raise RuntimeError("Only the private, declared simulation may run this diagnosis")
    with install(j):
        reserve.run(root,ident)


def audit(root,out):
    p = read(root/"protocol.json")
    source = root/"protocol.json"
    require_hashes(p["inputs"])
    rows,signed = [],p["inputs"]|fingerprints([source,Path(__file__)])
    for j in p["jobs"]:
        run = out_path(j)
        h = run/"harvest.json"
        end = run.with_suffix(".exit.json")
        signed |= fingerprints([end])
        if not h.is_file():
            rows.append(dict(id=j["id"],outcome="no harvest trace"))
            continue
        e = read(h)["events"]
        failure = unique(e,FAILURE)
        receipt = unique(e,"orchard_terminal_support_diagnostic")
        signed |= fingerprints([h])
        if receipt is None:
            rows.append(dict(id=j["id"],outcome=unique(e,"failed")))
            continue
        require_hashes(receipt["inputs"])
        if Path(receipt["record"])!=run/"whole_task/terminal_support.json":
            raise ValueError("Unexpected diagnostic receipt location")
        row = read(Path(receipt["record"]))
        path, = row["frame"]
        optical = unique(e,"native_optical_joint_sync",frame=path,accepted=True)
        if (not optical or optical["sha256"]!=row["frame"][path] or row["stamp"]!=optical["depth_stamp_ns"] or
                row["authority"] or receipt["motion_authority"] or not row["stationary"] or not row["restored"] or
                not failure or failure["sim_time"]>receipt["sim_time"] or row["order"]!=j["diagnostic_order"] or
                max(pose_gap(row["physical_twig_before"],row["physical_twig_after"]))>1e-6 or
                any(t["event"]=="motion_execution_started" and t["sim_time"]>failure["sim_time"] for t in e)):
            raise ValueError("Planning-only stage altered the live robot, clock, source frame or object")
        require_hashes(row["frame"])
        with np.load(path,allow_pickle=False) as f:
            raw = dict(zip(f["joint_names"].tolist(),f["joint_positions"].tolist(),strict=True))
            if (raw.keys()!=row["joints"].keys() or any(abs(q-row["joints"][k])>(.0004 if "finger" in k else .02)
                                                      for k,q in raw.items()) or
                    pose_gap(f["base_in_world"],row["base"])[0]>.004 or
                    max(pose_gap(f["tcp_in_base"],row["actual_tcp"]))>1e-7):
                raise ValueError("The planner starts do not match the verified camera pose")
        angles = [p["actual_angles"] for p in failure["records"]]
        if ([r["angle"] for r in row["original"]]!=angles or
                [r["labels"] for r in row["original"]]!=[p["labels"] for p in failure["records"]] or
                set(row["queries"])!=set(row["order"]) or
                any([x["angle"] for x in p["official"]]!=angles for p in row["queries"].values()) or
                [x["angle"] for x in row["neighbourhood"]]!=offered(failure["records"])):
            raise ValueError("Unequal or unmatched diagnostic direction banks")
        signed |= receipt["inputs"]|row["frame"]
        rows.append(dict(id=j["id"],outcome="diagnosed",receipt=receipt["record"],original=row["original"],
                         queries=row["queries"],neighbourhood=row["neighbourhood"]))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"support_verified.json",dict(rows=rows,inputs=signed,scope=p["scope"]))
    print(json.dumps([dict(id=r["id"],phase=r["outcome"],full=[x["angle"] for x in r.get("neighbourhood",[])
                                                                if x["labels"]==COMPLETE]) for r in rows]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda x:Path(x).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.root)
    elif a.command=="batch":
        study.__spec__ = __spec__
        study.batch(a.root)
    elif a.command=="run":
        run(a.root,a.job)
    else:
        audit(a.root,a.output)
