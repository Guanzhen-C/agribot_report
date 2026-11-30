"""A no-ranking handoff for one fully certified terminal direction in private Gazebo."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_pre_exposure_schedule as sequence, terminal_view_online as online
from .approach_capture import fingerprints
from .heldout_results import unique
from .orchard_depth_parallax_policy import TIME_PRICE
from .orchard_guarded_anchor_schedule import FORWARD_SAMPLE_M, along_ray, predicted_cost
from .orchard_guarded_handoff import ACTION_SOURCE
from .orchard_pose_conditioned_capture import MOTION_ERRORS
from .stem_match_plan import pose_gap
from .stem_transport_capture import MID_M
from .stem_transport_data import FULL_M


NO_COMPARISON = "Need at least two live legal directions to test the learned action selector"
AUTHORITY = "sole_fully_certified_terminal_direction"
# The ranked schedule wraps `plans` with a one-decision telemetry event. Here we
# evaluate whole alternative view/terminal sequences and record all of them ourselves.
PLAN = sequence.plans


def sole(records):
    indices = [q["index"] for q in records]
    if len(set(indices))!=len(indices):
        raise ValueError("The live terminal bank contains duplicate directions")
    candidates = [q for q in records if q.get("complete") and q.get("labels")==[1]*4 and "features" in q]
    return candidates[0] if len(candidates)==1 and len(records)>=2 else None


def admit(owner, arms, case, observed, midpoint):
    from agribot_hil_apple.harvest import pose
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import plan_duration

    arm = owner.arm
    base, initial, tcp, canon, axis, grasp = arms
    view = observed["records"][-1]
    side = owner.frame((case["step"],"_guarded_view_1",view["wrist_ns"],view["overview_ns"]))
    if side["path"]!=view["raw"]:
        raise RuntimeError("The side sightline must be the already measured physical observation")
    offered = {}
    if owner.anchor(midpoint,FULL_M-MID_M) is not None:
        forward = tcp.copy()
        forward[:3] += FORWARD_SAMPLE_M*axis
        offered["visible_midpoint_forward"] = (midpoint,[tcp,forward])
    shifted = along_ray(side["tcp"],canon,axis)
    if shifted is not None:
        offered["preserve_selected_sightline"] = (side,shifted)

    rows, motions = {},{}
    choice = case["direction"]
    # The common planner only uses this numeric slot for ordering. For one direction
    # it is neutral and never attributed to the learned forecast or written there.
    candidate = choice|dict(learned_score=0.)
    for label,(reference,goals) in offered.items():
        row = dict(goals=[q.tolist() for q in goals],source=reference["path"],result="planning_veto")
        rows[label] = row
        state,legs = initial,[]
        try:
            for i,goal in enumerate(goals):
                stroke = (None if i==0 and max(pose_gap(tcp,goal))<1e-8 else
                          arm.cartesian(state,pose(goal[:3],goal[3:])))
                legs.append((stroke,state,goal))
                if stroke is not None:
                    state = finish_state(stroke,state)
            first = 0. if legs[0][0] is None else plan_duration(legs[0][0])
            second = plan_duration(legs[1][0])
            blocked = predicted_cost(reference,goals,grasp,base)
            checked,motion = PLAN(owner,state,second,base,[candidate])
            row.update(blocked=blocked,first_s=first,second_s=second,choices=checked,
                       result="sequence_veto" if motion is None else "admitted")
        except MOTION_ERRORS as error:
            row["error"] = str(error)
            continue
        if motion is not None:
            row["value"] = 1.-blocked-TIME_PRICE*(first+motion.receipt["remaining_s"])
            row["selected_chain"] = motion.receipt
            motions[label] = (legs,state,motion)
    name = best(rows)
    arm.event("guarded_fresh_anchor_plan",model=owner.model,view=observed["label"],chosen=name,
              nominal=canon.tolist(),body=base,options=rows,terminal_authority=AUTHORITY)
    if name is None:
        raise RuntimeError("Neither fresh view sequence preserves the sole certified path and horizon")
    return rows[name],motions[name]


def best(rows):
    return max((k for k,v in rows.items() if v["result"]=="admitted"),
               key=lambda k:(rows[k]["value"],k=="visible_midpoint_forward"),default=None)


def observe_and_advance(owner, canonical, midpoint, case, observed):
    from .adaptive_stem_views import MIN_PAIR_M
    from .orchard_deadline_harvest import DISPLACEMENT_S, MAX_AGE_NS, TERMINAL_S, contact_budget, matching_state

    arm = owner.arm
    body = arm.wait_observation()["base_in_world"]
    actual = owner.current()
    axis = np.asarray(owner.direction,dtype=float)
    canon = np.r_[owner.target,owner.q]
    grasp = canon[:3]+FULL_M*axis
    if (pose_gap(actual,midpoint["tcp"])[0]>.001 or pose_gap(body,midpoint["base"])[0]>.004 or
            pose_gap(body,canonical["base"])[0]>.004 or pose_gap(actual,[*(canon[:3]+MID_M*axis),*canon[3:]])[0]>.0025):
        raise RuntimeError("Sole-path planning requires the same measured and settled midpoint")
    initial = arm.state()
    r,(legs,end,motion) = admit(owner,(body,initial,actual,canon,axis,grasp),case,observed,midpoint)
    if (not matching_state(initial,arm.state()) or pose_gap(midpoint["tcp"],owner.current())[0]>.001 or
            pose_gap(body,arm.wait_observation()["base_in_world"])[0]>.004 or not arm.parking_engaged or
            not owner.paper_chain.checks.has_world_object(owner.branch_fixture)):
        raise RuntimeError("The checked physical scene moved before landmark execution")
    tick = arm.get_clock().now().nanoseconds
    arm.event("orchard_pre_exposure_schedule",model=owner.model,time_ns=tick,max_age_ns=MAX_AGE_NS,
              preview_margin_s=sequence.PREVIEW_MARGIN_S,source_choice=case["direction"]["index"],
              provisional_second_s=r["second_s"],forecasts=r["choices"],chosen=motion.receipt,
              rank_source=AUTHORITY)
    switch_s,advance_s = (motion.receipt[k] for k in ("switch_s","advance_s"))
    arm.event("advance_direction_rechecked",model=owner.model,angle=motion.angle,direction=motion.direction,
              proof=motion.proof,prior_frame=midpoint["path"],prior_stamp_ns=midpoint["stamp"],vla_step=case["step"],
              start_joints=list(end.joint_state.position),timing="before either fresh landmark exposure")
    arm.event("orchard_contact_plan_ready",model=owner.model,switch_s=switch_s,advance_s=advance_s,
              minimum_observation_spacing_m=MIN_PAIR_M)
    pair = []
    for i,(route,state,goal) in enumerate(legs):
        if i:
            budget = contact_budget([pair[0]["stamp"]],arm.get_clock().now().nanoseconds,motion.receipt["remaining_s"])
            arm.event("orchard_second_view_budget",first_anchor_ns=pair[0]["stamp"],available_s=budget["available_s"],
                      remaining_work_s=budget["remaining_work_s"],admitted=budget["admitted"])
            if not budget["admitted"]:
                raise RuntimeError("The second view and remaining contact chain exceed the original deadline")
        if route is not None:
            owner._move_checked(route,state,goal[:3],goal[3:],body)
        k,_,w,o = owner.approach_frame
        owner.observe(k,f"_deadline_canonical_{i}",after=(w,o))
        sample = owner.frame(owner.approach_frame)
        pos,ang = pose_gap(sample["tcp"],goal)
        sight = Rotation.from_quat(sample["tcp"][3:]).apply([0.,0.,1.])
        distance = float((grasp-np.array(sample["tcp"][:3]))@sight)
        if (pos>.0015 or ang>.012 or pose_gap(sample["base"],body)[0]>.004 or
                not .018<=distance<=.087 or sample["stamp"]<=tick):
            raise RuntimeError("The fresh landmark disagrees with its checked camera pose and clock")
        anchor = owner.anchor(sample,distance)
        arm.event("guarded_fresh_anchor_observed",model=owner.model,index=i,goal=goal.tolist(),actual=sample["tcp"],
                  distance_m=distance,frame=sample["path"],stamp=sample["stamp"],detected=anchor is not None)
        if anchor is None:
            raise RuntimeError("The new camera exposure does not support a physical stem axis")
        pair.append(anchor)
    a,b = pair
    gap = pose_gap(a["tcp"],b["tcp"])[0]
    if not math.isfinite(gap) or gap<MIN_PAIR_M or a["stamp"]>=b["stamp"]:
        raise RuntimeError("Need two physically and temporally distinct measured stem axes")
    owner.anchors = pair
    arm.event("paper_stem_temporal_anchors",mode=owner.stem_mode,advance_m=gap,original_frame=a["path"],
              middle_frame=b["path"],anchors=pair,scope="Fresh observations; no replayed side image used for terminal")
    if motion.switch is not None:
        owner._check_budget("switch",switch_s+advance_s+DISPLACEMENT_S+TERMINAL_S)
        settled,error = owner._move_checked(motion.switch,end,motion.pre,motion.quat,body)
        arm.event("advance_direction_executed",model=owner.model,vla_step=case["step"],from_tcp=b["tcp"],
                  actual_tcp=settled.tolist(),motion_error_m=error,endpoint_source="live settled FK")
    owner._check_budget("advance",advance_s+DISPLACEMENT_S+TERMINAL_S)
    settled,error = owner._move_checked(motion.advance,motion.staged,motion.terminal,motion.quat,body)
    arm.event("orchard_scheduled_advance_executed",index=motion.receipt["index"],kind=motion.receipt["kind"],
              actual_tcp=settled.tolist(),endpoint_error_m=error,anchor_stamps_ns=[a["stamp"],b["stamp"]])
    owner.target,owner.direction,owner.q = motion.pre,motion.axis,motion.quat
    owner.lateral = Rotation.from_quat(motion.quat).apply([0.,1.,0.])


@contextmanager
def install():
    if (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Sole-path validation is private simulation only")
    previous = online.attach

    def attach(*args,**kwargs):
        class SinglePath(previous(*args,**kwargs)):
            def sniff(self):
                try:
                    return super().sniff()
                except RuntimeError as error:
                    if str(error)!=NO_COMPARISON:
                        raise
                    arm = self.arm
                    events = arm.report["events"]
                    first = unique(events,"guarded_handoff_permit")
                    stroke = unique(events,"guarded_handoff_open_stroke")
                    failure = unique(events,"online_terminal_forecast_insufficient_actions")
                    original = unique(events,"task_policy_step",action="ADVANCE",accepted=True,guard_state="pregrasp")
                    direction = sole(failure["records"]) if failure else None
                    if (direction is None or not original or original.get("action_source")!=ACTION_SOURCE or
                            not first or not stroke or self.phase!="pregrasp" or self.close_stamp is not None or
                            self.recording or not arm.parking_engaged or arm.report.get("held_fruit")):
                        raise
                    observed = unique(events,"guarded_handoff_evidence")
                    h = unique(events,"phase_challenge_canonical_handoff")
                    mid = self.frame(self.approach_frame)
                    pair = unique(events,"native_optical_joint_sync",frame=first["raw"],accepted=True)
                    if (not observed or not observed["agrees"] or not h or not pair or not
                            first["model"]==stroke["model"]==original["model"]==self.model or
                            not first["step"]==stroke["step"]==original["step"] or
                            mid["stamp"]<=pair["depth_stamp_ns"]):
                        raise RuntimeError("Sole path only follows the original authorized measured approach")
                    from .stem_transport_data import rgbd

                    canonical = rgbd(Path(pair["frame"]))
                    if h["raw"]!=canonical["path"]:
                        raise RuntimeError("Canonical reference changed")
                    case = dict(step=first["step"],direction=direction)
                    arm.event("guarded_sole_terminal_direction",model=self.model,step=case["step"],bank_size=len(failure["records"]),
                              index=direction["index"],world_direction=direction["world_direction"],rank_source=AUTHORITY,
                              early_frames=fingerprints([canonical["path"],mid["path"]]),
                              RGBD_stamps_ns=[canonical["stamp"],mid["stamp"]],elapsed_wall_ns=time.monotonic_ns()-self.retry_wall)
                    return observe_and_advance(self,canonical,mid,case,observed)

        return SinglePath

    online.attach = attach
    try:
        yield
    finally:
        online.attach = previous
