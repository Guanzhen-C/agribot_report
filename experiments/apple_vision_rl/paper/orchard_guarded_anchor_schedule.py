"""Keep late landmark sampling on verified, newly observable arm poses."""

from contextlib import contextmanager
import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_pre_exposure_schedule as sequence
from .heldout_results import unique
from .orchard_branch_view_design import stem_rays, wrist
from .orchard_canonical_anchor import FRESH_STROKES
from .orchard_depth_parallax_policy import TIME_PRICE, foreground, predicted_block
from .orchard_guarded_handoff import ACTION_SOURCE
from .orchard_pose_conditioned_capture import MOTION_ERRORS
from .stem_match_plan import pose_gap
from .stem_transport_capture import MID_M
from .stem_transport_data import FULL_M


FORWARD_SAMPLE_M = .018
MAX_LATERAL_M = .031


def along_ray(observer,canonical,axis):
    origin = np.asarray(observer,dtype=float)
    at = np.asarray(canonical,dtype=float)
    target = at[:3]+FULL_M*axis
    ray = target-wrist(origin)[0]
    along = ray@axis
    where = (origin[:3]-at[:3])@axis
    if not np.isfinite(along) or along<.035:
        return None
    answer = []
    for dq in FRESH_STROKES:
        point = origin[:3]+((dq-where)/along)*ray
        if np.linalg.norm(point-at[:3]-dq*axis)>MAX_LATERAL_M:
            return None
        answer.append(np.r_[point,origin[3:]])
    return answer


def predicted_cost(source,targets,grasp,base):
    vertical = Rotation.from_quat(base[3:]).inv()
    points = stem_rays(grasp-vertical.apply([0.,0.,.020]),vertical,.043)
    surface = foreground(source["depth"],source["tcp"],grasp)
    return max(predicted_block(surface,points,q,source["depth"].shape) for q in targets)


def adapt(original):
    from agribot_hil_apple.harvest import pose
    from .adaptive_stem_views import MIN_PAIR_M
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import DISPLACEMENT_S, MAX_AGE_NS, TERMINAL_S, contact_budget, matching_state, plan_duration

    class VisibleLandmarkSchedule(original):
        def sniff(self):
            arm = self.arm
            events = arm.report["events"]
            advance = unique(events,"task_policy_step",action="ADVANCE",accepted=True,guard_state="pregrasp")
            if not advance or advance.get("action_source")!=ACTION_SOURCE:
                return super().sniff()
            permit = unique(events,"guarded_handoff_permit")
            stroke = unique(events,"guarded_handoff_open_stroke")
            observed = unique(events,"guarded_handoff_evidence")
            forecast = unique(events,"online_terminal_forecast_choice")
            if (not permit or not stroke or not observed or not observed["agrees"] or not forecast or
                    not advance["model"]==forecast["model"]==self.model or advance["step"]!=forecast["step"] or
                    self.phase!="pregrasp" or self.close_stamp is not None or self.recording or
                    not arm.parking_engaged or arm.report.get("held_fruit")):
                raise RuntimeError("Shifted landmark planning still requires the authorized measured open stroke")
            f = self.frame(self.approach_frame)
            current = self.current()
            body = arm.wait_observation()["base_in_world"]
            axis = np.asarray(self.direction,dtype=float)
            canon = np.r_[self.target,self.q]
            grasp = canon[:3]+FULL_M*axis
            if (pose_gap(current,f["tcp"])[0]>.001 or pose_gap(body,f["base"])[0]>.004 or
                    pose_gap(current,[*(canon[:3]+MID_M*axis),*canon[3:]])[0]>.0025):
                raise RuntimeError("Actual midpoint pose is not associated with the original fresh forecast")
            view = observed["records"][-1]
            side = self.frame((advance["step"],"_guarded_view_1",view["wrist_ns"],view["overview_ns"]))
            if side["path"]!=view["raw"]:
                raise RuntimeError("The selected view may only supply its original signed depth")
            possibilities = {}
            initial = arm.state()
            if self.anchor(f,FULL_M-MID_M) is not None:
                target = current.copy()
                target[:3] += FORWARD_SAMPLE_M*axis
                possibilities["visible_midpoint_forward"] = (f,[current,target])
            retained = along_ray(side["tcp"],canon,axis)
            if retained is not None:
                possibilities["preserve_selected_sightline"] = (side,retained)
            options, plans = {}, {}
            for name,(ref,targets) in possibilities.items():
                state, actions = initial,[]
                try:
                    for goal in targets:
                        step = None if max(pose_gap(current,goal))<1e-8 and not actions else arm.cartesian(
                            state,pose(goal[:3],goal[3:]))
                        actions.append((step,state,goal))
                        if step is not None:
                            state = finish_state(step,state)
                    second_s = plan_duration(actions[1][0])
                    total_s = second_s+(plan_duration(actions[0][0]) if actions[0][0] is not None else 0.)
                    blocked = predicted_cost(ref,targets,grasp,body)
                    options[name] = dict(goals=[q.tolist() for q in targets],source=ref["path"],second_s=second_s,
                                         blocked=blocked,value=1.-blocked-TIME_PRICE*total_s,checks=True)
                    plans[name] = state,actions
                except MOTION_ERRORS as error:
                    options[name] = dict(checks=False,error=str(error))
            chosen_name = max(plans,key=lambda s:(options[s]["value"],s=="visible_midpoint_forward"),default=None)
            arm.event("guarded_fresh_anchor_plan",model=self.model,view=observed["label"],chosen=chosen_name,
                      nominal=canon.tolist(),body=body,options=options)
            if chosen_name is None:
                raise RuntimeError("No checked fresh landmark pair preserves observed visibility")
            end, actions = plans[chosen_name]
            candidates = [r for r in forecast["measurements"] if r.get("complete") and "learned_score" in r]
            if len(candidates)<2:
                raise RuntimeError("Need the original comparison of at least two complete terminal directions")
            second_duration = options[chosen_name]["second_s"]
            offered,choice = sequence.plans(self,end,second_duration,body,candidates)
            if (not matching_state(initial,arm.state()) or pose_gap(self.current(),f["tcp"])[0]>.001 or
                    pose_gap(arm.wait_observation()["base_in_world"],body)[0]>.004 or not arm.parking_engaged):
                raise RuntimeError("The scene moved during preparation of the new fresh-camera route")
            arm.event("orchard_pre_exposure_schedule",time_ns=arm.get_clock().now().nanoseconds,model=self.model,
                      max_age_ns=MAX_AGE_NS,preview_margin_s=sequence.PREVIEW_MARGIN_S,source_choice=forecast["choice"],
                      provisional_second_s=second_duration,forecasts=offered,chosen=choice.receipt if choice else None)
            if choice is None:
                raise RuntimeError("The new view positions do not leave enough time to complete the original approach")
            switch_s,advance_s = (choice.receipt[k] for k in ("switch_s","advance_s"))
            arm.event("advance_direction_rechecked",model=self.model,angle=choice.angle,direction=choice.direction,
                      proof=choice.proof,prior_frame=f["path"],prior_stamp_ns=f["stamp"],vla_step=advance["step"],
                      start_joints=list(end.joint_state.position),timing="before either fresh landmark exposure")
            arm.event("orchard_contact_plan_ready",model=self.model,switch_s=switch_s,advance_s=advance_s,
                      minimum_observation_spacing_m=MIN_PAIR_M)
            pair = []
            for i,(path,start,goal) in enumerate(actions):
                if i:
                    receipt = contact_budget([pair[0]["stamp"]],arm.get_clock().now().nanoseconds,choice.receipt["remaining_s"])
                    arm.event("orchard_second_view_budget",first_anchor_ns=pair[0]["stamp"],available_s=receipt["available_s"],
                              remaining_work_s=receipt["remaining_work_s"],admitted=receipt["admitted"])
                    if not receipt["admitted"]:
                        raise RuntimeError("The earlier fresh anchor cannot survive the checked remaining route")
                if path is not None:
                    self._move_checked(path,start,goal[:3],goal[3:],body)
                k,_,w,o = self.approach_frame
                self.observe(k,f"_deadline_canonical_{i}",after=(w,o))
                sample = self.frame(self.approach_frame)
                pos,ang = pose_gap(sample["tcp"],goal)
                q = Rotation.from_quat(sample["tcp"][3:]).apply([0.,0.,1.])
                distance = float((grasp-np.array(sample["tcp"][:3]))@q)
                if (pos>.0015 or ang>.012 or pose_gap(sample["base"],body)[0]>.004 or not .018<=distance<=.087):
                    raise RuntimeError("No fresh, correctly posed exposure for the prepared landmark")
                anchor = self.anchor(sample,distance)
                arm.event("guarded_fresh_anchor_observed",model=self.model,index=i,goal=goal.tolist(),actual=sample["tcp"],
                          distance_m=distance,frame=sample["path"],stamp=sample["stamp"],detected=anchor is not None)
                if anchor is None:
                    raise RuntimeError("Fresh alternative viewpoint does not contain an independent stem axis")
                pair.append(anchor)
            a,b = pair
            gap = pose_gap(a["tcp"],b["tcp"])[0]
            if not math.isfinite(gap) or gap<MIN_PAIR_M or a["stamp"]>=b["stamp"]:
                raise RuntimeError("Two separate fresh physical camera poses are still required")
            self.anchors = pair
            arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,advance_m=gap,original_frame=a["path"],
                      middle_frame=b["path"],anchors=pair,scope="Fresh non-replayed physical side-aware exposures")
            if choice.switch is not None:
                self._check_budget("switch",switch_s+advance_s+DISPLACEMENT_S+TERMINAL_S)
                actual,error = self._move_checked(choice.switch,end,choice.pre,choice.quat,body)
                arm.event("advance_direction_executed",model=self.model,vla_step=advance["step"],from_tcp=b["tcp"],
                          actual_tcp=actual.tolist(),motion_error_m=error,endpoint_source="live settled FK")
            self._check_budget("advance",advance_s+DISPLACEMENT_S+TERMINAL_S)
            actual,error = self._move_checked(choice.advance,choice.staged,choice.terminal,choice.quat,body)
            arm.event("orchard_scheduled_advance_executed",index=choice.receipt["index"],kind=choice.receipt["kind"],
                      actual_tcp=actual.tolist(),endpoint_error_m=error,anchor_stamps_ns=[a["stamp"],b["stamp"]])
            self.target,self.direction,self.q = choice.pre,choice.axis,choice.quat
            self.lateral = Rotation.from_quat(choice.quat).apply([0.,1.,0.])

    return VisibleLandmarkSchedule


@contextmanager
def install():
    previous = sequence.bridge_with_preview
    sequence.bridge_with_preview = lambda *a,**kw: adapt(previous(*a,**kw))
    try:
        yield
    finally:
        sequence.bridge_with_preview = previous
