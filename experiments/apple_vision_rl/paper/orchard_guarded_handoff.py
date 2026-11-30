"""An isolated, one-use open-arm handoff after active branch observation."""

from contextlib import contextmanager
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints
from .heldout_results import unique
from .joint_stations import read
from .orchard_branch_view_design import design, stem_rays
from .orchard_canonical_evidence_fit import decision, forecast, scalar
from .orchard_canonical_observability import VIEWS, action_features, descriptor, read_camera
from .orchard_depth_parallax_policy import MIN_POINTS, TIME_PRICE
from .orchard_oblique_views import CAMERA_RESERVE_S, destinations
from .orchard_phase_gate import RESTORED_FRAME_S, trigger, wrap
from .orchard_phase_probe import MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS
from .orchard_pose_conditioned_capture import MOTION_ERRORS
from .orchard_same_pose_branch_probe import FIX_LENGTHS, FIX_R, fixture_name, planning_fixture, position_fixture
from .stem_match_plan import comparable, pose_gap
from .terminal_view_capture import compose
from .wood_visibility import WoodVisibility


ACTION_SOURCE = "checked_depth_open_advance"
ROLES = ("native", "geometry", "learned")


def choose(role, weights, options, elapsed_ns, wall_ns):
    allowed = {a:q for a,q in options.items() if a in VIEWS and
               elapsed_ns+math.ceil(q["planned_s"]*1e9)<=MAX_SIM_NS}
    if wall_ns>=MAX_WALL_NS or not allowed:
        return None, {}
    if role=="learned":
        scored = forecast(weights,allowed)
    elif role=="geometry":
        scored = {a:float(1.-q["projected"]-TIME_PRICE*q["planned_s"]) for a,q in allowed.items()}
        if "retreat" in allowed and allowed["retreat"]["x"][0]<np.log1p(MIN_POINTS):
            return "retreat",scored
    else:
        raise ValueError("The unmodified controller cannot use this selector")
    return max(scored,key=lambda a:(scored[a],-VIEWS.index(a)),default=None),scored


def place(pick, job):
    from .contact_trial import socket

    arm = pick.arm
    if not arm.parking_engaged or pick.close_stamp is not None or not pick.paper_chain.checks.valid(arm.state()).valid:
        raise RuntimeError("Controlled branches require the original checked, parked open arm")
    live = arm.wait_observation()
    base = live["base_in_world"]
    fruit, = [v for v in live["fruits"] if v["model"]==pick.model]
    origin = socket(live,pick.model)
    canonical = np.asarray(compose(base,np.r_[pick.target,pick.q]))
    native = read(Path(read(Path(job["catalogue"]))["wood_cache"]))
    wood = WoodVisibility(np.asarray(native["vertices_in_world"])[np.asarray(native["triangles"])])
    rays = stem_rays(origin,Rotation.from_quat(fruit["orientation_in_world"]),fruit.get("socket_to_branch_m",.04))
    result = design(canonical,rays,wood)["proposals"]
    if set(result)!={"plus","minus"} or len({v["length_m"] for v in result.values()})!=1:
        raise RuntimeError("The measured mobile park has no comparable registered branch pair")
    plan = result[job["profile"]]
    if plan["radius_m"]!=FIX_R or plan["length_m"] not in FIX_LENGTHS:
        raise RuntimeError("The generated physical shape does not match the enrolled fixture")
    name = fixture_name(plan["length_m"])
    check = planning_fixture(arm,name,plan,base)
    actual = position_fixture(arm,name,plan["pose"])
    if math.dist(origin,socket(arm.wait_observation(),pick.model))>.001 or not arm.parking_engaged:
        raise RuntimeError("Placement disturbed the original selected fruit or park")
    arm.event("guarded_handoff_fixture",model=pick.model,profile=job["profile"],planned=plan,actual=actual,
              mesh=check,fixture_name=name,body=base,nominal=canonical.tolist(),socket=origin)
    return name


def phase(base, checked_advance, model, job):
    from agribot_hil_apple.harvest import pose
    from task_vla_wire import Action

    from .chain_oracle import finish_state
    from .contact_trial import socket
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .stem_transport_capture import MID_M

    parent = wrap(base,"stay",{},None)

    class GuardedHandoff(parent):
        branch_fixture = None
        handoff_started = False
        permit = None

        def observe(self, step, suffix="", after=None):
            target_phase = not suffix and self.phase=="pregrasp" and not self.recording
            if target_phase and self.branch_fixture is None:
                self.branch_fixture = place(self,job)
            initial = base.observe(self,step,suffix,after)
            if not target_phase or self.handoff_started or job["role"]=="native":
                return initial
            self.handoff_started = True
            arm = self.arm
            images,state,wrist,overview = initial[:4]
            self.retry_wall,self.retry_stamp = time.monotonic_ns(),wrist
            action,vla = base.request_action(self,step,images,state,"_guarded_original")
            why = trigger(action.name,vla["margin"])
            self.retry_cache = (step,id(images),action,vla)
            if why is None:
                return initial
            original = self.frame(self.approach_frame)
            self.retry_base = original["base"]
            self.retry_socket = socket(arm.wait_observation(),self.model)
            challenge = unique(arm.report["events"],"phase_challenge_position")
            origin,nominal = self.current(),np.r_[self.target,self.q]
            stage_m,stage_rad = pose_gap(challenge["initial"],nominal) if challenge else (math.inf,math.inf)
            if (challenge is None or wrist<=challenge["present_ns"] or
                    stage_m>.0015 or stage_rad>.012 or
                    not comparable(origin,self.retry_base,original["tcp"],self.retry_base)):
                raise RuntimeError("The source is not the real measured pregrasp intervention")
            self.retry_clock(wrist)
            arm.event("guarded_handoff_trigger",model=self.model,role=job["role"],step=step,reason=why,
                      initial_ns=wrist,overview_ns=overview,original_action=action.name,raw_vla=vla,
                      raw=original["path"],origin=origin.tolist(),nominal=nominal.tolist(),base=self.retry_base)
            initial_state = arm.state()
            routes,reserves,errors = {},{},{}
            if not self.paper_chain.checks.valid(initial_state).valid:
                raise RuntimeError("Candidate observations require a valid measured starting state")
            for label,target in destinations(origin).items():
                try:
                    self.retry_tick()
                    out = arm.cartesian(initial_state,pose(target[:3],target[3:])) if label!="stay" else None
                    mid = finish_state(out,initial_state) if out else initial_state
                    back = arm.cartesian(mid,pose(nominal[:3],nominal[3:]))
                    legs = [(out,initial_state,np.asarray(target))] if out else []
                    routes[label] = (*legs,(back,mid,nominal))
                    reserves[label] = CAMERA_RESERVE_S+sum(plan_duration(q[0]) for q in routes[label])
                except MOTION_ERRORS as error:
                    errors[label] = str(error)
            options = action_features(read_camera(original["path"]),np.asarray(original["tcp"]),nominal,reserves)
            now = self.retry_tick()
            wall = time.monotonic_ns()-self.retry_wall
            selected,values = choose(job["role"],model["models"]["x"],options,now-wrist,wall)
            arm.event("guarded_handoff_choice",model=self.model,step=step,label=selected,options=options,
                      plans=reserves,errors=errors,scores=values,decision_ns=now,wall_ns=wall)
            if selected is None:
                raise RuntimeError("No view and canonical return fit the original time budget")
            *views,back = routes[selected]
            if views:
                self.retry_move(views[0],"out",plan_duration(back[0])+RESTORED_FRAME_S)
            goal = views[0][2] if views else origin
            last,evidence = initial,[]
            try:
                for i in range(2):
                    tag = f"_guarded_view_{i}"
                    last = base.observe(self,step,tag,after=tuple(t+MIN_SPACING_NS-1 for t in last[2:4]))
                    _,_,record = self.retry_view(step,tag,last,goal)
                    evidence.append(record)
            finally:
                self.retry_move(back,"return",RESTORED_FRAME_S)
            features = descriptor([read_camera(row["raw"]) for row in evidence],nominal)
            score = scalar(features,"line")
            allowed = decision(score,model["thresholds"]["line"])
            arm.event("guarded_handoff_evidence",model=self.model,initial_ns=wrist,label=selected,
                      records=evidence,geometry_score=score,threshold=model["thresholds"]["line"],agrees=allowed,
                      shared_axis_bins=features["shared_inner_bins"],shared_centre_bins=features["shared_inner_centre"])
            if not allowed:
                raise RuntimeError("Measured canonical geometry does not support an open approach")
            restored = base.observe(self,step,"_guarded_canonical",after=last[2:4])
            f = self.frame(self.approach_frame)
            clk = self.retry_clock(restored[2])
            err,angle = pose_gap(f["tcp"],nominal)
            current = self.current()
            if (err>.001 or angle>.012 or pose_gap(current,f["tcp"])[0]>.001 or
                    not comparable(f["tcp"],f["base"],nominal,self.retry_base) or
                    math.dist(socket(arm.wait_observation(),self.model),self.retry_socket)>.001 or
                    not self.paper_chain.checks.has_world_object(self.branch_fixture)):
                raise RuntimeError("No exact canonical pose and physical branch for the open approach")
            state = arm.state()
            midpoint = current.copy()
            midpoint[:3] += MID_M*np.asarray(self.direction)
            path = arm.cartesian(state,pose(midpoint[:3],midpoint[3:]))
            permit_at = self.retry_tick()
            self.permit = (step,path,state,midpoint,f["tcp"])
            arm.event("guarded_handoff_permit",model=self.model,step=step,first_image_ns=wrist,
                      effective_ns=permit_at,wall_ns=time.monotonic_ns()-self.retry_wall,
                      raw=f["path"],input_hash=fingerprints([f["path"]]),midpoint=midpoint.tolist(),
                      planned_s=plan_duration(path),geometry_score=score,contact_authority=False)
            # This names the actual non-VLA authority while keeping the unmodified terminal procedure.
            arm.event("phase_challenge_canonical_handoff",step=step,model=self.model,original_observation_ns=wrist,
                      deadline_ns=wrist+MAX_SIM_NS,clock=clk,raw=f["path"],position_error_m=err,actual=f["tcp"],
                      desired=nominal.tolist(),target_body=self.retry_base,reference_ns=last[2],
                      previous_recovery=True,planned_return_s=plan_duration(back[0]),authority=ACTION_SOURCE)
            proof = dict(policy="CanonicalDepthGuard",action_source=ACTION_SOURCE,accepted=True,
                         original_action=action.name,original_margin=vla["margin"],
                         original_model_input=vla["model_input"],geometry_score=score)
            self.retry_cache = (step,id(restored[0]),Action.ADVANCE,proof)
            return restored

        def execute(self, action):
            when = self.permit
            if when is None:
                return super().execute(action)
            self.permit = None
            step,path,state,goal,original_tcp = when
            arm = self.arm
            vote = unique(arm.report["events"],"task_policy_step",step=step)
            old = self.move
            started = False

            def first_stroke(point,quat):
                nonlocal started
                if started:
                    return old(point,quat)
                self.retry_tick()
                if (max(pose_gap([*point,*quat],goal))>.001 or not matching_state(state,arm.state()) or
                        not self.paper_chain.checks.has_world_object(self.branch_fixture)):
                    raise RuntimeError("The prepared open-stroke certificate no longer matches the measured start")
                started = True
                measured,distance = self._move_checked(path,state,goal[:3],goal[3:],self.retry_base)
                arm.event("guarded_handoff_open_stroke",step=step,model=self.model,command=goal.tolist(),
                          actual=measured.tolist(),error_m=distance,matched_source=ACTION_SOURCE)

            self.retry_tick()
            if (action!=Action.ADVANCE or not vote or vote.get("action_source")!=ACTION_SOURCE or
                    pose_gap(self.current(),original_tcp)[0]>.001):
                raise RuntimeError("The issued permit does not match the original open-arm step")
            self.move = first_stroke
            try:
                return checked_advance(self,action)
            finally:
                self.move = old

    return GuardedHandoff


@contextmanager
def record_forecast_position_checks():
    from . import terminal_view_online as online

    previous = online.attach

    def wrap_attach(*args,**kwargs):
        class Measured(previous(*args,**kwargs)):
            def sniff(self):
                watched, sampled = online.pose_gap, []

                def inspect(a,b):
                    gap = watched(a,b)
                    if unique(self.arm.report["events"],"online_terminal_forecast_choice") and len(sampled)<2:
                        sampled.append(dict(expected=list(a),measured=list(b),position_m=gap[0],angle_rad=gap[1]))
                    return gap

                online.pose_gap = inspect
                try:
                    return super().sniff()
                finally:
                    online.pose_gap = watched
                    if sampled:
                        gate = dict(body=sampled[0],tcp=sampled[1] if len(sampled)==2 else None)
                        # A failing body test short-circuits the live TCP check; do not mislabel a late sample.
                        self.arm.event("guarded_forecast_position_checks",**gate)

        return Measured

    online.attach = wrap_attach
    try:
        yield
    finally:
        online.attach = previous
