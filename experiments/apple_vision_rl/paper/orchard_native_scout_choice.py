"""Let a frozen shared-view policy choose the next view in native software VLA."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from . import orchard_anchor_measured_handoff as measured
from . import orchard_anchor_temporal_handoff as temporal
from . import orchard_matched_fixture_capture as capture
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .orchard_anchor_route_bank import STAGE_M, T_SIM_NS, T_WALL_NS, routes
from .orchard_fixture_feasibility import SIDES
from .orchard_matched_fixture_reissue import install
from .orchard_matched_fixture_value import model_from
from .orchard_scout_policy import SCHEMA as WEIGHTS, choose, state_actions
from .orchard_shared_scout import SCHEMA as SCOUT, shifted
from .stem_match_plan import comparable, pose_gap
from .terminal_view_capture import compose


REVISION = "native-conditional-shared-scout-v78"
INTEGRATION_TREE = 227


def freeze(template, scout, scores, root):
    from .orchard_anchor_route_value import SEEDS

    prev, cohort = template/"protocol.json",scout/"protocol.json"
    cfg, p, fit = read(prev),read(cohort),read(scores)
    if (cfg.get("perception_revision")!=temporal.REVISION or p.get("scout_schema")!=SCOUT or
            fit["schema"]!=WEIGHTS or str(cohort) not in fit["inputs"]):
        raise ValueError("Use the locked VLA and the frozen physical shared-view experiment")
    case, = [j for j in p["jobs"] if j["job"]["tree"]==INTEGRATION_TREE and j["job"]["split"]=="test"]
    job = case["job"]
    original = Path(case["source"])
    labels = original/"harvest.json"
    angle, = [e["angle"] for e in read(labels)["events"]
              if e["event"]=="chain_candidate_verified" and e["labels"]==[1,1,1,1]]
    geometry = original/"setup.json"
    setup = read(geometry)
    seed, = [a for a in fit["model"] if a["seed"]==SEEDS[0]]
    weights = {k:seed["weights"][k] for k in ("fitted_q","confirm")}
    signed = cfg["inputs"]|p["inputs"]|fit["inputs"]|fingerprints([prev,cohort,scores,Path(__file__),geometry,labels])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,job=job,scout=p["scout"],expected={
         k:setup[k] for k in ("base","origin","terminal")},native_revision=REVISION,
         roles=[n for n in case["order"] if n in SIDES],physical_profiles=case["profiles"],
         reference_world_origin=compose(setup["base"],setup["origin"]),
         approach_angle=angle,weights=weights,seed=SEEDS[0],
         scope="Native stationary development transfer, no drive. Fixture identity enters only physics setup. "
               "The frozen shared-view policy does not choose the target or order closure."))


def actor(original,cfg,profile,out,optics):
    from agribot_hil_apple.harvest import pose
    from task_vla_wire import Action
    from .approach_trial import snapshot
    from .chain_oracle import finish_state, frame_at_grasp
    from .chain_sweep import PREGRASP_DISTANCE
    from .orchard_anchor_route_value import camera_state,infer
    from .orchard_deadline_harvest import matching_state,plan_duration
    from .stem_transport_data import rgbd

    models = {k:model_from(Path(p)) for k,p in cfg["weights"].items()}
    base_cls = temporal.guard_actor(original,cfg,profile,out,optics)

    class ScoutActor(base_cls):
        fixture_installed = False

        def checked(self):
            arm = self.arm
            if (not arm.parking_engaged or arm.transit_status is not False or
                    max(abs(g-1.)*OPEN_M for g in arm.opening())>.0004):
                raise RuntimeError("Active view requires stationary measured open fingers")
            current = arm.state()
            if not self.paper_chain.checks.valid(current).valid:
                raise RuntimeError("Live fixture invalidates the current arm state")
            return current

        def add_fixture(self):
            arm,chain = self.arm,self.paper_chain
            obs = arm.wait_observation()
            arm.environment(obs)
            oracle = chain.checks
            oracle.inspect_start(arm.state())
            oracle.target,oracle.grasp,oracle.stem,_ = chain.read_target(self.model)
            direction,quat = frame_at_grasp(oracle.grasp,oracle.shoulder,oracle.stem,*cfg["approach_angle"])
            origin = [*(oracle.grasp-(PREGRASP_DISTANCE-STAGE_M)*direction).tolist(),*quat]
            terminal = [*oracle.grasp.tolist(),*quat]
            base = obs["base_in_world"]
            old,world = cfg["reference_world_origin"],compose(base,origin)
            delta,turn = pose_gap(old,world)
            if delta>.006 or turn>.03:
                raise RuntimeError("Native staging exceeds the prespecified local fixture transport envelope")
            raw = cfg["physical_profiles"][profile]
            physical = raw|dict(pose=compose(world,capture.in_base(raw["pose"],old)))
            with patch.object(capture,"checked_start",lambda arm:self.checked()):
                actual = install(arm,physical,base)
            cfg["expected"].update(base=base,origin=origin,terminal=terminal)
            arm.event("native_scout_fixture",profile=profile,measured_pose=actual,translation_m=delta,
                      rotation_rad=turn,source_shape=physical)
            self.fixture_installed = True

        def execute(self,action):
            if action==Action.PREGRASP and not self.fixture_installed:
                self.add_fixture()
            return super().execute(action)

        def advance(self):
            arm = self.arm
            base = arm.wait_observation()["base_in_world"]
            pre = [*self.target,*self.q]
            origin = [*(self.target+STAGE_M*self.direction),*self.q]
            terminal = [*(self.target+PREGRASP_DISTANCE*self.direction),*self.q]
            if any(not comparable(v,base,cfg["expected"][k],cfg["expected"]["base"])
                   for k,v in (("origin",origin),("terminal",terminal))):
                raise RuntimeError("Native approach left the registered common geometry")
            self.verified_pose(pre,base)

            def plan(initial,goal):
                track = arm.cartesian(initial,pose(goal[:3],goal[3:]))
                return track,plan_duration(track)

            def move(initial,track):
                if not matching_state(initial,self.checked()):
                    raise RuntimeError("Measured feedback drifted from the checked path start")
                arm.execute(track)

            def observe(goal,stage,after):
                self.verified_pose(goal,base)
                file = out/f"anchor_{stage}.npz"
                return snapshot(self,file,goal[:3],after)

            s = self.checked()
            move(s,plan(s,origin)[0])
            self.verified_pose(origin,base)
            begin,wall = arm.get_clock().now().nanoseconds,time.monotonic_ns()
            now = lambda:arm.get_clock().now().nanoseconds

            def time_left(res):
                return now()-begin+round(res*1e9)<=T_SIM_NS and time.monotonic_ns()-wall<=T_WALL_NS

            scouts = shifted(origin,cfg["scout"]["xyz"],cfg["scout"]["spin"])
            goals = {r:routes(origin,terminal)[r][0] for r in SIDES}
            s = self.checked()
            segment,t0 = plan(s,scouts)
            after = finish_state(segment,s)
            legal, future, vetoes = {},{},{}
            for r,target in goals.items():
                try:
                    if pose_gap(scouts,target)[0]<MIN_PAIR_M:
                        raise RuntimeError("Independent camera locations are too close")
                    leg,t1 = plan(after,target)
                    _,t2 = plan(finish_state(leg,after),terminal)
                    bound = measured.reserve_s([t0,t1,t2],3)
                    if not time_left(bound):
                        raise RuntimeError("No room in the original view budget")
                except (RuntimeError,TimeoutError,ValueError) as exc:
                    vetoes[r] = str(exc)
                else:
                    legal[r]=(target,bound)
                    future[r]=t2
            arm.event("native_scout_admission",admitted=list(legal),vetoes=vetoes)
            if not legal:
                raise RuntimeError("No checked downstream view at the registered native scout")
            move(s,segment)
            first=observe(scouts,0,(-1,-1))
            view = state_actions(first["path"],terminal,base,{r:d[0] for r,d in legal.items()},
                                 {r:d[1] for r,d in legal.items()},optics)
            side = choose(view,"fitted_q",models)
            arm.event("native_scout_choice",side=side,inputs=first["path"],scores={
                      r:infer(models["fitted_q"],a["features"]) for r,a in view.items()},choices=view,policy_seed=cfg["seed"])
            if side is None or not view[side]["first_anchor_ready"]:
                raise RuntimeError("The native scene did not support the learned continuation from its shared frame")
            selected=legal[side][0]
            s=self.checked()
            leg,t1 = plan(s,selected)
            if not time_left(measured.reserve_s([t1,future[side]],2)):
                raise RuntimeError("The selected side no longer fits the original view budget")
            move(s,leg)
            middle=observe(selected,1,first["matched_ns"])
            x,_,_,_,_,axis = camera_state(middle["path"],terminal,base,optics)
            seen = (max(middle["matched_ns"])-begin)*1e-9
            q = infer(models["confirm"],[*view[side]["features"],*x,seen/8.,(8.-seen)/8.])
            arm.event("native_scout_confirm_decision",side=side,agreement=bool(axis),value=q,elapsed_s=seen,
                      separate_anchors=pose_gap(rgbd(Path(first["path"]))["tcp"],rgbd(Path(middle["path"]))["tcp"])[0])
            if not axis or q<=0.:
                raise RuntimeError("Fresh side view did not support the frozen continuation")
            s=self.checked()
            leg,t2=plan(s,terminal)
            if not time_left(measured.reserve_s([t2],1)):
                raise RuntimeError("No remaining time for a verified terminal exposure")
            move(s,leg)
            end=observe(terminal,2,middle["matched_ns"])
            elapsed=max(end["matched_ns"])-begin
            if elapsed>T_SIM_NS or time.monotonic_ns()-wall>T_WALL_NS:
                raise RuntimeError("Native terminal exposure arrived after the registered deadline")
            frames=[rgbd(Path(a["path"])) for a in (first,middle,end)]
            self.anchor_frames=tuple(frames[:2])
            arm.event("native_anchor_route_measured",role=profile,chosen_side=side,elapsed_s=elapsed*1e-9,
                      frames=[f["path"] for f in frames])
            self.verify_axis(frames[2])
            self.phase="at_stem"
            return False

    return ScoutActor


def worker(root,profile,out):
    import full_local

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg.get("native_revision")!=REVISION:
        raise ValueError("Expected the isolated signed learned integration")
    prepare, base = full_local.prepare,measured.actor_class

    def scene(*args,**kwargs):
        manifest = prepare(*args,**kwargs)
        capture.twig_world(args[1]/"world.sdf",cfg["physical_profiles"][profile])
        return manifest

    with ExitStack() as scope:
        scope.enter_context(patch.object(full_local,"prepare",scene))
        scope.enter_context(patch.object(measured,"actor_class",lambda *args:actor(base,*args)))
        measured.worker(root,profile,out)


def batch(root):
    measured.isolated()
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for profile in cfg["roles"]:
            out=root/profile
            cmd=[sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--role",profile,"--output",str(out)]
            with out.with_suffix(".log").open("x") as log:
                ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False,
                                   env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            save(out.with_suffix(".json"),dict(role=profile,process_exit=ret.returncode,argv=cmd))
            print(json.dumps(dict(role=profile,process_exit=ret.returncode)),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("command",choices=("freeze","batch","worker"))
    for k in ("root","template","scout","scores","output"):
        arg.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    arg.add_argument("--role",choices=SIDES)
    a=arg.parse_args()
    if a.command=="freeze":
        freeze(a.template,a.scout,a.scores,a.root)
    elif a.command=="batch":
        batch(a.root)
    else:
        worker(a.root,a.role,a.output)
