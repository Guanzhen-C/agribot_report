"""Return from a qualified wrist view to the VLA start state without losing the cue."""

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW
from . import stem_transport_centered, wrist_recovery_trial
from .approach_capture import fingerprints, require_hashes
from .chain_features import bake_observation, candidate_features
from .chain_oracle import pose_parts
from .chain_sweep import SweepView
from .joint_stations import read, save
from .stage_budget import FULL_CHAIN, checks_in_budget
from .stem_match_plan import pose_gap


SCHEMA = "recovered-view-vla-stow-handoff-v1"


def freeze(first, previous, output):
    cfg = read(first)
    require_hashes(cfg["inputs"])
    native = read(previous/"harvest.json")["events"]
    verified, = [e for e in native if e["event"]=="wrist_recovery_two_views"]
    _, = [e for e in native if e["event"]=="paper_visual_target_bound"]
    attempts = [e for e in native if e["event"]=="task_policy_step"]
    if (not attempts or attempts[0]["action"]!="CLOSE" or attempts[0]["guard_state"]!="selected" or
            read(previous/"mission.json")["status"]!="failed"):
        raise ValueError("The post-diagnosis run must preserve the native illegal-transition failure")
    save(output,dict(schema=SCHEMA,first=str(first),inputs=fingerprints([first,previous/"harvest.json",previous/"mission.json",
         Path(verified["before"]),Path(verified["after"]),Path(__file__)]),
         scope="Same target, optics, routes and policy. Stow before VLA starts, use acquired RGB-D only in the geometric ranker."))


def rank_recovered(chain, model, raw, selected):
    arm, checks = chain.arm,chain.checks
    arm.environment(arm.wait_observation())
    checks.target, checks.grasp, checks.stem, up = chain.read_target(model)
    if not checks.has_world_object(model):
        raise RuntimeError("Cannot plan with an unverified payload identity")
    checks.inspect_start(arm.state())
    stamp, fov = int(raw["stamp_ns"]),float(raw["fov"])
    cam = raw["camera_in_base"]
    rgb, depth = raw["rgb"][::2,::2],raw["depth_m"][::2,::2]
    center, cloud, density = bake_observation(rgb,depth,selected["uv"],cam,fov)
    center_hint,_ = pose_parts(checks.target.primitive_poses[0])
    association = math.dist(center,center_hint)
    if association>.065:
        raise RuntimeError("Archived observation does not match the already bound target")
    angles = chain.scorer.angles
    feats = [candidate_features(center,cloud,density,checks.shoulder,up,*angles_i) for angles_i in angles]
    if chain.scorer.sweep:
        sweep = SweepView(rgb,depth,cam,fov,center,cloud)
        feats = [sweep.features(f,checks.shoulder,up,*a) for f,a in zip(feats,angles,strict=True)]
    scores = chain.scorer.score(np.stack(feats))
    order = list(range(len(angles))) if chain.config["order"]=="fixed" else sorted(range(len(angles)),key=lambda i:-scores[i])
    if chain.config.get("ik_priority"):
        probes = checks.screen_approaches(angles)
        if len(probes)!=len(angles):
            raise RuntimeError("Could not screen from the measured stow state")
        order.sort(key=lambda i:probes[i]["error"] is not None)
        arm.event("wrist_handoff_ik_priority",probes=probes,order=order)
    arm.event("wrist_handoff_ranked",model=model,stamp_ns=stamp,target_uv=selected["uv"],scores=scores.tolist(),
              order=order,source="acquired wrist RGB-D with original camera calibration",association_m=association)
    for result in checks_in_budget(order,angles,chain.config["budget"],checks.check,None):
        arm.event("chain_candidate_verified",model=model,**result)
        if tuple(result["labels"])==FULL_CHAIN:
            return checks.last_staging
    raise RuntimeError("No verified original full-chain approach after wrist recovery")


def execute(protocol, output):
    cfg = read(protocol)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Wrong registered VLA handoff protocol")
    original = stem_transport_centered.CenteredRollout

    class Handoff(original):
        def run(self, **kw):
            if kw:
                raise ValueError("This local integration supplies its own checked acquisition")
            return super().run(acquire=self.recover_and_stow)

        def recover_and_stow(self, target):
            target.qualify_visual_target()
            if not hasattr(self.paper_chain.scout_and_rank,"__self__"):
                self.stow_bound_view()

        def stow_bound_view(self):
            arm = self.arm
            frame, chosen = self.paper_chain.visual_lock
            matches = []
            for path in sorted(self.directory.glob("wrist_recovery_*.npz")):
                with np.load(path,allow_pickle=False) as f:
                    if int(f["stamp_ns"])==frame[2]:
                        matches.append((path,{k:f[k] for k in f.files}))
            path,raw = matches[0] if len(matches)==1 else (None,None)
            if path is None or not arm.parking_engaged or arm.report.get("held_fruit"):
                raise RuntimeError("The wrist binding did not produce a unique passive observation")
            arm.execute(arm.plan(arm.state(),arm.state(STOW)))
            base = arm.wait_observation()["base_in_world"]
            delta,angle = pose_gap(base,raw["base_in_world"])
            error = max(abs(arm.joints[n]-want) for n,want in zip(JOINTS+FINGERS,STOW,strict=True))
            still = arm.parking_engaged and error<=.02 and delta<=.004 and angle<=.018
            if not still:
                raise RuntimeError("Motion did not return to the checked active-vision handoff")
            arm.event("wrist_handoff_stowed",view=str(path),source_sha256=fingerprints([path])[str(path.resolve())],
                      view_stamp_ns=int(raw["stamp_ns"]),maximum_joint_error=error,base_drift_m=delta)

            def scout(model):
                newer = arm.wait_observation()["base_in_world"]
                dx,a = pose_gap(newer,raw["base_in_world"])
                if dx>.004 or a>.018 or not arm.parking_engaged:
                    raise RuntimeError("The locked wrist view no longer shares the same parked base")
                return rank_recovered(self.paper_chain,model,raw,chosen)

            self.paper_chain.scout_and_rank = scout

    try:
        stem_transport_centered.CenteredRollout = Handoff
        wrist_recovery_trial.execute(Path(cfg["first"]),output)
    finally:
        stem_transport_centered.CenteredRollout = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    for key in ("protocol","first","previous","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    a = p.parse_args()
    if a.action=="freeze" and a.first and a.previous:
        freeze(a.first,a.previous,a.output)
    elif a.action=="run" and a.protocol:
        execute(a.protocol,a.output)
    else:
        p.error("Incomplete handoff protocol arguments")


if __name__=="__main__":
    main()
