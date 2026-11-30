"""Development-only native wrist acquisition on the pre-existing held-out route."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import WRIST_FOV
from task_vla_rollout import quaternion, xyz
from task_vla_wire import OVERVIEW_FOV
from . import heldout_missions, stem_transport_centered
from .approach_capture import fingerprints, require_hashes
from .chain_oracle import GRIPPER, pose_parts
from .chain_runtime import camera_pose
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .stem_match_plan import pose_gap
from .wrist_view_geometry import HYPOTHESES, ROLLS, corroborates, depth_cue, gaze, qualified


SCHEMA = "native-wrist-cue-recovery-pilot-v1"
MAX_EXECUTED = 6
MAX_IK = 18


def freeze(study, tree, uv, output):
    cfg = heldout_missions.plans(study)
    station, = [r for r in cfg["cohort"] if r["tree"]==tree and r["status"]=="scheduled"]
    if station["side"] is not None:
        raise ValueError("This pilot does not reinterpret a registered left/right pair")
    report = study/"native_audit.json"
    result, = [r for r in read(report)["attempts"] if (r["tree"],r["mode"])==(tree,"temporal")]
    require_hashes(result["sources"])
    if result["error"]!="No qualified apple in the visual work envelope":
        raise ValueError("Pilot requires the recorded camera-admission failure")
    native = study/"runs"/f"tree_{tree:03d}_temporal/whole_task/visual_target_frame.npz"
    with np.load(native,allow_pickle=False) as raw:
        depth_cue(raw["depth_m"],raw["camera_in_base"],float(raw["fov"]),uv)
    save(output,dict(schema=SCHEMA,study=str(study),tree=tree,pixel=uv,hypotheses=list(HYPOTHESES),
                      inputs=fingerprints([Path(__file__),Path(__file__).with_name("wrist_view_geometry.py"),
                        Path(__file__).with_name("run_wrist_recovery.sh"),study/"trial_plan.json",report,native,
                        Path(station["protocol"])]),
                      scope="Post-failure, a manually pointed 2D pixel seeds gaze only. Fresh pixels must establish identity."))


def inspect_wrist(arm, path, detector, shoulder):
    before = arm.wait_observation()["base_in_world"]
    p,q = pose_parts(arm.fk(link=GRIPPER))
    origin, orientation = camera_pose(p,q)
    frame = arm.fresh_wrist()
    after = arm.wait_observation()["base_in_world"]
    p1,q1 = pose_parts(arm.fk(link=GRIPPER))
    pos, ang = pose_gap(before,after)
    if pos>.003 or ang>.015 or math.dist(p,p1)>.002 or (q.inv()*q1).magnitude()>.018:
        raise RuntimeError("Wrist RGB-D was not acquired at a stationary measured view")
    calibrated = [*origin,*orientation.as_quat()]
    rgb,depth,stamp = frame
    options,probability = detector.predict(rgb[::2,::2],depth[::2,::2],calibrated,WRIST_FOV,shoulder)
    np.savez_compressed(path,rgb=rgb,depth_m=depth,probability=probability,stamp_ns=stamp,
                        camera_in_base=calibrated,fov=WRIST_FOV,shoulder=shoulder,base_in_world=before,
                        shell_in_base=[*p,*q.as_quat()])
    return calibrated,frame,options


def execute(protocol, output):
    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("Wrist recovery is isolated to the local simulated arm")
    design = read(protocol)
    require_hashes(design["inputs"])
    if design["schema"]!=SCHEMA or design["hypotheses"]!=[list(item) for item in HYPOTHESES]:
        raise ValueError("Invalid or modified wrist recovery registration")
    original = stem_transport_centered.CenteredRollout

    class WristRecovery(original):
        def qualify_visual_target(self, **envelope):
            if self.visual_pair or not self.paper_solo or envelope:
                raise ValueError("This pilot preserves single-target instructions only")
            arm = self.arm
            frame, candidates, front, shoulder, _ = self.detect_visual_targets("visual_target_frame.npz")
            before = next((r for r in candidates if r["coarse_reach"]),None)
            arm.event("paper_visual_target_proposed",candidates=candidates,chosen=before,frame_stamp_ns=frame[2],
                      **self.visual_target.provenance)
            if before is not None:
                self.bind_visual_target(before,frame)
                arm.event("wrist_recovery_not_required")
                return
            if (not arm.parking_engaged or arm.report.get("held_fruit") or
                    any(abs(j*OPEN_M-OPEN_M)>.0004 for j in arm.opening())):
                raise RuntimeError("Scanning requires the engaged fixture and empty, open fingers")
            cue = depth_cue(frame[1],front,OVERVIEW_FOV,design["pixel"])
            arm.event("wrist_recovery_initial_cue",pixel=design["pixel"],sensor_point_in_base=cue.tolist(),
                      original_frame_stamp_ns=frame[2],input="registered 2D user cue plus native depth; no model pose")
            anchor_base = arm.wait_observation()["base_in_world"]
            arm.environment(arm.wait_observation())
            previous = []
            moves = queries = 0
            for i, hypothesis in enumerate(HYPOTHESES):
                if moves>=MAX_EXECUTED or queries>=MAX_IK:
                    break
                for roll in ROLLS:
                    queries += 1
                    if queries>MAX_IK:
                        break
                    try:
                        tcp,q = gaze(cue,shoulder,hypothesis,roll)
                        start = arm.state()
                        target = arm.ik(tcp,q,start)
                        tr = arm.plan(start,target)
                    except (ValueError,RuntimeError) as e:
                        arm.event("wrist_recovery_motion_rejected",index=i,roll_deg=roll,error=str(e))
                        continue
                    arm.event("wrist_recovery_motion_planned",index=i,roll_deg=roll,hypothesis=hypothesis)
                    arm.execute(tr)
                    moves += 1
                    base = arm.wait_observation()["base_in_world"]
                    dx,ang = pose_gap(anchor_base,base)
                    if dx>.004 or ang>.018 or not arm.parking_engaged:
                        raise RuntimeError("Parked base moved during an optical recovery")
                    saved = self.directory/f"wrist_recovery_{i:02d}.npz"
                    camera,measured,choices = inspect_wrist(arm,saved,self.visual_target,shoulder)
                    chosen = qualified(choices,cue)
                    row = dict(index=i,camera=camera,stamp_ns=measured[2],target=chosen,path=str(saved),
                               candidates=choices,sha256=fingerprints([saved])[str(saved.resolve())])
                    arm.event("wrist_recovery_observation",**row)
                    if chosen is not None:
                        witness = next((other for other in previous if corroborates(other,row)),None)
                        if witness:
                            arm.event("wrist_recovery_two_views",before=witness["path"],after=row["path"],
                                      separation_m=math.dist(witness["camera"][:3],camera[:3]),
                                      center_difference_m=math.dist(witness["target"]["center_in_base"],chosen["center_in_base"]),
                                      query_count=queries,executed=moves)
                            self.bind_visual_target(chosen,measured)

                            def scout(model):
                                # Keep the wrist pixel in its native geometry. The overview is still the chassis stream.
                                arm.environment(arm.wait_observation())
                                return self.paper_chain.rank(model,source="wrist")

                            self.paper_chain.scout_and_rank = scout
                            return
                        previous.append(row)
                    break
            arm.event("wrist_recovery_exhausted",executed=moves,queries=queries,valid=len(previous))
            raise RuntimeError("No consistent pair of native wrist observations for the same image cue")

    try:
        stem_transport_centered.CenteredRollout = WristRecovery
        heldout_missions.run(Path(design["study"]),design["tree"],"temporal",output)
    finally:
        stem_transport_centered.CenteredRollout = original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    for key in ("study","protocol","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key=="output")
    p.add_argument("--tree",type=int)
    p.add_argument("--pixel",type=int,nargs=2)
    a = p.parse_args()
    if a.action=="freeze" and None not in (a.study,a.tree,a.pixel):
        freeze(a.study,a.tree,a.pixel,a.output)
    elif a.action=="run" and a.protocol:
        execute(a.protocol,a.output)
    else:
        p.error("Incomplete registered wrist recovery arguments")


if __name__=="__main__":
    main()
