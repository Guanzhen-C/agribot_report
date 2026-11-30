"""Separate a VLA early-close veto from physical stem capture at the same original park."""

import argparse
import base64
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import native_orchard_assay_transfer as drive, native_orchard_identity_transfer as identity
from . import native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save


SCHEMA = "original-orchard-stem-control-after-early-close-v161"


def score(adapter, demo, frozen_failure, out):
    from task_vla_wire import Action, GripFeedback, encode_feedback
    from vla_wire import connect_vla

    feedback = GripFeedback()
    rows = []
    with (connect_vla(adapter,out/"smolvla_shadow.log",whole_task=True) as predictor,
          np.load(demo,allow_pickle=False) as trajectory,
          np.load(frozen_failure,allow_pickle=False) as mobile):
        def predict(views, state, instruction):
            result = predictor.request(dict(views=base64.b64encode(views.tobytes()).decode("ascii"),
                                            state=state.tolist(),instruction=instruction))
            return result | dict(action=Action(result["action"]).name)
        old = predict(mobile["views"],mobile["state"],str(mobile["instruction"].item()))
        for i,(views,state,a) in enumerate(zip(trajectory["views"],trajectory["state"],trajectory["actions"],strict=True)):
            actual = Action(int(a))
            images,data = encode_feedback(state,views,feedback,predictor.metadata["view_schema"])
            result = predict(images,data,str(trajectory["instruction"].item()))
            rows.append(result|dict(step=i,executed_teacher=actual.name))
            feedback.completed(actual)
    return old,rows


def control(previous, out):
    import full_local as engine
    from parked_scene import VIEW_DISTANCE
    from task_vla_rollout import WholePick

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("94","1"):
        raise RuntimeError("This control accepts only private software simulation")
    registered, verified = (previous/n for n in ("protocol.json","verified_assay_transfer.json"))
    earlier = read(verified)
    original_trial = previous/"mobile/episode/trial"
    original = read(original_trial/"harvest.json")
    action = native.event(original["events"],"task_policy_step",step=2,guard_state="pregrasp",action="CLOSE")
    native.event(original["events"],"task_action_executed",action="PREGRASP")
    if earlier["schema"] != drive.SCHEMA or earlier["passed"] or earlier["actual_halt"] is None or (
            not action["accepted"] or any(e["event"]=="stem_contacts_confirmed" for e in original["events"])):
        raise ValueError("Control requires a witnessed early-close veto without physical contact")
    mobile_frame = original_trial/action["model_input"]
    selection = earlier["case"]
    authority = read(previous/"mobile/protocol.json")
    source,adapter = (Path(authority[k]) for k in ("source","adapter"))
    source_mission,_ = native.source_manifest(source)
    reference = earlier["actual_halt"]
    yaw = Rotation.from_quat(reference[3:]).as_euler("xyz")[2]
    park = [*reference[:2],float(yaw)]
    inputs = earlier["inputs"] | authority["inputs"] | fingerprints([registered,verified,mobile_frame,Path(__file__)])
    require_hashes(inputs)
    private = out/"input"
    (private/"rdk").mkdir(exist_ok=False,parents=True)
    for name in identity.FILES:
        (private/name).symlink_to(source/name)
    save(private/"rdk/mission.json",identity.with_pickup(source_mission,selection|dict(park=park)))
    plan = out/"protocol.json"
    save(plan,dict(schema=SCHEMA,case=selection,reference=str(previous),witnessed_base=reference,
                   exclusion="Mechanical control only; never include target 6 demonstrations in the frozen "
                             "adapter training or selection data under this held-out identity comparison.",
                   inputs=inputs | fingerprints([private/"rdk/mission.json"])))
    trial = out/"parked"
    original_prepare, observe, original_execute = engine.prepare, WholePick.observe, WholePick.execute

    def prepare(src,scene,*args,**kwargs):
        answer = original_prepare(src,scene,*args,**kwargs)
        native.check_clone(src,scene)
        return answer

    def observed(pick,step,*args,**kwargs):
        answer = observe(pick,step,*args,**kwargs)
        _,raw,wrist,overview,obs,_ = answer
        gap = drive.recorded_pose_gap(obs["base_in_world"],reference)
        if gap["position_m"] > .025 or gap["angle_rad"] > .05:
            raise RuntimeError("Stationary control differs too much from the measured mobile stop")
        left = round(math.dist(raw[2:5]*.5,pick.target+VIEW_DISTANCE*pick.direction),8) if (
                     pick.phase in ("pregrasp","at_stem")) else None
        pick.arm.event("native_stem_control_measurement",step=step,phase=pick.phase,wrist_stamp_ns=wrist,
                       overview_stamp_ns=overview,base=obs["base_in_world"],
                       tcp_in_base=(raw[2:5]*.5).tolist(),remaining_approach_m=left,**gap)
        return answer

    def execute(pick,action):
        if action.name.startswith("SELECT_"):
            identity.confirm_selection(selection,pick.choices,action.name)
        return original_execute(pick,action)

    argv = [engine.__file__,"--source",str(private),"--output",str(trial),"--record-vla-task","--arm-only",
            "--park-pose",*map(str,park),"--task-side",selection["side"],"--test-offset-mm","0"]
    error = None
    with (simulation_slot(),patch.object(sys,"argv",argv),patch.object(engine,"prepare",prepare),
          patch.object(WholePick,"observe",observed),patch.object(WholePick,"execute",execute)):
        try:
            engine.main()
        except (RuntimeError,TimeoutError,ValueError) as blocked:
            error = str(blocked)
    path = trial/"harvest.json"
    harvest = read(path)
    target = selection["target"]
    events = harvest["events"]
    measured = [e for e in events if e["event"]=="native_stem_control_measurement"]
    grasp = next((e for e in events if e["event"]=="stem_contacts_confirmed" and e["model"]==target),None)
    picked = (not error and harvest["harvested"]==[target] and grasp is not None and
              all(any(f"{target}::fruit::grasp_stem" in pair for _,pair in grasp["contacts"][str(i)]) for i in (1,2)) and
              bool(native.event(events,"vla_task_completed",model=target,scripted_demonstration=True)))
    demo = trial/"whole_task/demonstration.npz"
    old,rows = score(adapter,demo,mobile_frame,out) if picked else (None,[])
    if picked and (old["action"]!="CLOSE" or not np.allclose(old["scores"],action["scores"],atol=.002,rtol=0)):
        raise ValueError("Frozen model did not reproduce the exact mobile early-close evidence")
    result = dict(schema=SCHEMA, control_physically_completed=bool(picked), target=target, failure=error,
                  mobile_replay=old, parked_model_shadow=rows, measured=measured,
                  scope="Parked expert control and read-only frozen model replay; not a learned pick or driven endpoint.",
                  inputs=inputs | fingerprints([plan,path,*(p for p in (demo,trial/"scene/world.sdf") if p.is_file())]))
    save(out/"verified_pregrasp_control.json",result)
    print(json.dumps(dict(completed=picked,target=target,failure=error,
                         phases=[(r["executed_teacher"],r["action"]) for r in rows])),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    args = parser.parse_args()
    control(args.previous,args.output)
