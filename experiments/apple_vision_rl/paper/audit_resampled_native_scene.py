"""Collision-check archived VLA alternatives in an isolated original orchard; never move the arm."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import sha256
from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver,check_certificate
from . import continuous_orchard_live as live
from .approach_capture import fingerprints,require_hashes
from .archived_branch_preferences import archive_fruit
from .audit_native_limit_alternatives import rebuild
from .joint_stations import read,save
from .limit_guarded_native_vla import RECOVER_RAD,reserves


def evaluate(a):
    import full_local as engine
    import rclpy
    from moveit_msgs.srv import GetStateValidity

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1") or
            os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The read-only audit requires the private software simulator")
    source=read(a.proposals)
    matching=[row for row in source["checks"] if Path(row["stop"]["run"])==a.run]
    if not matching or any(row["stop"]!=matching[0]["stop"] for row in matching):
        raise ValueError("The signed proposals must share one original physical stop")
    archived=matching[0]["stop"]
    pins=source["inputs"]|fingerprints([a.proposals,Path(__file__)])
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    root,scene=Path(archived["scene"]),a.output/"scene"
    pins |= rebuild(root,scene)
    geometry=scene/"rdk/arm_environment.json"
    shutil.copyfile(archived["arm_environment"],geometry)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"]=str(scene)
    model=NativeChunk(scene/"vehicle.urdf")
    bounds=live.limits(scene/"vehicle.urdf")
    state,feedback=np.asarray(archived["state"]),np.asarray(archived["feedback"])
    axes=np.asarray(archived["wrist_axes"],dtype=int)-1
    fruits=archive_fruit(root/"world.sdf")
    selected=[(row["model"],bank["temperature"],r) for row in matching for bank in row["banks"]
              for r in bank["shortlist"][:a.top]]
    results=[]
    if selected:
        with ExitStack() as stack:
            rclpy.init(args=[])
            stack.callback(rclpy.try_shutdown)
            live.bringup(engine,stack,scene,a.output)
            stack.enter_context(engine.navigation_bridge()).permit(False)
            arm=live.observed_arm(engine)(scene/"rdk",a.output)
            stack.callback(arm.destroy_node)
            observed=arm.wait_observation()
            found={r["model"]:r for r in observed["fruits"]}
            if set(fruits)!=set(found) or any(math.dist(p[:3],found[k]["socket_in_world"])>.004 or
                    (Rotation.from_euler("xyz",p[3:]).inv()*Rotation.from_quat(found[k]["orientation_in_world"])).magnitude()>.06
                    for k,p in fruits.items()):
                raise ValueError("The reconstructed fruit poses differ from the archive")
            arm.environment(observed|dict(base_in_world=archived["measured_base"],fruits=[
                found[k]|dict(socket_in_world=p[:3].tolist(),
                orientation_in_world=Rotation.from_euler("xyz",p[3:]).as_quat().tolist()) for k,p in fruits.items()]))
            if sha256(geometry)!=pins[archived["arm_environment"]]:
                raise ValueError("The reconstruction did not retain the native collision geometry")
            for label,temperature,choice in selected:
                commands,q=np.asarray(choice["actions"]),np.asarray(choice["joints"])
                check_certificate(model,state,commands,q)
                queries,pairs=0,set()

                def valid(joint):
                    nonlocal queries
                    request=GetStateValidity.Request(robot_state=arm.state(joint),group_name="arm")
                    response=arm.call("/check_state_validity",GetStateValidity,request,timeout=3.)
                    queries+=1
                    pairs.update(tuple(sorted((c.contact_body_1,c.contact_body_2))) for c in response.contacts)
                    return response.valid

                row=dict(model=label,temperature=temperature,sample=choice["sample"],segments=0,
                         guard=False,recovered_inward=False)
                try:
                    path=compile_timed_prefix(state[:8],commands,1,1,feedback,*bounds,
                        cert_solver(state[:8],commands,q),valid,model.arm.pose)
                except (ValueError,RuntimeError) as failure:
                    row["reason"]=str(failure)
                else:
                    begin,_minimum,end,ok=reserves(path,bounds)
                    gain=float((end[axes]-begin[axes]).min())
                    row.update(segments=len(path.segments),reason=path.skipped,guard=ok,gain_rad=gain,
                               recovered_inward=ok and gain>=RECOVER_RAD)
                results.append(row|dict(queries=queries,contact_pairs=sorted(pairs)))
    if (a.output/"arm_commands.jsonl").exists():
        raise RuntimeError("A read-only audit must not publish arm commands")
    require_hashes(pins)
    save(a.output/"collision_replay.json",dict(stop=archived,checks=results,inputs=pins|
        fingerprints([geometry,scene/"world.sdf"]),scope="Archived stock collision and limit query only; no motion dispatched."))
    print(json.dumps(dict(site=archived["site"],selected=len(selected),guard=sum(r["guard"] for r in results),
                          inward=sum(r["recovered_inward"] for r in results))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("proposals","run","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--top",type=int,choices=range(1,9),default=3)
    evaluate(p.parse_args())
