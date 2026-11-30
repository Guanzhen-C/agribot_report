"""Check stock orchard wood against the stowed Lite6 before scheduling capture parks."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import read_trace
from .joint_stations import read, save
from .native_orchard_transfer import world


DOMAIN = "99"
SCHEMA = "orchard-wood-stow-preflight-v1"


def parked_appearance(park, measure, index):
    x,y,yaw = park
    gap,near = index.query([x,y])
    measured = measure[near]
    roll,pitch,_ = Rotation.from_quat(measured[3:]).as_euler("xyz")
    q = Rotation.from_euler("xyz",[roll,pitch,yaw]).as_quat()
    return [x,y,float(measured[2]),*q.tolist()],float(gap)


@contextmanager
def inspector(config, destination, scene, wood_cache):
    import rclpy
    from full_local import managed
    from geometry_msgs.msg import Point
    from moveit_msgs.msg import CollisionObject, PlanningScene, RobotState
    from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
    from sensor_msgs.msg import JointState
    from shape_msgs.msg import Mesh, MeshTriangle
    from orchard_data import local_wood_mesh
    from agribot_hil_apple.harvest import FINGERS, JOINTS, STOW, pose, world_to_base

    rclpy.init()
    node = rclpy.create_node("orchard_station_wood_preflight")

    def ask(client, request):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node,future,timeout_sec=15.)
        if not future.done() or future.result() is None:
            raise TimeoutError(f"No response from {client.srv_name}")
        return future.result()

    def check(base):
        wood = local_wood_mesh(scene,wood_cache,base)
        vertices = world_to_base(wood["vertices_in_world"],base)
        shape = Mesh(vertices=[Point(x=float(a),y=float(b),z=float(c)) for a,b,c in vertices],
                     triangles=[MeshTriangle(vertex_indices=t) for t in wood["triangles"]])
        collision = CollisionObject(id="orchard_branches",operation=CollisionObject.ADD,
                                    meshes=[shape],mesh_poses=[pose([0.,0.,0.])])
        collision.header.frame_id = "base_link"
        planning = PlanningScene(is_diff=True,robot_state=RobotState(is_diff=True))
        planning.world.collision_objects = [collision]
        if not ask(apply,ApplyPlanningScene.Request(scene=planning)).success:
            raise RuntimeError("MoveIt rejected the original stationary wood geometry")
        state = RobotState(is_diff=True,joint_state=JointState(name=JOINTS+FINGERS,position=STOW))
        result = ask(valid,GetStateValidity.Request(robot_state=state,group_name="arm"))
        return dict(clear=result.valid, contacts=[[c.contact_body_1,c.contact_body_2] for c in result.contacts])

    try:
        command = [os.environ["APPLE_RL_MOVE_GROUP"],"--ros-args","--params-file",str(config),"-p","use_sim_time:=false"]
        with managed("move_group_stow_preflight",command,destination):
            apply = node.create_client(ApplyPlanningScene,"/apply_planning_scene")
            valid = node.create_client(GetStateValidity,"/check_state_validity")
            if not apply.wait_for_service(timeout_sec=20.) or not valid.wait_for_service(timeout_sec=20.):
                raise TimeoutError("The isolated MoveIt scene or validity service did not start")
            yield check
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run(reference, plan, wood, destination, probes):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1"):
        raise RuntimeError("Use the private local planning-only domain")
    fixed = reference/"verified_collection.json"
    route, passed = read(plan),read(fixed)
    require_hashes(route["inputs"]|passed["inputs"])
    if not passed["full_route"] or route["pass_order"] != list(range(1,24)):
        raise ValueError("Require the original route and completed physical reference")
    scene, config = reference/"scene/world.sdf", reference/"scene/rdk/arm_moveit.yaml"
    trace = reference/"nav_truth.jsonl"
    rows = np.asarray([t["pose"] for t in read_trace(trace) if t["permitted"]])
    index = cKDTree(rows[:,:2])
    cases = [dict(sites=leg["harvest"]["sites"],nominal_pose=leg["harvest"]["pose"])
             for leg in route["legs"] if leg["harvest"]]
    destination.mkdir(parents=True,exist_ok=False)
    outcomes, calibration = [], []
    with inspector(config,destination,world(scene),wood) as check:
        for row in passed["captures"]:
            base = row["actual_base_in_world"]
            result = check(base)
            if not result["clear"]:
                raise RuntimeError(f"Preflight does not reproduce the known clear stow for {row['site']}")
            calibration.append(dict(site=row["site"],pose=base,**result))
        for base in probes:
            calibration.append(dict(site="manually supplied measured pose",pose=base,**check(base)))
        for case in cases:
            base, gap = parked_appearance(case["nominal_pose"],rows,index)
            if gap > 1.:
                outcomes.append(case|dict(clear=None,reason="No nearby measured base orientation or height"))
            else:
                outcomes.append(case|dict(estimated_base=base,measurement_gap_m=gap,**check(base)))
    save(destination/"stow_screen.json",dict(schema=SCHEMA,outputs=outcomes,calibration=calibration,
         inputs=fingerprints([fixed,plan,config,scene,trace,wood,Path(__file__)]),
         scope="Wood and stowed arm only at approximate park poses. No actual parking, survey of grasp trajectories or go-ahead for hardware."))
    print(json.dumps(dict(candidates=len(outcomes),clear=sum(r["clear"] is True for r in outcomes),
                         unknown=sum(r["clear"] is None for r in outcomes),probe_clear=[p["clear"] for p in calibration])),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","plan","wood","output"):
        parser.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--measured-probe",type=float,nargs=7,action="append",default=[])
    args = parser.parse_args()
    run(args.reference,args.plan,args.wood,args.output,args.measured_probe)
