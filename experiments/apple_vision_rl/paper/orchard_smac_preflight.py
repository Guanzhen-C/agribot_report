"""Query the unmodified Nav2 planner before scheduling any loaded exit motion."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time

import yaml

from .approach_capture import fingerprints, require_hashes
from .cargo_curve import CORRIDOR_M, corridor_distances
from .heldout_results import unique
from .joint_routes import arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_support_departure import record_pose


SCHEMA = "same-nav2-planner-preflight-v1"
DOMAIN = "99"


def departure_start(run):
    mission = read(run/"mission.json")
    event = unique(mission["events"],"planning",phase="mobile_with_cargo")
    if event is None:
        raise ValueError(f"No observed loaded departure planning request in {run}")
    ticks = [json.loads(line) for line in (run/"nav_truth.jsonl").open()]
    sample = min(ticks,key=lambda t:abs(t["sim_time_sec"]-event["sim_time"]))
    if abs(sample["sim_time_sec"]-event["sim_time"])>.18:
        raise ValueError("No timely measured parked pose for the original loaded request")
    return record_pose(sample["pose"])


def bearing(value):
    return 2.*math.atan2(value.z,value.w)


def assess(grid, footprint, padded, reference, start, planned):
    if len(planned)<2:
        return dict(clear=False,reason="missing_native_plan")
    length = sum(math.dist(a[:2],b[:2]) for a,b in zip(planned,planned[1:]))
    delta = float(corridor_distances(reference,planned).max())
    native = blocked_segment(grid,planned,footprint)
    padded_block = blocked_segment(grid,reference,padded)
    direct = math.dist(start[:2],reference[-1][:2])
    return dict(clear=length<=1.8*direct+.30 and delta<=CORRIDOR_M and native is None and padded_block is None,
                length_m=length,native_gap_m=delta,native_block=native,padded_block=padded_block)


def planner(grid, nav_config, base, out):
    import rclpy
    from action_msgs.msg import GoalStatus
    from full_local import managed
    from geometry_msgs.msg import PoseStamped, TransformStamped
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState
    from nav2_msgs.action import ComputePathThroughPoses
    from rclpy.action import ActionClient
    from tf2_ros import StaticTransformBroadcaster

    rclpy.init()
    node = rclpy.create_node("orchard_smac_admission")

    def wait(future, maximum=25.):
        rclpy.spin_until_future_complete(node,future,timeout_sec=maximum)
        if not future.done() or future.result() is None:
            raise TimeoutError("Planner-only query did not return")
        return future.result()

    def transform():
        t = TransformStamped()
        t.header.frame_id,t.child_frame_id = "map","base_link"
        t.header.stamp = node.get_clock().now().to_msg()
        t.transform.translation.x,t.transform.translation.y = base[:2]
        t.transform.rotation.z,t.transform.rotation.w = math.sin(base[2]/2),math.cos(base[2]/2)
        return t

    def pose(point):
        x,y,h = map(float,point)
        p = PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = node.get_clock().now().to_msg()
        p.pose.position.x,p.pose.position.y = x,y
        p.pose.orientation.z,p.pose.orientation.w = math.sin(h/2),math.cos(h/2)
        return p

    def query(start, goals):
        request = ComputePathThroughPoses.Goal(planner_id="GridBased",use_start=True,start=pose(start),
                                               goals=[pose(p) for p in goals])
        begin = time.monotonic()
        handle = wait(client.send_goal_async(request))
        if not handle.accepted:
            return [],"rejected",time.monotonic()-begin
        result = wait(handle.get_result_async(),30.)
        status = "succeeded" if result.status==GoalStatus.STATUS_SUCCEEDED else f"action_{result.status}"
        path = [[float(p.pose.position.x),float(p.pose.position.y),bearing(p.pose.orientation)]
                for p in result.result.path.poses] if status=="succeeded" else []
        return path,status,time.monotonic()-begin

    try:
        tf = StaticTransformBroadcaster(node)
        tf.sendTransform(transform())
        with ExitStack() as jobs:
            for name,pkg,args in (("map_server","nav2_map_server",["-p",f"yaml_filename:={grid.path}"]),
                                  ("planner_server","nav2_planner",[])):
                jobs.enter_context(managed(name,["ros2","run",pkg,name,"--ros-args","--params-file",str(nav_config),*args],out))
                change = node.create_client(ChangeState,f"/{name}/change_state")
                if not change.wait_for_service(timeout_sec=15.):
                    raise TimeoutError(f"{name} unavailable on isolated domain")
                for step in (Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE):
                    request = ChangeState.Request(transition=Transition(id=step))
                    if not wait(change.call_async(request)).success:
                        raise RuntimeError(f"Cannot activate local {name}")
            client = ActionClient(node,ComputePathThroughPoses,"/compute_path_through_poses")
            if not client.wait_for_server(timeout_sec=10.):
                raise TimeoutError("Smac action unavailable")
            yield query
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run(root,destination):
    from contextlib import contextmanager

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=(DOMAIN,"1"):
        raise RuntimeError("Use a private local planner-only ROS domain")
    C = contextmanager(planner)
    original = read(root/"wheel_support.json")
    alternative = read(root/"alternate_exit/new_exit.json")
    require_hashes(original["inputs"]|alternative["inputs"])
    slug = f"tree_{original['tree']:03d}"
    res = {c:root/c/slug/"learned"/"runs"/f"{slug}_mechanical_q" for c in
           ("nominal","preview","fixed","alternate_exit")}
    compare = res["alternate_exit"]
    raw = [f for case in res.values() for f in (case/"nav_truth.jsonl",case/"mission.json")]
    initial = {name:departure_start(case) for name,case in res.items()}
    paper = read(compare/"mission.json")
    nav_file = compare/"scene/rdk/nav2.yaml"
    info = paper["manifest"]["mobile_research"]["map"]
    grid = Grid.read(Path(info["research_yaml"]))
    footprint = info["footprint"]
    guard = read(root/"alternate_exit/route/routes.json")
    padded = footprint_rectangle(footprint,guard["padding_m"])
    settings = yaml.safe_load(nav_file.read_text())
    for params in (settings["planner_server"]["ros__parameters"],settings["map_server"]["ros__parameters"],
                   settings["global_costmap"]["global_costmap"]["ros__parameters"]):
        params["use_sim_time"] = False
    destination.mkdir(exist_ok=False,parents=True)
    local_config = destination/"nav2_wall_clock.yaml"
    with local_config.open("x") as stream:
        yaml.safe_dump(settings,stream)
    base = original["edge"]["path"][0]
    length = original["edge"]["arc_length_m"]
    options = [dict(index=None,curvature=0.,end=original["edge"]["path"][-1])]+[
        row for row in alternative["rows"] if "support_cost" in row]
    results = []
    with C(grid,local_config,base,destination) as ask:
        for opt in options:
            curva = opt["curvature"]
            samples = math.ceil(length/.015)
            reference = [arc(base,curva,i*length/samples) for i in range(samples+1)]
            goals = ([arc(base,curva,p*length) for p in (.33,.67)] if curva else [])+[opt["end"]]
            traces = []
            for name,origin in initial.items():
                planned,status,dt = ask(origin,goals)
                proof = assess(grid,footprint,padded,reference,origin,planned)
                traces.append(dict(start=name,pose=origin,status=status,wall_s=dt,plan=planned,**proof))
            item = dict(index=opt["index"],k=curva,goals=goals,checks=traces,qualified=all(p["clear"] for p in traces))
            results.append(item)
            print(json.dumps(dict(index=item["index"],curvature=curva,qualified=item["qualified"],
                                  statuses=[p["status"] for p in traces])),flush=True)
    save(destination/"comparison.json",dict(schema=SCHEMA,inputs=fingerprints([Path(__file__),local_config,
        root/"wheel_support.json",root/"alternate_exit/new_exit.json",root/"alternate_exit/route/routes.json",
        nav_file,grid.path,grid.image_path,*raw]),starts=initial,results=results,
        scope="Native Smac through exact waypoints from four measured post-deposit poses. Same cropped map, costs "
              "and kinematic limits, explicit starts and wall clock for repeatable planning only. "
              "No drive, contact or alternate load-completion claim."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    opts = p.parse_args()
    run(opts.root,opts.output)


if __name__=="__main__":
    main()
