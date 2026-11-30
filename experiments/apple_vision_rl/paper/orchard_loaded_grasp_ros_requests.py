"""Send the rehearsal and live-carry constraints using native ROS message fields."""

import argparse
from pathlib import Path
from unittest.mock import patch

from ..parked_scene import JOINTS
from . import orchard_loaded_grasp_selection as trial
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def make_request(state, goals, attitude):
    from geometry_msgs.msg import Quaternion
    from moveit_msgs.msg import Constraints, JointConstraint, OrientationConstraint
    from moveit_msgs.srv import GetMotionPlan

    request = GetMotionPlan.Request()
    motion = request.motion_plan_request
    motion.group_name, motion.pipeline_id, motion.planner_id = "arm", "ompl", "RRTConnectkConfigDefault"
    motion.start_state = state
    motion.allowed_planning_time, motion.num_planning_attempts = 4., 2
    motion.max_velocity_scaling_factor = motion.max_acceleration_scaling_factor = .65
    x, y, z, w = attitude.as_quat().tolist()
    limit = trial.custody.MAX_PER_AXIS_RAD
    cone = OrientationConstraint(link_name="manipulator_tcp", orientation=Quaternion(x=x, y=y, z=z, w=w),
        absolute_x_axis_tolerance=limit, absolute_y_axis_tolerance=limit, absolute_z_axis_tolerance=limit,
        weight=1., parameterization=OrientationConstraint.ROTATION_VECTOR)
    cone.header.frame_id = "base_link"
    motion.path_constraints.orientation_constraints.append(cone)
    motion.goal_constraints = [Constraints(joint_constraints=[JointConstraint(joint_name=name,
        position=float(value), tolerance_above=.00085, tolerance_below=.00085, weight=1.)
        for name, value in zip(JOINTS, q, strict=True)]) for q in goals]
    return request


def request_plan(arm, state, goals, attitude):
    from moveit_msgs.srv import GetMotionPlan

    request = make_request(state, goals, attitude)
    response = arm.call("/plan_kinematic_path", GetMotionPlan, request, timeout=14.).motion_plan_response
    if response.error_code.val != 1:
        raise RuntimeError(f"Orientation-constrained native planning error {response.error_code.val}")
    return response.trajectory.joint_trajectory


def prepare(source, out):
    protocol = source/"protocol.json"
    config = read(protocol)
    evidence = []
    for case in config["tasks"]:
        key = case["key"]
        receipt, trace = [source/"results"/(key+suffix) for suffix in (".json", ".log")]
        if (read(receipt)["verified"] or "Quaternion.__init__() takes 1 positional argument" not in trace.read_text()
                or (source/"trials"/key/"arm_commands.jsonl").is_file()):
            raise ValueError("A native message-construction refusal before arm motion is required")
        evidence.extend((receipt, trace))
    pins = config["inputs"] | fingerprints([protocol, Path(__file__), *evidence])
    require_hashes(pins)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"protocol.json", config | dict(inputs=pins, ros_quaternion_encoding="named original ROS fields"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    p.add_argument("--root", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--source", type=lambda s: Path(s).resolve())
    p.add_argument("--key")
    args = p.parse_args()
    if args.command == "prepare":
        if args.source is None:
            p.error("Pass the original rehearsals which did not start")
        prepare(args.source, args.root)
    elif args.command == "worker":
        with patch.object(trial.custody, "request_plan", request_plan):
            trial.worker(args.root, args.key)
    else:
        with patch.object(trial.frontier.batch, "__spec__", __spec__):
            trial.frontier.batch.campaign(args.root)
