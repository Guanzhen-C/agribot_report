#!/usr/bin/env bash
# One original-orchard software harvest, using the app's already materialized scene.
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == "--harness" ]]; then
  shift
  exec /usr/bin/python3 -B "$root/experiments/apple_grasp/run_mission.py" "$@"
fi
workspace="${AGRIBOT_HIL_WORKSPACE:-$root/.local/hil}"
output="$1"
gui="${2:-true}"
export ROS_DOMAIN_ID=37 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset ROS_DISCOVERY_SERVER CYCLONEDDS_URI AGRIBOT_HIL_PC_ZQWL_SERIAL
export AGRIBOT_ORBOT_SOFTWARE=1 AGRIBOT_ORBOT_RUN_DIRECTORY="$output"
export AGRIBOT_HIL_SCENE_ROOT="$workspace/runtime/ackermann_apple"
export AGRIBOT_HIL_PLUGIN_ROOT="$workspace/plugins"
export GAZEBO_MODEL_PATH="$root/ros2_ws/src/agribot_ackermann_mppi/models:$root/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
source /opt/ros/humble/setup.bash
source "$root/ros2_ws/install/setup.bash"
source "$workspace/install/local_setup.bash"
if ! ros2 pkg prefix moveit_ros_move_group >/dev/null 2>&1; then
  moveit="${AGRIBOT_MOVEIT_PREFIX:-$root/.local/apple_vision_rl/moveit/rootfs/opt/ros/humble}"
  if [[ ! -x "$moveit/lib/moveit_ros_move_group/move_group" ]]; then
    echo "ERROR: install MoveIt 2 for ROS Humble to run the orchard RGB-D arm." >&2
    exit 4
  fi
  export AMENT_PREFIX_PATH="$moveit:$AMENT_PREFIX_PATH"
  export LD_LIBRARY_PATH="$moveit/lib:$moveit/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec ros2 launch "$root/experiments/orbot_baseline/visual_pc.launch.py" "gui:=$gui"
