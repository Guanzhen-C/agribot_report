#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ROS_DOMAIN_ID=98 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset CYCLONEDDS_URI ROS_DISCOVERY_SERVER
source "$ROOT/scripts/env.sh"
source "$ROOT/.local/hil/install/local_setup.bash"
MOVEIT="${APPLE_RL_MOVEIT_PREFIX:-$ROOT/.local/apple_vision_rl/moveit/rootfs/opt/ros/humble}"
export APPLE_RL_MOVE_GROUP="$MOVEIT/lib/moveit_ros_move_group/move_group"
test -x "$APPLE_RL_MOVE_GROUP"
export AMENT_PREFIX_PATH="$MOVEIT:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$MOVEIT/lib:$MOVEIT/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$ROOT:$ROOT/experiments/apple_vision_rl:$ROOT/ros2_ws/src/agribot_hil_apple${PYTHONPATH:+:$PYTHONPATH}"
exec "$AGRIBOT_VISION_PYTHON" -m experiments.apple_vision_rl.paper.mechanical_view_graph "$@"
