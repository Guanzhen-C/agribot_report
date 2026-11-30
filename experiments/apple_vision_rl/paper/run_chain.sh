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
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
module=chain_collect
case "${1:-}" in
  repeat) module=chain_repeat; shift ;;
  screen) module=parking_screen; shift ;;
  joint) module=joint_collect; shift ;;
  pair) module=pair_collect; shift ;;
  tuck) module=transit_stow_study; shift ;;
  settled) module=settled_pose_study; shift ;;
  pose_reach) module=pose_reach; shift ;;
  anchored_reach) module=anchored_reach; shift ;;
  park_search) module=park_reach_search; shift ;;
  stem_band) module=stem_band; shift ;;
esac
exec "$AGRIBOT_VISION_PYTHON" -m "experiments.apple_vision_rl.paper.$module" "$@"
