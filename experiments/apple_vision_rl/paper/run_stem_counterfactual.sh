#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ROS_DOMAIN_ID=95 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
unset CYCLONEDDS_URI ROS_DISCOVERY_SERVER
source "$ROOT/scripts/env.sh"
export PYTHONPATH="$ROOT:$ROOT/experiments/apple_vision_rl${PYTHONPATH:+:$PYTHONPATH}"
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
exec "$AGRIBOT_VISION_PYTHON" -m experiments.apple_vision_rl.paper.stem_counterfactual_views "$@"
