#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ROS_DOMAIN_ID=95 ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION="${APPLE_RL_RMW:-rmw_fastrtps_cpp}"
unset CYCLONEDDS_URI ROS_DISCOVERY_SERVER
source "$ROOT/scripts/env.sh"
export PYTHONPATH="$ROOT:$ROOT/experiments/apple_vision_rl${PYTHONPATH:+:$PYTHONPATH}"
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
module=survey
case "${1:-}" in
  body) module=body_capture; shift ;;
  mask) module=survey_counterfactual; shift ;;
  mounted) module=mounted_interventions; shift ;;
  pair) module=pair_survey; shift ;;
  active) module=active_view_data; shift ;;
  remove-pair) module=pair_removals; shift ;;
esac
exec "$AGRIBOT_VISION_PYTHON" -m "experiments.apple_vision_rl.paper.$module" "$@"
