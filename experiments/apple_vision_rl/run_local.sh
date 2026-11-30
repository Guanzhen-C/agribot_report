#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ROS_DOMAIN_ID=92 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset CYCLONEDDS_URI ROS_DISCOVERY_SERVER
source "$ROOT/scripts/env.sh"
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
for arg in "$@"; do
    case "$arg" in
        --model|--model=*)
            export PYTHONPATH="$ROOT/.local/apple_vision_rl/deps${PYTHONPATH:+:$PYTHONPATH}"
            exec "$AGRIBOT_VISION_PYTHON" "$ROOT/experiments/apple_vision_rl/simulate.py" "$@"
            ;;
    esac
done
exec /usr/bin/python3 "$ROOT/experiments/apple_vision_rl/simulate.py" "$@"
