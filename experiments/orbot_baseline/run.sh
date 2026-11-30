#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export GAZEBO_MASTER_URI=http://127.0.0.1:38393 GAZEBO_IP=127.0.0.1
export AGRIBOT_REPORT_STATE_HOME="$ROOT/.local/apple_vision_rl/route_state"
export APPLE_RESEARCH_ARM_CLOCK_PLUGIN="${APPLE_RESEARCH_ARM_CLOCK_PLUGIN:-$ROOT/.local/apple_vision_rl/build/arm_clock_326/libapple_research_arm_clock.so}"
unset ROS_DISCOVERY_SERVER
export CYCLONEDDS_URI='<CycloneDDS><Domain id="93"><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>75</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
source "$ROOT/scripts/env.sh"
source "$ROOT/.local/hil/install/local_setup.bash"
MOVEIT="${APPLE_RL_MOVEIT_PREFIX:-$ROOT/.local/apple_vision_rl/moveit/rootfs/opt/ros/humble}"
export APPLE_RL_MOVE_GROUP="$MOVEIT/lib/moveit_ros_move_group/move_group"
export AMENT_PREFIX_PATH="$MOVEIT:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$MOVEIT/lib:$MOVEIT/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$ROOT:$ROOT/experiments/apple_vision_rl:$ROOT/.local/apple_vision_rl/deps:$ROOT/ros2_ws/src/agribot_hil_apple${PYTHONPATH:+:$PYTHONPATH}"
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/.local/hil/plugins:$ROOT/.local/hil/install/ros2_linkattacher/lib:$ROOT/ros2_ws/install/agribot_ackermann_mppi/lib:$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
exec "$AGRIBOT_VISION_PYTHON" -u -m experiments.orbot_baseline.run "$@"
