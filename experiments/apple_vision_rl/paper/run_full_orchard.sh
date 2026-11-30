#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$ROOT:$ROOT/experiments/apple_vision_rl${PYTHONPATH:+:$PYTHONPATH}"
command="${1:-}"
case "$command" in
  inventory) module=full_orchard_route; domain=99 ;;
  coverage) module=full_orchard_coverage; domain=99 ;;
  atlas) module=full_orchard_park_atlas; domain=99 ;;
  plan) module=full_orchard_batch_queue; domain=99 ;;
  align) module=full_orchard_aligned_plan; domain=99 ;;
  rejoin) module=full_orchard_rejoin_plan; domain=99 ;;
  campaign) module=full_orchard_campaign; domain=99 ;;
  rolling) module=full_orchard_rolling_campaign; domain=99 ;;
  stow) module=full_orchard_stow_preflight; domain=99 ;;
  arm) module=full_orchard_arm_preflight; domain=98 ;;
  capture) module=full_orchard_collect; domain=94 ;;
  audit) module=full_orchard_dataset; domain=99 ;;
  freeze|fit|fit-adjacent)
    shift
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    export PYTHONPATH="${APPLE_RL_VLA_DEPS:-$ROOT/.local/apple_vision_rl/vla/deps}:$PYTHONPATH"
    if [[ "$command" == fit-adjacent ]]; then
      exec "${APPLE_RL_VLA_PYTHON:-python3.12}" -m experiments.apple_vision_rl.paper.full_orchard_phase_adjacent_fit "$@"
    fi
    exec "${APPLE_RL_VLA_PYTHON:-python3.12}" -m experiments.apple_vision_rl.paper.full_orchard_fitting "$command" "$@"
    ;;
  *)
    printf 'Usage: %s {inventory|coverage|atlas|plan|align|rejoin|campaign|rolling|stow|arm|capture|audit|freeze|fit|fit-adjacent} ...\n' "$0" >&2
    exit 2
    ;;
esac
shift
export ROS_DOMAIN_ID="$domain" ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export AGRIBOT_REPORT_STATE_HOME="${AGRIBOT_REPORT_STATE_HOME:-$ROOT/.local/apple_vision_rl/route_state}"
unset ROS_DISCOVERY_SERVER
export CYCLONEDDS_URI="<CycloneDDS><Domain id=\"$domain\"><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>75</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>"
source "$ROOT/scripts/env.sh"
source "$ROOT/.local/hil/install/local_setup.bash"
MOVEIT="${APPLE_RL_MOVEIT_PREFIX:-$ROOT/.local/apple_vision_rl/moveit/rootfs/opt/ros/humble}"
export APPLE_RL_MOVE_GROUP="$MOVEIT/lib/moveit_ros_move_group/move_group"
export AMENT_PREFIX_PATH="$MOVEIT:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$MOVEIT/lib:$MOVEIT/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$ROOT/.local/apple_vision_rl/deps:$ROOT/ros2_ws/src/agribot_hil_apple:$PYTHONPATH"
export GAZEBO_MODEL_PATH="$ROOT/ros2_ws/src/agribot_ackermann_mppi/models:$ROOT/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
export GAZEBO_PLUGIN_PATH="$ROOT/.local/hil/plugins:$ROOT/.local/hil/install/ros2_linkattacher/lib:$ROOT/ros2_ws/install/agribot_ackermann_mppi/lib:$ROOT/ros2_ws/install/gazebo_plugins/lib:$ROOT/ros2_ws/install/gazebo_ros/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
if [[ "$command" == inventory ]]; then
  set -- inventory "$@"
fi
exec "$AGRIBOT_VISION_PYTHON" -u -m "experiments.apple_vision_rl.paper.$module" "$@"
