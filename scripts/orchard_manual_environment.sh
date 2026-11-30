# Source after the normal simulation workspace; do not overlay any HIL navigation plugins.
orchard_root="$(realpath "$1")"
orchard_runtime="${AGRIBOT_HIL_WORKSPACE:-$orchard_root/.local/hil}"
for orchard_package in agribot_hil_apple linkattacher_msgs ros2_linkattacher; do
  orchard_setup="$orchard_runtime/install/$orchard_package/share/$orchard_package/package.bash"
  if [[ ! -f "$orchard_setup" ]]; then
    echo "ERROR: missing ordinary orchard component: $orchard_setup" >&2
    return 4
  fi
  source "$orchard_setup"
done
if ! ros2 pkg prefix moveit_ros_move_group >/dev/null 2>&1; then
  orchard_moveit="${AGRIBOT_MOVEIT_PREFIX:-$orchard_root/.local/apple_vision_rl/moveit/rootfs/opt/ros/humble}"
  if [[ ! -x "$orchard_moveit/lib/moveit_ros_move_group/move_group" ]]; then
    echo "ERROR: install MoveIt 2 for ROS Humble to run orchard picking." >&2
    return 4
  fi
  export AMENT_PREFIX_PATH="$orchard_moveit:$AMENT_PREFIX_PATH"
  export LD_LIBRARY_PATH="$orchard_moveit/lib:$orchard_moveit/lib/$(uname -m)-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export AGRIBOT_HIL_SCENE_ROOT="$orchard_runtime/runtime/ackermann_apple"
orchard_research="${AGRIBOT_RANKED_APPLE_RESEARCH:-$orchard_root/experiments/apple_grasp}"
export AGRIBOT_ORBOT_FIXED_PARKING="${AGRIBOT_ORBOT_FIXED_PARKING:-$orchard_root/.local/apple_vision_rl/build/collection_fixed_parking/libapple_research_fixed_parking.so}"
export AGRIBOT_ORBOT_PYTHON="${AGRIBOT_ORBOT_PYTHON:-${AGRIBOT_VISION_RUNTIME_ROOT:-$orchard_root/.local/vision}/vision_venv/bin/python3}"
if [[ ! -f "$AGRIBOT_HIL_SCENE_ROOT/world.sdf" ||
      ! -f "$orchard_runtime/plugins/libagribot_orbot_manual_stem_break.so" ||
      ! -f "$AGRIBOT_ORBOT_FIXED_PARKING" ||
      ! -x "$AGRIBOT_ORBOT_PYTHON" ||
      ! -f "$orchard_research/camera_trial.py" ]]; then
  echo "ERROR: missing the independent ranked orchard runtime, research code or simulation plugins." >&2
  return 4
fi
export PYTHONPATH="$orchard_research:$orchard_root:$orchard_root/experiments/apple_vision_rl${PYTHONPATH:+:$PYTHONPATH}"
export GAZEBO_PLUGIN_PATH="$orchard_runtime/plugins:$orchard_runtime/install/ros2_linkattacher/lib${GAZEBO_PLUGIN_PATH:+:$GAZEBO_PLUGIN_PATH}"
export GAZEBO_MODEL_PATH="$orchard_root/ros2_ws/src/agribot_ackermann_mppi/models:$orchard_root/ros2_ws/src${GAZEBO_MODEL_PATH:+:$GAZEBO_MODEL_PATH}"
