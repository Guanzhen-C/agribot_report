# Orchard RGB-D Baseline

This is an independent Gazebo Classic experiment, inspired by [OrBot](https://www.mdpi.com/2075-1702/14/4/433). It uses the original orchard, vehicle, Lite6 arm, tray, branch collision mesh, and existing breakable-stem plugin. It is not a hardware deployment or a change to the HIL application.

Two calibrated chassis RGB-D views find red fruit and estimate its center in the robot frame. A separate, wider wrist RGB-D camera identifies the stem and updates its position during approach. If the jaws hide the fruit, the arm only continues when fresh range measurements still support the same stem. A bounded set of collision-checked motions handles approach, detachment, and transport.

The fixture is staged from a previously recorded original-orchard stop. The controller receives neither the fruit identity nor the simulator fruit pose for search, tracking, or approach. Fruit identity comes from the physical grip event; fruit ground truth is read only after release to score deposit in the real simulated tray. The red-fruit segmentation is specific to the current scene imagery; field conditions and other varieties are not validated.

Run from the `agribot_report` root:

```sh
root=.local/apple_vision_rl
campaign=$root/20261122_original_orchard_23pt_campaign
bash experiments/orbot_baseline/run.sh \
  --reference "$campaign/serial_new_three_66_641_709_248/captures/pass_001/capture/episodes/background_66/accepted.json" \
  --bench "$campaign/contact_loaded_stem_254_compliance/four_case_bench/bench_result.json" \
  --fixed-plugin "$root/build/collection_fixed_parking/libapple_research_fixed_parking.so" \
  --output "$root/20261124_orbot/replicate_66"
```

Use a new output directory for each run. `--observe-only` stops after chassis perception. Inspect `result.json` for the last verified phase, the saved `overview_*.npz` and `wrist_*.npz` for real simulator camera frames, `arm_commands.jsonl` for issued motion, and `stem_trace.jsonl` for physical grip and detachment. Only `tray_and_stow_verified` counts as a completed harvest.

On the local desktop, append `--gui --record-video --gui-preview-sec 6 --gui-hold-sec 120` to watch the harvest from the aisle. The recording is `gazebo_harvest.mp4`; its inset shows the wrist camera. The viewer and recorder do not supply input to the controller.

## Alternate fruit layout

The original orchard and HIL files are unchanged. Generate a separate variant with Blender's BVH and the original wood and foliage mesh caches:

```sh
root=.local/apple_vision_rl
blender -b --factory-startup --python-exit-code 1 \
  --python experiments/orbot_baseline/layout.py -- \
  --source .local/hil/runtime/ackermann_apple \
  --catalog ros2_ws/src/agribot_hil_apple/config/orchard_fruit_sites.json \
  --wood "$root/whole_vla_20261119/orchard_wood_mesh.json" \
  --canopy "$root/20261123_research_wide_overview/original_scene_canopy_visual_triangles_711.json" \
  --output "$root/20261124_orbot/layout_aisle_pickable"
```

Pass `--layout <variant>/layout.json` to `run.sh` to stage the selected trial in this version. `--park-rank 1` tries the next screened staging pose if listed. Placement and parking are scene-generation data, not fruit coordinates provided to the controller. The report distinguishes a geometric approach candidate from an exposed branch with no certified approach; neither substitutes for a full MoveIt and Gazebo trial. Only part of the rendered orchard lies inside the existing HIL occupancy map.

For the red-only appearance of the same rehung layout, generate a separate copy and pass its manifest to `run.sh`:

```sh
root=.local/apple_vision_rl/20261124_orbot
python3 -m experiments.orbot_baseline.red_orchard \
  --layout "$root/layout_aisle_pickable/layout.json" \
  --output "$root/layout_aisle_pickable_red"
```

The red copy uses the original textured mesh shapes and UVs with a shared color-corrected skin. It keeps both fruit poses and all non-fruit geometry, collision and navigation data unchanged.

Unit tests: `python3 -B -m unittest experiments.orbot_baseline.test_vision`.
