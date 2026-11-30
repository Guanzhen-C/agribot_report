# Car0 车载 Lite6 视觉强化学习试验

试验复用 Car0、车载 Lite6、原苹果园和带果梗的苹果模型。包含驻车对准训练和[整车软件仿真](#整车软件仿真)两个入口，均不启动真实 CAN、烧录、硬件在环任务或远程设备。驻车训练使用本机 ROS 域 92，不启动底盘。

首轮只训练**夹爪横向对准**。已知果梗位姿用于离线生成预抓姿态和初始偏移网格。策略运行时只接收从腕部深度图提取的果梗横向偏差、距离和可见程度，不读取果梗真值。每步选择左移、右移或尝试闭夹。只有 Gazebo 记录到两指近同时接触同一目标的果梗，才标记为成功。苹果固定在原位，不摘离、不运送、不放盒。

## 复跑

需要已构建的 ROS 2 Humble/Gazebo Classic 仿真工作区、可用图形环境，以及 `.local/hil/runtime/ackermann_apple` 中已生成的 `vehicle.sdf`、`vehicle.urdf`、`world.sdf` 和 `rdk/mission.json`。不要启动正式 HIL 来生成训练回合。

在仓库根目录执行，输出目录必须不存在：

```bash
run=.local/apple_vision_rl/reproduction
for fruit in 7 5; do
  /usr/bin/python3 experiments/apple_vision_rl/parked_scene.py \
    --source .local/hil/runtime/ackermann_apple --output "$run/apple$fruit" --fruit "$fruit"
  bash experiments/apple_vision_rl/run_local.sh "$run/apple$fruit" "$run/capture$fruit" --probe
done
```

训练复用已安装 PyTorch 的本地视觉 Python。依赖安装到试验目录，不修改视觉环境：

```bash
python=.local/vision/vision_venv/bin/python
"$python" -m pip install --no-deps --target .local/apple_vision_rl/deps \
  stable-baselines3==2.4.1 gymnasium==1.0.0 farama-notifications==0.0.4 \
  cloudpickle==3.1.0 pandas==2.2.3 python-dateutil==2.9.0.post0 \
  pytz==2024.2 tzdata==2024.2 six==1.17.0
PYTHONPATH="$PWD/.local/apple_vision_rl/deps" "$python" experiments/apple_vision_rl/train.py \
  --depth --data "$run/capture7/wrist.npz" --holdout "$run/capture5/wrist.npz" \
  --output "$run/trained" --steps 16384
bash experiments/apple_vision_rl/run_local.sh "$run/apple5" "$run/live5" \
  --model "$run/trained/wrist_ppo.zip" --start-mm 8
```

`training.json` 是回放评估，对照直接闭夹、深度几何规则和 PPO 三种方法。`live5/result.json` 是一次新 Gazebo 运行，包含模型实际选出的动作和两指接触证据。首轮未证明 PPO 优于几何规则；两者都只在固定采摘位、可见果梗和有限横向动作内测试。去掉 `--depth` 可以复跑纯 RGB 的 CNN 策略，首轮训练未收敛到稳定闭夹。

驻车训练没有执行摘离和落盒，也不验证任意枝叶遮挡、停车偏差或真实夹持力。摘离和落盒由下面的整车入口验证。

## 整车软件仿真

单果夹梗试验与整车试验分开。整车入口复用原 Car0 苹果园任务的出生点、采摘停靠位、终点和果盒。Nav2 运行 Smac 和 MPPI，MoveIt 2 检查机械臂轨迹，视觉策略负责横向微调并决定何时闭夹。双指同时接触目标果梗后，才切换 Gazebo 的夹持关节、摘离、退回和将苹果释放到果盒。收臂并得到夹爪行驶约束反馈后，才允许继续行驶。

这条路径使用 Gazebo 位姿与原静态地图验证任务串接，**不验收** FAST-LIVO2、RTK、在线雷达避障、CAN 或真实执行器。预抓点和 MoveIt 碰撞场景仍由模拟器提供，不能把该结果称为全视觉定位或真实夹持力验证。独立 ROS 域 94 仅允许本机通信，不启动 HIL 处理器或物理 CAN。

需要 `.local/hil/install` 中的 LinkAttacher、原场景运行资源，以及 MoveIt 2 Humble 的 MoveGroup、KDL 与 OMPL。试验默认从 `.local/apple_vision_rl/moveit/rootfs/opt/ros/humble` 加载 MoveIt。使用已安装的 MoveIt 时，设置 `APPLE_RL_MOVEIT_PREFIX=/opt/ros/humble`。从仓库根目录执行：

```bash
bash experiments/apple_vision_rl/run_full_local.sh \
  --source .local/hil/runtime/ackermann_apple \
  --model "$run/trained/wrist_ppo.zip" --output "$run/full" --fruit 1
```

加 `--gui` 可观察运行。`--arm-only` 只做驻车摘离与落盒联调，可用 `--park-pose X Y YAW` 复现指定停靠位，不算整车跑完全程。默认注入 8 毫米横向粗对准偏差，便于验证模型实际纠偏；可用 `--test-offset-mm 0` 关闭注入。`mission.json` 记录导航、终点误差、机械臂收拢和最终留果检查；`harvest.json` 保存实时策略、双指接触、摘离和落盒事件，若关节未到位也会记录目标值和实际反馈。

## 连续动作 SmolVLA（研究）

新入口沿用 [SmolVLA 原生流匹配动作专家](https://arxiv.org/html/2506.01844v1)，不再预测采摘阶段编号。输入为腕部和车载 RGB、文字指令及实测末端状态；模型不读取 Gazebo 的果实坐标、标识或阶段。末端状态用平移、三维旋转向量和双指总开度表示。动作采用类似 [OpenVLA 末端增量](https://huggingface.co/openvla/openvla-7b#uses) 的定义：`[Δx, Δy, Δz, Δrx, Δry, Δrz, gap_target]`，分别为车体 `base_link` 中的平移（米）、相对旋转向量（弧度）和总开度目标（米）。首个动作相对实测 TCP，之后各步相对此块中的上一个目标。

默认每步 100 ms、预测 16 步，可设为 10 至 50 步。一次只提交前 4 步。`continuous_execution.py` 使用调用方提供的逆解和碰撞检查，校验每个 20 ms 关节设定点，不负责选择抓取目标或发布 ROS 消息。验证完整闭环前，不能将离线动作误差或模型推理速度当成采摘成功率或实际控制平滑度。

`capture_continuous_chunk.py` 仅在本地私有 ROS 域 94 订阅原仿真。它记录带仿真时间戳的实测关节和 TCP、实际发布的舵机目标和同步相机帧；图像只要求在每个训练窗口的起点存在。缺控制数据或超限的窗口被排除。专家可以用 MoveIt 和模拟真值生成示范，真值不用于模型输入。旧的 `demonstration.npz` 只保存阶段观测和标签，不能直接当成连续训练集。旧示范的摘离仍由仿真约束转移完成，不能作为物理断梗或新策略闭环成功的证据。

从仓库根目录用本机 Python 3.12 的离线缓存验证原生流匹配头：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$PWD/.local/apple_vision_rl/vla/deps${PYTHONPATH:+:$PYTHONPATH}" \
  python3.12 -m experiments.apple_vision_rl.continuous_smolvla --horizon 16
```

`fit_continuous_smolvla.py` 接收 `--manifest` 和 `--output`。清单含 `inventory`、`train`、`validation`；每条录制写入 `episode`、独立全程核验文件 `proof`、与图像匹配的 `instruction` 和 `vision_reviewed: true`。训练和验证按果树隔离，只收录经过原 23 点路线、摘取和果盒保留核验的记录。输出权重独立于旧阶段模型、正式软件和 HIL。

`train_continuous_prefix_pair.py` 比较原生流匹配与增加四步累计平移误差的版本。两组使用相同的示范、采样顺序、优化步数和推理方式，不用测试数据挑权重。`score_continuous_prefix_pair.py` 只评价全程核验通过的未见果树。报告分别给出超限窗口数、两组均未超限的相同观测误差、静止和运动的误差；数值通过仍不等于能上机闭环。

`paper/sim_stem_break` 是连续策略的独立 Gazebo 物理试验。双指实际接触同一果梗才建立限力的柔性夹持；支撑关节在持续受力并同时出现拉、弯或转动后断开，张爪后果实受重力落下。这个模型不通过服务移动果实，也未用真实果梗材料实验标定。`paper.orchard_stem_break_bench` 可用原场景的果梗和夹爪软垫复测单指、静夹、向上推和双指拉拽；`paper.orchard_physical_pick` 使用已核验的原果停位，仅驻车测试装车机械臂、软夹持、断梗和入盒。驻车试验和测试台不计入完整路线训练库。专家速度检查只放慢已碰撞检查的轨迹，不换路线或果梗坐标。

## SmolVLA 阶段策略（对照）

本入口加载[官方 SmolVLA](https://huggingface.co/lerobot/smolvla_base)的固定版本权重，冻结视觉语言主干，用 Lite6 标定示范适配原生动作专家。输入为实时腕部 RGB、近场果梗深度图、双指实测开度和采摘指令，每次只执行一步：左移 2 毫米、右移 2 毫米或闭夹。深度预处理只选取像素区域和距离范围，不计算动作。动作不明确就中止，不回退到 PPO 或深度规则。MoveIt 2 和双指接触仍负责运动检查和摘离许可。

本机使用独立 Python 3.12、PyTorch 2.8 CUDA 和 `lerobot[smolvla]==0.4.4`。ROS Humble 仍在原 Python 环境运行。`APPLE_RL_VLA_PYTHON` 可指定已装依赖的解释器，`APPLE_RL_VLA_DEPS` 可指定额外依赖目录。基座权重缓存在 `.local/apple_vision_rl/vla/hf_cache`，推理仅使用本地文件。

采集一组完整果园的 13 个腕部视角，只有中心夹取实际接触通过才写入示范集：

```bash
bash experiments/apple_vision_rl/run_full_local.sh \
  --source .local/hil/runtime/ackermann_apple --output "$run/grid7" \
  --record-grid --arm-only --park-fruit 7
```

`vla_policy.py train` 接收多份 `--train` 示范和独立的 `--holdout`，输出 `lite6_wrist.safetensors` 和 `adaptation.json`。本机已适配的模型可直接用于整车仿真，`--gui` 打开 Gazebo：

```bash
bash experiments/apple_vision_rl/run_full_local.sh \
  --source .local/hil/runtime/ackermann_apple \
  --vla-adapter .local/apple_vision_rl/vla/lite6_v4/lite6_wrist.safetensors \
  --output "$run/vla_full" --fruit 1 --gui
```

`harvest.json` 记录基座及适配权重哈希、逐步动作分数、推理耗时和实际接触。每步的 `.npz` 保存模型实际输入的图像、开度及指令，`arm_commands.jsonl` 保存执行命令。这一版是示范适配，不是 VLA 强化学习；只检验固定采摘指令和已标定的末端对准范围，不声称能在任意场景自主选果或学会整条导航路线。[π³（Pi3）](https://yyfz.github.io/pi3/)是三维重建模型，不是这个动作模型。

## 全流程阶段策略（对照）

全阶段适配器和原末端适配器独立。车停稳后，模型读取车载总览 RGB、腕部 RGB-D、Lite6 关节及末端反馈、夹持状态和左右选果指令，自行提出下一步动作。选果、预抓、横移、向果梗接近、闭夹、摘离、撤离、移到盒上方、松爪、收臂和结束均有单独的模型输出。合法顺序由执行器验证，不传给模型；动作不明确或非法就中止，不替换成预设下一步。

这是分层 VLA，不是模型直发六轴轨迹。候选果的绑定仍用 Gazebo 位姿投影与总览相机可见性检查，MoveIt 生成并检查关节轨迹。双指接触和盒上方位置分别是摘离、松爪的前置条件，果梗摘离仍用模拟关节表示。底盘导航继续用 Smac/MPPI，仅执行一颗指定果实的软件仿真任务。

示范可用 `--arm-only --record-vla-task --task-side left` 采集，`--task-side right` 切换指令。只有采摘、落盒、收臂全部成功才生成 `whole_task/demonstration.npz`。用 `task_vla_policy.py train` 指定互不重叠的 `--train` 与 `--holdout` 示范；只有留出组的每步动作均通过才写出 `lite6_task.safetensors`。原果园路线的已验证入口：

```bash
adapter=.local/apple_vision_rl/whole_vla_20261119/adapter_full_v3/lite6_task.safetensors
bash experiments/apple_vision_rl/run_full_local.sh \
  --source .local/hil/runtime/ackermann_apple \
  --vla-task-adapter "$adapter" --task-side left \
  --output ".local/apple_vision_rl/task_run_$(date +%Y%m%d_%H%M%S)" --gui
```

加 `--arm-only` 只验证实际采摘，不运行路线。运行产生的 `harvest.json` 区分模型提议和已执行动作，`whole_task/step_*.npz` 保存送进模型的原始输入，`mission.json` 记录整车到终点后果实是否仍在盒内。

### 原果园短程采摘回归

已验证的短程采摘演示使用软件里的“苹果园”原场景 `scout_gazebo/worlds/orchard_barriers.world`，复用原有树木、地面、已有可摘苹果、导航地图以及 Car0＋Lite6 的 1→2→采摘→3 路线。这里测的是前三点的采摘回归，不是全果园路线或全程数据采集。

在 `run_full_local.sh` 同款本机 Humble、MoveIt 和本地 VLA 环境中运行独立核验入口。下面是本次实测通过的本机 DDS 配置，只对本次进程生效：

```bash
export ROS_DOMAIN_ID=94 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI='<CycloneDDS><Domain id="94"><Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>75</MaxAutoParticipantIndex></Discovery></Domain></CycloneDDS>'
module=experiments.apple_vision_rl.paper.native_orchard_transfer
source_scene=.local/hil/runtime/ackermann_apple
adapter=.local/apple_vision_rl/whole_vla_20261119/adapter_full_v3/lite6_task.safetensors
run=.local/apple_vision_rl/original_orchard_run
python3 -m "$module" run --root "$run" --source "$source_scene" --adapter "$adapter"
python3 -m "$module" audit --root "$run"
```

入口核对软件包与运行包的树干、树叶、地面网格哈希，并检查 Gazebo 私有运行副本没有替换或追加果园对象。`original_assets.json` 保存冻结输入，`trial/nav_truth.jsonl` 保存驱动反馈，`trial/gazebo_harvest.mp4` 是 Gazebo 独立录制相机输出，不改变界面视角。只有原路线导航、同一枚果实双指接触与落盒、收臂、带果到 3 号点均有记录时，才产生 `verified_original_orchard.json`。仍然是软件仿真，不涉及真机、CAN、烧录或硬件在环交付。

### 原果园 23 点全程采集

原经停点取自 `ros2_ws/src/agribot_ackermann_mppi/config/orchard_waypoints_ackermann_smac.yaml`，从原出生点经过 1 到 23，终点 `(8, 2)`。原采摘演示地图是全图的像素对齐裁剪，不能用于后续各行；全程采集在私有运行目录读同一原图的完整栅格。`paper.full_orchard_route` 按实际 Smac 路径登记候选果位，并在不改动原坐标和顺序的前提下，在原点之间插入采摘停车点。

`.local/apple_vision_rl/20261122_original_orchard_23pt_campaign` 保存沿线清单、规划及实测数据。`moving_capture_05` 从原起点按顺序通过 23/23 点，实测约 481.01 米，终点误差 0.188 米。中途采得 7 号果与 `background_498`，各录制九步同步示教，且两颗均留在盘内至终点。见 `route_23_measured.png`、`collection_ledger_after_run05.json` 和该趟的 `verified_collection.json`。另外两条中断行驶的七号果示教保留为片段，不计作全程样本。

第二趟验收 `moving_capture_proven_parks_05` 再次顺序通过全部 23 点，实测约 481.5 米，终点误差 0.183 米。7 号、5 号和 `background_498` 均完整录制并留在盘内至终点；`background_301` 因实测停偏超限被跳过，不计作本趟成功。`collection_ledger_two_complete_passes.json` 合计 5 条全程和 10 条片段，覆盖全程实采的 3 个果位；仍需继续实采其他候选。

第三趟 `moving_capture_aligned_06` 实测约 482.0 米，依次通过 23 点，完整采下 `background_3`、原场景 6 号果和 `background_620`。三颗果随车到达 901 号果位的停车点，均核验在盘内后才从 Gazebo 和 MoveIt 场景中移除；901 号本次未找到无碰撞抓取路径，未采下。合并随后只采下 `background_54` 的片段，`collection_ledger_after_aligned_rejoin_08.json` 汇总 8 条全程样本、覆盖 6 个果位，另有 16 条中途停止的采摘片段。

第四趟 `moving_capture_fixed_lane_supported_10` 完成原路线 23/23 点，实测约 482.0 米，终点停车误差 0.100 米。采下 `background_54`、`background_132`、`background_208`、`background_334`、`background_487` 和 `background_901`。前三枚逐一确认入盘后在本机仿真中卸盘，后三枚留盘至终点。新的 `collection_ledger_after_fixed10.json` 汇总 14 条通过全程审计的示教，覆盖 12 个果位；另有 19 条未跑完全程的示教片段，分开保存。

`rolling_atlas04_11/pass_002/capture` 又一次完成原路线 23/23 点，实测 480.7 米，终点误差 0.195 米。实际采下 `background_6`、`background_133`、`background_475`、`background_385`、`background_489`、`background_647`，`background_362` 因现场碰撞检查未通过而跳过。该趟更新 `rolling_atlas04_11/pass_002/ledger.json`，累计 20 条完整趟次示教、18 个果位，另有 20 条片段。前一趟中止前采到的 133 只计为片段，不冒充全程。

`arrival_calibrated_capture_13/capture` 通过原路线 23/23 点，实测 481.1 米，终点误差 0.128 米。采下 `background_8`、`background_362`、`background_492`、`background_595`，无拒采。362 更换停车姿态后采摘，预检优先角度未通过现场检查，回退到原检查顺序后找到可行抓取方向。该趟 `arrival_calibrated_capture_13/ledger.json` 累计 24 条全程示教、22 个果位，另有 20 条片段。

`rolling_calibrated_after_atlas05_14` 的两趟都依次通过原路线 23/23 点。第一趟实测 481.1 米，终点误差 0.188 米，采下 `background_210`、`background_499`、`background_658`。第二趟实测 482.0 米，终点误差 0.166 米，采下 `background_225`、`background_274`。五颗均通过双指抓取、入盘和收臂核验，且留盘至各趟终点。`pass_002/ledger.json` 累计 29 条全程示教，覆盖 27 个果位；另有 20 条片段。

同批 `pass_002/observer_591_rosbag01` 是果位 591 进站及接近路径检查的原始 ROS 2 录包：腕部 RGB 和深度各 1,196 帧，并有仿真时钟、关节、底盘及双指接触数据。该果位在现场碰撞检查中拒采；录包只用于复核，不作为成功示教。

`rolling_extended_frontier_15/pass_001/capture` 通过原路线 23/23 点，实测 480.7 米，终点误差 0.201 米。新采下 `background_629`，双指接触、入盘和收臂均通过，果实留盘至终点。该趟 `ledger.json` 累计 30 条全程示教，覆盖 28 个原果位，另有 20 条片段。

`rolling_extended_frontier_15/pass_002/capture` 再次通过原路线 23/23 点，实测 480.8 米，终点误差 0.121 米。新采下 `background_602` 并留盘至终点，未拒采。该趟 `ledger.json` 累计 31 条全程示教，覆盖 29 个原果位，另有 20 条片段。

`rolling_multi_drive_lane_18/pass_001/capture` 在原路线 23/23 点中尝试了 13 个果位，采下 11 个，现场碰撞检查拒采 `background_512`、`background_674`。全程实测 482.5 米，终点误差 0.184 米；独立核对确认 9 颗在盘内验收后按仿真流程卸盘，2 颗留盘至终点。该趟 `ledger.json` 累计 42 条全程示教，覆盖 40 个原果位，另有 20 条片段；`verified_snapshot.json` 保存路线及逐颗保管证据。

`rolling_multi_drive_lane_18/pass_002/capture` 通过原路线 23/23 点，实测 481.9 米，终点误差 0.155 米。9 个候选果位中实际采下 7 个，含换位后通过的 `background_674`；`background_550`、`background_592` 在现场接近检查中拒采。独立核验确认 6 颗按仿真流程卸盘、最后 1 颗留盘到终点。累计 49 条全程示教、47 个原果位、441 条同步动作观测；20 条片段不进全程训练集。`per_original_fruit_after_hybrid_p2_33_all_sources.json` 按原始身份归档 1,016 个果位，其中 82 个只有通过的预检而尚未全程采下，854 个经过的有限预检未找到完整动作链，33 个暂无原生机械臂测试；后两类不表示物理上不能采摘。

`rolling_shared_retarget_25_revision1` 的停车失败由原始里程计证实：控制指令归零后，首趟在 `background_122` 滑移 1.38 米；次趟在 `background_467` 滑移 0.35 米、转偏 0.50 弧度，在第 8 点后停止。次趟采到 `background_229` 和 `background_364`，只归档为片段；累计仍为 49 条全程示教，片段增至 22 条。`post_stop_route_probe_42` 及 `post_stop_wood_overlay_probe_45` 保存从真实停稳位起算的路径和树枝投影检查，未通过的路径不能用于恢复行驶。

`shared_late_leg_lead_variants_37` 把 `background_965` 的直线进站段从 1.6 米改为 1.28 米，保持停位和原经停点不变，14 个果位方案通过全部 15 段规划及机械臂预检。`paper.full_orchard_recover_batch` 以原始记录剔除已全程采到或同一停位已失败的组合，保留待采果位和原 23 点，并重新做原生规划；只有经实跑全程验收的样本才训练。`native_refusal_retry_preview_43` 为 `background_153` 和 `background_592` 核验了不同的新停位，仍待实采。

`rolling_recovered_batch_39/capture` 通过全部 23 点，实测 482.2 米，终点误差 0.135 米。11 个候选果位中采下 8 个，包括 `background_965`；`background_229`、`background_641`、`background_871` 现场拒采。6 颗确认入盘后经仿真卸盘，`background_928` 和 `background_965` 留盘至终点。该趟 `verified_snapshot.json` 独立核对逐颗证据和全程里程计，累计 57 条全程示教、55 个原果位、513 条同步动作观测，仍有 22 条片段不进入训练。`per_original_fruit_after_recovered_39.json` 保留全量清单：74 个仅有预检正例，857 个在有限测试中未找到完整动作链，30 个尚无原生机械臂用例，未把这三类记成已采或不可采。

`measured_refusal_native_angle_sweep_46` 用 17 次停车成功但机械臂未通过的原始记录复核当时没试到的角度，4 次找到完整预检动作链。`paper.full_orchard_measured_retry` 只在原停位提前试经核验的新角度，同时核对过去是否已采或已试过该角度；间距不足的果位保留给下一批。这个方法不改现场停车、碰撞、双指接触或入盘检查。新增 `continuous_lane_heading_unknown_48` 按实际路线朝向复查 33 个未测果位，找到 3 个可送机械臂预检的果位，三者暂未找到完整动作链。

`rolling_new_refused_stations_44` 实际验证了 `background_153` 和 `background_592` 的新停位：两颗均成功采摘，留盘到终点，原路线 23/23 点，实测 481.1 米，终点误差 0.189 米。累计 59 条全程示教、57 个原果位、531 条同步动作观测，仍有 22 条未纳入训练的片段。`combined_measured_refusal_angles_54` 合并两次历史拒采复核，共 20 次复核、7 个新角度正例；已完成果位会在下一趟前排除。

`rolling_measured_angle_retries_49/pass_001` 沿原路线通过 23/23 点，实测 482.17 米，终点误差 0.173 米。采下 `background_122`、`background_229`、`background_550`、`background_871`；前三颗验收入盘后按仿真流程卸盘，最后一颗留盘到终点。`background_641` 在现场碰撞检查中拒采。`paper.full_orchard_batch_receipt` 独立核对原始航迹、逐果入盘和数据文件；通过后累计 63 条全程示教、61 个原果位、567 条同步动作观测，22 条片段仍不进训练。`per_original_fruit_after_refusal_angles_49_pass01.json` 中还有 68 个仅有原生规划正例、857 个在已测的有限条件下未找到动作链、30 个尚无原生机械臂用例；这些不是不可采摘的结论。

`rolling_measured_angle_retries_49/pass_002/verified_snapshot.json` 独立确认 `background_512` 摘取后留在果盒至终点、全程通过原路线 23/23 点。里程为 480.40 米，终点偏差为 0.168 米；累计 64 条全程示教、62 个原果位、576 条动作观测，22 条片段仍不计入全程训练。

`rolling_certified_frontier_58/pass_001/verified_snapshot.json` 独立核对了下一趟 12 个候选中的 11 次实采，23/23 个原经停点，实测 482.52 米，终点偏差 0.100 米。9 颗入盒确认后卸下，`background_834` 和 `background_931` 留盒到终点；`background_700` 在现场碰撞检查中拒采。`background_834` 的原始事件包含 12 毫米夹取位置、双指触梗、摘离、入盒和收臂。累计 75 条全程示教、73 个原果位、675 个动作观测，22 条片段仍排除。`per_original_fruit_after_first_frontier_with_fine_tools_96.json` 保留所有 1,016 条逐果状态，其中 77 个仅有完整预检、836 个有限测试未得到完整动作链、30 个尚无原生机械臂用例。

`stem_angle_recovery_exact_stations_66` 在 44 个原果位停靠选项上补查抓取方向，得到 `background_131` 一个全链预检正例。`witnessed_grasp_geometry_transfer_67` 用 59 条 Gazebo 实跑采摘示教的果梗相对坐标给 411 个待查果位生成有限的几何候选；首批 48 个未通过全部原生碰撞和载果动作链。`paired_ik_contact_diagnosis_69` 的 26 果位抽样中，80 次原生求解失败里 72 次有几何解但碰撞，主要为夹爪外壳和枝条；诊断解未用于执行。`branch_terminal_contact_screen_70` 优先查果梗夹持位，24 个候选均未通过完整动作链。`native_stem_axial_position_pilot_72` 不移动果梗，6 个候选中有 2 个在距果梗座 12 毫米处找到可达夹持姿态，但均未通过完整动作链，不排入实采。

`same_stem_pose_and_stow_recovery_74` 随后为 `background_834` 找到了在三个预测停车姿态下都通过进爪、带果退出、入盒和收臂的果梗位置。`paper.full_orchard_axial_capture` 封存原道路、位姿、果位和采摘深度，只在规划候选内改变命令的夹爪目标，不修改场景果实、枝条、原始感知或接触判据。`background_613` 与 `background_689` 的同类方案也各自通过了原 23 点路线的规划，尚需完整实跑验证。

`original_fruit_tool_clearance_atlas_80.json` 用原始枝条网格、MoveIt 夹爪及手指碰撞形状对全部 1,016 个原果位做了 365,760 次有限几何检查，423 个有无交叠的采样方向。已采摘示教的 64 个姿态中，62 个能通过该几何检查。`original_fruit_tool_clearance_atlas_fine_89.json` 加密复查另外 593 个果位，又为 213 个找到采样方向，合计 636 个。没有采样解的果位不能判为不可采。

`paper.full_orchard_tool_parks` 从静态进爪方向反推可达车位，没有更改原路、车体净空和机械臂动作链判据。`tool_direction_rollthrough_85` 对首批 187 个果位逐一做完整预检，其中 20 个通过，5 个使用默认夹取位置、15 个使用同一果梗上的非默认位置。预检回程出错时，`paper.full_orchard_return_repair` 只延后使必经点无法衔接的可选站，再复核整条原路线；`mesh_route_blocking_return_repair_93_domain99` 实测延后 `background_905` 后保留了其余 11 个候选站。规划成功不计为采摘成功。

`paper.full_orchard_diverse_parks` 按车位和航向分组取样，避免相邻姿态占满停车候选预算；仍使用原地图、枝条投影和车轮地形支撑检查。`diverse_unverified_stock_parks_107` 为 360 个尚未完成的原果位提出 680 个新车位。`background_700` 在过去的实测停位找到 5 个新的完整进爪动作链；另一个不同停位在三种车姿下通过预检。两者均待全程采摘确认。

`paper.full_orchard_braked_capture` 在独立的 Gazebo 采集程序中复用已有制动插件。车辆行驶时不改变驱动，归零后制动此前被动的两只前轮；仍须符合原停车误差、双指接触和入盒检查。`braked_full_route_pass2_replication_104` 复跑相同的 `background_258` 停位，原滑移终止误差为 1.43 米，制动后停车误差为 0.079 米，并确认触梗、入盒和收臂。`brake_joints.jsonl` 保存制动实测，停车前后位置可由 `nav_truth.jsonl` 和 `mission.json` 复核。单次入盒仍不等于完整训练样本，整趟通过原 23 个经停点后才计入。

`braked_full_route_pass2_replication_104/verified_snapshot.json` 已独立确认这趟完整通过原 23 个点，实际行驶 482.97 米，终点偏差 0.220 米。该趟采集 11 条全程示教，9 颗核对入盒后卸下，`background_883` 与 `background_944` 留盒到终点。`background_985` 未在原门限内到达采摘位，留待新停位复测。累计 86 条全程示教、84 个原果位、774 条动作记录；26 条中断片段不进入训练。`diverse_native_rollthrough_110/evidence.json` 的 360 个果位预检有 24 个正例，仍须完整路线实跑确认。

接续的 `braked_mesh_and_new_700_full_route_109/verified_snapshot.json` 记录 23/23 点、481.93 米、终点偏差 0.155 米，新增 8 条完整示教。之前拒采的 `background_700` 在新停位双指触梗、取下、放盒并收臂，与 `background_689` 一起留盒至终点；`background_873` 在现场进爪检查中拒采，保留该次实测停车姿态用于复查。累计 94 条全程示教、92 个不同果位、846 条动作记录。`original_orchard_unresolved_tool_directions_119` 补查了此前无采样方向且尚未实采的 378 个果位，找到 78 个新几何候选，其中 53 个有停车方案；`expanded_tool_negatives_native_retests_121` 对这 53 个果位做机械臂预检，10 个通过。三类状态不混用，预检正例不能记作采摘成功。

`after_brake_diverse_capture_115_priority985_expanded` 前两趟分别在 `background_394`、`background_84` 的可选停车阶段中断。已入盒的 `background_291`、`background_81` 留作片段，未加入全程训练。独立采集模块 `paper.full_orchard_terminal_guard` 在已通过该段必经点且车辆贴近可选停位后，遇到持续未靠近或开始偏离时请求取消控制动作。只有原控制动作确实已取消、车辆实测停稳且原地图和低位树枝检查均通过，才跳过该停位并继续；不改变停车验收、机械臂碰撞、双指接触或入盒检查。在两次中断的原始轨迹上，回放分别提前约 13 秒和 10 秒触发；回放不是现场取消验证。

`original_873_complete_route_four_pose_retry_129` 保留原停位和 12 毫米果梗夹取位置，新进爪角度在上次实测姿态及三个预测姿态均通过。`guarded_prior_physical_picks_81_291_873_135/all_route_variants.json` 核对三个目标的七种组合，每种均保留原 23 点，且通过各停位的原生规划及离场车体检查。第 84 号在 `original_84_alternate_measured_heading_142` 用更贴近实测航向的备用车位复核，仍夹原果梗 20 毫米处。这些是复采方案，不增加样本数。

第三趟在 `background_585` 采后离场中断。`original_585_measured_post_pick_egress_147/evidence.json` 用采前、采后车姿分别复现，确认采后即使只接回必经点也无原地图路径。该趟 6 次入盒只计作未完成片段，累计仍为 94 条全程示教，另有 34 条片段。`guided_original_185_and_verified_stock_replays_158/all_route_variants.json` 将 84、185、306、589、585、985 的复采停位合成原 23 点路线；185 使用通过六种车姿检查的短接回段，585 换用在采后偏移包络和原果梗夹取检查中均通过的备用车位。此处记录的是预检，后续仍须完整实跑及原始证据核验。

`guarded_witnessed_original_route_recovery_140/verified_snapshot.json` 核验通过全部 23 点，实测 481.6 米，81、291、873 均确认入盒并留到终点。累计新增为 97 条全程示教、95 个原果位和 873 条动作记录。第 873 号使用原 12 毫米果梗位置和重新核验的进爪方向成功复采。

`guarded_remaining_six_with_measured_185_160/verified_snapshot.json` 记录 23/23 点、实测 484.7 米。84、185、589 确认入盒后按仿真流程卸下；585、985 留盒至终点。306 停车后后滑，实际停车偏差超过原阈值，因此拒采并继续原路线。累计 102 条全程示教、100 个原果位、918 条动作记录；此前 34 条片段仍不进入训练。

`paper.full_orchard_departure_frontier` 先逐个复核已有机械臂正例的进站、采后离场和原路线接回，再验证组合路线。车体扫掠同时检查原地图和低位树枝；车姿包括停车预测和从实际采后记录取得的偏移。`stock_untested_positive_departure_frontier_161/frontier.json` 对 48 个果位的 64 个候选车位完成检查，30 个不同果位通过全程预检，分为 5 批。`paper.full_orchard_guarded_frontier` 串行实跑这些批次；独立核对原始里程计、取果和留存记录后才增加全程示教。未通过的果位不计作不可采。

`serial_guarded_stock_frontier_164/pass_001/verified_snapshot.json` 记录首趟只通过 4 个必经点。77、5、126 已采下并入盒，但整趟中断，三条记录只存作片段。80 距要求停位 0.149 米，控制动作确认取消后车辆恢复驶向下一段。`measured_80_settled_pose_alternates_176/preflight.json` 针对该实测位置筛查 16 个候选，其中两个通过原地图和低位树枝的驶入、驶离检查，尚未取得完整采摘证据。

首趟在 288 处满盒时，两次停车复核使用了不同规则：接合驻车前实测偏差约 0.096 米，接合后偏差为 0.100873 米，车身位置变化 0.008324 米。`raw_288_unload_recheck_179.json` 用原始记录复现，`paper.full_orchard_witnessed_unload` 在卸果前用新鲜反馈复核同一个停车目标，并沿用原有实测停位上限，另查停车后位移、角度及两个碰撞图层。退回原起点复跑时，可用该模块替代 `paper.full_orchard_terminal_guard`，传入相同的 `--plan`、`--wood`、`--fixed-plugin`、`--brake-plugin`，并指定新的 `--output`。原盒内确认、机械臂锁定及收臂检查不变；离线回放不代表已完成一次卸果或新增示教。

`serial_guarded_stock_frontier_164/pass_002/verified_snapshot.json` 独立核验通过原路线全部 23 点，里程 481.074 米，终点偏差 0.163 米。27、474、532、560、575、578 在确认入盒后按仿真流程卸下，696 留盒至终点；158 未找到通过现场碰撞检查的进爪轨迹。累计 109 条全程示教、107 个原果位、981 条动作记录；37 条中断片段不入训练。`training_109_audited_187/` 使用这份数据按原树级留出划分重新训练，两组各 512 步。相邻动作约束版验证 25/27、固定测试 17/18；普通版为 25/27、16/18，与上一版持平。此处是离线动作预测，未证明新权重闭环采摘。

第三趟在 13 号停位前中断。`pass003_witnessed_corner_and_seven_preserved_185/native_comparison.json` 固定原始里程计：车辆通过第 1、2 点后停在距要求车位 1.78 米处，轮廓碰到低位树枝投影。按实际停车位重新查询 Smac，原停位和后续必经点均未找到路径。其余七个原果位用新的 `frontier.json` 独立完成全部 8 段规划检查，仍保留原 23 点；13 号单独搜索新车位，不从清单中删除。两种处理均不代替后续实跑。

`paper.full_orchard_carried_scene` 从原始入盒、卸盒事件恢复 MoveIt 当时保留的碰撞物体。`original_158_witnessed_prior_tray_ablation_192/witnessed_tray.json` 记录复查 158 时果盘已有 27 号及下一落盒槽位。对照只改变是否包含已有果实碰撞体，车姿、树枝和预期落盒槽位相同；该复现不是对自由滚动果实的位置测量。

`serial_guarded_stock_frontier_164/pass_004/verified_snapshot.json` 独立核验通过原 23 点，里程 482.114 米，终点偏差 0.196 米。597、780、884 确认入盒后卸下；845、939 留盒至终点。累计 114 条全程示教、112 个原果位、1026 条动作记录。37 条中断片段仍不进入训练；这五条新增示教尚未包含在本节的 109 条版权重中。

`serial_guarded_stock_frontier_164/pass_005/verified_snapshot.json` 核验 623 号从原位摘下并留盒至终点，原 23 点全部按序通过，里程 480.832 米，终点偏差 0.195 米。累计 115 条全程示教、113 个原果位、1035 条动作记录；37 条中断片段不入训练。`serial_guarded_stock_frontier_164/training/` 已用这份数据重新训练两种 VLA 配置，固定留出验证均为 25/27，测试均为 17/18。此前预先冻结的 94、102 条版在 6 颗后续实采果实上的动作得分分别为 50/54、51/54，整段全对均为 4/6；这是旧版权重的独立离线对比，不是 115 条版的闭环证明。

13 号的原车位若排在首个必经点之前，在完整低位木质投影的离线规划中可前进到达。原地图直接出站、21 组引导点、以及两个局部投影范围都未覆盖已登记的 9 种出站起姿。`original_13_staged_corner_and_projected_departure_199/stock_motion_with_projected_geometry.json` 记录完整投影才通过 9/9 组连续全路线前进方案，原果树、车辆参数和 23 点保持不变。`paper.full_orchard_projected_headland_capture verify` 验证投影与原地图、原树枝网格及路线授权；只有该模块的隔离 `capture` 子命令才可实跑，执行前还检查实时规划的弯道车体轮廓。尚未采到 13 号。

`witnessed_route_wide_original_pose_search_195/supported_reach.json` 汇总 3 趟已核验全程的 18,982 个实测车姿，逐一复查原 1,016 个果位。205 个未入队果位接近实际驶过的位置，筛出了 148 个果位的新候选停车位。`route_qualified_measured_stations_201` 分别检查这些候选的原图进站、离场和实际轮廓，优先将通过的车位交给机械臂复核；没有通过的果位不从清单删除。

158 号在上次实测车姿的 40 组机械臂检查中，有无已入盒果实的碰撞模型、保持同一个落盒槽位时，分别有 18 组通过。默认夹持深度另在同一实测车姿的空盒首槽规划中交叉验证，得到 5 个共同角度。`original_158_measured_grasp_route_retry_204/admitted/capture_pass.json` 保留原停车坐标，改用新的进爪角度，并通过三种到达车姿和原 23 点进出站检查；实采由 `serial_witnessed_original158_206` 串行执行，复测前不计入成功果位。

首批机械臂检查之后，`measured_stations_remaining_arm_screen_203` 继续检查其余车体路径合格且能匹配原果梗深度的车位。后续 `serial_measured_candidate_capture_205` 只读取各批已完成、果位匹配且无重复的验证记录，重新核验整条原路线后安排实采。车体进出站通过、机械臂规划通过、实际入盒并跑完全程分别记录。

`serial_recovered_alternates_171/pass_001/verified_snapshot.json` 核验原 23 点全部按序通过，路程 481.619 米，终点偏差 0.175 米。306 和 766 号均采下并留在果盘至终点，每条新增示教记录 3 个视角、24 维状态和 9 个动作。累计 117 条全程示教、115 个不同原果位、1053 条动作记录；仍有 37 条中断片段未入训练。`serial_recovered_alternates_171/training/` 中的 117 条版已训练并复核，两种配置固定验证为 24/27、固定测试为 17/18；115 条版为 25/27、17/18。预先冻结的 102、109 条版在这两颗后续实采果实上均预测正确 18/18 个动作，此处不等同于 117 条版权重的闭环成功率。下一批复采开始前，115、117 条版权重及独立评价规则已登记在 `prospective_next_replays_115_117_207`。

`serial_original_unload_replays_175/captures/pass_001/verified_snapshot.json` 核验原 23 点按序通过，里程 480.171 米，终点偏差 0.191 米。77、126、288 号均确认入盒后卸下，238、340 号留盒到终点。五条新增示教均有原始相机帧、状态和九动作记录。累计 122 条全程示教、120 个原果位、1098 条动作，37 条中断片段仍不入训练。`independent_122_split_frozen_212.json` 核对五条全部属于训练组，原验证、测试树不变；这是可训练划分，不是新版权重。

`serial_original_unload_replays_175/captures/pass_002/verified_snapshot.json` 核验第二趟原 23 点按序通过，里程 482.624 米，终点偏差 0.217 米。630、745、867 号确认入盒后卸下，914 号留盒到终点。累计 126 条全程示教、124 个原果位和 1134 条动作；37 条中断片段仍不入训练。两趟新增的 9 条均进入 `captures/training/` 的 126 条版训练，两组各 512 步。固定验证由 24/27 变为 25/27，测试由 17/18 变为 16/18，均为离线动作预测。`prospective_next_replays_115_117_207/new_fruit_action_comparison.json` 中，预先冻结的 115、117 条版在这 9 条后续示教上分别正确预测 81/81 和 79/81 个动作；9 条均已被用于 126 条版训练，不能作为该版独立测试。

326 号首次停位在重放实测姿态及原果盘状态时，810 个候选均未取得末端逆解。备用停位使用原果梗 20 毫米夹持位置，在三种车姿下通过，并由 `original_326_stock_route_alternate_after_measured_215` 复核原图驶入、九种出站起姿及完整 23 点。932 号实际停车航向误差为 0.150595 弧度，超过原 0.15 弧度门限；`measured_yaw_refusal_original932_217` 依据实测偏移调整停靠目标，通过原图和机械臂预检，没有放宽门限。两个都是已排队的复采方案，尚不计作新示教。

`serial_followon_for_newly_bounded_parks_181/captures/pass_001/verified_snapshot.json` 核验原 23 点和 481.841 米实测里程。837 号控制器报到达时实际偏差为 0.113 米，制动后车辆仍有约 0.055 米的位移，最终偏差 0.152 米，未达到原采摘门限，本趟没有新增示教。`measured_settling_recovery_original837_225` 针对实测位移重选停位，5 个候选通过了车体路径检查，但 25 组机械臂检查均未获得完整链。

`measured_613_807_loaded_empty_recovery_220` 分别重放拒采时的实际关节、车姿及果盘载果状态。807 号保留原停位，采用 15 毫米夹持深度，通过原图进站及 10 种出站起姿检查；613 号在原停位未找到完整方案，本轮在 18 个果位的同排实测重选中找到一个新停位，使用原有的 12 毫米夹持深度。`stock_original807_new_stem_and_angle_223_r2` 和 `sealed_same_row_613_recovery_226` 均已签出独立空盘复采方案，沿原 23 点串行执行，预检不计入采摘数据。

`measured_stations_remaining_arm_screen_203/complete_arm_screen.json` 合并校验 6 批、140 个已通过驶入与离场检查的原果位。140 号在原果梗 15 毫米处通过三种车姿的机械臂预检，仍待全程实采。另对 18 个此前驶入或离场失败的果位复查 24 个停位，前段同一弯道在原图和低位树枝投影上均触发车体轮廓检查，未取得新的通过记录；不能据此排除这些果位。

`paper.full_orchard_selective_ingress` 逐站尝试受限长度的直线进站段。某个可选停位无法通过时，将其延至后批，并从最后一个已通过的停位重新规划未经过的必经点；未通过终点检查不生成采集计划。对原 14 果位方案的复测自动为 `background_965` 取得 1.28 米进站段，其他站不必删除。`frontier_with_nominal_retargets_64` 汇总 38 个果位、58 个候选停位，其中 22 个来自未入批果位的新停车预检，含此前只在名义姿态下通过的 9 个。该清单是实采候选，不是成功计数。

三点轮胎支撑预测在 58 个既有停位的留一趟复核中通过原高度和倾角阈值，但冻结后评估 `rolling_new_refused_stations_44` 的两个新停位时，`background_153` 的俯仰误差超过原阈值。见 `frozen_tripod_forecast_next_drive_62/later_drive_comparison.json`；当下保留原停车地形参数。

使用 `bash experiments/apple_vision_rl/paper/run_full_orchard.sh` 依次运行 `coverage`、`plan`、`capture`、`audit`、`freeze` 和 `fit`。规划在本机回环域 99，采集在回环域 94。以下命令使用已经登记的靶树、完整原图和木质碰撞网格：

```bash
runner=experiments/apple_vision_rl/paper/run_full_orchard.sh
bash "$runner" plan --campaign "$campaign" --coverage "$campaign/aisle_fruit_coverage.json" \
  --count 8 --output "$pass"
bash "$runner" stow --reference "$campaign/moving_capture_05" --plan "$pass/capture_pass.json" \
  --wood "$wood" --output "$stow_check"
bash "$runner" capture --plan "$pass/capture_pass.json" --wood "$wood" --output "$run" \
  --simulation-tracking --simulation-unloading --simulation-slow-stop
bash "$runner" audit --coverage "$campaign/aisle_fruit_coverage.json" --run "$run" --output "$ledger"
bash "$runner" freeze --ledger "$ledger" --initial-adapter "$initial" --output "$protocol"
bash "$runner" fit --protocol "$protocol" --output "$fit"
```

`--simulation-tracking` 仅在私有副本应用原 Car0 仿真 MPPI 配置。批采支持同位多果；只有已经验收入盘的满盘货物才会在停车、收臂后从仿真中移除，原始样本仍保留。`audit` 可重复传入多个 `--run`，从原始轨迹和示教记录区分全程、片段及失败。训练使用冻结的全程样本，按果树分训练、验证和独立测试，旧的左右选择示教只作为训练回放；离线结果不等于当前果园的实际闭环成功率。

`stow` 使用原木质碰撞网格和 MoveIt 预检收臂姿态，不代表实测可摘。`--simulation-slow-stop` 仅给采集仿真的最后 1.8 米逐步限速；`--simulation-review-parks` 可单独复核停偏不超过 14 厘米且朝向仍达标的静止实测姿态，要求车体轮廓处于空闲地图并重新通过原抓取验证。复核与原 10 厘米到位验收分别记录。

`arm` 在独立回环域 98 离线检查预抓、带果退出、第一槽转运和收臂，使用原木质网格、原碰撞果以及本批启用的果位。基座高度和俯仰来自已完成趟次的邻近里程计，另在小幅位置与航向扰动下复查同一抓取方向。结果中 `loaded_preflight_eligible` 只用于选择下一趟 `plan --site`，保留原清单和未解果位；离线通过不是一次实际采摘，失败也不是不可采证明。

```bash
bash "$runner" arm --coverage "$campaign/stow_ranked_candidate_queue/preferred_coverage.json" \
  --catalogue "$catalogue" --reference "$campaign/moving_capture_proven_parks_05" \
  --count 36 --parks 3 --output "$arm_check"
# 从 $arm_check/qualified_coverage.json 的 loaded_preflight_eligible 选择本趟果位。
bash "$runner" plan --campaign "$campaign" --coverage "$arm_check/qualified_coverage.json" \
  --site "$site" --output "$next_pass"
```

`align` 可在一个采摘停车点之前增加 1.2–3 米的同向直进引导点。原 23 点和停车姿态不变；原图上的全车轮廓及实际 Smac 规划末段都要通过复核。示例：`bash "$runner" align --campaign "$campaign" --source "$next_pass/capture_pass.json" --lead-in background_268 1.6 --output "$aligned_pass"`。规划可行不等于实测到位，运行仍执行相同的停车门限和采摘保护。

`atlas` 从完整实测趟次的里程计估计每个原路线停姿的底盘高度、横滚和俯仰，再构建三维候选表。可传多个 `--prior` MoveIt 预检结果，避免重复检查同一姿态；`next_batch` 分布到不同路线区段，并给一部分未解果重新挑选不同的停姿。仍需执行 `arm` 和实采，候选表不能证明某颗果实不可采。

`rejoin` 可让指定果位驶离后先经过同一条完整实测车道上的短距离引导点，再按原顺序行驶。只用前方同向的实测点，并通过原车轮廓的连续采样和 Smac 复核。不修改停车判据。示例：`bash "$runner" rejoin --campaign "$campaign" --source "$next_pass/capture_pass.json" --reference "$campaign/moving_capture_proven_parks_05" --site background_679 --output "$rejoin_pass"`。

`whole_vla_split_after_aligned_06.json` 将 8 条全程样本按果树分为训练 5 条、验证 2 条、测试 1 条，训练另有 7 条旧示教。常规 1,000 步训练未通过发布门限，验证 17/18。`bash "$runner" fit-adjacent --protocol "$split" --output "$comparison" --steps 512` 在完全相同的划分和采样下比较普通流匹配与相邻动作区分。两份研究权重均保留，验证均为 17/18，独立果树测试均为 7/9；没有证据表明相邻动作损失带来额外收益。这些是离线结果，仍不发布或部署。

`whole_vla_split_after_fixed10.json` 用第四趟更新后的完整数据按果树分组。训练用 9 条全程示教和 7 条旧回放，验证 3 条，独立测试 2 条。各训练 512 步后，普通流匹配与相邻动作区分的验证结果均为 24/27，独立测试分别为 16/18 和 15/18；初始模型在这同一独立测试为 13/18。两份权重和评估保存在 `whole_vla_adjacent_phase_after_fixed10`，两条测试示教都未达到逐步全对，不代表完整闭环采摘验证。

`whole_vla_adjacent_phase_after_rolling_atlas04_11` 用新账本重新冻结按果树划分的数据，训练包括 15 条全程示教和 7 条旧回放。两组各训练 512 步；在本轮同样的 3 条验证和 2 条独立测试示教上，初始模型为 19/27 与 12/18，两个微调模型均为 25/27 与 15/18。独立测试仍无整条动作全对，两轮包含的留出数据并不完全相同，不直接比较分数。

`paper.full_orchard_fixed_holdout` 用同一批冻结的验证和测试文件直接比较数据扩充前后的模型。校准趟次新增 4 条示教，其中 1 条属于既有留出果树，不加入训练；其余 3 条补入原训练集。两组重新训练后在同一批文件上均仍是 25/27 和 15/18，没有测出提升。对照见 `whole_vla_fixed_holdout_comparison_after_calibrated13.json`。

加入随后两趟共 5 条示教后，本机 CUDA 各微调 512 步，保留两种训练方案。`whole_vla_fixed_holdout_comparison_after_calibrated14.json` 是与上一版的同批留出对照：两种模型的独立测试均从 15/18 到 16/18，全对示教从 0/2 到 1/2，验证均从 25/27 到 24/27。按最新账本重新划分果树的另一组结果在 `whole_vla_adjacent_phase_after_calibrated14/phase_comparison.json`：两种模型均为验证 25/27、测试 17/18，初始模型为 21/27、12/18；这组不能与不同留出划分直接横比。以上都是离线动作判定，不是闭环采摘成功率，也没有部署。

随后只加入通过全程验收的 629 示教，在同批留出文件上重新各训练 512 步。`whole_vla_fixed_comparison_frontier15_pass001.json` 记录两种方案的独立测试均从 16/18 到 17/18，验证从 24/27 到 25/27，独立测试中全对示教仍为 1/2。权重与逐动作结果位于 `whole_vla_fixed_holdout_frontier15_pass001`。样本量有限，未验证闭环通用性。

加入 602 的记录后，`whole_vla_adjacent_phase_after_extended_frontier15` 对更新的数据重新按果树划分。两种微调各运行 512 步，得到验证 17/18、独立测试 26/27（2/3 条示教的动作全对）；同一划分的初始模型为 14/18、21/27。这与前一组固定留出结果不是相同划分，不能直接横比；尚无本权重闭环采摘结果。

`whole_vla_fixed_comparison_hybrid22_pass001.json` 使用此前固定留出文件。加入新全程数据后，相邻动作区分方案的验证动作正确数从 25/27 到 26/27，独立测试保持 17/18，独立测试全对示教仍为 1/2。普通流匹配方案验证保持 25/27，独立测试从 17/18 到 16/18。两个权重保存在 `whole_vla_fixed_holdout_hybrid22_pass001`，尚未完成新权重闭环采摘验证。

`campaign` 用历史 `--prior RUN` 排除正在优先队列中已尝试的果位，在有限的 `--passes` 内逐趟启动并审计。未成功的果位仍保留待重试；某趟失败会保存记录并退出，不自动重跑。传入 `--plan-only` 只做预检。`stow_ranked_candidate_queue/queue.json` 和同目录 `preferred_coverage.json` 分别用于 `--queue` 和 `--coverage`，原几何清单保持独立。

`rolling` 使用完整实测车道和 MoveIt 预检在原清单上选取下一批停车位。原 23 点全部保留，停车失败、未到达、已采片段和全程样本分别记录。只有审计通过的全程示教可进入本轮的正式训练划分。可多次传入 `--arm`、`--reference` 和 `--prior`：

```bash
bash "$runner" rolling --campaign "$campaign" --coverage "$coverage" --wood "$wood" \
  --arm "$arm_check/arm_preflight.json" --reference "$completed_run" \
  --prior "$previous_run" --passes 2 --batch-size 8 --output "$rolling_output"
```

`capture` 和 `rolling` 可用 `--fixed-parking-plugin "$build/libapple_research_fixed_parking.so"`。在已加载本机 ROS 2 与 Gazebo 开发环境的终端，从 `experiments/apple_vision_rl/paper/sim_parking` 构建该动态库。它只装入本机生成的仿真场景，不改真机或 HIL。锁车前后都用同一实测静止门槛，确认底盘位姿没有被固定关节拉动，再允许机械臂动作。

`paper.full_orchard_grouped_parks propose` 以完整实测车道为参考，找出共用同一精确位置和航向的不同果位。交给 `arm` 按该组选定的所有果实一起布置碰撞对象，再用 `paper.full_orchard_grouped_parks admit` 核对各果实通过的停车偏差是否相容。Smac 把同站的果实合为一个停车点；机械臂仍逐枚做现场检查、夹取、入盘和记录。不把几何候选或机械臂预检算作实际采摘。

`paper.full_orchard_teacher_hints prepare` 从已审计趟次提取车体纵向停车误差，优先采用在同方向偏差下通过预检的停姿。`--run` 可提供完整历史以排除已完成果位和失败停姿，`--calibrate-run` 只选用相同配置的近期趟次校准。`freeze` 在 Smac 和直进复核后的计划中签入每枚果实对应的预检抓取角度；`run` 只调整本机仿真示教的候选检查顺序。碰撞、带果搬运、双指接触、入盘和停车门限不变。

`paper.full_orchard_multilane_queue` 允许用多趟通过同一原图、原起点和 23 点验收的轨迹支持一个停车候选。位置和航向来自同一条实测里程计记录，仍要求间距不超过 0.35 米、航向差不超过 0.16 弧度；`selected_lane_witnesses.json` 给出趟次、原始行号和仿真时间。原车轮廓、停车点间距和现场碰撞检查不变。`multi_drive_lane_preview_18` 从 8 趟历史回放中取得 11 个候选，其中 8 个同批通过原 Smac 和直线进站检查（9/9 段）；`multi_drive_spacing_deferred_18` 中的 19 和 648 单独通过 3/3 段。第 629 果位由单独的 `rolling_extended_frontier_15` 趟次处理。规划记录不计作示教。

`paper.full_orchard_arm_census` 将已有几何停车候选、未参加过原版机械臂预检的果位按原弧长分到三个本机回环域。各域沿用相同的原版 MoveIt 预检、碰撞网格和抓取动作链，不启动 Gazebo、不发车辆或机械臂命令。每组的 `census_receipt.json` 核验实际检查过的完整果位列表；预检不足或失败的果位仍保留为未判定，不能视为不可采。

`paper.full_orchard_offlane_recovery` 复核已有原版抓取解、但缺少临近同向行驶记录的停车位。仍要求原路线弧段邻域、原地图和木质碰撞包络，且同一个抓取方向必须同时通过名义、到位预测及实测偏差方向的完整动作链。`terrain_recovery_prior_chains_21` 登记 13 个果位的 19 个姿态，`loaded_arm_preflight_offlane_recovery_21` 中 13 个均至少有一个通过。`paper.full_orchard_hybrid_queue` 分别保留实测车道和地形预检证据，不把后者当作里程计见证；在原停车间距下补入后者。`hybrid_preview_22` 合批规划了 14 个果位，通过 15/15 段原 Smac 和直线进站检查。实际采摘仍需现场验收。

`paper.full_orchard_clearance_retarget` 根据已验证的机械臂姿态和实测停车残差生成附近的新停车目标。新目标仍须通过原车轮廓、枝干、地形和三种停车姿态下的完整原版动作链检查。`clearance_retarget_near_loaded_24` 对 59 个待验证果位搜索，56 个取得几何候选（106 个姿态），其中 24 个随后通过 `loaded_arm_preflight_clearance_retarget_24`，均未因预检而计入采摘账本。

`paper.full_orchard_shared_queue` 将已通过两个果体共存碰撞检查的同一停车位置与其余果位合批。继续保留原 8 米站间距、真实历次拒采和全程结果；不同位置不能假作一个站。`shared_batch_preview_25` 的 14 个果位共 13 次停车，14/14 段路线通过原 Smac 和进站检查；`background_928`、`background_992` 共站，尚未实采确认。

`paper.full_orchard_atlas_retry` 保留所有历史试姿，只把与实际停车偏差方向一致且未被现场拒绝的方案用作暂停搜索的依据。其他果位会继续搜索新的停姿；历史拒绝不等于不可采。

`paper.full_orchard_lane_extension` 在原路线周围加密横向停位并试小角度航向，按实测停车提前量复核估计位置。原 175 个没有新停位的果位中，首轮为 30 个找到了可供预检的新候选，集中在首段车道；其中 3 个通过代表性 Smac 路线和直线进站预检。`paper.full_orchard_stop_compensation` 另外按纵向停车提前量将两个名义可抓的候选停车目标沿行驶方向前移，重新提交原地图和原机械臂检查。两种结果都只是规划候选，其余果位仍保留作未判定。

`paper.full_orchard_ground_parks` 从原 Gazebo 地面网格和原车车轮位置估计不同停车位的底盘高程与姿态，用 3 趟完整行驶中的 17 个停车观测校准误差。对尚无停车候选的 145 个果位，其中 38 个获得新候选、36 个纳入下一轮预检。7 个代表性新停车点与原 23 点合并后，原 Smac 和直线进站复核通过 8/8 段。见 `terrain_backed_parking_proposals_17` 和 `terrain_backed_native_route_preview_17`。`paper.full_orchard_ground_arm` 在名义、预测到位和实测偏差方向下分别检查同一抓取方向的完整 MoveIt 动作链。规划和预检仍不等于实际可采；实采保留停车、碰撞、接触、入盘和全程验收。

`moving_capture_03` 在第二段的第 6 点后进入地图占用格而停车；专项复测将地图未知值和明确占用值分开统计。应用原仿真转弯配置后的 `moving_capture_04` 实测通过前八点，但因 ROS 上下文关闭中断。两项失败均保留。1,016 个原果位中的 942 个通过有限几何初筛，不能把初筛、规划或驻车预检算作实际可采或全程采集。完整批次数据未冻结前，既有权重只作为离线基线，不代表本轮新训练结果。

#### 阶段训练与闭环验证

`pilot_vla_paired_transition` 使用两条新全程示教和 45 条原果园旧实测示教。两种设置从同一权重开始，使用相同的数据、噪声和 512 步优化：普通流匹配，以及强调推进前后与闭爪差异的配对训练。两者分别在同一验证集和独立测试集达到 18/18 与 27/27 个动作，初始模型为 15/18 与 19/27；这次对照未观察到配对损失额外提高准确率。权重与 `paired_transition_results.json` 均保存在本机。

`independent_live_results.json` 记录对照权重在原果园三个留出果位的 Gazebo 驻车闭环测试，0/3 完成。三个失败分别为闭爪前带果轨迹不成立、到达果梗后发出错误动作、脱果后后撤置信不足。目标由仿真标注，执行保护未修改；两份权重仅为研究候选，不是上线模型或全量采集后的最终权重。

同一对照权重对训练见过的 7 号果完成了 9 步实采闭环，双指夹梗、脱果、入盘及收臂均有物理事件。见 `pilot_vla_seen_7_live/verified_seen_site.json` 与 `gazebo_harvest.mp4`；这是驻车回归，不计作未见果树泛化或全程行驶。

`paper.full_orchard_holdout_live` 把冻结的全程测试组还原为独立驻车复测。`freeze --split SPLIT --fit FIT --output LIVE` 固定全组果位、从全程记录读取实测停车姿态，并校验原场景和两份权重。等采集结束后用 `run --protocol LIVE/protocol.json` 分别执行 MoveIt 对照与两份 SmolVLA，在 `results.json` 中保留每次的成功确认、失败原因和原始日志路径。目标由仿真标注，复测不包含车辆行驶，结果不会回流训练集。

`whole_vla_fixed_holdout_hybrid22_pass002` 纳入上述 7 条新示教，按原 42 条版固定的验证和测试样本各训练两种配置 512 步。普通流匹配维持验证 25/27、测试 16/18；相邻物理阶段训练由验证 26/27、测试 17/18 降为验证 25/27、测试 16/18，差异含 `background_475` 的闭爪置信度未过阈值。详见 `whole_vla_fixed_comparison_hybrid22_pass002.json`。先保留 42 条版作为当前研究候选，两版均未因此取得新的闭环或真机通过结论。

`rolling_recovered_batch_39/fit_fixed` 使用同一冻结留出集，补入 8 条新的完整示教，重新训练普通流匹配和相邻物理阶段两种配置，各 512 步。两种配置验证仍为 25/27、测试由 16/18 提升至 17/18，独立测试整条动作序列为 1/2。见同目录的 `fixed_comparison.json`。最新权重已保存，但由 Gazebo 实时执行及真机表现需独立验证。

`frozen49_parked_holdout_36_revision1/verified_closed_loop.json` 对 49 条示教版完成了独立驻车闭环复测。`background_475` 与 `background_6` 上，普通流匹配、相邻物理阶段两种 VLA 配置各通过 2/2，MoveIt 对照也通过 2/2；核实了同一果实的接触、摘离、入盘和收臂。目标由仿真标注，不涉及行车或自动识别；没有用该测试记录训练。

`rolling_new_refused_stations_44/fit_fixed` 在原留出集不变的条件下纳入 `background_153` 和 `background_592` 两条全程示教。与 57 条版对比，两种配置的离线验证均由 25/27 提升至 26/27、测试维持 17/18，测试整条动作序列仍为 1/2。`comparison_against_57_recordings.json` 核对了留出样本、训练设置及两条新增示教；该版尚未进行独立驻车闭环复测。

`rolling_measured_angle_retries_49/pass_001/fit_fixed` 纳入 4 条新示教，两种配置各跑 512 步。在同一留出集上，两种配置验证均由 26/27 降为 23/27；测试分别为 16/18 和 17/18。另以 59 条版作初始权重，`fit_validation_rehearsal` 用全部新动作和同阶段旧动作进行 128 步低学习率回放。各阶段验证最高持平 26/27，按事先固定的验证规则保留 59 条版权重；冻结选择后的独立测试为 17/18。新模型均留存用于分析，离线动作成绩不代表闭环采摘成功率。

`rolling_measured_angle_retries_49/fixed_recent_recordings_comparison.json` 核对了 59、63、64 条版相同的留出数据和训练设置。64 条版两种配置均为验证 24/27、独立测试 17/18；59 条版仍是验证较好的候选。`frozen59_parked_holdout_65/verified_closed_loop.json` 独立核对了该 59 条版在两个留出果位的闭环：两种权重及 MoveIt 对照各通过 2/2，均有双指触梗、摘离、入盒和收臂。仅为使用仿真标注的驻车采摘，不代表车辆行驶、自动识果或真机表现。

`rolling_certified_frontier_58/pass_001/fit_fixed` 加入 11 条新全程示教后训练两种 75 条版 VLA，各 512 步。沿用冻结留出集，两种配置均为验证 26/27、独立测试 17/18，分别完整预测 2/3 和 1/2 个动作序列。在离线对照中，两种配置均较 64 条版验证提高 2 个动作，达到 59 条版的成绩。75 条版尚未做独立闭环复测。

`braked_full_route_pass2_replication_104/fit_fixed` 保存 86 条全程库对应的两种 VLA 权重，各训练 512 步。`fixed_comparison.json` 沿用同一留出集核对，两种配置均为验证 25/27、独立测试 17/18，验证完整序列由 2/3 降至 1/3，测试保持 1/2。新权重保留作比较，不替换当前对照权重，也不据此宣称闭环泛化改善。

`braked_mesh_and_new_700_full_route_109/fit_fixed` 保存 94 条全程库对应的两个新权重，各训练 512 步。相邻动作约束版验证恢复到 26/27（完整序列 2/3），普通版为 25/27（完整序列 1/3），两版固定测试均是 17/18（完整序列 1/2）。这是离线动作评估，尚未验证新权重的闭环采摘成功率。

`prospective_unseen_after_86_training_120/new_fruit_action_comparison.json` 在采集结束前固定了 75 条版与 86 条版的权重。对随后获得、且均未进入这两版训练的 8 个新果位，75 条版为 69/72 个动作正确、6/8 个序列完整，86 条版为 68/72 和 5/8。这 8 条示教后来用于 94 条版训练，不能作为 94 条版的独立测试。

`prospective_original_recovered_81_291_873_153/new_fruit_action_comparison.json` 对两版训练均未使用的 81、291、873 复采记录做离线比较。75 条版预测正确 23/27 个动作，94 条版正确 24/27 个动作，完整序列分别为 0/3 和 1/3。随后用新增样本训练的 97 条版保存在 `guarded_witnessed_original_route_recovery_140/fit_fixed`，两组权重各训练 512 步，固定测试仍是 17/18，验证均为 25/27。94 条相邻动作约束版的固定验证为 26/27，权重保留用于比较；以上不构成闭环采摘验证。

`prospective_original_next_six_94_97_165/new_fruit_action_comparison.json` 记录 94 条版和 97 条版在新采下的五颗果实上的独立离线比较，分别正确 41/45 和 42/45 个动作，均有 2/5 段完整序列全对。之后的 102 条版在 `guarded_remaining_six_with_measured_185_160/training_audited_163/` 保存，两个版本各训练 512 步。相邻动作约束版固定验证 25/27、固定测试 17/18；普通版为 25/27 和 16/18。五条新增示教已加入训练，因此不能再作为 102 条版的独立测试。

### 多果实批采

`record_orchard_batch.py` 按 JSON 工位表运行，每次恢复树上果实并重新停车。可以用 `--task-pair` 选择已有可摘果，或用 `--promote-background` 把两个原背景果的挂点变成有碰撞体的训练果。原场景不动。跨树工位用 `extract_orchard_wood.py` 通过 Blender 从当前 Gazebo 的 `orchard_trunks.dae` 提取碰撞网格，逐工位裁剪给 MoveIt，校验网格哈希后再使用。跨树训练变体在原挂点下使用 7 厘米果梗；原长度和变体应分开记录。

工位列表见 `orchard_collection_jobs.json`、`orchard_collection_refined.json` 和 `orchard_collection_full_rows.json`。示例：

```bash
data=.local/apple_vision_rl/whole_vla_20261119
python3 experiments/apple_vision_rl/record_orchard_batch.py \
  --source .local/hil/runtime/ackermann_apple \
  --jobs experiments/apple_vision_rl/orchard_collection_full_rows.json \
  --wood-cache "$data/orchard_wood_mesh.json" \
  --output "$data/repeat_$(date +%Y%m%d_%H%M%S)"
```

`collection.json` 逐条列出通过与拒绝原因、实际果实编号和示范路径。只有双指接触、摘离、撤离、落盒与收臂全通过才纳入数据。批次中断可用相同工位表、输出目录和 `--resume` 继续，已记录的结果不会重写。`--require-unseen-fruit` 让训练直接拒绝训练与留出组中重复的果实编号；`--visual-feedback` 从实时腕部深度图提取细果梗的位置和可见程度，保持 VLA 独立选择动作。仓库不内置权重和录制数据，均保存在 `.local/apple_vision_rl`。

本机首批保存了 16 条完整示范，覆盖 7 个果实位置和 198 个决策观测。原路线适配器 `adapter_full_v3` 已通过左右选果驻车实跑和整车到终点后留果检查。扩充适配器 `adapter_orchard_v3` 在训练未采摘过的 `background_132` 上通过 12 步离线核对及一次完整驻车实跑，尚未验证在任意其他果实或真机上的表现。二者运行证据分别保存在 `full_route_v3` 与 `unseen_background132_v3`。

### 论文实验的原方案

在独立 Gazebo 软件仿真中，用 Smac 和受限弧线控制驶入、停车及离场；SmolVLA 根据当前相机与机械臂观测提出阶段动作，MoveIt 检查并执行轨迹。预抓后，从两个尚未执行、且已通过规划检查的开爪候选中排序。学习排序器只读动作前的两帧腕部 RGB-D、运动反馈及标定；仿真中测得的双指接触及同一果实落盒、带果离场只用作训练与独立核验。与等容量视觉排序和标定几何排序对照。当前的核心任务不是让 VLA 接管底盘或绕过接触检查。

实验台账见 [RESULTS.md](paper/RESULTS.md)，论文问题与判据见 [PAPER_DIRECTION.md](paper/PAPER_DIRECTION.md)。V98 用几何基线在新开发树上完成全程。V100 在另外两棵新树采到 22 帧停车后的稀疏腕部观测，并在其中一个工位分别用接触学习排序和几何排序完成带果离场；各方法在同一批原始输入上的排序选择一致，尚未证明接触学习优于几何基线。V99 新权重仍不启用。以上均未接入交付软件、硬件在环或真机。

V101 保持原时限，在第二个工位分别用接触学习排序和几何排序完成带果离场。改动只限研究分支中同步原始帧的无损归档方式。V102 候选配对进一步区分了停车、时限和光学校验拦截，未把未闭夹的动作写成接触负样本。
