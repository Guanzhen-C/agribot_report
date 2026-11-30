# 果园采摘：RGB-D 视觉与完整采摘验证

## 在 Agribot 配置与仿真软件项目中运行

在仓库根目录执行以下命令。运行使用现有 ROS 2、Gazebo、MoveIt 和本机已准备的果园场景、夹爪与接触插件。默认联网运行 DeepSeek Flash，密钥从 `DEEPSEEK_API_KEY` 读取，也可在交互终端隐式输入。

```bash
bash scripts/orchard_visual.sh --harness --site 340 \
  --first-depth-dropout --output .validation/harvest-340-deepseek --gui

bash scripts/orchard_visual.sh --harness --site 340 \
  --first-depth-dropout --controller rules --output .validation/harvest-340-rules
```

每轮使用新的输出目录。预设工位为 340、709。其他已登记工位用 `--reference` 指定已验收的 `accepted.json`，可用 `--bench` 和 `--fixed-plugin` 指定本机资源。709 工位复测前进驶离时可重复传入 `--route-evidence`，每次指定一轮先前的驶离拒绝归档。完整参数见 `bash scripts/orchard_visual.sh --harness --help`。

本入口在本机回环 ROS 域运行软件在环试验。每轮的 `trial_plan.json` 记录工位来源、试验控制器、故障条件和运行类型，`deepseek_agent.jsonl` 记录工具调用，`result.json` 与 `stem_trace.jsonl` 保存独立验收证据。实体控制器台架入口和五工况验收见[硬件在环集成](../../docs/18_hil_integration.md)。

此目录只用于独立的 OrBot 式视觉采摘研究，不修改发布版软件、控制器 HIL 或原有采摘程序。实验在原果园重挂布局 `layout_aisle_pickable` 中使用 641 号苹果的停车位。每次启动一轮无界面仿真；默认只记录车体双相机，不向机械臂发送采摘动作。

主相机到果实的视线被更近的物体挡住；右相机原始偏航约 -54 度，目标不在画面内。将右相机朝前转至约 -18 度后，连续两轮记录中，右图分别有 756 和 760 个像素的深度与目标吻合，但均没有通过旧红色阈值的像素。第二轮启用暗光识别后，右相机找回了目标；三维果心误差约 6 毫米。

641 号原夹取点距枝条连接处约 7 毫米，MoveIt 检测到夹指与枝条相碰。沿视觉定位的同一果梗下移 17 毫米可以避开枝条；新夹点必须有当前腕部深度支持。若原来的搬运路线不可行，先在盒内不同位置和高度筛选无碰撞释放位，再用连续关节姿态抬起、折回。每段均由 MoveIt 规划，执行时仍检查腕部转角和是否滑脱。

## 复现

从本工作区运行，需要已准备好的 `agribot_report` 和原 OrBot 仿真依赖。两轮顺序运行；第二轮换一个输出目录并加入 `--shadow-fallback`。不要并行启动。

```bash
report="$PWD"
data="$report/.local/apple_vision_rl"
campaign="$data/20261122_original_orchard_23pt_campaign"
run_dir="$(mktemp -d /tmp/orbot-camera641.XXXXXX)/run"

AGRIBOT_VISION_PYTHON="$PWD/experiments/apple_grasp/camera_entry.sh" \
ROS_HOME=/tmp/agribot-camera-ros-home XDG_CACHE_HOME=/tmp/agribot-camera-cache \
nice -n 10 timeout 65s bash "$report/experiments/orbot_baseline/run.sh" \
  --reference "$campaign/serial_new_three_66_641_709_248/captures/pass_001/capture/episodes/background_641/accepted.json" \
  --bench "$campaign/contact_loaded_stem_254_compliance/four_case_bench/bench_result.json" \
  --fixed-plugin "$data/build/collection_fixed_parking/libapple_research_fixed_parking.so" \
  --layout "$data/20261124_orbot/layout_aisle_pickable/layout.json" \
  --output "$run_dir" --right-yaw -.32 --shadow-fallback

/usr/bin/python3 -B experiments/apple_grasp/camera_audit.py "$run_dir"
```

`overview_0.npz`、`overview_1.npz` 为原始彩色及深度帧，`measured_base.json` 为停车后底盘实测位姿，`result.json` 为盲检候选。场景中苹果的真实坐标仅用于 `camera_audit.py` 离线计算误差，不提供给检测器或控制器。未启用暗光检测的对照轮可能因未找到目标返回非零，但仍会保存相机帧和结果。

复现 641 号完整采摘时，在以上命令末尾追加 `--pick --stem-drop-m .017 --adaptive-carry --diagnose-ik`，并把超时提高为 `165s`。脚本仍只在本机回环的 ROS 域运行。完整通过以 `result.json` 的 `tray_and_stow_verified` 为准；`stem_trace.jsonl` 可核对双指接触、果梗脱离与松爪事件。

同一配置已连续通过两轮。原始记录在 `/tmp/agribot_641_pick_nov24_tall01` 和 `/tmp/agribot_641_pick_nov24_tall02`；两轮均验证了双指夹持、分离、入盒和收臂后苹果留在盒中。结果只适用于该停车位和该果实的仿真，未验证其他果实、真机或落果损伤。

需要本地窗口时可加 `--gui --gui-preview-sec 10 --gui-hold-sec 35`，并增加总超时。`--fruit-fill` 在本轮输出目录为活动果实和背景果实生成保留原贴图的材质副本，避免阴影中果皮变成纯黑；不改生产资源或碰撞几何。它还启用高饱和度红色分支，以减少苹果与红褐色树皮被连成同一检测区域的情况。

`--soft-contact` 是默认关闭的仿真选项。仅当腕部重新确认了果梗、夹爪打开、车体固定且严格规划失败时，才复核最后的直线接近。只允许距目标不超过 12 mm 的单侧夹垫接触果园木质网格，MoveIt 几何接触深度上限为 1.5 mm。无法确定的碰撞、自碰、连杆接触、双侧夹垫接触均拒绝，其他运动沿用原检查。不修改全局允许碰撞矩阵或 Gazebo 接触物理。每次接受或拒绝记录在 `soft_contact.jsonl`；实际夹断、松爪、入盒仍以 `stem_trace.jsonl` 和 `result.json` 判定。

`--slim-jaws --rank-angles` 使用窄指夹爪并提前选角。车体相机先找果实，腕部在一个观察位确认果梗；随后对各候选先做完整的碰撞与可达检查。对通过的角度再试探果梗方向和侧向各正负 3 mm，用通过数和关节总转动量排序。执行阶段仍用新腕部图像确认；`scout_*.npz` 与 `angle_ranking.jsonl` 分别保存观察帧和筛选过程，`execute_ranked` 记录实际交给控制器的角度。此模式不允许与 `--soft-contact` 同用。

### 加长夹爪

`--jaw-extension-mm 5` 在当轮仿真装入渐窄的加长双指，使用圆头和浅 V 形软垫夹果梗。Gazebo 与 MoveIt 使用相同的几何，腕部相机外参按新工具中心点换算。以夹爪外壳为参考，TCP 从 71 mm 前移至 76 mm。可用 `--jaw-extension-mm 10` 进行 81 mm TCP 的对照试验。

首次使用前构建对应的果梗接触和夹指执行器插件。

```bash
build="$data/build/contact_point_stem_jaws_damped"
/usr/bin/cmake -S "$report/experiments/apple_vision_rl/paper/sim_stem_break" \
  -B "$build" -DCMAKE_BUILD_TYPE=Release
/usr/bin/cmake --build "$build" --target apple_research_stem_break -j 4
/usr/bin/cmake -S "$report/experiments/apple_vision_rl/paper/sim_finger_effort" \
  -B "$data/build/finger_effort" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  "-DCMAKE_PREFIX_PATH=$report/ros2_ws/install/gazebo_ros;/opt/ros/humble"
/usr/bin/cmake --build "$data/build/finger_effort" -j 4
```

在上文的 641 号命令中加入 `--pick --record-episode --stem-drop-m .017 --jaw-extension-mm 5`，将超时提高为 `240s`。每轮的 `gripper.json` 保存型号、TCP 和接触插件哈希，`stem_trace.jsonl` 记录实际载入的 TCP 与接触事件。

加长夹爪在接触果梗后锁定双指目标，由限力阻尼执行器保持夹持。脱梗只执行一次经碰撞检查的轴向牵引。采集同时保留仿真原生夹指反馈和执行器目标，记录在 `grip_motion.jsonl`。批量验收检查保持期间指令恒定，并检查每个夹指相邻采样的最大位移和连续三帧内的最大回弹。

脱梗时用双指的实际接触位置确定果梗上的夹持点。搬运时夹持力作用于该点，`stem_trace.jsonl` 保存夹持点相对工具中心点的位移。批量验收将实际夹持点投影到同步腕部图像，核对该位置可见的果梗。

搬运搜索优先检查已验证的放果姿态，然后连续执行本轮通过 MoveIt 检查的路径。单次示教的动作间隔按仿真指令时标检查，超过 4 秒的间隔会使该条记录拒绝入库。

## 移动底盘采摘

`--mobile` 启用进场和驶离。仿真按原果园地图、树干碰撞网格和四轮地面高差筛选通行路线。登记果位用于预估机械臂工作范围和关联车体相机检测。底盘停稳并锁定后，车体 RGB-D 相机搜索果实，腕部 RGB-D 相机用新图像确认实际的果梗和夹取位置。确认入盒并收臂后，底盘沿原路线倒车驶离。

复用上文的 `report`、`data` 和 `campaign`，运行原果园里 66 号苹果的移动采摘工况。

```bash
mobile_run="$(mktemp -d /tmp/orbot-mobile66.XXXXXX)"

AGRIBOT_VISION_PYTHON="$PWD/experiments/apple_grasp/camera_entry.sh" \
ROS_HOME="$mobile_run/ros" XDG_CACHE_HOME="$mobile_run/cache" \
timeout 300s bash "$report/experiments/orbot_baseline/run.sh" \
  --reference "$campaign/serial_new_three_66_641_709_248/captures/pass_001/capture/episodes/background_66/accepted.json" \
  --bench "$campaign/contact_loaded_stem_254_compliance/four_case_bench/bench_result.json" \
  --fixed-plugin "$data/build/collection_fixed_parking/libapple_research_fixed_parking.so" \
  --output "$mobile_run/run" --pick --mobile --mobile-park-rank 4 \
  --right-yaw -.95 --shadow-fallback --fruit-fill --stem-drop-m .010 --adaptive-carry --diagnose-ik
```

`mobile_plan.json` 记录候选工位、净空和路线。`drive_approach_odometry.json` 和 `drive_exit_odometry.json` 记录底盘的实测轨迹。完整联动以 `result.json` 中的 `mobile.complete=true` 为准，此时程序已检查苹果驶离后仍在盒内。

66 号工况将倒车指令限速设为 0.045 m/s 后通过整轮验证。实测进场与驶离分别为 1.18 m、1.14 m，底盘锁定后的位置误差为 4.2 mm。两段均未记录树干接触，驶离后 66 号苹果仍在盒内。

### 中央全景找果，腕部 RGB-D 抓取

在 66 号移动工况命令中加 `--panorama --jaw-extension-mm 5`。车体中央用四路有重叠的 RGB 图模拟 360° 相机，在已核验的进场路线上连续观察果实。停车后，根据行驶期间不同观测点的视线估算候选位置。机械臂在腕部 RGB-D 确认同一果实和果梗后执行夹持、脱梗和搬运。继续采集的全景观察时标保存在 `panorama_sightings.jsonl`，停车候选写入 `result.json`，编号标在 `panorama_*.jpg`。

可加 `--deepseek-task '选择离车最近、可抓取的红色苹果'`，由 `deepseek-flash` 使用停车时的全景画面选择其中一个候选。运行从本机 `DEEPSEEK_API_KEY` 环境变量读取密钥。完整采摘仍以 `mobile.complete=true` 和驶离后果实仍在筐内为准。

66 号联网试验使用 `--mobile-park-rank 4 --mobile-exit-distance 1.0`。指定驶离距离时，停车点取自原核验倒车路段，并重新检查车身轮廓的净空。

在带 `--deepseek-task` 的全景采摘命令中增加 `--deepseek-agent`，启用多轮决策。首个腕部视角由本地规划。深度帧无效时，DeepSeek 可请求原地重拍。看不到果梗或进爪路径被拒绝时，可选 MoveIt 已检查的腕部视角、改选另一颗当前候选或跳过。恢复时，工具先取得新的 RGB-D 图像并检查实测夹点是否可达，模型再决定是否继续。落果和驶离过程沿用本地验证，任务最后向模型反馈独立的入筐结果。

`deepseek_agent.jsonl` 记录工具选择、请求编号、当轮可用工具和实际使用的图像文件。完整通过同时检查 `agent.status=verified`、`mobile.complete=true` 和 `mobile.tray_after_exit.inside_tray=true`。跳过时收臂驶离，记录 `mobile.left_without_harvest=true`。故障测试可另加 `--simulate-first-wrist-depth-dropout`，仅把该轮第一帧腕部深度置为无效，随后观测来自仿真相机。

### 全流程任务决策

将 `--deepseek-agent` 换成 `--deepseek-mission`，由同一个 DeepSeek 会话依次选择已检查的进场路线、苹果、腕部关节分支、夹持与入筐方案，以及收臂后的驶离路线。遇到多个候选时，模型可先查询其中两颗果实的可达性和带果搬运预检，再选择采哪颗。系统从本轮机械臂状态和果实方位生成多个关节解。粗定位用于前期排序，闭爪前用新腕部 RGB-D 和 MoveIt 重新检查实际抓取与带果路径。进入下一动作前按当前观测校验调用，驶离后的同一颗果实留筐是最终成功条件。

全景没有候选，或已有候选的搬运预检均未通过时，模型可选择 `inspect_scene`。机械臂先到经过 MoveIt 检查的观察位，再用连续两帧 RGB-D 核对新增果实，更新候选编号。每轮最多执行两次搜寻，果实仍须通过实测果梗和搬运路径检查才能采摘。

做对照时可在同样的 `--deepseek-mission` 下加 `--mission-rule-baseline`，用固定排序选择相同的工具候选。对照轮不需要 API 密钥。检查 `deepseek_agent.jsonl` 里的观测编号、动作编号和在线请求编号，以及 `result.json` 里实际选中的进出路线和搬运方案。比较时使用相同的果位、故障条件和关节初值配置，分别统计稳定入筐、错摘、跳过、碰撞和耗时。

可重复传入 `--mission-route-evidence 上一轮归档目录`，复测时利用同一工位的实际驶离拦停记录。规划器排除已失败的停车位、曲率和方向组合，还会搜索可前进驶离的停车位。DeepSeek 会看到各项路线的驶离方向、地面条件、净空余量和历史拦停事实。归档须有 `result.json`、`mobile_plan.json`、`drive_exit_odometry.json` 和 `deepseek_agent.jsonl`。进场与驶离仍执行地图、地面和运动中净空检查。

接口设计参考了 OpenETA 的工具结果和独立验收，以及 uni-robot-agent 的观测编号、动作回执和失败后重新观测。果园任务同时允许一次查询两颗苹果的只读预检，对底盘和机械臂动作逐项校验与执行。[OpenETA](https://github.com/OpenMOSS/OpenETA) · [uni-robot-agent 接口架构](https://github.com/Open-RUA/uni-robot-agent/blob/main/docs/architecture.md)

## 采集 VLA 视觉示教

`--pick --record-episode` 从停车锁定开始录制机械臂示教。腕部相机连续跟踪果梗。闭爪前先用观测到的果梗和果实位置估算带果撤离及入盒姿态。执行搬运时仍由 MoveIt 检查实际轨迹。默认记录右侧车体相机和腕部相机。

`visual_batch.py` 从已有冻结训练分组选择有完整原路线证据的果位，优先跨树采集。默认使用加长 5 mm 的夹爪，`--jaw-extension-mm 0` 使用原版做对照。每轮在独立的英文临时路径运行 Gazebo，结束后归档到 `--output`。以下命令先重复验证 641 号与 66 号，再按队列采集。

```bash
dataset="$(mktemp -d '/media/cgz/工作盘/Agribot_Apple_Paper/visual_teacher-XXXXXX')"

/usr/bin/python3 -B experiments/apple_grasp/visual_batch.py \
  --split "$campaign/serial_new_three_66_641_709_248/captures/training/split_fixed.json" \
  --bench "$campaign/contact_loaded_stem_254_compliance/four_case_bench/bench_result.json" \
  --fixed-plugin "$data/build/collection_fixed_parking/libapple_research_fixed_parking.so" \
  --layout "$data/20261124_orbot/layout_aisle_pickable/layout.json" \
  --output "$dataset/batch" --limit 48 \
  --pilot-site background_641 --pilot-site background_66 --pilot-site background_641 \
  --preview-repetitions 3 --preview-minimum 2
```

从 `index.json` 选择 `status=accepted` 的记录。每条的 `archive` 加上 `raw` 指向同步双相机 RGB、实测关节与 TCP、下发关节与夹爪动作。现有 `continuous_dataset.read_windows` 可读取 10 Hz、16 步的动作窗口。果位标识和仿真接触及托盘结果保存在验收记录，用于核对标签。

验收要求同一果实双指夹持、果梗实际脱离、稳定入盒、收臂后仍在盒内，以及闭爪和搬运期间有同步动作窗口。失败记录保留在各轮 `admission.json` 和 `worker.log`。641 号使用果园重挂布局，其余按原场景果位采集，布局字段在每轮 `result.json`。

执行 `/usr/bin/python3 -B experiments/apple_grasp/export_teacher_windows.py "$dataset/batch" "$dataset/train.json"` 可导出当前已通过的记录。JSON 保存图像路径、语言指令、果位和树编号，以及每条示教对应的夹爪型号，配套 NPZ 保存 7 维本体状态和 16 × 7 动作数组。导出保留实际末端移动、转动或夹爪开度变化的窗口，原始连续记录保留规划等待和稳定停留。

可用 `--site background_122` 单独复测果位。`--wide-wrist-scout` 增加腕部观察角度。`--reference-view` 优先尝试历史通过记录中的进爪方向，夹点仍由当前帧确认。两种配置都沿用相同的碰撞与采集验收。

全队列采两轮时使用 `--rounds 2 --retry-alternate-views`，并将 `--limit` 设为两轮果位数加上试采次数。第二轮优先使用历史方向并增加腕部观察角度。按树冻结的验证集与测试集继续保留。

`--previous-batch 路径/batch/index.json` 将已验收的放果姿态作为本轮规划的候选。每次仍按当前观测和场景重新检查整条轨迹。
