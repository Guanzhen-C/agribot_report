# Agribot 论文改写材料

供网页大模型直接读取。资料截至 2026 年 11 月 30 日。文档包含改写任务、软件技术资料、硬件在环与采摘实验事实、证据索引，以及原论文文字和表格。

## 1. 改写任务

请用中文重写一篇完整的工程研究论文，围绕**农机配置与算法仿真软件的硬件在环平台，以及以 DeepSeek Flash 工具调用 Harness 实现的移动苹果采摘**。保留有数据支撑的工程细节，把平台设计、算法方法、实验和讨论串成一篇论文。配置产品目录、完整代码路径和部署工具可放入附录或可复现性说明。

建议包括题名、中英文摘要和关键词、引言与相关工作、平台设计、采摘方法、实验设计与实测结果、讨论与局限、结论及参考文献。用一幅图说明 PC、X5、HPM6750 的通信闭环，用一幅图说明 DeepSeek 如何选择工具并接收独立验收回执。沿用本文给出的实验数字、运行编号和参考文献，缺少的图、样本或作者单位可标为待补。

论文中请保持以下证据表述。

| 命题 | 当前实证状态 |
| --- | --- |
| 产品已有实体控制器在环功能 | 五个正常工况进行了台架测试，最终交付汇总 30 条通过 |
| 原 Car0 HIL 采摘 | 真实 X5、HPM6750 与 USB-CAN 参与底盘通信，Gazebo 机械臂和果实完成两果入盒 |
| DeepSeek Harness 采摘 | 340 和 709 在 Gazebo 软件在环（SIL）中通过代表性案例，含失败和固定规则对照 |
| 两种决策方式的成功率差异 | 已有配对案例中两者均可通过，现有样本适于报告机制与案例，统计差异待估计 |
| DeepSeek Harness 跟实体 CAN 同轮闭环 | 试验方案已定义，Car0 HIL 任务适配与联合实板试验待完成 |
| 桌面中选择 DeepSeek 算法 | 仓库内有独立命令行调用入口，Unity 桌面入口待接 |
| 实际果园采摘 | 当前实验对象为虚拟底盘、机械臂、果实、地面和枝条 |
| 仓库代码与复现范围 | 可按仓库目录核对项目基线、DeepSeek 研究模块和运行入口。复现实验还需要准备本地场景资源、插件和冻结工位输入 |

写作时维持 HIL、SIL 和实车三个试验层次。固件烧录成功和单个工具成功属于过程证据，端到端通过依赖各环节的同轮独立记录。历史台架验收、SIL 研发案例和待进行的 HIL 试验宜各自用表明确条件、分母及判据。以 **DeepSeek Flash** 为模型名，以 **任务 Harness** 或 **宿主编排与执行校验层** 为实现名，模型调用由宿主约束到当前有效的工具。原初稿在文末，可重组其表述。

## 2. 仓库和版本

| 项目 | 信息 |
| --- | --- |
| 产品名称 | 农机配置与算法仿真软件，桌面入口使用“农机配置平台” |
| 代码仓库 | [Guanzhen-C/agribot_report](https://github.com/Guanzhen-C/agribot_report) |
| 本批研发资料发布前的基线 | `main` 上的 `34c9fc6395d8471e958dd750e7047886fad174a8`，提交消息为 Preserve the verified HIL baseline and ordinary simulation workflow |
| 相关公开发布版 | [v0.1.0-20261117-hil-records](https://github.com/Guanzhen-C/agribot_report/releases/tag/v0.1.0-20261117-hil-records) |
| 运行环境 | Ubuntu 22.04 x86_64、ROS 2 Humble、Gazebo Classic 11，RViz 用于运行观察和导航交互。Unity 构建版本为 6000.0.26f1，预编译 Linux 版本可在运行端使用 |
| 源码与大文件 | 源码、元数据和清单在 Git，模型、视觉权重和 Linux 程序通过版本化 Release 附件分发。资源和安装程序按 SHA-256 及源码指纹校验 |
| 苹果采摘研究来源 | 最初位于独立工作区 `agribot_ws/ros2_ws/research/apple_grasp`，已复制到本地 `agribot_report/experiments/apple_grasp` |
| 本批配套资料 | `experiments/apple_grasp/`、果园仿真脚本、论文和 HIL 交付资料。原始研究运行记录使用本地索引定位 |

## 3. 软件总体架构与功能

软件的日常流程为**选车、装配、配置场景和算法、导出并启动仿真、观察导航和作业、停止并复核证据**。

- **Unity 配置层**提供三维车库、车型选择、绕车查看、传感器和机具装卸、爆炸图、受支持的车辆参数编辑、内置或扫描场景选择、五组算法配置、普通仿真与 HIL 启停、测试记录入口。车型参数编辑主要以 Car0 为代表。设备装配和动画状态参与启动校验。
- **配置生成层**从 Unity 导出 `vehicle_config.json` 和 OBJ/MTL。Python 校验结构、有限值、尺寸单位、运动学、轮与转向、传感器外参、机具和资源，再生成 URDF、SDF、YAML 和 manifest。配置指纹将运行结果绑定到具体输入。ROS 使用米、秒、弧度和 FLU（X 前、Y 左、Z 上）；Car0 的参考点为后轴中点，其他车按各自配置定义。
- **Gazebo 与 ROS 2 层**运行车辆运动学、轮地接触和虚拟传感器。仿真的相机、激光、IMU、模拟 GNSS、里程计和时钟进入定位及 Nav2。统一 launch 按车辆配置选择阿克曼或差速/履带。RViz 可观察地图、代价地图、图像和轨迹，也可发单目标或有序经停任务。
- **运行管理层**先检查输入，必要时准备生成配置及构建，再管理应用拥有的进程。普通仿真通常等待 RViz 任务，预配置路线的专用场景可以自动加载经停点。位置、角度或停车门限随运行方案确定。
- **配置 AI 助手**面向用户问答、装配推荐和算法推荐，利用当前页面、车型、机具、场景、近期操作和会话信息。通过结构化模型输出生成用户确认的配置卡片，目录工具为只读的 `list_scenes({})`。该助手与研究用苹果采摘 Harness 是两个入口，各有独立职责。
- **额外视觉 AI**提供目标检测、实例分割、人体姿态等相机画面叠加。配置界面中的这一组视觉选项与 FAST-LIVO2 定位相机、苹果采摘腕部 RGB-D 有各自用途。
- **可选扫描场景**由本机导入管理，涉及三维高斯外观、射线/地图/可通行网格及传感器适配。伏羲农场是本地扫描场景的专用软件仿真案例，包含 104 个经停点、Car3、风送植保机以及 KF-GINS、Smac 和 RPP 配方，可选 MPPI 变体。该案例的输入与验收独立于本文五种台架工况。

### 3.1 车型、场景与算法目录

配置目录包含 **10 款车型、57 个装配预设和 9 个内置场景**。支持装配级与场景级适配，目录规模与实测用例覆盖率分别统计。标准传感器模块为激光雷达、RTK（双天线）、相机、IMU。

| 车型 | 名称 | 运动学 | 主要机具与适配类别 |
| --- | --- | --- | --- |
| Car0 | 阿克曼小车 | 阿克曼 | Lite6 六轴机械臂与夹爪 |
| Car1 | 大型驾驶室拖拉机 | 阿克曼 | 中耕机、凿式犁、圆盘耙、开沟机、林地粉碎机、铣土机、大蒜播种机、灌水覆膜播种机 |
| Car2 | 宽轮驾驶室拖拉机 | 阿克曼 | 同类八种耕作与播种机具 |
| Car3 | 履带小车 | 差速/履带 | 可配置机械臂。风送植保机与碎枝机有专用 HIL 方案 |
| Car4 | 通用轮式拖拉机 | 阿克曼 | 八种耕作与播种机具，圆盘耙有动力换挡和 CVT 的 HIL 方案 |
| Car5 | 紧凑型开式拖拉机 | 阿克曼 | 同类八种耕作与播种机具 |
| Car6 | 紧凑型轮式拖拉机 | 阿克曼 | 凿式犁、圆盘耙、开沟机、中耕机及两类播种机 |
| Car7 | 带驾驶室轮式拖拉机 | 阿克曼 | 耕作与播种机具，加双轴农用拖车 |
| Car8 | 骑乘式割草机 | 阿克曼 | 前置割草刀杆 |
| Car9 | 履带式联合收割机主机 | 差速/履带 | 谷物收割割台 |

| 场景 ID | 名称 | 目录用途 |
| --- | --- | --- |
| `wide_headland` | 宽地头机具运输区 | 大型机具运输、地头转弯 |
| `orchard` | 苹果园 | 巡检、喷洒、机械臂任务 |
| `arable_field` | 玉米试验田 | 巡检、行间作业 |
| `greenhouse` | 温室行间 | 行间巡检 |
| `farmyard` | 农场运输区 | 运输和巡检 |
| `tomato_greenhouse` | 番茄温室 | 作物观察与视觉识别 |
| `strawberry_field` | 草莓种植区 | 行间巡检与地头转弯 |
| `vineyard` | 葡萄园 | 行间巡检与植株观察 |
| `vegetable_field` | 蔬菜试验田 | 分区巡检与作物观察 |

| 组 | 可配组件 | 功能 |
| --- | --- | --- |
| 几何感知 | STVL、Voxel | 三维障碍标记/清除与代价地图 |
| 额外视觉 | 关闭、目标检测、实例分割、姿态估计 | 观察、可视化 |
| 定位 | FAST-LIVO2+RTK、FAST-LIO2、NavSat ESKF、KISS-ICP | 统一位姿与里程计接口 |
| 规划 | Smac Hybrid-A*、NavFn、Theta*、Smac 2D、必经点直连 | 全局路径与任务约束 |
| 控制 | MPPI、RPP、DWB | 局部路径跟踪，适配车辆几何和运动学 |

FAST-LIVO2 使用相机、激光和 IMU，RTK 提供全局约束。宽地头等低特征场景优先使用适配的 NavSat 配方。原生依赖和现有算法在论文中可作为复用组件说明，项目贡献侧重配置转换、双仿真入口、HIL 工况编排、证据追溯与任务编排。

## 4. 实体控制器在环平台

### 4.1 台架拓扑及启动

- **仿真 PC**运行 Unity、Gazebo、虚拟传感器、PC 侧 CAN 桥和独立记录器。Gazebo 内的车辆和机具为被控对象。
- **RDK X5**运行实时输入下的定位、规划、控制和作业任务，部署到独立 HIL 工作区。需保留对真车配置、安装及服务的指纹保护。
- **HPM6750**运行与工况配对的板卡固件，参与底盘和机具的控制或 CAN 转发。PC 和 X5 两侧经 USB-CAN 与板卡构成物理命令和反馈链。两端另通过网口交换 ROS 2 仿真时钟、传感器与机械臂数据。机械臂接口和底盘 CAN 是两条不同通道。
- **起停与保护**按“组合和资源校验 → 设备绑定及受保护工作区检查 → OpenOCD 烧录与读回 → CAN 配置及核对 → 拉起 PC 与 X5 → 传感器、反馈、定位和导航就绪 → 授权并执行 → 撤销授权与归档”运行。小车和拖拉机配置使用专用隔离 ROS 域。命令租约、零速握手、停止保护、失败清理和独立记录器构成可复查的启动与运行链。
- **线速和物理边界**由工况指定。Car0 使用 1 Mbps，Car3/Car4 使用 250 kbps。被测 ECU 和物理通信链进入台架，底盘、机具、接触、虚拟传感器及环境由仿真提供。台架用途是验证控制器与仿真被控对象的实际交互。
- **被动证据**以 `run_id` 绑定配置、烧录、CAN、传感器、定位、路线、作业和终点窗口。运行证据索引和设备归档文件有 SHA-256 封存。状态机、试验工具和记录器有各自日志。

```mermaid
flowchart LR
    PC[仿真 PC / Unity、Gazebo、CAN 桥] <-->|USB-CAN| MCU[HPM6750 / 工况固件]
    MCU <-->|USB-CAN| X5[RDK X5 / 定位、导航、任务]
    PC <-->|以太网 ROS 2 / 时钟、传感器、机械臂| X5
    PC --> REC[独立记录与证据封存]
    X5 --> REC
```

### 4.2 五工况及归档结果

| 工况 ID | 车和机具 | 典型任务 | 实测运行编号 | 终点误差 / m | 位置容差 / m | 最大平面速度 / m/s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `ackermann_apple` | Car0 + Lite6 | 苹果园 1→2→3，沿途两果采摘入盒和驶离 | `20261117T160700_521fdf7a` | 0.191087 | 0.263294 | 0.000345780 |
| `tracked_sprayer` | Car3 + 风送植保机 | 苹果园行走，风机与水泵工作及停机 | `20261117T134959_0498bea9` | 0.396194 | 0.418502 | 0.001463122 |
| `tracked_shredder` | Car3 + 碎枝机 | 苹果园行走，碎枝刀轴工作及停机 | `20261117T133333_b21a1f70` | 0.385205 | 0.418502 | 0.001451329 |
| `tractor_powershift` | Car4 + 圆盘耙 | 宽地头，动力换挡、下放作业、抬升转弯和停靠 | `20261117T144458_3fcd9f2b` | 0.938854 | 1.092562 | 0.000033819 |
| `tractor_cvt` | Car4 + 圆盘耙 | 同类宽地头作业，CVT 连续变速 | `20261117T145122_a4564126` | 1.011192 | 1.092562 | 0.000348567 |

- **导航分工**：Car0/Car3 的正常 HIL 配方为 FAST-LIVO2+RTK、Smac Hybrid-A*、MPPI；Car4 为 NavSat ESKF、Smac Hybrid-A*、MPPI。Car3 的风机、水泵、刀轴属于专用机具协议路径，Car4 的悬挂、作业件和传动属于专用台架协议。喷雾、碎土等视觉效果需按其仿真建模边界表述。
- **验收分母**：2026-11-17 至 18 的交付汇总中，三类控制器各 10 条正常工况用例，共 30/30 条通过。这些用例引用五个最终纳入的运行，并非 30 次独立完整实验。交付报告为《农机控制器硬件在环测试报告 V1.0》，配套测试用例 V1.8 及需求规格说明 V2.3；电子汇总的 `requirements_version` 字段保留 V2.2。论文引用时分别注明文件版本和记录字段。
- **Car0 独立验收**：仿真接触与果盒证据确认两个不同苹果，末次 CAN 统计 25,720 命令帧，18,765 非零命令，68,697 反馈帧，错误及通道重建均为 0。终点表用各轮 `terminal.json` 同一来源；采摘独立观察中的终点误差约为 0.189798 m，对应另一套时间采样。
- **PNG 相机检查**：Car0 发送端原图和接收端解码记录各 74 帧，按双方时标重叠区间的内部样本配对，有 72 帧 RGB 哈希匹配，内部无未配对原帧或解码帧。证据为 `sensor-audit.json` 的 `pixel_comparison` 与逐帧哈希。它测的是本轮 PNG 传输解码一致性，帧数是观察结果。
- **位姿记录释义**：`independent/independent-pc.json` 的位姿记录按 `[t,x,y,z,q_x,q_y,q_z,q_w]` 排列。Python 切片 `[1:3]` 取索引 1、2，对应 x、y；`[4:8]` 取索引 4–7，对应四元数，8 是排除的切片上界。四元数转航向后按时间展开，航向范围是展开序列的最大值减最小值。Car0 该项 1,895 组、XY 包围盒对角 39.724 m、航向变化范围 3.438 rad，判据为样本不少于 3、XY 范围大于 2 m、航向范围大于 0.2 rad。
- **圆盘耙历史专项**：动力换挡的 `harrow-history/observations.jsonl` 可对照 `history.poses` 和 `plant.values`。举例运行首个作业段从 0 增至 1，最大 302 段，抬升时历史累计保留 68.501 s 仿真时间且未观察到错误新增段。适用判据为段数增长且大于 0，抬升后历史至少保留 1 s，无错误新增作业段。这是机具作业历史行为的数字证据。

## 5. DeepSeek 移动采摘 Harness

### 5.1 研究背景和实现

项目此前尝试采集视觉示教并试验 VLA。当前论文方法使用已有几何视觉与可复查运动规划，各阶段由 DeepSeek Flash 编排；VLA 代码属于既有独立研究入口。未经核验的旧演示数量、损耗和训练成功率请保留为待补信息。

1. **进场配置**。基于已登记果园工位生成停车与进出圆弧的候选，以阿克曼几何、车辆扫掠轮廓、地图树干、四轮地面与跟踪余量筛查。可纳入同工位历史拒绝证据，排除对应停车位、曲率及方向，搜索可前进驶离的候选。DeepSeek 选择候选，底盘按里程计闭环跟踪，采摘期间锁定车体。
2. **中央全景粗定位**。车身中央四路重叠 RGB 视角模拟 360°，行进时提取红色阈值与连通域，按视线和尺度粗估并利用多时刻视线交会得到三维位置。停稳后模型查看图像和标记候选，可对候选查询腕部和带果搬运的几何预检。
3. **主动视觉恢复**。初始全景为空，或可用候选的搬运预检均未通过时，可调用 `inspect_scene`。机械臂移动到经检验的观察位，连续两帧腕部 RGB-D 关联确认新增果实。首帧深度失效可用 `refresh_wrist` 重拍。两次主动搜寻上限属于当前实现。
4. **果实与果梗几何估计**。腕部 RGB-D 彩深对齐并反投影。用色域和连通域选取红果深度面，稳健最小二乘拟合受半径约束的球面。再在果实上方选取细长点簇，经奇异值分解估计果梗轴线和夹持点。用当前深度确认点位，窗口可追踪夹爪遮挡后的果梗。
5. **抓取、脱梗、搬运**。从现有关节状态和果实方位生成多进爪角度与 IK 分支，用 MoveIt 筛查接近、夹持位置、避碰和带果搬运。其中预检用于排序，执行前依据新鲜腕部观测重新检查。选择合格方案后双指保持夹持、沿果梗牵引脱离、搬运至筐、松爪待稳定再收臂。正式案例采用 Lite6、窄指软垫、TCP 加长 5 mm 的渐窄指爪。
6. **驶离与独立验收**。收臂后选择当前停车位对应的允许驶离路线。成功判据为同一果实的双指夹持、实际脱梗、松爪、驶离完成以及最终仍在筐内。使用独立果实接触和位姿观测，并核对选定工具实际执行记录。

模型输入包含用户目标、当前观测编号、候选动作、几何事实和必要相机图像，输出结构化工具名和参数。宿主验证当前动作许可、参数、调用 ID 和现场状态。仅允许同批查询不同苹果的只读预检，运动工具按阶段执行。不合法调用记录拒绝，可按当前有效工具做一次有界重询。模型每轮收到动作回执。工具示例有 `drive_ingress`、`evaluate_apple`、`inspect_scene`、`select_apple`、`choose_wrist_plan`、`commit_delivery`、`drive_egress`、`verify_basket`。低层控制始终由本地轨迹、里程计和运动保护执行。

```mermaid
flowchart LR
    S[中央全景 RGB 与腕部 RGB-D] --> G[识别、几何定位与候选校验]
    G --> A[DeepSeek Flash 选择工具]
    A --> H[宿主检查观测、动作和参数]
    H --> L[ROS 2 底盘控制与 MoveIt]
    L --> E[独立接触、脱梗及果筐验收]
    E -->|动作结果与观测| A
```

### 5.2 软件在环记录

各表行代表具体试验，参数与最终结论见对应的 `result.json`、`deepseek_agent.jsonl`、`stem_trace.jsonl`、`trial_plan.json`、`mobile_plan.json` 及进出场里程计。以下归档末尾编号便于在原始目录定位。

| 工位 | 条件、策略 | 观察结果 | 归档定位 |
| --- | --- | --- | --- |
| 340 | 旧版仅做选果与腕部恢复 | 找不到带果到筐的合格方案，安全跳过 | `gtqlSt` |
| 340 | DeepSeek 全流程，常规 | 倒车驶离后果实留筐，通过 | `KzmGfz` |
| 340 | 固定排序，常规 | 倒车驶离后果实留筐，通过 | `qd0d3v9l` |
| 340 | DeepSeek 全流程，首个腕部深度帧置无效 | 重拍、抓取入筐、驶离后复核通过 | `m07nbew5`、`v6d7u1q4` |
| 709 | DeepSeek 全流程，倒车驶离 | 双指夹持、脱梗和入筐已完成，驶离约 0.222 m 时航向偏差约 0.211 rad，触发保护，本轮未通过 | `urpj9b5n` |
| 709 | DeepSeek 全流程，利用同工位旧拦停记录重筛 | 全景初始为空，主动腕部搜寻成功，前进驶离完成，同果留筐通过，底盘树干接触记录 0 | `tj6Pef` |
| 709 | 固定排序，同组历史拦停证据 | 使用不同路线/腕部候选，前进驶离与留筐通过 | `1hhvqq8q` |
| 340 | 项目入口在线复测，首帧深度无效 | 10 次在线决策，调用 `refresh_wrist`，同果留筐通过，累计模型请求墙钟 10.703 s | `deepseek340` |
| 340 | 项目入口固定排序配对复测，首帧深度无效 | 同任务与工位，重拍和同果留筐通过，树干接触记录 0 | `rules340` |

709 在线成功轮 9 次模型决策累计约 7.106 s，仅统计模型请求的墙钟时间。驶离路径计划 1.0 m，实际前进驶离观察 13.8 s 仿真时间。在固定规则结果也通过的条件下，前进路线重筛与主动视觉工具有明确行为证据，DeepSeek 的相对统计收益目前未知。项目整合后的代码回归，采摘及底盘部分 66 项通过，视觉模块测试 5 项通过，作为软件测试单列。

### 5.3 软件调用与复现条件

```bash
bash scripts/orchard_visual.sh --harness --site 340 \
  --first-depth-dropout --output .validation/harvest-340-deepseek --gui

bash scripts/orchard_visual.sh --harness --site 340 \
  --first-depth-dropout --controller rules --output .validation/harvest-340-rules
```

使用本机 ROS、Gazebo、MoveIt、本地果园资源和插件，以及冻结的 `accepted.json`。项目命令行入口在本机隔离 ROS 域运行并记录 `physical_can=false`。配置资源和程序部署的 GitHub Release 基线与这批本地研究插件、案例归档要分别准备。真实运行使用本机环境提供模型凭据。论文的复现说明可给环境变量名，测试密钥和台架个人配置不属于论文数据。709 的前进驶离复测还可引用同工位先前的拒绝归档。

## 6. 联合 HIL 待完成试验

1. 在隔离台架上，把研究任务的底盘动作接到 X5 原生驱动入口，沿用既有 Car0 实体 CAN 闭环与固件、授权和停止保护。PC 侧继续提供同一版本的果园、相机与独立接触观察。接好后用日志确认研究任务的进场、驶离实际经过 CAN，而非 SIL 速度桥。
2. 用区组配对测试在线 DeepSeek 与固定排序，共享本地运动工具、果位、地图、车辆初值、夹爪、视觉等条件。典型组为正常、腕部首帧无效、全景遮挡。保留多个未参与调试的工位，随机排列运行顺序，记录全部成功与失败。
3. 按同一运行号同步采集模型决策、场景及固件摘要、双向实体 CAN、时钟和底盘响应、接触与果筐事件。以进场、采摘、驶离和同果留筐判定任务，独立测量全程、各阶段及模型请求延时，分别报告墙钟与仿真时间。跨组估计配对成功差值及区间，并说明样本量和失败原因。
4. 桌面产品若需可视选用 DeepSeek，另将研究入口接到 Unity 的明确模式选择与运行状态，随后验证桌面启动路径和实体 HIL 路径。控制器板卡及 USB-CAN 当前未在 PC 枚举，联合 HIL 保留待复验状态。

## 7. 源码、证据与复现索引

| 路径或来源 | 论文可核查内容 |
| --- | --- |
| `README.md`、`docs/01_overview.md`、`docs/12_detailed_functions.md`、`docs/13_user_manual.md` | 产品目录、操作、功能和边界 |
| `docs/02_architecture.md`、`docs/06_algorithms.md`、`docs/07_interfaces.md`、`docs/11_code_map.md`、`docs/14_catalog_reference.md` | 配置数据流、算法、接口、完整车型和 57 预设 |
| `docs/14_fuxi_farm_104.md`、`docs/15_reproducibility.md`、`docs/19_release_distribution.md` | 扫描场景案例、重现与资源分发 |
| `unity/Assets/AgribotConfig/Runtime/RosSimulationLauncher.cs`、`unity/Assets/AgribotConfig/Resources/farm_vehicle_presets.json` | 普通仿真 UI 与装配配置 |
| `unity/Assets/Scripts/LastPanel.Hil.cs`、`unity/Assets/Scripts/HilSimulationUi.cs`、`unity/Assets/AgribotConfig/Runtime/HilSimulationLauncher.cs`、`unity/Assets/AgribotConfig/Resources/hil_profiles.json` | 桌面 HIL 入口、设备和工况匹配 |
| `ros2_ws/src/agribot_vehicle_config_tools`、`agribot_vehicle_description`、`agribot_farm_sim`、`agribot_k2_sim` | 配置生成、统一仿真、目录与 AI 助手、扫描场景 |
| `ros2_ws/src/agribot_hil_apple`、`ros2_ws/src/agribot_hil_hitch`、`resources/hil/` | CAN 桥和采摘、履带机具、悬挂与传动，台架固件场景资源 |
| `tools/hil/cli.py`、`workflow.py`、`backend.py`、`agent.py`、`ros_control.py`、`tools/hil_recording/` | HIL 启动状态机、PC/X5 角色、读回、放行和记录 |
| `docs/18_hil_integration.md`、`docs/deliverables/20261118_hil_delivery/` | HIL 方案、30 条实测汇总、证据索引和报告 |
| `experiments/apple_grasp/harvest_agent.py`、`mobile_trial.py`、`mission_planning.py`、`panorama_harvest.py`、`mission_scout.py`、`tray_transfer.py` | DeepSeek 决策、路线和关节候选、全景、主动腕视觉和带果搬运 |
| `experiments/apple_grasp/camera_trial.py`、`run_mission.py`、`scripts/orchard_visual.sh`、`experiments/orbot_baseline/run.py`、`vision.py`、`mobile_station.py` | 项目实验入口、SIL 生命周期、几何感知和局部底盘跟踪 |
| `.validation/apple-harness-integrated.cwck9M/{deepseek340,rules340}/` | 项目内实际配对结果。本地证据 |
| `docs/papers/agribot_hil_deepseek_harvest.docx`、`agribot_hil_deepseek_harvest.pdf` | 原始 Word 和 PDF 初稿 |

图片的单文件替代说明。原稿图 1 上半部为实体控制器 HIL 拓扑，下半部为 Gazebo 软件在环的观测、DeepSeek、本地执行、独立验收闭环。原稿图 2 左图是 709 的腕部主动搜寻 RGB，枝叶旁的目标标记为 1，右图是近距离果梗和双指对准。两图的实验层次如本文件 §4–5 所述。

## 附录 A. 五工况的 30 条硬件在环验收项目

题名、判据和结论来自 `docs/deliverables/20261118_hil_delivery/30条实测汇总.json`。把表中判据视为本轮正常工况的验收协议。具体运行编号与工况对应见 §4。


### 整机控制器

| 用例 ID | 用例 | 接受条件 | 本次结论 |
| --- | --- | --- | --- |
| TC-HIL-VCU-001-a | 车型工况与实际固件匹配 | 五工况实际烧录的固件标识、SHA-256及CAN速率与所选工况一致；不以仅有文件或发送成功判定。 | 通过 |
| TC-HIL-VCU-001-b | 正常启动的烧录与校验完成 | 各工况本次flash.log均包含Programming Finished和Verified OK，且记录位于本次运行编号目录。 | 通过 |
| TC-HIL-VCU-001-c | 硬件就绪后提交任务 | 实际阶段记录依次包含waiting_ready、starting_mission、running、completed；未就绪时不提交正常任务。只验收正常启动顺序，不验收故障拒绝分支。 | 通过 |
| TC-HIL-VCU-001-d | 正常行走的物理CAN反馈 | 独立PC记录存在至少3组实际CAN状态，正常记录无fault、errors或transport_recoveries；拖拉机另须物理动力报文审计通过。不是零丢包或故障注入验收。 | 通过 |
| TC-HIL-VCU-001-e | 动力换挡正常作业 | 默认D任务通过，动力审计通过，实际模式含2，实际挡位记录至少两个非零挡位；保留实际挡位与曲线，不另测试非法换挡请求。 | 通过 |
| TC-HIL-VCU-001-f | CVT正常作业与连续调比 | 默认E任务通过，动力审计通过，实际模式含3，总传动比有非零变化且位于原200至900范围内；不测新增负载或参数边界。 | 通过 |
| TC-HIL-VCU-001-g | 动力状态的ISOBUS返回 | 原正常任务动力审计通过，0x642至0x645四类反馈均有实际收到及匹配统计，匹配数等于各自收到数；不推断全程零丢包。 | 通过 |
| TC-HIL-VCU-001-h | 整机五阶段任务顺序 | D/E实际stages名称和顺序与本次manifest.goals一致，五阶段均action=completed且planned_points大于1。 | 通过 |
| TC-HIL-VCU-001-i | 正常终点撤销驱动与制动 | 终点后完整5秒仿真观察，最后1秒至少有3组实际动力状态，模式与使能为0、制动为1。只验收正常任务结束，不验收看门狗故障分支。 | 通过 |
| TC-HIL-VCU-001-j | 真实车辆工作区保护记录 | 本次real_runtime_checks.jsonl至少3道实际保护检查，全部unchanged=true；不修改X5真车工作区和服务。 | 通过 |

### 智能机具控制器

| 用例 ID | 用例 | 接受条件 | 本次结论 |
| --- | --- | --- | --- |
| TC-HIL-IMP-001-a | 挂载机具和工况绑定 | 本次界面请求、实际加载程序证明及保存的任务配置对应同一工况；实际固件匹配。不是安装尺寸或错误通道拒绝专项。 | 通过 |
| TC-HIL-IMP-001-b | 两颗不同苹果的规划与夹取 | 实际机械臂独立审计通过，本次任务harvested至少包含两个不同果实标识；不测不可达或非法关节请求。 | 通过 |
| TC-HIL-IMP-001-c | 行驶期间夹爪保持 | 默认采摘任务中实际行驶保持审计status=passed；沿用原审计的0.25毫米上限，不新增夹持中错误请求专项。 | 通过 |
| TC-HIL-IMP-001-d | 采摘结束果盒留果 | 本次任务正常成功，至少两颗不同苹果实际进入原果盒，final_cargo覆盖全部harvested且inside_tray均为true。 | 通过 |
| TC-HIL-IMP-001-e | 植保风机与水泵实际联动 | 本次任务成功，实际work_fan_joint和work_pump_joint均有大于50弧度每秒的运行样本，且存在active=true作业事件；截图补充外观。 | 通过 |
| TC-HIL-IMP-001-f | 植保作业结束停止机具 | 终点后完整5秒仿真观察，最后1秒至少3组实际风机/水泵状态，全部转速绝对值小于1弧度每秒。喷头外观由截图记录，不宣称本条覆盖遮挡故障专项。 | 通过 |
| TC-HIL-IMP-001-g | 碎枝机实际旋转与停转 | 本次任务成功，work_shredder_joint实际运行样本大于50弧度每秒，存在active=true，终点后实际停转检查通过。不是实物木料粉碎效果验收。 | 通过 |
| TC-HIL-IMP-001-h | 默认作业中的悬挂升降 | 默认任务成功，实际悬挂位置同时覆盖低于150和高于8850计数，工作行有实际入土样本。沿用原0/9000目标与150计数范围，不做断令保持专项。 | 通过 |
| TC-HIL-IMP-001-i | 圆盘耙作业与已耕痕迹保留 | 被动记录的实际作业段有增长，抬升后历史保留至少1秒仿真时间且不新增错误作业段，原history审计passed=true；截图记录翻土外观，不作土壤力学认证。 | 通过 |
| TC-HIL-IMP-001-j | 机具任务实际完成 | 五工况的本次X5任务结果实际成功；采摘、喷水、碎枝、悬挂作业对应的原任务自身检查满足。无结果、取消、错误或仅有启动请求均不得通过。 | 通过 |

### 自动驾驶导航控制器

| 用例 ID | 用例 | 接受条件 | 本次结论 |
| --- | --- | --- | --- |
| TC-HIL-NAV-001-a | 仿真传感器和时钟接收 | 运行阶段被动传感器审计passed=true，时钟、IMU及GNSS均持续推进；Car0/Car3另含雷达与相机接收及PNG像素核对，Car4不追加相机要求。 | 通过 |
| TC-HIL-NAV-001-b | 实际定位程序与就绪 | 已加载程序证明passed=true且运行编号相符；Car0/Car3保持FAST-LIVO2+RTK，Car4保持NavSat配置；有独立定位样本，不以真值代替定位输入。 | 通过 |
| TC-HIL-NAV-001-c | 本次地图与任务配置可追溯 | 本次归档含任务、Nav2参数、车型/模型文件及地图像素SHA-256，保存清单非空；明确记录当次配置，不改变原路线和地图。 | 通过 |
| TC-HIL-NAV-001-d | 实际Smac规划与MPPI执行 | 任务中实际保存非空规划路径；已加载的独立原生MPPI控制库证明通过。Car4每阶段planned_points大于1，其他工况navigation中存在成功执行且非空路径记录。 | 通过 |
| TC-HIL-NAV-001-e | 车辆实际平移与转向 | 独立真值轨迹有至少3个样本，平移范围大于2米且航向变化范围大于0.2弧度；不是直接修改模型位姿。 | 通过 |
| TC-HIL-NAV-001-f | 定位及路径跟踪测量 | 按消息仿真时戳取得定位XY和路径跟踪XY的有效测量样本，保存P95、最大值及样本数，结果有限；本条只验收可测量与可追溯，不新增精度承诺。 | 通过 |
| TC-HIL-NAV-001-g | 默认路径目标执行记录 | Car0实际完成配置的往返导航阶段；Car3按原三点顺序提交路径，原生剩余路径反馈连续推进到末段且独立终点误差满足原容差；Car4实际五阶段顺序完成。保留执行索引/实际目标，不要求人员重新选点。 | 通过 |
| TC-HIL-NAV-001-h | 默认全程正常结束 | 所选工况完整任务正常成功；不是仅启动Gazebo或行驶一小段。取消、失败或缺少最终任务结果均不通过。 | 通过 |
| TC-HIL-NAV-001-i | 终点位置与停止状态 | 终点后原5秒仿真观察通过，位置在本车原半轴距容差内，实际速度满足Car0/Car3不超过0.02米每秒、Car4不超过0.03米每秒。替换原软件夹具和历史失败恢复核查，不宣称本次测试故障恢复。 | 通过 |
| TC-HIL-NAV-001-j | 终点后不新增规划及完整归档 | 终点观察无新增规划，所选本次记录无采集错误、正常完成且正常停止，原始证据哈希清单可核对，记录绑定实际运行编号；测试人员截图另附报告。 | 通过 |

## 附录 B. 57 个 Unity 车辆装配预设

以下组合同步自 `unity/Assets/AgribotConfig/Resources/farm_vehicle_presets.json`。表中车型以 Unity 车库标识为准。HIL 的专用运行配置另由五工况目录管理。

| 预设 ID | 车型 ID | 显示名称 | 机具 |
| --- | --- | --- | --- |
| car1_chisel | Car1 | 大型驾驶室拖拉机 | 凿式犁 |
| car1_crusher | Car1 | 大型驾驶室拖拉机 | 悬挂式林地粉碎机 |
| car1_cultivator | Car1 | 大型驾驶室拖拉机 | 悬挂式中耕机 |
| car1_garlic | Car1 | 大型驾驶室拖拉机 | 大蒜播种机 |
| car1_groove | Car1 | 大型驾驶室拖拉机 | 六行开沟机 |
| car1_harrow | Car1 | 大型驾驶室拖拉机 | 圆盘耙 |
| car1_interrow | Car1 | 大型驾驶室拖拉机 | 四行铣土机 |
| car1_mulch | Car1 | 大型驾驶室拖拉机 | 灌水覆膜播种机 |
| unity_car1 | Car1 | 大型驾驶室拖拉机 | 不安装农具 |
| car2_chisel | Car2 | 宽轮驾驶室拖拉机 | 凿式犁 |
| car2_crusher | Car2 | 宽轮驾驶室拖拉机 | 悬挂式林地粉碎机 |
| car2_cultivator | Car2 | 宽轮驾驶室拖拉机 | 悬挂式中耕机 |
| car2_garlic | Car2 | 宽轮驾驶室拖拉机 | 大蒜播种机 |
| car2_groove | Car2 | 宽轮驾驶室拖拉机 | 六行开沟机 |
| car2_harrow | Car2 | 宽轮驾驶室拖拉机 | 圆盘耙 |
| car2_interrow | Car2 | 宽轮驾驶室拖拉机 | 四行铣土机 |
| car2_mulch | Car2 | 宽轮驾驶室拖拉机 | 灌水覆膜播种机 |
| unity_car2 | Car2 | 宽轮驾驶室拖拉机 | 不安装农具 |
| car4_chisel | Car4 | 通用轮式拖拉机 | 凿式犁 |
| car4_crusher | Car4 | 通用轮式拖拉机 | 悬挂式林地粉碎机 |
| car4_cultivator | Car4 | 通用轮式拖拉机 | 悬挂式中耕机 |
| car4_garlic | Car4 | 通用轮式拖拉机 | 大蒜播种机 |
| car4_groove | Car4 | 通用轮式拖拉机 | 六行开沟机 |
| car4_harrow | Car4 | 通用轮式拖拉机 | 圆盘耙 |
| car4_interrow | Car4 | 通用轮式拖拉机 | 四行铣土机 |
| car4_mulch | Car4 | 通用轮式拖拉机 | 灌水覆膜播种机 |
| unity_car4 | Car4 | 通用轮式拖拉机 | 不安装农具 |
| car5_chisel | Car5 | 紧凑型开式拖拉机 | 凿式犁 |
| car5_crusher | Car5 | 紧凑型开式拖拉机 | 悬挂式林地粉碎机 |
| car5_cultivator | Car5 | 紧凑型开式拖拉机 | 悬挂式中耕机 |
| car5_garlic | Car5 | 紧凑型开式拖拉机 | 大蒜播种机 |
| car5_groove | Car5 | 紧凑型开式拖拉机 | 六行开沟机 |
| car5_harrow | Car5 | 紧凑型开式拖拉机 | 圆盘耙 |
| car5_interrow | Car5 | 紧凑型开式拖拉机 | 四行铣土机 |
| car5_mulch | Car5 | 紧凑型开式拖拉机 | 灌水覆膜播种机 |
| unity_car5 | Car5 | 紧凑型开式拖拉机 | 不安装农具 |
| compact_tractor | Car6 | 紧凑型轮式拖拉机 | 不安装农具 |
| tractor_chisel | Car6 | 紧凑型轮式拖拉机 | 凿式犁 |
| tractor_cultivator | Car6 | 紧凑型轮式拖拉机 | 悬挂式中耕机 |
| tractor_garlic | Car6 | 紧凑型轮式拖拉机 | 大蒜播种机 |
| tractor_groove | Car6 | 紧凑型轮式拖拉机 | 六行开沟机 |
| tractor_harrow | Car6 | 紧凑型轮式拖拉机 | 圆盘耙 |
| tractor_mulch | Car6 | 紧凑型轮式拖拉机 | 灌水覆膜播种机 |
| cab_chisel | Car7 | 带驾驶室轮式拖拉机 | 凿式犁 |
| cab_crusher | Car7 | 带驾驶室轮式拖拉机 | 悬挂式林地粉碎机 |
| cab_cultivator | Car7 | 带驾驶室轮式拖拉机 | 悬挂式中耕机 |
| cab_garlic | Car7 | 带驾驶室轮式拖拉机 | 大蒜播种机 |
| cab_groove | Car7 | 带驾驶室轮式拖拉机 | 六行开沟机 |
| cab_harrow | Car7 | 带驾驶室轮式拖拉机 | 圆盘耙 |
| cab_interrow | Car7 | 带驾驶室轮式拖拉机 | 四行铣土机 |
| cab_mulch | Car7 | 带驾驶室轮式拖拉机 | 灌水覆膜播种机 |
| cab_tractor | Car7 | 带驾驶室轮式拖拉机 | 不安装农具 |
| cab_trailer | Car7 | 带驾驶室轮式拖拉机 | 双轴农用拖车 |
| mower_front_cutter | Car8 | 骑乘式割草机 | 前置割草刀杆 |
| ride_on_mower | Car8 | 骑乘式割草机 | 不安装农具 |
| harvester_header | Car9 | 履带式联合收割机主机 | 谷物收割割台 |
| tracked_harvester | Car9 | 履带式联合收割机主机 | 不安装农具 |

## 附录 C. 原论文初稿正文与表格

以下按原 Word 顺序转写，图像说明见 §7。改写时可重组，并以本文前部分的项目和实测资料核对数据与状态。

### 面向果园移动采摘的农机配置与算法仿真平台及 DeepSeek 任务闭环

*Agribot 项目组   ·   2026 年 11 月 30 日*

摘要  为在实体控制器台架上复现农业车辆及机具作业，构建基于 Unity、ROS 2 和 Gazebo 的农机配置与算法仿真软件。平台连接仿真 PC、RDK X5、HPM6750 和两侧 USB-CAN，将车型、传感器、机具、场景及任务绑定到可追溯的配置，并按运行编号归档实测证据。历史硬件在环台架在五个正常工况中通过 30 条测试用例。面向果园移动采摘，提出由 DeepSeek Flash 调用受约束技能的任务闭环，串联停车、全景找果、腕部 RGB-D 查找果梗、MoveIt 抓取入筐与驶离复核。软件在环试验中，340 工位从故意注入的首帧深度无效恢复，709 工位从全景无候选状态主动获取目标并完成前进驶离。固定规则对照也能完成代表性工况。本文报告平台实板结果、算法软件在环结果及同轮实板联合验证方案。

关键词  农机仿真，硬件在环，移动采摘，DeepSeek，工具调用，RGB-D

*Agricultural Machinery Configuration and Simulation for Mobile Apple Harvesting with a DeepSeek Task Harness*

Abstract  We present an agricultural machinery configuration and simulation platform that connects a Gazebo plant to an RDK X5 and an HPM6750 over Ethernet and physical CAN. Its existing hardware-in-the-loop campaign passed 30 acceptance cases across five nominal configurations. A DeepSeek Flash task harness for mobile apple harvesting selects verified skills for station access, active fruit search, stem localization, grasping, placement, and departure. In software-in-the-loop runs, the harness recovered from an invalid initial wrist-depth frame and found a fruit missed by panoramic detection. A deterministic controller sharing the same skills also succeeded in representative runs. We report the two sets of observations and specify a joint hardware-in-the-loop experiment for the task harness.

### 1  引言

苹果采摘需要同时解决车辆停靠、枝叶遮挡中的深度测量、末端进爪和稳定交付。Silwal 等在果园实地试验中验证了对移动、视觉及抓取的系统集成 [1]。在开发阶段，硬件在环（HIL）允许控制器与仿真的被控对象闭合反馈，检查实际接口、程序运行和控制行为 [2]。果园工位的视觉和抓取失败也需要保留独立的执行证据，才能定位是目标选错、局部轨迹不可行，还是已经入筐但驶离失败。

本文研究两个问题。其一，如何把车辆和机具配置、实体控制器、ROS 2 通信及 Gazebo 被控对象组织成可复查的试验平台。其二，如何让视觉语言模型经工具参与多阶段采摘，同时沿用已有的几何测量、运动规划和执行保护。本文给出平台的实体控制器验收、采摘方法的软件在环（SIL）示例以及联合 HIL 的测量方案。

### 2  农机配置与硬件在环平台

平台使用 Unity 的装配与仿真设置页选择车型、机具、场景、传感器和算法。HIL 工况目录把每组配置绑定到版本化的场景、任务和固件。PC 运行 Gazebo 车辆及机具物理、合成传感器和 CAN 反馈桥。X5 运行相应的定位、规划、运动控制及任务节点。HPM6750 执行对应控制或中继固件。节点经 ROS 2 [3] 和以太网传递仿真时钟、传感器及机械臂数据，底盘通过两侧 USB-CAN 和 HPM6750 交换命令和反馈。Gazebo 的运动与接触是模型生成的观测 [4]。

*图 1  平台控制器回路和采摘 Harness 的现有验证链*

#### 2.1  启动、执行及采证

启动器校验工况、固件摘要、设备身份和 X5 独立工作区，使用 OpenOCD 写入并读回校验，再配置台架 CAN。PC 与 X5 就绪后检查时钟推进、硬件反馈和定位及导航生命周期，满足放行条件后才启动作业。运行期间使用命令租约与通信错误门控。终点或中断时撤销授权并归档。记录器按运行编号被动收集配置、烧录、物理 CAN、传感器、路径、机具反馈及终点窗口，使用 SHA-256 封存归档。

五个工况覆盖 Car0 阿克曼采摘、Car3 履带植保、Car3 履带碎枝、Car4 动力换挡圆盘耙及 Car4 CVT 圆盘耙。Car0 和 Car3 的导航工况使用 FAST-LIVO2 与 RTK 融合、Smac Hybrid-A* 和 MPPI。Car4 使用 NavSat ESKF、Smac Hybrid-A* 与 MPPI，并记录动力与悬挂反馈。记录器与执行程序各自保留结果，支持根据机具反馈或独立位姿复查任务完成。

### 3  DeepSeek 采摘任务闭环

#### 3.1  观测、技能和结果回执

Gemini Robotics ER 2 的具身推理与工具编排 [5]、OpenETA 的执行回执与结果核验 [6]、uni-robot-agent 的观测和动作接口 [7] 为任务层设计提供参考。采摘 Harness 在每个阶段收集观测 oₜ、本地允许的工具集合 Aₜ 与此前动作回执。DeepSeek Flash 读取自然语言目标、结构化测量和必要图像，返回 aₜ ∈ Aₜ。宿主检查工具名称、观测有效性、候选编号和执行前状态。执行或拒绝后写入回执，再进入下一轮。动作标识具有一次性，同一轮可并行查询两颗水果的只读预检。

从登记的工位参考点扩展停车位，计算阿克曼底盘可达的进出圆弧，并对地图、车身扫掠轮廓和四轮地面高差检查。DeepSeek 从合格候选中选择路线，底盘按里程计闭环跟踪。驶出候选可用同工位历史的真实拦停记录排除已失败的停车位、方向和曲率组合。停车和机械臂运动互锁。

#### 3.2  全景搜寻、腕部定位与带果移动

车体中央使用四路重叠 RGB 视角模拟 360° 观察，以颜色与连通域生成红苹果检测。用像素尺度得到单视图的粗距离，再依据车辆移动时的视线交会估算三维候选。全景无候选或候选交付预检均未通过时，模型可选择碰撞筛查后的腕部观察位，以连续两帧 RGB-D 确认新增候选。腕部阶段将深度投影到三维，使用带半径约束的稳健球面拟合估计果心，在果心上方的细长点集中用奇异值分解求果梗轴线和接触点。

MoveIt [8] 根据腕部新观测生成多个进爪角度和逆运动学分支，检查进给、夹持位置、带果撤离和筐内松爪姿态。深度失效可以重拍，夹爪外壳碰撞可以换角度，路径不可行时可改选目标或安全退出。模型批准合格计划后，控制器保持双指目标，执行脱梗、低转动搬运和松爪，待果实稳定后收臂，再驶离工位。

定义整轮通过条件为 S = G ∧ D ∧ R ∧ T ∧ E。G、D、R 分别表示同一果实的双指夹持、脱梗和松爪事件，T 表示收臂并驶离后该果实仍在筐内，E 表示驶离完成且通过运行中的保护检查。验收使用独立的 Gazebo 接触及果实位置观察，与模型的动作判断分别留档。

### 4  实验结果

#### 4.1  现有平台的实体控制器在环实测

2026 年 11 月 17 日至 18 日的交付汇总给出了五工况中最终纳入的运行编号，共有 30 条正常作业用例通过。整机控制器、智能机具控制器和自动驾驶导航控制器各 10 条。按汇总索引重新计算了五份运行证据索引及其所列文件摘要，机具和位置数据与运行号关联 [9]。

*表 1  五组实体台架终点观察结果*

| 工况 | 运行编号 | 终点误差 / m | 位置容差 / m | 最大速度 / m·s⁻¹ |
| --- | --- | --- | --- | --- |
| Car0 · Lite6 采摘 | 20261117T160700_521fdf7a | 0.191 | 0.263 | 0.00035 |
| Car3 · 风送植保 | 20261117T134959_0498bea9 | 0.396 | 0.419 | 0.00146 |
| Car3 · 碎枝 | 20261117T133333_b21a1f70 | 0.385 | 0.419 | 0.00145 |
| Car4 · 动力换挡圆盘耙 | 20261117T144458_3fcd9f2b | 0.939 | 1.093 | 0.00003 |
| Car4 · CVT 圆盘耙 | 20261117T145122_a4564126 | 1.011 | 1.093 | 0.00035 |

Car0 的独立台架记录显示两颗不同果实完成夹取并留在果盒。最终 CAN 桥统计接收 25,720 帧命令，其中 18,765 帧为非零命令，发送 68,697 帧反馈，错误与通道重建均为 0。相机在重叠时间开区间内有 72 帧原图与 PNG 解码图匹配，匹配依据为同时间戳帧的 RGB 哈希。两组观察分别验证本轮 CAN 和图像链路，采摘使用平台原任务控制器。

#### 4.2  采摘 Harness 的软件在环试验

采用 Gazebo 果园、阿克曼车体、Lite6 和加长 5 mm 夹爪，在固定登记工位测试。固定规则控制器沿用同一组候选生成、腕部传感器、MoveIt、安全约束与验收指标，按确定排序选择工具。表 2 包含开发期间观察到的退出失败、恢复回归和对照试验 [10]。

*表 2  Gazebo 代表性执行与固定规则对照*

| 工位 | 任务控制器 | 条件 | 过程观察 | S |
| --- | --- | --- | --- | --- |
| 340 | 旧版腕部恢复 | 正常 | 无可行搬运，安全跳过 | 未通过 |
| 340 | DeepSeek 全流程 | 正常 | 倒车驶离，果实留筐 | 通过 |
| 340 | 固定规则 | 正常 | 倒车驶离，果实留筐 | 通过 |
| 340 | DeepSeek 全流程 | 首帧深度无效 | 重拍后夹持与入筐 | 通过 |
| 709 | DeepSeek 全流程 | 倒车候选 | 入筐后航向超限停机 | 未通过 |
| 709 | DeepSeek 全流程 | 历史拦停后重筛路线 | 腕部找果，前进驶离 | 通过 |
| 709 | 固定规则 | 同一组历史拦停记录 | 腕部找果，前进驶离 | 通过 |
| 340 | 项目入口复测 | 首帧深度无效 | DeepSeek 重拍与驶离验收 | 通过 |
| 340 | 项目入口固定规则 | 首帧深度无效 | 重拍后驶离验收 | 通过 |

709 工位的倒车试验在采摘已完成后出现约 0.211 rad 的航向偏差并触发保护。前进试验中，全景候选为空，模型选择腕部搜寻并新增候选，再调用预检和采摘工具。接触、脱梗、松爪和留筐事件关联同一果实，最终底盘树干接触为 0。该轮 9 次在线决策累计约 7.11 s 墙钟时间，仅统计模型请求。固定规则选了不同的候选编号和腕部计划，也通过了独立验收，现有数据支持针对这些故障的流程可行性。

*图 2  709 工位 Gazebo 腕部观测。左为主动搜寻并编号，右为果梗与夹爪对准。*

### 5  同轮硬件在环验证方案

将采摘 Harness 接到 Car0 研究任务。PC 侧复用全景、腕部数据与 Gazebo 果梗、果筐观察接口。工作站的短程底盘技能接到 X5 原生底盘驱动的命令入口，控制命令和真实 CAN 反馈经现有 HPM6750 与 PC 桥回到 Gazebo 被控对象。抵达采摘位后通过 ROS 机械臂接口执行经验证的 MoveIt 轨迹。平台的设备绑定、固件校验、通信租约、就绪检查和授权撤销沿用原 HIL 入口。SIL 回环运行时使用的软件速度桥由实体闭环替换。

实验采用以工位和条件为区组的配对设计。开发工位为 340 与 709，另冻结未参与路线和视觉调试的工位。每个区组匹配场景版本、果位、底盘初值、夹爪、任务指令和软件参数，随机排列在线 Harness 与固定排序的顺序。常规作业、首帧深度无效、全景遮挡分别标注，报告全部尝试与失败原因。链路故障专项可以加入零令保持和恢复观察，单独统计保护结果。

主要指标是整轮通过比例。次要指标包括找果与重获比例、错摘或空摘、重拍次数、停止原因、每阶段墙钟时间及模型请求延时。每次运行将工具选项、回执、固件校验、物理 CAN 命令及反馈、车辆位姿与抓取事件绑定在同一运行编号，并记录仿真时标与接收墙钟。只有实测非零 CAN 命令与相应反馈、Gazebo 底盘响应和最后果筐证据同时成立时，才计入联合 HIL 成功。样本量根据先导试验的配对不一致率设定，报告配对差值及置信区间。

### 6  讨论与结论

现有证据覆盖配置软件的五个实体控制器工况、两处果园工位的软件在环采摘和典型恢复。已有台架记录提供物理链路和仿真被控对象的基础。新算法测试显示，通过将语义决策约束到当前可执行工具，可以把找果、改视角、备选停车、抓取和验收连成一次任务。709 的对照表明，前进路线筛选本身也改善了可执行性。DeepSeek 相对于共享相同技能的固定规则的成功率差异，需要在同轮实体台架和未调工位上估计。

实验限制包括冻结登记工位、已知红色果种、仿真深度噪声、模型化枝叶及果梗接触。实体台架验证拟考察控制器和 CAN 闭环时序对采摘任务的影响，真实果园部署还需用实际传感器和执行器测量遮挡、果梗破断、果实损伤与停车误差。

### 参考文献与证据

[1] Silwal A, Davidson J R, Karkee M, et al. Design, integration, and field evaluation of a robotic apple harvester. Journal of Field Robotics, 2017, 34(6), 1140–1159. https://doi.org/10.1002/rob.21715

[2] Isermann R, Schaffnit J, Sinsel S. Hardware-in-the-loop simulation for the design and testing of engine-control systems. Control Engineering Practice, 1999, 7(5), 643–653. https://doi.org/10.1016/S0967-0661(98)00205-6

[3] Macenski S, Foote T, Gerkey B, et al. Robot Operating System 2. Science Robotics, 2022, 7(66), eabm6074. https://doi.org/10.1126/scirobotics.abm6074

[4] Koenig N, Howard A. Design and use paradigms for Gazebo, an open-source multi-robot simulator. IROS, 2004, 2149–2154. https://doi.org/10.1109/IROS.2004.1389727

[5] Google DeepMind. Gemini Robotics ER 2 model card. https://deepmind.google/models/model-cards/gemini-robotics-er-2/

[6] OpenMOSS. OpenETA. Architecture and action pipeline. https://github.com/OpenMOSS/OpenETA

[7] Open-RUA. uni-robot-agent architecture. https://github.com/Open-RUA/uni-robot-agent/blob/main/docs/architecture.md

[8] PickNik Robotics and MoveIt maintainers. MoveIt Motion Planning Framework. https://moveit.ai/

[9] Agribot 项目组．农机控制器硬件在环测试报告 V1.0，2026-11-18．交付件及其 30条实测汇总.json、evidence_index.json、各轮运行归档。

[10] Agribot 项目组．果园 340 与 709 工位软件在环试验，2026-11-29 至 30．归档含 result.json、deepseek_agent.jsonl、stem_trace.jsonl 与 trial_plan.json。

#### 实验归档定位

台架实测索引位于 docs/deliverables/20261118_hil_delivery。Gazebo 代表性原始记录以归档目录末尾的编号定位。旧版 340 为 gtqlSt，正常 DeepSeek 为 KzmGfz，掉帧回归为 v6d7u1q4，固定规则为 qd0d3v9l。709 倒车试验为 urpj9b5n，前进驶离 DeepSeek 为 tj6Pef，固定规则为 1hhvqq8q。项目采摘入口位于 scripts/orchard_visual.sh，方法位于 experiments/apple_grasp。

项目入口在线复测位于 .validation/apple-harness-integrated.cwck9M/deepseek340，使用冻结工位和首帧深度失效条件。

配对固定规则复测位于同目录的 rules340，在线与固定规则两轮均选择重拍，并完成同果留筐验收。
