# 农业机器人配置驱动的硬件在环验证平台与受约束移动采摘方法

**A Configuration-Driven Hardware-in-the-Loop Platform and Constrained Task Planning for Mobile Apple Harvesting**

作者、单位、通信作者〔待作者确认〕

## 摘要

为使农机配置、仿真模型和实体控制器试验可追溯，本文构建由 Unity 配置端、ROS 2 与 Gazebo 仿真环境、RDK X5 和 HPM6750 实体台架组成的验证平台。平台根据版本化工况生成运行工件并归档独立证据。针对移动苹果采摘，采用中央多视角 RGB 搜索和腕部 RGB-D 果梗定位，令 DeepSeek Flash 在本地校验过的候选工具中选择动作，由本地控制完成运动，并按同一果实的夹持、脱梗、释放及驶离后留筐验收。五种正常工况的五次选定硬件在环（HIL）运行满足全部 30 条交付判据，终点误差为 0.191–1.011 m，均低于各自容差。软件在环（SIL）试验记录了首帧深度失效后的原位重采及全景无候选时的主动腕部搜索。340 和 709 工位的四轮联合 HIL 均在进场和驶离时经实体 CAN 驱动仿真底盘，并完成仿真果实的同果验收。DeepSeek 与固定规则在三组 SIL 和两组联合 HIL 配对中均通过。结果支持该平台的闭环验证能力及两种策略在所测条件下的任务可行性，策略增益及田间有效性仍需独立验证。

**关键词**　农业机器人｜硬件在环｜移动苹果采摘｜主动视觉｜大语言模型｜机器人任务规划

## Abstract

We developed a configuration-driven validation platform that links a Unity configurator, ROS 2 and Gazebo simulation, and a physical bench with an RDK X5 and an HPM6750. Versioned profiles bind generated artifacts, controller firmware, and independent test records. For mobile apple harvesting, a central multi-view RGB system scouts fruit, and wrist RGB-D estimates the peduncle. DeepSeek Flash selects from host-validated tools, while local controllers execute motion. An independent observer tracks each fruit from gripping through detachment and release to retention after departure. Five selected hardware-in-the-loop (HIL) runs met all 30 acceptance checks. Their terminal position errors ranged from 0.191 to 1.011 m and met the corresponding scenario tolerances. Software-in-the-loop (SIL) trials demonstrated recovery from an injected first-frame depth loss and active wrist search when the panoramic detector returned no candidate. Four coupled HIL runs at two orchard stations used physical CAN to drive the simulated chassis during ingress and departure, with simulated arm, fruit, and basket verification. Both the DeepSeek and fixed-rule policies passed the three paired SIL conditions and the two paired HIL conditions tested. These cases establish feasibility under the tested conditions. Estimating policy gains and field performance requires further independent trials.

**Keywords**　Agricultural robotics / Hardware-in-the-loop / Mobile apple harvesting / Active perception / Large language model / Robot task planning

## 1 引言

农业装备的车体几何、运动学、传感器外参和机具接口共同决定控制器运行条件。配置变更需要同步落实到仿真描述、固件和作业判据，试验结果还需追溯到实际加载的配置。HIL 将实际控制器接入虚拟被控对象，可检查控制软件及物理接口在闭环中的响应 [1]。ROS 2 和 Gazebo 分别提供机器人通信及物理仿真基础 [2, 3]。本文面向一套多车型、多机具的农业机器人软件，研究如何从配置与接口约束生成运行工件，并在台架中将实体控制器动作与独立任务证据关联起来。

苹果采摘的田间研究已经展示了果实定位、机构设计和物理采收的系统集成 [4]。移动采摘还涉及停车可达性、遮挡下的复观测和带果搬运后的安全驶离。SayCan 将语言模型与机器人技能可供性结合 [5]，Gemini Robotics ER 2 的公开资料展示了具身推理中的视觉观测与工具调用 [6]。本文借鉴任务级工具调用思路，用本地几何和反馈约束 DeepSeek 的选择，在指定工位考察深度重采、主动搜索和路线重筛。实验依次检查五种正常工况的实体控制器验收、采摘决策对两类观测异常的响应，以及采摘流程与实体底盘通信能否在同一轮完成闭环。

## 2 配置驱动的仿真验证

### 2.1 配置与运行工件

Unity 配置端管理车体尺寸、驱动与转向方式、传感器安装位姿、机具装配和场景资源，采用米、秒和弧度及车体前左上（FLU）坐标。Car0 的参考点为后轴中点。Python 生成器根据配置校验车型与控制接口、传感器与定位输入、机具与关节及通信接口、工况与资源引用的一致性。通过校验的输入生成 URDF、SDF、YAML 和运行清单。配置及引用资源摘要与运行编号关联，用于检查文件身份及追溯试验条件。模型精度与传感器标定需独立测量。

平台目录收录 10 款车型、57 个装配预设和 9 个内置场景。普通仿真可复用 FAST-LIVO2+RTK、NavSat ESKF、Smac Hybrid-A*、MPPI 等集成组件。实体 HIL 入口要求车型、机具、场景、传动和算法组合匹配预定义工况。图 1 给出台架组成和两条通信路径。

![实体 HIL 台架拓扑](figures/01-hil-topology.png)

*图 1　实体控制器 HIL 台架。PC 与 RDK X5 通过以太网交换 ROS 2 数据，HPM6750 和两端 USB-CAN 接口连接底盘命令与反馈。记录按运行编号关联。*

### 2.2 试验启动、授权与归档

HIL 启动器依次匹配工况、校验设备与固件身份、检查隔离工作区、以 OpenOCD 烧录并校验固件、设置 CAN、启动 PC 和 X5 节点。收到工况所需的时钟、传感器、控制反馈及就绪消息后才授予运动许可。授权由命令租约管理，超时或流程失败时撤销，执行停机和归档。X5 的 HIL 工作区独立于真车运行工作区，试验前后核对受保护文件指纹。Gazebo 提供车辆、机具、环境、接触和虚拟传感器，实体台架提供计算节点、嵌入式固件和物理 CAN 交互。

每轮使用独立运行编号保存配置与固件标识、起停阶段、CAN、传感器、位姿、作业和终点观测。历史导航工况中，Car0 和 Car3 运行 FAST-LIVO2+RTK，Car4 运行 NavSat ESKF，三类均使用 Smac Hybrid-A* 与 MPPI。Car0 的 CAN 线速为 1 Mbit/s，Car3 和 Car4 为 250 kbit/s。采摘联合 HIL 复用 Car0 的固件与实体链路，其短程工位控制使用 Gazebo 里程计，具体范围见第 4.3 节。

## 3 受约束移动采摘方法

### 3.1 工位、停车和路线候选

每轮任务从已登记工位的参考场景生成进场、停车和驶离组合。候选需满足阿克曼转向几何，并通过扫掠车体轮廓、树干净空、四轮地面条件和跟踪余量检查。停车筛选还考虑机械臂的作业空间。历史驶离拦停可作为下一轮输入，对对应的停车与曲率组合重新筛查。模型或规则选定通过检查的候选后，本地控制器按里程计跟踪曲线。运行中的曲线横向和航向跟踪上限分别为 0.075 m 和 0.21 rad。终点捕获检查位置误差 ≤0.06 m、航向误差 ≤0.10 rad、从起点直线位移 ≥0.8 m，并要求线速度与角速度绝对值分别 ≤0.03 m/s 和 ≤0.10 rad/s。底盘停稳锁定后才操作机械臂。收臂状态、关节反馈及净空满足条件后才驶离。

### 3.2 全景搜索与果梗定位

车体中部安装四路重叠 RGB 视角模拟 360° 覆盖，各路分辨率 480×360，水平视场 104°，仿真更新率 5 Hz。颜色阈值和连通域提取红色果实候选，按表观尺度得到视线上的初始距离。停车后，将当前视线与进场过程中来自不同位置的相容视线配对。依据视线分离度和最近间隙排除不可靠配对，对通过检查的距离取位置分组中位数，再汇总为果实粗定位。全景初始无候选或候选均缺少可行搬运方案时，可移动到已通过可达性和碰撞检查的腕部观察位。新增目标需在两帧 RGB-D 中关联，果心距离不超过 0.022 m。

腕部相机分辨率 640×480，水平视场 79°。将对齐的 RGB-D 反投影到作业坐标系，用红色连通域、局部深度一致性及空间尺度提取果面点。设反投影点为 pᵢ、球心为 c、半径为 r，径向残差为 ‖pᵢ − c‖₂ − r。求解时采用 soft-L1 损失，半径约束为 24–40 mm，并以 32 mm 为半径先验。仅保留果面绝对残差中位数低于 5.5 mm 的结果。该阈值用于筛除不符合球面模型的候选。果梗在估计果实上方的窄区域提取，对细长点簇进行奇异值分解，按主轴朝向和点分布筛选，并在参考高度估计夹持点。腕部深度缺失时可原位重拍，发现遮挡时可从合格观察位复观测。

### 3.3 任务工具与执行约束

宿主在每一阶段生成观测 oₜ 和允许调用集合 Aₜ。输入包括任务指令、观测编号、车辆与腕部候选、前次动作回执及所需 RGB 图像。在线策略通过 Responses API 调用 DeepSeek Flash，试验代码记录的 API 模型名为 `deepseek-flash`，温度为 0，输出上限为 512 token。输出是工具名及候选 ID。验证包括当前阶段的工具许可、参数类型及枚举值、调用 ID 唯一性，以及动作前对最新反馈的复核。批量调用仅用于在预算内预检不同果实的只读工具。全流程遇到无效结构可重询一次，仍无法获得合规调用时停止该决策。主动腕部搜寻最多两个观察位，选果后的腕部视角尝试上限为四。

核心工具包括 `drive_ingress` 和 `drive_egress` 选择合格路线，`evaluate_apple` 查询可达性与带果搬运前检，`inspect_scene` 主动搜索，`refresh_wrist` 原位重拍，`choose_wrist_plan` 选择观察与关节分支，以及 `commit_delivery` 批准接近、夹持、脱梗和投放方案。机械臂使用 Lite6、窄指软垫夹爪及加长 5 mm 的 TCP，使用 MoveIt 检查多进爪角度、逆运动学分支及带果搬运路径。执行前根据腕部新观测重估果梗并复核轨迹。仿真接触记录用于核实双指夹持、果梗断开和松爪事件，最终以驶离后的果筐观测确认同一果实仍在筐内。

固定规则策略使用相同的观测、候选生成、安全检查与执行器。规则依据预设排序选择进场候选，优先重拍或检查腕部视角，以关节转动量优选合格投放方案，以跟踪余量优选驶离路线。两种策略可以在相同输入下选择不同的局部路线及腕部计划。

![任务工具调用和本地验收闭环](figures/02-task-harness.png)

*图 2　任务级工具调用闭环。宿主将图像和合格候选交给模型，验证调用后由本地执行，下一步使用动作回执与独立观测。固定规则替换同一决策位置。*

## 4 实验与结果

### 4.1 五工况实体 HIL 验收

2026 年 11 月 17–18 日的交付记录包含三类控制器共 30 条正常工况判据，引用表 1 的五次选定运行。功能检查包括配置与固件匹配、传感器与通信推进、底盘及机具动作、导航终点和停机。定位 P95 以就绪后的位姿按仿真时标配对，计算估计位置与仿真真值的 XY 欧氏距离。路径距离 P95 计算真值位置到当时最新发布折线的最近距离。终点误差为终点窗口的真值位置与目标点距离。两项 P95 用于描述记录的定位和路径表现，位置容差来自对应工况终点判据。

**表 1　五工况选定运行的导航测量与终点验收（m）**

| 工况 | 运行编号 | 定位 P95 | 路径距离 P95 | 终点误差 | 位置容差 |
| --- | --- | ---: | ---: | ---: | ---: |
| Car0 苹果采摘 | 20261117T160700_521fdf7a | 0.028 | 0.244 | 0.191 | 0.263 |
| Car3 风送喷雾 | 20261117T134959_0498bea9 | 0.043 | 0.270 | 0.396 | 0.419 |
| Car3 碎枝 | 20261117T133333_b21a1f70 | 0.027 | 0.296 | 0.385 | 0.419 |
| Car4 动力换挡圆盘耙 | 20261117T144458_3fcd9f2b | 0.136 | 0.210 | 0.939 | 1.093 |
| Car4 CVT 圆盘耙 | 20261117T145122_a4564126 | 0.166 | 0.165 | 1.011 | 1.093 |

五次运行均满足各自终点位置容差，交付汇总中全部 30 条检查通过。表 1 的分母为五次运行。Car0 使用平台原有作业程序，独立记录确认两颗不同的仿真苹果留在果盒。PC 桥累计收到 25,720 帧底盘命令，其中 18,765 帧为非零，发出 68,697 帧反馈，设备记录的错误与重建次数均为零。图像核对要求压缩格式为 PNG，重叠时间开区间内原图和解码帧的记录完全配对且至少匹配 3 帧。配对字段包括仿真时标、坐标帧、分辨率与 RGB 字节的 SHA-256，同一时标的重复记录保留计数。该轮两端各记录 74 帧，区间内 72 对完全匹配，单侧未配对数均为零。动力换挡圆盘耙的历史记录显示作业段由 0 增长至最多 302 段，机具抬升时历史累计保留 68.501 s 仿真时间，期间未出现错误新增。

### 4.2 软件在环恢复案例与配对

SIL 测试在 Gazebo 执行底盘、机械臂与果实交互。三组输入可比的条件为 340 工位常规、340 工位首帧深度失效和 709 工位扩展前向驶离候选，每条件各运行一轮在线策略和一轮固定规则策略。两种策略均通过三组验收。选定配对以外的开发记录包括启动冲突、跳过、执行失败和成功，输入与软件状态存在变化，详见证据索引。

340 工位在腕部初次观测时将深度置为无效。DeepSeek 调用原位重拍后，有效深度由 0/307,200 增至 286,125/307,200（93.14%），原帧和重拍帧的 Gazebo 时标相差 3.291 s。之后重新获得果梗位置并完成同果验收，固定规则在配对轮中也通过重拍恢复。该情形考察一次明确注入的深度缺失。

![340 工位实际归档的 RGB 和深度](figures/03-sil-340-depth.png)

*图 3　340 工位 SIL 的仿真相机记录。上排为故障注入时的首帧 RGB 与失效深度，下排为原位重拍后的 RGB 与深度。*

709 工位的先期倒车轮次在已完成入筐和收臂后，行进至约 0.222 m 时因航向偏差达到 −0.2109 rad 触发保护。后续轮次重筛停车和驶离候选，进场后全景初始无候选。DeepSeek 调用主动腕部搜索得到 1 个候选，完成采摘并以前向路线驶离。完成轮的沿弧进度约 0.979 m，规划弧长 1.0 m，满足终点捕获并验证同果留筐。这两轮的停车和路线参数不同，时序可用于解释保护触发及后续恢复过程。

![709 工位的主动腕部观测](figures/04-sil-709-scout.png)

*图 4　709 工位 SIL 的相机记录。前向全景初始无候选，主动腕部观测得到目标，近距离复观测可见果梗。*

![709 工位的驶离保护与后续完成记录](figures/05-sil-709-egress.png)

*图 5　709 工位 SIL 两个开发轮次的驶离跟踪。横坐标为各自参考弧线上的进度，虚线表示相应跟踪界限。*

### 4.3 采摘联合 HIL

联合试验使用 Ubuntu 22.04.5 LTS 仿真 PC（i7-12700KF、RTX 3070 Ti 8 GiB、系统可见内存约 62 GiB），RDK X5 V1.0（Ubuntu 22.04.5 LTS、内核 6.1.83）、HPM6750 和两端 ZQWL-CANFD CDC 适配器。运行环境为 ROS 2 Humble 与 Gazebo Classic 11.10.2。PC 工位控制器经以太网向 X5 原生阿克曼底盘节点发送命令，后者经实体 CAN 和 HPM6750 到达 PC 端执行桥。执行桥是 Gazebo 底盘执行接口的唯一发布端。PC 将仿真反馈编码为三路 CAN 报文，经实体链路返回 X5。工位跟踪依据 Gazebo 里程计，腕部、夹爪与果筐继续在 Gazebo 中运行。模型请求从 PC 发出。

11 月 30 日在同一软件状态下完成两个工位的配对运行。340 配对均注入首次深度失效且采用倒车驶离。709 配对共享既定工位输入和路线历史，均以前进驶离。冻结条件包括场景参考、任务文字、初始深度故障标志和可用的历史路线拒绝记录。独立审计要求两段运动均有获权的非零物理底盘命令、三路反馈以及 X5 端新鲜反馈，仿真底盘每段起终点直线距离至少 0.5 m，并且树干接触为零。夹持、脱梗、松爪及驶离后果筐位置须指向同一果实。初始两次联调未完成任务，分别对应 ROS 2 就绪通信及 PC 桥启动问题、底盘转动未停稳时提前判定超出停车容差。修复后执行表 2 的四轮。

**表 2　340 和 709 工位的联合 HIL 配对轮次**

| 工位与策略 | 运行编号 | 进场／驶离非零命令帧 | CAN 记录总帧数 | 进场至终验仿真时间（s） | 在线决策数／累计墙钟（s） |
| --- | --- | ---: | ---: | ---: | ---: |
| 340 DeepSeek | 20261130T120059_f73ebf1d | 287／760 | 11,991 | 156.3 | 10／19.515 |
| 340 固定规则 | 20261130T120436_32855ebf | 287／771 | 10,941 | 144.6 | 0／0 |
| 709 DeepSeek | 20261130T120935_ed9e55a4 | 285／276 | 11,376 | 145.2 | 9／28.716 |
| 709 固定规则 | 20261130T121304_c4f11e7f | 289／276 | 9,042 | 119.1 | 0／0 |

四轮均通过同轮验收，共记录 43,350 帧。340 两种策略均在首帧失效后调用原位重拍。709 在线轮选择进场候选 2，调用主动腕部搜索后选择腕部计划 166。固定规则轮选用进场候选 1，并选择腕部计划 165。工具日志记录了在线决策实际进入执行链及其与规则轮的不同选择。以 340 在线轮为例，PC 接收 0x181 命令 3,237 帧，平均 20.00 Hz。PC 发送 0x101、0x102 和 0x103 各 2,918 帧，各约 18.03 Hz。帧率按 PC 同一主机的单调墙钟计算，同 CAN ID 的平均帧率为 (N−1)/(tₙ−t₁)，反映本机接收或发送记录的节奏。表 2 的任务时长与帧率使用不同时间基准。累计决策墙钟来自在线工具决策的记录。340 与 709 的在线轮在代表性配对中分别多用 11.7 s 和 26.1 s 仿真时间，差值合并了策略选择、任务动作和等待因素。

![340 工位联合硬件在环试验中的轨迹](figures/06-joint-hil-340.png)

*图 6　340 工位联合 HIL 在线轮的实录轨迹。左图为两段 Gazebo 里程计轨迹，右图为各段参考弧线的航向跟踪误差。*

## 5 讨论

历史五工况验证了给定配置和工况下的实体控制器接口、作业响应和独立验收。联合试验进一步表明，同一运行编号可以关联在线工具决策、实体 CAN 运动和模拟接触事件。HIL 实验中的样本单位为一次完整运行。帧及位姿样本可以描述单轮闭环时序，30 条交付判据则共同覆盖五次运行的不同观测维度。由于台架时序使用 PC 单机时钟，跨设备端到端通信时延尚未测量。

340 的重拍和 709 的主动搜索说明任务层可根据观测变化选用已验证的恢复动作。规则基线共享这些恢复能力。每个配对条件只有一轮在线和一轮规则试验，且工位及恢复案例来自研发过程。现有证据适合分析两种策略的可行性及选择轨迹，对成功率、在线决策延迟的因果影响和未调工位泛化尚无法估计。扩大实验时需冻结模型和本地工件版本，纳入未调工位，随机化配对顺序，并记录全部失败、拒绝与跳过。

感知采用模拟红果和近竖直果梗假设，工位跟踪使用仿真里程计。联合 HIL 中进入环路的实体部分为计算节点、控制器和 CAN 硬件。实际车体滑移、定位漂移、遮挡和光照、果梗破断力、夹持损伤及真实入筐表现仍需要田间数据。在线服务只记录了调用别名，服务端权重版本未归档，对精确重复在线策略构成限制。

## 6 结论

本文实现了面向多车型农业装备的配置驱动 HIL 平台，将车型和机具配置、运行工件、固件及独立验收记录关联起来。五种正常工况的五次选定运行满足 30 条交付判据。独立采摘试验中，基于本地几何视觉与运动约束的任务层工具编排完成了深度重采、主动观测及入筐与驶离。两个工位的四轮联合 HIL 同时验证了实体底盘 CAN 闭环与仿真中的同果采摘。在线策略和固定规则在现有配对中均完成任务，后续对照的重点是跨工位适用性、相对策略收益与真实采摘表现。

## 声明与材料

同行审核使用的代码索引、证据表、联合运行审计摘要和数据边界见 [审核说明](README.md)。完整台架归档保存在本地。作者、单位、通信作者、基金、作者贡献、利益冲突及完整原始数据的共享条件由作者确认。

## 参考文献

[1] Isermann R, Schaffnit J, Sinsel S. Hardware-in-the-loop simulation for the design and testing of engine-control systems. Control Engineering Practice, 1999, 7(5), 643–653. [DOI](https://doi.org/10.1016/S0967-0661(98)00205-6)

[2] Macenski S, Foote T, Gerkey B, et al. Robot Operating System 2: Design, architecture, and uses in the wild. Science Robotics, 2022, 7(66), eabm6074. [DOI](https://doi.org/10.1126/scirobotics.abm6074)

[3] Koenig N, Howard A. Design and use paradigms for Gazebo, an open-source multi-robot simulator. IEEE/RSJ IROS, 2004, 2149–2154. [DOI](https://doi.org/10.1109/IROS.2004.1389727)

[4] Silwal A, Davidson J R, Karkee M, et al. Design, integration, and field evaluation of a robotic apple harvester. Journal of Field Robotics, 2017, 34(6), 1140–1159. [DOI](https://doi.org/10.1002/rob.21715)

[5] Ichter B, Brohan A, Chebotar Y, et al. Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. Proceedings of the 6th Conference on Robot Learning, PMLR 205, 2023, 287–318. [PMLR](https://proceedings.mlr.press/v205/ichter23a.html)

[6] Google DeepMind. Gemini Robotics ER 2 model card. [模型卡](https://deepmind.google/models/model-cards/gemini-robotics-er-2/)
