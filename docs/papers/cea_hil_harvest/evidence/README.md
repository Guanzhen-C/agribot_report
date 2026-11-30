# 实验数据与证据口径

## 正文数值与来源

| 论文位置 | 随稿材料 | 原始归档入口 |
| --- | --- | --- |
| §4.1，表 1 | [导航统计](E2_hil_navigation.csv)、[终点容差](historical_terminal_tolerances.csv) | 五轮 `terminal.json` 和独立位姿记录 |
| §4.1，CAN 与烧录 | [历史 CAN 汇总](E1_can_run_summary.csv)、[历史逐 ID 统计](E1_can_by_id.csv)、[固件指纹](HIL_firmware.csv) | 五轮板端、PC 端记录及烧录校验 |
| §4.1，PNG 核对 | [原始哈希记录的裁剪视图](car0_png_observation.json)、[审计程序](../../../deliverables/20261116_hil_retest/sensor_audit.py) | Car0 的 `sensor-audit.json` |
| §4.2，SIL 两类观测与驶离保护 | [案例观测摘要](sil_case_observations.json)、[归档目录](E5_archive_ledger.csv)、[配对表](E5_comparable_trials.csv)、[分段时长](E6_sil_timing.csv) | 340 `deepseek340`，709 `urpj9b5n` 与 `tj6Pef` |
| §4.3，表 2 与图 6 | [四轮联合 HIL](joint_HIL_trials.csv)、[分窗 CAN 帧率](native_CAN_cadence.csv)、[同轮验收摘录](joint_run_witnesses.json)、[工具轨迹](joint_tool_trace.jsonl) | 四个运行编号中的 `joint_hil_audit.json`、CAN、动作及仿真观测 |
| §4.3，两次初始联调 | [中止记录摘录](commissioning_outcomes.json) | `20261130T115705_d245e842` 与 `20261130T115853_216372b5` |
| 补充资料 | [历史路径横偏与航向描述](E2_path_geometry_summary.csv)、[709 联合 HIL 轨迹](../figures/S1-joint-hil-709.png) | 独立控制器记录与 Gazebo 里程计 |
| 归档定位 | [所引用原文件的 SHA-256](archive_fingerprints.csv) | 本地留存归档，按实验、运行编号和文件名定位 |

## 审核时的测量定义

- 历史五工况出自《农机控制器硬件在环测试报告 V1.0》，配套用例 V1.8 及需求规格说明 V2.3。电子汇总保留 `requirements_version=V2.2` 的记录字段。30 条通过判据引用表 1 的五次选定运行。
- 历史 Car0 为原有两果作业程序。PNG 核对在重叠时间的开区间内比较原图与解码帧的多重集合，字段为时标、坐标帧、宽、高、RGB 的 SHA-256。完全配对、匹配数至少 3 且记录压缩格式含 PNG，才满足图像子条件。两端各 74 帧为采集数，72 为评估区间内实际匹配数。
- 位置容差来自各运行终点验收。路径距离 P95 按仿真时标使用最新发布折线。补充路径几何另取估计地速 ≥0.03 m/s 的样本，使用最近非零线段的有向切线和 t±0.2 s 的位移推断行进方向。其横偏与航向是折线几何描述。
- SIL 配对每条件各执行一次。可定位的研发归档覆盖多种输入和软件状态。`E5_archive_ledger.csv` 保留不同开发轮次的结果和分母。
- 联合 HIL 帧率按 PC 单调时钟分 CAN ID 及方向统计。`rx` 为 PC 收到物理命令，`tx` 为 PC 成功向适配器提交反馈。进出窗口统计获权且编码速度非零的 `0x181` 命令，整轮统计含停车和采摘阶段。任务时长使用 Gazebo 时钟，模型决策累计时长使用 PC 墙钟。
- 联合轮次匹配实体烧录及校验、隔离工作区指纹、两段实际仿真运动、两段的物理 CAN 与 X5 端新鲜反馈、同果双指夹持、脱梗、松爪、驶离和留筐。四轮重复出现的 Gazebo 对象名仅在各轮内部用于关联。
- 附件中的数据表、图和摘录来自归档。完整逐帧 CAN、相机深度、执行日志和场景资产保存在本地。
