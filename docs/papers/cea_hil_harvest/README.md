# 论文审核入口

《农业机器人配置驱动的硬件在环验证平台与受约束移动采摘方法》中文审核稿，含英文标题、摘要和关键词。数据截至 2026 年 11 月 30 日。

- [Markdown 正文](manuscript.md)
- [可编辑 Word](manuscript.docx)
- [PDF 阅读稿](manuscript.pdf)
- [图件目录](figures/)
- [实验数据与证据口径](evidence/README.md)

## 实现索引

仓库基线为 `f76848de89222281377e3498841bb67ff344dc92`。同一仓库中的旧稿和旧改写上下文描述较早阶段。当前试验状态以本目录正文和证据为准。

| 核查项 | 文件 |
| --- | --- |
| 车型和传感器配置校验、模型生成 | [配置工具](../../../ros2_ws/src/agribot_vehicle_config_tools/) |
| 桌面实体 HIL 工况选择 | [Unity 入口](../../../unity/Assets/Scripts/LastPanel.Hil.cs)、[工况目录](../../../unity/Assets/AgribotConfig/Resources/hil_profiles.json) |
| 常规 HIL 授权与归档 | [常规 HIL 工作流](../../../tools/hil/workflow.py)、[HIL 集成说明](../../18_hil_integration.md) |
| PNG 像素完全一致及匹配数下限 | [传感器独立审计的 `compare_images` 与验收逻辑](../../deliverables/20261116_hil_retest/sensor_audit.py) |
| 工具声明、结构验证、规则对照 | [采摘决策器](../../../experiments/apple_grasp/harvest_agent.py) |
| 车载全景候选与腕部搜索 | [全景视觉](../../../experiments/apple_grasp/panorama_harvest.py)、[腕部主动搜索](../../../experiments/apple_grasp/mission_scout.py) |
| RGB-D 反投影、球拟合和果梗估计 | [视觉实现](../../../experiments/orbot_baseline/vision.py) |
| 试验入口、场景与运行参数 | [采摘 ROS 2 实验说明](../../../experiments/apple_grasp/README.md) |

联合试验的本地增量包括 `tools/hil/orchard_mission.py`、`experiments/apple_grasp/native_hil.py`、`experiments/apple_grasp/audit_native_hil.py`，以及 PC CAN 桥和工位控制器改动。本次上传覆盖论文和审核材料。联合 HIL 的本地增量、完整运行采集与未公开场景资产仍在本地，[摘要](evidence/joint_run_witnesses.json)与[逐轮摘要证据指纹](evidence/archive_fingerprints.csv)已随稿提供。

## 可直接发给网页版 GPT 的审核指令

> 请按 Computers and Electronics in Agriculture 研究论文的标准审核本仓库 `docs/papers/cea_hil_harvest/`。先读 `manuscript.md` 和 `evidence/README.md`，再按证据索引逐项核对方法及数据。优先检查系统贡献与既有组件的关系、对照设计、成功判据、时间基准、论文结论的证据范围和图表数据。请逐条给出严重程度、稿件位置、证据文件及建议改写。历史五工况验收、采摘 SIL 和联合 HIL 的实体与仿真边界各有定义。对于现有仓库材料无法核实的内容，请列出具体缺失文件或实验条件。
