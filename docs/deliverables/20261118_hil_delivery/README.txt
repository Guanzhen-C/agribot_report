农机控制器硬件在环交付文档

三份Word：需求规格说明V2.3、测试用例V1.8、测试报告V1.0。
三类各10项，编号YL-FU-001至030；用例保持现有十行机构表单结构。
需规逐项给出输入、处理、输出、界面观察与验收要求；用例逐项给出
真实按钮、具体配置启动、专项观察、正常停止及五步记录查找操作。
测试报告逐条列出全部103个适用工况级实测结果、判据比较及证据来源。
三份文件均含相同的需规条款、用例编号和报告条款对应表。
只使用2026-11-17至18最终选定的五工况封存记录，不启动硬件。
生成器逐份核对原始封存、30项判定、截图及表单网格；不改变测试阈值。
不生成PDF。export_word.py用独立LibreOffice更新Word域并输出内部逐页PNG。

测试人员按测试用例第2章在软件界面完成五工况，第3章逐项核对。
到终点等“观察已完成，请停止仿真”，正常停止后从“测试记录”打开本轮记录。
正式报告引用的五次已完成运行与后续软件复测的记录应分别查阅。
下一次要求从头测试时，从“从头复测.txt”开始。该流程采用新的独立批次，
五工况重新启动并生成新的证据；上次的通过结论不会带入。

构建使用python-docx；Office导出使用系统Python的UNO及LibreOffice。
build_documents.py参数：--summary --records --images --output。
export_word.py参数：--work --output --review；work/generated保存三份源Word。
check_documents.py参数：--output --review --index。
导出进程需设置LD_LIBRARY_PATH=/usr/lib/libreoffice/program:/usr/lib/x86_64-linux-gnu。

files/存放三份正式Word；case_form.docx是清除旧内容的机构表单模板，
不是一份测试用例。30条实测汇总.json为本次报告所用的原始汇总，
evidence_index.json列出用例、报告节号、运行编号、证据路径及原图校验值。
本机与惠普测试机桌面同名交付文件夹中的“实测证据”含五工况原始文件
及报告所用截图。报告中的证据文件路径相对于“实测证据/runs/运行编号”。
