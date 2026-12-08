# MOTIVES-LAB GECR数据适配说明

## 目录

- [来源及论文证据](#来源及论文证据)
- [原始数据内容](#原始数据内容)
- [清洗和七维构造](#清洗和七维构造)
- [五字段计划与二维RLS](#五字段计划与二维rls)
- [优势和限制](#优势和限制)
- [复现和数据审计](#复现和数据审计)

## 来源及论文证据

- 作者仓库：[MOTIVES-LAB/generalized-energy-consumption-evaluation-for-ev](https://github.com/MOTIVES-LAB/generalized-energy-consumption-evaluation-for-ev)。本地固定提交`557a4de432c057b4d7d97a2800e4a48d414e132c`。
- 数据论文：Yuan, X. et al. “Data-driven evaluation of electric vehicle energy consumption for generalizing standard testing to real-world driving.” *Patterns* 5(4), 100950 (2024)。[DOI](https://doi.org/10.1016/j.patter.2024.100950)，[开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11026974/)。作者仓库说明106条道路行程用于该研究的GECR验证。
- [2025年勘误](https://doi.org/10.1016/j.patter.2025.101173)：代码阈值15m/s与论文文字15km/h存在不一致，引用实验时应同时核查更正。
- 已有材料可直接确认使用原始数据的独立研究为上述2024年论文；勘误属于同一研究。没有全文证据时，不把仅引用原论文的文章列为数据使用论文。本轮为代码重构，未开展新的完整引用链检索。
- Source保留作者README、MIT LICENSE及MATLAB脚本。源码许可证不应未经核实扩大解释为所有数据的再分发许可；论文开放全文为CC BY-NC-ND条款，引用与再分发须区分。

## 原始数据内容

Source位于`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/Source/`。道路数据106个Excel、实验室46个Excel。本轮只将道路行程用于模型；实验室循环全量审计但不参与训练、选参、校准或测试。

`Continuous20Hz`包含`PhaseTime`、实测/计划速度、REESS电压/电流、环境温度、海拔、GPS、档位和累计放电/回充字段。速度单位依据作者MATLAB为km/h。道路计划速度和第二电池通道无有效变化；实验室计划速度和第二通道可能有效，不能套用道路单通道标签直接混训。行数、缺失、重复、采样网格、能量和峰值变化以[本轮原始专项](./out/data/raw_data_readme.md)为准。

## 清洗和七维构造

1. 逐文件读取道路数据，关键字段转数值；剔除关键非有限点，`PhaseTime`排序去重。代码提供清洗规则不意味着实际存在并删除重复点，数量由质量表给出。
2. 在20Hz计算`power_w = -REESSVoltage * REESSCurrent`；放电为正、回馈为负，道路第二通道恒零。累计计数器表头无单位，不直接作为Wh标签。
3. 1秒桶均值，桶标记从0开始的起点；`energy_wh = power_w / 3600`。末桶不足20点仍按1秒近似，积分偏差另行审计。不能先平均电压电流再相乘。
4. 实测速度后向差分产生加速度；海拔后向差分除以本秒速度积分距离产生坡度。首点差分置0，距离不大于0.5m时坡度置0，截断±30%。高程量化造成坡度噪声，派生量不是独立传感器真值。
5. 三个原信号各取当前和过去最多5点计算SMA，拼接速度小于1km/h的停车标志，得到七维。每trip重置，不居中、不未来回填。本秒统计量用于估计本秒功率，是条件估计。
6. 完整trip分为train/val/calibration/test。标准化只拟合train；val选参和早停；calibration只校准；test留出。窗口不跨trip，当前秒标签对应当前特征，不能误述为提前一秒预测。

加工数据位于`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/5.0/processed/`。`data_summary_5.0.json`追踪行程序号、样本量、特征契约及读取异常，权重记录相同七维顺序和SMA窗口。

## 五字段计划与二维RLS

调度器每秒提供`time_s`、`task_duration_s`、`planned_speed_kmh`、`planned_acceleration_kmhps`、`planned_grade_percent`，另附`task_id`。三个计划运动字段映射到七维构造器，SMA与停车标志内部生成；时间和时长不直接进入TCN。`payload_kg`可选且只审计。

GECR训练来自实测运动，未来计划运动进入同一模型属于代理部署。计划执行偏差和区间覆盖需真实计划/执行配对数据验证，不能用道路实测回放证明。原始道路`DAScheduleSpeed`恒零，不是有效调度计划。

RLS使用`[1, TCN预测5秒净能量Wh]`二维回归，实测窗口能量是标签。获得历史反馈后修正后续窗口及整段终值。剩余TCN基线在本轮来自完整未来实测轨迹，是给定轨迹的在线反馈回放；部署需由调度计划提供剩余轨迹。

## 优势和限制

| 方面 | 可支持的验证 | 证据边界 |
| --- | --- | --- |
| 标签 | 高频电压电流重建正负功率，验证秒/窗口/整程积分 | 非独立功率计真值，受符号、对齐及末桶近似影响 |
| 动态信号 | 速度、加速度、坡度及SMA测试时间尺度 | SMA不提供新物理信息，派生坡度受高程噪声影响 |
| 样本 | 完整trip留出、多行程统计及校准 | 独立trip远少于秒数，同区域路线可能重叠 |
| RLS | 先预测后更新，检验能量反馈及终值收敛 | 需要真实反馈，不能当作无反馈预测性能 |
| 区间 | 独立校准，逐秒和整段分开 | 秒内相关，少量trip限制分位数精度；域外无覆盖保证 |
| 调度 | 五字段接口输出功率/能量曲线 | 无真实计划、救援UGV或越野数据，须另验迁移 |
| 载荷和充电 | 任务元信息与牵引账本分离 | 不支持载荷效应、UAV充电及附件功率的训练预测 |

## 复现和数据审计

仓库根目录运行：

```powershell
python 5.0/main.py all --force-prepare
python 5.0/main.py analyze-raw
python 5.0/main.py report
```

来源已经本地保存，无须重复下载。新环境可恢复固定提交到Source并检查`config.py`路径。`out/data/`包含SHA-256清单、道路/实验室字段统计、采样统计、加工能量对照、划分表和13张图；模型及四类区间的本轮结果见[outreadme](./out/outreadme.md)。本轮不改Source，不用测试分布反向调参。