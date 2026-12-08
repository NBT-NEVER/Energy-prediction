# 实验5.0：七维运动与因果SMA双层能耗估计

## 目录

- [任务和适用范围](#任务和适用范围)
- [输入输出契约](#输入输出契约)
- [数据与划分](#数据与划分)
- [模型与区间](#模型与区间)
- [代码和存储](#代码和存储)
- [环境和运行](#环境和运行)
- [文档和版本管理](#文档和版本管理)

## 任务和适用范围

5.0使用MOTIVES-LAB GECR道路BEV数据，验证“TCN估计逐秒功率、积分得到能耗，RLS每5秒接收实测能量并修正后续窗口”的双层框架。正式TCN固定七维：三个运动原值、三个因果SMA及停车标志。调度器每秒提供五个计划字段，接口内部将三个运动字段扩展为七维。

训练和测试使用已记录的实测运动，估计同一个已结束秒桶的功率；`predict-task`将计划运动作为实测运动模型的代理输入。GECR没有计划/执行配对轨迹，因此计划入口只验证契约连通，不证明出发前预测精度。RLS对剩余行程的回放使用完整记录的运动轨迹，结果应解释为给定轨迹的反馈估计。

GECR来自道路纯电汽车，没有载荷标签、救援UGV样本或给UAV充电的监督数据。本模型不支持载荷效应，充电支出、充电损失、等待附件能耗应由调度器单独记账。

## 输入输出契约

### 每秒五个计划字段

CSV还需一个`task_id`标识，它不计入五维数值向量。`payload_kg`可省略，提供时仅审计，不进入TCN或RLS。

| 字段 | 单位 | 用途 |
| --- | --- | --- |
| `time_s` | s | 从0开始，严格1秒网格 |
| `task_duration_s` | s | 全任务恒定，等于最后时刻加1秒 |
| `planned_speed_kmh` | km/h | 映射到速度输入，必须非负 |
| `planned_acceleration_kmhps` | (km/h)/s | 映射到加速度输入，调用方应与速度差分一致 |
| `planned_grade_percent` | % | 映射到坡度输入，范围±30%，不能用角度代替 |

五个字段必须完整提供，不再接受旧十维兼容字段或隐式补平路。一次只预测一个完整任务；禁止混入实测功率、电压、电流等监督信息。时间和时长用于网格校验、积分及输出，不直接进入网络。

### TCN固定七维

| 顺序 | 字段 | 构造 |
| --- | --- | --- |
| 1 | `speed_kmh` | 1Hz实测速度 |
| 2 | `acceleration_kmhps` | 实测速度后向差分，首点0 |
| 3 | `grade_percent` | 海拔后向差分/本秒速度积分距离×100；距离不大于0.5m时置0；截断±30% |
| 4 | `speed_sma_kmh` | 当前及过去最多5个速度的均值 |
| 5 | `acceleration_sma_kmhps` | 当前及过去最多5个加速度的均值 |
| 6 | `grade_sma_percent` | 当前及过去最多5个坡度的均值 |
| 7 | `stop_flag` | 速度小于1km/h为1，否则0 |

“叠加”在代码中是特征拼接：三维原值+三维SMA+一维停车，共七维；不同物理单位不相加。SMA不居中、不使用未来值、每条行程重置；不足5点只平均已有值。加速度和坡度是派生量，不是独立传感器真值。七维仍来自三种信号，平滑项和停车标志提供时间尺度与状态表示。

### RLS二维回归和一个标签

回归向量为`[1, TCN窗口预测能量Wh]`，参数对应窗口偏置和比例系数；实测5秒净能量Wh是监督标签，不能当第三维回归输入。顺序为先预测窗口、窗口结束获取实测能量、更新参数、重算剩余窗口。最后不足5秒的窗口在任务结束时反馈。

输出含逐秒功率W、该秒净能量Wh、累计净能量Wh及预测区间；回馈功率为负，累计净能量允许局部下降。RLS整段终值为已观测真实能量加剩余预测。

## 数据与划分

来源、论文证据及字段说明见[GECR_DATA_GUIDE.md](./GECR_DATA_GUIDE.md)。道路Excel使用`Continuous20Hz`：按`PhaseTime`排序去重、过滤关键非有限值，在20Hz计算负电压电流乘积，再按秒取均值；不能用平均电压乘平均电流代替平均功率。1Hz桶标记为起点，按1秒积分；末桶不足20点的近似误差在[原始专项](./out/data/raw_data_readme.md)中核验。

完整trip分为train、val、calibration、test，固定种子且trip不跨集合。标准化只拟合train；val负责消融、超参和早停；calibration仅校准区间；test冻结后评估，不按测试残差删数据或选参。同一区域路线可能重叠，trip留出不等于跨路线、车辆或驾驶员泛化。

原始：`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/Source/`。

加工：`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/5.0/processed/`，含全量、四个拆分CSV及数据摘要。缓存带`observed_motion_sma7_v3`契约，不能复用旧三维/十维数据或模型。

## 模型与区间

TCN有三个双卷积因果残差块，膨胀率1/2/4、ReLU、dropout和末端线性回归。候选通道32/48/64、窗口10/30/60秒；核长3的卷积感受野29点，加5秒SMA最多覆盖33个原始秒，仍受窗口截断。60秒窗口不等于网络利用60秒历史。

训练、验证、推理批次均为2048，覆盖全部训练秒；AdamW、梯度裁剪、早停、17/42/2026三种子集成。标准化功率SmoothL1反向传播；综合选参分数为0.2×功率WAPE+5秒能耗WAPE+0.5×整程能耗WAPE，能耗项用于候选排序。三/四/七维消融只诊断，正式输入固定七维。完整推导、选定配置和实测指标见[outreadme](./out/outreadme.md)。

| 区间 | 名义覆盖 | 含义 |
| --- | --- | --- |
| TCN每秒能耗 | 90% | 逐秒功率按预测幅值分档校准，再乘1/3600转Wh |
| TCN全段能耗 | 90% | 独立校准trip最终能量误差，每trip一个区间 |
| RLS每秒等效能耗 | 90% | 历史窗口反馈后的等效逐秒预测残差；窗口反馈不能独立识别每秒误差 |
| RLS全段终值 | 95% | 已观测真值+剩余预测；结合剩余误差和参数不确定性，以独立trip回放校准 |

累计能耗另按相同归一化进度的累计残差校准，不能累加逐秒区间端点。这些是预测区间，不是种子差异；逐秒/逐进度覆盖不是整条曲线同时覆盖。RLS反馈后区间可能暂时扩大，不强制单调收窄；全部反馈后区间为零，该确定性终点不计在线覆盖率。

## 代码和存储

| 文件/目录 | 职责 |
| --- | --- |
| [config.py](./config.py) | 路径、契约、搜索和模型配置 |
| [main.py](./main.py) | 分阶段和全流程入口 |
| [motion_features.py](./motion_features.py) | 训练与计划代理共用七维因果构造 |
| [vehicle_pipeline.py](./vehicle_pipeline.py) | 清洗、拆分、搜索、训练、RLS回放、区间及绘图 |
| [task_api.py](./task_api.py) | 五字段计划校验和曲线推理 |
| [raw_data_analysis.py](./raw_data_analysis.py) | 道路/实验室全量Excel审计和图表 |
| [result_report.py](./result_report.py) | 从当前指标重建全图表报告 |
| [terminal_logger.py](./terminal_logger.py) | UTF-8终端、阶段和异常日志 |
| [tests/test_vehicle_pipeline.py](./tests/test_vehicle_pipeline.py) | 因果性、契约、窗口、积分及区间测试 |
| `model/` | 三种子权重及训练标准化器 |
| `out/model/` | 数据统计、消融搜索、训练、指标及校准参数 |
| `out/predictions/` | 测试/校准逐秒预测 |
| `out/rls/` | 搜索、逐窗口预测、终值回放、图和GIF |
| `out/routes/` | 多路线图和统计 |
| `out/figures/{training,prediction,results}/` | 模型图、四类区间、SMA、划分展示 |
| `out/data/` | 原始图表、统计及专项说明 |
| `out/tasks/` | 任务样例输出 |
| `out/logs/` | 详细终端日志、事件及正式epoch JSONL |

## 环境和运行

使用已有Python环境及[requirements.txt](./requirements.txt)。默认CUDA，不可用时回退CPU，不自动安装依赖。仓库根目录执行：

```powershell
$env:PYTHONIOENCODING='utf-8'
python 5.0/main.py all --force-prepare
python 5.0/main.py analyze-raw
python 5.0/main.py predict-task --task-input 5.0/examples/scheduled_task_template.csv
python 5.0/main.py report
Set-Location 5.0
python -m unittest discover -s tests -v
```

`all`依次准备、搜索、训练、评估、报告；原始审计需另运行`analyze-raw`。可单独运行`prepare --force-prepare`、`search`、`train`、`predict`、`evaluate`。`train`内部生成测试和校准预测；`evaluate`重建指标、图和报告；`report`只刷新报告。两行任务模板只验证接口，不评估计划域精度。单项日志追加，仅`all`清空终端日志后重记；结构化事件持续追加。

## 文档和版本管理

本README维护稳定接口和运行说明；[improve.md](./improve.md)追加工程历史；[out/outreadme.md](./out/outreadme.md)随产物更新算法、真实指标和逐图分析；[GECR_DATA_GUIDE.md](./GECR_DATA_GUIDE.md)维护来源与适配说明。

5.0整个目录由根`.gitignore`忽略，已从Git索引移除，本地保留。当前未为此提交、推送或改写历史。旧模型、输出和加工目录已隔离到系统临时归档，本轮从Source重建，不读取旧权重和旧缓存。