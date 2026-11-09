# 无人机任务前功率与能耗预测实验 4.1：四机型独立模型

## 目录

- [项目定位](#项目定位)
- [四机数据集](#四机数据集)
- [模型输入与结构](#模型输入与结构)
- [RLS在线区间](#rls在线区间)
- [运行方法](#运行方法)
- [目录职责](#目录职责)
- [结果与限制](#结果与限制)
- [上一版对照与清理](#上一版对照与清理)
- [文档分工](#文档分工)

## 项目定位

4.1把 `dji_matrice_100_data` 与 `AMOVFLY-Dataset` 合并保存，使用 `uav_type` 区分四架无人机，训练入口按机型筛选为四个独立模型。编号固定为：无人机1=DJI Matrice 100，无人机2=AMOVFLY-Y，无人机3=AMOVFLY-R，无人机4=AMOVFLY-G。机型编码只用于筛选、模型路由和结果追踪，绝不进入TCN输入张量。

每个机型使用相同的4.1 TCN结构和训练预算，分别输出任务前TCN结果和完整反馈窗后的在线RLS结果。在线阶段每收到一个完整1 s窗口的实测能耗，更新RLS及残差统计，重新计算整段未执行任务的终值能耗区间。

## 四机数据集

默认数据目录为 `D:/Python-files/Energy-prediction/data/dji_matrice_100_data/4.1-four-uav/processed/`。原始源为DJI的 `Source/Data_Collected_with_Package_etc/raw/12683453.zip::flights.csv` 和AMOVFLY的 `sourse/{scene}/{scene}/*.csv`。prepare直接读取原始源，不依赖其他实验的加工表或权重。

| 文件 | 内容 |
| --- | --- |
| `all_4.1.csv` | 四架无人机的完整合并表，保留uav_type和源文件追踪 |
| `train_4.1.csv`、`val_4.1.csv`、`test_4.1.csv` | 每张表均包含四种机型，按完整flight和同时飞行组隔离 |
| `feature_metadata_4.1.json` | 14维模型字段、机型映射与输入边界 |
| `dataset_summary_4.1.json` | 逐机型分区规模、拒收原因、SHA-256和一致性检查 |
| `amovfly_source_audit.csv` | 接受文件的样本清洗、源指纹和能量守恒记录 |

当前加工表含944,079行、452个完整flight，其中DJI 200个、AMOVFLY 252个。AMOVFLY的277个源文件中252个通过有效样本和长断点检查。所有完整flight及同时飞行关联组不跨分区。AMOVFLY最后不足0.2 s的区间能量保留，并换算为0.2 s等效功率；任务轴最长延长不足0.2 s，不改变总能量。最大任务能量守恒相对误差约为3.76×10⁻¹⁴%。

DJI沿用原4.1的完整flight条件留出；AMOVFLY按完整flight与同时飞行组做70%/15%/15%拆分。验证组固定区分selection/calibration，前者选择权重与RLS参数，后者校准区间。测试数据不参与选择或校准。

## 模型输入与结构

| 输入 | 字段 | 单位 |
| --- | --- | --- |
| 基础9维 | time_s、task_duration_s、position_x_m、position_y_m、position_z_m、wind_speed、wind_angle、payload_g、planned | s、s、m、m、m、m/s、rad、g、0/1/2 |
| SMA 5维 | position_x_m_sma、position_y_m_sma、position_z_m_sma、wind_speed_sma、wind_angle_sma | 对应基础字段单位 |
| 路由字段 | uav_type，仅选择对应模型，不进入模型 | 1/2/3/4 |

planned=0/1/2分别表示停机、仅电机运行、飞行。SMA在同一flight内使用当前与历史记录计算，风角采用正余弦圆均值；不会跨flight计算。flight、route、group_id、实测功率和能量不进入网络。

四模型均使用PlanningTCN：两个残差块，通道(32,32)，每块两次核3因果卷积、GroupNorm、SiLU、Dropout(0.05)，残差相加后ReLU；膨胀率1/2，最后时刻接32→32→1预测头。输入从原15维改为14维，其余结构保持一致。每机独立搜索8个TCN时间窗（0.6/1/2/3/4/5/8/10 s）×4个SMA窗口（1/2/5/10 s），32组各20轮，再使用本机最优组合正式训练80轮。AdamW学习率3e-4、权衰减1e-4、batch2048，标准化功率SmoothL1，梯度范数裁剪2，保存selection损失最低权重。四模型的权重、scaler、RLS状态和校准倍率独立。

选窗分数为1 s能耗WAPE + 0.2×功率WAPE + 0.5×完整flight能耗WAPE，只使用selection数据。每个候选训练20轮后，以其最低selection SmoothL1权重计算分数；最优组合重新初始化正式训练80轮。任务接口自动读取该模型scaler内选定的SMA步数。

监督能量为：

$$E_i=P_i\frac{\Delta t}{3600}$$

其中：

$E_i$：第$i$个区间能量，Wh。

$P_i$：该区间监督功率，W。

$\Delta t$：固定0.2 s离散步长。

## RLS在线区间

点预测以完整1 s窗口估计偏置与缩放。实测能量到达后，使用更新前预测计算创新残差；同时更新残差均值、指数移动方差和相邻残差协方差。任务区间合成RLS参数方差、独立窗口残差方差、正相关残差项和持续同向偏差项，再加已耗实测能量，得到整任务最终总能耗上下界。

突变偏差会立即扩大区间，稳定低残差及剩余任务缩短可使区间逐渐收缩。尾窗只计量不更新RLS，任务完成后区间收敛为实测总能量。完整公式、变量、更新顺序与量纲见[在线区间原理](./online_interval_method.md)。名义95%为经验预测区间，不是均值参数的置信区间；少量校准flight及分布变化不支持严格覆盖保证。

## 运行方法

依赖见[requirements.txt](./requirements.txt)。当前训练与推理要求CUDA，不自动安装依赖。在仓库根目录运行：

```powershell
# 完整四机流程：每机32组×20轮搜索，再80轮正式训练和完整评估展示
python 4.1/main.py all --device cuda --force-prepare

# 分阶段运行，默认处理四架无人机
python 4.1/main.py prepare --force-prepare
python 4.1/main.py tune-tcn --device cuda
python 4.1/main.py train --device cuda
python 4.1/main.py tune-rls --device cuda
python 4.1/main.py evaluate --device cuda
python 4.1/main.py visualize --device cuda
python 4.1/main.py report

# 只重跑无人机2
python 4.1/main.py all --uav 2 --device cuda

# 独立准备入口、接口演示与测试
python 4.1/prepare_data.py --force
python 4.1/main.py task-demo --uav 2 --device cuda
python 4.1/main.py online-demo --uav 2 --device cuda
python -m unittest discover -s 4.1/tests -v
```

任务接口保留task_id及基础10列，其中uav_type只用于匹配模型。数据表给出机型编码，模型张量排除该列：

```python
from config import build_uav_config
from task_api import predict_task_before, OnlineTaskSession

cfg = build_uav_config(2)
prediction, summary = predict_task_before(task_dataframe, cfg)
session = OnlineTaskSession(task_dataframe, cfg)
remaining, online = session.update(0, actual_energy_wh=measured_window_energy)
# 继续逐完整窗口update；末尾不足1 s时调用finish_tail(tail_energy_wh)。
```

## 目录职责

| 文件 | 职责 |
| --- | --- |
| [config.py](./config.py) | 两类源、合并数据、四机模型与输出路径；build_uav_config生成单机配置 |
| [multi_uav.py](./multi_uav.py) | 合并数据、机型筛选调度、RLS回放与独立校准、四机图表和报告 |
| [data_utils.py](./data_utils.py) | 4.1基础字段、DJI原始处理和因果SMA；14维模型输入排除uav_type |
| [model.py](./model.py) | PlanningTCN与带偏差/相关项的DynamicEnergyRLS |
| [train.py](./train.py) | 按uav_id筛选同表数据，单机scaler、TCN训练与不确定性拟合 |
| [rich_outputs.py](./rich_outputs.py) | 每机完整SVG/GIF/交互路线、逐机分析与产物目录；正式与详细评估一致性校验 |
| [task_api.py](./task_api.py) | 严格任务前字段检查、机型匹配和在线剩余任务重算 |
| [main.py](./main.py) | 统一四机命令行入口 |
| [prepare_data.py](./prepare_data.py) | 独立原始源准备入口 |
| [tests](./tests) | 14维契约、模型身份、数据守恒、未来观测隔离和动态区间测试 |

模型与scaler位于 `D:/Python-files/Energy-prediction/model/4.1-four-uav/uav1` 至 `uav4`。训练日志、预测、RLS校准和可视化位于 `4.1/out/4.1-four-uav/uav1` 至 `uav4`。四机总报告为[当前输出报告](./out/4.1-four-uav/outreadme.md)，每机另有`uavN/outreadme.md`与机器可读产物目录。大CSV和权重只保留本地，轻量摘要和可视化可纳入版本控制。旧单机4.1和4.1-planned-sma加工数据、权重及运行产物已清除，旧代码仍可通过Git查看。

每机展示包括训练与32组联合搜索、整体误差、分层、散点及残差、任务时序、RLS参数、动态整任务区间、合成接口示例，以及8套路线的SVG/GIF/独立HTML。AMOV仅5个场景，通过同场景的其他真实flight补足8套，不虚构新场景；路线摘要保留真实场景与数据分区。GIF保留原版高清尺寸、至多120帧与8fps，逐帧调色板转换降低缓存占用。正式`evaluation_4.1.json`不被丰富图表所用的`rich_evaluation_4.1.json`覆盖，四项点误差必须一致。

## 结果与限制

四架无人机的实测结果、阶段区间覆盖率和逐机图表统一从[当前输出报告](./out/4.1-four-uav/outreadme.md)读取。RLS任务能量WAPE为窗口观测前预测的能量之和；“已耗实测+剩余预测”的动态终值区间另行评价，二者不能混用。

历史位置、风场和由功率阈值标注的状态来自实飞代理，结果属于给定轨迹回放，不能直接等同于独立计划轨迹与预报风场下的部署测试。不同机型样本量、载荷和场景分布不均，需结合flight数量、平均区间宽度与区间评分解释结果。

## 上一版对照与清理

完整对照见[模型、搜索与训练设置差异](./comparison_previous.md)。比较基线为提交 `5a6dced` 的4.1单机版。当前CLI的all和tune-tcn均为各机完整32组×20轮联合搜索；正式训练每模型80轮。此前四机固定2 s/5 s的运行仅作为历史记录，本轮重跑结果替代其指标与图表；候选完成情况以当前搜索表为准。

旧版已经会根据残差动态更新任务区间；当前增加相关与持续偏差风险项，并将5折校准改为独立calibration flight校准。删除前保存的[轻量对照证据](./out/4.1-four-uav/comparison_evidence_4.1.json)和[旧产物清理清单](./out/4.1-four-uav/legacy_cleanup_4.1.json)可供复核。

## 文档分工

- 本文件保存四机稳定接口、目录、命令、输入边界和结构。
- [online_interval_method.md](./online_interval_method.md)给出整任务在线区间的数学原理、反馈顺序、校准和限制。
- [comparison_previous.md](./comparison_previous.md)列出相对上一版的模型、搜索、训练与校准差异。
- [improve.md](./improve.md)按日期追加工程变更与验证证据。
- [out/4.1-four-uav/outreadme.md](./out/4.1-four-uav/outreadme.md)根据当前结构化产物生成四机指标、逐机图解和产物清单。
