# Energy-prediction 项目说明

## 目录

- [1. 实验方案](#1-实验方案)
- [2. 版本职责](#2-版本职责)
- [3. 共同数据流](#3-共同数据流)
- [4. 3.2 信息流](#4-32-信息流)
- [5. 实验结果索引](#5-实验结果索引)
- [6. 运行方式](#6-运行方式)
- [7. 文档与目录](#7-文档与目录)

## 1. 实验方案

本项目用于四轴无人机瞬时功率和飞行能耗预测。项目按版本保存独立代码与实验产物，原始数据默认位于 `D:/Python-files/Energy-prediction/data`，各版本结果写入自己的 `out` 目录。测试集只在模型、时间窗和在线校正参数全部确定后使用。

项目统一采用以下评价对象：

- 采样点功率：MAE、RMSE、R2、MAPE、WAPE，单位为 W 或 %。
- flight 总能耗：先按采样间隔积分，再计算 MAE、RMSE、R2、MAPE、WAPE，单位为 Wh 或 %。
- 功率分箱、flight 汇总、预测区间和可视化结果作为补充分析。

## 2. 版本职责

| 版本 | 主要作用 | 模型与流程 |
|---|---|---|
| 1.0 | 建立功率和飞行能耗预测基线 | MLP/残差网络，逐点功率预测后按时间积分 |
| 2.0 | 引入时间卷积网络、RLS 在线校正、预测区间和自定义工况 | 因果 TCN 输出功率，RLS 逐采样点校正 |
| 2.1 | 规范模型选择流程 | 先选择 TCN 时间窗，再固定 TCN 预测搜索 RLS 参数 |
| 3.2 | 引入固定时间网格、时间感知 TCN 和每秒能量监督 | TCN 联合优化逐点功率与秒级能量，RLS 按状态和窗口在线更新，并增加能量窗变量分析 |
| [4.1](4.1/README.md) | DJI与AMOVFLY四架无人机合并数据、四模型独立训练 | uav_type=1/2/3/4仅路由；9维基础+5维SMA输入；RLS同步更新点预测和整段任务能耗区间 |
| [TCN-comparison](TCN-comparison/README.md) | SMA与隐藏激活的A-E五组对照 | 独立TCN离线实验，以及冻结TCN后的RLS搜索与预测区间评价 |

1.0、2.0、2.1 和 3.2 是并列实验版本。3.2 不覆盖 2.0 的代码或结果；2.0 目录同时保留 2.0 原始说明和 2.1 阶段新增说明。

## 3. 共同数据流

原始电压、电流、飞行状态和时间字段先经过数值转换、缺失值处理、航线筛选和特征工程，形成模型输入及真实功率标签：

$$P_i^{true}=\max(V_i I_i,0)$$

原始采样间隔不固定，程序按同一 flight 内相邻时间计算 $\Delta t_i$。采样区间能量为：

$$E_i=P_i^{true}\frac{\Delta t_i}{3600}$$

TCN 版本将历史输入组成因果时间窗，网络只接收当前及历史状态，输出当前采样点功率。3.2 先把 flight 重采样到统一 0.12 s 网格，将 `dt_seconds` 加入 TCN 输入，并把完整秒窗口能量误差回传到 TCN；RLS 在窗口结束后更新，能量窗作为独立变量分析。

## 4. 3.2 信息流

3.2 在工况、IMU、风场、代理量和航线独热特征中显式保留 `dt_seconds`，当前完整特征表包含 33 个模型输入字段；真实每秒能量不直接拼接到 TCN 前向输入。流程如下：

1. 时间感知 TCN 接收当前特征序列，输出逐采样点功率；训练时秒级能量差参与梯度更新。
2. 当前完整 1 秒窗口内，使用窗口开始前的仿射参数校正每个功率点。
3. 窗口结束后，分别积分 TCN 功率、RLS 校正功率和真实功率，得到三种每秒能量。
4. RLS 使用预测每秒能量和真实每秒能量计算窗口监督误差，更新偏置和比例参数。
5. 更新后的参数只传递到下一个窗口，不能回溯修改当前窗口。
6. 每个 flight 独立重置 RLS，停机/飞行状态切换时也恢复偏置 0、缩放 1。

3.2 搜索 0.25～16 s 的 10 个 TCN 时间窗候选，每组最多训练 80 轮，选定窗口后正式训练最多 80 轮；RLS 搜索 7 个遗忘因子与 7 个初始协方差组成的 49 组组合。RLS 能量窗不作为超参数，而在固定参数后独立比较 1、2、5、10、20 s 窗口对 MAE、RMSE、MAPE、R² 和 WAPE 等指标的影响。

## 5. 实验结果索引

4.1已更新为四机型流程：无人机1=DJI Matrice 100，2/3/4=AMOVFLY Y/R/G。四机数据共用all/train/val/test表，训练前按机型筛选，机型编码不进入14维模型输入。每架无人机单独训练TCN、选择RLS参数并校准区间，分别展示TCN和在线矫正结果。稳定入口见[4.1说明](4.1/README.md)，更新原理见[整任务在线区间](4.1/online_interval_method.md)，实测结果见[四机输出报告](4.1/out/4.1-four-uav/outreadme.md)。

4.1旧单机加工表、权重和运行产物已清理。当前四个独立模型各执行8个TCN窗口×4个SMA窗口、32组各20轮，再正式训练80轮。每机生成完整SVG、9个GIF和8个交互路线HTML；[当前输出报告](4.1/out/4.1-four-uav/outreadme.md)集中分析四机对比并链接各机详细报告。相对上一版的所有[结构、搜索及训练设置差异](4.1/comparison_previous.md)单独记录。

3.2 的当前权重、最优 TCN 窗口、最优 RLS 参数和测试指标以最新完整运行生成的 `3.2/out/model/`、`3.2/out/rls/` 结构化文件为准。静态图统一输出 SVG，每条代表航线另提供可用鼠标旋转的 3D 轨迹 HTML 和高清 GIF。稳定运行说明见 `3.2/README.md`，当前算法与结果报告见 `3.2/out/outreadme.md`。

1.0、2.0、2.1、3.2 的完整结果展示、结果分析、变量解释、公式和图表路径均不在本页重复展开。3.2 将稳定项目说明、追加式改进日志和当次输出报告分别放在 `README.md`、`improve.md` 和 `out/outreadme.md`，避免历史结果与当前结果互相覆盖。

DJI五组对照见 [TCN-comparison实验总览](TCN-comparison/README.md)：D组任务能耗WAPE最低（TCN 2.6898%、RLS累计0.5580%），E组反馈后区间评分最低（4.0943Wh，覆盖94.64%）。AMOVFLY实验按指定10维输入和5维因果SMA重新训练后，B组整航段能耗WAPE最低（5.0734%），C组功率与1秒能耗WAPE最低（8.7603%、8.5677%）。AMOVFLY的RLS尚未针对新TCN特征与权重重跑，旧RLS结果不可与新TCN结果配套解释。所有结果来自单种子与当前测试划分。


AMOVFLY数据分析入口见 [数据统计与可视化](TCN-comparison/AMOVFLY/README.md)；预测实验入口见 [TCN-AMOVFLY](TCN-comparison/TCN-AMOVFLY/README.md) 与 [TCN+RLS-AMOVFLY](TCN-comparison/TCN+RLS-AMOVFLY/README.md)。加工256个裁剪航段，当前TCN使用指定10维状态输入，扩展组增加位置、风速和风向的5维SMA。其RLS权重仍对应旧特征契约，需重新训练后再评价。

## 6. 运行方式

4.1四机完整流程在仓库根目录运行 `python 4.1/main.py all --device cuda --force-prepare`；单机重跑加 `--uav 1/2/3/4`。合并数据位于D盘 `data/dji_matrice_100_data/4.1-four-uav/processed/`，四个模型位于D盘 `model/4.1-four-uav/uav1` 至 `uav4`。仅更新报告可运行 `python 4.1/main.py report`。

在对应版本目录执行：

```bash
python main.py all
```

3.2 完整重跑命令为 `python main.py all --device cuda --force-prepare`；补充结果常用命令为 `prepare`、`compare-rls-windows`、`route-visualize` 和 `test`。只有包含 TCN 搜索的 `tune-tcn`、`train` 和 `all` 模式清空终端日志，其余模式追加。数据缺失或不符合标准时，从 D 盘固定采样原表重建 `out/data`。

TCN-comparison的两个工程可在仓库根目录执行，先完成TCN再运行RLS；若只更新说明文档使用report模式：

```powershell
python TCN-comparison/TCN/main.py report
python TCN-comparison/TCN+RLS/main.py report
```

## 7. 文档与目录

```text
Energy-prediction/
├── 1.0/
│   ├── README.md
│   └── out/out_README.md
├── 2.0/
│   ├── README.md
│   └── out/out_README.md
├── 3.2/
│   ├── README.md
│   ├── improve.md
│   └── out/outreadme.md
├── 4.1/
│   ├── README.md
│   ├── online_interval_method.md
│   ├── comparison_previous.md
│   ├── improve.md
│   └── out/4.1-four-uav/outreadme.md
├── TCN-comparison/
│   ├── README.md
│   ├── AMOVFLY/              # AMOVFLY数据统计与质量诊断
│   ├── TCN/                 # 五组离线TCN；README、improve、设计稿、out报告
│   └── TCN+RLS/             # 五组冻结TCN+RLS；README、improve、out报告
├── README/
│   ├── 1.0_out_readme+1.0.md
│   ├── 2.0_out_readme+2.0.md
│   ├── 2.0_out_readme+2.1.md
│   └── 3.2_out_readme+3.2.md
└── README.md
```

根目录文档负责跨版本总览；3.2 的版本 README 负责稳定入口，`improve.md` 负责只追加改进记录，`out/outreadme.md` 负责当前完整算法、运行结果和逐图分析。公式使用 GitHub 可渲染的 LaTeX 语法，变量解释中的数学表达式不放在代码反引号内。
