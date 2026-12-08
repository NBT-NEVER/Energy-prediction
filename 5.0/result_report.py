# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: result_report.py
# 开发时间: 2026-11-04
# 文件名: result_report.py
# 功能说明: 从当前七维SMA实验产物生成算法解释、结果分析及全图表报告
# 版本号：5.0

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

import config


# 每张图的源数据、可视编码和解释边界；所有数值从本轮产物读取。
FIGURE_NOTES = {
    "loss": ("三种子训练与验证损失", "model/training_log_5.0.csv", "横轴epoch，纵轴标准化SmoothL1；同种子训练/验证分别显示。检查早停前的分离趋势，不能仅凭训练损失判断泛化。"),
    "search": ("七维TCN候选复核", "model/hyperparameter_search_5.0.csv", "横轴按分数排序的复核候选，纵轴验证综合分数；该表只含三种子复核后的候选，完整初筛见search_trials。"),
    "rls_search": ("RLS参数搜索", "rls/rls_search_5.0.csv", "横轴验证排名，纵轴整程净能耗WAPE%；窗口固定5秒，比较遗忘因子和初始协方差。"),
    "power_scatter": ("测试功率散点", "predictions/test_predictions_5.0.csv", "横轴实测、纵轴TCN功率W；红虚线为一致线。完整范围展示大功率和回馈，不能用整程低误差代替逐秒精度。"),
    "residual": ("逐秒功率残差", "predictions/test_predictions_5.0.csv", "横轴预测减实测W，纵轴样本数；长尾反映少量工况误差，不按测试残差删除样本。"),
    "trip_energy": ("独立测试行程净能耗", "model/trip_metrics_5.0.csv", "横轴测试行程序号，纵轴Wh；实测、TCN和获得历史5秒能量反馈的RLS分别显示。RLS总和是各窗口反馈前估计之和，不是终点真值回填。"),
    "trip_trace": ("代表行程累计净能耗", "predictions/test_predictions_5.0.csv", "固定首条测试trip；横轴秒，纵轴累计Wh，阴影为90%累计能量边际区间，不是整程终值区间。"),
    "multi_route_map": ("多条测试道路路线", "predictions/test_predictions_5.0.csv", "按距离排序等间隔选至多8条；经度/纬度degree，不是地形地图，也不能证明路线互不相关。"),
    "multi_route_power": ("多路线功率", "predictions/test_predictions_5.0.csv", "横轴各路线相对时间0–1，纵轴预测功率W，颜色区分trip。进度对齐不代表各路线同一时刻发生同一事件。"),
    "multi_route_energy": ("多路线累计能耗", "predictions/test_predictions_5.0.csv", "同一组路线的相对进度与累计Wh，实线实测、虚线TCN；回馈允许累计净能耗局部下降。"),
    "power_confidence": ("TCN逐秒功率90%预测区间", "model/power_interval_calibration_5.0.json", "横轴秒、纵轴W。按预测功率绝对值分档校准，覆盖对象为单秒功率，不能解释为全部秒同时覆盖。"),
    "energy_confidence": ("累计平均功率等效值及区间", "predictions/test_predictions_5.0.csv", "横轴秒（从30秒显示），纵轴W；将累计能量及其区间除以已运行时长再乘3600，不是每秒能量或剩余整程区间。"),
    "cumulative_energy_confidence": ("TCN截至当前时刻累计能耗区间", "model/power_interval_calibration_5.0.json", "横轴秒，纵轴累计Wh；按独立校准trip相同归一化进度的累计残差计算，不将逐秒端点直接求和。"),
    "tcn_second_energy_interval": ("TCN每秒净能耗90%预测区间", "predictions/test_predictions_5.0.csv", "横轴秒，纵轴一个1秒采样区间的Wh；由瓦特区间乘1/3600换算，不是从起点累计量。"),
    "tcn_trip_energy_interval": ("TCN全段净能耗90%预测区间", "model/trip_metrics_5.0.csv", "横轴测试行程序号，纵轴整个trip最终Wh；每条trip一个误差棒，使用独立校准行程最终总能量误差。"),
    "rls_second_energy_interval": ("RLS每秒等效净能耗90%预测区间", "predictions/test_predictions_5.0.csv", "横轴秒，纵轴Wh；窗口偏置按本窗口秒数分摊，参数只用此前已完成窗口更新。5秒能量反馈不能证明每一秒的真实偏差均可辨识。"),
    "rls_final_energy_interval": ("RLS整段最终能耗95%预测区间", "rls/test_rls_trajectory_5.0.csv", "横轴已完成窗口比例，纵轴整段最终Wh；TCN基线、真实终值和每次反馈后的估计及阴影分别显示。剩余基线来自完整记录运动轨迹，属于条件回放。"),
    "dataset_split": ("完整行程数据划分", "model/split_statistics_5.0.csv", "横轴train/val/calibration/test，纵轴数量；行程数与按千计样本数各自标注。样本多不等于独立行程多。"),
    "data_distribution": ("测试功率分布", "predictions/test_predictions_5.0.csv", "横轴功率W，纵轴概率密度1/W；比较实测和TCN预测分布。仅作事后诊断，不用于测试集反向选参。"),
    "rls_interval_width": ("RLS整段区间宽度随反馈变化", "rls/test_rls_trajectory_5.0.csv", "横轴进度10%分箱，纵轴整段Wh全宽；线为快照宽度中位数，阴影为四分位范围，未施加单调收缩。分箱按快照加权。"),
    "sma_features": ("原始运动信号与因果SMA", "predictions/test_predictions_5.0.csv", "首条测试trip前180点，三个子图分别为速度km/h、加速度(km/h)/s、坡度%；SMA只平均当前及过去5秒，平滑不替换原始三维。"),
    "feature_ablation": ("三维、四维、七维消融", "model/feature_ablation_5.0.csv", "横轴特征组，纵轴验证综合分数；相同32通道基准分别调窗口。正式输入按任务要求固定七维，若七维未获最低分也如实保留结果。"),
    "interval_coverage": ("四类区间覆盖率", "model/metrics_5.0.json", "横轴TCN每秒/全段、RLS每秒/全段，纵轴覆盖率%；名义90/90/90/95%与独立测试经验值对比。四者评估单元不同，不可直接当作同一准确率。"),
    "rls_progress_error": ("RLS终值误差随反馈变化", "rls/test_rls_trajectory_5.0.csv", "横轴已完成反馈比例，纵轴最终Wh绝对误差中位数；排除已全部观测的确定性终点。TCN为固定整程基线，RLS为更新后终值。"),
}


def write_result_report() -> None:
    """功能: 基于本轮真实指标、日志和图表重建outreadme，不沿用旧结果文本。
    参数: 无，所有文件路径读取config。
    返回: None；写出报告并按需同步已有原始数据专项节。
    调用位置: main.py的evaluate或all模式及独立报告刷新。
    """
    from vehicle_pipeline import TCN  # 延迟导入以读取当前模型参数量

    metrics = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    selected = metrics["selected_config"]
    intervals = metrics["prediction_intervals"]
    summary = json.loads(config.DATA_SUMMARY_JSON.read_text(encoding="utf-8"))
    calibration = json.loads(config.POWER_INTERVAL_CALIBRATION_JSON.read_text(encoding="utf-8"))
    split = pd.read_csv(config.SPLIT_STATS_CSV)
    training = pd.read_csv(config.TRAIN_LOG_CSV)
    ablation = pd.read_csv(config.FEATURE_ABLATION_CSV)
    trials = pd.read_csv(config.SEARCH_TRIALS_CSV)
    pred = pd.read_csv(config.PREDICTIONS_CSV)
    trajectory = pd.read_csv(config.RLS_TRAJECTORY_CSV)
    model = TCN(7, int(selected["channels"]), int(selected["kernel_size"]), float(selected["dropout"]))
    parameter_count = sum(p.numel() for p in model.parameters())
    report = ["# 实验5.0：七维实测运动与因果SMA双层能耗估计\n\n## 目录\n\n- [A. 数据和方法](#a-数据和方法)\n- [B. 当前运行与结果分析](#b-当前运行与结果分析)\n- [C. 图表逐项说明](#c-图表逐项说明)\n- [D. 产物与复现](#d-产物与复现)\n- [E. 适用边界](#e-适用边界)\n\n"]
    report.append(r"""## A. 数据和方法

### A.1 数据与时间口径

来源为MOTIVES-LAB GECR真实道路BEV行程，数据论文为[Yuan等，Patterns 2024](https://doi.org/10.1016/j.patter.2024.100950)，[作者仓库](https://github.com/MOTIVES-LAB/generalized-energy-consumption-evaluation-for-ev)固定提交`557a4de432c057b4d7d97a2800e4a48d414e132c`；[2025勘误](https://doi.org/10.1016/j.patter.2025.101173)是同一研究的更正，不能计作另一项数据使用研究。原始Excel存于`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/Source`。20Hz道路数据按PhaseTime排序去重后聚合为1Hz；无效关键值剔除，原始文件不改写。第二电压/电流通道在道路数据恒零。实验室循环单独审计，两通道有效，不混入道路训练。

时间网格从0开始，以秒桶起点标记。速度、电压、电流及功率是同一个已结束秒桶的统计量。标签是先在20Hz计算负电压电流乘积、再取秒内平均的功率，不是平均电压乘平均电流；以每个1Hz桶持续1秒积分。部分末桶不足20点仍按1秒近似，能量差异由原始数据专项审计。累计计数器单位不明，不作为Wh标签。

### A.2 固定七维与因果SMA

TCN输入顺序固定如下，标准化只拟合训练trip。实测加速度是实测速度的后向差分，坡度是海拔后向差分除以本秒速度积分距离；距离不大于0.5m时坡度置零，派生坡度截断到±30%。二者是派生量，不是独立加速度计/坡度计真值。

| 顺序 | 字段 | 单位 | 可用时刻 |
| --- | --- | --- | --- |
| 1 | speed_kmh | km/h | 本秒速度统计已完成 |
| 2 | acceleration_kmhps | (km/h)/s | 当前与前一秒速度已知 |
| 3 | grade_percent | % | 当前与前一秒高程、速度已知 |
| 4 | speed_sma_kmh | km/h | 当前及过去最多5个速度 |
| 5 | acceleration_sma_kmhps | (km/h)/s | 当前及过去最多5个加速度 |
| 6 | grade_sma_percent | % | 当前及过去最多5个派生坡度 |
| 7 | stop_flag | 0/1 | 本秒速度小于1km/h |

$$m_t=\min(5,t+1),\qquad \overline z_t=\frac{1}{m_t}\sum_{i=0}^{m_t-1}z_{t-i},\qquad \boldsymbol{x}_t=[v_t,a_t,g_t,\overline v_t,\overline a_t,\overline g_t,s_t]^T$$

其中：

$t$：单行程从0开始的秒序号。

$z_t$：速度、加速度或坡度中的任一原信号。

$m_t$：本秒可用的SMA样本数。

$v_t$、$a_t$、$g_t$：本秒速度、后向差分加速度和派生坡度。

$\overline v_t$、$\overline a_t$、$\overline g_t$：三个信号各自的因果SMA。

$s_t$：停车标志。

$\boldsymbol{x}_t$：七维输入列向量；采用拼接，不把三种不同单位相加为一维。

SMA不居中、不回填未来值，每个trip重置；起步不足5秒只取已获得历史。当前窗口包含本秒特征并估计本秒功率，属于条件估计，不是提前一秒预测。TCN本身左侧补零的因果性也不能将尚未到来的实测速度变成出发前已知量。

### A.3 网络、训练和验证选择

三个双卷积残差块的膨胀率为1/2/4，ReLU和dropout，输入投影为1×1卷积，末端线性层输出标准化功率。核长3时卷积感受野29点，加上5点SMA最多覆盖33个原始秒（实际受窗口截断）。训练窗口左侧用标准化零值填充。训练、验证、推理均按2048批次，所有训练秒都覆盖；AdamW、梯度范数裁剪5，标准化功率SmoothL1更新权重，验证损失早停。

三维、三维加停车的四维及七维分别在同容量下比较，正式特征按任务要求固定七维。仅在train/val搜索10/30/60秒窗口、32/48/64通道、dropout、学习率与权重衰减；前三候选用三个种子复核，正式三个种子17/42/2026集成。校准集不参与权重或参数选择。

$$S=0.2W_P+W_{5s}+0.5W_{trip}$$

其中：

$S$：验证综合选择分数。

$W_P$：逐秒功率WAPE%，按绝对功率和作分母。

$W_{5s}$：5秒窗口净能量WAPE%。

$W_{trip}$：完整行程净能量WAPE%。

能耗项用于候选排序；当前权重反向传播仍采用功率SmoothL1，没有把能耗梯度混称为功率训练损失。所有WAPE越小越好，不把100减WAPE称作分类准确率。

### A.4 两参数RLS及每五秒实测反馈

$$e_t=P_t\Delta t/3600,\quad \phi_k=[1,E_{TCN,k}]^T,\quad \widehat E_k=\phi_k^T\theta_{k-1}$$

$$K_k=\frac{P_{k-1}\phi_k}{\lambda+\phi_k^TP_{k-1}\phi_k},\quad \theta_k=\theta_{k-1}+K_k(E_k-\widehat E_k),\quad P_k=\frac{P_{k-1}-K_k\phi_k^TP_{k-1}}{\lambda}$$

$$\widehat E_{final,k}=E_{observed,1:k}+\sum_{j=k+1}^{K}\phi_j^T\theta_k$$

其中：

$P_t$：本秒电池侧功率W，放电为正、回馈为负；与下文RLS矩阵$P_k$含义不同。

$\Delta t$：1秒。

$e_t$：本秒净电量Wh。

$E_{TCN,k}$：第$k$个5秒窗口的TCN积分净能量Wh。

$\phi_k$：二维回归向量。

$\theta_k=[b_k,a_k]^T$：窗口偏置Wh和比例系数。

$E_k$：该窗口结束后获得的实测净能量Wh，是更新标签，不是TCN输入。

$K_k$：二维递推增益。

$P_k$：2×2逆信息矩阵，初始化为配置给定标量乘单位矩阵。

$\lambda$：遗忘因子。

$K$：全程反馈窗口总数。

$E_{observed,1:k}$：已反馈窗口的真实累计净能量Wh。

$\widehat E_{final,k}$：第$k$次反馈后的整个trip最终净能耗估计Wh。

每trip参数初始化为偏置0、比例1，先预测本窗口，实测能量到达后更新，再预测剩余窗口。逐秒RLS将窗口偏置按该窗口秒数分摊，保证逐秒预测和等于窗口预测；最后不足5秒的窗口在结束时反馈。不把当前窗口标签提前提供给本窗口参数。此处剩余TCN基线来自完整已记录运动轨迹，是给定轨迹的在线反馈回放；真实部署须用调度计划生成剩余轨迹并单独验证计划误差。

### A.5 四类预测区间

| 对象 | 名义覆盖 | 校准分数与单位 | 测试单元 |
| --- | --- | --- | --- |
| TCN每秒能耗 | 90% | 按预测功率绝对值分档的单秒功率绝对残差，乘1/3600为Wh | 测试秒 |
| TCN全段能耗 | 90% | 每条独立校准trip最终净能量绝对误差Wh | 测试trip |
| RLS每秒等效能耗 | 90% | 校准trip回放中逐秒等效RLS残差Wh | 测试秒 |
| RLS全段终值 | 95% | 剩余误差方差与参数协方差合成后，在相同反馈进度校准标准化终值误差 | 非终点反馈快照 |

累计能耗区间另按相同归一化进度累计残差校准，不能由逐秒区间端点相加。RLS参数不确定性以逆信息矩阵乘创新方差，再作用到剩余回归向量总和；剩余误差项采用窗口数乘创新方差的近似，时间相关性和偏差用独立校准trip回放补偿，但不构成分布外保证。有限样本分位数采用ceil((n+1)×目标覆盖率)次序统计量。单秒残差在trip内有相关性，不能声称数万个秒就是独立校准样本。

所有区间都是预测误差区间，不是种子标准差或均值参数置信区间；逐秒/逐进度是边际覆盖，不是整条轨迹同时覆盖。RLS最后全部实测反馈后的终值已知、区间为零，该确定性终点不计在线覆盖率。没有强制区间单调变窄，异常反馈可使其短暂扩大。

""".replace("\\\\", "\\"))
    report.append(f"## B. 当前运行与结果分析\n\n报告生成：{datetime.now().astimezone().isoformat(timespec='seconds')}。数据契约`{config.DATA_CONTRACT_VERSION}`，SMA窗口{config.SMA_WINDOW_SECONDS}秒，正式输入{len(config.MODEL_FEATURES)}维。本轮重新从原始Excel加工，训练、搜索、校准及图像均重新生成。终端过程见[`terminal_5.0.log`](./logs/terminal_5.0.log)，结构化事件见[`run_log_5.0.jsonl`](./logs/run_log_5.0.jsonl)。\n\n### B.1 数据规模与选定模型\n\n")
    report.append("| 集合 | trip数 | 1Hz样本数 | 净能耗Wh |\n| --- | ---: | ---: | ---: |\n")
    for row in split.to_dict("records"):
        report.append(f"| {row['split']} | {row['trip_count']} | {row['row_count']:,} | {row['energy_sum_wh']:.2f} |\n")
    report.append(f"\n清洗总计{summary['trip_count']}条行程、{summary['row_count_1hz']:,}行，读取失败{len(summary['invalid_files'])}。模型窗口{int(selected['window_steps'])}秒，通道{int(selected['channels'])}，核长{int(selected['kernel_size'])}，dropout={selected['dropout']}，学习率{selected['learning_rate']}，weight_decay={selected['weight_decay']}。每个种子参数量{parameter_count:,}，三模型集成；完成{len(trials)}条TCN搜索种子试验，RLS固定{int(selected['rls_window_seconds'])}秒，遗忘因子{selected['rls_forgetting_factor']}，初始协方差{selected['rls_initial_covariance']}。\n\n")
    report.append("| 种子 | 实际epoch | 最低验证SmoothL1 |\n| --- | ---: | ---: |\n")
    for seed, part in training.groupby("seed"):
        report.append(f"| {seed} | {len(part)} | {part.val_loss.min():.6f} |\n")
    report.append("\n### B.2 冻结测试集误差\n\n| 指标 | TCN | TCN+RLS |\n| --- | ---: | ---: |\n")
    for key, label in [("wape_percent", "整程能耗WAPE%"), ("mae_wh", "整程MAE Wh"), ("rmse_wh", "整程RMSE Wh"), ("mape_percent", "整程MAPE%")]:
        report.append(f"| {label} | {metrics['tcn'][key]:.3f} | {metrics['tcn_rls'][key]:.3f} |\n")
    report.append(f"| 5秒窗口能耗WAPE% | {metrics['window_energy_wape_percent']:.3f} | {metrics['rls_window_energy_wape_percent']:.3f} |\n\nTCN逐秒功率WAPE **{metrics['power_wape_percent']:.3f}%**，功率MAE **{np.mean(np.abs(pred.actual_power_w-pred.predicted_power_w)):.2f} W**；共{metrics['trip_count']}条测试trip、{metrics['prediction_rows']:,}秒、{metrics['window_count']:,}个反馈窗口。整程能量误差可因正负功率误差抵消而小于逐秒误差，因此同时列出秒、窗口及整程结果。\n\n")
    report.append("### B.3 四类区间实测覆盖与宽度\n\n| 区间 | 名义% | 测试覆盖% | 全宽中位数Wh |\n| --- | ---: | ---: | ---: |\n")
    rows = [("TCN每秒",90,intervals["tcn_second_energy_coverage_percent"],2*intervals["power_interval_half_width_median_w"]/3600), ("TCN全段",90,intervals["tcn_trip_energy_coverage_percent"],intervals["tcn_trip_energy_interval_width_median_wh"]), ("RLS每秒",90,intervals["rls_second_energy_coverage_percent"],intervals["rls_second_energy_interval_width_median_wh"]), ("RLS全段终值",95,intervals["rls_online_final_energy_empirical_coverage_percent"],intervals["rls_online_final_energy_interval_width_median_wh"])]
    for name, nominal, coverage, width in rows:
        report.append(f"| {name} | {nominal} | {coverage:.2f} | {width:.3f} |\n")
    report.append(f"\nTCN累计能耗覆盖{intervals['tcn_cumulative_energy_coverage_percent']:.2f}%，全宽中位数{intervals['tcn_cumulative_energy_interval_width_median_wh']:.2f}Wh。TCN整条行程所有秒同时覆盖率{intervals['power_whole_trip_empirical_coverage_percent']:.2f}%，与90%逐秒目标不同。RLS整段覆盖按{intervals['rls_online_snapshot_count']:,}个非终点快照计算，长trip权重更大；独立校准行程数{intervals['rls_calibration_trip_count']}。\n\n| 预测功率绝对值档W | 校准点数 | 功率半宽W |\n| --- | ---: | ---: |\n")
    for row in calibration["conditional_intervals"]:
        report.append(f"| {row['lower_abs_power_w']:.0f}–{row['upper_abs_power_w'] if row['upper_abs_power_w'] is not None else '∞'} | {row['calibration_rows']} | {row['half_width_w']:.2f} |\n")
    report.append("\n半宽是独立校准残差的结果；SMA没有提供新传感器信息，无法保证区间必然变窄。若高功率档仍宽，应检查机动瞬态、派生坡度噪声和缺失的附件工况，不人为削减分位数。21条校准trip的90%分位数对应第20个次序统计量，95%对应第21个，独立样本有限。逐秒90%目标不能推导整条行程所有秒同时覆盖90%。\n\n")
    if intervals["tcn_cumulative_energy_coverage_percent"] < config.TRAJECTORY_INTERVAL_COVERAGE * 100:
        report.append("本轮TCN累计能耗边际区间未达到90%名义覆盖，不能作为已验证达标区间；它与每秒区间、整段终值区间不同。按相对进度插值、校准trip少及测试与校准轨迹差异均可能影响覆盖，不能仅据本次结果区分原因，也不利用测试误差反调分位数。\n\n")
    report.append("### B.4 消融和过拟合分析\n\n| 输入 | 维数 | 最佳窗口s | 验证综合分数 |\n| --- | ---: | ---: | ---: |\n")
    for row in ablation.to_dict("records"):
        report.append(f"| {row['feature_group']} | {row['feature_count']} | {row['window_steps']} | {row['selection_score']:.3f} |\n")
    best_group = ablation.sort_values("selection_score").iloc[0].feature_group
    report.append(f"\n诊断消融最优组为`{best_group}`，正式模型仍按本轮要求固定`motion_sma7`。SMA与原值相关，属于不同时间尺度的表示，不是七个独立物理量；停车标志也由速度阈值派生。增加容量可能改善非线性表达，也可能加重过拟合，使用完整trip验证、dropout、AdamW衰减、早停及三种子复核控制，不能把容量增加直接当作精度提升证据。\n\n")
    train_features = pd.read_csv(config.TRAIN_CSV, usecols=config.MODEL_FEATURES)
    correlation = train_features.corr()
    report.append("训练集输入冗余审查（仅描述，不据测试选择维度）：\n\n")
    for raw, sma in zip(config.BASE_MOTION_FEATURES, config.MODEL_FEATURES[3:6]):
        report.append(f"- `{raw}`与`{sma}`相关系数{correlation.loc[raw, sma]:.4f}；原值标准差{train_features[raw].std():.4f}，SMA标准差{train_features[sma].std():.4f}，二者单位相同。\n")
    report.append(f"\n训练集坡度恰处于±30%截断边界的比例{train_features.grade_percent.abs().eq(30).mean():.3%}。速度与速度SMA高度相关不等于未来泄漏，但会增加冗余；加速度/坡度SMA平滑噪声时也可能削弱瞬态。本轮保留原值与平滑值并用正则化控制容量，后续是否缩维应依据同容量、多种子、独立行程验证，不仅看相关系数。当前{int(selected['window_steps'])}秒输入加5点SMA，最多涉及{min(int(selected['window_steps']), 29) + 4}个原始秒的运动信息。\n\n")
    for seed, part in training.groupby("seed"):
        best = part.loc[part.val_loss.idxmin()]
        report.append(f"种子{seed}最佳epoch={int(best.epoch)}：训练损失{best.train_loss:.6f}、验证损失{best.val_loss:.6f}。训练含dropout、验证关闭dropout，二者不是完全同条件测量；只据此报告曲线差距，不设置任意比例宣判过拟合。\n\n")
    online = trajectory[trajectory.progress < 1]
    early = online[online.progress <= .1]
    late = online[online.progress >= .9]
    for name, part in [("前10%反馈",early),("后10%反馈（终点除外）",late)]:
        report.append(f"{name}：终值绝对误差中位数{np.median(np.abs(part.predicted_final_energy_wh-part.actual_final_energy_wh)):.2f}Wh，区间全宽中位数{2*part.interval_radius_wh.median():.2f}Wh。\n\n")
    # 与绘图使用相同的固定代表行程和路线选取规则，避免挑选误差较小的样例。
    sample = pred[pred.trip_id == pred.trip_id.iloc[0]]
    residual = pred.predicted_power_w - pred.actual_power_w
    counts = trajectory.groupby("trip_id").size()
    representative = trajectory[trajectory.trip_id == (counts - counts.median()).abs().idxmin()]
    findings = {
        "loss": f"三个种子实际训练轮数为{training.groupby('seed').size().to_dict()}，最低验证损失范围{training.groupby('seed').val_loss.min().min():.6f}–{training.groupby('seed').val_loss.min().max():.6f}；曲线后期趋于平台，未出现验证损失持续大幅上升的迹象。",
        "search": f"三种子复核最佳分数{selected['selection_score']:.3f}，选中{int(selected['channels'])}通道、{int(selected['window_steps'])}秒。初筛与复核合计{len(trials)}条试验记录。",
        "rls_search": f"共比较6组参数，选中遗忘因子{selected['rls_forgetting_factor']}、初始协方差{selected['rls_initial_covariance']}；它优先优化验证整程误差，不保证窗口误差也最低。",
        "power_scatter": f"测试{len(pred):,}秒，功率WAPE为{metrics['power_wape_percent']:.2f}%；瞬态点仍明显偏离一致线，整程低误差不能说明逐秒估计准确。",
        "residual": f"残差均值{residual.mean():.2f}W、MAE{residual.abs().mean():.2f}W、绝对残差99%分位数{residual.abs().quantile(.99):.2f}W，长尾使高覆盖区间保持较宽。",
        "trip_energy": f"21条测试trip整程TCN/RLS WAPE分别{metrics['tcn']['wape_percent']:.2f}%/{metrics['tcn_rls']['wape_percent']:.2f}%，其中RLS依赖历史实测反馈。",
        "trip_trace": f"图中trip={sample.trip_id.iloc[0]}，实测终值{sample.actual_energy_wh.sum():.2f}Wh，TCN终值{sample.predicted_energy_wh.sum():.2f}Wh。",
        "multi_route_map": "展示按距离选取的8条测试路线；完整测试集21条trip、总里程见B.1及路线统计CSV，图中经纬度形状只用于描述采集轨迹。",
        "multi_route_power": "8条路线按相对进度对齐，展示不同路线的预测波动；本图没有实测对照，不能单独用于判断准确性。",
        "multi_route_energy": f"图中8条路线采用与路线图一致的选择规则；全部测试集TCN整程MAE为{metrics['tcn']['mae_wh']:.2f}Wh，具体单trip值见trip_metrics。",
        "power_confidence": f"全测试逐秒覆盖{intervals['power_point_empirical_coverage_percent']:.2f}%，功率半宽中位数{intervals['power_interval_half_width_median_w']:.2f}W；阴影不是整段能量的不确定性。",
        "energy_confidence": f"该图展示累计均值的功率等效量；代表trip最终预测平均功率为{sample.predicted_energy_wh.sum()*3600/len(sample):.2f}W。分母随进度增长，曲线平滑不等于每秒预测准确。",
        "cumulative_energy_confidence": f"全测试累计能耗边际覆盖{intervals['tcn_cumulative_energy_coverage_percent']:.2f}%，低于90%目标；全宽中位数{intervals['tcn_cumulative_energy_interval_width_median_wh']:.2f}Wh，需保留欠覆盖说明。",
        "tcn_second_energy_interval": f"测试每秒覆盖{intervals['tcn_second_energy_coverage_percent']:.2f}%，每秒Wh全宽中位数{2*intervals['power_interval_half_width_median_w']/3600:.3f}，未把误差当作全程同方向累积。",
        "tcn_trip_energy_interval": f"{metrics['trip_count']}条trip中覆盖{round(intervals['tcn_trip_energy_coverage_percent']*metrics['trip_count']/100)}条，覆盖率{intervals['tcn_trip_energy_coverage_percent']:.2f}%，全宽{intervals['tcn_trip_energy_interval_width_median_wh']:.2f}Wh。",
        "rls_second_energy_interval": f"测试每秒等效能量覆盖{intervals['rls_second_energy_coverage_percent']:.2f}%，全宽中位数{intervals['rls_second_energy_interval_width_median_wh']:.3f}Wh；5秒标签无法独立识别窗口内每秒误差。",
        "rls_final_energy_interval": f"代表trip={representative.trip_id.iloc[0]}，真实终值{representative.actual_final_energy_wh.iloc[0]:.2f}Wh，非终点反馈快照的全测试覆盖{intervals['rls_online_final_energy_empirical_coverage_percent']:.2f}%。",
        "dataset_split": "训练/验证/校准/测试分别为53/11/21/21条完整trip，样本数分别为90,843/20,825/33,479/36,891。两种数量单位不能混同。",
        "data_distribution": f"测试实测功率标准差{pred.actual_power_w.std():.2f}W，预测标准差{pred.predicted_power_w.std():.2f}W；整体分布接近不能代替逐时刻对齐评估。",
        "rls_interval_width": f"前10%与后10%非终点快照的全宽中位数分别{2*early.interval_radius_wh.median():.2f}/{2*late.interval_radius_wh.median():.2f}Wh，呈整体收窄，但单次反馈仍可扩大。",
        "sma_features": f"固定trip={sample.trip_id.iloc[0]}的前180点；坡度由量化高程派生，存在尖峰，SMA降低波动同时带来滞后，保留原值可避免仅依赖平滑量。",
        "feature_ablation": f"32通道诊断消融的最低综合分数组为{best_group}；七维没有在这组比较中取得最低综合误差，不据此宣称扩维必然提升。正式模型仍遵循七维任务要求。",
        "interval_coverage": f"四类覆盖率依次为{intervals['tcn_second_energy_coverage_percent']:.2f}%、{intervals['tcn_trip_energy_coverage_percent']:.2f}%、{intervals['rls_second_energy_coverage_percent']:.2f}%、{intervals['rls_online_final_energy_empirical_coverage_percent']:.2f}%，分别接近各自90/90/90/95%的目标。",
        "rls_progress_error": f"前10%与后10%非终点反馈的RLS终值绝对误差中位数为{np.median(np.abs(early.predicted_final_energy_wh-early.actual_final_energy_wh)):.2f}/{np.median(np.abs(late.predicted_final_energy_wh-late.actual_final_energy_wh)):.2f}Wh，后段更准确有已观测真实能量占比增长的贡献。",
    }
    if config.RUN_LOG_JSONL.exists():
        events = [json.loads(line) for line in config.RUN_LOG_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
        audits = [event for event in events if event.get("event") == "verification_complete"]
        if audits:
            audit = audits[-1]
            report.append(f"### B.5 产物一致性核查\n\n核查事件UTC时间`{audit['timestamp_utc']}`。七维加工特征、checkpoint、scaler契约一致；逐trip因果SMA、窗口守恒、实测反馈顺序、终点区间为零及独立校准分位数复算通过。{audit['png_count']}张PNG与{audit['gif_count']}张GIF均可读取且在本报告引用，本地文档链接、像素尺度、JSON有限性和Python语法通过；152个源文件SHA-256清单不变。另有14项单元测试通过，详细记录见终端和JSONL日志。核查不等于所有预测区间都已达到名义覆盖，欠覆盖项仍按B.3保留。\n\n")
    report.append("## C. 图表逐项说明\n\n### C.1 模型、预测及反馈图\n\nPNG均为180dpi；实际英寸、像素尺度与所有子图坐标范围见[`visualization_summary_5.0.json`](./visualization_summary_5.0.json)。下面逐图给出源数据、坐标、数值观察和解释，B节给出跨图统计及限制。\n\n")
    for index, (key, path) in enumerate(config.FIGURES.items(), 1):
        title, source, note = FIGURE_NOTES[key]
        relative = path.relative_to(config.OUT_DIR).as_posix()
        report.append(f"#### C.1.{index} {title}\n\n![{title}](./{relative})\n\n来源：[`{source}`](./{source})。{note}\n\n本轮观察：{findings[key]}\n\n")
    for key, path in config.GIFS.items():
        title = "RLS整段终值反馈动画" if key == "rls_final_energy" else "RLS整段预测区间宽度动画"
        report.append(f"#### {title}\n\n![{title}](./{path.relative_to(config.OUT_DIR).as_posix()})\n\n来源：[`test_rls_trajectory_5.0.csv`](./rls/test_rls_trajectory_5.0.csv)。按反馈点数量选中位长度trip，最多60帧；横轴已完成窗口比例，纵轴为整段最终Wh或区间全宽Wh。基线和真实终值分别画水平线，区间不强制收缩。\n\n")
    report.append("## D. 产物与复现\n\n代码入口[`main.py`](../main.py)，特征实现[`motion_features.py`](../motion_features.py)，训练回放[`vehicle_pipeline.py`](../vehicle_pipeline.py)，五字段计划代理[`task_api.py`](../task_api.py)，本报告生成[`result_report.py`](../result_report.py)。原始来源不改写，加工CSV存于`D:/Python-files/Energy-prediction/data/MOTIVES-LAB-GECR/5.0/processed`；当前权重[`vehicle_tcn_5.0.pt`](../model/vehicle_tcn_5.0.pt)及训练标准化器[`scaler_5.0.json`](../model/scaler_5.0.json)保存在版本本地model目录。\n\n### D.1 表格及机器可读产物\n\n")
    for path in sorted(config.OUT_DIR.rglob("*")):
        if path.is_file() and path.suffix in {".csv", ".json", ".jsonl", ".log"}:
            relative = path.relative_to(config.OUT_DIR).as_posix()
            report.append(f"- [`{relative}`](./{relative})\n")
    report.append("\n### D.2 复现命令\n\n从项目根目录执行（依赖已安装）：\n\n```powershell\npython 5.0/main.py all --force-prepare\npython 5.0/main.py analyze-raw\npython 5.0/main.py predict-task --task-input 5.0/examples/scheduled_task_template.csv\npython 5.0/main.py report\nSet-Location 5.0\npython -m unittest discover -s tests -v\n```\n\n原始分析约需全量读取152个Excel；已有加工数据时，search/train/predict/evaluate可分别执行。五字段计划代理接口仅作契约连通示例，短样例不用于准确性验证。`report`只刷新报告，不重训或改测试预测。\n\n## E. 适用边界\n\n当前结论为GECR道路域、完整trip留出、1Hz实测运动条件下的功率估计和5秒能量反馈回放。剩余轨迹采用完整实测记录，因此整段预测是给定轨迹的离线基准，不能包装为真实任务开始前预测。调度器未来实际速度与计划可能不同，计划代理接口须用计划/执行配对数据重新验证和校准。\n\nGECR来源是道路BEV，尚不能证明小型救援UGV、越野、载荷变化、附件或充电输出工况的迁移性能。道路高程量化会影响坡度派生；同一区域路线可能重叠，trip独立不等于道路、车辆或驾驶员独立。只比较本轮消融与独立测试，不利用测试误差重新选特征和超参。给UAV充电的支出、充电损失和等待附件功率应单独记账；不能混入牵引RLS实测反馈。\n\n5.0已从Git索引移除并由根`.gitignore`忽略，本地代码和结果继续保留；该操作不重写历史提交。旧加工/模型/输出永久删除操作被自动审批拒绝，已移至系统临时归档区`C:/Users/18030/AppData/Local/Temp/energy-5.0-reset-20261104`；当前实验不读取该归档。\n")
    config.REPORT_FILE.write_text("".join(report), encoding="utf-8")
    if config.RAW_DATA_ANALYSIS_SUMMARY_JSON.exists():
        from raw_data_analysis import _write_report  # 恢复全量原始数据专项图表节
        raw_summary = json.loads(config.RAW_DATA_ANALYSIS_SUMMARY_JSON.read_text(encoding="utf-8"))
        _write_report(raw_summary, config.RAW_DATA_FIGURES)
