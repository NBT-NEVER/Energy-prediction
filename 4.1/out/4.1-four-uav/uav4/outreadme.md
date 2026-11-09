# 无人机4-AMOVFLY-G：当前模型与在线矫正结果

## 目录

- [训练与窗口选择](#训练与窗口选择)
- [独立效果分析](#独立效果分析)
- [逐图与路线说明](#逐图与路线说明)
- [完整产物目录](#完整产物目录)

## 训练与窗口选择

[四机总报告](../outreadme.md)给出模型结构、数据划分、RLS更新原理及横向比较。此处指标均来自本机当前文件。

已完成32组TCN×SMA搜索，各20轮；正式训练80轮。最优窗口TCN=5s、SMA=5s，selection综合分数8.3448。第二名分数8.6643，差距0.3195；此差距不是显著性检验。
正式最低selection SmoothL1=0.048968，第19轮；末轮=0.052416。保存最低损失权重，完整80轮预算与权重所处轮次分别记录。

## 独立效果分析

测试集14个flight、39381个0.2s点。任务实耗均值37.020Wh，范围0.002至45.747Wh。
功率WAPE：TCN 6.392%，RLS 4.972%；任务能量WAPE：TCN 3.716%，RLS 0.528%，RLS变化为降低3.187个百分点。负值表示退化。
TCN/RLS逐任务平均有符号误差-0.723/-0.056Wh，负值为低估；任务MAE 1.376/0.196Wh。RLS低估任务比例50.00%。RLS绝对误差最大flight=10069、场景FAVS，实际45.747Wh、TCN 41.158Wh、RLS 45.234Wh。
任务前TCN区间覆盖78.571%；在线反馈后按时间点覆盖98.436%，flight等权覆盖98.709%，整轨迹全覆盖57.143%。在线平均宽度27.709Wh，相当于平均任务实耗的74.85%；平均区间评分28.704Wh，越低越好。高覆盖同时伴随较宽区间时，应视为保守覆盖。
RLS遗忘因子0.98、初始协方差1；独立calibration只有7个flight，任务/窗口半径倍率7.727/1.010。这些量来自本机校准，不能跨机复用或视作严格95%保证。

|任务进度%|flight数|覆盖率%|平均宽度Wh|区间评分Wh|
|---:|---:|---:|---:|---:|
|0|14|100.000|9.714|9.714|
|25|14|100.000|37.556|37.556|
|50|14|100.000|26.574|26.574|
|75|14|100.000|12.407|12.407|

任务前TCN覆盖比名义水平低16.43个百分点，当前任务前边界存在漏覆盖；在线反馈后的覆盖提高不能弥补无观测阶段的这一不足。应优先增加独立校准任务并检验分布变化，不能用测试集调整倍率。

点误差使用各窗口观测前的预测；反馈后的终值区间采用‘已耗实测+剩余预测’，二者不混用。0%阶段为在线RLS先验，与任务前TCN条件区间分别校准。非1s反馈窗口图仅作点误差敏感性诊断，未额外校准。

分层表根据本机训练输入范围判定场景未见或数值外推；范围内不等同分布一致。历史轨迹、风和状态为实飞代理，当前未验证独立规划/预报风场部署。

## 逐图与路线说明

### 1. demo任务累计能耗区间

![demo任务累计能耗区间](./figures/custom/custom_cumulative_energy.svg)

来源：[task_before_prediction_4.1.csv](./tasks/task_before_prediction_4.1.csv)。横轴为任务相对时间（s），纵轴为区间或累计能耗（Wh）。

40s合成路线的接口演示，区间来自本机已校准模型；没有该路线的独立实测标签。

解释范围：不用于验证模型精度或跨场景泛化，online-demo中的反馈为构造值。

### 2. demo任务功率预测

![demo任务功率预测](./figures/custom/custom_power_timeseries.svg)

来源：[task_before_prediction_4.1.csv](./tasks/task_before_prediction_4.1.csv)。横轴为任务相对时间（s），纵轴为功率（W），对比实际、TCN与RLS或任务前区间。

40s合成路线的接口演示，区间来自本机已校准模型；没有该路线的独立实测标签。

解释范围：不用于验证模型精度或跨场景泛化，online-demo中的反馈为构造值。

### 3. Flight 10041 online interval

![Flight 10041 online interval](./figures/flight_10041_online_interval.svg)

来源：[trace_4.1.csv](./model/trace_4.1.csv)。上图时间s/功率W，中图时间s/整任务终值Wh，下图时间s/各方差分量平方根Wh；反馈前后使用同一剩余路线。

反馈后覆盖98.436%，平均宽度27.709Wh；图中任务按flight编号固定取前两条。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 4. Flight 10049 online interval

![Flight 10049 online interval](./figures/flight_10049_online_interval.svg)

来源：[trace_4.1.csv](./model/trace_4.1.csv)。上图时间s/功率W，中图时间s/整任务终值Wh，下图时间s/各方差分量平方根Wh；反馈前后使用同一剩余路线。

反馈后覆盖98.436%，平均宽度27.709Wh；图中任务按flight编号固定取前两条。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 5. Flight 10049 功率时间序列

![Flight 10049 功率时间序列](./figures/prediction/flight_10049_power_timeseries.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴为任务相对时间（s），纵轴为功率（W），对比实际、TCN与RLS或任务前区间。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 6. Flight 10049 1秒能耗时间序列

![Flight 10049 1秒能耗时间序列](./figures/prediction/flight_10049_second_energy_timeseries.svg)

来源：[window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)。横轴1s反馈窗口编号，纵轴该窗口能量Wh，包含独立标记的不足1s尾窗；实际/TCN/RLS按图例区分。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 7. Flight 10057 功率时间序列

![Flight 10057 功率时间序列](./figures/prediction/flight_10057_power_timeseries.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴为任务相对时间（s），纵轴为功率（W），对比实际、TCN与RLS或任务前区间。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 8. Flight 10057 1秒能耗时间序列

![Flight 10057 1秒能耗时间序列](./figures/prediction/flight_10057_second_energy_timeseries.svg)

来源：[window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)。横轴1s反馈窗口编号，纵轴该窗口能量Wh，包含独立标记的不足1s尾窗；实际/TCN/RLS按图例区分。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 9. Flight 10069 功率时间序列

![Flight 10069 功率时间序列](./figures/prediction/flight_10069_power_timeseries.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴为任务相对时间（s），纵轴为功率（W），对比实际、TCN与RLS或任务前区间。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 10. Flight 10069 1秒能耗时间序列

![Flight 10069 1秒能耗时间序列](./figures/prediction/flight_10069_second_energy_timeseries.svg)

来源：[window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)。横轴1s反馈窗口编号，纵轴该窗口能量Wh，包含独立标记的不足1s尾窗；实际/TCN/RLS按图例区分。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 11. 时间步功率预测散点

![时间步功率预测散点](./figures/prediction/power_prediction_scatter.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴为实际功率或能耗，纵轴为预测值；虚线为理想一致线。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 12. 时间步功率残差分布

![时间步功率残差分布](./figures/prediction/power_residual_histogram.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴为预测值减实际值，纵轴为样本或窗口频数。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 13. RLS窗口能耗预测散点

![RLS窗口能耗预测散点](./figures/prediction/rls_energy_window_prediction_scatter.svg)

来源：[window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)。横轴为实际功率或能耗，纵轴为预测值；虚线为理想一致线。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 14. RLS窗口能耗残差分布

![RLS窗口能耗残差分布](./figures/prediction/rls_energy_window_residual_histogram.svg)

来源：[window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)。横轴为预测值减实际值，纵轴为样本或窗口频数。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 15. 1秒窗口能耗预测散点

![1秒窗口能耗预测散点](./figures/prediction/second_energy_prediction_scatter.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴实际能耗Wh/预测减实际Wh，纵轴预测能耗Wh/频数；这里是0.2s时间步，非1s窗口。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 16. 1秒窗口能耗残差分布

![1秒窗口能耗残差分布](./figures/prediction/second_energy_residual_histogram.svg)

来源：[test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)。横轴实际能耗Wh/预测减实际Wh，纵轴预测能耗Wh/频数；这里是0.2s时间步，非1s窗口。

TCN/RLS采样功率WAPE=6.392%/4.972%；散点最多固定seed抽12000点，指标使用全部测试点。

解释范围：时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。

### 17. TCN基线与RLS校正指标对比

![TCN基线与RLS校正指标对比](./figures/results/evaluation_metrics.svg)

来源：[evaluation_4.1.csv](./model/evaluation_4.1.csv)。坐标轴按图中中文单位标注，颜色区分TCN基线、RLS修正和真实值。

本机TCN/RLS测试任务WAPE分别为3.716%/0.528%。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 18. 测试flight实际与预测总能耗

![测试flight实际与预测总能耗](./figures/results/flight_energy_actual_vs_predicted.svg)

来源：[flight_energy_summary_4.1.csv](./model/flight_energy_summary_4.1.csv)。横轴为测试flight编号，纵轴为总能耗或预测误差（Wh）。

本机TCN/RLS测试任务WAPE分别为3.716%/0.528%。 实际任务能量范围0.002至45.747Wh；阴影是任务前TCN区间。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 19. 测试flight总能耗误差

![测试flight总能耗误差](./figures/results/flight_energy_error.svg)

来源：[flight_energy_summary_4.1.csv](./model/flight_energy_summary_4.1.csv)。横轴为测试flight编号，纵轴为总能耗或预测误差（Wh）。

本机TCN/RLS测试任务WAPE分别为3.716%/0.528%。 实际任务能量范围0.002至45.747Wh；阴影是任务前TCN区间。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 20. 风速、载荷与任务时长分层误差

![风速、载荷与任务时长分层误差](./figures/results/input_stratified_errors.svg)

来源：[interval_stratified_evaluation_4.1.csv](./model/interval_stratified_evaluation_4.1.csv)。横轴任务输入分箱及测试flight数n；纵轴各分箱TCN/RLS任务能耗WAPE%。

风速、载荷和任务长度均按任务输入分层，分箱样本数直接显示在图中；空分箱不画。

解释范围：分箱数量不均，少数flight的高低误差不代表稳定总体规律。

### 21. 整任务区间的进度分层评价

![整任务区间的进度分层评价](./figures/results/interval_progress.svg)

来源：[interval_stages_4.1.csv](./model/interval_stages_4.1.csv)。横轴0/25/50/75%任务进度；纵轴覆盖率%、平均宽度Wh、区间评分Wh；每flight每阶段计一次。

0%进度覆盖100.00%/宽度9.714Wh；25%进度覆盖100.00%/宽度37.556Wh；50%进度覆盖100.00%/宽度26.574Wh；75%进度覆盖100.00%/宽度12.407Wh。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 22. 多航线计划状态切换

![多航线计划状态切换](./figures/results/planned_state_transitions.svg)

来源：[planned_state_transitions_4.1.csv](./model/planned_state_transitions_4.1.csv)。每个子图横轴为任务相对时间（s），纵轴为0/1/2状态，分别表示停机、仅电机运行、飞行。

按本机各场景的代表flight展示0/1/2状态；切换数量来自同一代表任务。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 23. 真实功率分箱MAE

![真实功率分箱MAE](./figures/results/power_bin_mae.svg)

来源：[power_bin_evaluation_4.1.csv](./model/power_bin_evaluation_4.1.csv)。横轴为真实功率区间，纵轴为功率MAE（W）。

最高MAE分箱为450-600W，MAE=196.866W，包含1个采样点。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 24. RLS反馈窗更新密度

![RLS反馈窗更新密度](./figures/results/rls_energy_window_count_comparison.svg)

来源：[rls_energy_window_comparison_4.1.csv](./model/rls_energy_window_comparison_4.1.csv)。横轴为RLS反馈窗长度（s），纵轴为WAPE、误差、决定系数或窗口数量，具体编码见图例。

1/2/5/10/20s为固定参数下的反馈频率敏感性回放，主流程仍使用1s。

解释范围：其余反馈窗未重新选参或校准区间，误差比较不能用作区间覆盖保证或测试集选参。

### 25. RLS反馈窗能耗指标

![RLS反馈窗能耗指标](./figures/results/rls_energy_window_energy_metrics.svg)

来源：[rls_energy_window_comparison_4.1.csv](./model/rls_energy_window_comparison_4.1.csv)。横轴为RLS反馈窗长度（s），纵轴为WAPE、误差、决定系数或窗口数量，具体编码见图例。

1/2/5/10/20s为固定参数下的反馈频率敏感性回放，主流程仍使用1s。

解释范围：其余反馈窗未重新选参或校准区间，误差比较不能用作区间覆盖保证或测试集选参。

### 26. RLS反馈窗长度误差对比

![RLS反馈窗长度误差对比](./figures/results/rls_energy_window_error_comparison.svg)

来源：[rls_energy_window_comparison_4.1.csv](./model/rls_energy_window_comparison_4.1.csv)。横轴为RLS反馈窗长度（s），纵轴为WAPE、误差、决定系数或窗口数量，具体编码见图例。

1/2/5/10/20s为固定参数下的反馈频率敏感性回放，主流程仍使用1s。

解释范围：其余反馈窗未重新选参或校准区间，误差比较不能用作区间覆盖保证或测试集选参。

### 27. RLS参数网格验证分数

![RLS参数网格验证分数](./figures/results/rls_grid_scores_4.1.svg)

来源：[rls_tuning_4.1.csv](./rls/rls_tuning_4.1.csv)。横轴为遗忘因子，纵轴为初始协方差，颜色和单元格数值为验证flight能耗WAPE（%）。

49组中最优遗忘因子0.98、初始协方差1，selection任务WAPE=0.542%。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 28. 测试任务实际与预测能耗

![测试任务实际与预测能耗](./figures/task_energy.svg)

来源：[flights_4.1.csv](./model/flights_4.1.csv)。横轴epoch/测试flight；纵轴分别为SmoothL1/任务能耗Wh；图例区分训练/selection或实际/TCN/RLS。

本机TCN/RLS测试任务WAPE分别为3.716%/0.528%。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 29. TCN候选窗口多尺度验证误差

![TCN候选窗口多尺度验证误差](./figures/training/candidate_validation_wape.svg)

来源：[tcn_sma_window_tuning_4.1.csv](./model/tcn_sma_window_tuning_4.1.csv)。横轴为TCN时间窗候选（s），纵轴为验证误差或综合选择分数。

32组候选，每组20轮；最优TCN=5s，SMA=5s，分数=8.3448，任务WAPE=2.858%。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 30. TCN候选窗口综合排序

![TCN候选窗口综合排序](./figures/training/hyperparameter_ranking.svg)

来源：[tcn_sma_window_tuning_4.1.csv](./model/tcn_sma_window_tuning_4.1.csv)。横轴为TCN时间窗候选（s），纵轴为验证误差或综合选择分数。

32组候选，每组20轮；最优TCN=5s，SMA=5s，分数=8.3448，任务WAPE=2.858%。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 31. TCN×SMA联合窗口热力图

![TCN×SMA联合窗口热力图](./figures/training/joint_tcn_selection_score.svg)

来源：[tcn_sma_window_tuning_4.1.csv](./model/tcn_sma_window_tuning_4.1.csv)。横轴TCN窗口s，纵轴SMA窗口s；颜色/格内数字为selection综合分数或任务WAPE%。

32组候选，每组20轮；最优TCN=5s，SMA=5s，分数=8.3448，任务WAPE=2.858%。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 32. TCN×SMA联合窗口热力图

![TCN×SMA联合窗口热力图](./figures/training/joint_val_tcn_flight_energy_wape.svg)

来源：[tcn_sma_window_tuning_4.1.csv](./model/tcn_sma_window_tuning_4.1.csv)。横轴TCN窗口s，纵轴SMA窗口s；颜色/格内数字为selection综合分数或任务WAPE%。

32组候选，每组20轮；最优TCN=5s，SMA=5s，分数=8.3448，任务WAPE=2.858%。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 33. 正式训练学习率变化

![正式训练学习率变化](./figures/training/learning_rate_schedule.svg)

来源：[training_log_4.1.csv](./model/training_log_4.1.csv)。横轴为epoch，纵轴为AdamW学习率。

正式训练80轮，最低selection损失0.048968出现在第19轮；末轮损失0.052416。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 34. 正式TCN训练与验证损失

![正式TCN训练与验证损失](./figures/training/loss_curve_4.1.svg)

来源：[training_log_4.1.csv](./model/training_log_4.1.csv)。横轴为正式训练epoch，纵轴为标准化功率SmoothL1；两条曲线表示训练集和selection集。

正式训练80轮，最低selection损失0.048968出现在第19轮；末轮损失0.052416。

解释范围：搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。

### 35. 独立模型训练与选择损失

![独立模型训练与选择损失](./figures/training.svg)

来源：[training_log_4.1.csv](./model/training_log_4.1.csv)。横轴epoch/测试flight；纵轴分别为SmoothL1/任务能耗Wh；图例区分训练/selection或实际/TCN/RLS。

本机TCN/RLS测试任务WAPE分别为3.716%/0.528%。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 36. Flight 10049 RLS参数轨迹

![Flight 10049 RLS参数轨迹](./rls/flight_10049_rls_parameter_trace.svg)

来源：[rls_parameter_trace_4.1.csv](./rls/rls_parameter_trace_4.1.csv)。横轴为完整RLS更新窗口编号，纵轴分别为偏置（Wh/窗口）和缩放系数。

完整窗口共7868次更新，偏置范围-0.03198至0.04973Wh/窗，缩放范围0.2547至1.6644。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 37. Flight 10057 RLS参数轨迹

![Flight 10057 RLS参数轨迹](./rls/flight_10057_rls_parameter_trace.svg)

来源：[rls_parameter_trace_4.1.csv](./rls/rls_parameter_trace_4.1.csv)。横轴为完整RLS更新窗口编号，纵轴分别为偏置（Wh/窗口）和缩放系数。

完整窗口共7868次更新，偏置范围-0.03198至0.04973Wh/窗，缩放范围0.2547至1.6644。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 38. Flight 10069 RLS参数轨迹

![Flight 10069 RLS参数轨迹](./rls/flight_10069_rls_parameter_trace.svg)

来源：[rls_parameter_trace_4.1.csv](./rls/rls_parameter_trace_4.1.csv)。横轴为完整RLS更新窗口编号，纵轴分别为偏置（Wh/窗口）和缩放系数。

完整窗口共7868次更新，偏置范围-0.03198至0.04973Wh/窗，缩放范围0.2547至1.6644。

解释范围：只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。

### 39. 未来任务能耗在线校正

![未来任务能耗在线校正](./rls/rls_future_energy_correction_4.1.gif)

来源：[rls_future_correction_trace_4.1.csv](./rls/rls_future_correction_trace_4.1.csv)。横轴为已完成的1 s窗口数；纵轴分别表示最终能耗预测/实际值（Wh）和区间宽度/绝对误差（Wh）。

固定中位时长代表flight=10065.0；初始/最终区间宽度10.348/0.023Wh。

解释范围：代表任务按时长选取，不保证误差或宽度单调下降；完成时归零是全部实耗已知的边界条件。

### 40. 未来任务能耗在线校正

![未来任务能耗在线校正](./rls/rls_future_energy_correction_4.1.svg)

来源：[rls_future_correction_trace_4.1.csv](./rls/rls_future_correction_trace_4.1.csv)。坐标轴按图中中文单位标注，颜色区分TCN基线、RLS修正和真实值。

固定中位时长代表flight=10065.0；初始/最终区间宽度10.348/0.023Wh。

解释范围：代表任务按时长选取，不保证误差或宽度单调下降；完成时归零是全部实耗已知的边界条件。

### 41. 八套代表飞行轨迹与累计能耗总览

![八套代表飞行轨迹与累计能耗总览](./routes/all_routes_trajectory_energy.svg)

来源：[route_products_summary_4.1.json](./routes/route_products_summary_4.1.json)。左图为ENU三维规划轨迹（m）；右图横轴为任务相对时间（s），纵轴为累计能耗（Wh）。

共8套真实flight，所属场景和train/val/test标签见各路线摘要；能量为实际/TCN/RLS累计值。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 42. Flight 10058 规划轨迹动态追踪

![Flight 10058 规划轨迹动态追踪](./routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.gif)

来源：[flight_10058_planning_aligned.csv](./routes/route_FAVS/flight_10058/flight_10058_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10058，场景=FAVS，分区=val，时长589.6s；实际/TCN/RLS能量为36.148/37.648/36.362Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 43. Flight 10058 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.html)

来源：[flight_10058_planning_aligned.csv](./routes/route_FAVS/flight_10058/flight_10058_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10058，场景=FAVS，分区=val，时长589.6s；实际/TCN/RLS能量为36.148/37.648/36.362Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 44. Flight 10058 功率与累计能耗

![Flight 10058 功率与累计能耗](./routes/route_FAVS/flight_10058/flight_10058_power_energy.svg)

来源：[flight_10058_planning_aligned.csv](./routes/route_FAVS/flight_10058/flight_10058_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10058，场景=FAVS，分区=val，时长589.6s；实际/TCN/RLS能量为36.148/37.648/36.362Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 45. Flight 10044 规划轨迹动态追踪

![Flight 10044 规划轨迹动态追踪](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.gif)

来源：[flight_10044_planning_aligned.csv](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10044，场景=FAVS，分区=train，时长587.4s；实际/TCN/RLS能量为35.839/36.180/35.944Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 46. Flight 10044 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.html)

来源：[flight_10044_planning_aligned.csv](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10044，场景=FAVS，分区=train，时长587.4s；实际/TCN/RLS能量为35.839/36.180/35.944Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 47. Flight 10044 功率与累计能耗

![Flight 10044 功率与累计能耗](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_power_energy.svg)

来源：[flight_10044_planning_aligned.csv](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10044，场景=FAVS，分区=train，时长587.4s；实际/TCN/RLS能量为35.839/36.180/35.944Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 48. Flight 10045 规划轨迹动态追踪

![Flight 10045 规划轨迹动态追踪](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.gif)

来源：[flight_10045_planning_aligned.csv](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10045，场景=FAVS，分区=train，时长594.0s；实际/TCN/RLS能量为37.166/36.589/37.070Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 49. Flight 10045 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.html)

来源：[flight_10045_planning_aligned.csv](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10045，场景=FAVS，分区=train，时长594.0s；实际/TCN/RLS能量为37.166/36.589/37.070Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 50. Flight 10045 功率与累计能耗

![Flight 10045 功率与累计能耗](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_power_energy.svg)

来源：[flight_10045_planning_aligned.csv](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10045，场景=FAVS，分区=train，时长594.0s；实际/TCN/RLS能量为37.166/36.589/37.070Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 51. Flight 10047 规划轨迹动态追踪

![Flight 10047 规划轨迹动态追踪](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.gif)

来源：[flight_10047_planning_aligned.csv](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10047，场景=FAVS，分区=train，时长582.0s；实际/TCN/RLS能量为36.237/37.035/36.342Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 52. Flight 10047 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.html)

来源：[flight_10047_planning_aligned.csv](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10047，场景=FAVS，分区=train，时长582.0s；实际/TCN/RLS能量为36.237/37.035/36.342Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 53. Flight 10047 功率与累计能耗

![Flight 10047 功率与累计能耗](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_power_energy.svg)

来源：[flight_10047_planning_aligned.csv](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10047，场景=FAVS，分区=train，时长582.0s；实际/TCN/RLS能量为36.237/37.035/36.342Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 54. Flight 10056 规划轨迹动态追踪

![Flight 10056 规划轨迹动态追踪](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.gif)

来源：[flight_10056_planning_aligned.csv](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10056，场景=FAVS，分区=train，时长588.4s；实际/TCN/RLS能量为42.944/43.017/42.953Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 55. Flight 10056 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.html)

来源：[flight_10056_planning_aligned.csv](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10056，场景=FAVS，分区=train，时长588.4s；实际/TCN/RLS能量为42.944/43.017/42.953Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 56. Flight 10056 功率与累计能耗

![Flight 10056 功率与累计能耗](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_power_energy.svg)

来源：[flight_10056_planning_aligned.csv](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10056，场景=FAVS，分区=train，时长588.4s；实际/TCN/RLS能量为42.944/43.017/42.953Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 57. Flight 10062 规划轨迹动态追踪

![Flight 10062 规划轨迹动态追踪](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.gif)

来源：[flight_10062_planning_aligned.csv](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10062，场景=FAVS，分区=train，时长582.6s；实际/TCN/RLS能量为40.972/40.794/40.973Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 58. Flight 10062 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.html)

来源：[flight_10062_planning_aligned.csv](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10062，场景=FAVS，分区=train，时长582.6s；实际/TCN/RLS能量为40.972/40.794/40.973Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 59. Flight 10062 功率与累计能耗

![Flight 10062 功率与累计能耗](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_power_energy.svg)

来源：[flight_10062_planning_aligned.csv](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10062，场景=FAVS，分区=train，时长582.6s；实际/TCN/RLS能量为40.972/40.794/40.973Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 60. Flight 10065 规划轨迹动态追踪

![Flight 10065 规划轨迹动态追踪](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.gif)

来源：[flight_10065_planning_aligned.csv](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10065，场景=FAVS，分区=test，时长583.0s；实际/TCN/RLS能量为38.742/39.032/38.801Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 61. Flight 10065 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.html)

来源：[flight_10065_planning_aligned.csv](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10065，场景=FAVS，分区=test，时长583.0s；实际/TCN/RLS能量为38.742/39.032/38.801Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 62. Flight 10065 功率与累计能耗

![Flight 10065 功率与累计能耗](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_power_energy.svg)

来源：[flight_10065_planning_aligned.csv](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10065，场景=FAVS，分区=test，时长583.0s；实际/TCN/RLS能量为38.742/39.032/38.801Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 63. Flight 10106 规划轨迹动态追踪

![Flight 10106 规划轨迹动态追踪](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.gif)

来源：[flight_10106_planning_aligned.csv](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_aligned.csv)。左图横轴为任务相对时间（s）、纵轴为功率（W）；右图为ENU东/北/上三维位置（m），标记随时间推进。

flight=10106，场景=FAVS，分区=train，时长591.4s；实际/TCN/RLS能量为44.506/43.375/44.508Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 64. Flight 10106 规划轨迹动态追踪

[打开交互路线](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.html)

来源：[flight_10106_planning_aligned.csv](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_aligned.csv)。交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。

flight=10106，场景=FAVS，分区=train，时长591.4s；实际/TCN/RLS能量为44.506/43.375/44.508Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

### 65. Flight 10106 功率与累计能耗

![Flight 10106 功率与累计能耗](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_power_energy.svg)

来源：[flight_10106_planning_aligned.csv](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_aligned.csv)。上下图横轴均为任务相对时间（s）；纵轴分别为功率（W）和累计能耗（Wh）。

flight=10106，场景=FAVS，分区=train，时长591.4s；实际/TCN/RLS能量为44.506/43.375/44.508Wh。

解释范围：参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。

## 完整产物目录

逐采样CSV与日志仅保留本地，复现命令为先evaluate再visualize；权重存储位置见总报告。以下目录由实际文件扫描生成。

|产物|类型/规模|来源与单位|
|---|---|---|
|[figures/custom/custom_cumulative_energy.svg](./figures/custom/custom_cumulative_energy.svg)|svg，52,486字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/custom/custom_power_timeseries.svg](./figures/custom/custom_power_timeseries.svg)|svg，54,638字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/flight_10041_online_interval.svg](./figures/flight_10041_online_interval.svg)|svg，312,379字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/flight_10049_online_interval.svg](./figures/flight_10049_online_interval.svg)|svg，337,336字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10049_power_timeseries.svg](./figures/prediction/flight_10049_power_timeseries.svg)|svg，369,548字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10049_second_energy_timeseries.svg](./figures/prediction/flight_10049_second_energy_timeseries.svg)|svg，128,835字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10057_power_timeseries.svg](./figures/prediction/flight_10057_power_timeseries.svg)|svg，358,556字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10057_second_energy_timeseries.svg](./figures/prediction/flight_10057_second_energy_timeseries.svg)|svg，127,193字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10069_power_timeseries.svg](./figures/prediction/flight_10069_power_timeseries.svg)|svg，391,981字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/flight_10069_second_energy_timeseries.svg](./figures/prediction/flight_10069_second_energy_timeseries.svg)|svg，139,568字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/power_prediction_scatter.svg](./figures/prediction/power_prediction_scatter.svg)|svg，1,808,899字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/power_residual_histogram.svg](./figures/prediction/power_residual_histogram.svg)|svg，57,613字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/rls_energy_window_prediction_scatter.svg](./figures/prediction/rls_energy_window_prediction_scatter.svg)|svg，1,223,865字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/rls_energy_window_residual_histogram.svg](./figures/prediction/rls_energy_window_residual_histogram.svg)|svg，66,766字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/second_energy_prediction_scatter.svg](./figures/prediction/second_energy_prediction_scatter.svg)|svg，1,808,633字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/prediction/second_energy_residual_histogram.svg](./figures/prediction/second_energy_residual_histogram.svg)|svg，61,854字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/evaluation_metrics.svg](./figures/results/evaluation_metrics.svg)|svg，44,755字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/flight_energy_actual_vs_predicted.svg](./figures/results/flight_energy_actual_vs_predicted.svg)|svg，67,248字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/flight_energy_error.svg](./figures/results/flight_energy_error.svg)|svg，54,386字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/input_stratified_errors.svg](./figures/results/input_stratified_errors.svg)|svg，73,948字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/interval_progress.svg](./figures/results/interval_progress.svg)|svg，55,458字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/planned_state_transitions.svg](./figures/results/planned_state_transitions.svg)|svg，51,056字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/power_bin_mae.svg](./figures/results/power_bin_mae.svg)|svg，40,332字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/rls_energy_window_count_comparison.svg](./figures/results/rls_energy_window_count_comparison.svg)|svg，47,873字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/rls_energy_window_energy_metrics.svg](./figures/results/rls_energy_window_energy_metrics.svg)|svg，79,321字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/rls_energy_window_error_comparison.svg](./figures/results/rls_energy_window_error_comparison.svg)|svg，48,075字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/results/rls_grid_scores_4.1.svg](./figures/results/rls_grid_scores_4.1.svg)|svg，92,008字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/task_energy.svg](./figures/task_energy.svg)|svg，42,850字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/candidate_validation_wape.svg](./figures/training/candidate_validation_wape.svg)|svg，59,969字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/hyperparameter_ranking.svg](./figures/training/hyperparameter_ranking.svg)|svg，113,759字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/joint_tcn_selection_score.svg](./figures/training/joint_tcn_selection_score.svg)|svg，59,818字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/joint_val_tcn_flight_energy_wape.svg](./figures/training/joint_val_tcn_flight_energy_wape.svg)|svg，59,106字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/learning_rate_schedule.svg](./figures/training/learning_rate_schedule.svg)|svg，47,101字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training/loss_curve_4.1.svg](./figures/training/loss_curve_4.1.svg)|svg，43,658字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[figures/training.svg](./figures/training.svg)|svg，49,398字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[logs/terminal_4.1.log](./logs/terminal_4.1.log)|log，22,657字节|阶段开始结束时间、候选搜索与训练/评价/可视化摘要，UTF-8|
|[model/evaluation_4.1.csv](./model/evaluation_4.1.csv)|csv，7,343字节|详细评估汇总；测试功率W/窗口与任务Wh误差、WAPE%、R²及覆盖率%|
|[model/evaluation_4.1.json](./model/evaluation_4.1.json)|json，1,876字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[model/flight_energy_summary_4.1.csv](./model/flight_energy_summary_4.1.csv)|csv，2,382字节|测试预测按flight积分；实际/TCN/RLS任务Wh与任务前TCN上下界Wh、输入画像|
|[model/flights_4.1.csv](./model/flights_4.1.csv)|csv，1,629字节|正式simulate_uav逐任务实耗/TCN/RLS能量Wh及完整反馈次数|
|[model/generalization_evaluation_4.1.csv](./model/generalization_evaluation_4.1.csv)|csv，6,170字节|按本机训练输入支持范围区分范围内/外；flight数、任务WAPE%、MAE/宽度Wh、TCN覆盖%|
|[model/interval_stages_4.1.csv](./model/interval_stages_4.1.csv)|csv，292字节|正式trace按0/25/50/75%任务进度、每flight一次的覆盖%、宽度/评分Wh|
|[model/interval_stratified_evaluation_4.1.csv](./model/interval_stratified_evaluation_4.1.csv)|csv，10,154字节|按风速m/s、风向扇区、载荷g、任务时长s分箱；测试任务WAPE%、覆盖%、宽度Wh|
|[model/planned_state_transitions_4.1.csv](./model/planned_state_transitions_4.1.csv)|csv，140字节|各场景代表任务的0/1/2状态行数与真实切换次数；由合并表筛本机后计算|
|[model/power_bin_evaluation_4.1.csv](./model/power_bin_evaluation_4.1.csv)|csv，607字节|按真实功率W区间分箱；样本数、MAE/RMSE W及WAPE%|
|[model/remaining_task_evaluation_4.1.csv](./model/remaining_task_evaluation_4.1.csv)|csv，1,559字节|详细修正轨迹按剩余窗数分层；覆盖%、宽度/误差Wh与形态参考|
|[model/rich_evaluation_4.1.json](./model/rich_evaluation_4.1.json)|json，8,820字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[model/rls_energy_window_comparison_4.1.csv](./model/rls_energy_window_comparison_4.1.csv)|csv，5,540字节|固定参数下1/2/5/10/20s反馈回放；validation/test点误差与R²、窗口数，不参与选参|
|[model/rls_energy_window_comparison_4.1.json](./model/rls_energy_window_comparison_4.1.json)|json，18,369字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[model/rls_energy_window_comparison_by_flight_4.1.csv](./model/rls_energy_window_comparison_by_flight_4.1.csv)|csv，31,602字节|同一敏感性回放逐flight能量Wh、误差Wh/%、完整反馈次数|
|[model/rls_energy_window_evaluation_4.1.csv](./model/rls_energy_window_evaluation_4.1.csv)|csv，11,152,657字节|同一敏感性回放逐窗口实际/TCN/RLS能量Wh及误差、完整窗标识|
|[model/route_energy_summary_4.1.csv](./model/route_energy_summary_4.1.csv)|csv，354字节|测试flight按场景聚合的能量Wh、净偏差Wh；聚合相消后相对偏差不等同逐flight WAPE|
|[model/run_metadata_4.1.json](./model/run_metadata_4.1.json)|json，2,297字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[model/samples_4.1.csv](./model/samples_4.1.csv)|csv，2,451,166字节|正式simulate_uav逐0.2s时间s、实际/TCN/RLS功率W|
|[model/tcn_sma_window_tuning_4.1.csv](./model/tcn_sma_window_tuning_4.1.csv)|csv，5,413字节|32组TCN/SMA窗口s、20轮预算、selection功率/1s/任务WAPE%及综合分数|
|[model/tcn_vs_rls_summary_4.1.csv](./model/tcn_vs_rls_summary_4.1.csv)|csv，216字节|详细评价提取的TCN/RLS采样功率、1s窗口与任务WAPE%|
|[model/trace_4.1.csv](./model/trace_4.1.csv)|csv，4,523,206字节|每次反馈前后整任务终值Wh、四方差Wh²、残差Wh、剩余窗数与参数|
|[model/training_log_4.1.csv](./model/training_log_4.1.csv)|csv，63,196字节|训练/selection逐轮SmoothL1、学习率与实际轮次；来自各候选和正式训练日志|
|[model/uncertainty_model_4.1.json](./model/uncertainty_model_4.1.json)|json，1,370字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[model/window_energy_summary_4.1.csv](./model/window_energy_summary_4.1.csv)|csv，1,540,523字节|测试预测按1s分窗；实际/TCN/RLS窗口Wh、边界Wh、完整/尾窗标识|
|[model/windows_4.1.csv](./model/windows_4.1.csv)|csv，1,047,153字节|正式simulate_uav观测前窗口能量Wh和区间Wh、完整窗标识|
|[predictions/all_route_predictions_4.1.csv](./predictions/all_route_predictions_4.1.csv)|csv，132,823,875字节|train/val/test合并后逐采样回放，用于选取8套路线；保留split，非独立测试指标|
|[predictions/test_predictions_4.1.csv](./predictions/test_predictions_4.1.csv)|csv，23,719,947字节|测试输入及实际/TCN/RLS逐采样功率W、0.2s能量Wh和窗口分配边界|
|[rls/flight_10049_rls_parameter_trace.svg](./rls/flight_10049_rls_parameter_trace.svg)|svg，81,189字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[rls/flight_10057_rls_parameter_trace.svg](./rls/flight_10057_rls_parameter_trace.svg)|svg，95,591字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[rls/flight_10069_rls_parameter_trace.svg](./rls/flight_10069_rls_parameter_trace.svg)|svg，88,399字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[rls/rls_future_correction_summary_4.1.json](./rls/rls_future_correction_summary_4.1.json)|json，1,596字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[rls/rls_future_correction_trace_4.1.csv](./rls/rls_future_correction_trace_4.1.csv)|csv，4,743,153字节|详细评估测试轨迹；观测后剩余及终值能量/边界Wh、参数与形态诊断|
|[rls/rls_future_energy_correction_4.1.gif](./rls/rls_future_energy_correction_4.1.gif)|gif，2,573,864字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[rls/rls_future_energy_correction_4.1.svg](./rls/rls_future_energy_correction_4.1.svg)|svg，352,966字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[rls/rls_interval_calibration_4.1.json](./rls/rls_interval_calibration_4.1.json)|json，931字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[rls/rls_parameter_statistics_4.1.csv](./rls/rls_parameter_statistics_4.1.csv)|csv，128字节|上述参数轨迹按route聚合；更新次数、平均偏置Wh/窗及末状态缩放|
|[rls/rls_parameter_summary_4.1.json](./rls/rls_parameter_summary_4.1.json)|json，579字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[rls/rls_parameter_trace_4.1.csv](./rls/rls_parameter_trace_4.1.csv)|csv，3,159,095字节|测试完整反馈窗后的二维RLS参数；偏置Wh/窗、缩放无量纲、协方差与残差|
|[rls/rls_tuning_4.1.csv](./rls/rls_tuning_4.1.csv)|csv，1,480字节|selection上7×7 RLS参数回放的完整flight能量WAPE%|
|[routes/all_routes_trajectory_energy.svg](./routes/all_routes_trajectory_energy.svg)|svg，407,608字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS/flight_10058/flight_10058_planning_aligned.csv](./routes/route_FAVS/flight_10058/flight_10058_planning_aligned.csv)|csv，2,557,991字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.gif](./routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.gif)|gif，19,327,937字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.html](./routes/route_FAVS/flight_10058/flight_10058_planning_trajectory.html)|html，5,360,151字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS/flight_10058/flight_10058_power_energy.svg](./routes/route_FAVS/flight_10058/flight_10058_power_energy.svg)|svg，527,463字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS/flight_10058/flight_10058_summary.json](./routes/route_FAVS/flight_10058/flight_10058_summary.json)|json，1,417字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_aligned.csv](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_aligned.csv)|csv，2,484,964字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.gif](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.gif)|gif，23,168,932字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.html](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_planning_trajectory.html)|html，5,367,564字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10044/flight_10044/flight_10044_power_energy.svg](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_power_energy.svg)|svg，525,460字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10044/flight_10044/flight_10044_summary.json](./routes/route_FAVS_flight_10044/flight_10044/flight_10044_summary.json)|json，1,498字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_aligned.csv](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_aligned.csv)|csv，2,520,803字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.gif](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.gif)|gif，25,274,781字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.html](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_planning_trajectory.html)|html，5,355,600字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10045/flight_10045/flight_10045_power_energy.svg](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_power_energy.svg)|svg，528,885字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10045/flight_10045/flight_10045_summary.json](./routes/route_FAVS_flight_10045/flight_10045/flight_10045_summary.json)|json，1,496字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_aligned.csv](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_aligned.csv)|csv，2,487,355字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.gif](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.gif)|gif，24,728,792字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.html](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_planning_trajectory.html)|html，5,359,005字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10047/flight_10047/flight_10047_power_energy.svg](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_power_energy.svg)|svg，524,302字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10047/flight_10047/flight_10047_summary.json](./routes/route_FAVS_flight_10047/flight_10047/flight_10047_summary.json)|json，1,497字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_aligned.csv](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_aligned.csv)|csv，2,495,445字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.gif](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.gif)|gif，21,980,190字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.html](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_planning_trajectory.html)|html，5,325,281字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10056/flight_10056/flight_10056_power_energy.svg](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_power_energy.svg)|svg，569,687字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10056/flight_10056/flight_10056_summary.json](./routes/route_FAVS_flight_10056/flight_10056/flight_10056_summary.json)|json，1,496字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_aligned.csv](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_aligned.csv)|csv，2,505,398字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.gif](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.gif)|gif，11,417,138字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.html](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_planning_trajectory.html)|html，5,351,880字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10062/flight_10062/flight_10062_power_energy.svg](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_power_energy.svg)|svg，521,242字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10062/flight_10062/flight_10062_summary.json](./routes/route_FAVS_flight_10062/flight_10062/flight_10062_summary.json)|json，1,497字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_aligned.csv](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_aligned.csv)|csv，2,451,453字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.gif](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.gif)|gif，13,406,410字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.html](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_planning_trajectory.html)|html，5,339,363字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10065/flight_10065/flight_10065_power_energy.svg](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_power_energy.svg)|svg，530,061字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10065/flight_10065/flight_10065_summary.json](./routes/route_FAVS_flight_10065/flight_10065/flight_10065_summary.json)|json，1,497字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_aligned.csv](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_aligned.csv)|csv，2,502,617字节|对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS|
|[routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.gif](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.gif)|gif，24,259,279字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.html](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_planning_trajectory.html)|html，5,332,708字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10106/flight_10106/flight_10106_power_energy.svg](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_power_energy.svg)|svg，548,690字节|本节逐图已给出直接来源、坐标单位、实测观察和解释范围|
|[routes/route_FAVS_flight_10106/flight_10106/flight_10106_summary.json](./routes/route_FAVS_flight_10106/flight_10106/flight_10106_summary.json)|json，1,496字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[routes/route_products_summary_4.1.json](./routes/route_products_summary_4.1.json)|json，13,613字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[tasks/demo_candidate_task_4.1.csv](./tasks/demo_candidate_task_4.1.csv)|csv，23,835字节|构造的40s规划路线输入：时间s、位置m、风速m/s、风角rad、载荷g、状态及路由机型|
|[tasks/online_decision_4.1.json](./tasks/online_decision_4.1.json)|json，3,147字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[tasks/online_remaining_prediction_4.1.csv](./tasks/online_remaining_prediction_4.1.csv)|csv，57,699字节|合成路线首窗反馈=基线×1.05后的剩余预测Wh，仅作接口演示|
|[tasks/task_before_prediction_4.1.csv](./tasks/task_before_prediction_4.1.csv)|csv，60,236字节|上述合成路线任务前TCN功率W、能量/累计能量及条件区间Wh；无实测标签|
|[tasks/task_before_summary_4.1.json](./tasks/task_before_summary_4.1.json)|json，1,039字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|
|[visualization_summary_4.1.json](./visualization_summary_4.1.json)|json，25,472字节|本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位|

[机器可读完整目录](./artifact_catalog_4.1.csv)。
