# 实验4.1四架无人机当前算法与输出报告

## 目录

- [A. 数据与模型](#a-数据与模型)
- [B. 在线任务区间更新](#b-在线任务区间更新)
- [C. 当前结果](#c-当前结果)
- [D. 图表与产物](#d-图表与产物)

## A. 数据与模型

合并数据共944079行、452个完整flight。编码1=DJI Matrice 100，2=AMOVFLY Y，3=AMOVFLY R，4=AMOVFLY G。四架无人机共用all/train/val/test数据表，训练前按uav_type筛选；uav_type、flight、route、group_id不进入网络。

每个模型使用9维基础输入与5维因果SMA，共14维。基础输入按time_s、task_duration_s、position_x_m、position_y_m、position_z_m、wind_speed、wind_angle、payload_g、planned顺序排列。SMA包括三轴位置、风速、风角；风角用正余弦圆均值，按单flight从头独立计算。

四模型均为原4.1的PlanningTCN：两个残差块，通道(32,32)，每块两次核3因果卷积、GroupNorm、SiLU、Dropout 0.05，残差相加后ReLU，最后时刻接32→32→1预测头。膨胀率1/2。每机独立搜索TCN窗口0.6/1/2/3/4/5/8/10s与SMA窗口1/2/5/10s，共32组各20轮，再按最优组合正式80轮。AdamW学习率0.0003、权衰减0.0001、batch2048，标准化功率SmoothL1损失，梯度范数裁剪2；保留selection损失最小权重。输入通道由15改为14，其余结构一致。

候选分数为1s窗口能耗WAPE + 0.2×采样功率WAPE + 0.5×整任务能耗WAPE，均在本机selection上计算。每个候选先保留20轮中SmoothL1最低权重，再计算该分数；正式80轮重新初始化训练。固定seed42；不搜索通道、核大小、Dropout和学习率。实际完成数量和最优窗口见本报告训练表。

数据直接读取两类原始源。DJI沿用原4.1完整flight条件留出；AMOVFLY按完整flight和Multi-UAV同时飞行组70%/15%/15%拆分。验证组再固定划分selection/calibration：selection选TCN权重和49组RLS参数；calibration只拟合不确定性和区间倍率。scaler只用该机型训练集。测试数据从未用于选择或校准。

AMOVFLY末尾不足0.2s的原区间能量保留，功率换算为0.2s等效功率，任务轴最长延长不足0.2s；不会把尾区间能量当成完整0.2s实际功率。原始功率非负，源时间梯形积分后对重采样能量校准。风角统一为北向顺时针弧度，位置相对起点。历史位置、风和依赖功率阈值的状态均为实飞代理，结果适用于给定轨迹回放。

### 数据规模

|机型|分区|角色|行数|flight数|
|---|---|---|---:|---:|
|1|test|test|48724|47|
|1|train|train|113766|124|
|1|val|calibration|12709|14|
|1|val|selection|13591|15|
|2|test|test|49218|15|
|2|train|train|217230|71|
|2|val|calibration|29328|9|
|2|val|selection|19505|7|
|3|test|test|32331|11|
|3|train|train|169206|59|
|3|val|calibration|7364|3|
|3|val|selection|11225|4|
|4|test|test|39381|14|
|4|train|train|133262|44|
|4|val|calibration|20859|7|
|4|val|selection|26380|8|

### TCN数据流与优化

每个flight按时间排序，先由本机训练集均值与总体标准差标准化；因果SMA使用该候选窗口，TCN序列只截取当前及过去记录。任务开头不足窗口长度时重复该flight首条，不能借用上一flight。路由字段在张量构建前排除。向量化滑窗只改变构造方式，不改变这些数值和边界。

$$z_{t,j}=\frac{x_{t,j}-\mu_j}{\sigma_j},\qquad \widehat P_t=\max\{0,\mu_P+\sigma_P f_\theta(z_{t-L+1:t})\}$$

其中：$x_{t,j}$为时刻$t$第$j$个规划或SMA输入；$\mu_j,\sigma_j$为本机训练特征均值、标准差，极小标准差置1；$z_{t,j}$为标准化输入；$L$为所选TCN步数；$f_\theta$为参数$\theta$的TCN，输出标准化功率；$\mu_P,\sigma_P$为训练功率均值和标准差；$\widehat P_t$为反标准化后非负功率W。

$$e_t=f_\theta(z_{t-L+1:t})-\frac{P_t-\mu_P}{\sigma_P},\qquad \mathcal L=\frac1n\sum_{t=1}^{n}\begin{cases}\tfrac12e_t^2,&|e_t|<1\\|e_t|-\tfrac12,&|e_t|\ge1\end{cases}$$

其中：$P_t$为监督功率W；$e_t$为标准化残差；$n$为批次样本数；$\mathcal L$为beta=1的SmoothL1损失。每次反向传播后将梯度总范数裁到2，再进行AdamW更新；固定学习率3×10⁻⁴、权衰减10⁻⁴，没有额外能量损失、调度器或预训练。每轮日志为各批次损失的算术均值，末批保留。

$$\widehat E=\sum_{t=1}^{T}\widehat P_t\frac{\Delta t}{3600},\qquad \operatorname{WAPE}(a,b)=100\frac{\sum_i|a_i-b_i|}{\max(\sum_i|a_i|,\varepsilon)}$$

其中：$\widehat E$为任务能量Wh；$T$为任务采样数；$\Delta t=0.2$s；3600为W·s到Wh的换算；$a_i,b_i$为同序实际与预测功率或能量；$\varepsilon$为避免零分母的数值下限。WAPE将短任务和长任务按能量总和加权，另提供逐任务MAE与偏差解释。

## B. 在线任务区间更新

完整1s窗口开始前，以冻结TCN基线及上次RLS状态预测该窗口。实测能量到达后才更新偏置和缩放；已预测窗口不回改。每次使用全部剩余规划基线重新求整段任务终值的中心与上下界。详尽公式、量纲、假设与接口顺序见[在线区间原理](../../online_interval_method.md)。

当前区间由参数协方差、独立残差、相邻正相关残差和持续偏差四部分组成。突变或持续同向残差可扩大区间，稳定低残差与剩余任务缩短可使区间收缩。已耗实测能量仅作平移，任务完成后区间收敛至实测总能量。名义95%为经验预测区间，不是均值参数的置信区间。

区间任务倍率用校准flight的最坏反馈后误差/原始半径分数取有限样本95%秩，再截断为至少1；窗口倍率用完整窗口分数。少量校准flight、时序相关性、RLS状态变化和分布偏移不支持严格覆盖保证。任务前TCN区间与在线RLS区间分别校准，结果分别统计。

## C. 当前结果

每项指标均从当前各无人机evaluation_4.1.json读取；缺失表示该阶段尚未执行。RLS任务WAPE为在各窗观测前给出的预测之和，与反馈后‘实耗+剩余预测’的终值误差不同。反馈后总体覆盖率按时间点加权，另给flight等权和整条轨迹全覆盖率；阶段指标在每个flight最近且不晚于指定进度处取一次，避免长任务主导。

|无人机|TCN功率WAPE%|RLS功率WAPE%|TCN任务WAPE%|RLS任务WAPE%|任务前TCN覆盖%|反馈后覆盖%|反馈后宽度Wh|区间评分Wh|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|无人机1|10.1062|9.2933|3.2519|0.7217|70.2128|96.1724|7.9560|8.2366|
|无人机2|5.5497|4.9349|2.1202|0.2626|100.0000|98.1286|56.2782|56.2782|
|无人机3|8.7717|8.2111|2.9981|1.2108|90.9091|97.0902|29.9372|29.9758|
|无人机4|6.3920|4.9721|3.7157|0.5284|78.5714|98.4363|27.7087|28.7044|

![四机TCN与RLS误差及分阶段区间](./figures/four_uav_comparison.svg)

数据源：[四机误差与覆盖汇总](./four_uav_metrics.csv)、[分阶段区间汇总](./four_uav_interval_stages.csv)。下排每个flight各贡献一次评价；0%为在线RLS先验区间，其余为当前进度之前最后一次反馈后的区间。该先验与任务前TCN条件残差区间分别校准。不同机型能量尺度不同，Wh宽度不宜脱离任务能量直接排名。

|无人机|进度%|flight数|覆盖率%|平均宽度Wh|区间评分Wh|
|---|---:|---:|---:|---:|---:|
|1|0|47|91.489|3.335|4.393|
|1|25|47|100.000|15.492|15.492|
|1|50|47|100.000|7.510|7.510|
|1|75|47|100.000|3.286|3.286|
|2|0|15|100.000|45.593|45.593|
|2|25|15|100.000|92.717|92.717|
|2|50|15|100.000|48.276|48.276|
|2|75|15|100.000|23.384|23.384|
|3|0|11|100.000|12.482|12.482|
|3|25|11|100.000|45.970|45.970|
|3|50|11|100.000|34.447|34.447|
|3|75|11|100.000|17.429|17.429|
|4|0|14|100.000|9.714|9.714|
|4|25|14|100.000|37.556|37.556|
|4|50|14|100.000|26.574|26.574|
|4|75|14|100.000|12.407|12.407|

### 训练与独立校准

|无人机|完成轮数|最佳轮次|选择损失|遗忘因子|初始协方差|校准flight数|任务区间倍率|
|---|---:|---:|---:|---:|---:|---:|---:|
|1|80|47|0.033467|0.96|1.00|14|2.2746|
|2|80|40|0.067392|0.99|4.00|9|20.3640|
|3|80|59|0.073473|0.98|4.00|3|6.4028|
|4|80|19|0.048968|0.98|1.00|7|7.7266|

### 四模型搜索与横向效果比较

|无人机|已完成候选|每候选轮数|最优TCN s|最优SMA s|最优分数|次优差距|
|---|---:|---:|---:|---:|---:|---:|
|1|32|20–20|5|5|10.6135|0.1597663504536495|
|2|32|20–20|1|5|9.7987|0.3453713321925278|
|3|32|20–20|10|1|9.1461|0.06063758020949628|
|4|32|20–20|5|5|8.3448|0.31946669075481005|

|无人机|平均实耗Wh|TCN→RLS任务WAPE变化（降低百分点）|在线宽度/平均实耗%|测试flight数|
|---|---:|---:|---:|---:|
|1|22.511|2.530|35.34|47|
|2|37.699|1.858|149.28|15|
|3|35.988|1.787|83.19|11|
|4|37.020|3.187|74.85|14|

当前TCN任务WAPE最低为无人机2（2.120%），RLS最低为无人机2（0.263%）。RLS相对变化：无人机1降低2.530个百分点；无人机2降低1.858个百分点；无人机3降低1.787个百分点；无人机4降低3.187个百分点，负值表示退化。
四个模型结构一致，训练数据、测试场景和样本量不同；误差排名只比较本次各自测试集表现，不能归因为某种机体硬件更好，也不是跨机迁移实验。SMA和TCN窗口由各自selection选择，候选分数的差距不等同统计显著性。
区间同时比较覆盖、宽度和漏覆盖惩罚；宽度/平均实耗仅用于量纲归一化，不能消除场景分布差异。小测试集的单个flight会显著改变覆盖百分比，单次划分不能给出排名置信度。

反馈后平均区间宽度：无人机1为7.96 Wh、无人机2为56.28 Wh、无人机3为29.94 Wh、无人机4为27.71 Wh。部分时刻较保守，不能只凭覆盖率判断实用性。校准flight数较少（无人机2只有9个、无人机3只有3个、无人机4只有7个），且部分机型任务前TCN覆盖低于95%；分布差异和校准样本不足均需在后续独立任务上检查。当前指标是冻结测试回放结果，不能视为部署覆盖承诺。

## D. 图表与产物

### 无人机1

无人机1-DJI-Matrice-100：47个测试flight，TCN任务WAPE 3.252%，RLS任务WAPE 0.722%。反馈后时间点覆盖96.172%，flight等权覆盖96.124%，整条轨迹全覆盖46.809%；平均宽度7.956 Wh。

本机全部图表与独立分析：[无人机1详细报告](./uav1/outreadme.md)。包含48张SVG、9个GIF、8个交互HTML；逐图给出源表、坐标单位、数值观察与限制。
完整目录：[artifact_catalog_4.1.csv](./uav1/artifact_catalog_4.1.csv)。8套路线按真实场景及分区标注，属于跨分区回放展示。

![无人机1 flight_1_online_interval](./uav1/figures/flight_1_online_interval.svg)

数据源：uav1/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机1 flight_5_online_interval](./uav1/figures/flight_5_online_interval.svg)

数据源：uav1/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机1 task_energy](./uav1/figures/task_energy.svg)

数据源：uav1/model/flights_4.1.csv。
横轴测试flight顺序，纵轴Wh；实际、TCN、因果在线RLS三条曲线用于比较每条任务的能量误差，不能代表区间质量。

![无人机1 training](./uav1/figures/training.svg)

数据源：uav1/model/training_log_4.1.csv。
横轴训练轮次，纵轴标准化SmoothL1；两条曲线对应独立训练与选择分区。最低选择损失决定保存权重，完整轮数以日志为准。

指标与参数：[evaluation_4.1.json](./uav1/model/evaluation_4.1.json)。
阶段覆盖：[interval_stages_4.1.csv](./uav1/model/interval_stages_4.1.csv)。
逐窗口、逐任务与完整区间更新轨迹：[model目录](./uav1/model)。

### 无人机2

无人机2-AMOVFLY-Y：15个测试flight，TCN任务WAPE 2.120%，RLS任务WAPE 0.263%。反馈后时间点覆盖98.129%，flight等权覆盖98.222%，整条轨迹全覆盖73.333%；平均宽度56.278 Wh。

本机全部图表与独立分析：[无人机2详细报告](./uav2/outreadme.md)。包含48张SVG、9个GIF、8个交互HTML；逐图给出源表、坐标单位、数值观察与限制。
完整目录：[artifact_catalog_4.1.csv](./uav2/artifact_catalog_4.1.csv)。8套路线按真实场景及分区标注，属于跨分区回放展示。

![无人机2 flight_10015_online_interval](./uav2/figures/flight_10015_online_interval.svg)

数据源：uav2/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机2 flight_10018_online_interval](./uav2/figures/flight_10018_online_interval.svg)

数据源：uav2/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机2 task_energy](./uav2/figures/task_energy.svg)

数据源：uav2/model/flights_4.1.csv。
横轴测试flight顺序，纵轴Wh；实际、TCN、因果在线RLS三条曲线用于比较每条任务的能量误差，不能代表区间质量。

![无人机2 training](./uav2/figures/training.svg)

数据源：uav2/model/training_log_4.1.csv。
横轴训练轮次，纵轴标准化SmoothL1；两条曲线对应独立训练与选择分区。最低选择损失决定保存权重，完整轮数以日志为准。

指标与参数：[evaluation_4.1.json](./uav2/model/evaluation_4.1.json)。
阶段覆盖：[interval_stages_4.1.csv](./uav2/model/interval_stages_4.1.csv)。
逐窗口、逐任务与完整区间更新轨迹：[model目录](./uav2/model)。

### 无人机3

无人机3-AMOVFLY-R：11个测试flight，TCN任务WAPE 2.998%，RLS任务WAPE 1.211%。反馈后时间点覆盖97.090%，flight等权覆盖97.265%，整条轨迹全覆盖54.545%；平均宽度29.937 Wh。

本机全部图表与独立分析：[无人机3详细报告](./uav3/outreadme.md)。包含48张SVG、9个GIF、8个交互HTML；逐图给出源表、坐标单位、数值观察与限制。
完整目录：[artifact_catalog_4.1.csv](./uav3/artifact_catalog_4.1.csv)。8套路线按真实场景及分区标注，属于跨分区回放展示。

![无人机3 flight_10116_online_interval](./uav3/figures/flight_10116_online_interval.svg)

数据源：uav3/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机3 flight_10121_online_interval](./uav3/figures/flight_10121_online_interval.svg)

数据源：uav3/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机3 task_energy](./uav3/figures/task_energy.svg)

数据源：uav3/model/flights_4.1.csv。
横轴测试flight顺序，纵轴Wh；实际、TCN、因果在线RLS三条曲线用于比较每条任务的能量误差，不能代表区间质量。

![无人机3 training](./uav3/figures/training.svg)

数据源：uav3/model/training_log_4.1.csv。
横轴训练轮次，纵轴标准化SmoothL1；两条曲线对应独立训练与选择分区。最低选择损失决定保存权重，完整轮数以日志为准。

指标与参数：[evaluation_4.1.json](./uav3/model/evaluation_4.1.json)。
阶段覆盖：[interval_stages_4.1.csv](./uav3/model/interval_stages_4.1.csv)。
逐窗口、逐任务与完整区间更新轨迹：[model目录](./uav3/model)。

### 无人机4

无人机4-AMOVFLY-G：14个测试flight，TCN任务WAPE 3.716%，RLS任务WAPE 0.528%。反馈后时间点覆盖98.436%，flight等权覆盖98.709%，整条轨迹全覆盖57.143%；平均宽度27.709 Wh。

本机全部图表与独立分析：[无人机4详细报告](./uav4/outreadme.md)。包含48张SVG、9个GIF、8个交互HTML；逐图给出源表、坐标单位、数值观察与限制。
完整目录：[artifact_catalog_4.1.csv](./uav4/artifact_catalog_4.1.csv)。8套路线按真实场景及分区标注，属于跨分区回放展示。

![无人机4 flight_10041_online_interval](./uav4/figures/flight_10041_online_interval.svg)

数据源：uav4/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机4 flight_10049_online_interval](./uav4/figures/flight_10049_online_interval.svg)

数据源：uav4/model/trace_4.1.csv、samples_4.1.csv。
上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。

![无人机4 task_energy](./uav4/figures/task_energy.svg)

数据源：uav4/model/flights_4.1.csv。
横轴测试flight顺序，纵轴Wh；实际、TCN、因果在线RLS三条曲线用于比较每条任务的能量误差，不能代表区间质量。

![无人机4 training](./uav4/figures/training.svg)

数据源：uav4/model/training_log_4.1.csv。
横轴训练轮次，纵轴标准化SmoothL1；两条曲线对应独立训练与选择分区。最低选择损失决定保存权重，完整轮数以日志为准。

指标与参数：[evaluation_4.1.json](./uav4/model/evaluation_4.1.json)。
阶段覆盖：[interval_stages_4.1.csv](./uav4/model/interval_stages_4.1.csv)。
逐窗口、逐任务与完整区间更新轨迹：[model目录](./uav4/model)。

### 产物清单

N表示机型1–4。大逐采样表保留本地，报告引用的完整轨迹可通过evaluate重建；轻量摘要、源审计、指纹和SVG可纳入版本管理。

|路径|来源、单位与用途|
|---|---|
|`four_uav_metrics.csv`|四机evaluation汇总；WAPE/覆盖为%、宽度/区间评分为Wh|
|`four_uav_interval_stages.csv`|0/25/50/75%进度，每flight一次的覆盖%、宽度Wh、评分Wh|
|`comparison_evidence_4.1.json`|清理前提取的上一版搜索/训练/校准数据，以及源码语法树对照|
|`legacy_cleanup_4.1.json`|历史产物删除范围、文件数/字节数、保留数据与模型哈希核验|
|`figures/four_uav_comparison.svg`|上两项汇总的四面板对比|
|`provenance/dataset_summary_4.1.json`|加工表规模、划分、拒收原因及SHA-256快照|
|`provenance/feature_metadata_4.1.json`|字段与机型映射快照|
|`provenance/amovfly_source_audit.csv`|接受源文件的清洗数量、SHA-256和能量守恒审计|
|`provenance/current_source_sha256.json`|生成报告时的源码指纹；不是训练时刻源码的追溯证明|
|`uavN/model/run_metadata_4.1.json`|真实完成轮次、最佳轮次、checkpoint配置、权重/scaler指纹与RLS参数|
|`uavN/model/training_log_4.1.csv`|逐轮训练/选择损失，标准化SmoothL1|
|`uavN/model/evaluation_4.1.json`|功率/任务点误差与多种区间覆盖/宽度/评分|
|`uavN/model/uncertainty_model_4.1.json`|任务前TCN条件残差和任务区间校准参数|
|`uavN/model/interval_stages_4.1.csv`|单机分阶段区间指标|
|`uavN/model/flights_4.1.csv`|逐flight实际/TCN/RLS总能量及TCN边界，Wh|
|`uavN/model/samples_4.1.csv`|逐0.2s实际/TCN/RLS功率W，本地大表|
|`uavN/model/windows_4.1.csv`|每个1s窗观测前预测/实测能量与区间Wh，尾窗另标，本地大表|
|`uavN/model/trace_4.1.csv`|反馈前后任务终值Wh、进度、参数和四项方差Wh²，本地大表|
|`uavN/rls/rls_tuning_4.1.csv`|选择分区的49组RLS参数及任务WAPE%|
|`uavN/rls/rls_interval_calibration_4.1.json`|独立校准flight、初始残差Wh及任务/窗口倍率|
|`uavN/figures/**/*.svg`|训练、32组选窗、整体/分层误差、散点/残差、时序、动态区间/方差与接口示例|
|`uavN/routes/**/*`|8套真实flight的对齐CSV、SVG、GIF、交互HTML与场景/分区摘要|
|`uavN/rls/*.svg`、`*.gif`|RLS参数与中位时长代表任务的逐次终值修正|
|`uavN/model/rich_evaluation_4.1.json`|原版详细评价，与正式四机JSON隔离；四项点误差一致性验证|
|`uavN/visualization_summary_4.1.json`|本机图形、动画与交互页面真实计数和分类|
|`uavN/outreadme.md`、`artifact_catalog_4.1.csv`|本机独立效果分析、逐图源表/单位/观察和完整目录|
|`uavN/tasks/*`|task-demo/online-demo生成的合成路线接口示例，不作为实测评价|
|`uavN/logs/terminal_4.1.log`|阶段终端日志，仅保留本地|

### 复现与存储

在仓库根目录执行 `python 4.1/main.py all --device cuda --force-prepare`；重跑单机加 `--uav 1`。当前四机数据根目录为 `D:/Python-files/Energy-prediction/data/dji_matrice_100_data/4.1-four-uav`；模型根目录为 `D:\Python-files\Energy-prediction\model\4.1-four-uav`，各机型使用uav1至uav4子目录。该输出目录保存轻量指标、逐任务轨迹和SVG。大CSV与权重不入库。旧单机4.1及4.1-planned-sma运行产物已清理；旧版设置和指标保留轻量证据，旧代码可通过Git查看。

完整差异见[上一版对照](../../comparison_previous.md)；[对照证据](./comparison_evidence_4.1.json)与[清理清单](./legacy_cleanup_4.1.json)记录历史比较依据及清理边界。当前all对每机执行32组×20轮窗口搜索，再各正式训练80轮；完成情况以当前搜索表和训练日志为准。

源与特征证据：[加工摘要](./provenance/dataset_summary_4.1.json)、[字段契约](./provenance/feature_metadata_4.1.json)、[AMOV源审计](./provenance/amovfly_source_audit.csv)。每机权重指纹、轮次与所选参数见对应model目录的run_metadata_4.1.json。
