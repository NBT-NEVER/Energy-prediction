# 实验4.1整段任务能耗区间的在线更新原理

## 目录

- [预测对象与反馈时序](#预测对象与反馈时序)
- [RLS点预测更新](#rls点预测更新)
- [观测偏差与区间更新](#观测偏差与区间更新)
- [独立校准与评价](#独立校准与评价)
- [调用方式与追踪字段](#调用方式与追踪字段)
- [假设与边界](#假设与边界)

## 预测对象与反馈时序

四架无人机共用加工数据表，`uav_type=1/2/3/4`分别对应DJI Matrice 100、AMOVFLY Y/R/G。该编码用于筛选数据、检查模型身份和选择独立模型，不进入TCN。每个模型输入为9维基础量和5维SMA，参数、scaler、RLS配置及区间校准倍率相互独立。

每机先执行8个TCN窗口×4个SMA窗口共32组、各20轮搜索，再按本机最优组合正式训练80轮。在线接口从该模型scaler读取选定SMA步数，TCN权重在任务中冻结；RLS仅更新能量映射及残差统计，不在线反向传播修改TCN。

在线区间的对象是“从任务起点到终点的最终总能耗”。它随着已完成窗口的观测持续变化；不是当前窗口能量的置信区间，也不是把每个未来窗口的上下界直接相加。下文沿用用户的“置信区间”称呼，统计对象实际为未来任务能量的经验预测区间。

1. 在窗口开始前，用冻结TCN基线和上次RLS状态预测该窗口；不读取该窗口或未来实际能耗。
2. 完整1s窗口结束后，接收外部实测能量，计算相对于更新前RLS预测的创新残差。
3. 更新RLS参数、残差均值、残差方差和相邻残差协方差。
4. 使用更新后状态重算全部未执行任务的总能量及区间，再加上已完成窗口的实测能量，得到整任务终值区间。
5. 不足完整1s的末尾窗口计入已耗能量，不更新RLS。任务完成时，剩余区间为零，整任务区间成为实测总能量对应的单点。

## RLS点预测更新

$$
\boldsymbol\phi_k=[1,b_k]^\mathsf{T},\quad
e_k=y_k-\boldsymbol\phi_k^\mathsf{T}\boldsymbol\theta_{k-1}
$$

$$
\mathbf K_k=\frac{\mathbf P_{k-1}\boldsymbol\phi_k}
{\lambda+\boldsymbol\phi_k^\mathsf{T}\mathbf P_{k-1}\boldsymbol\phi_k},\quad
\boldsymbol\theta_k=\boldsymbol\theta_{k-1}+\mathbf K_ke_k
$$

$$
\mathbf P_k=\frac{\mathbf P_{k-1}-\mathbf K_k\boldsymbol\phi_k^\mathsf{T}\mathbf P_{k-1}}{\lambda}
$$

其中：

$k$：已结束的完整反馈窗口编号。

$b_k$：冻结TCN在该窗口的基线能耗，Wh。

$y_k$：该窗口结束后获得的实测能耗，Wh。

$\boldsymbol\phi_k$：由常数项和窗口基线能耗组成的设计向量。

$e_k$：观测前预测与实测值之间的创新残差，Wh；不使用拟合当前观测后的残差更新噪声。

$\boldsymbol\theta_k=[\theta_{0,k},\theta_{1,k}]^\mathsf{T}$：更新后的窗口偏置（Wh/窗）和无量纲缩放系数。

$\mathbf K_k$：RLS增益。

$\mathbf P_k$：归一化逆信息矩阵；不能直接当作Wh²能量方差。

$\lambda$：遗忘因子，由选择分区从7个候选中选择。

初始偏置为0、缩放为1；初始矩阵为`diag(initial_covariance × 0.01², initial_covariance)`。为保持非负预测，点预测取零下界；缩放裁剪到0.25–1.75，偏置裁剪到当前实测窗口能量的正负范围（最小范围0.001Wh），矩阵更新后做对称化。这些约束意味着算法为带工程约束的RLS近似。

## 观测偏差与区间更新

### 偏差统计

$$
d_k=e_k-m_{k-1},\quad
m_k=\beta m_{k-1}+(1-\beta)e_k,\quad
s_k^2=\beta s_{k-1}^2+(1-\beta)d_k^2
$$

$$
c_k=\beta c_{k-1}+(1-\beta)d_k(e_{k-1}-m_{k-1}),\quad
\rho_k=\operatorname{clip}\!\left(\frac{c_k}{\max(s_k^2,10^{-8})},0,0.95\right)
$$

其中：

$d_k$：相对于旧残差均值的当前创新偏差，Wh。

$m_k$：残差指数移动均值，Wh，初始为0。

$s_k^2$：指数移动残差方差，Wh²；初值来自选择分区完整1s窗口的残差RMSE平方。

$\beta$：残差统计记忆系数，固定0.85。

$c_k$：相邻创新偏差的指数移动协方差，Wh²，初始为0；第一个窗口不更新该项。

$e_{k-1}$：前一个完整窗口的观测前创新残差，Wh。

$\rho_k$：正相关代理，限制在0–0.95；负相关不用于缩小区间。

当前观测偏差较大时，方差立即增大；连续同向偏差还会增加均值项与相关项。稳定低残差持续到来时，这些统计量逐渐衰减。更新使用当前观测之前的预测误差，避免用刚拟合后的很小残差人为缩窄区间。

### 剩余任务方差与整任务终值

$$
H=n+f,\quad 0\le f<1,\quad
B=\sum_{j\in\mathcal R}b_j,\quad
\boldsymbol\Phi=[H,B]^\mathsf{T},\quad
\widehat E_{\mathrm{rem},k}=\max(0,\boldsymbol\Phi^\mathsf{T}\boldsymbol\theta_k)
$$

$$
v_k=\max(s_k^2,10^{-8}),\quad
V_{\mathrm{param},k}=v_k\max(0,\boldsymbol\Phi^\mathsf{T}\mathbf P_k\boldsymbol\Phi)
$$

$$
V_{\mathrm{ind},k}=v_k(n+f^2),\quad
V_{\mathrm{corr},k}=v_k\rho_k\max\{H^2-(n+f^2),0\},\quad
V_{\mathrm{drift},k}=(Hm_k)^2
$$

$$
r_k=qz_{(1+p)/2}\sqrt{V_{\mathrm{param},k}+V_{\mathrm{ind},k}+V_{\mathrm{corr},k}+V_{\mathrm{drift},k}}
$$

$$
I_{\mathrm{task},k}=\left[
C_k+\max(0,\widehat E_{\mathrm{rem},k}-r_k),\;
C_k+\widehat E_{\mathrm{rem},k}+r_k
\right]
$$

其中：

$H$：剩余等效完整窗口数，含尾窗比例。

$n$：剩余完整窗口数，为非负整数。

$f$：剩余截断尾窗占完整窗口的时长比例。

$\mathcal R$：未执行任务的窗口集合。

$b_j$：未执行第$j$窗的冻结TCN基线能耗，Wh。

$B$：全部未执行窗口的基线总能耗，Wh。

$\boldsymbol\Phi$：整段剩余路线的设计向量。

$\widehat E_{\mathrm{rem},k}$：更新后的剩余任务点预测，Wh。

$v_k$：带数值下限的残差方差，Wh²。

$V_{\mathrm{param},k}$：由RLS逆信息矩阵和在线残差尺度得到的参数不确定性代理，Wh²。

$V_{\mathrm{ind},k}$：独立窗口残差累积方差，Wh²；尾窗用比例平方计入。

$V_{\mathrm{corr},k}$：对剩余窗口采用统一正相关代理的附加方差，Wh²。

$V_{\mathrm{drift},k}$：持续未消除偏差的风险项，Wh²。

$r_k$：校准后的剩余任务区间半径，Wh。

$q$：当前机型独立校准得到且不小于1的任务半径倍率。

$p$：请求的双侧置信水平，默认0.95。

$z_{(1+p)/2}$：标准正态分布对应的双侧分位点，由`statistics.NormalDist`计算。

$C_k$：到当前窗口末尾为止的已耗实测能量，Wh。

$I_{\mathrm{task},k}$：整段任务最终总能耗的动态预测区间，Wh。

参数矩阵项乘以残差方差后才具有能量平方量纲。相关项按统一正相关累积，是面向长任务的保守近似，不声称已准确估计所有时间距离的残差相关性。持续偏差项不重复加到点预测中心，而用于扩大风险半径；因此偏差大小会同时影响RLS中心和区间宽度，但两者作用不同。

同一次反馈的更新前后比较固定使用同一条剩余路线、同一剩余窗口数和同一已耗实测能量，只有RLS与噪声统计发生变化。这样可以将“任务变短导致收缩”和“新观测改变区间”区分开。

## 独立校准与评价

训练数据拟合TCN及scaler，selection分区选TCN最佳轮次和RLS参数、估计初始窗口噪声，calibration分区拟合条件残差尺度与区间倍率。四个模型采用相同结构与预算，分别训练，不共享权重。AMOVFLY同时飞行关联组在划分和验证角色分配时保持整体性。

在线任务倍率的每个校准flight只贡献一个分数：该flight所有反馈后、任务尚未结束时刻的“最终真实能量与在线终值预测的绝对误差/未校准半径”的最大值。对这些flight分数取`ceil((N+1)×0.95)`秩，超出样本数时截为最大值，再令倍率至少为1。窗口倍率单独用完整反馈窗残差比率校准。当前校准flight较少，截断秩不构成严格的有限样本95%保证。

测试报告同时给出任务前TCN区间覆盖、在线反馈后区间覆盖、平均区间宽度和区间评分。在线总体指标排除任务结束时的零宽区间，防止已知最终实耗把覆盖率抬高。在线时间点汇总对长任务权重大，因此额外提供flight等权覆盖、每个flight整条在线轨迹全覆盖比例，以及0/25/50/75%进度的每flight一次评价。

任务前TCN区间由逐点条件残差能量方差平方和及完整校准flight总误差倍率形成。其统计对象与在线RLS先验不同，分别报告，不把两个区间混合成一个覆盖率。

## 调用方式与追踪字段

```python
from config import build_uav_config
from task_api import OnlineTaskSession

cfg = build_uav_config(2)  # AMOVFLY Y；任务表中uav_type必须为2
session = OnlineTaskSession(task_dataframe, cfg)
remaining, summary = session.update(0, actual_energy_wh=first_window_energy)
print(summary["predicted_final_lower_wh"], summary["predicted_final_upper_wh"])
print(summary["interval_components"])
# 逐完整窗口调用update；若最后不足1s，则调用finish_tail(tail_energy_wh)。
```

`summary`含整任务中心、上下界、区间宽度、实耗、剩余预测、最新创新残差，以及参数/独立/相关/持续偏差四项方差。`last_observation_impact`含相同剩余路线在本次观测前后的区间和点预测变化。`session.interval_history`保留会话内全部区间更新，`finish_tail`只计量收尾，不更新RLS。

测试回放保存在每架无人机的`out/4.1-four-uav/uavN/model/trace_4.1.csv`。每行对应任务起点或一次反馈，`before_lower_wh/before_upper_wh`为同一未来路线在当前更新之前的区间；`predicted_final_lower_wh/predicted_final_upper_wh`为更新之后的终值区间。`actual_final_energy_wh`仅供离线评分与绘图，不参与在线状态更新。

四机总报告比较点误差、区间覆盖、宽度与评分，各机`outreadme.md`单独分析偏差方向、最差任务及阶段覆盖。每机包含固定编号任务的四项方差图、中位时长任务的在线修正SVG/GIF，以及8套真实路线SVG/GIF/交互HTML。路线图的逐窗边界累加只是诊断阴影，无联合覆盖保证；正式整任务区间始终使用本节四项方差传播，而非逐窗边界累加。

## 假设与边界

已耗能量视为准确计量，未传播传感器本身的不确定性。在线窗口能耗必须非负、有限、按顺序到达；重复或跳号反馈被拒绝。任务重规划、计量误差建模、机型外迁移与独立预报风场验证不属于当前结果。RLS可能追踪不足，点预测改善也不代表区间覆盖充分，所有结论以四机冻结测试结果为依据。
