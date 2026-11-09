# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: rich_outputs.py
# 开发时间: 2026-11-09
# 文件名: rich_outputs.py
# 功能说明: 为四个独立模型生成完整图形、路线动画、交互页面及逐机结果分析
# 版本号：4.1

from __future__ import annotations

import gc
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import ExperimentConfig, UAV_NAMES, UAV_REPORT_NAME, ensure_directories
from data_utils import save_json


TABLE_DETAILS = {
    "training_log_4.1.csv": "训练/selection逐轮SmoothL1、学习率与实际轮次；来自各候选和正式训练日志",
    "tcn_sma_window_tuning_4.1.csv": "32组TCN/SMA窗口s、20轮预算、selection功率/1s/任务WAPE%及综合分数",
    "evaluation_4.1.csv": "详细评估汇总；测试功率W/窗口与任务Wh误差、WAPE%、R²及覆盖率%",
    "flight_energy_summary_4.1.csv": "测试预测按flight积分；实际/TCN/RLS任务Wh与任务前TCN上下界Wh、输入画像",
    "window_energy_summary_4.1.csv": "测试预测按1s分窗；实际/TCN/RLS窗口Wh、边界Wh、完整/尾窗标识",
    "flights_4.1.csv": "正式simulate_uav逐任务实耗/TCN/RLS能量Wh及完整反馈次数",
    "samples_4.1.csv": "正式simulate_uav逐0.2s时间s、实际/TCN/RLS功率W",
    "windows_4.1.csv": "正式simulate_uav观测前窗口能量Wh和区间Wh、完整窗标识",
    "trace_4.1.csv": "每次反馈前后整任务终值Wh、四方差Wh²、残差Wh、剩余窗数与参数",
    "interval_stages_4.1.csv": "正式trace按0/25/50/75%任务进度、每flight一次的覆盖%、宽度/评分Wh",
    "rls_tuning_4.1.csv": "selection上7×7 RLS参数回放的完整flight能量WAPE%",
    "rls_parameter_trace_4.1.csv": "测试完整反馈窗后的二维RLS参数；偏置Wh/窗、缩放无量纲、协方差与残差",
    "rls_parameter_statistics_4.1.csv": "上述参数轨迹按route聚合；更新次数、平均偏置Wh/窗及末状态缩放",
    "rls_future_correction_trace_4.1.csv": "详细评估测试轨迹；观测后剩余及终值能量/边界Wh、参数与形态诊断",
    "remaining_task_evaluation_4.1.csv": "详细修正轨迹按剩余窗数分层；覆盖%、宽度/误差Wh与形态参考",
    "generalization_evaluation_4.1.csv": "按本机训练输入支持范围区分范围内/外；flight数、任务WAPE%、MAE/宽度Wh、TCN覆盖%",
    "interval_stratified_evaluation_4.1.csv": "按风速m/s、风向扇区、载荷g、任务时长s分箱；测试任务WAPE%、覆盖%、宽度Wh",
    "power_bin_evaluation_4.1.csv": "按真实功率W区间分箱；样本数、MAE/RMSE W及WAPE%",
    "route_energy_summary_4.1.csv": "测试flight按场景聚合的能量Wh、净偏差Wh；聚合相消后相对偏差不等同逐flight WAPE",
    "tcn_vs_rls_summary_4.1.csv": "详细评价提取的TCN/RLS采样功率、1s窗口与任务WAPE%",
    "planned_state_transitions_4.1.csv": "各场景代表任务的0/1/2状态行数与真实切换次数；由合并表筛本机后计算",
    "rls_energy_window_comparison_4.1.csv": "固定参数下1/2/5/10/20s反馈回放；validation/test点误差与R²、窗口数，不参与选参",
    "rls_energy_window_comparison_by_flight_4.1.csv": "同一敏感性回放逐flight能量Wh、误差Wh/%、完整反馈次数",
    "rls_energy_window_evaluation_4.1.csv": "同一敏感性回放逐窗口实际/TCN/RLS能量Wh及误差、完整窗标识",
    "test_predictions_4.1.csv": "测试输入及实际/TCN/RLS逐采样功率W、0.2s能量Wh和窗口分配边界",
    "all_route_predictions_4.1.csv": "train/val/test合并后逐采样回放，用于选取8套路线；保留split，非独立测试指标",
    "demo_candidate_task_4.1.csv": "构造的40s规划路线输入：时间s、位置m、风速m/s、风角rad、载荷g、状态及路由机型",
    "task_before_prediction_4.1.csv": "上述合成路线任务前TCN功率W、能量/累计能量及条件区间Wh；无实测标签",
    "online_remaining_prediction_4.1.csv": "合成路线首窗反馈=基线×1.05后的剩余预测Wh，仅作接口演示",
}


def plot_search_and_strata(cfg: ExperimentConfig) -> list[str]:
    """功能: 展示全部联合候选、分层点误差和任务进度区间质量。
    参数: cfg为单机配置，数据来自冻结搜索表及正式评估表。
    返回: 新增SVG的绝对路径。
    调用位置: generate_rich_outputs。
    """
    import matplotlib.pyplot as plt
    from visualize import _save_svg

    outputs = []
    tuning = pd.read_csv(cfg.tcn_tuning_csv)
    for column, title in (("tcn_selection_score", "联合窗口综合选择分数"),
                          ("val_tcn_flight_energy_wape", "联合窗口任务能耗WAPE（%）")):
        grid = tuning.pivot(index="sma_window_seconds", columns="window_seconds", values=column)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        values = grid.to_numpy(float)
        im = ax.imshow(values, aspect="auto", cmap="YlGnBu")
        ax.set(xticks=np.arange(len(grid.columns)), xticklabels=[f"{v:g}" for v in grid.columns],
               yticks=np.arange(len(grid.index)), yticklabels=[f"{v:g}" for v in grid.index],
               xlabel="TCN窗口（s）", ylabel="SMA窗口（s）", title=title)
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center",
                    color="white" if values[i,j] > np.median(values) else "black")
        fig.colorbar(im, ax=ax, label="selection分数" if column == "tcn_selection_score" else "WAPE（%）")
        outputs.append(_save_svg(fig, cfg.out_figure_dir / "training" / f"joint_{column}.svg"))

    strata = pd.read_csv(cfg.interval_stratified_csv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, dimension, title in zip(axes, ("mean_wind_speed_bin", "payload_bin", "task_duration_bin"),
                                   ("平均风速（m/s）", "载荷（g）", "任务时长（s）")):
        group = strata.loc[strata.stratification.eq(dimension) & strata.test_flights.gt(0)]
        x = np.arange(len(group))
        ax.bar(x-.18, group.task_before_tcn_wape_percent, .36, label="TCN")
        ax.bar(x+.18, group.online_rls_wape_percent, .36, label="RLS")
        ax.set(xticks=x, xticklabels=[f"{r.stratum}\nn={r.test_flights}" for r in group.itertuples()],
               xlabel=title, ylabel="任务能耗WAPE（%）", title=f"{title}分层")
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend()
    outputs.append(_save_svg(fig, cfg.out_figure_dir / "results" / "input_stratified_errors.svg"))

    stages = pd.read_csv(cfg.out_model_dir / "interval_stages_4.1.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, column, label in zip(axes, ("coverage_percent", "mean_width_wh", "interval_score_wh"),
                                ("覆盖率（%）", "平均宽度（Wh）", "区间评分（Wh）")):
        ax.plot(stages.progress*100, stages[column], marker="o", lw=2)
        ax.set(xlabel="任务进度（%）", ylabel=label, title=label, xticks=[0,25,50,75])
        if column == "coverage_percent":
            ax.axhline(95, color="black", ls="--", label="名义95%")
            ax.set_ylim(0,105)
            ax.legend()
    outputs.append(_save_svg(fig, cfg.out_figure_dir / "results" / "interval_progress.svg"))
    return outputs


def generate_rich_outputs(cfg: ExperimentConfig) -> dict:
    """功能: 用当前正式权重重建每机完整可视化及接口示例。
    参数: cfg为单机配置，要求搜索、训练、RLS校准和正式评价均已完成。
    返回: 包含分类、计数与所有生成文件的可视化清单。
    调用位置: multi_uav.run_four_uav。
    """
    from evaluate import evaluate_model
    from main import task_demo, online_demo
    from multi_uav import plot_uav
    from visualize import (_style, plot_training_outputs, plot_result_outputs, plot_state_outputs,
                           plot_prediction_outputs, plot_task_outputs, plot_rls_parameter_outputs,
                           plot_rls_correction_outputs, generate_route_products)

    ensure_directories(cfg)
    official = json.loads(cfg.evaluation_json.read_text(encoding="utf-8"))
    # 原版详细表保留独立JSON，禁止覆盖四机正式评价的结构与口径。
    rich_metrics = evaluate_model(replace(cfg, evaluation_json=cfg.rich_evaluation_json))
    for official_key, rich_key in (
        ("tcn_power_wape_percent", "tcn_sample_power_w_wape_percent"),
        ("rls_power_wape_percent", "sample_power_w_wape_percent"),
        ("tcn_task_energy_wape_percent", "tcn_flight_energy_wh_wape_percent"),
        ("rls_task_energy_wape_percent", "flight_energy_wh_wape_percent"),
    ):
        if not np.isclose(official[official_key], rich_metrics[rich_key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"正式评价与详细图表口径不一致: {official_key}")
    task_demo(cfg)
    online_demo(cfg)
    font = _style()
    categories = {}
    stages = (
        ("training", plot_training_outputs),
        ("results", lambda c: [*plot_result_outputs(c), *plot_state_outputs(c)]),
        ("prediction", plot_prediction_outputs),
        ("tasks", plot_task_outputs),
        ("rls_parameters", plot_rls_parameter_outputs),
        ("rls_correction", plot_rls_correction_outputs),
        ("routes", generate_route_products),
        ("online_interval", plot_uav),
        ("joint_search_and_strata", plot_search_and_strata),
    )
    for category, generator in stages:
        print(f"无人机{cfg.uav_id}: 生成{category}", flush=True)
        categories[category] = generator(cfg)
        gc.collect()
    files = list(dict.fromkeys(str(Path(p).resolve()) for paths in categories.values() for p in paths))
    summary = {
        "version": "4.1", "uav_type": cfg.uav_id, "name": UAV_NAMES[cfg.uav_id],
        "chart_font": font, "svg_text_mode": "path", "no_png_outputs": True,
        "representative_policy": "prediction/parameter: longest three test flights; correction: median task length; routes: scene median plus other flights to eight",
        "route_scope": "all splits for replay; split and true source_scene in each route summary; not an independent test metric",
        **{f"{ext}_count": sum(Path(p).suffix.lower() == f".{ext}" for p in files) for ext in ("svg", "gif", "html")},
        "categories": categories, "files": files,
    }
    save_json(cfg.visualization_summary_json, summary)
    validate_output_bundle(cfg)
    from multi_uav import _run_metadata
    _run_metadata(cfg)
    write_uav_report(cfg)
    return summary


def validate_output_bundle(cfg: ExperimentConfig) -> dict:
    """功能: 检查真实预算、选定窗口及四机展示产物完整性。
    参数: cfg为单机已生成的运行配置。
    返回: 完成数量与各类文件核验摘要；缺失或不一致直接报错。
    调用位置: generate_rich_outputs及最终验收。
    """
    import xml.etree.ElementTree as ET
    from PIL import Image

    tuning = pd.read_csv(cfg.tcn_tuning_csv)
    expected = {(float(t),float(s)) for t in cfg.tcn_window_seconds for s in cfg.sma_window_seconds}
    actual = set(zip(tuning.window_seconds,tuning.sma_window_seconds))
    if actual != expected or len(tuning) != len(expected) or not tuning.epochs_run.eq(cfg.tune_epochs).all():
        raise ValueError(f"无人机{cfg.uav_id}搜索预算不完整")
    logs = pd.read_csv(cfg.training_log_csv)
    candidates = logs.loc[logs.phase.eq("tcn_tuning")].groupby("candidate")
    if (len(candidates) != len(expected) or not candidates.size().eq(cfg.tune_epochs).all()
            or not candidates.epoch.nunique().eq(cfg.tune_epochs).all()):
        raise ValueError("候选逐轮日志与搜索表不一致")
    final = logs.loc[logs.phase.eq("final_tcn")]
    if len(final) != cfg.epochs or final.epoch.nunique() != cfg.epochs:
        raise ValueError("正式训练轮次不完整")
    scaler = json.loads(cfg.scaler_json.read_text(encoding="utf-8"))
    best = tuning.sort_values("tcn_selection_score").iloc[0]
    if not np.isclose(scaler['sma_window_seconds'], best.sma_window_seconds):
        raise ValueError("接口scaler与搜索最优SMA不一致")
    if not (final.window_seconds.eq(best.window_seconds).all() and final.sma_window_seconds.eq(best.sma_window_seconds).all()):
        raise ValueError("正式模型没有使用本机最优组合")
    summary = json.loads(cfg.visualization_summary_json.read_text(encoding="utf-8"))
    counts = {ext: len(list(cfg.out_dir.rglob(f"*.{ext}"))) for ext in ("svg","gif","html")}
    if counts['svg'] < 40 or counts['gif'] != 9 or counts['html'] != 8:
        raise ValueError(f"可视化数量不完整: {counts}")
    if any(counts[ext] != summary[f'{ext}_count'] for ext in counts):
        raise ValueError("实际文件数与可视化清单不一致")
    for path in cfg.out_dir.rglob("*.svg"):
        ET.parse(path)
    animations = []
    for path in cfg.out_dir.rglob("*.gif"):
        with Image.open(path) as im:
            if im.n_frames < 2 or im.width < 2000:
                raise ValueError(f"GIF无动画或尺寸降低: {path}")
            animations.append({"path":path.relative_to(cfg.out_dir).as_posix(),
                               "frames":im.n_frames,"width":im.width,"height":im.height})
    routes = json.loads((cfg.out_route_dir/'route_products_summary_4.1.json').read_text(encoding="utf-8"))['routes']
    if len(routes) != 8 or len({r['flight'] for r in routes.values()}) != 8:
        raise ValueError("八套路线必须来自八个不同真实flight")
    if any(r['split'] not in ('train','val','test') or not r['source_scene'] for r in routes.values()):
        raise ValueError("路线缺少真实场景或分区证据")
    return {"uav_type":cfg.uav_id,"search_combinations":len(tuning),"candidate_epochs":cfg.tune_epochs,
            "final_epochs":len(final),"best_tcn_seconds":float(best.window_seconds),
            "best_sma_seconds":float(best.sma_window_seconds),"counts":counts,"animations":animations,
            "distinct_route_flights":len(routes)}


def _artifact_explanation(path: Path, cfg: ExperimentConfig, metrics: dict,
                          flights: pd.DataFrame, tuning: pd.DataFrame) -> tuple[Path, str, str, str]:
    """功能: 为每幅图给出直接来源、量纲、实测观察及适用范围。
    参数: path为图形文件，其余参数为本机配置和冻结结果。
    返回: 来源路径、坐标说明、数值观察与限制。
    调用位置: write_uav_report。
    """
    from report import _axes_for

    name = path.name
    axes = _axes_for(path)
    default = f"本机TCN/RLS测试任务WAPE分别为{metrics['tcn_task_energy_wape_percent']:.3f}%/{metrics['rls_task_energy_wape_percent']:.3f}%。"
    limit = "只描述本机冻结测试回放；曲线形态不构成跨机型因果结论。"
    if "routes" in path.parts:
        if name == "all_routes_trajectory_energy.svg":
            source = cfg.out_route_dir / "route_products_summary_4.1.json"
            routes = json.loads(source.read_text(encoding="utf-8"))["routes"]
            observation = f"共{len(routes)}套真实flight，所属场景和train/val/test标签见各路线摘要；能量为实际/TCN/RLS累计值。"
        else:
            source = next(path.parent.glob("*_planning_aligned.csv"))
            data = json.loads(next(path.parent.glob("*_summary.json")).read_text(encoding="utf-8"))
            observation = (f"flight={data['flight']}，场景={data['source_scene']}，分区={data['split']}，"
                           f"时长{data['duration_seconds']:.1f}s；实际/TCN/RLS能量为"
                           f"{data['actual_energy_wh']:.3f}/{data['tcn_energy_wh']:.3f}/{data['rls_energy_wh']:.3f}Wh。")
        if path.suffix == ".html":
            axes = "交互三维ENU位置（m）；悬停显示时间s、功率W、风场及诊断速度m/s，可旋转缩放。"
        return source, axes, observation, "参考与执行轨迹共用记录坐标，仅作回放；跨分区展示不计入总体测试指标。累计阴影为各窗边界的累加，无联合覆盖保证；正式整任务区间见在线终值图。"
    if "training" in path.parts:
        if "loss" in name or "learning_rate" in name:
            source = cfg.training_log_csv
            log = pd.read_csv(source).query("phase == 'final_tcn'")
            best = log.loc[log.val_loss.idxmin()]
            observation = f"正式训练{len(log)}轮，最低selection损失{best.val_loss:.6f}出现在第{int(best.epoch)}轮；末轮损失{log.iloc[-1].val_loss:.6f}。"
        else:
            source = cfg.tcn_tuning_csv
            best = tuning.sort_values("tcn_selection_score").iloc[0]
            observation = (f"{len(tuning)}组候选，每组{int(tuning.epochs_run.min())}轮；最优TCN={best.window_seconds:g}s，"
                           f"SMA={best.sma_window_seconds:g}s，分数={best.tcn_selection_score:.4f}，任务WAPE={best.val_tcn_flight_energy_wape:.3f}%。")
            if name.startswith("joint_"):
                axes = "横轴TCN窗口s，纵轴SMA窗口s；颜色/格内数字为selection综合分数或任务WAPE%。"
        return source, axes, observation, "搜索仅使用selection；候选排序不保证独立测试集上的排序，也不搜索网络通道和学习率。"
    if "online_interval" in name:
        source = cfg.out_model_dir / "trace_4.1.csv"
        axes = "上图时间s/功率W，中图时间s/整任务终值Wh，下图时间s/各方差分量平方根Wh；反馈前后使用同一剩余路线。"
        default = f"反馈后覆盖{metrics['online_coverage_percent']:.3f}%，平均宽度{metrics['online_mean_width_wh']:.3f}Wh；图中任务按flight编号固定取前两条。"
    elif name in ("training.svg", "task_energy.svg"):
        source = cfg.training_log_csv if name == "training.svg" else cfg.out_model_dir / "flights_4.1.csv"
        axes = "横轴epoch/测试flight；纵轴分别为SmoothL1/任务能耗Wh；图例区分训练/selection或实际/TCN/RLS。"
    elif "future_energy_correction" in name:
        source = cfg.rls_correction_trace_csv
        data = json.loads(cfg.rls_correction_summary_json.read_text(encoding="utf-8"))
        default = f"固定中位时长代表flight={data['representative_flight']}；初始/最终区间宽度{data['first_interval_width_wh']:.3f}/{data['last_interval_width_wh']:.3f}Wh。"
        limit = "代表任务按时长选取，不保证误差或宽度单调下降；完成时归零是全部实耗已知的边界条件。"
    elif "parameter_trace" in name:
        source = cfg.rls_parameter_trace_csv
        data = pd.read_csv(source)
        default = f"完整窗口共{len(data)}次更新，偏置范围{data.theta_bias_wh_per_window.min():.5f}至{data.theta_bias_wh_per_window.max():.5f}Wh/窗，缩放范围{data.theta_scale.min():.4f}至{data.theta_scale.max():.4f}。"
    elif "rls_grid" in name:
        source = cfg.rls_tuning_csv
        best = pd.read_csv(source).sort_values("flight_energy_wape_percent").iloc[0]
        default = f"49组中最优遗忘因子{best.forgetting_factor:.2f}、初始协方差{best.initial_covariance:g}，selection任务WAPE={best.flight_energy_wape_percent:.3f}%。"
    elif "rls_energy_window" in name and "prediction" not in path.parts:
        source = cfg.rls_window_comparison_csv
        default = "1/2/5/10/20s为固定参数下的反馈频率敏感性回放，主流程仍使用1s。"
        limit = "其余反馈窗未重新选参或校准区间，误差比较不能用作区间覆盖保证或测试集选参。"
    elif "planned_state" in name:
        source = cfg.out_model_dir / "planned_state_transitions_4.1.csv"
        default = "按本机各场景的代表flight展示0/1/2状态；切换数量来自同一代表任务。"
    elif "power_bin" in name:
        source = cfg.out_model_dir / "power_bin_evaluation_4.1.csv"
        data = pd.read_csv(source).sort_values("mae_w", ascending=False).iloc[0]
        default = f"最高MAE分箱为{data.power_bin}，MAE={data.mae_w:.3f}W，包含{int(data.rows)}个采样点。"
    elif "input_stratified" in name:
        source = cfg.interval_stratified_csv
        axes = "横轴任务输入分箱及测试flight数n；纵轴各分箱TCN/RLS任务能耗WAPE%。"
        default = "风速、载荷和任务长度均按任务输入分层，分箱样本数直接显示在图中；空分箱不画。"
        limit = "分箱数量不均，少数flight的高低误差不代表稳定总体规律。"
    elif "interval_progress" in name:
        source = cfg.out_model_dir / "interval_stages_4.1.csv"
        axes = "横轴0/25/50/75%任务进度；纵轴覆盖率%、平均宽度Wh、区间评分Wh；每flight每阶段计一次。"
        data = pd.read_csv(source)
        default = "；".join(f"{r.progress*100:.0f}%进度覆盖{r.coverage_percent:.2f}%/宽度{r.mean_width_wh:.3f}Wh" for r in data.itertuples())+"。"
    elif "flight_energy" in name:
        source = cfg.out_model_dir / "flight_energy_summary_4.1.csv"
        default += f" 实际任务能量范围{flights.actual_energy_wh.min():.3f}至{flights.actual_energy_wh.max():.3f}Wh；阴影是任务前TCN区间。"
    elif "custom" in path.parts:
        source = cfg.task_output_csv
        data = json.loads(cfg.task_output_json.read_text(encoding="utf-8"))
        default = "40s合成路线的接口演示，区间来自本机已校准模型；没有该路线的独立实测标签。"
        limit = "不用于验证模型精度或跨场景泛化，online-demo中的反馈为构造值。"
    elif "prediction" in path.parts:
        source = cfg.out_model_dir / "window_energy_summary_4.1.csv" if "rls_energy_window" in name or "second_energy_timeseries" in name else cfg.predictions_csv
        if "second_energy_timeseries" in name:
            axes = "横轴1s反馈窗口编号，纵轴该窗口能量Wh，包含独立标记的不足1s尾窗；实际/TCN/RLS按图例区分。"
        elif "second_energy_prediction_scatter" in name or "second_energy_residual_histogram" in name:
            axes = "横轴实际能耗Wh/预测减实际Wh，纵轴预测能耗Wh/频数；这里是0.2s时间步，非1s窗口。"
        default = f"TCN/RLS采样功率WAPE={metrics['tcn_power_wape_percent']:.3f}%/{metrics['rls_power_wape_percent']:.3f}%；散点最多固定seed抽12000点，指标使用全部测试点。"
        limit = "时序图固定取最长3个测试任务；残差直方图将超出99%绝对分位的尾部裁到边界，尾部并未从指标删除。"
    else:
        source = cfg.evaluation_csv
    return source, axes, default, limit


def write_uav_report(cfg: ExperimentConfig) -> Path:
    """功能: 基于每机本轮结果生成独立分析、逐图说明及完整产物目录。
    参数: cfg为已完成正式评价的单机配置。
    返回: 单机outreadme.md路径。
    调用位置: generate_rich_outputs和总报告生成器。
    """
    from report import _figure_title

    metrics = json.loads(cfg.evaluation_json.read_text(encoding="utf-8"))
    flights = pd.read_csv(cfg.out_model_dir / "flights_4.1.csv")
    tuning = pd.read_csv(cfg.tcn_tuning_csv).sort_values("tcn_selection_score")
    logs = pd.read_csv(cfg.training_log_csv).query("phase == 'final_tcn'")
    stages = pd.read_csv(cfg.out_model_dir / "interval_stages_4.1.csv")
    best = tuning.iloc[0]
    best_epoch = logs.loc[logs.val_loss.idxmin()]
    p = metrics["interval_parameters"]
    error_tcn = flights.tcn_energy_wh-flights.actual_energy_wh
    error_rls = flights.rls_energy_wh-flights.actual_energy_wh
    worst = flights.loc[error_rls.abs().idxmax()]
    normalized_width = metrics["online_mean_width_wh"]/flights.actual_energy_wh.mean()*100
    gain = metrics["tcn_task_energy_wape_percent"]-metrics["rls_task_energy_wape_percent"]
    lines = [f"# {UAV_NAMES[cfg.uav_id]}：当前模型与在线矫正结果", "", "## 目录", "",
             "- [训练与窗口选择](#训练与窗口选择)", "- [独立效果分析](#独立效果分析)",
             "- [逐图与路线说明](#逐图与路线说明)", "- [完整产物目录](#完整产物目录)", "",
             "## 训练与窗口选择", "",
             "[四机总报告](../outreadme.md)给出模型结构、数据划分、RLS更新原理及横向比较。此处指标均来自本机当前文件。", "",
             f"已完成{len(tuning)}组TCN×SMA搜索，各{int(tuning.epochs_run.min())}轮；正式训练{len(logs)}轮。最优窗口TCN={best.window_seconds:g}s、SMA={best.sma_window_seconds:g}s，selection综合分数{best.tcn_selection_score:.4f}。"
             f"第二名分数{tuning.iloc[1].tcn_selection_score:.4f}，差距{tuning.iloc[1].tcn_selection_score-best.tcn_selection_score:.4f}；此差距不是显著性检验。",
             f"正式最低selection SmoothL1={best_epoch.val_loss:.6f}，第{int(best_epoch.epoch)}轮；末轮={logs.iloc[-1].val_loss:.6f}。保存最低损失权重，完整80轮预算与权重所处轮次分别记录。", "",
             "## 独立效果分析", "",
             f"测试集{metrics['test_flights']}个flight、{metrics['test_rows']}个0.2s点。任务实耗均值{flights.actual_energy_wh.mean():.3f}Wh，范围{flights.actual_energy_wh.min():.3f}至{flights.actual_energy_wh.max():.3f}Wh。",
             f"功率WAPE：TCN {metrics['tcn_power_wape_percent']:.3f}%，RLS {metrics['rls_power_wape_percent']:.3f}%；任务能量WAPE：TCN {metrics['tcn_task_energy_wape_percent']:.3f}%，RLS {metrics['rls_task_energy_wape_percent']:.3f}%，RLS变化为降低{gain:.3f}个百分点。负值表示退化。",
             f"TCN/RLS逐任务平均有符号误差{error_tcn.mean():.3f}/{error_rls.mean():.3f}Wh，负值为低估；任务MAE {error_tcn.abs().mean():.3f}/{error_rls.abs().mean():.3f}Wh。RLS低估任务比例{(error_rls<0).mean()*100:.2f}%。"
             f"RLS绝对误差最大flight={int(worst.flight)}、场景{worst.route}，实际{worst.actual_energy_wh:.3f}Wh、TCN {worst.tcn_energy_wh:.3f}Wh、RLS {worst.rls_energy_wh:.3f}Wh。",
             f"任务前TCN区间覆盖{metrics['tcn_start_coverage_percent']:.3f}%；在线反馈后按时间点覆盖{metrics['online_coverage_percent']:.3f}%，flight等权覆盖{metrics['online_flight_equal_coverage_percent']:.3f}%，整轨迹全覆盖{metrics['whole_trace_coverage_percent']:.3f}%。"
             f"在线平均宽度{metrics['online_mean_width_wh']:.3f}Wh，相当于平均任务实耗的{normalized_width:.2f}%；平均区间评分{metrics['online_interval_score_wh']:.3f}Wh，越低越好。高覆盖同时伴随较宽区间时，应视为保守覆盖。",
             f"RLS遗忘因子{p['best_forgetting_factor']:.2f}、初始协方差{p['best_initial_covariance']:g}；独立calibration只有{p['calibration_flights']}个flight，任务/窗口半径倍率{p['interval_scale']:.3f}/{p['window_interval_scale']:.3f}。这些量来自本机校准，不能跨机复用或视作严格95%保证。", "",
             "|任务进度%|flight数|覆盖率%|平均宽度Wh|区间评分Wh|", "|---:|---:|---:|---:|---:|"]
    for r in stages.itertuples():
        lines.append(f"|{r.progress*100:.0f}|{r.flights}|{r.coverage_percent:.3f}|{r.mean_width_wh:.3f}|{r.interval_score_wh:.3f}|")
    if metrics['tcn_start_coverage_percent'] < cfg.default_confidence*100:
        lines += ["", f"任务前TCN覆盖比名义水平低{cfg.default_confidence*100-metrics['tcn_start_coverage_percent']:.2f}个百分点，当前任务前边界存在漏覆盖；在线反馈后的覆盖提高不能弥补无观测阶段的这一不足。应优先增加独立校准任务并检验分布变化，不能用测试集调整倍率。"]
    if normalized_width > 100:
        lines += ["", "在线平均区间宽度已超过平均整任务实耗。即使覆盖接近或超过95%，其决策分辨能力仍有限；长任务的相关/持续偏差传播与少量flight的最大分数校准需要结合方差分解和阶段图检查。"]
    lines += ["", "点误差使用各窗口观测前的预测；反馈后的终值区间采用‘已耗实测+剩余预测’，二者不混用。0%阶段为在线RLS先验，与任务前TCN条件区间分别校准。非1s反馈窗口图仅作点误差敏感性诊断，未额外校准。", "",
              "分层表根据本机训练输入范围判定场景未见或数值外推；范围内不等同分布一致。历史轨迹、风和状态为实飞代理，当前未验证独立规划/预报风场部署。", "", "## 逐图与路线说明", ""]
    catalog = []
    visuals = sorted(p for p in cfg.out_dir.rglob("*") if p.suffix.lower() in (".svg", ".gif", ".html"))
    for index, path in enumerate(visuals, 1):
        relative = path.relative_to(cfg.out_dir).as_posix()
        source, axes, observation, limit = _artifact_explanation(path, cfg, metrics, flights, tuning)
        source_relative = source.relative_to(cfg.out_dir).as_posix()
        if not source.exists():
            raise FileNotFoundError(f"图表直接来源缺失: {path}: {source}")
        title = _figure_title(path)
        if path.stem.startswith("joint_"):
            title = "TCN×SMA联合窗口热力图"
        lines += [f"### {index}. {title}", ""]
        lines += ([f"[打开交互路线](./{relative})", ""] if path.suffix == ".html" else [f"![{title}](./{relative})", ""])
        lines += [f"来源：[{source.name}](./{source_relative})。{axes}", "", observation, "", f"解释范围：{limit}", ""]
        catalog.append({"path": relative, "kind": path.suffix[1:], "source": source_relative,
                        "axes_and_units": axes, "observation": observation, "limitation": limit})
    lines += ["## 完整产物目录", "", "逐采样CSV与日志仅保留本地，复现命令为先evaluate再visualize；权重存储位置见总报告。以下目录由实际文件扫描生成。", "",
              "|产物|类型/规模|来源与单位|", "|---|---|---|"]
    listed = {r["path"] for r in catalog}
    for path in sorted(p for p in cfg.out_dir.rglob("*") if p.is_file() and p.name not in (UAV_REPORT_NAME, cfg.artifact_catalog_csv.name)):
        relative = path.relative_to(cfg.out_dir).as_posix()
        size = path.stat().st_size
        description = TABLE_DETAILS.get(path.name, "")
        if not description:
            if path.suffix == ".json":
                description = "本机训练、校准、评价或路线摘要；字段内包含来源路径、参数与单位"
            elif path.name.endswith("_planning_aligned.csv"):
                description = "对应真实flight回放对齐表；时间s、位置m、诊断速度m/s、功率W、累计能量Wh，包含实际/TCN/RLS"
            elif path.suffix == ".log":
                description = "阶段开始结束时间、候选搜索与训练/评价/可视化摘要，UTF-8"
            else:
                description = "本节逐图已给出直接来源、坐标单位、实测观察和解释范围"
        lines.append(f"|[{relative}](./{relative})|{path.suffix[1:]}，{size:,}字节|{description}|")
        if relative not in listed:
            catalog.append({"path": relative, "kind": path.suffix[1:], "source": description,
                            "axes_and_units": "CSV列名及JSON字段注明单位", "observation": f"{size} bytes", "limitation": "仅对应本机本轮产物"})
    pd.DataFrame(catalog).to_csv(cfg.artifact_catalog_csv, index=False, encoding="utf-8")
    lines += ["", f"[机器可读完整目录](./{cfg.artifact_catalog_csv.name})。", ""]
    report = cfg.out_dir / UAV_REPORT_NAME
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
