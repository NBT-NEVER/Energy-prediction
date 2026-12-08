# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: raw_data_analysis.py
# 开发时间: 2026-11-03
# 文件名: raw_data_analysis.py
# 功能说明: 分析GECR原始道路与实验室数据质量、采样、信号分布和行程统计
# 版本号：5.0

from __future__ import annotations

import json
import hashlib
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


FIGURE_MANIFEST = {}
FIELD_INFO = {
    "Time": ("记录时钟", "未声明时区的日期时间", "审计", "可能重复，采样以PhaseTime为准"),
    "PhaseTime": ("行程相对时间", "s", "时间索引", "检查相邻差值、重复及倒序"),
    "DAActualSpeed": ("实测车速", "km/h", "当前运动输入", "单位依据作者MATLAB；不是调度计划"),
    "DAScheduleSpeed": ("台架计划车速", "km/h", "原始计划字段", "道路若恒零则无有效计划信息"),
    "REESSCurrent": ("第一通道电流", "A", "标签重建", "不能作为任务前预测输入"),
    "REESSCurrent2": ("第二通道电流", "A", "标签重建审计", "道路与实验室须分别核验"),
    "REESSVoltage": ("第一通道电压", "V", "标签重建", "不能作为任务前预测输入"),
    "REESSVoltage2": ("第二通道电压", "V", "标签重建审计", "实验室功率须包含第二通道"),
    "tempAmb": ("环境温度", "摄氏度", "环境代理", "不含HVAC开关或附件功耗"),
    "elevation": ("海拔", "m", "坡度派生", "量化高程的一阶差分可能放大坡度噪声"),
    "lat": ("纬度", "degree", "路线审计", "经纬度图不是地图投影下的道路拓扑"),
    "long": ("经度", "degree", "路线审计", "保留原始坐标；不填补为虚构路线"),
    "gear": ("档位编码", "离散编码", "执行状态审计", "不作为出发前已知输入"),
    "tot_disc": ("累计放电计数", "未确认", "只审计", "不作为Wh标签，不解释两计数之差为净能耗"),
    "tot_char": ("累计回充计数", "未确认", "只审计", "不作为Wh标签，不解释两计数之差为净能耗"),
}


RAW_REQUIRED = [
    "Time", "PhaseTime", "DAActualSpeed", "DAScheduleSpeed", "REESSCurrent",
    "REESSCurrent2", "REESSVoltage", "REESSVoltage2", "tempAmb", "elevation",
    "lat", "long", "gear", "tot_disc", "tot_char",
]
NUMERIC_COLUMNS = [column for column in RAW_REQUIRED if column != "Time"]
SIGNAL_COLUMNS = [
    "DAActualSpeed", "DAScheduleSpeed", "REESSCurrent", "REESSVoltage",
    "REESSCurrent2", "REESSVoltage2", "tempAmb", "elevation", "gear", "tot_disc", "tot_char",
]


def _quantiles(series: pd.Series) -> dict[str, float | None]:
    """功能: 计算一个数值信号的描述统计量。
    参数: series为已经转为数值的信号序列。
    返回: 包含缺失、有限值、分位数和零值比例的字典。
    调用位置: analyze_raw_data。
    """
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    if finite.empty:
        return {"count": int(len(series)), "missing_count": int(numeric.isna().sum()), "nonfinite_count": int((~np.isfinite(numeric.fillna(0))).sum()), "unique_count": int(numeric.nunique(dropna=True)), "mean": None, "std": None, "min": None, "p01": None, "median": None, "p99": None, "max": None, "zero_ratio": None}
    return {
        "count": int(len(series)), "missing_count": int(numeric.isna().sum()),
        "nonfinite_count": int((~np.isfinite(numeric.fillna(0))).sum()),
        "unique_count": int(numeric.nunique(dropna=True)), "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)), "min": float(finite.min()),
        "p01": float(finite.quantile(.01)), "median": float(finite.median()),
        "p99": float(finite.quantile(.99)), "max": float(finite.max()),
        "zero_ratio": float((finite == 0).mean()),
    }


def _read_raw_trip(path: Path) -> tuple[pd.DataFrame, dict]:
    """功能: 读取一个原始GECR道路行程并计算质量和物理信号摘要。
    参数: path为Continuous20Hz工作表Excel路径。
    返回: 原始表和该行程统计字典。
    调用位置: analyze_raw_data。
    """
    frame = pd.read_excel(path, sheet_name="Continuous20Hz", engine="openpyxl")
    missing_columns = sorted(set(RAW_REQUIRED) - set(frame.columns))
    numeric = frame.reindex(columns=NUMERIC_COLUMNS).apply(pd.to_numeric, errors="coerce")
    frame = frame.reindex(columns=RAW_REQUIRED)
    time_numeric = numeric["PhaseTime"]
    delta = time_numeric.diff().dropna()
    finite_delta = delta[np.isfinite(delta)]
    voltage = numeric["REESSVoltage"]
    current = numeric["REESSCurrent"]
    speed = numeric["DAActualSpeed"].clip(lower=0)
    power = -voltage * current
    distance_km = float(speed.sum() / 3.6 / 20.0 / 1000.0)
    duration = float(time_numeric.max() - time_numeric.min()) if time_numeric.notna().any() else float("nan")
    stats = {
        "trip_id": path.stem, "file_name": path.name, "file_size_bytes": int(path.stat().st_size),
        "raw_row_count": int(len(frame)), "column_count": int(len(frame.columns)),
        "missing_required_columns": ";".join(missing_columns),
        "phase_time_start_s": float(time_numeric.min()) if time_numeric.notna().any() else None,
        "phase_time_end_s": float(time_numeric.max()) if time_numeric.notna().any() else None,
        "duration_s": duration, "duplicate_phase_time_count": int(time_numeric.duplicated().sum()),
        "negative_phase_time_delta_count": int((finite_delta < 0).sum()),
        "zero_phase_time_delta_count": int((finite_delta == 0).sum()),
        "delta_median_s": float(finite_delta.median()) if not finite_delta.empty else None,
        "delta_p01_s": float(finite_delta.quantile(.01)) if not finite_delta.empty else None,
        "delta_p99_s": float(finite_delta.quantile(.99)) if not finite_delta.empty else None,
        "delta_gt_0_1s_count": int((finite_delta > 0.1).sum()),
        "delta_lt_0_04s_count": int((finite_delta < 0.04).sum()),
        "missing_value_count": int(frame.reindex(columns=RAW_REQUIRED).isna().sum().sum()),
        "invalid_numeric_count": int(numeric.isna().sum().sum()),
        "nonfinite_numeric_count": int(np.isinf(numeric.to_numpy(float)).sum()),
        "negative_speed_count": int((numeric.DAActualSpeed < 0).sum()),
        "nonpositive_voltage_count": int((voltage <= 0).sum()),
        "gps_invalid_count": int((~numeric.lat.between(-90, 90) | ~numeric["long"].between(-180, 180)).sum()),
        "stopped_ratio": float((numeric.DAActualSpeed < 1.0).mean()),
        "discharge_wh_20hz": float(power.clip(lower=0).sum() / 20.0 / 3600.0),
        "regenerated_wh_20hz": float(-power.clip(upper=0).sum() / 20.0 / 3600.0),
        "speed_mean_kmh": float(speed.mean()), "speed_p99_kmh": float(speed.quantile(.99)),
        "power_mean_w": float(power.mean()), "power_std_w": float(power.std()),
        "power_min_w": float(power.min()), "power_p99_w": float(power.quantile(.99)), "power_max_w": float(power.max()),
        "negative_power_ratio": float((power < 0).mean()),
        "energy_wh_20hz": float(power.sum() / 20.0 / 3600.0), "distance_km_20hz": distance_km,
        "second_channel_current_zero_ratio": float((numeric["REESSCurrent2"] == 0).mean()),
        "second_channel_voltage_zero_ratio": float((numeric["REESSVoltage2"] == 0).mean()),
    }
    return frame, stats


def _save_plot(path: Path, title: str) -> None:
    """功能: 统一保存原始数据分析图表。
    参数: path为输出图片路径，title为图表标题。
    返回: None。
    调用位置: analyze_raw_data。
    """
    fig = plt.gcf()
    if len(fig.axes) == 1:
        plt.title(title)
    else:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    FIGURE_MANIFEST[path.name] = {"width_in": float(fig.get_size_inches()[0]), "height_in": float(fig.get_size_inches()[1]), "width_px": int(round(fig.get_size_inches()[0] * 180)), "height_px": int(round(fig.get_size_inches()[1] * 180)), "dpi": 180, "title": title, "axes": [{"xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "xlim": [float(v) for v in ax.get_xlim()], "ylim": [float(v) for v in ax.get_ylim()]} for ax in fig.axes]}
    plt.close()


def _plot_power_profiles(trip_frames: list[pd.DataFrame], trips: pd.DataFrame) -> None:
    """功能: 按时长选取代表行程并分面展示原始20Hz功率，避免曲线互相遮挡。
    参数: trip_frames为带trip_id的原始表列表，trips为全部道路行程统计。
    返回: None，保存功率剖面图并更新图像尺度清单。
    调用位置: analyze_raw_data。
    """
    selected = trips.sort_values("duration_s").iloc[
        np.linspace(0, len(trips) - 1, min(12, len(trips))).round().astype(int)
    ]
    frames = {str(frame.trip_id.iloc[0]): frame for frame in trip_frames}
    rows = int(np.ceil(len(selected) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(14, 3 * rows), sharex=True, sharey=True, squeeze=False)
    for index, item in enumerate(selected.to_dict("records")):
        ax = axes.flat[index]
        part = frames[str(item["trip_id"])]
        phase = pd.to_numeric(part.PhaseTime, errors="coerce")
        progress = (phase - phase.min()) / (phase.max() - phase.min())
        power_kw = -pd.to_numeric(part.REESSVoltage, errors="coerce") * pd.to_numeric(part.REESSCurrent, errors="coerce") / 1000
        ax.plot(progress, power_kw, linewidth=.6, color="tab:blue")
        ax.axhline(0, color="black", linewidth=.5, alpha=.5)
        ax.set_title(f"trip {item['trip_id']} | {item['duration_s']:.1f} s\n净能耗 {item['energy_wh_20hz']:.1f} Wh", fontsize=10)
        ax.grid(alpha=.2)
        if index % 3 == 0:
            ax.set_ylabel("重建电池功率 (kW)")
        if index // 3 == rows - 1:
            ax.set_xlabel("行程相对时间进度")
    for ax in list(axes.flat)[len(selected):]:
        ax.axis("off")
    _save_plot(config.RAW_DATA_FIGURES["profiles"], "代表道路行程原始20 Hz功率剖面（各行程独立面板，共用尺度）")


def _analyse_lab(paths: list[Path]) -> tuple[pd.DataFrame, list[dict]]:
    """功能: 独立审计实验室循环，使用两组电压电流重建功率。
    参数: paths为递归发现的实验室Excel文件。
    返回: 逐文件循环统计和读取异常；写出按循环组的字段统计。
    调用位置: analyze_raw_data。
    """
    records, fields, errors = [], [], []
    for index, path in enumerate(paths, 1):
        try:
            frame = pd.read_excel(path, sheet_name="Continuous20Hz", engine="openpyxl")
            numeric = frame.drop(columns=["Time"], errors="ignore").apply(pd.to_numeric, errors="coerce")
            power = -sum(numeric[v] * numeric[c] for v, c in (("REESSVoltage", "REESSCurrent"), ("REESSVoltage2", "REESSCurrent2")))
            delta = numeric.PhaseTime.diff()
            records.append({"source_relative_path": path.relative_to(config.SOURCE_DIR).as_posix(), "cycle_group": path.parent.name, "raw_rows": len(frame), "duration_s": float(numeric.PhaseTime.max() - numeric.PhaseTime.min()), "median_delta_s": float(delta.median()), "missing_count": int(frame.isna().sum().sum()), "duplicate_time_count": int(numeric.PhaseTime.duplicated().sum()), "energy_wh_20hz_two_channels": float(power.sum() / 20 / 3600), "distance_km_20hz": float(numeric.DAActualSpeed.clip(lower=0).sum() / 20 / 3600), "speed_max_kmh": float(numeric.DAActualSpeed.max()), "power_min_w": float(power.min()), "power_max_w": float(power.max()), "channel2_nonzero_ratio": float(((numeric.REESSCurrent2 != 0) & (numeric.REESSVoltage2 != 0)).mean())})
            for column in numeric:
                fields.append({"source_relative_path": records[-1]["source_relative_path"], "column": column, **_quantiles(numeric[column])})
        except Exception as exc:
            errors.append({"source_relative_path": path.relative_to(config.SOURCE_DIR).as_posix(), "error": str(exc)})
        if index % 10 == 0 or index == len(paths):
            print(f"实验室循环读取: {index}/{len(paths)}，成功={len(records)}，失败={len(errors)}", flush=True)
    result = pd.DataFrame(records)
    result.to_csv(config.RAW_DATA_LAB_STATS_CSV, index=False, encoding="utf-8")
    pd.DataFrame(fields).to_csv(config.RAW_DATA_LAB_COLUMNS_CSV, index=False, encoding="utf-8")
    return result, errors


def _processing_comparison(trips: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """功能: 对照现有1Hz加工数据与道路原始20Hz统计并核对划分。
    参数: trips为原始逐行程统计表。
    返回: 对齐的逐行程加工对照表和逐集合统计表。
    调用位置: analyze_raw_data。
    """
    if not config.CLEAN_CSV.exists():
        raise FileNotFoundError(f"缺少加工数据，无法生成对照: {config.CLEAN_CSV}")
    clean = pd.read_csv(config.CLEAN_CSV, dtype={"trip_id": str})
    processed = clean.groupby("trip_id", as_index=False).agg(processed_rows=("time_s", "size"), source_rows_retained=("source_rows", "sum"), energy_wh_1hz=("energy_wh", "sum"), power_max_w_1hz=("power_w", "max"), power_min_w_1hz=("power_w", "min"), split=("split", "first"), split_count=("split", "nunique"))
    if not (processed.split_count == 1).all():
        raise ValueError("同一行程出现在多个数据划分中")
    compared = trips.merge(processed, on="trip_id", how="outer", validate="one_to_one", indicator=True)
    compared["energy_difference_wh"] = compared.energy_wh_1hz - compared.energy_wh_20hz
    compared["energy_difference_percent"] = compared.energy_difference_wh / compared.energy_wh_20hz.abs().replace(0, np.nan) * 100
    compared.to_csv(config.RAW_DATA_PROCESSING_CSV, index=False, encoding="utf-8")
    split_rows = []
    for split, part in compared.groupby("split", sort=True):
        split_rows.append({"split": split, "trip_count": len(part), "raw_rows": int(part.raw_row_count.sum()), "processed_rows": int(part.processed_rows.sum()), "raw_duration_hours": float(part.duration_s.sum() / 3600), "distance_km": float(part.distance_km_20hz.sum()), "net_energy_wh": float(part.energy_wh_20hz.sum()), "trip_energy_median_wh": float(part.energy_wh_20hz.median()), "trip_duration_median_s": float(part.duration_s.median())})
    splits = pd.DataFrame(split_rows)
    splits.to_csv(config.RAW_DATA_SPLIT_CSV, index=False, encoding="utf-8")
    return compared, splits


def _write_report(summary: dict, figures: dict[str, Path]) -> None:
    """功能: 写入原始数据分析说明文档并嵌入全部分析图。
    参数: summary为统计摘要，figures为图表路径映射。
    返回: None。
    调用位置: analyze_raw_data。
    """
    def link(path: Path) -> str:
        return path.name

    def number(value: object) -> str:
        return "—" if pd.isna(value) else f"{float(value):.5g}"

    column_stats = pd.read_csv(config.RAW_DATA_COLUMN_STATS_CSV)
    dictionary_table = "| 字段 | 含义 | 单位 | 缺失数 | 最小值 | P50 | P99 | 最大值 | 零值比例 |\n| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    for item in column_stats.to_dict("records"):
        name = item["column"]
        ratio = "—" if pd.isna(item["zero_ratio"]) else f"{item['zero_ratio']:.2%}"
        dictionary_table += f"| `{name}` | {FIELD_INFO[name][0]} | {FIELD_INFO[name][1]} | {int(item['missing_count'])} | {number(item['min'])} | {number(item['median'])} | {number(item['p99'])} | {number(item['max'])} | {ratio} |\n"
    split_stats = pd.read_csv(config.RAW_DATA_SPLIT_CSV)
    split_table = "| 集合 | 行程数 | 原始20Hz点 | 加工1Hz点 | 时长合计(h) | 距离(km) | 净能耗(Wh) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    for item in split_stats.to_dict("records"):
        split_table += f"| {item['split']} | {item['trip_count']} | {item['raw_rows']:,} | {item['processed_rows']:,} | {item['raw_duration_hours']:.3f} | {item['distance_km']:.2f} | {item['net_energy_wh']:.2f} |\n"

    report = f"""# GECR 原始数据详细分析（5.0）

## 目录

- [1. 分析范围和数据边界](#1-分析范围和数据边界)
- [2. 原始文件和字段统计](#2-原始文件和字段统计)
- [3. 主要统计结果](#3-主要统计结果)
- [4. 图表说明](#4-图表说明)
- [5. 对 5.0 清洗和建模的影响](#5-对-50-清洗和建模的影响)
- [6. 可复现命令](#6-可复现命令)

## 1. 分析范围和数据边界

本目录分析 `{config.SOURCE_DIR.as_posix()}` 下的原始 Excel。生成时间：{summary['generated_at']}。道路目录发现 {summary['real_world_file_count']} 个文件，成功读取 {summary['real_world_read_count']} 个，共 {summary['real_world_raw_rows']:,} 条原始记录；递归发现实验室循环 {summary['lab_file_count']} 个文件，成功读取 {summary['lab_read_count']} 个，共 {summary['lab_raw_rows']:,} 点。二者分别统计，实验室循环不进入当前道路训练结果。清洗后的1 Hz数据在 `{config.PROCESSED_DIR.as_posix()}`。本任务只分析和核对，不重写原始文件、加工表、模型或数据划分。

原始道路表的名义采样间隔为0.05 s（20 Hz）。`PhaseTime`用于时间顺序和采样质量检查；`Time`仅作时钟审计，不把重复时钟误判为重复采样。道路重建功率等于第一通道电压乘电流再取负号；实验室重建功率等于两通道各自电压乘电流之和的负值。放电为正、回馈为负。单位分别为V、A和W；每行能量以功率乘0.05 s再除3600估算Wh。这是名义矩形积分，包含每行一个采样区间，持续时间则是最大减最小PhaseTime，两者相差一个末端采样约定。若采样出现缺口，名义积分不补未知能量。Excel中的`tot_disc`和`tot_char`表头没有可靠物理单位，只审计数值，不作为Wh标签。

## 2. 原始文件和字段统计

- [`raw_source_inventory_5.0.csv`]({link(config.RAW_DATA_SOURCE_INVENTORY_CSV)})：道路和实验室文件数量、字节数、扩展名与读取状态。
- [`raw_file_inventory_5.0.csv`]({link(config.RAW_DATA_FILE_INVENTORY_CSV)})：每个道路文件的路径、字节数、SHA-256、读取状态、行数、字段数和缺少的必要字段；时长、采样、功率和能量见逐行程统计表。
- [`raw_column_statistics_5.0.csv`]({link(config.RAW_DATA_COLUMN_STATS_CSV)})：15 个原始字段的缺失、有限值、分位数、唯一值和零值比例。
- [`raw_sampling_intervals_5.0.csv`]({link(config.RAW_DATA_SAMPLING_STATS_CSV)})：每条道路行程的 20 Hz 采样间隔质量。
- [`raw_trip_statistics_5.0.csv`]({link(config.RAW_DATA_TRIP_STATS_CSV)})：逐行程时长、距离、能量、平均功率、负功率比例和异常计数。
- [`raw_signal_correlations_5.0.csv`]({link(config.RAW_DATA_CORRELATION_CSV)})：原始数值信号与重建功率的 Pearson 相关系数。
- [`raw_field_dictionary_5.0.csv`]({link(config.RAW_DATA_FIELD_DICTIONARY_CSV)})：全部15个道路字段的中文含义、单位、作用和限制。
- [`raw_lab_statistics_5.0.csv`]({link(config.RAW_DATA_LAB_STATS_CSV)})：实验室文件逐循环统计，能耗使用两通道。
- [`raw_lab_column_statistics_5.0.csv`]({link(config.RAW_DATA_LAB_COLUMNS_CSV)})：实验室每个文件各原始字段统计，未提供的道路字段不冒充缺失。
- [`raw_processing_comparison_5.0.csv`]({link(config.RAW_DATA_PROCESSING_CSV)})：原始与现有加工表逐trip对齐、峰值和积分能量对照。
- [`raw_split_statistics_5.0.csv`]({link(config.RAW_DATA_SPLIT_CSV)})：现有train/val/calibration/test划分对应的原始及加工规模。
- [`raw_quality_summary_5.0.json`]({link(config.RAW_DATA_ANALYSIS_SUMMARY_JSON)})：全局机器可读统计及读取异常。
- [`raw_figure_manifest_5.0.json`]({link(config.RAW_DATA_FIGURE_MANIFEST)})：本次全部图的尺寸、dpi、标题、坐标标签和实际显示范围。

道路字段明细（精确值及均值、标准差、P01见CSV；空白数值用“—”，不是零值）：

{dictionary_table}

## 3. 主要统计结果

道路原始记录为 **{summary['real_world_raw_rows']:,}** 条，行程数 **{summary['real_world_read_count']}**；行程时长中位数 **{summary['duration_median_s']:.2f} s**，范围 **{summary['duration_min_s']:.2f}–{summary['duration_max_s']:.2f} s**。各行程中位采样间隔的中位数为 **{summary['delta_median_s']:.5f} s**；大于0.1 s的间隔 **{summary['delta_gt_0_1s_count']:,}** 个，重复PhaseTime **{summary['duplicate_phase_time_count']:,}** 个，倒序 **{summary['road_negative_time_delta_rows']:,}** 个。道路缺失单元格 **{summary['road_missing_cells']:,}** 个，非有限数值 **{summary['road_nonfinite_numeric_cells']:,}** 个，数值解析失败或缺失 **{summary['road_invalid_numeric_cells']:,}** 个。后两类统计分别指无穷值、转数值后NaN，避免重复称为同一种异常。源文件SHA-256重复数为 **{summary['source_sha256_duplicate_files']}**；这只能排除逐字节相同文件，不能排除同一路线重复采集。

原始 20 Hz 重建功率均值为 **{summary['power_mean_w']:.2f} W**，标准差 **{summary['power_std_w']:.2f} W**，P01/P99 为 **{summary['power_p01_w']:.2f}/{summary['power_p99_w']:.2f} W**，负功率比例 **{summary['negative_power_ratio']:.2%}**。负功率是回馈制动或符号约定产生的有效物理现象，不应在清洗时直接当作异常删除。第二电流通道和第二电压通道的全局零值比例分别为 **{summary['current2_zero_ratio']:.2%}** 和 **{summary['voltage2_zero_ratio']:.2%}**，因此 5.0 只使用第一组电压/电流重建功率。

道路总距离 **{summary['road_distance_km']:.2f} km**，净能耗 **{summary['road_net_energy_wh']:.2f} Wh**；正功率积分 **{summary['road_discharge_wh']:.2f} Wh**，负功率能量的绝对值 **{summary['road_regenerated_wh']:.2f} Wh**，二者相减得到净能量。功率极值为 **{summary['power_min_w']:.2f}–{summary['power_max_w']:.2f} W**；车速小于1 km/h的记录占 **{summary['road_stopped_ratio']:.2%}**。`DAScheduleSpeed`为零的比例 **{summary['road_schedule_speed_zero_ratio']:.2%}**。非正第一通道电压记录 **{summary['road_nonpositive_voltage_rows']}**，负车速记录 **{summary['road_negative_speed_rows']}**，经纬度超出地理取值或缺失 **{summary['road_gps_invalid_rows']}**；这些只是明确阈值的检查，零异常不等于传感器已通过独立精度验证。

现有1 Hz数据共 **{summary['processed_rows']:,}** 行，`source_rows`合计 **{summary['retained_source_rows']:,}**，与原始总行数核对；逐行程加工对照完整匹配为 **{summary['processing_trip_ids_match']}**。加工净能耗 **{summary['processed_net_energy_wh']:.2f} Wh**，各行程20 Hz与1 Hz净能耗相对差异绝对值最大 **{summary['processing_energy_difference_abs_max_percent']:.4f}%**；行程正功率峰值下降比例中位数 **{summary['processing_max_peak_reduction_percent_median']:.2f}%**。按均值聚合后仍给部分秒桶赋1 s，是两种积分不完全相同的来源之一；峰值下降与瞬态平滑一致。

现有完整行程划分核对（只读既有标签，不重新划分）：

{split_table}

## 4. 图表说明

### 4.1 行程时长和采样间隔

![行程时长分布]({link(figures['trip_duration'])})

该图按道路文件统计行程持续时间。长尾反映不同道路任务的时长差异，训练和测试应按完整 trip 隔离，不能把同一行程的 20 Hz 行拆散后随机划分。

![采样间隔分布]({link(figures['sampling'])})

该图显示相邻 `PhaseTime` 差值。主峰接近 0.05 s 时说明名义采样稳定；离群间隔、重复时间戳和非递增时间是排序、去重和聚合的依据。

### 4.2 能耗相关信号

![原始功率分布]({link(figures['power_distribution'])})

数据源为全部道路原始电压和电流，横轴功率W，纵轴记录数（对数轴），显示完整功率范围，不压缩或删除极端值。P01/P99为 **{summary['power_p01_w']:.1f}/{summary['power_p99_w']:.1f} W**，负值占 **{summary['negative_power_ratio']:.2%}**。宽动态范围提示逐秒建模难度，但不能仅凭分布断定模型误差来自何种车辆状态。

![速度与功率关系]({link(figures['speed_power'])})

从全部道路原始行固定随机种子42，均匀抽最多30,000点；横轴实际车速km/h、纵轴功率W。相同速度出现多种功率状态时，速度单变量不足以解释功率。坡度、加速度和附件负载是候选因素，图本身不能区分其贡献；长行程被抽中的点更多，不是trip等权散点。

![信号箱线图]({link(figures['signal_boxplot'])})

数据源为全部道路原始行；每种信号单独坐标轴并标明单位，箱体为P25–P75，中线为P50，须线为P01–P99，极端点在图中隐藏但在CSV中保留。避免将温度、电压和瓦特画在同一纵轴而压扁小量纲信号。

![原始信号相关性热图]({link(figures['correlation'])})

数据源为全部道路原始数值信号与重建功率，颜色固定在-1至1。恒零通道的相关系数未定义，以灰色显示，不能用0代替NaN。电流与重建功率的强相关包含标签构造关系，不能据此把电流加入任务前模型；温度、累计计数等的相关可能受trip混杂。此图未包含派生加速度或坡度，不用它声称已经验证这些特征的因果贡献。

### 4.3 行程和质量审计

![行程能量距离关系]({link(figures['trip_energy_distance'])})

每个点是一条道路行程，横轴为按速度积分的距离，纵轴为原始 20 Hz 功率积分能量。离群行程应回到逐文件统计表检查，而不是直接删除。

![行程功率剖面]({link(figures['profiles'])})

从道路trip按时长排序后等间隔选最多12条，每条行程单独面板，横轴为PhaseTime归一化后的相对时间进度0–1，纵轴为重建功率kW（原始W除1000）。各面板共用尺度，标题注明原始trip编号、时长s及净能耗Wh。全部20 Hz曲线直接绘制，未平滑，避免多条叠加遮挡。该展示不按模型结果挑选路线，相对进度图不能替代真实秒级时间轴。

![原始数据质量概览]({link(figures['quality'])})

来自逐行程质量表，横轴为六种质量检查项，纵轴为全体道路记录计数，逐柱标注0值，避免全零数据画对数轴产生空图。缺失单元格与数值解析失败/缺失有重叠，不将各柱之和当作不同坏行数量。质量明细含逐trip异常数和物理取值检查。

### 4.4 实验室、加工与划分对照

![实验室循环统计]({link(figures['lab'])})

来自`raw_lab_statistics_5.0.csv`。左图为循环持续时间s与两通道净能耗Wh，颜色是原始子目录；右图是各循环组文件数。子目录计数为 **{summary['lab_cycle_group_counts']}**。实验室计划速度有定义且两通道可能有效，与道路来源分开分析，不能直接套用道路单通道标签代码后合并训练。

![20Hz与1Hz加工对照]({link(figures['processing'])})

来自`raw_processing_comparison_5.0.csv`。左图为各trip原始20 Hz与加工1 Hz峰值W，一致线便于观察均值聚合后峰值下降；右图为逐trip净能量相对差异%，不改变任一数据源。峰值降低与总能量较稳定是不同性质，不把低整程能耗误差解释为准确恢复每秒瞬态。

![现有数据划分统计]({link(figures['splits'])})

来自`raw_split_statistics_5.0.csv`和现有加工表split标签。左图为trip数，右图为同一集合的原始和加工记录数（百万）。只核对已有划分，不重新划分或按测试结果筛选行程；原始与加工行程一一对齐，另外检查同一trip在加工表内只归属一个split。

![全部道路路线展示]({link(figures['routes'])})

来自全部道路原始经纬度，每40行显示一个点，横纵轴为经度和纬度degree。路线叠加可显示空间集中和重复经过区域；经纬度合法仅检查地理取值范围，不能证明GPS无漂移。本图未设置真实地图比例尺，也不能证明106条trip就是106条互不相关路线。

## 5. 对 5.0 清洗和建模的影响

当前原始文件的质量统计见第3节，不能因清洗代码有排序和去重，就假设实际删过重复点。道路计划速度恒零比例 **{summary['road_schedule_speed_zero_ratio']:.2%}**，不能用作有效调度计划。本轮采用实测速度、后向差分加速度、海拔派生坡度、各自5秒因果SMA及停车标志七维，估计同一已结束秒的功率。剩余行程使用完整实测轨迹回放，不代表真实任务前预测。道路与实验室有效通道不同，要分别核验标签。清洗后的均值聚合平滑功率峰值；此分析不更改训练目标、区间校准或超参数。

原始数据没有载荷字段，不能识别载荷效应。采集日期和时钟不等于独立车辆、驾驶员或天气标签，本分析不推断这些未提供信息。原始20 Hz记录很多，但同trip内高度相关；完整trip隔离可减少时间点泄漏，仍不排除路线重叠。全数据分布和测试集合规模只作描述性审计，不利用测试标签重新选参或裁剪输入。

## 6. 可复现命令

在 `5.0` 目录执行：

```powershell
python main.py analyze-raw
```

分析代码为 [`raw_data_analysis.py`](../../raw_data_analysis.py)，路径和文件名集中在 [`config.py`](../../config.py)。本目录的统计和图表由原始 Excel 当前内容生成，重新下载或替换源数据后应重新运行。
"""
    config.RAW_DATA_ANALYSIS_REPORT.write_text(report, encoding="utf-8")
    # 将详细报告中的全部分析图同步到总报告，保留其已有模型结果与说明。
    if config.REPORT_FILE.exists():
        original = config.REPORT_FILE.read_text(encoding="utf-8")
        start_marker, end_marker = "<!-- RAW_DATA_ANALYSIS_START -->", "<!-- RAW_DATA_ANALYSIS_END -->"
        section = report.split("## 4. 图表说明\n", 1)[1].split("## 5. 对 5.0 清洗和建模的影响", 1)[0]
        section = section.replace("### 4.", "#### C.8.")
        for path in figures.values():
            section = section.replace(f"]({path.name})", f"](./data/{path.name})")
        tables = report.split("## 2. 原始文件和字段统计\n", 1)[1].split("## 3. 主要统计结果", 1)[0]
        for path in config.RAW_DATA_ANALYSIS_DIR.glob("*"):
            tables = tables.replace(f"]({path.name})", f"](./data/{path.name})")
        block = f"{start_marker}\n### C.8 原始数据专项分析（{summary['generated_at']}）\n\n完整报告：[`data/raw_data_readme.md`](./data/raw_data_readme.md)。本次道路{summary['real_world_read_count']}条、{summary['real_world_raw_rows']:,}点；实验室{summary['lab_read_count']}个循环，二者分开统计。新增{len(figures)}张180 dpi PNG及统计表，图像尺度见[`raw_figure_manifest_5.0.json`](./data/raw_figure_manifest_5.0.json)。本节不改变上文模型测试指标。\n\n{tables}{section}{end_marker}\n\n"
        if start_marker in original:
            before, rest = original.split(start_marker, 1)
            _, after = rest.split(end_marker, 1)
            updated = before + block + after.lstrip("\n")
        else:
            updated = original.replace("## D. 产物与复现", block + "## D. 产物与复现", 1)
        config.REPORT_FILE.write_text(updated, encoding="utf-8")


def analyze_raw_data() -> dict:
    """功能: 扫描GECR原始来源并生成详细统计、图表和说明文档。
    参数: 无，原始目录和输出目录从config.py读取。
    返回: 包含文件数、行数、读取异常计数和报告位置的摘要字典。
    调用位置: main.py的analyze-raw模式。
    """
    config.ensure_directories()
    FIGURE_MANIFEST.clear()
    real_dir = config.RAW_DATA_ROAD_DIR
    lab_dir = config.RAW_DATA_LAB_DIR
    real_paths = sorted(real_dir.rglob("*.xlsx"))
    lab_paths = sorted(lab_dir.rglob("*.xlsx"))
    if not real_paths:
        raise FileNotFoundError(f"没有找到道路原始Excel: {real_dir}")
    source_rows = []
    for category, paths in (("real_world_data", real_paths), ("lab_data_m1", lab_paths)):
        for path in paths:
            source_rows.append({"category": category, "source_relative_path": path.relative_to(config.SOURCE_DIR).as_posix(), "file_name": path.name, "suffix": path.suffix.lower(), "size_bytes": int(path.stat().st_size), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "read_status": "pending"})
    trip_frames, trip_stats, errors = [], [], []
    for index, path in enumerate(real_paths, start=1):
        try:
            frame, stats = _read_raw_trip(path)
            trip_frames.append(frame.assign(trip_id=path.stem))
            trip_stats.append(stats)
            source_rows[index - 1]["read_status"] = "ok"
            source_rows[index - 1]["raw_rows"] = len(frame)
        except Exception as exc:
            errors.append({"file": path.name, "error": str(exc)})
            source_rows[index - 1]["read_status"] = f"error: {type(exc).__name__}"
        if index % 10 == 0 or index == len(real_paths):
            print(f"原始道路文件读取: {index}/{len(real_paths)}，成功={len(trip_frames)}，失败={len(errors)}", flush=True)
    if not trip_frames:
        raise RuntimeError("道路原始数据没有成功读取")
    lab_table, lab_errors = _analyse_lab(lab_paths)
    for row in source_rows[len(real_paths):]:
        failed = any(item["source_relative_path"] == row["source_relative_path"] for item in lab_errors)
        row["read_status"] = "error" if failed else "ok"
    raw = pd.concat(trip_frames, ignore_index=True)
    trip_table = pd.DataFrame(trip_stats).sort_values("trip_id").reset_index(drop=True)
    source_table = pd.DataFrame(source_rows)
    source_table.to_csv(config.RAW_DATA_SOURCE_INVENTORY_CSV, index=False, encoding="utf-8")
    file_inventory = source_table[source_table.category == "real_world_data"].merge(trip_table[["trip_id", "file_name", "raw_row_count", "column_count", "missing_required_columns"]], on="file_name", how="left", validate="one_to_one")
    file_inventory.to_csv(config.RAW_DATA_FILE_INVENTORY_CSV, index=False, encoding="utf-8")
    trip_table.to_csv(config.RAW_DATA_TRIP_STATS_CSV, index=False, encoding="utf-8")
    compared, splits = _processing_comparison(trip_table)

    column_rows = []
    for column in RAW_REQUIRED:
        item = _quantiles(raw[column]) if column != "Time" else {"count": len(raw), "missing_count": int(raw[column].isna().sum()), "nonfinite_count": 0, "unique_count": int(raw[column].nunique(dropna=True)), "mean": None, "std": None, "min": None, "p01": None, "median": None, "p99": None, "max": None, "zero_ratio": None}
        column_rows.append({"column": column, "dtype": str(raw[column].dtype), **item})
    pd.DataFrame(column_rows).to_csv(config.RAW_DATA_COLUMN_STATS_CSV, index=False, encoding="utf-8")
    pd.DataFrame([{"column": name, "description_zh": item[0], "unit": item[1], "role": item[2], "limitation": item[3]} for name, item in FIELD_INFO.items()]).to_csv(config.RAW_DATA_FIELD_DICTIONARY_CSV, index=False, encoding="utf-8")
    sampling = trip_table[["trip_id", "raw_row_count", "duration_s", "delta_median_s", "delta_p01_s", "delta_p99_s", "delta_gt_0_1s_count", "delta_lt_0_04s_count", "duplicate_phase_time_count", "negative_phase_time_delta_count", "zero_phase_time_delta_count"]]
    sampling.to_csv(config.RAW_DATA_SAMPLING_STATS_CSV, index=False, encoding="utf-8")

    numeric_frame = raw[SIGNAL_COLUMNS].apply(pd.to_numeric, errors="coerce")
    numeric_frame["reconstructed_power_w"] = -numeric_frame["REESSVoltage"] * numeric_frame["REESSCurrent"]
    corr = numeric_frame.corr(numeric_only=True)
    corr.to_csv(config.RAW_DATA_CORRELATION_CSV, encoding="utf-8")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figures = config.RAW_DATA_FIGURES
    plt.figure(figsize=(10, 5.5)); plt.hist(trip_table.duration_s, bins=18, color="tab:blue", alpha=.8); plt.xlabel("行程时长 (s)"); plt.ylabel("行程数"); _save_plot(figures["trip_duration"], "原始道路行程时长分布")
    delta_values = np.concatenate([pd.to_numeric(frame.PhaseTime, errors="coerce").diff().dropna().to_numpy() for frame in trip_frames])
    delta_counts = pd.Series(delta_values[np.isfinite(delta_values)]).round(6).value_counts().sort_index()
    plt.figure(figsize=(10, 5.5)); plt.bar(delta_counts.index, delta_counts.values, width=.003, color="tab:green", alpha=.85); plt.axvline(.05, color="red", linestyle="--", label="名义0.05 s"); plt.xlabel("相邻 PhaseTime 间隔 (s，四舍五入至1微秒)"); plt.ylabel("相邻记录对数（计数）"); plt.legend(); _save_plot(figures["sampling"], "原始20 Hz采样间隔分布")
    power = numeric_frame.reconstructed_power_w.replace([np.inf, -np.inf], np.nan).dropna()
    plt.figure(figsize=(10, 5.5)); plt.hist(power, bins=160, color="tab:orange", alpha=.85); plt.axvline(0, color="black", linewidth=.8); plt.yscale("log"); plt.xlabel("重建电池功率 (W，全范围)"); plt.ylabel("原始记录数（对数轴）"); _save_plot(figures["power_distribution"], "原始20 Hz电池功率分布")
    sample = numeric_frame.sample(min(30000, len(numeric_frame)), random_state=42); plt.figure(figsize=(9, 6)); plt.scatter(sample.DAActualSpeed, sample.reconstructed_power_w, s=2, alpha=.18, color="tab:purple"); plt.xlabel("实际速度 (km/h)"); plt.ylabel("重建电池功率 (W)"); _save_plot(figures["speed_power"], "实际速度与重建功率关系")
    box_columns = ["DAActualSpeed", "REESSCurrent", "REESSVoltage", "tempAmb", "elevation", "gear", "reconstructed_power_w"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 8))
    for ax, column in zip(axes.flat, box_columns):
        values = numeric_frame[column].replace([np.inf, -np.inf], np.nan).dropna()
        ax.boxplot([values], showfliers=False, whis=(1, 99))
        ax.set(title=column, ylabel=FIELD_INFO.get(column, (None, "W"))[1], xticks=[])
        ax.grid(axis="y", alpha=.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.05, .5, "各信号独立坐标和单位\n箱体：P25–P75\n中线：P50\n须线：P01–P99\n极值保留在CSV中", va="center")
    _save_plot(figures["signal_boxplot"], "原始信号分布箱线图（不混用不同单位）")
    plt.figure(figsize=(9, 6)); plt.scatter(trip_table.distance_km_20hz, trip_table.energy_wh_20hz, s=25, alpha=.75, color="tab:red"); plt.xlabel("按速度积分距离 (km)"); plt.ylabel("20 Hz积分净能耗 (Wh)"); _save_plot(figures["trip_energy_distance"], "行程距离与原始积分净能耗")
    quality = trip_table[["missing_value_count", "invalid_numeric_count", "duplicate_phase_time_count", "negative_phase_time_delta_count", "zero_phase_time_delta_count", "delta_gt_0_1s_count"]]
    plt.figure(figsize=(11, 5.5)); xpos = np.arange(len(quality.columns)); totals = quality.sum(); plt.bar(xpos, totals, color="tab:green"); plt.xticks(xpos, ["缺失单元格", "数值解析失败/缺失", "重复时间", "时间倒序", "零时间间隔", "大于0.1s间隔"], rotation=15); plt.ylim(0, max(1., float(totals.max()) * 1.15));
    for x, value in zip(xpos, totals):
        plt.text(x, value + max(.02, float(totals.max()) * .015), f"{int(value):,}", ha="center")
    plt.ylabel("全体道路记录计数（非互斥）"); _save_plot(figures["quality"], "原始数据质量检查（零计数也明确显示）")
    # 分面显示代表行程，保留20Hz瞬态并统一功率尺度。
    _plot_power_profiles(trip_frames, trip_table)
    cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("lightgray")
    plt.figure(figsize=(12, 10)); plt.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto"); plt.colorbar(label="Pearson r（灰色=常量信号，相关系数未定义）"); plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right"); plt.yticks(range(len(corr.index)), corr.index); _save_plot(figures["correlation"], "原始信号相关性热图")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for group, part in lab_table.groupby("cycle_group", sort=True):
        axes[0].scatter(part.duration_s, part.energy_wh_20hz_two_channels, label=group, s=18, alpha=.7)
    axes[0].set(xlabel="实验室循环时长 (s)", ylabel="两通道净能耗 (Wh)"); axes[0].legend(fontsize=7)
    counts = lab_table.groupby("cycle_group").size(); axes[1].bar(counts.index, counts.values); axes[1].set(xlabel="原始实验室子目录", ylabel="循环文件数"); axes[1].tick_params(axis="x", rotation=25)
    _save_plot(figures["lab"], "实验室循环独立统计（不混入道路训练集）")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5)); axes[0].scatter(compared.power_max_w, compared.power_max_w_1hz, s=14, alpha=.6); limits = [0., float(compared.power_max_w.max())]; axes[0].plot(limits, limits, "r--"); axes[0].set(xlabel="原始20 Hz行程峰值功率 (W)", ylabel="现有1 Hz行程峰值功率 (W)"); axes[1].hist(compared.energy_difference_percent, bins=20); axes[1].set(xlabel="1 Hz相对20 Hz净能耗差异 (%)", ylabel="行程数"); _save_plot(figures["processing"], "原始与加工数据对照：瞬态平滑和能量变化")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5)); axes[0].bar(splits.split, splits.trip_count); axes[0].set(xlabel="现有完整行程划分", ylabel="行程数"); axes[1].bar(splits.split, splits.raw_rows / 1e6, label="20 Hz原始（百万点）"); axes[1].bar(splits.split, splits.processed_rows / 1e6, label="1 Hz加工（百万点）"); axes[1].set(xlabel="现有完整行程划分", ylabel="记录数（百万）"); axes[1].legend(); _save_plot(figures["splits"], "按现有行程划分核对原始记录和加工记录")
    fig, ax = plt.subplots(figsize=(10, 7))
    for frame in trip_frames:
        values = frame[["long", "lat"]].apply(pd.to_numeric, errors="coerce")
        values = values[values["long"].between(-180, 180) & values.lat.between(-90, 90)]
        ax.plot(values["long"].iloc[::40], values.lat.iloc[::40], linewidth=.5, alpha=.3)
    ax.set(xlabel="经度 (degree)", ylabel="纬度 (degree)")
    _save_plot(figures["routes"], f"全部{len(trip_frames)}条道路行程GPS轨迹（每40点显示一点）")

    summary = {
        "real_world_file_count": int(len(real_paths)), "real_world_read_count": int(len(trip_frames)), "real_world_raw_rows": int(len(raw)), "lab_file_count": int(len(lab_paths)), "read_errors": errors,
        "duration_min_s": float(trip_table.duration_s.min()), "duration_median_s": float(trip_table.duration_s.median()), "duration_max_s": float(trip_table.duration_s.max()),
        "delta_median_s": float(trip_table.delta_median_s.median()), "delta_gt_0_1s_count": int(trip_table.delta_gt_0_1s_count.sum()), "duplicate_phase_time_count": int(trip_table.duplicate_phase_time_count.sum()),
        "power_mean_w": float(power.mean()), "power_std_w": float(power.std()), "power_p01_w": float(power.quantile(.01)), "power_p99_w": float(power.quantile(.99)), "negative_power_ratio": float((power < 0).mean()),
        "current2_zero_ratio": float((numeric_frame.REESSCurrent2 == 0).mean()), "voltage2_zero_ratio": float((numeric_frame.REESSVoltage2 == 0).mean()),
        "raw_required_columns": RAW_REQUIRED, "nominal_sampling_seconds": 0.05, "analysis_version": "raw_quality_analysis_v1", "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lab_read_count": int(len(lab_table)), "lab_raw_rows": int(lab_table.raw_rows.sum()), "lab_errors": lab_errors,
        "lab_cycle_group_counts": {str(k): int(v) for k, v in lab_table.groupby("cycle_group").size().items()},
        "road_missing_cells": int(trip_table.missing_value_count.sum()), "road_nonfinite_numeric_cells": int(trip_table.nonfinite_numeric_count.sum()),
        "road_invalid_numeric_cells": int(trip_table.invalid_numeric_count.sum()), "road_nonpositive_voltage_rows": int(trip_table.nonpositive_voltage_count.sum()),
        "road_negative_speed_rows": int(trip_table.negative_speed_count.sum()), "road_gps_invalid_rows": int(trip_table.gps_invalid_count.sum()),
        "road_negative_time_delta_rows": int(trip_table.negative_phase_time_delta_count.sum()),
        "power_min_w": float(power.min()), "power_max_w": float(power.max()),
        "road_stopped_ratio": float((numeric_frame.DAActualSpeed < 1).mean()),
        "road_schedule_speed_zero_ratio": float((numeric_frame.DAScheduleSpeed == 0).mean()),
        "road_discharge_wh": float(trip_table.discharge_wh_20hz.sum()), "road_regenerated_wh": float(trip_table.regenerated_wh_20hz.sum()),
        "road_net_energy_wh": float(trip_table.energy_wh_20hz.sum()), "road_distance_km": float(trip_table.distance_km_20hz.sum()),
        "processed_rows": int(compared.processed_rows.sum()), "retained_source_rows": int(compared.source_rows_retained.sum()),
        "processed_net_energy_wh": float(compared.energy_wh_1hz.sum()), "processing_energy_difference_abs_max_percent": float(compared.energy_difference_percent.abs().max()),
        "processing_max_peak_reduction_percent_median": float(((1 - compared.power_max_w_1hz / compared.power_max_w) * 100).median()),
        "processing_trip_ids_match": bool((compared["_merge"] == "both").all()),
        "road_unique_clock_values": int(raw.Time.nunique()), "source_sha256_duplicate_files": int(source_table.sha256.duplicated().sum()),
        "figure_manifest": config.RAW_DATA_FIGURE_MANIFEST.name,
    }
    config.RAW_DATA_ANALYSIS_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    config.RAW_DATA_FIGURE_MANIFEST.write_text(json.dumps(FIGURE_MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(summary, figures)
    return {"real_world_files": len(real_paths), "lab_files": len(lab_paths), "raw_rows": len(raw), "read_errors": len(errors) + len(lab_errors), "output_dir": str(config.RAW_DATA_ANALYSIS_DIR), "report": str(config.RAW_DATA_ANALYSIS_REPORT)}


if __name__ == "__main__":
    print(json.dumps(analyze_raw_data(), ensure_ascii=False, indent=2))
