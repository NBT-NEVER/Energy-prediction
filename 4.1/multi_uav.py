# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: multi_uav.py
# 开发时间: 2026-11-09
# 文件名: multi_uav.py
# 功能说明: 合并四架无人机数据并调度独立TCN训练、在线能耗区间校准与结果展示
# 版本号：4.1

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import (UAV_IDS, UAV_NAMES, UAV_SOURCE_MAPPING, MULTI_UAV_DATA_DIR,
                    MULTI_UAV_OUT_DIR, MULTI_UAV_REPORT, MULTI_UAV_METRICS,
                    MULTI_UAV_STAGES, MULTI_UAV_FIGURES, MULTI_UAV_VERIFICATION, build_uav_config, ensure_directories)
from data_utils import (BASE_FEATURE_COLUMNS, MODEL_BASE_FEATURE_COLUMNS, FEATURE_COLUMNS,
                        SMA_FEATURE_COLUMNS, load_raw_flights, build_planning_frame,
                        split_by_flight, save_json, MOTOR_ON_POWER_THRESHOLD_W,
                        AIRBORNE_HORIZONTAL_THRESHOLD_M, AIRBORNE_VERTICAL_THRESHOLD_M)

MAX_GAP_SECONDS = 2.0
SCHEMA_VERSION = "4.1-four-uav-14d-v1"

def _continuous_stage(evidence: np.ndarray) -> np.ndarray:
    """功能: 按DJI标准填充首末证据间连续状态。
    参数: evidence为原始采样点布尔证据。
    返回: 仅含0和1的状态数组。
    调用位置: _read_ready_file。
    """
    result = np.zeros(len(evidence), dtype=np.int8)
    indices = np.flatnonzero(evidence)
    if len(indices):
        result[indices[0]:indices[-1] + 1] = 1
    return result


def _payload_from_name(name: str) -> float:
    """功能: 从AMOVFLY文件名读取载荷克数。
    参数: name为飞行文件名。
    返回: 载荷质量，单位为克。
    调用位置: _read_ready_file。
    """
    match = re.search(r"_P(\d+)", name)
    return float(match.group(1)) if match else 0.0


def _read_ready_file(path: Path, step_seconds: float = 0.2) -> tuple[pd.DataFrame, dict]:
    """功能: 清洗单个ready飞行文件并重采样到0.2秒网格。
    参数: path为ready CSV路径。
    返回: 加工数据和该文件的审计摘要。
    调用位置: build_dataset。
    """
    frame = pd.read_csv(path, encoding="utf-8-sig")
    rows_original = len(frame)
    required = ["time", "wind_speed", "wind_angle", "gps_x", "gps_y", "gps_z",
                "v_x", "v_y", "v_z", "battery_voltage", "battery_current"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name}缺少字段: {missing}")
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    rows_finite = len(frame)
    frame = frame.sort_values("time", kind="stable").drop_duplicates("time", keep="first")
    rows_unique = len(frame)
    if len(frame) < 20:
        raise ValueError(f"{path.name}有效样本不足")
    # 保留完整记录，避免裁剪掉停机和原地启动阶段。
    time_values = frame.time.to_numpy(float)
    gaps = np.diff(time_values)
    if len(gaps) and float(gaps.max()) > MAX_GAP_SECONDS:
        raise ValueError(f"{path.name}存在{gaps.max():.3f}s长断点")
    time_s = time_values - time_values[0]
    duration = float(time_s[-1])
    grid = np.arange(0.0, duration, step_seconds)
    if len(grid) < 2:
        raise ValueError(f"{path.name}时间范围不足")

    wind_angle = np.deg2rad(frame.wind_angle.to_numpy(float))
    relative_position = frame[["gps_x", "gps_y", "gps_z"]].to_numpy(float, copy=True)
    relative_position -= relative_position[0]
    payload = _payload_from_name(path.name)
    source_power = np.maximum(frame.battery_voltage.to_numpy(float) * frame.battery_current.to_numpy(float), 0.0)
    motor_source = _continuous_stage(source_power >= MOTOR_ON_POWER_THRESHOLD_W)
    airborne_evidence = (np.hypot(relative_position[:, 0], relative_position[:, 1]) >= AIRBORNE_HORIZONTAL_THRESHOLD_M
                         ) | (np.abs(relative_position[:, 2]) >= AIRBORNE_VERTICAL_THRESHOLD_M)
    airborne_source = _continuous_stage(airborne_evidence) * motor_source
    match = re.match(r"Uav([YRG])_", path.stem)
    if match is None:
        raise ValueError(f"{path.name}未知机型")
    uav_type = {"Y": 1, "R": 2, "G": 3}[match.group(1)]
    raw_energy_wh = float(np.trapezoid(source_power, time_s) / 3600.0)
    values = {
        "time_s": time_s,
        "position_x_m": relative_position[:, 0],
        "position_y_m": relative_position[:, 1],
        "position_z_m": relative_position[:, 2],
        "wind_sensor_sin_mps": frame.wind_speed.to_numpy(float) * np.sin(wind_angle),
        "wind_sensor_cos_mps": frame.wind_speed.to_numpy(float) * np.cos(wind_angle),
        "payload_g": np.full(len(frame), payload, dtype=float),
        "speed_mps": np.sqrt((frame[["v_x", "v_y", "v_z"]].to_numpy(float) ** 2).sum(axis=1)),
        "vertical_speed_mps": frame.v_z.to_numpy(float),
        "uav_type": np.full(len(frame), uav_type, dtype=np.int8),
        "power_w": source_power,
    }
    output = pd.DataFrame({name: np.interp(grid, time_s, data) for name, data in values.items()})
    output["time_s"] = grid
    output["time"] = grid
    output["task_duration_s"] = duration
    # 与DJI相同，分别插值并四舍五入二进制状态，再合并成0/1/2，禁止直接插值三级标签。
    output["planned_motor_on"] = np.rint(np.interp(grid, time_s, motor_source)).astype(np.int8)
    output["planned_airborne"] = np.rint(np.interp(grid, time_s, airborne_source)).astype(np.int8)
    output["planned_airborne"] = np.minimum(output.planned_airborne, output.planned_motor_on)
    output["planned"] = output.planned_motor_on + output.planned_airborne
    output["uav_type"] = uav_type
    output["power_w"] = np.maximum(output.power_w, 0.0)
    output["dt_seconds"] = step_seconds
    output.loc[output.index[-1], "dt_seconds"] = duration - grid[-1]
    # 用实际最后残余区间替代整步后，再次守恒校准。
    resampled_energy_wh = float((output.power_w * output.dt_seconds / 3600.0).sum())
    if raw_energy_wh > 0 and resampled_energy_wh <= 0:
        raise ValueError(f"{path.name}无法进行能量守恒重采样")
    output["power_w"] *= raw_energy_wh / resampled_energy_wh if resampled_energy_wh > 0 else 0.0
    output["energy_interval_wh"] = output.power_w * output.dt_seconds / 3600.0
    return output, {
        "source_file": str(path), "rows_source": int(len(frame)), "rows_resampled": int(len(output)),
        "rows_original": rows_original, "rows_invalid": rows_original - rows_finite,
        "rows_duplicate_time": rows_finite - rows_unique, "rows_trimmed": rows_unique - len(frame),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "duration_s": duration, "raw_energy_wh": raw_energy_wh,
        "resampled_energy_wh": float(output.energy_interval_wh.sum()),
        "max_source_gap_s": float(gaps.max()) if len(gaps) else 0.0,
        "uav_type": uav_type,
        "status_quality_flag": "ok" if airborne_source.any() else "no_airborne_evidence" if motor_source.any() else "no_motor_on_evidence",
        **{f"planned_{state}_rows": int(output.planned.eq(state).sum()) for state in (0, 1, 2)},
    }


def _simultaneous_groups(names: list[str], source_dir: Path) -> dict[str, int]:
    """功能: 将Multi-UAV清单中的同时飞行合并为同一拆分组。
    参数: names为ready文件名列表。
    返回: 文件名到分组编号的映射。
    调用位置: build_dataset。
    """
    parent = {name: name for name in names}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        if left in parent and right in parent:
            parent[find(right)] = find(left)

    sheet = source_dir / "Multi-Uav_infosheet.csv"
    if sheet.exists():
        info = pd.read_csv(sheet, encoding="utf-8-sig")
        for _, row in info.iterrows():
            members = [str(row[column]) + ".csv" for column in ("Uav1", "Uav2", "Uav3")
                       if column in row and str(row[column]) not in {"/", "nan"}]
            members = [member for member in members if member in parent]
            for member in members[1:]:
                union(members[0], member)
    roots = {root: index for index, root in enumerate(sorted({find(name) for name in names}))}
    return {name: roots[find(name)] for name in names}


def validate_combined(frame: pd.DataFrame) -> dict:
    """功能: 检查合并表的机型、时间、划分隔离和能耗恒等式。
    参数: frame为包含四架无人机的合并数据表。
    返回: 无交叉与能耗守恒审计字典。
    调用位置: prepare_four_uav_dataset、测试。
    """

    required = BASE_FEATURE_COLUMNS + ["flight", "route", "split", "split_role", "dt_seconds",
                                       "power_w", "energy_interval_wh", "source_energy_wh", "group_id"]
    if set(required) - set(frame):
        raise ValueError(f"四机数据缺少字段: {sorted(set(required) - set(frame))}")
    if set(frame.uav_type.unique()) != set(UAV_IDS):
        raise ValueError("合并数据必须包含1至4四种机型")
    if not np.isfinite(frame[BASE_FEATURE_COLUMNS + ["power_w", "dt_seconds", "energy_interval_wh"]].to_numpy(float)).all():
        raise ValueError("合并数据含非有限数值")
    if frame.duplicated(["flight", "time_s"]).any() or frame.groupby("flight").uav_type.nunique().max() != 1:
        raise ValueError("flight/time重复或同一flight混有机型")
    if frame.groupby("flight").split.nunique().max() != 1 or frame.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("完整flight或同时飞行关联组跨越划分")
    if not frame.planned.isin([0, 1, 2]).all():
        raise ValueError("planned编码不合法")
    if not np.array_equal(frame.planned, frame.planned_motor_on + frame.planned_airborne):
        raise ValueError("planned与状态审计列不一致")
    if (frame.planned_airborne > frame.planned_motor_on).any():
        raise ValueError("离地状态超出电机运行状态")
    if not np.allclose(frame.dt_seconds, 0.2):
        raise ValueError("模型离散步长必须为0.2秒")
    delta = frame.groupby("flight", sort=False).time_s.diff().dropna()
    if not np.allclose(delta, 0.2, atol=1e-8):
        raise ValueError("flight内部时间步长不一致")
    if not np.allclose(frame.energy_interval_wh, frame.power_w * frame.dt_seconds / 3600, rtol=1e-10, atol=1e-12):
        raise ValueError("区间能量与功率不一致")
    totals = frame.groupby("flight").agg(actual=("energy_interval_wh", "sum"), source=("source_energy_wh", "first"))
    error = ((totals.actual - totals.source).abs() / totals.source.abs().clip(lower=1e-12)).max()
    if error > 1e-8:
        raise ValueError("合并加工破坏源任务能量守恒")
    return {"finite": True, "split_overlap": False, "group_overlap": False,
            "uav_type_enters_model": False, "maximum_energy_error_percent": float(error * 100)}


def prepare_four_uav_dataset(cfg, force: bool = False) -> dict:
    """功能: 从两类原始数据构造同表存储、以机型编码区分的四机数据集。
    参数: cfg提供原始源和新数据路径，force控制显式重建。
    返回: 数据摘要、源指纹、拒收记录和逐机型规模。
    调用位置: main.py的prepare/all、prepare_data.py。
    """

    ensure_directories(cfg)
    if cfg.dataset_summary_json.exists() and not force:
        summary = json.loads(cfg.dataset_summary_json.read_text(encoding="utf-8"))
        if summary.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("四机数据契约过期，请--force-prepare")
        for name, digest in summary["sha256"].items():
            if hashlib.sha256((cfg.processed_dir / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"加工数据指纹变化: {name}")
        return summary
    raw = load_raw_flights(cfg)
    dji, _ = build_planning_frame(raw, cfg)
    dji, _ = split_by_flight(dji, cfg)
    dji["uav_type"] = 1
    dji["source_dataset"] = "dji_matrice_100_data"
    dji["source_flight"] = dji.flight.astype(str)
    dji["group_id"] = "DJI_" + dji.source_flight
    dji["source_energy_wh"] = dji.raw_energy_wh
    dji["source_file"] = str(cfg.source_archive) + "::flights.csv"
    val_ids = sorted(dji.loc[dji.split.eq("val"), "flight"].unique())
    calibration_ids = set(val_ids[1::2])
    dji["split_role"] = np.where(dji.split.eq("val"),
                                 np.where(dji.flight.isin(calibration_ids), "calibration", "selection"), dji.split)
    source_dir = cfg.amovfly_root / "sourse"
    files = sorted(path for scene in ("FAFS", "FAVS", "VAFS", "VAVS", "Random")
                   for path in (source_dir / scene / scene).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"AMOVFLY ready CSV不存在: {source_dir}")
    accepted, audits, rejected = [], [], []
    for path in files:
        try:
            table, audit = _read_ready_file(path, cfg.resample_seconds)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            rejected.append({"source_file": str(path), "reason": str(exc)})
            continue
        table["source_file"] = str(path)
        table["source_flight"] = path.stem
        table["route"] = path.parent.name
        table["source_dataset"] = "AMOVFLY-Dataset"
        table["source_energy_wh"] = audit["raw_energy_wh"]
        table["uav_type"] = table.uav_type.astype(int) + 1
        # 保留每个原采样区间能量，尾窗换算为0.2秒等效功率。
        table["source_dt_seconds"] = table.dt_seconds
        table["dt_seconds"] = cfg.resample_seconds
        table["power_w"] = table.energy_interval_wh * 3600.0 / cfg.resample_seconds
        table["task_duration_s"] = len(table) * cfg.resample_seconds
        # 风角统一为北向顺时针，与原4.1部署接口相同。
        table["wind_speed"] = np.hypot(table.wind_sensor_sin_mps, table.wind_sensor_cos_mps)
        table["wind_angle"] = np.arctan2(table.wind_sensor_sin_mps, table.wind_sensor_cos_mps)
        accepted.append(table)
        audits.append(audit)
    groups = _simultaneous_groups([str(t.source_flight.iloc[0]) + ".csv" for t in accepted], source_dir)
    unique = np.array(sorted(set(groups.values())), dtype=int)
    np.random.default_rng(cfg.random_seed).shuffle(unique)
    n_train, n_val = round(len(unique) * .70), round(len(unique) * .15)
    split_map = {g: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, g in enumerate(unique)}
    calibration_groups = set(sorted(g for g, split in split_map.items() if split == "val")[1::2])
    for index, table in enumerate(accepted, start=10000):
        group = groups[str(table.source_flight.iloc[0]) + ".csv"]
        split = split_map[group]
        table["flight"] = index
        table["group_id"] = f"AMOV_{group}"
        table["split"] = split
        table["split_role"] = ("calibration" if group in calibration_groups else "selection") if split == "val" else split
    columns = ["flight", "uav_type", "source_dataset", "source_flight", "source_file", "group_id", "route", "split", "split_role",
               "time", *[x for x in BASE_FEATURE_COLUMNS if x != "uav_type"],
               "planned_motor_on", "planned_airborne", "dt_seconds", "power_w", "energy_interval_wh", "source_energy_wh"]
    frame = pd.concat([dji[columns], *[table[columns] for table in accepted]], ignore_index=True).sort_values(["flight", "time"], kind="stable").reset_index(drop=True)
    checks = validate_combined(frame)
    tables = {"all_4.1.csv": frame, **{f"{s}_4.1.csv": frame.loc[frame.split.eq(s)] for s in ("train", "val", "test")}}
    fingerprints = {}
    for name, table in tables.items():
        path = cfg.processed_dir / name
        table.to_csv(path, index=False, encoding="utf-8")
        fingerprints[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    pd.DataFrame(audits).to_csv(cfg.processed_dir / "amovfly_source_audit.csv", index=False, encoding="utf-8")
    counts = []
    for (uav, split, role), group in frame.groupby(["uav_type", "split", "split_role"], sort=True):
        counts.append({"uav_type": int(uav), "name": UAV_NAMES[int(uav)], "split": split, "role": role,
                       "rows": len(group), "flights": int(group.flight.nunique())})
    metadata = {"schema_version": SCHEMA_VERSION, "model_input_dimension": len(FEATURE_COLUMNS),
                "feature_columns": MODEL_BASE_FEATURE_COLUMNS, "model_feature_columns": FEATURE_COLUMNS,
                "sma_feature_columns": SMA_FEATURE_COLUMNS, "uav_mapping": UAV_SOURCE_MAPPING,
                "routing_only_columns": ["uav_type"], "wind_angle": "atan2(east,north), radians",
                "split_policy": "DJI原4.1完整flight留出；AMOVFLY完整flight及同时飞行组70/15/15；val组交替分selection/calibration",
                "input_boundary": "历史位置、风和状态取自实飞记录，属于规划代理回放，不代表独立真实计划轨迹的部署验证"}
    save_json(cfg.feature_meta_json, metadata)
    summary = {**metadata, "rows": len(frame), "flights": int(frame.flight.nunique()), "uav_counts": counts,
               "source_dji_sha256": hashlib.sha256(cfg.source_archive.read_bytes()).hexdigest(),
               "amovfly_source_files": len(files), "accepted_amovfly_flights": len(accepted), "rejected": rejected,
               "consistency_checks": checks, "sha256": fingerprints}
    save_json(cfg.dataset_summary_json, summary)
    return summary


def simulate_uav(frame: pd.DataFrame, baseline: np.ndarray, cfg, factor: float,
                 covariance: float, residual_std: float, task_scale: float = 1.0,
                 window_scale: float = 1.0, keep_trace: bool = True) -> dict:
    """功能: 顺序回放单机数据，窗口预测在观测前形成，观测后重算任务终值区间。
    参数: frame和baseline同序，cfg和其余参数指定RLS及区间配置，keep_trace控制详细输出。
    返回: 功率/窗口/航段/任务终值轨迹表和任务能耗选择分数。
    调用位置: calibrate_uav_rls、evaluate_uav。
    """

    from model import DynamicEnergyRLS
    steps = round(cfg.rls_window_seconds / cfg.resample_seconds)
    flights, windows, traces, samples = [], [], [], []
    for flight_id, group in frame.groupby("flight", sort=False):
        ids = group.index.to_numpy()
        base = baseline[ids] * cfg.resample_seconds / 3600
        actual = group.energy_interval_wh.to_numpy(float)
        base_suffix = np.r_[np.cumsum(base[::-1])[::-1], 0.0]
        actual_prefix = np.r_[0.0, np.cumsum(actual)]
        total_actual = float(actual.sum())
        rls = DynamicEnergyRLS(factor, covariance, task_scale, residual_std, window_scale)
        predicted_sum = 0.0
        if keep_trace:
            details = rls.interval_components(float(base.sum()), cfg.default_confidence, len(base) / steps)
            traces.append({"flight": flight_id, "uav_type": cfg.uav_id, "time_s": 0.0, "progress": 0.0,
                           "observed_windows": 0, "consumed_energy_wh": 0.0, "actual_final_energy_wh": total_actual,
                           "predicted_final_energy_wh": details["mean_wh"], "predicted_final_lower_wh": details["lower_wh"],
                           "predicted_final_upper_wh": details["upper_wh"], "interval_width_wh": details["upper_wh"]-details["lower_wh"],
                           "rls_update_applied": False, "stage": "initial", **details})
        for start in range(0, len(base), steps):
            end = min(start + steps, len(base))
            fraction = (end-start) / steps
            baseline_window, actual_window = float(base[start:end].sum()), float(actual[start:end].sum())
            prediction = rls.predict_energy(baseline_window, fraction)
            predicted_sum += prediction
            remaining_windows = (len(base)-end)/steps
            if keep_trace:
                lo, hi = rls.interval(baseline_window, cfg.default_confidence, fraction, scale=window_scale)
                weights = base[start:end]/baseline_window if baseline_window > 1e-12 else np.full(end-start, 1/(end-start))
                samples.append(pd.DataFrame({"flight": flight_id, "uav_type": cfg.uav_id,
                    "time_s": group.time_s.to_numpy(float)[start:end], "actual_power_w": group.power_w.to_numpy(float)[start:end],
                    "tcn_power_w": baseline[ids[start:end]], "rls_power_w": prediction*weights*3600/cfg.resample_seconds}))
                windows.append({"flight": flight_id, "window": start//steps, "is_complete": end-start == steps,
                    "actual_energy_wh": actual_window, "tcn_energy_wh": baseline_window, "rls_energy_wh": prediction,
                    "lower_wh": lo, "upper_wh": hi, "raw_radius_wh": max(hi-prediction, prediction-lo)/window_scale})
                before = rls.interval_components(float(base_suffix[end]), cfg.default_confidence, remaining_windows)
            complete = end-start == steps
            if complete:
                rls.update_window(baseline_window, actual_window)
            if keep_trace:
                details = rls.interval_components(float(base_suffix[end]), cfg.default_confidence, remaining_windows)
                consumed = float(actual_prefix[end])
                traces.append({"flight": flight_id, "uav_type": cfg.uav_id, "time_s": end*cfg.resample_seconds,
                    "progress": end/len(base), "observed_windows": rls.update_count, "consumed_energy_wh": consumed,
                    "actual_final_energy_wh": total_actual, "predicted_final_energy_wh": consumed+details["mean_wh"],
                    "predicted_final_lower_wh": consumed+details["lower_wh"], "predicted_final_upper_wh": consumed+details["upper_wh"],
                    "interval_width_wh": details["upper_wh"]-details["lower_wh"],
                    "before_lower_wh": consumed+before["lower_wh"], "before_upper_wh": consumed+before["upper_wh"],
                    "before_prediction_wh": consumed+before["mean_wh"],
                    "window_actual_wh": actual_window, "window_baseline_wh": baseline_window,
                    "window_prediction_wh": prediction, "recent_residual_wh": rls.last_residual_wh,
                    "theta_bias": float(rls.theta[0]), "theta_scale": float(rls.theta[1]),
                    "rls_update_applied": complete, "stage": "feedback" if complete else "tail", **details})
        flights.append({"flight": flight_id, "uav_type": cfg.uav_id, "route": group.route.iloc[0],
                        "actual_energy_wh": total_actual, "tcn_energy_wh": float(base.sum()),
                        "rls_energy_wh": predicted_sum, "updates": rls.update_count})
    flight_table = pd.DataFrame(flights)
    score = float(np.abs(flight_table.actual_energy_wh-flight_table.rls_energy_wh).sum()/max(flight_table.actual_energy_wh.sum(),1e-12)*100)
    return {"flights": flight_table, "windows": pd.DataFrame(windows), "trace": pd.DataFrame(traces),
            "samples": pd.concat(samples, ignore_index=True) if samples else pd.DataFrame(),
            "flight_energy_wape_percent": score}


def _residual_prior(frame: pd.DataFrame, baseline: np.ndarray, cfg) -> float:
    """功能: 用选择分区完整窗口残差估计初始噪声尺度。
    参数: frame、baseline为同序选择数据，cfg给出窗口长度。
    返回: 残差RMSE，Wh。
    调用位置: calibrate_uav_rls。
    """

    residual = (frame.power_w.to_numpy(float)-baseline)*cfg.resample_seconds/3600
    steps = round(cfg.rls_window_seconds/cfg.resample_seconds)
    rows = []
    for _, group in frame.groupby("flight", sort=False):
        values = residual[group.index.to_numpy()]
        full = len(values)//steps*steps
        rows.extend(values[:full].reshape(-1,steps).sum(axis=1))
    return max(float(np.sqrt(np.mean(np.square(rows)))), 1e-6)


def calibrate_uav_rls(cfg) -> dict:
    """功能: 在选择flight搜索RLS参数，并在独立校准flight冻结区间倍率。
    参数: cfg为单机配置。
    返回: 选定参数、尺度与严格分区记录。
    调用位置: train.tune_rls。
    """

    from train import load_tables, predict_frame
    _, val, _ = load_tables(cfg)
    selection = val.loc[val.split_role.eq("selection")].sort_values(["flight","time"]).reset_index(drop=True)
    calibration = val.loc[val.split_role.eq("calibration")].sort_values(["flight","time"]).reset_index(drop=True)
    if selection.empty or calibration.empty:
        raise ValueError("每个机型均需独立的selection和calibration flight")
    base_selection, base_calibration = predict_frame(selection,cfg), predict_frame(calibration,cfg)
    prior = _residual_prior(selection,base_selection,cfg)
    rows = []
    for factor in cfg.rls_forgetting_factors:
        for covariance in cfg.rls_initial_covariances:
            result = simulate_uav(selection,base_selection,cfg,factor,covariance,prior,keep_trace=False)
            rows.append({"forgetting_factor": factor,"initial_covariance":covariance,
                         "flight_energy_wape_percent":result["flight_energy_wape_percent"]})
    tuning = pd.DataFrame(rows).sort_values("flight_energy_wape_percent")
    tuning.to_csv(cfg.rls_tuning_csv,index=False,encoding="utf-8")
    best=tuning.iloc[0]
    output=simulate_uav(calibration,base_calibration,cfg,float(best.forgetting_factor),float(best.initial_covariance),prior)
    trace=output["trace"]
    active=trace.loc[trace.observed_windows.gt(0)&trace.horizon_windows.gt(0)]
    # 每个flight取最坏时间点，避免长任务以大量高度相关时间点主导校准。
    scores=(active.assign(score=(active.actual_final_energy_wh-active.predicted_final_energy_wh).abs()/active.radius_wh.clip(lower=1e-12))
            .groupby("flight").score.max().to_numpy(float))
    windows=output["windows"].loc[lambda t:t.is_complete]
    window_scores=((windows.actual_energy_wh-windows.rls_energy_wh).abs()/windows.raw_radius_wh.clip(lower=1e-12)).to_numpy(float)
    def scale(values):
        ordered=np.sort(values[np.isfinite(values)])
        rank=min(len(ordered),max(1,int(np.ceil((len(ordered)+1)*cfg.default_confidence))))
        return max(1.0,float(ordered[rank-1]))
    calibration_result={"version":"4.1","interval_formula_version":"residual-drift-correlation-v1",
        "confidence":cfg.default_confidence,"interval_scale":scale(scores),"window_interval_scale":scale(window_scores),
        "initial_residual_std_wh":prior,"validation_flights":int(val.flight.nunique()),
        "calibration_points":int(len(active)),"calibration_flights":int(len(scores)),
        "selection_flights":selection.flight.unique().tolist(),"heldout_calibration_flights":calibration.flight.unique().tolist(),
        "selection_calibration_overlap":False,"test_set_used_for_selection_or_calibration":False,
        "method":"heldout_flight_maximum_post_feedback_residual_ratio",
        "coverage_limit":"有限校准flight且存在分布变化；名义95%不构成理论覆盖保证",
        "best_forgetting_factor":float(best.forgetting_factor),"best_initial_covariance":float(best.initial_covariance)}
    save_json(cfg.rls_interval_calibration_json,calibration_result)
    return calibration_result


def evaluate_uav(cfg) -> dict:
    """功能: 在冻结测试集分别评价TCN、因果RLS与任务终值区间。
    参数: cfg为单机配置。
    返回: 测试点误差、任务区间覆盖与区间评分字典。
    调用位置: run_four_uav。
    """

    from train import load_tables, predict_frame
    from task_api import _conditional_residual_std, _task_energy_multiplier
    _, _, test = load_tables(cfg)
    test = test.sort_values(["flight","time"]).reset_index(drop=True)
    parameters=json.loads(cfg.rls_interval_calibration_json.read_text(encoding="utf-8"))
    baseline=predict_frame(test,cfg)
    output=simulate_uav(test,baseline,cfg,parameters["best_forgetting_factor"],parameters["best_initial_covariance"],
                        parameters["initial_residual_std_wh"],parameters["interval_scale"],parameters["window_interval_scale"])
    sigma=_conditional_residual_std(test,cfg)*cfg.resample_seconds/3600
    multiplier=_task_energy_multiplier(cfg,cfg.default_confidence)
    flight=output["flights"]
    bounds=[]
    for flight_id,group in test.groupby("flight",sort=False):
        radius=multiplier*float(np.sqrt(np.sum(sigma[group.index.to_numpy()]**2)))
        center=float(flight.loc[flight.flight.eq(flight_id),"tcn_energy_wh"].iloc[0])
        bounds.append({"flight":flight_id,"tcn_lower_wh":max(0.,center-radius),"tcn_upper_wh":center+radius})
    flight=flight.merge(pd.DataFrame(bounds),on="flight",validate="one_to_one")
    output["flights"]=flight
    for name,table in output.items():
        if isinstance(table,pd.DataFrame):
            table.to_csv(cfg.out_model_dir/f"{name}_4.1.csv",index=False,encoding="utf-8")
    # 使用相同任务集合，在每个阶段选取最近且不晚于目标进度的预测。
    stage_rows=[]
    trace=output["trace"]
    for progress in (0.,.25,.5,.75):
        selected=trace.loc[trace.progress.le(progress)].groupby("flight",sort=False).tail(1)
        stage_rows.append({"uav_type":cfg.uav_id,"progress":progress,"flights":len(selected),
                           **_interval_metrics(selected.actual_final_energy_wh,selected.predicted_final_lower_wh,
                                               selected.predicted_final_upper_wh,cfg.default_confidence)})
    pd.DataFrame(stage_rows).to_csv(cfg.out_model_dir/"interval_stages_4.1.csv",index=False,encoding="utf-8")
    active=trace.loc[trace.observed_windows.gt(0)&trace.horizon_windows.gt(0)]
    result={"uav_type":cfg.uav_id,"name":UAV_NAMES[cfg.uav_id],"test_rows":len(test),"test_flights":int(test.flight.nunique()),
            "model_input_dimension":len(FEATURE_COLUMNS),"uav_type_enters_network":False,
            **{f"{name}_power_wape_percent":_wape(output["samples"].actual_power_w,output["samples"][column])
               for name,column in (("tcn","tcn_power_w"),("rls","rls_power_w"))},
            "tcn_task_energy_wape_percent":_wape(flight.actual_energy_wh,flight.tcn_energy_wh),
            "rls_task_energy_wape_percent":_wape(flight.actual_energy_wh,flight.rls_energy_wh),
            **{f"tcn_start_{key}":value for key,value in _interval_metrics(flight.actual_energy_wh,flight.tcn_lower_wh,flight.tcn_upper_wh,cfg.default_confidence).items()},
            **{f"online_{key}":value for key,value in _interval_metrics(active.actual_final_energy_wh,active.predicted_final_lower_wh,active.predicted_final_upper_wh,cfg.default_confidence).items()},
            "online_points":len(active),"nominal_confidence":cfg.default_confidence,
            "online_flight_equal_coverage_percent":float(active.assign(covered=active.actual_final_energy_wh.between(active.predicted_final_lower_wh,active.predicted_final_upper_wh)).groupby("flight").covered.mean().mean()*100),
            "whole_trace_coverage_percent":float(active.assign(covered=active.actual_final_energy_wh.between(active.predicted_final_lower_wh,active.predicted_final_upper_wh)).groupby("flight").covered.all().mean()*100),
            "interval_parameters":parameters}
    save_json(cfg.evaluation_json,result)
    return result


def _wape(actual, predicted) -> float:
    """功能: 计算总绝对误差相对总真实能量或功率的百分数。
    参数: actual和predicted为同序真实值和预测值。
    返回: WAPE百分数。
    调用位置: evaluate_uav。
    """
    return float(np.abs(np.asarray(actual)-np.asarray(predicted)).sum()/max(np.abs(actual).sum(),1e-12)*100)


def _interval_metrics(actual, lower, upper, confidence) -> dict:
    """功能: 同时评价预测区间的覆盖、宽度与未覆盖惩罚。
    参数: actual/lower/upper同序，confidence为名义置信水平。
    返回: 覆盖百分数、平均宽度与平均区间评分Wh。
    调用位置: evaluate_uav。
    """
    actual,lower,upper=map(lambda x:np.asarray(x,dtype=float),(actual,lower,upper))
    penalty=2/(1-confidence)*(np.maximum(lower-actual,0)+np.maximum(actual-upper,0))
    return {"coverage_percent":float(np.mean((actual>=lower)&(actual<=upper))*100),
            "mean_width_wh":float(np.mean(upper-lower)),"interval_score_wh":float(np.mean(upper-lower+penalty))}


def plot_uav(cfg) -> list[str]:
    """功能: 展示独立训练、TCN/RLS点预测和观测驱动的整任务区间变化。
    参数: cfg为单机配置。
    返回: SVG图形路径列表。
    调用位置: run_four_uav。
    """
    import matplotlib.pyplot as plt
    from visualize import _style, _save_svg
    _style()
    output=[]
    cfg.out_figure_dir.mkdir(parents=True,exist_ok=True)
    logs=pd.read_csv(cfg.training_log_csv)
    logs=logs.loc[logs.phase.eq("final_tcn")]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(logs.epoch,logs.train_loss,label="训练SmoothL1")
    ax.plot(logs.epoch,logs.val_loss,label="选择集SmoothL1")
    ax.set(xlabel="训练轮次",ylabel="标准化损失",title=f"{UAV_NAMES[cfg.uav_id]}独立训练")
    ax.legend();output.append(_save_svg(fig,cfg.out_figure_dir/"training.svg"))
    flight=pd.read_csv(cfg.out_model_dir/"flights_4.1.csv")
    fig,ax=plt.subplots(figsize=(10,4))
    for column,label in (("actual_energy_wh","实际"),("tcn_energy_wh","TCN"),("rls_energy_wh","RLS")):
        ax.plot(np.arange(len(flight)),flight[column],marker="o",ms=3,label=label)
    ax.set(xlabel="测试flight顺序",ylabel="任务能耗（Wh）",title=f"无人机{cfg.uav_id}测试任务能耗")
    ax.legend();output.append(_save_svg(fig,cfg.out_figure_dir/"task_energy.svg"))
    trace=pd.read_csv(cfg.out_model_dir/"trace_4.1.csv")
    samples=pd.read_csv(cfg.out_model_dir/"samples_4.1.csv")
    # 按flight编号固定选择，避免按结果好坏挑选展示任务。
    representatives=sorted(flight.flight.unique())[:2]
    for flight_id in representatives:
        t=trace.loc[trace.flight.eq(flight_id)]
        s=samples.loc[samples.flight.eq(flight_id)]
        fig,axes=plt.subplots(3,1,figsize=(11,10),layout="constrained")
        for column,label in (("actual_power_w","实际功率"),("tcn_power_w","TCN基线"),("rls_power_w","在线RLS")):
            axes[0].plot(s.time_s,s[column],lw=1,label=label)
        axes[0].set(ylabel="功率（W）",title=f"无人机{cfg.uav_id} / flight {flight_id}");axes[0].legend(ncol=3)
        axes[1].plot(t.time_s,t.predicted_final_energy_wh,label="观测后整任务能耗预测")
        axes[1].plot(t.time_s,t.before_prediction_wh,alpha=.6,label="同一剩余路线观测前预测")
        axes[1].axhline(t.actual_final_energy_wh.iloc[0],color="black",ls="--",label="最终实际总能耗")
        axes[1].fill_between(t.time_s,t.predicted_final_lower_wh,t.predicted_final_upper_wh,alpha=.2,label="动态95%任务区间")
        axes[1].set(ylabel="整任务终值（Wh）");axes[1].legend(ncol=2)
        for column,label in (("parameter_variance_wh2","参数"),("independent_variance_wh2","独立残差"),
                             ("correlation_variance_wh2","相关残差"),("drift_variance_wh2","持续偏差")):
            axes[2].plot(t.time_s,np.sqrt(t[column]),label=label)
        axes[2].set(xlabel="已观测时间（s）",ylabel="不确定性分量标准差（Wh）");axes[2].legend(ncol=4)
        output.append(_save_svg(fig,cfg.out_figure_dir/f"flight_{flight_id}_online_interval.svg"))
    return output


def run_four_uav(mode: str, args) -> dict:
    """功能: 统一执行合并准备、四模型独立训练、校准、评价及图文报告。
    参数: mode为CLI模式，args为命令行覆盖参数。
    返回: 各无人机阶段结果。
    调用位置: main.main。
    """
    from terminal_logger import TerminalLogCapture
    from train import train_tcn,tune_tcn,tune_rls
    overrides={key:getattr(args,key,None) for key in ("device","epochs","tune_epochs","batch_size","data_dir")}
    ids=[int(args.uav)] if args.uav!="all" else list(UAV_IDS)
    result={}
    if mode == "report":
        return {"report": str(write_four_uav_report(out_root=args.out_dir, data_dir=args.data_dir, save_root=args.save_dir))}
    for uav in ids:
        # 每架无人机独立搜索8个TCN窗口与4个SMA窗口，随后正式训练80轮。
        per_uav = {**overrides}
        if args.out_dir is not None:
            per_uav["out_dir"] = args.out_dir / f"uav{uav}"
        if args.save_dir is not None:
            per_uav["save_dir"] = args.save_dir / f"uav{uav}"
        cfg=build_uav_config(uav,**per_uav)
        ensure_directories(cfg)
        with TerminalLogCapture(cfg.terminal_log_file,mode,reset_log=False):
            print(f"{UAV_NAMES[uav]} | 14维输入，uav_type仅路由 | mode={mode}")
            if mode in ("prepare","all"):
                result[f"prepare_{uav}"]=prepare_four_uav_dataset(cfg,force=args.force_prepare and uav==ids[0])
            elif not cfg.dataset_summary_json.exists():
                prepare_four_uav_dataset(cfg)
            if mode in ("tune-tcn","all"): result[f"tune_{uav}"]=tune_tcn(cfg)
            if mode in ("train","all"): result[f"train_{uav}"]=train_tcn(cfg)
            if mode in ("tune-rls","all"): result[f"rls_{uav}"]=tune_rls(cfg)
            if mode in ("evaluate","all"): result[f"evaluate_{uav}"]=evaluate_uav(cfg)
            if mode in ("visualize","all"):
                from rich_outputs import generate_rich_outputs
                result[f"plot_{uav}"]=generate_rich_outputs(cfg)
            if mode in ("task-demo","online-demo"):
                from main import task_demo,online_demo
                result[f"demo_{uav}"]=(task_demo(cfg) if mode=="task-demo" else online_demo(cfg))
    result["report"]=str(write_four_uav_report(out_root=args.out_dir, data_dir=args.data_dir, save_root=args.save_dir))
    return result


def _run_metadata(cfg) -> dict:
    """功能: 汇总当前权重身份、真实训练轮次、选定参数和文件指纹。
    参数: cfg为单机路径配置。
    返回: 同步保存到单机model目录的复核元数据。
    调用位置: write_four_uav_report。
    """

    import torch
    metadata = {"uav_type": cfg.uav_id, "name": UAV_NAMES[cfg.uav_id],
                "feature_columns": FEATURE_COLUMNS, "uav_type_enters_network": False,
                "model_directory": str(cfg.save_dir), "checkpoint_available": cfg.best_model_file.exists()}
    if cfg.tcn_tuning_csv.exists():
        tuning = pd.read_csv(cfg.tcn_tuning_csv).sort_values("tcn_selection_score")
        metadata["window_search"] = {
            "combinations_completed": len(tuning), "expected_combinations": len(cfg.tcn_window_seconds)*len(cfg.sma_window_seconds),
            "epochs_per_candidate_min": int(tuning.epochs_run.min()),
            "epochs_per_candidate_max": int(tuning.epochs_run.max()),
            "best_tcn_seconds": float(tuning.iloc[0].window_seconds),
            "best_sma_seconds": float(tuning.iloc[0].sma_window_seconds),
            "best_selection_score": float(tuning.iloc[0].tcn_selection_score),
            "runner_up_gap": float(tuning.iloc[1].tcn_selection_score-tuning.iloc[0].tcn_selection_score) if len(tuning)>1 else None}
    if cfg.training_log_csv.exists():
        logs = pd.read_csv(cfg.training_log_csv)
        logs = logs.loc[logs.phase.eq("final_tcn")]
        if not logs.empty:
            best = logs.loc[logs.val_loss.idxmin()]
            metadata.update(epochs_completed=int(logs.epoch.max()), best_epoch=int(best.epoch),
                            best_selection_loss=float(best.val_loss))
    if cfg.best_model_file.exists():
        checkpoint = torch.load(cfg.best_model_file, map_location="cpu", weights_only=False)
        if checkpoint.get("uav_id") != cfg.uav_id or checkpoint.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError(f"无人机{cfg.uav_id}权重身份或14维特征契约不一致")
        metadata["checkpoint_configuration"] = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    metadata["sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (cfg.best_model_file, cfg.final_model_file, cfg.scaler_json) if path.exists()}
    if cfg.rls_interval_calibration_json.exists():
        calibration = json.loads(cfg.rls_interval_calibration_json.read_text(encoding="utf-8"))
        metadata["rls"] = {key: calibration[key] for key in (
            "best_forgetting_factor", "best_initial_covariance", "initial_residual_std_wh",
            "interval_scale", "window_interval_scale", "calibration_flights")}
    cfg.out_model_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg.out_model_dir / "run_metadata_4.1.json", metadata)
    return metadata


def _plot_four_uav_comparison(report_root: Path, results: list[dict], stages: pd.DataFrame) -> None:
    """功能: 将四机点误差和分阶段区间覆盖、宽度并列展示。
    参数: report_root为报告根目录，results和stages为冻结测试结果。
    返回: None，保存一张四面板SVG。
    调用位置: write_four_uav_report。
    """

    import matplotlib.pyplot as plt
    from visualize import _style, _save_svg
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(results))
    for ax, metric, title in ((axes[0, 0], "power", "功率预测误差"),
                              (axes[0, 1], "task_energy", "任务能耗预测误差")):
        for offset, method, label in ((-.18, "tcn", "TCN"), (.18, "rls", "在线RLS")):
            bars = ax.bar(x + offset, [r[f"{method}_{metric}_wape_percent"] for r in results],
                          width=.36, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set(xticks=x, xticklabels=[f"无人机{r['uav_type']}" for r in results],
               ylabel="WAPE（%）", title=title)
        ax.margins(y=.16)
        ax.legend()
    for uav, group in stages.groupby("uav_type", sort=True):
        for ax, column in ((axes[1, 0], "coverage_percent"), (axes[1, 1], "mean_width_wh")):
            ax.plot(group.progress * 100, group[column], marker="o", label=f"无人机{int(uav)}")
    axes[1, 0].axhline(95, color="black", ls="--", lw=1, label="名义95%")
    axes[1, 0].set(ylabel="覆盖率（%）", ylim=(0, 105), title="整任务终值区间分阶段覆盖")
    axes[1, 1].set(ylabel="平均区间宽度（Wh）", title="整任务终值区间分阶段宽度")
    for ax in axes[1]:
        ax.set(xlabel="已完成任务进度（%）", xticks=[0, 25, 50, 75])
        ax.legend(fontsize=9, ncol=2)
    _save_svg(fig, report_root / MULTI_UAV_FIGURES.name / "four_uav_comparison.svg")


def write_four_uav_report(out_root: Path | None = None, data_dir: Path | None = None,
                          save_root: Path | None = None) -> Path:
    """功能: 根据四个模型当前已存在的结构化产物生成总览报告。
    参数: out_root、data_dir、save_root可覆盖四机输出、数据和模型根目录。
    返回: UTF-8输出报告路径。
    调用位置: run_four_uav。
    """

    report_root = Path(out_root or MULTI_UAV_OUT_DIR)
    data_root = Path(data_dir or MULTI_UAV_DATA_DIR)
    report_root.mkdir(parents=True,exist_ok=True)
    summary_path=data_root/"processed"/"dataset_summary_4.1.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    provenance = report_root / "provenance"
    provenance.mkdir(exist_ok=True)
    for name in ("dataset_summary_4.1.json", "feature_metadata_4.1.json", "amovfly_source_audit.csv"):
        source = data_root / "processed" / name
        if source.exists():
            shutil.copy2(source, provenance / name)
    configs = {uav: build_uav_config(uav, out_dir=report_root/f"uav{uav}", data_dir=data_root,
                                    save_dir=Path(save_root)/f"uav{uav}" if save_root else None) for uav in UAV_IDS}
    lines=["# 实验4.1四架无人机当前算法与输出报告","","## 目录","",
           "- [A. 数据与模型](#a-数据与模型)","- [B. 在线任务区间更新](#b-在线任务区间更新)",
           "- [C. 当前结果](#c-当前结果)","- [D. 图表与产物](#d-图表与产物)","",
           "## A. 数据与模型","",
           f"合并数据共{summary.get('rows','未生成')}行、{summary.get('flights','未生成')}个完整flight。编码1=DJI Matrice 100，2=AMOVFLY Y，3=AMOVFLY R，4=AMOVFLY G。四架无人机共用all/train/val/test数据表，训练前按uav_type筛选；uav_type、flight、route、group_id不进入网络。",
           "","每个模型使用9维基础输入与5维因果SMA，共14维。基础输入按time_s、task_duration_s、position_x_m、position_y_m、position_z_m、wind_speed、wind_angle、payload_g、planned顺序排列。SMA包括三轴位置、风速、风角；风角用正余弦圆均值，按单flight从头独立计算。",
           "","四模型均为原4.1的PlanningTCN：两个残差块，通道(32,32)，每块两次核3因果卷积、GroupNorm、SiLU、Dropout 0.05，残差相加后ReLU，最后时刻接32→32→1预测头。膨胀率1/2。每机独立搜索TCN窗口0.6/1/2/3/4/5/8/10s与SMA窗口1/2/5/10s，共32组各20轮，再按最优组合正式80轮。AdamW学习率0.0003、权衰减0.0001、batch2048，标准化功率SmoothL1损失，梯度范数裁剪2；保留selection损失最小权重。输入通道由15改为14，其余结构一致。",
           "","候选分数为1s窗口能耗WAPE + 0.2×采样功率WAPE + 0.5×整任务能耗WAPE，均在本机selection上计算。每个候选先保留20轮中SmoothL1最低权重，再计算该分数；正式80轮重新初始化训练。固定seed42；不搜索通道、核大小、Dropout和学习率。实际完成数量和最优窗口见本报告训练表。",
           "","数据直接读取两类原始源。DJI沿用原4.1完整flight条件留出；AMOVFLY按完整flight和Multi-UAV同时飞行组70%/15%/15%拆分。验证组再固定划分selection/calibration：selection选TCN权重和49组RLS参数；calibration只拟合不确定性和区间倍率。scaler只用该机型训练集。测试数据从未用于选择或校准。",
           "","AMOVFLY末尾不足0.2s的原区间能量保留，功率换算为0.2s等效功率，任务轴最长延长不足0.2s；不会把尾区间能量当成完整0.2s实际功率。原始功率非负，源时间梯形积分后对重采样能量校准。风角统一为北向顺时针弧度，位置相对起点。历史位置、风和依赖功率阈值的状态均为实飞代理，结果适用于给定轨迹回放。",
           "","### 数据规模","","|机型|分区|角色|行数|flight数|","|---|---|---|---:|---:|"]
    for row in summary.get("uav_counts",[]):
        lines.append(f"|{row['uav_type']}|{row['split']}|{row['role']}|{row['rows']}|{row['flights']}|")
    lines += ["", "### TCN数据流与优化", "",
              "每个flight按时间排序，先由本机训练集均值与总体标准差标准化；因果SMA使用该候选窗口，TCN序列只截取当前及过去记录。任务开头不足窗口长度时重复该flight首条，不能借用上一flight。路由字段在张量构建前排除。向量化滑窗只改变构造方式，不改变这些数值和边界。", "",
              "$$z_{t,j}=\\frac{x_{t,j}-\\mu_j}{\\sigma_j},\\qquad \\widehat P_t=\\max\\{0,\\mu_P+\\sigma_P f_\\theta(z_{t-L+1:t})\\}$$", "",
              "其中：$x_{t,j}$为时刻$t$第$j$个规划或SMA输入；$\\mu_j,\\sigma_j$为本机训练特征均值、标准差，极小标准差置1；$z_{t,j}$为标准化输入；$L$为所选TCN步数；$f_\\theta$为参数$\\theta$的TCN，输出标准化功率；$\\mu_P,\\sigma_P$为训练功率均值和标准差；$\\widehat P_t$为反标准化后非负功率W。", "",
              "$$e_t=f_\\theta(z_{t-L+1:t})-\\frac{P_t-\\mu_P}{\\sigma_P},\\qquad \\mathcal L=\\frac1n\\sum_{t=1}^{n}\\begin{cases}\\tfrac12e_t^2,&|e_t|<1\\\\|e_t|-\\tfrac12,&|e_t|\\ge1\\end{cases}$$", "",
              "其中：$P_t$为监督功率W；$e_t$为标准化残差；$n$为批次样本数；$\\mathcal L$为beta=1的SmoothL1损失。每次反向传播后将梯度总范数裁到2，再进行AdamW更新；固定学习率3×10⁻⁴、权衰减10⁻⁴，没有额外能量损失、调度器或预训练。每轮日志为各批次损失的算术均值，末批保留。", "",
              "$$\\widehat E=\\sum_{t=1}^{T}\\widehat P_t\\frac{\\Delta t}{3600},\\qquad \\operatorname{WAPE}(a,b)=100\\frac{\\sum_i|a_i-b_i|}{\\max(\\sum_i|a_i|,\\varepsilon)}$$", "",
              "其中：$\\widehat E$为任务能量Wh；$T$为任务采样数；$\\Delta t=0.2$s；3600为W·s到Wh的换算；$a_i,b_i$为同序实际与预测功率或能量；$\\varepsilon$为避免零分母的数值下限。WAPE将短任务和长任务按能量总和加权，另提供逐任务MAE与偏差解释。", "",
              "## B. 在线任务区间更新","",
              "完整1s窗口开始前，以冻结TCN基线及上次RLS状态预测该窗口。实测能量到达后才更新偏置和缩放；已预测窗口不回改。每次使用全部剩余规划基线重新求整段任务终值的中心与上下界。详尽公式、量纲、假设与接口顺序见[在线区间原理](../../online_interval_method.md)。",
              "","当前区间由参数协方差、独立残差、相邻正相关残差和持续偏差四部分组成。突变或持续同向残差可扩大区间，稳定低残差与剩余任务缩短可使区间收缩。已耗实测能量仅作平移，任务完成后区间收敛至实测总能量。名义95%为经验预测区间，不是均值参数的置信区间。",
              "","区间任务倍率用校准flight的最坏反馈后误差/原始半径分数取有限样本95%秩，再截断为至少1；窗口倍率用完整窗口分数。少量校准flight、时序相关性、RLS状态变化和分布偏移不支持严格覆盖保证。任务前TCN区间与在线RLS区间分别校准，结果分别统计。",
              "","## C. 当前结果","","每项指标均从当前各无人机evaluation_4.1.json读取；缺失表示该阶段尚未执行。RLS任务WAPE为在各窗观测前给出的预测之和，与反馈后‘实耗+剩余预测’的终值误差不同。反馈后总体覆盖率按时间点加权，另给flight等权和整条轨迹全覆盖率；阶段指标在每个flight最近且不晚于指定进度处取一次，避免长任务主导。","",
              "|无人机|TCN功率WAPE%|RLS功率WAPE%|TCN任务WAPE%|RLS任务WAPE%|任务前TCN覆盖%|反馈后覆盖%|反馈后宽度Wh|区间评分Wh|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    results=[]
    runs={}
    stage_tables=[]
    for uav in UAV_IDS:
        cfg=configs[uav]
        if not cfg.evaluation_json.exists():
            lines.append(f"|无人机{uav}|未执行|未执行|未执行|未执行|未执行|未执行|未执行|未执行|")
            continue
        r=json.loads(cfg.evaluation_json.read_text(encoding="utf-8"))
        runs[uav]=_run_metadata(cfg)
        stage_path=cfg.out_model_dir/"interval_stages_4.1.csv"
        if stage_path.exists():
            stage_tables.append(pd.read_csv(stage_path))
        results.append({k:v for k,v in r.items() if not isinstance(v,dict)})
        columns=("tcn_power_wape_percent","rls_power_wape_percent","tcn_task_energy_wape_percent","rls_task_energy_wape_percent",
                 "tcn_start_coverage_percent","online_coverage_percent","online_mean_width_wh","online_interval_score_wh")
        lines.append(f"|无人机{uav}|"+"|".join(f"{r[k]:.4f}" for k in columns)+"|")
    if results: pd.DataFrame(results).to_csv(report_root/MULTI_UAV_METRICS.name,index=False,encoding="utf-8")
    if stage_tables:
        stages=pd.concat(stage_tables,ignore_index=True)
        stages.to_csv(report_root/MULTI_UAV_STAGES.name,index=False,encoding="utf-8")
        _plot_four_uav_comparison(report_root,results,stages)
        lines += ["", "![四机TCN与RLS误差及分阶段区间](./figures/four_uav_comparison.svg)", "",
                  "数据源：[四机误差与覆盖汇总](./four_uav_metrics.csv)、[分阶段区间汇总](./four_uav_interval_stages.csv)。下排每个flight各贡献一次评价；0%为在线RLS先验区间，其余为当前进度之前最后一次反馈后的区间。该先验与任务前TCN条件残差区间分别校准。不同机型能量尺度不同，Wh宽度不宜脱离任务能量直接排名。", "",
                  "|无人机|进度%|flight数|覆盖率%|平均宽度Wh|区间评分Wh|",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in stages.itertuples(index=False):
            lines.append(f"|{row.uav_type}|{row.progress*100:.0f}|{row.flights}|{row.coverage_percent:.3f}|{row.mean_width_wh:.3f}|{row.interval_score_wh:.3f}|")
    lines += ["", "### 训练与独立校准", "",
              "|无人机|完成轮数|最佳轮次|选择损失|遗忘因子|初始协方差|校准flight数|任务区间倍率|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for uav, run in runs.items():
        p=run.get("rls",{})
        lines.append(f"|{uav}|{run.get('epochs_completed','未记录')}|{run.get('best_epoch','未记录')}|{run.get('best_selection_loss',float('nan')):.6f}|{p.get('best_forgetting_factor',float('nan')):.2f}|{p.get('best_initial_covariance',float('nan')):.2f}|{p.get('calibration_flights','未记录')}|{p.get('interval_scale',float('nan')):.4f}|")
    lines += ["", "### 四模型搜索与横向效果比较", "",
              "|无人机|已完成候选|每候选轮数|最优TCN s|最优SMA s|最优分数|次优差距|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for uav, run in runs.items():
        search = run.get("window_search", {})
        if search:
            lines.append(f"|{uav}|{search['combinations_completed']}|{search['epochs_per_candidate_min']}–{search['epochs_per_candidate_max']}|{search['best_tcn_seconds']:g}|{search['best_sma_seconds']:g}|{search['best_selection_score']:.4f}|{search['runner_up_gap'] if search['runner_up_gap'] is not None else '未完成'}|")
    lines += ["", "|无人机|平均实耗Wh|TCN→RLS任务WAPE变化（降低百分点）|在线宽度/平均实耗%|测试flight数|",
              "|---|---:|---:|---:|---:|"]
    for r in results:
        cfg = configs[int(r['uav_type'])]
        flight_table = pd.read_csv(cfg.out_model_dir / "flights_4.1.csv")
        mean_energy = float(flight_table.actual_energy_wh.mean())
        gain = r['tcn_task_energy_wape_percent']-r['rls_task_energy_wape_percent']
        lines.append(f"|{r['uav_type']}|{mean_energy:.3f}|{gain:.3f}|{r['online_mean_width_wh']/mean_energy*100:.2f}|{r['test_flights']}|")
    if results:
        best_tcn = min(results, key=lambda r:r['tcn_task_energy_wape_percent'])
        best_rls = min(results, key=lambda r:r['rls_task_energy_wape_percent'])
        improvements = "；".join(f"无人机{r['uav_type']}降低{r['tcn_task_energy_wape_percent']-r['rls_task_energy_wape_percent']:.3f}个百分点" for r in results)
        lines += ["", f"当前TCN任务WAPE最低为无人机{best_tcn['uav_type']}（{best_tcn['tcn_task_energy_wape_percent']:.3f}%），RLS最低为无人机{best_rls['uav_type']}（{best_rls['rls_task_energy_wape_percent']:.3f}%）。RLS相对变化：{improvements}，负值表示退化。",
                  "四个模型结构一致，训练数据、测试场景和样本量不同；误差排名只比较本次各自测试集表现，不能归因为某种机体硬件更好，也不是跨机迁移实验。SMA和TCN窗口由各自selection选择，候选分数的差距不等同统计显著性。",
                  "区间同时比较覆盖、宽度和漏覆盖惩罚；宽度/平均实耗仅用于量纲归一化，不能消除场景分布差异。小测试集的单个flight会显著改变覆盖百分比，单次划分不能给出排名置信度。"]
    if results:
        widths="、".join(f"无人机{r['uav_type']}为{r['online_mean_width_wh']:.2f} Wh" for r in results)
        small="、".join(f"无人机{uav}只有{run['rls']['calibration_flights']}个" for uav,run in runs.items()
                       if run.get("rls",{}).get("calibration_flights",100)<10)
        lines += ["", f"反馈后平均区间宽度：{widths}。部分时刻较保守，不能只凭覆盖率判断实用性。校准flight数较少（{small or '详见上表'}），且部分机型任务前TCN覆盖低于95%；分布差异和校准样本不足均需在后续独立任务上检查。当前指标是冻结测试回放结果，不能视为部署覆盖承诺。"]
    verification_path = report_root / MULTI_UAV_VERIFICATION.name
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        lines += ["", f"本轮完整性核验：[run_verification_4.1.json](./{MULTI_UAV_VERIFICATION.name})。"
                  f"已核对{len(verification.get('uavs',[]))}个模型的32×20+80逐轮日志、所选窗口、实际SVG/GIF/HTML数量、GIF尺寸帧数、八个真实路线任务及报告链接。", ""]
    lines += ["","## D. 图表与产物",""]
    for uav in UAV_IDS:
        cfg=configs[uav]
        lines += [f"### 无人机{uav}",""]
        if cfg.evaluation_json.exists():
            r=json.loads(cfg.evaluation_json.read_text(encoding="utf-8"))
            lines += [f"{UAV_NAMES[uav]}：{r['test_flights']}个测试flight，TCN任务WAPE {r['tcn_task_energy_wape_percent']:.3f}%，RLS任务WAPE {r['rls_task_energy_wape_percent']:.3f}%。反馈后时间点覆盖{r['online_coverage_percent']:.3f}%，flight等权覆盖{r['online_flight_equal_coverage_percent']:.3f}%，整条轨迹全覆盖{r['whole_trace_coverage_percent']:.3f}%；平均宽度{r['online_mean_width_wh']:.3f} Wh。", ""]
        if cfg.visualization_summary_json.exists():
            visual = json.loads(cfg.visualization_summary_json.read_text(encoding="utf-8"))
            if cfg.tcn_tuning_csv.exists() and cfg.rich_evaluation_json.exists():
                from rich_outputs import write_uav_report
                write_uav_report(cfg)
                lines += [f"本机全部图表与独立分析：[无人机{uav}详细报告](./uav{uav}/outreadme.md)。包含{visual['svg_count']}张SVG、{visual['gif_count']}个GIF、{visual['html_count']}个交互HTML；逐图给出源表、坐标单位、数值观察与限制。",
                          f"完整目录：[artifact_catalog_4.1.csv](./uav{uav}/artifact_catalog_4.1.csv)。8套路线按真实场景及分区标注，属于跨分区回放展示。", ""]
        for figure in sorted(cfg.out_figure_dir.glob("*.svg")):
            relative=figure.relative_to(report_root).as_posix()
            source="training_log_4.1.csv" if figure.stem=="training" else "flights_4.1.csv" if figure.stem=="task_energy" else "trace_4.1.csv、samples_4.1.csv"
            lines += [f"![无人机{uav} {figure.stem}](./{relative})","",f"数据源：uav{uav}/model/{source}。"]
            if "online_interval" in figure.stem:
                lines += ["上图横轴为已观测时间s，纵轴功率W；中图展示整任务终值Wh，阴影为动态95%上下界、虚线为最终实际能量；下图展示四个方差分量的平方根Wh。观测前后曲线使用同一未来路线，揭示当前反馈带来的变化。代表任务按flight编号固定取前两条。"]
            elif figure.stem=="training": lines += ["横轴训练轮次，纵轴标准化SmoothL1；两条曲线对应独立训练与选择分区。最低选择损失决定保存权重，完整轮数以日志为准。"]
            else: lines += ["横轴测试flight顺序，纵轴Wh；实际、TCN、因果在线RLS三条曲线用于比较每条任务的能量误差，不能代表区间质量。"]
            lines += [""]
        if cfg.evaluation_json.exists():
            lines += [f"指标与参数：[evaluation_4.1.json](./uav{uav}/model/evaluation_4.1.json)。",
                      f"阶段覆盖：[interval_stages_4.1.csv](./uav{uav}/model/interval_stages_4.1.csv)。",
                      f"逐窗口、逐任务与完整区间更新轨迹：[model目录](./uav{uav}/model)。",""]
    lines += ["### 产物清单", "",
              "N表示机型1–4。大逐采样表保留本地，报告引用的完整轨迹可通过evaluate重建；轻量摘要、源审计、指纹和SVG可纳入版本管理。", "",
              "|路径|来源、单位与用途|", "|---|---|",
              "|`four_uav_metrics.csv`|四机evaluation汇总；WAPE/覆盖为%、宽度/区间评分为Wh|",
              "|`four_uav_interval_stages.csv`|0/25/50/75%进度，每flight一次的覆盖%、宽度Wh、评分Wh|",
              "|`comparison_evidence_4.1.json`|清理前提取的上一版搜索/训练/校准数据，以及源码语法树对照|",
              "|`legacy_cleanup_4.1.json`|历史产物删除范围、文件数/字节数、保留数据与模型哈希核验|",
              "|`figures/four_uav_comparison.svg`|上两项汇总的四面板对比|",
              "|`provenance/dataset_summary_4.1.json`|加工表规模、划分、拒收原因及SHA-256快照|",
              "|`provenance/feature_metadata_4.1.json`|字段与机型映射快照|",
              "|`provenance/amovfly_source_audit.csv`|接受源文件的清洗数量、SHA-256和能量守恒审计|",
              "|`provenance/current_source_sha256.json`|生成报告时的源码指纹；不是训练时刻源码的追溯证明|",
              "|`uavN/model/run_metadata_4.1.json`|真实完成轮次、最佳轮次、checkpoint配置、权重/scaler指纹与RLS参数|",
              "|`uavN/model/training_log_4.1.csv`|逐轮训练/选择损失，标准化SmoothL1|",
              "|`uavN/model/evaluation_4.1.json`|功率/任务点误差与多种区间覆盖/宽度/评分|",
              "|`uavN/model/uncertainty_model_4.1.json`|任务前TCN条件残差和任务区间校准参数|",
              "|`uavN/model/interval_stages_4.1.csv`|单机分阶段区间指标|",
              "|`uavN/model/flights_4.1.csv`|逐flight实际/TCN/RLS总能量及TCN边界，Wh|",
              "|`uavN/model/samples_4.1.csv`|逐0.2s实际/TCN/RLS功率W，本地大表|",
              "|`uavN/model/windows_4.1.csv`|每个1s窗观测前预测/实测能量与区间Wh，尾窗另标，本地大表|",
              "|`uavN/model/trace_4.1.csv`|反馈前后任务终值Wh、进度、参数和四项方差Wh²，本地大表|",
              "|`uavN/rls/rls_tuning_4.1.csv`|选择分区的49组RLS参数及任务WAPE%|",
              "|`uavN/rls/rls_interval_calibration_4.1.json`|独立校准flight、初始残差Wh及任务/窗口倍率|",
              "|`uavN/figures/**/*.svg`|训练、32组选窗、整体/分层误差、散点/残差、时序、动态区间/方差与接口示例|",
              "|`uavN/routes/**/*`|8套真实flight的对齐CSV、SVG、GIF、交互HTML与场景/分区摘要|",
              "|`uavN/rls/*.svg`、`*.gif`|RLS参数与中位时长代表任务的逐次终值修正|",
              "|`uavN/model/rich_evaluation_4.1.json`|原版详细评价，与正式四机JSON隔离；四项点误差一致性验证|",
              "|`uavN/visualization_summary_4.1.json`|本机图形、动画与交互页面真实计数和分类|",
              "|`uavN/outreadme.md`、`artifact_catalog_4.1.csv`|本机独立效果分析、逐图源表/单位/观察和完整目录|",
              "|`uavN/tasks/*`|task-demo/online-demo生成的合成路线接口示例，不作为实测评价|",
              "|`uavN/logs/terminal_4.1.log`|阶段终端日志，仅保留本地|", "",
              "### 复现与存储", "",
              f"在仓库根目录执行 `python 4.1/main.py all --device cuda --force-prepare`；重跑单机加 `--uav 1`。当前四机数据根目录为 `{data_root.as_posix()}`；模型根目录为 `{str(Path(save_root) if save_root else configs[1].save_dir.parent)}`，各机型使用uav1至uav4子目录。该输出目录保存轻量指标、逐任务轨迹和SVG。大CSV与权重不入库。旧单机4.1及4.1-planned-sma运行产物已清理；旧版设置和指标保留轻量证据，旧代码可通过Git查看。", "",
              "完整差异见[上一版对照](../../comparison_previous.md)；[对照证据](./comparison_evidence_4.1.json)与[清理清单](./legacy_cleanup_4.1.json)记录历史比较依据及清理边界。当前all对每机执行32组×20轮窗口搜索，再各正式训练80轮；完成情况以当前搜索表和训练日志为准。", "",
              "源与特征证据：[加工摘要](./provenance/dataset_summary_4.1.json)、[字段契约](./provenance/feature_metadata_4.1.json)、[AMOV源审计](./provenance/amovfly_source_audit.csv)。每机权重指纹、轮次与所选参数见对应model目录的run_metadata_4.1.json。", ""]
    save_json(provenance / "current_source_sha256.json", {
        "scope": "report_generation_source_snapshot_not_training_time_attestation",
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(Path(__file__).parent.glob("*.py"))}})
    report_path=report_root/MULTI_UAV_REPORT.name
    report_path.write_text("\n".join(lines),encoding="utf-8")
    return report_path


