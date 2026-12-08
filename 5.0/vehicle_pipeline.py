# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: vehicle_pipeline.py
# 开发时间: 2026-10-19
# 文件名: vehicle_pipeline.py
# 功能说明: 完成5.0车辆数据清洗、TCN超参搜索、RLS校正、评估和结果展示
# 版本号：5.0

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import config
from motion_features import add_motion_features  # 逐行程因果七维运动特征


# 只使用预测时刻已经发生或可测得的车辆状态；不使用由整段行程终点反推的进度。
FEATURES = config.MODEL_FEATURES
TARGET = "power_w"
ARCHITECTURE_VERSION = "causal_dilated_residual_sma7_v4"


def _log_event(event: str, **payload: object) -> None:
    """功能: 以JSONL记录一次可复现运行事件。
    参数: event为事件名称，payload为事件字段。
    返回: None。
    调用位置: 数据准备、训练、预测和评估流程。
    """
    config.ensure_directories()
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
    with config.RUN_LOG_JSONL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _write_dataset_statistics(all_data: pd.DataFrame) -> None:
    """功能: 输出数据集、划分、特征和行程统计表。
    参数: all_data为清洗后含split字段的全量数据。
    返回: None。
    调用位置: prepare_data。
    """
    split_rows = []
    for split, part in all_data.groupby("split", sort=True):
        split_rows.append({"split": split, "trip_count": int(part.trip_id.nunique()), "row_count": len(part), "duration_s_sum": float(len(part) * config.SAMPLE_SECONDS), "power_mean_w": float(part.power_w.mean()), "power_std_w": float(part.power_w.std()), "power_min_w": float(part.power_w.min()), "power_max_w": float(part.power_w.max()), "energy_sum_wh": float(part.energy_wh.sum()), "distance_sum_km": float((part.speed_kmh.clip(lower=0) / 3.6).sum() / 1000)})
    pd.DataFrame(split_rows).to_csv(config.SPLIT_STATS_CSV, index=False, encoding="utf-8")
    pd.DataFrame([
        {"dataset": "GECR_real_world_data", "row_count_1hz": len(all_data), "trip_count": int(all_data.trip_id.nunique()), "source_file_count": int(all_data.trip_id.nunique()), "sampling_seconds": config.SAMPLE_SECONDS, "power_mean_w": float(all_data.power_w.mean()), "power_std_w": float(all_data.power_w.std()), "energy_sum_wh": float(all_data.energy_wh.sum()), "distance_sum_km": float((all_data.speed_kmh.clip(lower=0) / 3.6).sum() / 1000), "negative_power_ratio": float((all_data.power_w < 0).mean())}
    ]).to_csv(config.DATASET_STATS_CSV, index=False, encoding="utf-8")
    feature_rows = []
    for column in FEATURES + [TARGET]:
        series = all_data[column].astype(float)
        feature_rows.append({"feature": column, "role": "model_input" if column in FEATURES else "target", "count": int(series.count()), "missing_count": int(series.isna().sum()), "mean": float(series.mean()), "std": float(series.std()), "min": float(series.min()), "p01": float(series.quantile(.01)), "median": float(series.median()), "p99": float(series.quantile(.99)), "max": float(series.max())})
    pd.DataFrame(feature_rows).to_csv(config.FEATURE_STATS_CSV, index=False, encoding="utf-8")
    trip_rows = []
    for trip, part in all_data.groupby("trip_id", sort=True):
        trip_rows.append({"trip_id": trip, "split": part.split.iloc[0], "row_count": len(part), "duration_s": float(len(part) * config.SAMPLE_SECONDS), "distance_km": float((part.speed_kmh.clip(lower=0) / 3.6).sum() / 1000), "energy_wh": float(part.energy_wh.sum()), "power_mean_w": float(part.power_w.mean()), "power_std_w": float(part.power_w.std()), "latitude_start": float(part.latitude.iloc[0]), "longitude_start": float(part.longitude.iloc[0]), "latitude_end": float(part.latitude.iloc[-1]), "longitude_end": float(part.longitude.iloc[-1])})
    pd.DataFrame(trip_rows).to_csv(config.TRIP_STATS_CSV, index=False, encoding="utf-8")


def _set_seed(seed: int) -> None:
    """功能: 固定Python、NumPy和PyTorch的随机状态。
    参数: seed为随机种子。
    返回: None。
    调用位置: train_model、search_tcn。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_trip(path: Path) -> pd.DataFrame:
    """功能: 读取一个GECR道路行程并聚合为1秒样本。
    参数: path为Excel文件路径。
    返回: 已排序、去重、聚合并派生特征的行程表。
    调用位置: prepare_data。
    """
    raw = pd.read_excel(path, sheet_name="Continuous20Hz", engine="openpyxl")
    required = {"PhaseTime", "DAActualSpeed", "REESSCurrent", "REESSVoltage", "tempAmb", "elevation", "lat", "long", "gear"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"{path.name}缺少字段: {missing}")
    cols = sorted(required)
    df = raw[cols].copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["PhaseTime", "DAActualSpeed", "REESSVoltage", "REESSCurrent"])
    df = df.sort_values("PhaseTime", kind="stable").drop_duplicates("PhaseTime").reset_index(drop=True)
    if len(df) < 30 or df["PhaseTime"].iloc[-1] <= df["PhaseTime"].iloc[0]:
        raise ValueError(f"{path.name}有效记录不足")
    df["bin"] = np.floor((df["PhaseTime"] - df["PhaseTime"].iloc[0]) / config.SAMPLE_SECONDS).astype(int)
    # 作者MATLAB代码使用pow=-sum(vol.*cur,2)；当前道路文件的第二通道恒为零。
    df["power_w"] = -df["REESSVoltage"] * df["REESSCurrent"]
    agg = df.groupby("bin", as_index=False).agg(
        time_s=("PhaseTime", "mean"), speed_kmh=("DAActualSpeed", "mean"),
        temperature_c=("tempAmb", "mean"), elevation_m=("elevation", "mean"), latitude=("lat", "mean"), longitude=("long", "mean"),
        gear=("gear", "median"), voltage_v=("REESSVoltage", "mean"), current_a=("REESSCurrent", "mean"),
        power_w=("power_w", "mean"), source_rows=("power_w", "size"),
    )
    # 时间代表聚合区间起点；区间内实测运动信号用于本秒功率估计，不宣称提前一秒预测。
    agg["time_s"] = agg["bin"].astype(float) * config.SAMPLE_SECONDS
    agg["trip_id"] = path.stem
    agg["task_duration_s"] = float(agg["time_s"].iloc[-1] + config.SAMPLE_SECONDS)
    agg = add_motion_features(agg)
    agg["energy_wh"] = agg["power_w"] * config.SAMPLE_SECONDS / 3600.0
    return agg.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)


def prepare_data(force: bool = False) -> dict:
    """功能: 清洗GECR道路行程并按完整行程生成训练、验证和测试表。
    参数: force为是否覆盖已有清洗结果。
    返回: 数据规模和切分摘要。
    调用位置: main的prepare和all模式。
    """
    config.ensure_directories()
    if config.DATA_SUMMARY_JSON.exists() and not force:
        cached = json.loads(config.DATA_SUMMARY_JSON.read_text(encoding="utf-8"))
        if cached.get("data_contract_version") == config.DATA_CONTRACT_VERSION and cached.get("feature_columns") == FEATURES and config.SPLIT_STATS_CSV.exists() and config.FEATURE_STATS_CSV.exists():
            _log_event("prepare_cache_hit", summary=str(config.DATA_SUMMARY_JSON), trip_count=cached.get("trip_count"), row_count_1hz=cached.get("row_count_1hz"))
            return cached
    source = config.SOURCE_DIR / "real_world_data"
    paths = sorted(source.glob("*.xlsx"))
    frames, errors = [], []
    for index, path in enumerate(paths, 1):
        try:
            frames.append(_read_trip(path))
        except Exception as exc:
            errors.append({"file": path.name, "error": str(exc)})
        if index % 10 == 0 or index == len(paths):
            print(f"道路清洗 {index}/{len(paths)} | 成功={len(frames)} | 失败={len(errors)}", flush=True)
    if len(frames) < 20:
        raise RuntimeError(f"有效行程数过少: {len(frames)}")
    all_data = pd.concat(frames, ignore_index=True)
    trip_ids = sorted(all_data.trip_id.unique())
    rng = np.random.default_rng(config.RANDOM_SEED)
    rng.shuffle(trip_ids)
    n_test = max(1, round(len(trip_ids) * 0.20)); n_cal = max(20, round(len(trip_ids) * 0.20)); n_val = max(1, round(len(trip_ids) * 0.10))
    test_ids = set(trip_ids[:n_test]); cal_ids = set(trip_ids[n_test:n_test + n_cal]); val_ids = set(trip_ids[n_test + n_cal:n_test + n_cal + n_val]); train_ids = set(trip_ids[n_test + n_cal + n_val:])
    all_data["split"] = all_data.trip_id.map(lambda x: "test" if x in test_ids else "calibration" if x in cal_ids else "val" if x in val_ids else "train")
    _write_dataset_statistics(all_data)
    all_data.to_csv(config.CLEAN_CSV, index=False, encoding="utf-8")
    for split, ids in (("train", train_ids), ("val", val_ids), ("calibration", cal_ids), ("test", test_ids)):
        all_data[all_data.trip_id.isin(ids)].to_csv(getattr(config, f"{split.upper()}_CSV"), index=False, encoding="utf-8")
    summary = {
        "dataset": "MOTIVES-LAB GECR real_world_data", "source": str(source),
        "trip_count": len(trip_ids), "row_count_1hz": int(len(all_data)),
        "train_trips": sorted(train_ids), "val_trips": sorted(val_ids), "calibration_trips": sorted(cal_ids), "test_trips": sorted(test_ids),
        "train_rows": int((all_data.split == "train").sum()), "val_rows": int((all_data.split == "val").sum()), "calibration_rows": int((all_data.split == "calibration").sum()), "test_rows": int((all_data.split == "test").sum()),
        "feature_columns": FEATURES, "target": "power_w=-REESSVoltage*REESSCurrent; signed battery-side power",
        "data_contract_version": config.DATA_CONTRACT_VERSION,
        "signal_note": "实测速度、后向差分加速度、海拔派生坡度及各自因果SMA与停车标志；本秒运动到本秒功率的条件估计。剩余整程回放使用已记录未来轨迹，不是实证任务前预测。",
        "sma_window_seconds": config.SMA_WINDOW_SECONDS,
        "stop_threshold_kmh": config.STOP_SPEED_KMH,
        "invalid_files": errors, "units_warning": "tot_disc/tot_char的公开表头未注明物理单位，不作为监督标签。",
        "speed_unit": "DAActualSpeed按作者MATLAB代码为km/h", "sampling_seconds": config.SAMPLE_SECONDS,
    }
    config.DATA_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_event("prepare_complete", trip_count=len(trip_ids), row_count_1hz=len(all_data), train_trips=len(train_ids), val_trips=len(val_ids), test_trips=len(test_ids), invalid_file_count=len(errors), summary=str(config.DATA_SUMMARY_JSON))
    return summary


class TCN(nn.Module):
    """轻量因果卷积网络，输入形状为(batch, window, feature)。"""

    def __init__(self, feature_count: int, channels: int = 32, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList()
        input_channels = feature_count
        for dilation in (1, 2, 4):
            self.blocks.append(TCNBlock(input_channels, channels, kernel_size, dilation, dropout))
            input_channels = channels
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signal = x.transpose(1, 2)
        for block in self.blocks:
            signal = block(signal)
        return self.head(signal)[:, :, -1].squeeze(1)


class CausalConv1d(nn.Module):
    """仅使用卷积位置及其历史输入的左填充一维卷积。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.padding, 0)))


class TCNBlock(nn.Module):
    """双卷积膨胀因果残差块。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.skip(x))


def _windows(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray, target_mean: float, target_std: float, steps: int, features: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """功能: 为每条行程构造不跨行程的历史窗口。
    参数: df为分区数据，mean/std为输入标准化参数，target_mean/std为目标标准化参数，steps为窗口长度。
    返回: 窗口输入、标准化目标、行程编号和原始目标。
    调用位置: train_model、search_tcn。
    """
    features = features or FEATURES
    xs, ys, trips, originals = [], [], [], []
    for trip, part in df.groupby("trip_id", sort=False):
        arr = ((part[features].to_numpy(np.float32) - mean) / std).astype(np.float32)
        target = part[TARGET].to_numpy(np.float32)
        padded = np.pad(arr, ((steps - 1, 0), (0, 0)), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(padded, steps, axis=0).transpose(0, 2, 1).copy()
        xs.extend(windows); ys.extend((target - target_mean) / target_std); originals.extend(target); trips.extend([trip] * len(part))
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32), trips, np.asarray(originals, np.float32)


def _validate_window_coverage(frame: pd.DataFrame, steps: int, count: int) -> None:
    """功能: 确认窗口构造覆盖分区内所有合格行程而非单条行程。
    参数: frame为原始分区，steps为上下文长度，count为生成窗口数。
    返回: None；数量不一致时抛出异常。
    调用位置: search_tcn、train_model、search_rls。
    """
    expected = sum(len(part) for _, part in frame.groupby("trip_id", sort=False))
    if count != expected:
        raise RuntimeError(f"窗口覆盖检查失败: 实际{count}，预期{expected}，窗口长度{steps}")


def _fit_scaler(train: pd.DataFrame, features: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, float, float]:
    """功能: 只用训练行程拟合输入和功率目标标准化参数。
    参数: train为训练数据表。
    返回: 输入均值、输入标准差、目标均值和目标标准差。
    调用位置: search_tcn、train_model。
    """
    features = features or FEATURES
    mean = train[features].mean().to_numpy(float); std = train[features].std().replace(0, 1).fillna(1).to_numpy(float)
    target_mean = float(train[TARGET].mean()); target_std = max(float(train[TARGET].std()), 1.0)
    config.SCALER_FILE.write_text(json.dumps({"data_contract_version": config.DATA_CONTRACT_VERSION, "sma_window_seconds": config.SMA_WINDOW_SECONDS, "features": features, "mean": mean.tolist(), "std": std.tolist(), "target_mean": target_mean, "target_std": target_std}, ensure_ascii=False, indent=2), encoding="utf-8")
    return mean, std, target_mean, target_std


def _device() -> torch.device:
    return torch.device(config.DEVICE if config.DEVICE == "cuda" and torch.cuda.is_available() else "cpu")


def _fit_model(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, params: dict, seed: int, epochs: int, patience: int) -> tuple[dict, list[dict]]:
    """功能: 训练单个TCN候选并保留验证集最优状态。
    参数: x/y为训练和验证窗口，params为网络超参数，seed为随机种子，epochs/patience为训练控制参数。
    返回: checkpoint和训练日志。
    调用位置: search_tcn、train_model。
    """
    _set_seed(seed); device = _device()
    model = TCN(x_train.shape[-1], params["channels"], params["kernel_size"], params["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=config.BATCH_SIZE, shuffle=True)
    best, state, wait, logs = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for xb, yb in loader:
            opt.zero_grad(); loss = nn.functional.smooth_l1_loss(model(xb.to(device)), yb.to(device)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); total += float(loss.item()) * len(xb)
        model.eval(); val_total = 0.0
        val_loader = DataLoader(TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)), batch_size=config.BATCH_SIZE, shuffle=False)
        with torch.no_grad():
            for xb, yb in val_loader:
                val_total += float(nn.functional.smooth_l1_loss(model(xb.to(device)), yb.to(device), reduction="sum").item())
        val_loss = val_total / len(x_val)
        logs.append({"epoch": epoch, "train_loss": total / len(x_train), "val_loss": val_loss, "seed": seed})
        print(f"  epoch={epoch:02d}/{epochs} seed={seed} d={x_train.shape[-1]} channels={params['channels']} | train={total / len(x_train):.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best: best, state, wait = val_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= patience: break
    return {"state_dict": state, "best_val_loss": best, "params": params, "seed": seed}, logs


def _predict(model: TCN, x: np.ndarray, target_mean: float, target_std: float) -> np.ndarray:
    """功能: 按2048批次推理，避免扩容模型全量预测时占满显存。
    参数: model为TCN，x为窗口，target_mean/std为训练目标标准化参数。
    返回: 反标准化后的功率预测数组，单位W。
    调用位置: 搜索、正式训练和任务接口。
    """
    model = model.to(_device()); model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(x), config.BATCH_SIZE):
            predictions.append(model(torch.from_numpy(x[start:start + config.BATCH_SIZE]).to(_device())).cpu().numpy())
    return np.concatenate(predictions) * target_std + target_mean


def _seed_predictions(frame: pd.DataFrame, checkpoint: dict) -> tuple[np.ndarray, np.ndarray]:
    """功能: 对给定行程表生成逐秒多种子功率预测和实测功率。
    参数: frame为完整行程表，checkpoint为正式TCN权重与预处理参数。
    返回: 种子预测矩阵和实测功率向量。
    调用位置: predict_test、功率区间校准。
    """
    features = checkpoint["features"]
    x, _, _, actual = _windows(frame, np.asarray(checkpoint["mean"]), np.asarray(checkpoint["std"]), checkpoint["target_mean"], checkpoint["target_std"], int(checkpoint["window_steps"]), features)
    params = checkpoint["params"]
    predictions = []
    for state in checkpoint["state_dicts"]:
        model = TCN(len(features), int(params["channels"]), int(params["kernel_size"]), float(params["dropout"]))
        model.load_state_dict(state)
        predictions.append(_predict(model, x, checkpoint["target_mean"], checkpoint["target_std"]))
    return np.stack(predictions, axis=0), actual


def _split_conformal_quantile(scores: list[float], coverage: float) -> float:
    """功能: 计算有限样本split-conformal次序统计量。
    参数: scores为独立校准单元分数，coverage为目标覆盖率。
    返回: 有限样本校准分位数；样本不足时返回无穷大。
    调用位置: predict_test、RLS区间校准。
    """
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = int(np.ceil((len(ordered) + 1) * coverage))
    return float(ordered[rank - 1]) if rank <= len(ordered) else float("inf")


def _wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sum(np.abs(actual - predicted)) / max(np.sum(np.abs(actual)), 1e-6) * 100)


def _selection(frame: pd.DataFrame, actual: np.ndarray, predicted: np.ndarray) -> dict:
    temp = frame.iloc[-len(predicted):].copy().reset_index(drop=True)
    temp["actual"] = actual; temp["predicted"] = predicted; temp["energy"] = temp.power_w * config.SAMPLE_SECONDS / 3600; temp["pred_energy"] = temp.predicted * config.SAMPLE_SECONDS / 3600
    temp["window"] = temp.groupby("trip_id").cumcount() // 5
    window = temp.groupby(["trip_id", "window"], as_index=False)[["energy", "pred_energy"]].sum()
    trip = temp.groupby("trip_id", as_index=False)[["energy", "pred_energy"]].sum()
    power = _wape(temp.actual.to_numpy(), temp.predicted.to_numpy()); energy = _wape(window.energy.to_numpy(), window.pred_energy.to_numpy()); trip_wape = _wape(trip.energy.to_numpy(), trip.pred_energy.to_numpy())
    return {"power_wape_percent": power, "window_5s_wape_percent": energy, "trip_energy_wape_percent": trip_wape, "selection_score": 0.2 * power + energy + 0.5 * trip_wape}


def search_tcn() -> dict:
    """功能: 对TCN窗口、网络参数和三个随机种子执行验证集搜索。
    参数: 无，读取配置和已清洗数据。
    返回: 最优窗口、参数、种子和搜索表路径。
    调用位置: main的search或all模式。
    """
    train = pd.read_csv(config.TRAIN_CSV); val = pd.read_csv(config.VAL_CSV)
    trial_rows = []; ablation_rows = []
    config.SEARCH_RESULTS_CSV.unlink(missing_ok=True); config.SEARCH_TRIALS_CSV.unlink(missing_ok=True)
    config.FEATURE_ABLATION_CSV.unlink(missing_ok=True)

    def evaluate_candidate(features: list[str], steps: int, params: dict, seeds: tuple[int, ...], stage: str) -> tuple[dict, list[dict]]:
        mean, std, tm, ts = _fit_scaler(train, features)
        xtr, ytr, _, _ = _windows(train, mean, std, tm, ts, steps, features)
        xv, yv, _, orig = _windows(val, mean, std, tm, ts, steps, features)
        _validate_window_coverage(train, steps, len(xtr)); _validate_window_coverage(val, steps, len(xv))
        stride = config.REFINE_TRAIN_STRIDE if stage == "复核" else config.SEARCH_TRAIN_STRIDE
        xtr, ytr = xtr[::stride], ytr[::stride]
        val_frame = val.copy().reset_index(drop=True)
        metrics_by_seed = []; details = []
        for seed in seeds:
            ckpt, log = _fit_model(xtr, ytr, xv, yv, params, seed, config.SEARCH_EPOCHS if stage != "复核" else config.REFINE_EPOCHS, config.SEARCH_PATIENCE + (5 if stage == "复核" else 0))
            model = TCN(len(features), params["channels"], params["kernel_size"], params["dropout"]); model.load_state_dict(ckpt["state_dict"])
            predicted = _predict(model, xv, tm, ts); metric = _selection(val_frame, orig, predicted); metrics_by_seed.append(metric)
            details.append({"feature_group": stage, "features": ",".join(features), "window_steps": steps, **params, "seed": seed, "best_val_loss": ckpt["best_val_loss"], **metric, "epochs_run": len(log)})
            print(f"TCN候选 阶段={stage} | 窗口={steps}s | seed={seed} | 功率WAPE={metric['power_wape_percent']:.4f}% | 5秒能耗WAPE={metric['window_5s_wape_percent']:.4f}% | 整程能耗WAPE={metric['trip_energy_wape_percent']:.4f}% | 选择分数={metric['selection_score']:.4f}")
        averaged = {key: float(np.mean([m[key] for m in metrics_by_seed])) for key in metrics_by_seed[0]}
        return {"features": features, "window_steps": steps, **params, **averaged, "seed_count": len(seeds), "search_stage": stage}, details

    for group_name, features in config.FEATURE_GROUPS.items():
        candidates = []
        for steps in config.WINDOW_CANDIDATES:
            result, details = evaluate_candidate(features, steps, config.ABLATION_PARAMS, config.SEARCH_SEEDS, "特征消融:" + group_name)
            candidates.append(result); trial_rows.extend(details)
        best_group = min(candidates, key=lambda item: item["selection_score"])
        ablation_rows.append({"feature_group": group_name, "features": ",".join(features), "feature_count": len(features), **{key: best_group[key] for key in ("window_steps", "power_wape_percent", "window_5s_wape_percent", "trip_energy_wape_percent", "selection_score")}})
        pd.DataFrame(trial_rows).to_csv(config.SEARCH_TRIALS_CSV, index=False, encoding="utf-8")
        pd.DataFrame(ablation_rows).to_csv(config.FEATURE_ABLATION_CSV, index=False, encoding="utf-8")

    # 三/四维消融只作诊断；本轮正式实验严格固定七维，不因验证排名回退到旧输入。
    selected_group = config.SELECTED_FEATURE_GROUP
    features = config.FEATURE_GROUPS[selected_group]; rows = []
    for steps in config.WINDOW_CANDIDATES:
        for params in config.MODEL_CANDIDATES:
            result, details = evaluate_candidate(features, steps, params, config.SEARCH_SEEDS, "超参数:" + selected_group)
            rows.append(result); trial_rows.extend(details)
            pd.DataFrame(trial_rows).to_csv(config.SEARCH_TRIALS_CSV, index=False, encoding="utf-8")
            pd.DataFrame(rows).to_csv(config.SEARCH_RESULTS_CSV, index=False, encoding="utf-8")
    shortlist = sorted(rows, key=lambda item: item["selection_score"])[:config.REFINE_TOP_CANDIDATES]
    refined_rows = []
    for candidate in shortlist:
        params = {key: candidate[key] for key in ("channels", "kernel_size", "dropout", "learning_rate", "weight_decay")}
        result, details = evaluate_candidate(features, int(candidate["window_steps"]), params, config.REFINE_SEEDS, "复核")
        refined_rows.append(result); trial_rows.extend(details)
        pd.DataFrame(trial_rows).to_csv(config.SEARCH_TRIALS_CSV, index=False, encoding="utf-8")
    result = pd.DataFrame(refined_rows).sort_values("selection_score").reset_index(drop=True)
    result.to_csv(config.SEARCH_RESULTS_CSV, index=False, encoding="utf-8")
    best = result.iloc[0].to_dict(); config.SELECTED_CONFIG_JSON.write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_event("search_tcn_complete", candidate_count=len(result), trial_count=len(trial_rows), selected=best, search_file=str(config.SEARCH_RESULTS_CSV))
    return {"candidate_count": len(result), "trial_count": len(trial_rows), "feature_ablation_file": str(config.FEATURE_ABLATION_CSV), "selected": best, "search_file": str(config.SEARCH_RESULTS_CSV)}


def train_model() -> dict:
    """功能: 使用验证集最优配置进行多种子集成训练并生成测试功率预测。
    参数: 无，读取搜索结果和数据表。
    返回: 训练和预测摘要。
    调用位置: main的train或all模式。
    """
    train = pd.read_csv(config.TRAIN_CSV); val = pd.read_csv(config.VAL_CSV); test = pd.read_csv(config.TEST_CSV)
    selected = json.loads(config.SELECTED_CONFIG_JSON.read_text(encoding="utf-8")); features = list(selected["features"]); steps = int(selected["window_steps"]); params = {key: selected[key] for key in ("channels", "kernel_size", "dropout", "learning_rate", "weight_decay")}; params["channels"] = int(params["channels"]); params["kernel_size"] = int(params["kernel_size"])
    mean, std, tm, ts = _fit_scaler(train, features)
    xtr, ytr, _, _ = _windows(train, mean, std, tm, ts, steps, features); xv, yv, _, _ = _windows(val, mean, std, tm, ts, steps, features); xt, _, _, _ = _windows(test, mean, std, tm, ts, steps, features)
    _validate_window_coverage(train, steps, len(xtr)); _validate_window_coverage(val, steps, len(xv)); _validate_window_coverage(test, steps, len(xt))
    logs = []; checkpoints = []
    for seed in config.REFINE_SEEDS:
        ckpt, log = _fit_model(xtr, ytr, xv, yv, params, seed, config.EPOCHS, config.FINAL_PATIENCE); checkpoints.append(ckpt["state_dict"]); logs.extend([{**row, "seed": seed, "phase": "final"} for row in log])
        print(f"正式训练 seed={seed} | epochs={len(log)} | best_val_smooth_l1={ckpt['best_val_loss']:.6f} | train_samples={len(xtr)} | val_samples={len(xv)}")
    log_frame = pd.DataFrame(logs)
    log_frame.to_csv(config.TRAIN_LOG_CSV, index=False, encoding="utf-8")
    log_frame.to_json(config.TRAINING_EPOCH_LOG_JSONL, orient="records", lines=True, force_ascii=False)
    torch.save({"architecture_version": ARCHITECTURE_VERSION, "data_contract_version": config.DATA_CONTRACT_VERSION, "sma_window_seconds": config.SMA_WINDOW_SECONDS, "features": features, "window_steps": steps, "params": params, "target_mean": tm, "target_std": ts, "mean": mean.tolist(), "std": std.tolist(), "seed_count": len(checkpoints), "state_dicts": checkpoints}, config.MODEL_FILE)
    _log_event("train_complete", architecture=ARCHITECTURE_VERSION, selected_config=selected, seeds=list(config.REFINE_SEEDS), device=str(_device()), best_val_loss_by_seed=log_frame.groupby("seed").val_loss.min().to_dict(), model=str(config.MODEL_FILE))
    prediction_summary = predict_test()
    return {"device": str(_device()), "window_steps": steps, "features": features, "selected_params": params, "seed_count": len(checkpoints), "seeds": list(config.REFINE_SEEDS), "test_rows": prediction_summary["prediction_rows"], "model": str(config.MODEL_FILE)}


def predict_test() -> dict:
    """功能: 从已保存的三种子模型载入权重并重新生成冻结测试集预测。
    参数: 无，读取模型文件和测试数据。
    返回: 测试行程数、逐秒样本数及预测表路径。
    调用位置: main的predict模式。
    """
    checkpoint = torch.load(config.MODEL_FILE, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("模型权重不属于当前因果TCN架构，请先重新搜索并训练")
    features = checkpoint.get("features", [])
    if features != FEATURES or checkpoint.get("data_contract_version") != config.DATA_CONTRACT_VERSION:
        raise ValueError("模型输入字段与当前实测七维契约不一致，请重新搜索并训练")
    test = pd.read_csv(config.TEST_CSV); calibration = pd.read_csv(config.CALIBRATION_CSV); steps = int(checkpoint["window_steps"])
    seed_predictions, actual = _seed_predictions(test, checkpoint)
    calibration_predictions, calibration_actual = _seed_predictions(calibration, checkpoint)
    _validate_window_coverage(test, steps, len(actual)); _validate_window_coverage(calibration, steps, len(calibration_actual))
    predicted = np.mean(seed_predictions, axis=0)
    seed_std = np.std(seed_predictions, axis=0, ddof=1) if len(seed_predictions) > 1 else np.zeros_like(predicted)
    calibration_mean = calibration_predictions.mean(axis=0)
    power_scores = np.abs(calibration_actual - calibration_mean)
    calibration_power_bins = np.digitize(np.abs(calibration_mean), config.POWER_INTERVAL_BINS_W)
    test_power_bins = np.digitize(np.abs(predicted), config.POWER_INTERVAL_BINS_W)
    power_interval_bins = []
    for bin_index in range(len(config.POWER_INTERVAL_BINS_W) + 1):
        mask = calibration_power_bins == bin_index
        if not mask.any():
            raise ValueError(f"预测功率区间校准档 {bin_index} 没有校准样本")
        power_interval_bins.append({
            "lower_abs_power_w": 0.0 if bin_index == 0 else config.POWER_INTERVAL_BINS_W[bin_index - 1],
            "upper_abs_power_w": None if bin_index == len(config.POWER_INTERVAL_BINS_W) else config.POWER_INTERVAL_BINS_W[bin_index],
            "half_width_w": _split_conformal_quantile(power_scores[mask].tolist(), config.POWER_INTERVAL_COVERAGE),
            "calibration_rows": int(mask.sum()),
        })
    power_quantile = _split_conformal_quantile(power_scores.tolist(), config.POWER_INTERVAL_COVERAGE)
    interval_widths = np.asarray([item["half_width_w"] for item in power_interval_bins], dtype=float)
    ci_half = interval_widths[test_power_bins]
    output = test.copy().reset_index(drop=True)
    output["actual_speed_kmh"] = output["speed_kmh"].to_numpy()
    output["input_time_s"] = output.time_s.to_numpy()
    output["predicted_power_w"] = predicted; output["actual_power_w"] = actual
    output["power_seed_std_w"] = seed_std
    output["power_interval_half_width_w"] = ci_half
    output["power_prediction_interval_low_w"] = predicted - ci_half
    output["power_prediction_interval_high_w"] = predicted + ci_half
    output["power_pi90_low_w"] = output.power_prediction_interval_low_w
    output["power_pi90_high_w"] = output.power_prediction_interval_high_w
    for seed_index, seed_power in enumerate(seed_predictions):
        output[f"seed_{seed_index + 1}_predicted_power_w"] = seed_power
    output["predicted_energy_wh"] = predicted * config.SAMPLE_SECONDS / 3600; output["actual_energy_wh"] = actual * config.SAMPLE_SECONDS / 3600
    output["energy_pi90_low_wh"] = output.power_pi90_low_w * config.SAMPLE_SECONDS / 3600
    output["energy_pi90_high_wh"] = output.power_pi90_high_w * config.SAMPLE_SECONDS / 3600
    output["cumulative_energy_wh"] = output.groupby("trip_id").predicted_energy_wh.cumsum()
    for seed_index in range(len(seed_predictions)):
        seed_energy_column = f"seed_{seed_index + 1}_predicted_energy_wh"
        output[seed_energy_column] = output[f"seed_{seed_index + 1}_predicted_power_w"] * config.SAMPLE_SECONDS / 3600
    progress_grid = np.linspace(0.0, 1.0, 101)
    calibration_residual_profiles = []
    cursor = 0
    for _, part in calibration.groupby("trip_id", sort=False):
        end = cursor + len(part)
        residual_energy = (calibration_actual[cursor:end] - calibration_mean[cursor:end]) * config.SAMPLE_SECONDS / 3600
        residual_cumulative = np.cumsum(residual_energy)
        source_progress = (np.arange(len(part)) + 1) / len(part)
        calibration_residual_profiles.append(np.interp(progress_grid, source_progress, residual_cumulative, left=0.0))
        cursor = end
    calibration_profile_matrix = np.asarray(calibration_residual_profiles, dtype=float)
    rank = int(np.ceil((len(calibration_profile_matrix) + 1) * config.TRAJECTORY_INTERVAL_COVERAGE))
    if rank > len(calibration_profile_matrix):
        raise ValueError("校准行程数量不足，无法生成所要求覆盖率的累计能耗区间")
    cumulative_radius_grid = np.partition(np.abs(calibration_profile_matrix), rank - 1, axis=0)[rank - 1]
    output["trip_progress"] = output.groupby("trip_id").cumcount().add(1) / output.groupby("trip_id").trip_id.transform("size")
    output["cumulative_energy_interval_radius_wh"] = np.nan
    for _, indices in output.groupby("trip_id", sort=False).groups.items():
        progress = output.loc[indices, "trip_progress"].to_numpy()
        output.loc[indices, "cumulative_energy_interval_radius_wh"] = np.interp(progress, progress_grid, cumulative_radius_grid)
    output["cumulative_energy_pi90_low_wh"] = output.cumulative_energy_wh - output.cumulative_energy_interval_radius_wh
    output["cumulative_energy_pi90_high_wh"] = output.cumulative_energy_wh + output.cumulative_energy_interval_radius_wh
    calibration_trip_totals = calibration.assign(predicted_power_w=calibration_mean, actual_power_w=calibration_actual).groupby("trip_id", sort=False).agg(actual_energy_wh=("actual_power_w", lambda values: float(values.sum() * config.SAMPLE_SECONDS / 3600)), predicted_energy_wh=("predicted_power_w", lambda values: float(values.sum() * config.SAMPLE_SECONDS / 3600)))
    tcn_trip_scores = np.abs(calibration_trip_totals.actual_energy_wh - calibration_trip_totals.predicted_energy_wh).to_numpy()
    tcn_trip_radius = _split_conformal_quantile(tcn_trip_scores.tolist(), config.TRAJECTORY_INTERVAL_COVERAGE)
    test_trip_predicted = output.groupby("trip_id", sort=False).predicted_energy_wh.transform("sum")
    output["tcn_trip_energy_interval_radius_wh"] = tcn_trip_radius
    output["tcn_trip_energy_pi90_low_wh"] = test_trip_predicted - tcn_trip_radius
    output["tcn_trip_energy_pi90_high_wh"] = test_trip_predicted + tcn_trip_radius
    elapsed_s = output.groupby("trip_id").cumcount().add(1) * config.SAMPLE_SECONDS
    output["mean_energy_rate_wh_per_s"] = output.cumulative_energy_wh / elapsed_s
    output["mean_energy_rate_pi90_low_wh_per_s"] = output.cumulative_energy_pi90_low_wh / elapsed_s
    output["mean_energy_rate_pi90_high_wh_per_s"] = output.cumulative_energy_pi90_high_wh / elapsed_s
    output.to_csv(config.PREDICTIONS_CSV, index=False, encoding="utf-8")
    calibration_output = calibration.copy().reset_index(drop=True)
    calibration_output["actual_power_w"] = calibration_actual
    calibration_output["predicted_power_w"] = calibration_predictions.mean(axis=0)
    calibration_output["actual_energy_wh"] = calibration_output.actual_power_w * config.SAMPLE_SECONDS / 3600
    calibration_output["predicted_energy_wh"] = calibration_output.predicted_power_w * config.SAMPLE_SECONDS / 3600
    calibration_output.to_csv(config.CALIBRATION_PREDICTIONS_CSV, index=False, encoding="utf-8")
    calibration_info = {
        "method": "pooled per-second absolute-residual split conformal interval",
        "target_coverage": config.POWER_INTERVAL_COVERAGE,
        "calibration_trip_count": int(calibration.trip_id.nunique()),
        "calibration_row_count": int(len(power_scores)),
        "quantile_w": power_quantile,
        "power_bins_abs_prediction_w": list(config.POWER_INTERVAL_BINS_W),
        "conditional_intervals": power_interval_bins,
        "conditional_score": "按校准集TCN预测功率绝对值分箱，各档独立计算有限样本绝对残差分位数",
        "score": "absolute residual of each calibration second; marginal pointwise interval, not whole-trip simultaneous coverage",
        "interpretation": "90% marginal per-second power prediction interval; serial dependence means row count overstates independent information",
        "finite_sample_rank": int(np.ceil((len(power_scores) + 1) * config.POWER_INTERVAL_COVERAGE)),
        "trajectory_interval": {
            "method": "trip-level split conformal absolute cumulative-energy residual by normalized trip progress",
            "target_coverage": config.TRAJECTORY_INTERVAL_COVERAGE,
            "calibration_trip_count": int(calibration.trip_id.nunique()),
            "finite_sample_rank": rank,
            "progress_grid": progress_grid.tolist(),
            "radius_wh": cumulative_radius_grid.tolist(),
            "interpretation": "90% empirical trip-level cumulative-energy band; calibrated at matching normalized progress, not obtained by summing per-second power bounds",
        },
        "tcn_trip_energy_interval": {
            "method": "trip-level split conformal absolute error of offline TCN total energy",
            "target_coverage": config.TRAJECTORY_INTERVAL_COVERAGE,
            "calibration_trip_count": int(len(tcn_trip_scores)),
            "radius_wh": tcn_trip_radius,
            "interpretation": "one interval for the final total energy of an entire trip; it is not a per-second interval",
        },
    }
    config.POWER_INTERVAL_CALIBRATION_JSON.write_text(json.dumps(calibration_info, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_event("predict_test_complete", test_trips=int(output.trip_id.nunique()), calibration_trips=int(calibration.trip_id.nunique()), prediction_rows=len(output), prediction_file=str(config.PREDICTIONS_CSV), power_interval_method=calibration_info["method"], power_interval_coverage=config.POWER_INTERVAL_COVERAGE, power_interval_pooled_half_width_w=power_quantile, power_interval_conditional_bins=power_interval_bins)
    return {"test_trips": int(output.trip_id.nunique()), "calibration_trips": int(calibration.trip_id.nunique()), "prediction_rows": len(output), "power_interval_coverage": config.POWER_INTERVAL_COVERAGE, "power_interval_pooled_half_width_w": power_quantile, "power_interval_conditional_bins": power_interval_bins, "predictions_file": str(config.PREDICTIONS_CSV)}


def _rls_predict(actual: np.ndarray, baseline: np.ndarray, window_size: int, forgetting: float, covariance: float) -> np.ndarray:
    """功能: 对窗口能耗执行先预测、后更新的RLS校正。
    参数: actual/baseline为逐秒能耗，window_size为窗口长度，forgetting/covariance为RLS参数。
    返回: 逐窗口校正后的能耗。
    调用位置: search_rls、evaluate.
    """
    theta = np.array([0.0, 1.0]); P = covariance * np.eye(2); output = []
    for start in range(0, len(actual), window_size):
        a = float(actual[start:start + window_size].sum()); b = float(baseline[start:start + window_size].sum()); phi = np.array([1.0, b]); output.append(float(phi @ theta)); gain = P @ phi / (forgetting + phi @ P @ phi); theta = theta + gain * (a - phi @ theta); P = (P - np.outer(gain, phi) @ P) / forgetting
    return np.asarray(output)


def _rls_final_trajectory(trip_id: str, actual: np.ndarray, baseline: np.ndarray, window_size: int, forgetting: float, covariance: float, residual_variance_prior: float = 0.0, include_prior: bool = False) -> list[dict]:
    """功能: 回放逐窗口RLS反馈并重算整段最终能耗预测。
    参数: trip_id为行程标识，actual/baseline为秒级能量，window_size为反馈窗口点数，forgetting/covariance为递推参数。
    返回: 每次反馈后的已观测能量、最终能耗估计、剩余参数方差和真实终值记录。
    调用位置: calibration/evaluate流程。
    """
    actual = np.asarray(actual, dtype=float); baseline = np.asarray(baseline, dtype=float)
    actual_windows = np.array([actual[i:i + window_size].sum() for i in range(0, len(actual), window_size)])
    baseline_windows = np.array([baseline[i:i + window_size].sum() for i in range(0, len(baseline), window_size)])
    theta = np.array([0.0, 1.0]); covariance_matrix = covariance * np.eye(2)
    observed_energy = 0.0; records = []; count = len(actual_windows)
    residual_variance = max(float(residual_variance_prior), 0.0)
    def snapshot(completed_windows: int, progress: float, remaining: np.ndarray) -> dict:
        remaining_features = np.column_stack([np.ones(len(remaining)), remaining]) if len(remaining) else np.empty((0, 2))
        remaining_prediction = remaining_features @ theta if len(remaining) else np.empty(0)
        sum_features = remaining_features.sum(axis=0)
        # RLS递推矩阵是逆信息矩阵；乘创新方差后才是能量预测的参数方差。
        parameter_variance = residual_variance * float(sum_features @ covariance_matrix @ sum_features) if len(remaining) else 0.0
        residual_prediction_variance = len(remaining) * residual_variance
        return {"trip_id": str(trip_id), "completed_windows": completed_windows, "total_windows": count,
                "remaining_windows": len(remaining), "progress": progress, "observed_energy_wh": observed_energy,
                "predicted_remaining_energy_wh": float(remaining_prediction.sum()),
                "predicted_final_energy_wh": observed_energy + float(remaining_prediction.sum()),
                "actual_final_energy_wh": float(actual_windows.sum()),
                "parameter_variance_wh2": max(parameter_variance, 0.0),
                "remaining_residual_variance_wh2": max(residual_prediction_variance, 0.0),
                "baseline_final_energy_wh": float(baseline_windows.sum())}

    # completed_windows=0 is the deploy-time prior: no measured feedback has arrived.
    if include_prior:
        records.append(snapshot(0, 0.0, baseline_windows))
    for index, (actual_window, baseline_window) in enumerate(zip(actual_windows, baseline_windows)):
        phi = np.array([1.0, baseline_window])
        prediction_before_feedback = float(phi @ theta)
        innovation = float(actual_window - prediction_before_feedback)
        gain = covariance_matrix @ phi / (forgetting + phi @ covariance_matrix @ phi)
        theta = theta + gain * (actual_window - prediction_before_feedback)
        covariance_matrix = (covariance_matrix - np.outer(gain, phi) @ covariance_matrix) / forgetting
        residual_variance = 0.9 * residual_variance + 0.1 * innovation ** 2
        observed_energy += float(actual_window)
        remaining = baseline_windows[index + 1:]
        records.append(snapshot(index + 1, (index + 1) / count, remaining))
    return records


def _rls_trajectory_for_frame(frame: pd.DataFrame, window_size: int, forgetting: float, covariance: float, residual_variance_prior: float = 0.0, include_prior: bool = True) -> pd.DataFrame:
    """功能: 将秒级实测和预测能量逐行程聚合并执行在线RLS回放。
    参数: frame含trip_id、actual_energy_wh和predicted_energy_wh，其他参数为RLS配置。
    返回: 所有行程每个反馈点的整段能耗估计轨迹。
    调用位置: evaluate_and_plot。
    """
    records = []
    for trip_id, part in frame.groupby("trip_id", sort=False):
        records.extend(_rls_final_trajectory(trip_id, part.actual_energy_wh.to_numpy(), part.predicted_energy_wh.to_numpy(), window_size, forgetting, covariance, residual_variance_prior, include_prior=include_prior))
    return pd.DataFrame(records)


def _rls_online_second_predictions(frame: pd.DataFrame, window_size: int, forgetting: float, covariance: float) -> np.ndarray:
    """功能: 在每个完整窗口反馈后更新RLS，并输出窗口内因果秒级能耗预测。
    参数: frame含trip_id、actual_energy_wh和predicted_energy_wh，其他参数为RLS配置。
    返回: 与输入行顺序一致的在线校正秒级能耗预测数组。
    调用位置: evaluate_and_plot。
    """
    predictions = np.empty(len(frame), dtype=float)
    cursor = 0
    for _, part in frame.groupby("trip_id", sort=False):
        actual = part.actual_energy_wh.to_numpy(float)
        baseline = part.predicted_energy_wh.to_numpy(float)
        theta = np.array([0.0, 1.0])
        covariance_matrix = covariance * np.eye(2)
        for start in range(0, len(part), window_size):
            end = min(start + window_size, len(part))
            window_base = baseline[start:end]
            # theta[0] is a window-level Wh offset; distribute it over seconds so
            # the second-level predictions sum exactly to the window prediction.
            predictions[cursor + start:cursor + end] = theta[0] / max(end - start, 1) + theta[1] * window_base
            phi = np.array([1.0, float(window_base.sum())])
            actual_window = float(actual[start:end].sum())
            innovation = actual_window - float(phi @ theta)
            gain = covariance_matrix @ phi / (forgetting + phi @ covariance_matrix @ phi)
            theta = theta + gain * innovation
            covariance_matrix = (covariance_matrix - np.outer(gain, phi) @ covariance_matrix) / forgetting
        cursor += len(part)
    return predictions


def _calibrate_rls_progress(calibration: pd.DataFrame, target: pd.DataFrame) -> dict:
    """功能: 用独立行程在相同反馈进度校准最终能耗区间。
    参数: calibration为校准回放，target为待赋予区间的测试回放。
    返回: 逐进度校准分位数；同时向两张回放表写入区间列。
    调用位置: evaluate_and_plot及区间测试。
    """
    grid = np.linspace(0.0, 1.0, 101)
    profiles = []
    for frame in (calibration, target):
        frame["total_prediction_variance_wh2"] = frame.parameter_variance_wh2 + frame.remaining_residual_variance_wh2
    for _, part in calibration.groupby("trip_id", sort=False):
        part = part.sort_values("progress")
        error = np.abs(part.actual_final_energy_wh - part.predicted_final_energy_wh)
        scale = np.sqrt(np.maximum(part.total_prediction_variance_wh2.to_numpy(float), 1.0))
        profiles.append(np.interp(grid, part.progress, error / scale))
    quantiles = np.array([_split_conformal_quantile(values.tolist(), config.CALIBRATION_COVERAGE) for values in np.array(profiles).T])
    if not np.isfinite(quantiles).all():
        raise ValueError("RLS独立校准行程不足以估计目标覆盖率")
    for frame in (calibration, target):
        frame["progress_calibration_quantile"] = np.interp(frame.progress, grid, quantiles)
        frame["interval_radius_wh"] = np.where(frame.remaining_windows > 0, frame.progress_calibration_quantile * np.sqrt(np.maximum(frame.total_prediction_variance_wh2, 1.0)), 0.0)
        frame["predicted_final_lower_wh"] = frame.predicted_final_energy_wh - frame.interval_radius_wh
        frame["predicted_final_upper_wh"] = frame.predicted_final_energy_wh + frame.interval_radius_wh
    return {"method": "trip-separated progress-conditional pointwise calibration; no simultaneous whole-trajectory guarantee", "nominal_coverage": config.CALIBRATION_COVERAGE, "trip_count": len(profiles), "progress_grid": grid.tolist(), "normalized_quantile": quantiles.tolist(), "quantile_max": float(quantiles.max()), "initial_radius_wh": target.loc[target.completed_windows == 0, "interval_radius_wh"].tolist()}


def search_rls() -> dict:
    """功能: 在验证集按完整行程搜索RLS窗口和递推参数。
    参数: 无。
    返回: 最优RLS组合和搜索表路径。
    调用位置: main的search或all模式。
    """
    val = pd.read_csv(config.VAL_CSV); selected = json.loads(config.SELECTED_CONFIG_JSON.read_text(encoding="utf-8")); features = list(selected["features"]); steps = int(selected["window_steps"]); train = pd.read_csv(config.TRAIN_CSV); mean, std, tm, ts = _fit_scaler(train, features); xv, yv, _, orig = _windows(val, mean, std, tm, ts, steps, features)
    _validate_window_coverage(val, steps, len(xv))
    # 用最终选定配置在验证集重新拟合一个基线，搜索只读取其预测，不接触测试集。
    params = {key: selected[key] for key in ("channels", "kernel_size", "dropout", "learning_rate", "weight_decay")}; params["channels"] = int(params["channels"]); params["kernel_size"] = int(params["kernel_size"]); xtr, ytr, _, _ = _windows(train, mean, std, tm, ts, steps, features); ckpt, _ = _fit_model(xtr, ytr, xv, yv, params, config.RANDOM_SEED, config.EPOCHS, config.SEARCH_PATIENCE + 3); model = TCN(len(features), params["channels"], params["kernel_size"], float(params["dropout"])); model.load_state_dict(ckpt["state_dict"]); base = _predict(model, xv, tm, ts) * config.SAMPLE_SECONDS / 3600
    val_frame = val.copy().reset_index(drop=True); base_frame = val_frame.copy(); base_frame["actual_energy"] = orig * config.SAMPLE_SECONDS / 3600; base_frame["baseline_energy"] = base
    rows = []
    for seconds in config.RLS_WINDOWS_SECONDS:
        for forgetting in config.RLS_FORGETTING_FACTORS:
            for covariance in config.RLS_INITIAL_COVARIANCES:
                all_actual, all_base, corrected = [], [], []; actual_trip, base_trip, corrected_trip = [], [], []
                for _, part in base_frame.groupby("trip_id", sort=False):
                    a = part.actual_energy.to_numpy(); b = part.baseline_energy.to_numpy(); grouped = pd.DataFrame({"a": a, "b": b}).groupby(np.arange(len(a)) // seconds, sort=True).sum(); aw = grouped.a.to_numpy(); bw = grouped.b.to_numpy(); r = _rls_predict(aw, bw, 1, forgetting, covariance); all_actual.append(aw); all_base.append(bw); corrected.append(r); actual_trip.append(float(aw.sum())); base_trip.append(float(bw.sum())); corrected_trip.append(float(r.sum()))
                a = np.concatenate(all_actual); b = np.concatenate(all_base); r = np.concatenate(corrected); trip_wape = _wape(np.asarray(actual_trip), np.asarray(corrected_trip)); rows.append({"window_seconds": seconds, "forgetting_factor": forgetting, "initial_covariance": covariance, "tcn_window_wape_percent": _wape(a, b), "rls_window_wape_percent": _wape(a, r), "tcn_trip_wape_percent": _wape(np.asarray(actual_trip), np.asarray(base_trip)), "rls_trip_wape_percent": trip_wape, "selection_score": trip_wape})
                print(f"RLS候选 window={seconds}s | forgetting={forgetting:.2f} | covariance={covariance:g} | 秒级能耗窗口WAPE={rows[-1]['rls_window_wape_percent']:.4f}% | 整程能耗WAPE={trip_wape:.4f}%")
    result = pd.DataFrame(rows).sort_values("selection_score").reset_index(drop=True); result.to_csv(config.RLS_SEARCH_CSV, index=False, encoding="utf-8"); best = result.iloc[0].to_dict(); selected.update({"rls_window_seconds": best["window_seconds"], "rls_forgetting_factor": best["forgetting_factor"], "rls_initial_covariance": best["initial_covariance"]}); config.SELECTED_CONFIG_JSON.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"); _log_event("search_rls_complete", candidate_count=len(result), selected=best, search_file=str(config.RLS_SEARCH_CSV)); return {"candidate_count": len(result), "selected": best, "search_file": str(config.RLS_SEARCH_CSV)}


def evaluate_and_plot() -> dict:
    """功能: 依据冻结的模型预测和RLS配置生成测试指标、图表与窗口结果。
    参数: 无。
    返回: TCN、RLS和逐行程指标。
    调用位置: main的evaluate或all模式。
    """
    pred = pd.read_csv(config.PREDICTIONS_CSV)
    # evaluate may be called repeatedly; remove only fields produced by this stage.
    derived_columns = [column for column in pred.columns if column.startswith("rls_") or column in {"window", "completed_windows"}]
    pred = pred.drop(columns=derived_columns, errors="ignore")
    selected = json.loads(config.SELECTED_CONFIG_JSON.read_text(encoding="utf-8")); window = int(selected["rls_window_seconds"]); ff = float(selected["rls_forgetting_factor"]); cov = float(selected["rls_initial_covariance"]); pred["window"] = pred.groupby("trip_id").cumcount() // window
    windows = pred.groupby(["trip_id", "window"], as_index=False).agg(actual_energy_wh=("actual_energy_wh", "sum"), predicted_energy_wh=("predicted_energy_wh", "sum")); corrected = []
    for _, part in windows.groupby("trip_id", sort=False): corrected.extend(_rls_predict(part.actual_energy_wh.to_numpy(), part.predicted_energy_wh.to_numpy(), 1, ff, cov).tolist())
    windows["rls_energy_wh"] = corrected
    window_counts = pred.groupby(["trip_id", "window"], as_index=False).size().rename(columns={"size": "window_seconds"})
    windows = windows.merge(window_counts, on=["trip_id", "window"], how="left")
    windows.to_csv(config.RLS_WINDOWS_CSV, index=False, encoding="utf-8")
    validation = pd.read_csv(config.VAL_CSV)
    checkpoint = torch.load(config.MODEL_FILE, map_location="cpu", weights_only=False)
    validation_seed_predictions, validation_actual = _seed_predictions(validation, checkpoint)
    validation_frame = validation.copy().reset_index(drop=True)
    validation_frame["actual_energy_wh"] = validation_actual * config.SAMPLE_SECONDS / 3600
    validation_frame["predicted_energy_wh"] = validation_seed_predictions.mean(axis=0) * config.SAMPLE_SECONDS / 3600
    validation_frame["window"] = validation_frame.groupby("trip_id").cumcount() // window
    validation_windows = validation_frame.groupby(["trip_id", "window"], as_index=False).agg(actual_energy_wh=("actual_energy_wh", "sum"), predicted_energy_wh=("predicted_energy_wh", "sum"))
    validation_innovations = []
    for _, part in validation_windows.groupby("trip_id", sort=False):
        corrected_validation = _rls_predict(part.actual_energy_wh.to_numpy(), part.predicted_energy_wh.to_numpy(), 1, ff, cov)
        validation_innovations.extend((part.actual_energy_wh.to_numpy() - corrected_validation).tolist())
    residual_variance_prior = float(np.mean(np.square(validation_innovations))) if validation_innovations else 0.0
    test_trajectory = _rls_trajectory_for_frame(pred, window, ff, cov, residual_variance_prior)
    calibration = pd.read_csv(config.CALIBRATION_PREDICTIONS_CSV)
    calibration_trajectory = _rls_trajectory_for_frame(calibration, window, ff, cov, residual_variance_prior)
    calibration["rls_second_energy_wh"] = _rls_online_second_predictions(calibration, window, ff, cov)
    rls_second_interval_radius_wh = _split_conformal_quantile(np.abs(calibration.actual_energy_wh - calibration.rls_second_energy_wh).tolist(), config.POWER_INTERVAL_COVERAGE)
    pred["rls_second_energy_wh"] = _rls_online_second_predictions(pred, window, ff, cov)
    pred["rls_window_seconds"] = pred.groupby(["trip_id", "window"], sort=False).trip_id.transform("size")
    pred["rls_window_energy_wh"] = pred.groupby(["trip_id", "window"], sort=False).rls_second_energy_wh.transform("sum")
    pred["rls_second_energy_interval_radius_wh"] = rls_second_interval_radius_wh
    pred["rls_second_energy_pi90_low_wh"] = pred.rls_second_energy_wh - pred.rls_second_energy_interval_radius_wh
    pred["rls_second_energy_pi90_high_wh"] = pred.rls_second_energy_wh + pred.rls_second_energy_interval_radius_wh
    rls_interval_calibration = _calibrate_rls_progress(calibration_trajectory, test_trajectory)
    rls_quantile = float(rls_interval_calibration["quantile_max"])
    # A row in window k can only use feedback from windows < k.  The trajectory
    # contains the deploy-time prior at completed_windows=0 for the first window.
    pred["completed_windows"] = pred["window"]
    test_trajectory["trip_id"] = test_trajectory["trip_id"].astype(str)
    pred["trip_id"] = pred["trip_id"].astype(str)
    pred = pred.merge(test_trajectory[["trip_id", "completed_windows", "predicted_final_energy_wh", "predicted_final_lower_wh", "predicted_final_upper_wh"]], on=["trip_id", "completed_windows"], how="left", validate="many_to_one")
    pred.rename(columns={"predicted_final_energy_wh": "rls_final_energy_wh", "predicted_final_lower_wh": "rls_final_energy_pi95_low_wh", "predicted_final_upper_wh": "rls_final_energy_pi95_high_wh"}, inplace=True)
    pred.drop(columns=["completed_windows"], inplace=True)
    pred["rls_final_energy_interval_radius_wh"] = (pred.rls_final_energy_pi95_high_wh - pred.rls_final_energy_pi95_low_wh) / 2
    pred.to_csv(config.PREDICTIONS_CSV, index=False, encoding="utf-8")
    test_trajectory.to_csv(config.RLS_TRAJECTORY_CSV, index=False, encoding="utf-8")
    calibration_trajectory.to_csv(config.RLS_CALIBRATION_REPLAY_CSV, index=False, encoding="utf-8")
    trips = windows.groupby("trip_id", as_index=False)[["actual_energy_wh", "predicted_energy_wh", "rls_energy_wh"]].sum()
    trips["trip_id"] = trips["trip_id"].astype(str)
    trip_interval = pred.groupby("trip_id", as_index=False).agg(tcn_trip_energy_interval_radius_wh=("tcn_trip_energy_interval_radius_wh", "first"), tcn_trip_energy_pi90_low_wh=("tcn_trip_energy_pi90_low_wh", "first"), tcn_trip_energy_pi90_high_wh=("tcn_trip_energy_pi90_high_wh", "first"), rls_final_energy_interval_radius_wh=("rls_final_energy_interval_radius_wh", "first"), rls_final_energy_pi95_low_wh=("rls_final_energy_pi95_low_wh", "first"), rls_final_energy_pi95_high_wh=("rls_final_energy_pi95_high_wh", "first"))
    trips = trips.merge(trip_interval, on="trip_id", how="left")
    pred["distance_km"] = np.maximum(pred.actual_speed_kmh, 0) * config.SAMPLE_SECONDS / 3600; distance = pred.groupby("trip_id", as_index=False).distance_km.sum(); trips = trips.merge(distance, on="trip_id"); trips["actual_wh_per_km"] = trips.actual_energy_wh / trips.distance_km.clip(lower=.01); trips["tcn_wh_per_km"] = trips.predicted_energy_wh / trips.distance_km.clip(lower=.01); trips["rls_wh_per_km"] = trips.rls_energy_wh / trips.distance_km.clip(lower=.01); trips.to_csv(config.TRIP_METRICS_CSV, index=False, encoding="utf-8")
    def metric(a, b):
        e = a - b; return {"mae_wh": float(np.mean(np.abs(e))), "rmse_wh": float(np.sqrt(np.mean(e ** 2))), "mape_percent": float(np.mean(np.abs(e) / np.maximum(np.abs(a), 1e-3)) * 100), "wape_percent": _wape(a, b)}
    power_wape = _wape(pred.actual_power_w.to_numpy(), pred.predicted_power_w.to_numpy())
    power_point_coverage = float(((pred.actual_power_w >= pred.power_prediction_interval_low_w) & (pred.actual_power_w <= pred.power_prediction_interval_high_w)).mean() * 100)
    power_trip_coverage = float(pred.groupby("trip_id").apply(lambda part: ((part.actual_power_w >= part.power_prediction_interval_low_w) & (part.actual_power_w <= part.power_prediction_interval_high_w)).all()).mean() * 100)
    power_bin_ids = np.digitize(np.abs(pred.predicted_power_w.to_numpy()), config.POWER_INTERVAL_BINS_W)
    power_bin_coverage = {}
    for bin_index in range(len(config.POWER_INTERVAL_BINS_W) + 1):
        mask = power_bin_ids == bin_index
        low = 0.0 if bin_index == 0 else config.POWER_INTERVAL_BINS_W[bin_index - 1]
        high = None if bin_index == len(config.POWER_INTERVAL_BINS_W) else config.POWER_INTERVAL_BINS_W[bin_index]
        if mask.any():
            coverage = float(((pred.actual_power_w.to_numpy()[mask] >= pred.power_prediction_interval_low_w.to_numpy()[mask]) & (pred.actual_power_w.to_numpy()[mask] <= pred.power_prediction_interval_high_w.to_numpy()[mask])).mean() * 100)
            power_bin_coverage[f"{low:g}_to_{'inf' if high is None else f'{high:g}'}_w"] = {"count": int(mask.sum()), "coverage_percent": coverage}
    cumulative_coverage = float(((pred.actual_energy_wh.groupby(pred.trip_id).cumsum() >= pred.cumulative_energy_pi90_low_wh) & (pred.actual_energy_wh.groupby(pred.trip_id).cumsum() <= pred.cumulative_energy_pi90_high_wh)).mean() * 100)
    tcn_trip_coverage = float(((trips.actual_energy_wh >= trips.tcn_trip_energy_pi90_low_wh) & (trips.actual_energy_wh <= trips.tcn_trip_energy_pi90_high_wh)).mean() * 100)
    rls_second_coverage = float(((pred.actual_energy_wh >= pred.rls_second_energy_pi90_low_wh) & (pred.actual_energy_wh <= pred.rls_second_energy_pi90_high_wh)).mean() * 100)
    online_rls = test_trajectory[test_trajectory.progress < 1.0]
    rls_coverage = float(((online_rls.actual_final_energy_wh >= online_rls.predicted_final_lower_wh) & (online_rls.actual_final_energy_wh <= online_rls.predicted_final_upper_wh)).mean() * 100) if len(online_rls) else float("nan")
    windows["tcn_abs_error"] = np.abs(windows.actual_energy_wh - windows.predicted_energy_wh)
    windows["rls_abs_error"] = np.abs(windows.actual_energy_wh - windows.rls_energy_wh)
    metrics = {"tcn": metric(trips.actual_energy_wh.to_numpy(), trips.predicted_energy_wh.to_numpy()), "tcn_rls": metric(trips.actual_energy_wh.to_numpy(), trips.rls_energy_wh.to_numpy()), "trip_count": len(trips), "window_count": len(windows), "prediction_rows": len(pred), "power_wape_percent": power_wape, "window_energy_wape_percent": _wape(windows.actual_energy_wh.to_numpy(), windows.predicted_energy_wh.to_numpy()), "rls_window_energy_wape_percent": _wape(windows.actual_energy_wh.to_numpy(), windows.rls_energy_wh.to_numpy()), "prediction_intervals": {"power_nominal_coverage": config.POWER_INTERVAL_COVERAGE, "power_method": "calibration-trip split conformal absolute residual quantiles stratified by absolute predicted power; marginal pointwise bands", "power_interval_half_width_median_w": float(pred.power_interval_half_width_w.median()), "power_interval_half_width_pooled_w": float(json.loads(config.POWER_INTERVAL_CALIBRATION_JSON.read_text(encoding="utf-8"))["quantile_w"]), "power_point_empirical_coverage_percent": power_point_coverage, "power_conditional_bin_coverage": power_bin_coverage, "power_whole_trip_empirical_coverage_percent": power_trip_coverage, "power_interval_unit": "逐秒功率边际误差；不是整条行程同时覆盖区间", "tcn_second_energy_nominal_coverage": config.POWER_INTERVAL_COVERAGE, "tcn_second_energy_coverage_percent": power_point_coverage, "tcn_second_energy_interval_unit": "每秒电能，Wh；由逐秒功率区间乘以1秒换算", "tcn_cumulative_energy_nominal_coverage": config.TRAJECTORY_INTERVAL_COVERAGE, "tcn_cumulative_energy_method": "calibration-trip absolute cumulative-energy residual at matched normalized trip progress", "tcn_cumulative_energy_coverage_percent": cumulative_coverage, "tcn_cumulative_energy_interval_width_median_wh": float((pred.cumulative_energy_pi90_high_wh - pred.cumulative_energy_pi90_low_wh).median()), "tcn_trip_energy_nominal_coverage": config.TRAJECTORY_INTERVAL_COVERAGE, "tcn_trip_energy_coverage_percent": tcn_trip_coverage, "tcn_trip_energy_interval_width_median_wh": float((trips.tcn_trip_energy_pi90_high_wh - trips.tcn_trip_energy_pi90_low_wh).median()), "tcn_trip_energy_interval_unit": "整个测试行程最终净能耗，Wh；每条行程只有一个区间", "rls_second_energy_nominal_coverage": config.POWER_INTERVAL_COVERAGE, "rls_second_energy_coverage_percent": rls_second_coverage, "rls_second_energy_interval_width_median_wh": float(2 * rls_second_interval_radius_wh), "rls_second_energy_interval_unit": "在线RLS按5秒反馈窗口校正后，映射到窗口内每秒的等效净能耗，Wh", "rls_nominal_coverage": config.CALIBRATION_COVERAGE, "rls_method": "independent-trip progress-conditional conformal calibration of online final-energy errors using remaining-error variance plus RLS parameter covariance", "rls_online_final_energy_empirical_coverage_percent": rls_coverage, "rls_online_final_energy_interval_width_median_wh": float(online_rls.interval_radius_wh.median() * 2), "rls_online_snapshot_count": int(len(online_rls)), "rls_calibration_trip_count": int(calibration_trajectory.trip_id.nunique()), "rls_calibration_quantile_max": rls_quantile, "rls_terminal_feedback_excluded": True}, "selected_config": selected, "wh_per_km": {"actual_mean": float(trips.actual_wh_per_km.mean()), "tcn_mean": float(trips.tcn_wh_per_km.mean()), "rls_mean": float(trips.rls_wh_per_km.mean())}}
    config.METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    calibration_summary = {"tcn_second_energy": {"nominal_coverage": config.POWER_INTERVAL_COVERAGE, "coverage_percent": power_point_coverage, "unit": "每秒净能耗 Wh", "interval_source": "TCN逐秒功率区间乘以1秒"}, "tcn_trip_energy": {"nominal_coverage": config.TRAJECTORY_INTERVAL_COVERAGE, "coverage_percent": tcn_trip_coverage, "median_width_wh": float((trips.tcn_trip_energy_pi90_high_wh - trips.tcn_trip_energy_pi90_low_wh).median()), "unit": "整段最终净能耗 Wh", "interval_source": "独立校准行程最终能耗绝对误差"}, "tcn_cumulative_energy": {"nominal_coverage": config.TRAJECTORY_INTERVAL_COVERAGE, "coverage_percent": cumulative_coverage, "median_width_wh": float((pred.cumulative_energy_pi90_high_wh - pred.cumulative_energy_pi90_low_wh).median()), "unit": "截至当前时刻累计净能耗 Wh", "interval_source": "独立校准行程累计误差按相对进度校准"}, "rls_second_energy": {"nominal_coverage": config.POWER_INTERVAL_COVERAGE, "coverage_percent": rls_second_coverage, "median_width_wh": float(2 * rls_second_interval_radius_wh), "unit": "RLS窗口反馈后的每秒等效净能耗 Wh", "interval_source": "独立校准行程逐秒在线RLS残差"}, "rls_final_energy": {"nominal_coverage": config.CALIBRATION_COVERAGE, "coverage_percent": rls_coverage, "median_width_wh": float(online_rls.interval_radius_wh.median() * 2), "unit": "已观测真实能耗加剩余预测的整段最终净能耗 Wh", "interval_source": "相同反馈进度的剩余误差与RLS参数协方差校准"}, "power_calibration_trips": int(calibration.trip_id.nunique()), "rls_calibration_trips": int(calibration_trajectory.trip_id.nunique()), "rls_normalized_trip_quantile": rls_quantile, "rls_residual_variance_prior_wh2": residual_variance_prior, "rls_interval_components": ["剩余窗口预测误差方差", "RLS参数协方差", "相同反馈进度校准"]}
    config.CALIBRATION_METRICS_JSON.write_text(json.dumps(calibration_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot = pred[pred.trip_id == pred.trip_id.iloc[0]].copy(); plot["actual_cum"] = plot.actual_energy_wh.cumsum(); plot["pred_cum"] = plot.predicted_energy_wh.cumsum(); _plot_all(pred, plot, trips, test_trajectory)
    _log_event("evaluate_complete", trip_count=len(trips), prediction_rows=len(pred), power_wape_percent=power_wape, power_interval_coverage_percent=power_point_coverage, power_trip_coverage_percent=power_trip_coverage, rls_online_interval_coverage_percent=rls_coverage, trip_energy_wape_percent=metrics["tcn"]["wape_percent"], rls_trip_energy_wape_percent=metrics["tcn_rls"]["wape_percent"], output=str(config.METRICS_JSON))
    return metrics


def _save_rls_gifs(trajectory: pd.DataFrame) -> None:
    """功能: 保存RLS整段最终能耗预测及区间宽度的反馈动画。
    参数: trajectory为测试行程逐反馈点预测与校准区间表。
    返回: None。
    调用位置: _plot_all。
    """
    if trajectory.empty:
        return
    counts = trajectory.groupby("trip_id").size()
    target_count = float(counts.median())
    trip_id = (counts - target_count).abs().idxmin()
    part = trajectory[trajectory.trip_id == trip_id].sort_values("completed_windows").reset_index(drop=True)
    frame_ids = np.unique(np.linspace(0, len(part) - 1, min(60, len(part))).round().astype(int))
    baseline = float(part.baseline_final_energy_wh.iloc[0]); actual = float(part.actual_final_energy_wh.iloc[0])
    fig, ax = plt.subplots(figsize=(8, 4.5))

    def update_final(frame_index: int):
        ax.clear(); end = frame_ids[frame_index] + 1; shown = part.iloc[:end]
        ax.axhline(baseline, color="tab:gray", linestyle="--", label="TCN基准总能耗")
        ax.axhline(actual, color="black", linestyle=":", label="真实整段能耗")
        ax.plot(shown.progress, shown.predicted_final_energy_wh, color="tab:blue", marker="o", markersize=2, label="RLS最终能耗估计")
        ax.fill_between(shown.progress.to_numpy(float), shown.predicted_final_lower_wh.to_numpy(float), shown.predicted_final_upper_wh.to_numpy(float), color="tab:blue", alpha=.2, label="校准预测区间")
        ax.set(xlim=(0, 1), xlabel="已观测行程比例", ylabel="整段最终能耗估计 (Wh)", title=f"RLS反馈更新 | 测试行程 {trip_id} | 已完成 {int(shown.completed_windows.iloc[-1])}/{int(shown.total_windows.iloc[-1])} 窗口")
        ax.legend(loc="best", fontsize=8); ax.grid(alpha=.2)
        return ax.lines

    FuncAnimation(fig, update_final, frames=len(frame_ids), interval=120, blit=False).save(config.GIFS["rls_final_energy"], writer=PillowWriter(fps=8))
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    def update_width(frame_index: int):
        ax.clear(); end = frame_ids[frame_index] + 1; shown = part.iloc[:end]
        ax.plot(shown.progress, shown.interval_radius_wh * 2, color="tab:red", marker="o", markersize=2, label="预测区间全宽")
        ax.set(xlim=(0, 1), xlabel="已观测行程比例", ylabel="整段能耗区间宽度 (Wh)", title=f"RLS剩余预测不确定性 | 测试行程 {trip_id}")
        ax.legend(loc="best"); ax.grid(alpha=.2)
        return ax.lines

    FuncAnimation(fig, update_width, frames=len(frame_ids), interval=120, blit=False).save(config.GIFS["rls_interval_width"], writer=PillowWriter(fps=8))
    plt.close(fig)


def _plot_all(pred: pd.DataFrame, sample: pd.DataFrame, trips: pd.DataFrame, rls_trajectory: pd.DataFrame) -> None:
    """功能: 生成损失、搜索、散点、残差、行程指标和代表行程图。
    参数: pred为测试逐秒预测，sample为代表行程，trips为逐行程汇总。
    返回: None。
    调用位置: evaluate_and_plot。
    """
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    scales = {}

    def save_figure(key: str, x_label: str, y_label: str, units: str, x_limits: tuple[float, float] | None = None, y_limits: tuple[float, float] | None = None) -> None:
        path = config.FIGURES[key]
        if x_limits is not None:
            plt.xlim(*x_limits)
        if y_limits is not None:
            plt.ylim(*y_limits)
        plt.xlabel(x_label); plt.ylabel(y_label); plt.tight_layout()
        figure = plt.gcf()
        width_in, height_in = figure.get_size_inches()
        axes_info = [{"xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim())} for ax in figure.axes]
        plt.savefig(path, dpi=180); plt.close()
        scales[path.name] = {"width_in": float(width_in), "height_in": float(height_in), "width_px": int(round(width_in * 180)), "height_px": int(round(height_in * 180)), "dpi": 180, "x_label": x_label, "y_label": y_label, "units": units, "x_limits": axes_info[-1]["xlim"], "y_limits": axes_info[-1]["ylim"], "axes": axes_info}

    if config.TRAIN_LOG_CSV.exists():
        log = pd.read_csv(config.TRAIN_LOG_CSV)
        seeds = list(log.seed.unique())
        fig, axes = plt.subplots(len(seeds), 1, figsize=(11, 3 * len(seeds)), squeeze=False)
        for ax, seed in zip(axes[:, 0], seeds):
            part = log[log.seed == seed]
            ax.plot(part.epoch, part.train_loss, label="训练（含dropout）")
            ax.plot(part.epoch, part.val_loss, label="验证（关闭dropout）")
            ax.axvline(part.loc[part.val_loss.idxmin(), "epoch"], color="tab:gray", linestyle=":", label="最佳验证epoch")
            ax.set_title(f"种子 {seed}"); ax.set_ylabel("标准化 SmoothL1"); ax.legend(); ax.grid(alpha=.2)
        save_figure("loss", "轮次", "标准化 SmoothL1", "loss")
    if config.SEARCH_RESULTS_CSV.exists():
        search = pd.read_csv(config.SEARCH_RESULTS_CSV).sort_values("selection_score"); plt.figure(figsize=(10, 5.5)); plt.bar(np.arange(len(search)), search.selection_score); save_figure("search", "候选配置（按综合分数排序）", "验证综合分数", "score")
    if config.RLS_SEARCH_CSV.exists():
        search = pd.read_csv(config.RLS_SEARCH_CSV).sort_values("selection_score").reset_index(drop=True); plt.figure(figsize=(10, 5.5)); plt.bar(np.arange(len(search)), search.selection_score); save_figure("rls_search", "RLS候选组合（按验证行程误差排序）", "验证行程能耗 WAPE (%)", "percent")
    lo, hi = float(min(pred.actual_power_w.min(), pred.predicted_power_w.min())), float(max(pred.actual_power_w.max(), pred.predicted_power_w.max()))
    plt.figure(figsize=(10, 5.5)); plt.scatter(pred.actual_power_w, pred.predicted_power_w, s=3, alpha=.18); plt.plot([lo, hi], [lo, hi], "r--"); save_figure("power_scatter", "实测功率 (W)", "预测功率 (W)", "W", (lo, hi), (lo, hi))
    plt.figure(figsize=(10, 5.5)); plt.hist(pred.predicted_power_w - pred.actual_power_w, bins=100); save_figure("residual", "预测误差 (W)", "样本数", "W/count")
    plt.figure(figsize=(10, 5.5)); x = np.arange(len(trips)); plt.plot(x, trips.actual_energy_wh, "o-", label="实测"); plt.plot(x, trips.predicted_energy_wh, "o-", label="TCN"); plt.plot(x, trips.rls_energy_wh, "o-", label="TCN+RLS"); plt.legend(); save_figure("trip_energy", "测试行程序号", "净能耗 (Wh)", "Wh")
    plt.figure(figsize=(10, 5.5)); plt.plot(sample.time_s, sample.actual_cum, label="实测累计能耗"); plt.plot(sample.time_s, sample.pred_cum, label="TCN累计预测"); plt.fill_between(sample.time_s, sample.cumulative_energy_pi90_low_wh, sample.cumulative_energy_pi90_high_wh, alpha=.2, label="90%行程进度校准区间"); plt.title(f"GECR真实道路行程 {sample.trip_id.iloc[0]}"); plt.legend(); save_figure("trip_trace", "时间 (s)", "累计电池侧净能耗 (Wh)", "Wh")

    route_summary = pred.groupby("trip_id").agg(distance_km=("distance_km", "sum"), duration_s=("task_duration_s", "first")).sort_values("distance_km")
    route_ids = route_summary.iloc[np.linspace(0, len(route_summary) - 1, min(8, len(route_summary))).round().astype(int)].index.tolist()
    routes = pred[pred.trip_id.isin(route_ids)].copy()
    routes["latitude"] = routes["latitude"].interpolate().bfill()
    routes["longitude"] = routes["longitude"].interpolate().bfill()
    plt.figure(figsize=(10, 7));
    for trip_id, part in routes.groupby("trip_id", sort=True):
        plt.plot(part.longitude, part.latitude, linewidth=1.0, alpha=.8, label=str(trip_id))
    plt.legend(title="trip", ncol=2); save_figure("multi_route_map", "经度 (degree)", "纬度 (degree)", "degree")

    plt.figure(figsize=(12, 6));
    for trip_id, part in routes.groupby("trip_id", sort=True):
        rel = part.time_s / max(float(part.time_s.max()), 1.0)
        plt.plot(rel, part.predicted_power_w, linewidth=.8, alpha=.65, label=str(trip_id))
    plt.legend(title="trip", ncol=4); save_figure("multi_route_power", "行程相对进度", "预测电池功率 (W)", "W", (0, 1))

    plt.figure(figsize=(12, 6));
    for trip_id, part in routes.groupby("trip_id", sort=True):
        rel = part.time_s / max(float(part.time_s.max()), 1.0)
        actual_cum = part.actual_energy_wh.cumsum(); predicted_cum = part.predicted_energy_wh.cumsum()
        plt.plot(rel, actual_cum, linewidth=.8, alpha=.55, label=f"{trip_id} 实测")
        plt.plot(rel, predicted_cum, linewidth=1.0, alpha=.8, linestyle="--", label=f"{trip_id} TCN")
    plt.legend(title="trip / series", ncol=4, fontsize=7); save_figure("multi_route_energy", "行程相对进度", "累计净能耗 (Wh)", "Wh", (0, 1))

    sample = sample.copy()
    plt.figure(figsize=(11, 5.5)); plt.plot(sample.time_s, sample.actual_power_w, color="black", linewidth=.7, alpha=.65, label="实测功率"); plt.plot(sample.time_s, sample.predicted_power_w, color="tab:blue", linewidth=1.0, label="TCN预测均值"); plt.fill_between(sample.time_s, sample.power_prediction_interval_low_w, sample.power_prediction_interval_high_w, color="tab:blue", alpha=.2, label="90%逐秒边际预测区间"); plt.legend(); save_figure("power_confidence", "时间 (s)", "功率 (W)", "W")

    rate_sample = sample[sample.time_s >= 30].copy()
    plt.figure(figsize=(11, 5.5)); plt.plot(rate_sample.time_s, rate_sample.mean_energy_rate_wh_per_s * 3600, label="运行平均功率等效值"); plt.fill_between(rate_sample.time_s, rate_sample.mean_energy_rate_pi90_low_wh_per_s * 3600, rate_sample.mean_energy_rate_pi90_high_wh_per_s * 3600, alpha=.22, label="90%累计误差校准区间"); plt.legend(); save_figure("energy_confidence", "时间 (s，显示范围从30 s开始)", "运行平均功率等效值 (W)", "W")

    plt.figure(figsize=(11, 5.5)); plt.plot(sample.time_s, sample.pred_cum, label="TCN累计能耗预测"); plt.plot(sample.time_s, sample.actual_cum, color="black", alpha=.65, label="实测累计能耗"); plt.fill_between(sample.time_s, sample.cumulative_energy_pi90_low_wh, sample.cumulative_energy_pi90_high_wh, alpha=.2, label="90%行程进度校准区间"); plt.legend(); save_figure("cumulative_energy_confidence", "时间 (s)", "累计净能耗 (Wh)", "Wh")

    # 四类区间分开展示：逐秒区间的单位是单秒净能耗Wh，整段区间的单位是整条行程最终Wh。
    plt.figure(figsize=(11, 5.5));
    plt.plot(sample.time_s, sample.actual_energy_wh, color="black", linewidth=.7, alpha=.65, label="实测每秒能耗")
    plt.plot(sample.time_s, sample.predicted_energy_wh, color="tab:blue", linewidth=1.0, label="TCN离线预测")
    plt.fill_between(sample.time_s, sample.energy_pi90_low_wh, sample.energy_pi90_high_wh, color="tab:blue", alpha=.2, label="TCN逐秒90%预测区间")
    plt.legend(); save_figure("tcn_second_energy_interval", "时间 (s)", "每秒净能耗 (Wh)", "Wh")

    plt.figure(figsize=(11, 5.5));
    x = np.arange(len(trips)); center = trips.predicted_energy_wh.to_numpy(float)
    lower = center - trips.tcn_trip_energy_pi90_low_wh.to_numpy(float); upper = trips.tcn_trip_energy_pi90_high_wh.to_numpy(float) - center
    plt.errorbar(x, center, yerr=np.vstack([lower, upper]), fmt="o", color="tab:blue", capsize=3, label="TCN离线整段预测及90%区间")
    plt.plot(x, trips.actual_energy_wh, "k.-", label="真实整段能耗")
    plt.xlabel("测试行程序号"); plt.ylabel("整段最终净能耗 (Wh)"); plt.legend(); save_figure("tcn_trip_energy_interval", "测试行程序号", "整段最终净能耗 (Wh)", "Wh")

    plt.figure(figsize=(11, 5.5));
    plt.plot(sample.time_s, sample.actual_energy_wh, color="black", linewidth=.7, alpha=.65, label="实测每秒能耗")
    plt.plot(sample.time_s, sample.rls_second_energy_wh, color="tab:orange", linewidth=1.0, label="RLS在线预测")
    plt.fill_between(sample.time_s, sample.rls_second_energy_pi90_low_wh, sample.rls_second_energy_pi90_high_wh, color="tab:orange", alpha=.2, label="RLS逐秒90%预测区间")
    plt.legend(); save_figure("rls_second_energy_interval", "时间 (s)", "每秒净能耗 (Wh)", "Wh")

    representative_id = rls_trajectory.groupby("trip_id").size().sub(rls_trajectory.groupby("trip_id").size().median()).abs().idxmin()
    rls_part = rls_trajectory[rls_trajectory.trip_id == representative_id].sort_values("completed_windows")
    plt.figure(figsize=(11, 5.5));
    plt.axhline(rls_part.baseline_final_energy_wh.iloc[0], color="tab:gray", linestyle="--", label="TCN离线整段基准")
    plt.axhline(rls_part.actual_final_energy_wh.iloc[0], color="black", linestyle=":", label="真实整段能耗")
    plt.plot(rls_part.progress, rls_part.predicted_final_energy_wh, color="tab:orange", marker="o", markersize=2, label="RLS在线整段预测")
    plt.fill_between(rls_part.progress.to_numpy(float), rls_part.predicted_final_lower_wh.to_numpy(float), rls_part.predicted_final_upper_wh.to_numpy(float), color="tab:orange", alpha=.2, label="RLS整段95%预测区间")
    plt.legend(); save_figure("rls_final_energy_interval", "已观测行程比例", "整段最终净能耗 (Wh)", "Wh", (0, 1))

    width_data = rls_trajectory.assign(interval_width_wh=rls_trajectory.predicted_final_upper_wh - rls_trajectory.predicted_final_lower_wh).copy()
    width_data["progress_bin"] = np.minimum((width_data.progress * 10).astype(int), 9)
    width_summary = width_data.groupby("progress_bin", as_index=False).agg(median_width_wh=("interval_width_wh", "median"), q25_width_wh=("interval_width_wh", lambda values: values.quantile(.25)), q75_width_wh=("interval_width_wh", lambda values: values.quantile(.75)))
    width_summary["progress"] = (width_summary.progress_bin + .5) / 10
    plt.figure(figsize=(10, 5.5)); plt.plot(width_summary.progress, width_summary.median_width_wh, marker="o", label="测试反馈快照宽度中位数"); plt.fill_between(width_summary.progress, width_summary.q25_width_wh, width_summary.q75_width_wh, alpha=.2, label="反馈快照四分位范围"); plt.legend(); save_figure("rls_interval_width", "已观测行程比例（10%分箱）", "整段最终能耗区间宽度 (Wh)", "Wh", (0, 1))
    _save_rls_gifs(rls_trajectory)

    split_stats = pd.read_csv(config.SPLIT_STATS_CSV) if config.SPLIT_STATS_CSV.exists() else pd.DataFrame()
    if not split_stats.empty:
        plt.figure(figsize=(10, 5.5)); xpos = np.arange(len(split_stats)); width=.38; plt.bar(xpos-width/2, split_stats.trip_count, width, label="行程数"); plt.bar(xpos+width/2, split_stats.row_count / 1000, width, label="样本数（千）"); plt.xticks(xpos, split_stats.split); plt.legend(); save_figure("dataset_split", "数据划分", "数量（样本数按千计）", "count")
    plt.figure(figsize=(10, 5.5)); plt.hist(pred.actual_power_w, bins=100, alpha=.55, density=True, label="实测功率"); plt.hist(pred.predicted_power_w, bins=100, alpha=.55, density=True, label="预测功率"); plt.legend(); save_figure("data_distribution", "功率 (W)", "概率密度 (1/W)", "W / 1/W")

    # 展示七维特征中的原信号与因果SMA，选固定首条测试行程的前180秒而非按误差挑图。
    part = sample.iloc[:180]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, raw, sma, unit in zip(axes, config.BASE_MOTION_FEATURES, FEATURES[3:6], ["km/h", "(km/h)/s", "%"]):
        ax.plot(part.time_s, part[raw], label=f"实测/派生 {raw}", linewidth=.9)
        ax.plot(part.time_s, part[sma], label=f"因果{config.SMA_WINDOW_SECONDS}s SMA", linewidth=1.3)
        ax.set_ylabel(unit); ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=.2)
    fig.suptitle("本秒与历史运动信号：三维原值及三维SMA")
    save_figure("sma_features", "时间 (s，固定首条测试行程前180点)", "%", "各子图分别为km/h、(km/h)/s、%")

    ablation = pd.read_csv(config.FEATURE_ABLATION_CSV)
    plt.figure(figsize=(10, 5.5)); plt.bar(ablation.feature_group, ablation.selection_score, color=["tab:gray", "tab:blue", "tab:orange"]); plt.title("同容量三/四/七维消融（正式模型按要求固定七维）")
    save_figure("feature_ablation", "输入特征组", "验证能耗优先综合分数（越低越好）", "score")

    metrics = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))["prediction_intervals"]
    names = ["TCN每秒", "TCN整段", "RLS每秒", "RLS整段"]
    observed = [metrics["tcn_second_energy_coverage_percent"], metrics["tcn_trip_energy_coverage_percent"], metrics["rls_second_energy_coverage_percent"], metrics["rls_online_final_energy_empirical_coverage_percent"]]
    nominal = [90, 90, 90, 95]
    plt.figure(figsize=(10, 5.5)); xpos = np.arange(4); plt.bar(xpos - .18, nominal, .36, label="名义覆盖率"); plt.bar(xpos + .18, observed, .36, label="独立测试经验覆盖率")
    for x, value in zip(xpos, observed):
        plt.text(x + .18, value + .6, f"{value:.2f}%", ha="center", fontsize=9)
    plt.xticks(xpos, names); plt.ylim(0, 108); plt.legend(); save_figure("interval_coverage", "区间对象（四类分别统计）", "覆盖率 (%)", "%")

    errors = rls_trajectory[rls_trajectory.progress < 1].copy()
    errors["progress_bin"] = np.minimum((errors.progress * 10).astype(int), 9)
    errors["tcn_abs_wh"] = np.abs(errors.baseline_final_energy_wh - errors.actual_final_energy_wh)
    errors["rls_abs_wh"] = np.abs(errors.predicted_final_energy_wh - errors.actual_final_energy_wh)
    grouped = errors.groupby("progress_bin")[["tcn_abs_wh", "rls_abs_wh"]].median()
    plt.figure(figsize=(10, 5.5)); plt.plot((grouped.index + .5) / 10, grouped.tcn_abs_wh, "o--", label="TCN整段基准绝对误差中位数"); plt.plot((grouped.index + .5) / 10, grouped.rls_abs_wh, "o-", label="RLS终值绝对误差中位数"); plt.legend()
    save_figure("rls_progress_error", "已完成反馈窗口比例（终点除外）", "整段最终净能耗绝对误差 (Wh)", "Wh", (0, 1))

    config.FIGURE_SCALES_JSON.write_text(json.dumps(scales, ensure_ascii=False, indent=2), encoding="utf-8")
    trip_stats = trips.merge(route_summary, left_on="trip_id", right_index=True, how="left") if "trip_id" in trips else trips.copy()
    trip_stats.to_csv(config.TEST_ROUTE_STATS_CSV, index=False, encoding="utf-8")
