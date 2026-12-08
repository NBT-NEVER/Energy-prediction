# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: motion_features.py
# 开发时间: 2026-11-04
# 文件名: motion_features.py
# 功能说明: 统一生成实测运动信号与单行程因果SMA七维特征
# 版本号：5.0

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def add_motion_features(frame: pd.DataFrame) -> pd.DataFrame:
    """功能: 为单条按时间排列的行程生成三维原信号、三维因果SMA和停车标志。
    参数: frame须包含speed_kmh，可提供acceleration_kmhps及grade_percent或elevation_m。
    返回: 包含七维特征的新表；SMA不足五秒时只平均已有历史。
    调用位置: vehicle_pipeline._read_trip、task_api._normalise_task及特征因果测试。
    """
    result = frame.copy()
    if "trip_id" in result and result.trip_id.nunique() > 1:
        raise ValueError("特征计算必须逐行程调用，禁止跨trip滚动")
    speed = pd.to_numeric(result.speed_kmh, errors="raise")
    if not np.isfinite(speed).all() or (speed < 0).any():
        raise ValueError("速度须为非负有限数值")
    result["speed_kmh"] = speed
    if "acceleration_kmhps" not in result:
        result["acceleration_kmhps"] = speed.diff().fillna(0.0) / config.SAMPLE_SECONDS
    if "grade_percent" not in result:
        if "elevation_m" not in result:
            raise ValueError("缺少坡度或海拔，不能隐式假定平路")
        distance = speed / 3.6 * config.SAMPLE_SECONDS
        elevation_delta = result.elevation_m.diff().fillna(0.0)
        result["grade_percent"] = (100 * elevation_delta / distance.where(distance > .5)).fillna(0.0).clip(-30, 30)
    count = max(1, int(round(config.SMA_WINDOW_SECONDS / config.SAMPLE_SECONDS)))
    for source, target in zip(config.BASE_MOTION_FEATURES, config.MODEL_FEATURES[3:6]):
        result[source] = pd.to_numeric(result[source], errors="raise")
        if not np.isfinite(result[source]).all():
            raise ValueError(f"{source}存在非有限值")
        result[target] = result[source].rolling(count, min_periods=1, center=False).mean()
    result["stop_flag"] = (speed < config.STOP_SPEED_KMH).astype(float)
    return result
