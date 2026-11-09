# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: main.py
# 开发时间: 2026-11-09
# 文件名: main.py
# 功能说明: 调度四架无人机的合并准备、独立TCN训练、在线RLS区间与结果报告
# 版本号：4.1

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from task_api import OnlineTaskSession, predict_task_before  # 在线会话和任务前预测


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="实验4.1：面向任务规划和充电决策的无人机能耗预测")
    parser.add_argument("mode", nargs="?", default="all",
                        choices=["prepare", "tune-tcn", "train", "tune-rls", "evaluate", "task-demo", "online-demo", "visualize", "report", "all"])
    parser.add_argument("--data-dir", type=Path, default=None, help="覆盖实验4.1版本数据目录。")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--tune-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--uav", choices=["all", "1", "2", "3", "4"], default="all", help="选择独立模型，默认顺序执行四架无人机。")
    return parser


def _demo_task(cfg) -> pd.DataFrame:
    dt = cfg.resample_seconds
    times = np.arange(0.0, 40.0, dt)
    progress = times / 40.0
    planned = np.where((times >= 4.0) & (times <= 36.0), 2, np.where((times >= 2.0) & (times <= 38.0), 1, 0)).astype(int)
    up = np.where(times < 4.0, 0.0, np.where(times <= 8.0, (times - 4.0) * 5.0, 20.0))
    up = np.where(times > 32.0, np.maximum((36.0 - times) * 5.0, 0.0), up)
    task = pd.DataFrame({
        "task_id": "demo_new_route_001",
        "time_s": times,
        "task_duration_s": 40.0,
        "position_x_m": 120.0 * progress,
        "position_y_m": 25.0 * np.sin(np.pi * progress),
        "position_z_m": up,
        "wind_speed": 3.0 + 0.2 * np.sin(times / 10.0),
        "wind_angle": 0.5 + 0.05 * np.cos(times / 10.0),
        "payload_g": 220.0,
        "uav_type": cfg.uav_id if cfg.uav_id is not None else 0,
        "planned": planned,
    })
    return task


def task_demo(cfg) -> dict:
    task = _demo_task(cfg)
    task.to_csv(cfg.task_input_csv, index=False, encoding="utf-8")
    output, summary = predict_task_before(task, cfg, available_energy_wh=80.0, return_energy_wh=8.0)
    output.to_csv(cfg.task_output_csv, index=False, encoding="utf-8")
    cfg.task_output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def online_demo(cfg) -> dict:
    task = pd.read_csv(cfg.task_input_csv) if cfg.task_input_csv.exists() else _demo_task(cfg)
    session = OnlineTaskSession(task, cfg)
    steps = max(1, int(round(cfg.rls_window_seconds / cfg.resample_seconds)))
    baseline_window = float(session.base.iloc[:steps]["predicted_energy_wh"].sum())
    remaining, summary = session.update(0, baseline_window * 1.05, available_energy_wh=80.0, return_energy_upper_wh=8.0)
    remaining.to_csv(cfg.online_output_csv, index=False, encoding="utf-8")
    cfg.online_output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """功能: 将命令行模式分派至四机独立流水线。
    参数: 命令行选项。
    返回: None，打印结果与报告路径。
    调用位置: 直接运行脚本。
    """
    from multi_uav import run_four_uav
    args = build_parser().parse_args()
    result = run_four_uav(args.mode, args)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
