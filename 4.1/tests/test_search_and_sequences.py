# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: test_search_and_sequences.py
# 开发时间: 2026-11-09
# 文件名: test_search_and_sequences.py
# 功能说明: 回归验证完整四机搜索调度、向量化因果滑窗与任务接口选窗一致性
# 版本号：4.1

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import build_uav_config
from data_utils import FEATURE_COLUMNS, ensure_model_features
from main import _demo_task, build_parser
from multi_uav import run_four_uav
from task_api import planning_to_model_frame
from train import build_sequences


class SearchAndSequenceTests(unittest.TestCase):
    """功能: 防止入口再次缩减候选或优化滑窗时破坏因果和任务边界。
    参数: unittest提供测试用例。
    返回: 断言结果。
    调用位置: unittest discover。
    """

    def test_cli_dispatches_full_search_for_each_uav(self):
        args = build_parser().parse_args(["tune-tcn"])
        with patch("train.tune_tcn", return_value={}) as tune, \
                patch("multi_uav.ensure_directories"), \
                patch("terminal_logger.TerminalLogCapture"), \
                patch("multi_uav.write_four_uav_report", return_value=Path("unused.md")):
            run_four_uav("tune-tcn", args)
        self.assertEqual(tune.call_count, 4)
        for uav, call in enumerate(tune.call_args_list, 1):
            cfg = call.args[0]
            self.assertEqual(cfg.uav_id, uav)
            self.assertEqual(cfg.tcn_window_seconds, (.6,1.,2.,3.,4.,5.,8.,10.))
            self.assertEqual(cfg.sma_window_seconds, (1.,2.,5.,10.))
            self.assertEqual((cfg.tune_epochs,cfg.epochs), (20,80))

    def test_vectorized_sequences_equal_reference_across_flight_boundaries(self):
        cfg = build_uav_config(1)
        a = _demo_task(cfg).iloc[:7].copy()
        b = _demo_task(cfg).iloc[:3].copy()
        a["flight"], b["flight"] = 19, 3
        b["position_x_m"] += 1000
        frame = pd.concat([a,b], ignore_index=True).sample(frac=1, random_state=7)
        frame["time"] = frame.time_s
        frame["power_w"] = np.arange(len(frame), dtype=float)+300
        scaler = {"feature_columns":FEATURE_COLUMNS, "x_mean":[1.]*14, "x_std":[2.]*14,
                  "y_mean":300., "y_std":10., "sma_window_steps":3}
        ready = ensure_model_features(frame, 3)
        for steps in (1,3,10,50):
            expected_x, expected_y, expected_ids = [], [], []
            for _, group in ready.sort_values(["flight","time"]).groupby("flight",sort=False):
                values = (group[FEATURE_COLUMNS].to_numpy(np.float32)-1)/2
                for i in range(len(group)):
                    window = values[max(0,i-steps+1):i+1]
                    if len(window) < steps:
                        window = np.vstack([np.repeat(values[:1],steps-len(window),axis=0),window])
                    expected_x.append(window)
                    expected_y.append((group.power_w.iloc[i]-300)/10)
                    expected_ids.append(group.index[i])
            x,y,ids = build_sequences(frame,scaler,steps)
            np.testing.assert_array_equal(x,np.asarray(expected_x,np.float32))
            np.testing.assert_array_equal(y,np.asarray(expected_y,np.float32))
            np.testing.assert_array_equal(ids,expected_ids)
            self.assertTrue(x.flags.c_contiguous)

    def test_task_interface_uses_selected_sma(self):
        with tempfile.TemporaryDirectory() as directory:
            scaler = Path(directory)/"scaler.json"
            scaler.write_text(json.dumps({"sma_window_steps":5}),encoding="utf-8")
            cfg = replace(build_uav_config(2),scaler_json=scaler)
            task = _demo_task(cfg)
            result = planning_to_model_frame(task,cfg)
            expected = task.position_x_m.rolling(5,min_periods=1).mean()
            np.testing.assert_allclose(result.position_x_m_sma,expected)
            self.assertNotAlmostEqual(result.position_x_m_sma.iloc[-1],task.position_x_m.rolling(25,min_periods=1).mean().iloc[-1])


if __name__ == "__main__":
    unittest.main()
