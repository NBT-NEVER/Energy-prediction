# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: test_online_intervals.py
# 开发时间: 2026-11-09
# 文件名: test_online_intervals.py
# 功能说明: 验证四机模型隔离、未来观测不泄漏和偏差驱动的整任务能耗区间
# 版本号：4.1

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import build_uav_config
from data_utils import FEATURE_COLUMNS
from model import DynamicEnergyRLS
from multi_uav import simulate_uav
from task_api import OnlineTaskSession, validate_task_input
from main import _demo_task
from train import fit_scaler, build_sequences


class DynamicIntervalTests(unittest.TestCase):
    """功能: 验证不确定性传播及真实反馈的因果边界。
    参数: unittest提供测试用例。
    返回: 断言结果。
    调用位置: unittest discover。
    """

    def test_shock_widens_same_horizon_and_stable_residuals_contract(self):
        model = DynamicEnergyRLS(.96, .5, initial_residual_std_wh=.001)
        before = model.interval_components(10, horizon_windows=100)
        model.update_window(.1, .3)
        shock = model.interval_components(10, horizon_windows=100)
        self.assertGreater(shock["radius_wh"], before["radius_wh"] * 2)
        self.assertGreater(shock["drift_variance_wh2"], 0)
        for _ in range(100):
            model.update_window(.1, model.predict_energy(.1))
        after = model.interval_components(10, horizon_windows=100)
        self.assertLess(after["radius_wh"], shock["radius_wh"])

    def test_correlation_increases_long_horizon_risk_and_completion_collapses(self):
        model = DynamicEnergyRLS(.96, .5, initial_residual_std_wh=.02)
        independent = model.interval_components(10, horizon_windows=100)
        model.residual_lag_cov = model.residual_var * .5
        correlated = model.interval_components(10, horizon_windows=100)
        self.assertGreater(correlated["radius_wh"], independent["radius_wh"])
        self.assertEqual(model.interval(0, horizon_windows=0), (0, 0))
        with self.assertRaises(ValueError):
            model.interval(10, confidence=1.0)

    def test_future_actual_values_do_not_change_earlier_predictions(self):
        cfg = build_uav_config(1)
        n = 32
        frame = pd.DataFrame({"flight": 1, "route": "test", "time_s": np.arange(n)*.2,
                              "power_w": 400., "energy_interval_wh": 400.*.2/3600})
        baseline = np.full(n, 360.)
        first = simulate_uav(frame, baseline, cfg, .96, .5, .01)
        changed = frame.copy()
        changed.loc[20:, "power_w"] *= 4
        changed.loc[20:, "energy_interval_wh"] *= 4
        second = simulate_uav(changed, baseline, cfg, .96, .5, .01)
        columns = ["predicted_final_energy_wh", "predicted_final_lower_wh", "predicted_final_upper_wh",
                   "residual_mean_wh", "parameter_variance_wh2"]
        pd.testing.assert_frame_equal(first["trace"].loc[:4, columns], second["trace"].loc[:4, columns])
        pd.testing.assert_frame_equal(first["samples"].iloc[:20], second["samples"].iloc[:20])
        self.assertEqual(first["flights"].updates.iloc[0], 6)
        final = first["trace"].iloc[-1]
        self.assertEqual(final.stage, "tail")
        self.assertAlmostEqual(final.predicted_final_lower_wh, frame.energy_interval_wh.sum())
        self.assertAlmostEqual(final.predicted_final_upper_wh, frame.energy_interval_wh.sum())

    def test_api_matches_replay_and_rejects_duplicate_feedback(self):
        cfg = build_uav_config(2)
        task = _demo_task(cfg).iloc[:32].copy()
        task["task_duration_s"] = 6.4
        base = task.copy()
        base["dt_seconds"] = .2
        base["predicted_base_energy_wh"] = .02
        base["predicted_energy_wh"] = .02
        base["auxiliary_energy_wh"] = 0.
        # 固定基线，测试在线API的能量合成及区间，而不依赖训练误差。
        with patch("task_api.predict_task_before", return_value=(base, {})), patch(
                "task_api._selected_rls_configuration", return_value=(.96, .5, 1., 1., .01)):
            session = OnlineTaskSession(task, cfg)
            for k in range(6):
                remaining, summary = session.update(k, .11)
                self.assertAlmostEqual(summary["predicted_final_lower_wh"],
                    summary["executed_energy_wh"] + summary["remaining_energy_lower_wh"])
                if not remaining.empty:
                    self.assertAlmostEqual(remaining.cumulative_energy_upper_wh.iloc[-1], summary["predicted_final_upper_wh"])
            with self.assertRaises(ValueError):
                session.update(5, .11)
            count = session.rls.update_count
            final = session.finish_tail(.03)
            self.assertEqual(session.rls.update_count, count)
            self.assertAlmostEqual(final["predicted_final_lower_wh"], .69)
            self.assertEqual(final["predicted_final_lower_wh"], final["predicted_final_upper_wh"])
            with self.assertRaises(ValueError):
                session.finish_tail(.01)

    def test_routing_code_is_not_in_network_tensor(self):
        cfg = build_uav_config(2)
        task = _demo_task(cfg)
        validate_task_input(task, cfg)
        task.loc[0, "uav_type"] = 3
        with self.assertRaisesRegex(ValueError, "机型"):
            validate_task_input(task, cfg)
        self.assertNotIn("uav_type", FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 14)
        for uav in (1, 2, 3, 4):
            cfg = build_uav_config(uav)
            self.assertIn(f"uav{uav}", str(cfg.final_model_file))
            self.assertEqual(cfg.train_csv, build_uav_config(1).train_csv)


if __name__ == "__main__":
    unittest.main()
