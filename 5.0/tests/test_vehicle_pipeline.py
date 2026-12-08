# _*_coding:UTF-8_*_
# 开发者: NBT
# 文件名: test_vehicle_pipeline.py
# 开发时间: 2026-10-19
# 文件名: test_vehicle_pipeline.py
# 功能说明: 检查5.0七维因果SMA、本秒功率估计和RLS反馈契约
# 版本号：5.0

import unittest

import numpy as np
import pandas as pd
import torch

from vehicle_pipeline import ARCHITECTURE_VERSION, CausalConv1d, FEATURES, TCN, _rls_final_trajectory, _rls_online_second_predictions, _rls_predict, _split_conformal_quantile, _validate_window_coverage, _windows
from task_api import _normalise_task, _power_interval_half_width, validate_scheduled_task
from motion_features import add_motion_features


class VehiclePipelineContractTests(unittest.TestCase):
    """检查5.0模型输入与在线校正的关键数据契约。"""

    def test_windows_cover_each_trip_and_estimate_current_power(self):
        frame = pd.DataFrame({
            "trip_id": ["a"] * 5 + ["b"] * 4,
            "power_w": np.arange(9, dtype=float),
        })
        for feature in FEATURES:
            frame[feature] = np.arange(9, dtype=float)
        x, y, trips, actual = _windows(frame, np.zeros(len(FEATURES)), np.ones(len(FEATURES)), 0.0, 1.0, 2)
        _validate_window_coverage(frame, 2, len(x))
        self.assertEqual(len(x), 9)
        self.assertEqual(set(trips), {"a", "b"})
        np.testing.assert_array_equal(actual, np.arange(9))
        np.testing.assert_array_equal(y, actual)
        np.testing.assert_array_equal(x[0, 0], np.zeros(len(FEATURES)))
        np.testing.assert_array_equal(x[0, 1], np.zeros(len(FEATURES)))
        np.testing.assert_array_equal(x[1, 0], np.zeros(len(FEATURES)))
        np.testing.assert_array_equal(x[1, -1], np.ones(len(FEATURES)))
        np.testing.assert_array_equal(x[5, 0], np.zeros(len(FEATURES)))
        np.testing.assert_array_equal(x[5, -1], np.full(len(FEATURES), 5))

    def test_rls_first_window_is_predicted_before_observation_update(self):
        result = _rls_predict(np.array([10.0, 20.0]), np.array([8.0, 16.0]), 1, 0.9, 1.0)
        np.testing.assert_allclose(result, [8.0, 19.91502298], rtol=1e-6)

    def test_rls_final_energy_trajectory_adds_observed_and_remaining_forecast(self):
        rows = _rls_final_trajectory("trip", np.array([10.0, 20.0, 30.0]), np.array([8.0, 16.0, 24.0]), 1, 0.96, 1.0, 4.0)
        self.assertEqual(rows[0]["observed_energy_wh"], 10.0)
        self.assertEqual(rows[0]["remaining_windows"], 2)
        self.assertAlmostEqual(rows[0]["predicted_final_energy_wh"], rows[0]["observed_energy_wh"] + rows[0]["predicted_remaining_energy_wh"])
        self.assertGreaterEqual(rows[0]["parameter_variance_wh2"], 0.0)
        self.assertGreater(rows[0]["remaining_residual_variance_wh2"], 0.0)
        self.assertEqual(rows[-1]["remaining_windows"], 0)

    def test_rls_second_predictions_conserve_window_energy(self):
        frame = pd.DataFrame({"trip_id": ["a"] * 6, "actual_energy_wh": [10, 20, 30, 40, 50, 60], "predicted_energy_wh": [8, 16, 24, 32, 40, 48]})
        result = _rls_online_second_predictions(frame, 3, 0.9, 1.0)
        expected_windows = _rls_predict(np.array([60.0, 150.0]), np.array([48.0, 120.0]), 1, 0.9, 1.0)
        np.testing.assert_allclose(result[:3].sum(), 48.0)
        np.testing.assert_allclose(result[3:].sum(), expected_windows[1])

    def test_rls_second_predictions_do_not_see_future_feedback(self):
        base = pd.DataFrame({"trip_id": ["a"] * 6, "actual_energy_wh": [10, 20, 30, 40, 50, 60], "predicted_energy_wh": [8, 16, 24, 32, 40, 48]})
        changed = base.copy(); changed.loc[3:, "actual_energy_wh"] += 1000
        first = _rls_online_second_predictions(base, 3, 0.9, 1.0)
        second = _rls_online_second_predictions(changed, 3, 0.9, 1.0)
        np.testing.assert_array_equal(first[:3], second[:3])

    def test_split_conformal_uses_finite_sample_rank(self):
        self.assertEqual(_split_conformal_quantile(list(range(1, 21)), 0.95), 20.0)
        self.assertTrue(np.isinf(_split_conformal_quantile(list(range(1, 10)), 0.95)))

    def test_power_interval_uses_prediction_magnitude_calibration_bins(self):
        calibration = {
            "quantile_w": 100.0,
            "power_bins_abs_prediction_w": [1000.0, 5000.0],
            "conditional_intervals": [
                {"half_width_w": 10.0},
                {"half_width_w": 20.0},
                {"half_width_w": 30.0},
            ],
        }
        widths = _power_interval_half_width(np.array([0.0, -2000.0, 8000.0]), calibration)
        np.testing.assert_array_equal(widths, [10.0, 20.0, 30.0])

    def test_tcn_uses_earlier_history_with_causal_receptive_field(self):
        model = TCN(feature_count=1, channels=2, kernel_size=3, dropout=0.0).eval()
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, torch.nn.Conv1d):
                    layer.weight.fill_(0.1)
                    layer.bias.fill_(0.1)
        x = torch.ones((1, 40, 1), requires_grad=True)
        output = model(x)
        output.sum().backward()
        self.assertGreater(float(x.grad[0, -29, 0].abs()), 0.0)
        self.assertEqual(float(x.grad[0, -30, 0].abs()), 0.0)
        self.assertEqual(ARCHITECTURE_VERSION, "causal_dilated_residual_sma7_v4")

    def test_scheduler_contract_accepts_shuffled_rows_and_numeric_strings(self):
        frame = pd.DataFrame({"task_id": ["t1", "t1"], "payload_kg": ["10", "10"]})
        frame["time_s"] = [1, 0]
        frame["task_duration_s"] = [2, 2]
        frame["planned_speed_kmh"] = [20, 10]
        frame["planned_acceleration_kmhps"] = [10, 0]
        frame["planned_grade_percent"] = [2, 2]
        validate_scheduled_task(frame)

    def test_five_plan_fields_map_to_exact_seven_causal_features(self):
        frame = pd.DataFrame({"task_id": ["t1", "t1"], "time_s": [0, 1], "task_duration_s": [2, 2], "planned_speed_kmh": [0, 10], "planned_acceleration_kmhps": [0, 10], "planned_grade_percent": [0, 2]})
        validate_scheduled_task(frame)
        normalised = _normalise_task(frame)
        self.assertEqual(len(FEATURES), 7)
        np.testing.assert_allclose(normalised[FEATURES].iloc[1], [10, 10, 2, 5, 5, 1, 0])

    def test_scheduler_contract_rejects_observed_power(self):
        frame = pd.DataFrame({"task_id": ["t1"], "payload_kg": [0]})
        for feature in FEATURES:
            frame[feature] = [0]
        frame["task_duration_s"] = 1
        frame["power_w"] = 100
        with self.assertRaisesRegex(ValueError, "禁止包含实测状态或监督标签"):
            validate_scheduled_task(frame)

    def test_scheduler_contract_rejects_truncated_task_horizon(self):
        frame = pd.DataFrame({"task_id": ["t1", "t1"], "payload_kg": [0, 0], "time_s": [0, 1], "task_duration_s": [3, 3]})
        for feature in ("planned_speed_kmh", "planned_acceleration_kmhps", "planned_grade_percent"):
            frame[feature] = [0, 0]
        with self.assertRaisesRegex(ValueError, "完整计划轨迹"):
            validate_scheduled_task(frame)

    def test_sma_uses_only_current_and_past_samples(self):
        frame = pd.DataFrame({"speed_kmh": [0., 10., 20., 30., 40., 50.], "grade_percent": [0., 1., 2., 3., 4., 5.]})
        original = add_motion_features(frame)
        prefix = add_motion_features(frame.iloc[:3])
        np.testing.assert_array_equal(original[FEATURES].iloc[:3], prefix[FEATURES])
        changed = frame.copy(); changed.loc[3:, "speed_kmh"] = 999
        np.testing.assert_array_equal(original[FEATURES].iloc[:3], add_motion_features(changed)[FEATURES].iloc[:3])
        self.assertAlmostEqual(original.speed_sma_kmh.iloc[-1], 30.)

    def test_sma_resets_at_trip_boundary_and_requires_grade(self):
        with self.assertRaisesRegex(ValueError, "禁止跨trip"):
            add_motion_features(pd.DataFrame({"trip_id": ["a", "b"], "speed_kmh": [100., 0.], "grade_percent": [0., 0.]}))
        fresh = add_motion_features(pd.DataFrame({"trip_id": ["b"], "speed_kmh": [0.], "grade_percent": [0.]}))
        self.assertEqual(fresh.speed_sma_kmh.iloc[0], 0.)
        with self.assertRaisesRegex(ValueError, "缺少坡度或海拔"):
            add_motion_features(pd.DataFrame({"speed_kmh": [10.]}))


if __name__ == "__main__":
    unittest.main()
