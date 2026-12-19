import unittest
from src.timing import PiecewiseTimingMap
from src.foot_state import FootState
from src.foot_solver import FootSolver
from src.pattern_adapter import AdaptedPattern
from src.chart_validator import ChartValidator


class TestVerticalSlice(unittest.TestCase):
    def setUp(self):
        # 0.0 -> 4.0 beat: 120 BPM (0.5s/beat)
        # từ beat 4.0 trở đi: 240 BPM (0.25s/beat)
        self.timing_map = PiecewiseTimingMap(
            offset=0.0,
            bpms=[(0.0, 120.0), (4.0, 240.0)]
        )

    def test_real_time_delta_with_bpm_change(self):
        t0 = self.timing_map.beat_to_time(0.0)
        t1 = self.timing_map.beat_to_time(1.0)
        self.assertAlmostEqual(t1 - t0, 0.5, places=4)

        t4 = self.timing_map.beat_to_time(4.0)
        t5 = self.timing_map.beat_to_time(5.0)
        self.assertAlmostEqual(t5 - t4, 0.25, places=4)

        # 1. Đoạn 120 BPM: Dậm nốt 1 tại beat 0.0, nốt 2 tại beat 0.2 (delta_t = 0.10s)
        state_slow = FootState()
        state_slow.reset_initial(t0)
        ok0, s_slow_0, _, _, _, _ = FootSolver.solve_row_assignment(
            state_slow, "10000", 0.0, self.timing_map, 19
        )
        self.assertTrue(ok0)

        # Beat 0.2 tại 120 BPM: delta_t = 0.2 * 0.5 = 0.10s
        ok1, _, cost_slow, _, _, _ = FootSolver.solve_row_assignment(
            s_slow_0, "00100", 0.2, self.timing_map, 19
        )
        self.assertTrue(ok1)

        # 2. Đoạn 240 BPM: Dậm nốt 1 tại beat 4.0, nốt 2 cũng cách 0.2 beat
        # Beat 4.2 tại 240 BPM: delta_t = 0.2 * 0.25 = 0.05s (nhanh gấp đôi!)
        state_fast = FootState()
        state_fast.reset_initial(t4)
        ok4, s_fast_0, _, _, _, _ = FootSolver.solve_row_assignment(
            state_fast, "10000", 4.0, self.timing_map, 19
        )
        self.assertTrue(ok4)

        ok2, _, cost_fast, _, _, _ = FootSolver.solve_row_assignment(
            s_fast_0, "00100", 4.2, self.timing_map, 19
        )
        self.assertTrue(ok2)

        # Cùng khoảng cách beat (0.2 beat) nhưng 240 BPM có delta_t ngắn hơn -> cost phải cao hơn
        self.assertGreater(cost_fast, cost_slow)

    def test_accumulated_load_and_recovery(self):
        state = FootState()
        state.reset_initial(0.0)

        # Dậm liên tiếp 4 nốt tại 240 BPM để tích lũy tải
        cur_s = state
        for i in range(4):
            b = 4.0 + (i * 0.25)
            row = "00100" if i % 2 == 0 else "10000"
            ok, next_s, _, _, _, _ = FootSolver.solve_row_assignment(
                cur_s, row, b, self.timing_map, 19
            )
            self.assertTrue(ok)
            cur_s = next_s

        load_after_burst = cur_s.load_tracker.accumulated_load
        self.assertGreater(load_after_burst, 0.0)

        # Sau một khoảng nghỉ 4.0 giây: kiểm tra cơ chế decay của LoadTracker
        test_tracker = cur_s.load_tracker.clone()
        time_after_rest = cur_s.previous_event_time + 4.0
        test_tracker.update(time_after_rest, added_cost=0.0, delta_beats=16.0)

        # Tải tích lũy phải được xả giảm rõ rệt sau 4 giây nghỉ
        self.assertLess(test_tracker.accumulated_load, load_after_burst)

    def test_exact_and_mirror_fingerprints(self):
        rows_a = ["10000", "00100", "00010"]  # DL -> C -> UR
        fp_a, m_fp_a = AdaptedPattern.compute_fingerprints(rows_a)

        rows_mirror = ["00001", "00100", "01000"]  # DR -> C -> UL
        fp_m, _ = AdaptedPattern.compute_fingerprints(rows_mirror)

        self.assertEqual(m_fp_a, fp_m)

    def test_transactional_rollback_preserves_state(self):
        state = FootState()
        state.reset_initial(0.0)
        snapshot = state.clone()

        ok, _, _, _, _, _ = FootSolver.solve_row_assignment(
            state, "10000", 0.0, self.timing_map, 19
        )
        self.assertEqual(snapshot.left_foot.occupied_lanes, state.left_foot.occupied_lanes)
        self.assertEqual(snapshot.load_tracker.accumulated_load, state.load_tracker.accumulated_load)

    def test_chart_validator_rejects_empty_chart(self):
        empty_map = {}
        with self.assertRaises(Exception):
            ChartValidator.validate_full_chart(empty_map, self.timing_map, 19)

    def test_micro_ml_step_placer_loads_and_scores(self):
        import numpy as np
        import torch
        from src.ml_step_placer import MLStepPlacer, build_conditioned_tensor
        placer = MLStepPlacer()
        self.assertTrue(placer.is_ready)
        ac = np.zeros((32, 11), dtype=np.float32)
        sp16 = np.full(32, 0.075, dtype=np.float32)
        x_np = build_conditioned_tensor(ac, sp16, target_meter=19)
        self.assertEqual(x_np.shape, (32, 19))
        with torch.no_grad():
            out = torch.sigmoid(placer.model(torch.from_numpy(x_np).unsqueeze(0))).squeeze(0).numpy()
        self.assertEqual(out.shape, (32, 3))
        self.assertTrue(np.all((out >= 0.0) & (out <= 1.0)))


if __name__ == "__main__":
    unittest.main()