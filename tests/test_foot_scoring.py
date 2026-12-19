"""Giai đoạn 3: kiểm tra scoring chân được hiệu chỉnh bằng ma trận thật.

Chạy: python tests/test_foot_scoring.py  (PYTHONPATH=. nếu cần)
"""
import os
import sys
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

import src.foot_solver as fs
from src.foot_solver import FootSolver, transition_prob
from src.foot_state import FootState
from src.pattern_selector import PatternSelector
from src.timing import PiecewiseTimingMap


PATTERNS_DIR = os.path.join(ROOT_DIR, "assets", "patterns")


def _internal_double_steps(trace) -> int:
    """Cùng chân đổi ô trong < 0.28s (định nghĩa hiện tại của selector)."""
    count = 0
    for i in range(1, len(trace)):
        prev_ev, cur_ev = trace[i - 1], trace[i]
        if cur_ev.time_sec - prev_ev.time_sec >= 0.28:
            continue
        lp, lc = prev_ev.left_assigned, cur_ev.left_assigned
        rp, rc = prev_ev.right_assigned, cur_ev.right_assigned
        if (lp and lc and lp != lc and not rc) or (rp and rc and rp != rc and not lc):
            count += 1
    return count


class TestFootScoring(unittest.TestCase):
    def test_transition_loader_and_prob(self):
        matrix = fs._load_transition_matrix()
        self.assertIn("by_grid", matrix)
        self.assertIn("prob", matrix["by_grid"]["1/16"])
        self.assertGreater(matrix["meta"]["total_transitions"], 0)

        p = transition_prob("L", 0, "R", 2, 0.25)
        self.assertIsInstance(p, float)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)
        # 1/16: alternating là chuyển chân phổ biến nhất trong chart thật.
        self.assertGreater(p, 0.5)

        # Fallback khi thiếu file: loader trả {}, transition_prob trả 0.05.
        old_path = fs._MATRIX_PATH
        try:
            fs._MATRIX_PATH = os.path.join(ROOT_DIR, "assets", "config", "__missing__.json")
            fs._load_transition_matrix.cache_clear()
            self.assertEqual(fs._load_transition_matrix(), {})
            self.assertEqual(transition_prob("L", 0, "R", 2, 0.25), 0.05)
        finally:
            fs._MATRIX_PATH = old_path
            fs._load_transition_matrix.cache_clear()

    def test_relaxed_hard_block(self):
        # dt = 0.04s, max_dist = 2.0 (DL -> DR) -> hợp lệ.
        ok, _, msg = FootSolver.evaluate_transition_cost("L", {0}, {4}, 0.04, False, False)
        self.assertTrue(ok, msg)

        # dt = 0.04s, max_dist = 2.828 (DL -> UR, đường chéo): ngưỡng cũ 0.045/1.8
        # từng chặn nhầm; ngưỡng mới 0.035/2.0 cho phép.
        ok, _, msg = FootSolver.evaluate_transition_cost("L", {0}, {3}, 0.04, False, False)
        self.assertTrue(ok, msg)
        # Vẫn chặn cực đoan: dt = 0.02s và max_dist = 2.828.
        ok, _, msg = FootSolver.evaluate_transition_cost("L", {0}, {3}, 0.02, False, False)
        self.assertFalse(ok)
        self.assertIn("Bất khả thi", msg)

    def test_softened_double_step_still_alternates(self):
        state = FootState()
        state.reset_initial()
        state.previous_action = "L"  # L đang ở lane 0, R ở lane 4
        timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 120.0)])

        ok, _, alt_cost, reason, l_assign, r_assign = FootSolver.solve_row_assignment(
            state, "00100", 0.5, timing, 15
        )  # delta_t = 0.25s, đích lane 2
        self.assertTrue(ok, reason)
        self.assertEqual(r_assign, [2])  # Vẫn luân phiên sang chân Phải
        self.assertEqual(l_assign, [])
        self.assertLess(alt_cost, 12.0)

        # Ước tính tổng chi phí của bản same-foot (L: 0 -> 2) theo công thức mới.
        base = 6.0 + 4.0 * (0.26 - 0.25) / 0.26
        p_same = transition_prob("L", 0, "L", 2, 0.5)
        same_foot_total = FootSolver.get_distance(0, 2) * 1.2 + (base - min(3.0, 3.0 * p_same))
        self.assertLess(same_foot_total, 12.0)   # đã mềm hơn hard-code 14.0
        self.assertGreater(same_foot_total, alt_cost)  # nhưng alternating vẫn rẻ hơn

        # Reason phải nói rõ loại phạt khi penalized candidate được chọn (jack).
        ok, _, _, reason, l_assign, _ = FootSolver.solve_row_assignment(
            state, "10000", 0.5, timing, 15
        )
        self.assertTrue(ok)
        self.assertEqual(l_assign, [0])
        self.assertIn("jack_pen", reason)

    def test_selector_190bpm_real_grids(self):
        selector = PatternSelector(PATTERNS_DIR)
        timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
        sec_per_16th = timing.beat_to_time(0.25) - timing.beat_to_time(0.0)
        self.assertLess(sec_per_16th, 0.081)  # ngưỡng cũ sẽ chặn 16th ở 190 BPM

        for grid in ("1/8", "1/16"):
            state = FootState()
            state.reset_initial()
            pat, next_state, trace = selector.solve_sub_pattern(
                current_state=state,
                start_beat=0.0,
                target_duration=2.0,
                timing_map=timing,
                target_meter=15,
                required_categories=["Runs", "Stairs"],
                energy_level=0.8,
                preferred_grid=grid,
            )
            self.assertTrue(pat.rows, f"Grid {grid}: pattern rỗng")
            self.assertTrue(trace, f"Grid {grid}: trace rỗng")
            self.assertTrue(all(ev.movement_family for ev in trace))

            ds = _internal_double_steps(trace)
            self.assertEqual(ds, 0, f"Grid {grid}: {ds} internal double-step")

            run_len, alt = selector._longest_single_tap_run(trace)
            self.assertGreaterEqual(run_len, 4, f"Grid {grid}: không có run >= 4 tap")
            self.assertGreaterEqual(alt, 0.60, f"Grid {grid}: alternation={alt:.3f}")
            print(f"[scoring] {grid}: {pat.name} run={run_len} alt={alt:.3f} "
                  f"internal_ds={ds} family={trace[0].movement_family}")

            if grid == "1/16":
                dts = [trace[i].time_sec - trace[i - 1].time_sec
                       for i in range(1, len(trace))]
                real_16th = sum(1 for dt in dts if abs(dt - sec_per_16th) < 0.005)
                self.assertGreater(real_16th, 0, "Không có bước 1/16 thật ở 190 BPM")
                print(f"[scoring] 190 BPM: sec_per_16th={sec_per_16th:.4f}, "
                      f"real 16th steps={real_16th}")

        # Chạy liền 4 slot để chứng minh không còn slot bị reject oan.
        state = FootState()
        state.reset_initial()
        for slot in range(4):
            pat, state, trace = selector.solve_sub_pattern(
                current_state=state,
                start_beat=float(slot * 2),
                target_duration=2.0,
                timing_map=timing,
                target_meter=15,
                required_categories=["Runs", "Stairs"],
                energy_level=0.7,
                preferred_grid="1/16",
            )
            self.assertEqual(_internal_double_steps(trace), 0)
        print("[scoring] 4 consecutive slots @190 BPM / S15 / 1/16: OK")


if __name__ == "__main__":
    unittest.main()
