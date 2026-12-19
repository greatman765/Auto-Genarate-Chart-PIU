import unittest
from src.foot_state import FootState
from src.foot_solver import FootSolver
from src.chart_validator import ChartValidator
from src.timing import PiecewiseTimingMap


class TestPatternSimulation(unittest.TestCase):
    def test_transactional_rollback_on_impossible_move(self):
        state = FootState()
        state.reset_initial()
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 200.0)])
        snapshot = state.clone()

        # 1. Khóa chân Phải bằng nốt Hold ở DR (lane 4)
        ok, locked_state, _, _, _, _ = FootSolver.solve_row_assignment(
            state, "00002", 0.0, tm, 18
        )
        self.assertTrue(ok)
        self.assertIn(4, locked_state.right_foot.holding_lanes)

        # Lưu snapshot trạng thái trước khi thử nghiệm chuỗi lỗi
        pre_simulation_snapshot = locked_state.clone()

        # 2. Bắt chân Trái dậm DL rồi lập tức teleport sang UR trong 0.03s (chân Phải đã bị lock)
        tm_fast = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 250.0)])
        impossible_sequence = [
            (0.10, "10000"),  # Chân Trái ở DL
            (0.13, "00010")   # Chân Trái bị ép bay sang UR trong 0.03s (Teleport > 2.8 units)
        ]

        test_state = locked_state.clone()
        success = True
        for beat, r in impossible_sequence:
            ok_step, next_s, _, reason, _, _ = FootSolver.solve_row_assignment(
                test_state, r, beat, tm_fast, 12
            )
            if not ok_step:
                success = False
                break
            test_state = next_s

        # Bước di chuyển phải bị từ chối
        self.assertFalse(success)

        # Kiểm tra Transactional Rollback: locked_state gốc không bị thay đổi dữ liệu
        self.assertEqual(locked_state.left_foot.occupied_lanes, pre_simulation_snapshot.left_foot.occupied_lanes)
        self.assertEqual(locked_state.right_foot.holding_lanes, pre_simulation_snapshot.right_foot.holding_lanes)
        self.assertEqual(locked_state.previous_event_beat, pre_simulation_snapshot.previous_event_beat)

    def test_chart_validator_empty_chart_rejected(self):
        empty_map = {0.0: "00000", 1.0: "00000"}
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 200.0)])
        with self.assertRaises(Exception):
            ChartValidator.validate_full_chart(empty_map, timing_map=tm, target_meter=15)


if __name__ == "__main__":
    unittest.main()
