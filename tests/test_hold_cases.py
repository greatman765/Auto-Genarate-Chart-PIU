import unittest
from src.hold_validator import HoldValidator
from src.foot_state import FootState
from src.foot_solver import FootSolver
from src.timing import PiecewiseTimingMap


class TestHoldCases(unittest.TestCase):
    def test_closed_hold_valid(self):
        event_map = {
            0.0: "20000",  # DL head
            1.0: "00100",  # C tap
            2.0: "30000"   # DL tail
        }
        ok, errors = HoldValidator.validate_event_map_holds(event_map)
        self.assertTrue(ok)
        self.assertEqual(len(errors), 0)

    def test_orphan_hold_tail_rejected(self):
        event_map = {
            0.0: "10000",
            1.0: "30000"   # Không có head trước đó
        }
        ok, errors = HoldValidator.validate_event_map_holds(event_map)
        self.assertFalse(ok)
        self.assertTrue(any("Orphan hold tail" in e for e in errors))

    def test_foot_locked_during_hold(self):
        state = FootState()
        state.reset_initial()
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 200.0)])

        # Beat 0: Bắt đầu Hold DL chân trái
        ok, s1, _, _, _, _ = FootSolver.solve_row_assignment(
            state, "20000", 0.0, tm, 18
        )
        self.assertTrue(ok)
        self.assertIn(0, s1.left_foot.holding_lanes)

        # Beat 0.25: Ép chân trái rời lane sang UL (10000) khi chân phải đang bận
        # Khoá chân phải
        s1.right_foot.holding_lanes.add(4)
        ok, _, _, msg, _, _ = FootSolver.solve_row_assignment(
            s1, "01000", 0.25, tm, 18
        )
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
