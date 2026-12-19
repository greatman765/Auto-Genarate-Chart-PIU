import unittest
from src.foot_state import FootState, BodyOrientation
from src.foot_solver import FootSolver
from src.timing import PiecewiseTimingMap


class TestFootSolver(unittest.TestCase):
    def setUp(self):
        self.state = FootState()
        self.state.reset_initial()
        self.timing_map = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 200.0)])

    def test_single_tap_alternate(self):
        # Beat 0.0: DL (chân trái)
        ok, s1, cost1, msg1, l1, r1 = FootSolver.solve_row_assignment(
            self.state, "10000", 0.0, self.timing_map, 15
        )
        self.assertTrue(ok)
        self.assertEqual(l1, [0])

        # Beat 0.5: Center -> nên ưu tiên chân Phải vì chân trái vừa dậm
        ok, s2, cost2, msg2, l2, r2 = FootSolver.solve_row_assignment(
            s1, "00100", 0.5, self.timing_map, 15
        )
        self.assertTrue(ok)
        self.assertEqual(r2, [2])

    def test_prohibit_crossover_at_low_level(self):
        # Left foot ở DR (lane 4) trong khi Right foot ở DL (lane 0) -> Crossover ép buộc
        self.state.left_foot.occupied_lanes = {4}
        self.state.right_foot.occupied_lanes = {0}
        
        # Thử dậm nốt crossover ở level thấp S11
        ok, _, _, msg, _, _ = FootSolver.solve_row_assignment(
            self.state, "01000", 0.25, self.timing_map, 11
        )
        self.assertFalse(ok)
        self.assertIn("Crossover không cho phép", msg)

    def test_jump_requires_two_feet(self):
        # Jump DL + DR
        ok, next_s, cost, msg, l, r = FootSolver.solve_row_assignment(
            self.state, "10001", 1.0, self.timing_map, 15
        )
        self.assertTrue(ok)
        self.assertEqual(l, [0])
        self.assertEqual(r, [4])
        self.assertEqual(next_s.previous_action, "JUMP")


if __name__ == "__main__":
    unittest.main()
