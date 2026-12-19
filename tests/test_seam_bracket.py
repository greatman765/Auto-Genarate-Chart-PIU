"""Giai đoạn 3, vòng 3: seam sau BRACKET_* phải jack-aware, jitter phải có seed.

Chạy trực tiếp: python tests/test_seam_bracket.py  (không cần pytest)
"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.foot_state import FootState
from src.pattern_selector import (
    PatternSelector,
    _action_feet,
    _action_foot,
    _prev_lanes_for,
)
from src.timing import PiecewiseTimingMap

PATTERNS_DIR = os.path.join(ROOT_DIR, "assets", "patterns")


def test_helpers():
    """Action của FootSolver phải ánh xạ đúng chân và đúng toàn bộ ô."""
    assert _action_feet(None) == set()
    assert _action_feet("L") == {"L"}
    assert _action_feet("BRACKET_L") == {"L"}
    assert _action_feet("BRACKET_R") == {"R"}
    assert _action_feet("JUMP") == {"L", "R"}
    assert _action_feet("JUMP_3PANEL") == {"L", "R"}
    assert _action_feet("B") == {"L", "R"}

    assert _action_foot("BRACKET_L") == "L"
    assert _action_foot("BRACKET_R") == "R"
    assert _action_foot("JUMP") == "B"
    assert _action_foot("JUMP_3PANEL") == "B"
    assert _action_foot(None) is None

    state = FootState()
    state.reset_initial()
    state.left_foot.occupied_lanes = {0, 2}
    state.left_foot.primary_lane = 0
    assert _prev_lanes_for(state, "BRACKET_L") == {0, 2}, \
        "Bracket trái phải trả cả {0,2}, không chỉ primary_lane"
    print("[helpers] action feet/foot + prev_lanes OK")


def test_seam_after_bracket_left():
    """BRACKET_L ở {0,2} -> spline đầu lane 1 trong dt<0.28 là DS thật: phải bị loại."""
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
    prev_beat = 353.5
    prev_time = timing.beat_to_time(prev_beat)
    assert abs(timing.beat_to_time(354.0) - prev_time - 0.1578947) < 0.001

    checked = 0
    for seed in range(10):
        selector = PatternSelector(PATTERNS_DIR, seed=seed)
        state = FootState()
        state.reset_initial()
        state.previous_action = "BRACKET_L"
        state.left_foot.occupied_lanes = {0, 2}
        state.left_foot.primary_lane = 2
        state.previous_event_time = prev_time

        pat, _next_state, trace = selector.solve_sub_pattern(
            current_state=state,
            start_beat=354.0,
            target_duration=2.0,
            timing_map=timing,
            target_meter=15,
            required_categories=["Twists", "Runs", "Jumps"],
            preferred_grid="1/8",
        )
        assert trace, "seed %d: trace rỗng" % seed

        first_ev = next(
            (ev for ev in trace if any(ch in ("1", "2") for ch in ev.row)),
            trace[0],
        )
        dt = first_ev.time_sec - prev_time
        left, right = first_ev.left_assigned, first_ev.right_assigned
        if dt < 0.28 and left and not right:
            new_lanes = set(left) - {0, 2}
            assert not new_lanes, (
                "seed %d: seam DS L -> new lanes %s (dt=%.4fs, pattern=%s, row=%s)"
                % (seed, sorted(new_lanes), dt, pat.name, first_ev.row)
            )
            checked += 1
    print("[seam] BRACKET_L {0,2} @353.5 -> 10 seed: 0 seam DS (L-side cases=%d)" % checked)


def test_seeded_jitter_reproducible():
    """Hai selector cùng seed=7 phải cho cùng chuỗi 6 lựa chọn."""
    def choices():
        selector = PatternSelector(PATTERNS_DIR, seed=7)
        timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
        state = FootState()
        state.reset_initial()
        names = []
        for i in range(6):
            pat, state, _trace = selector.solve_sub_pattern(
                current_state=state,
                start_beat=float(i * 2),
                target_duration=2.0,
                timing_map=timing,
                target_meter=15,
                required_categories=["Twists", "Runs", "Jumps", "Brackets", "Drills"],
                energy_level=0.8,
                preferred_grid="1/8",
            )
            names.append(pat.name)
        return names

    first, second = choices(), choices()
    assert first == second, "Jitter not reproducible: %s != %s" % (first, second)
    print("[seed] selector(seed=7) same 6 choices twice: %s" % first)


if __name__ == "__main__":
    test_helpers()
    test_seam_after_bracket_left()
    test_seeded_jitter_reproducible()
    print("[TEST_SEAM_BRACKET PASSED]")
