"""Giai đoạn 3, vòng 2: an toàn lưới 1/16 và không mất hold khi dựng lưới.

Chạy: python tests/test_16th_grid_safety.py  (không cần pytest)
"""
import glob
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.pattern_adapter import AdaptedPattern
from src.pattern_parser import PatternParser
from src.pattern_selector import PatternSelector, is_16th_grid_compatible
from src.ssc_writer import SSCWriter
from src.foot_state import FootState
from src.timing import PiecewiseTimingMap
from src.hold_validator import HoldValidator
from src.chart_validator import ChartValidator

PATTERNS_DIR = os.path.join(ROOT_DIR, "assets", "patterns")


def _is_on_grid(step: float) -> bool:
    return step > 0 and abs(step / 0.25 - round(step / 0.25)) < 1e-9


def test_library_grid_and_capacity():
    selector = PatternSelector(PATTERNS_DIR)

    bad = []
    for pat in selector.loaded_patterns:
        step = pat.duration_beats / max(1, len(pat.rows))
        if not _is_on_grid(step) or not is_16th_grid_compatible(pat):
            bad.append((pat.name, step))
    assert not bad, "Pattern không khớp khung 16 row/measure: %s" % bad[:5]

    # Đếm số pattern bị loại bởi bộ lọc lưới (chỉ trong Extracted-*.ini,
    # bỏ qua hold hở như loader đã làm).
    raw_total = 0
    skipped_grid = 0
    for f in sorted(glob.glob(os.path.join(PATTERNS_DIR, "Extracted-*.ini"))):
        for rp in PatternParser.parse_ini_file(f):
            adapted = AdaptedPattern.from_xsanity(rp)
            raw_total += 1
            if adapted.has_holds and not adapted.is_closed_hold:
                continue
            if not is_16th_grid_compatible(adapted):
                skipped_grid += 1

    holds_closed = sum(1 for p in selector.loaded_patterns
                       if p.category == "Holds" and p.has_holds and p.is_closed_hold)
    runs = sum(1 for p in selector.loaded_patterns if p.category == "Runs")
    assert holds_closed >= 20, "Holds khép kín chỉ còn %d (cần >= 20)" % holds_closed
    assert runs >= 40, "Runs chỉ còn %d (cần >= 40)" % runs
    assert skipped_grid > 0, "Bộ lọc lưới không loại pattern nào (kiểm tra lại helper)"

    print("[grid] loaded=%d raw=%d skipped_grid=%d holds_closed=%d runs=%d" %
          (len(selector.loaded_patterns), raw_total, skipped_grid, holds_closed, runs))
    print("[grid] categories=%s" % dict(selector.category_counts))


def test_build_char_grid_merges_same_row():
    # 2 event làm tròn cùng row 576: phải giữ CẢ 2 head ở lane 0 và lane 4.
    grid = SSCWriter.build_char_grid(
        {144.0: "00002", 144.125: "20000"}, 600
    )
    row = grid[576]
    assert len(row) == 5
    assert row[0] == "2" and row[4] == "2", "Mất hold head khi gộp cùng row: %s" % row
    assert row.count("2") == 2, row

    # Tail (1/32) không được ghi đè head đã có: ưu tiên '2'.
    grid2 = SSCWriter.build_char_grid(
        {0.0: "00200", 0.125: "00300"}, 16
    )
    assert grid2[0][2] == "2", "Tail '3' đã ghi đè hold head '2': %s" % grid2[0]

    # Ngoài phạm vi thì bỏ qua, không gây IndexError.
    grid3 = SSCWriter.build_char_grid({-0.25: "10000", 4.0: "00100"}, 16)
    assert "".join(grid3[0]) == "00000"
    assert "".join(grid3[15]) == "00000"

    print("[grid] build_char_grid: merged 2 heads in one row OK; head not overwritten by tail OK")


def test_integration_8_slots_190bpm():
    selector = PatternSelector(PATTERNS_DIR)
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
    state = FootState()
    state.reset_initial()
    event_map = {}

    for slot in range(8):
        pat, state, trace = selector.solve_sub_pattern(
            current_state=state,
            start_beat=float(slot * 2),
            target_duration=2.0,
            timing_map=timing,
            target_meter=15,
            required_categories=["Runs", "Stairs"],
            energy_level=0.8,
            preferred_grid="1/16",
        )
        assert pat.rows and trace
        step = pat.duration_beats / len(pat.rows)
        for idx, row in enumerate(pat.rows):
            target_beat = slot * 2.0 + idx * step
            if not any(abs(b - target_beat) < 1e-4 for b in event_map):
                event_map[target_beat] = row

    offgrid = [b for b in event_map
               if abs(b / 0.25 - round(b / 0.25)) >= 1e-9]
    assert not offgrid, "Beat không phải bội 0.25: %s" % offgrid[:5]

    holds_ok, hold_errors = HoldValidator.validate_event_map_holds(event_map)
    assert holds_ok, hold_errors
    valid, errors, stats = ChartValidator.validate_full_chart(
        event_map, timing_map=timing, target_meter=15
    )
    assert valid, errors
    assert not hold_errors

    num_rows = (int(max(event_map) // 4.0) + 2) * 16
    grid = SSCWriter.build_char_grid(event_map, num_rows)
    assert all(len(row) == 5 for row in grid)

    for ch in ("2", "3"):
        in_map = sum(row.count(ch) for row in event_map.values())
        in_grid = sum(row.count(ch) for row in grid)
        assert in_grid == in_map, (
            "Số hold '%s' sau dựng lưới đổi từ %d thành %d" % (ch, in_map, in_grid)
        )

    print("[grid] integration: 8 slots @190 BPM S15 1/16 -> %d events, "
          "%d playable notes, hold errors=%d, chart errors=%d" %
          (len(event_map), int(stats["playable_notes"]), len(hold_errors), len(errors)))


if __name__ == "__main__":
    test_library_grid_and_capacity()
    test_build_char_grid_merges_same_row()
    test_integration_8_slots_190bpm()
    print("[TEST_16TH_GRID_SAFETY PASSED]")
