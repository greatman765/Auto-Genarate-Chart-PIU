"""Giai đoạn 4: role detection, phrase override, critique repair, strict validator, quality report.

Chạy trực tiếp: python tests/test_phase4_smoothness.py  (không cần pytest)
"""
import json
import os
import sys
import tempfile

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.ai_judge import AIChartJudge, CritiqueItem
from src.chart_validator import ChartValidator
from src.hold_validator import HoldValidator
from src.report import ReportGenerator
from src.section_planner import SectionPlanner
from src.timing import PiecewiseTimingMap
from src.foot_state import FootTraceEvent

PROFILES_PATH = os.path.join(ROOT_DIR, "assets", "config", "level_profiles.json")


def test_detect_measure_roles():
    drives = [0.1] * 4 + [0.45] * 8 + [0.2] * 4 + [0.75] * 4 + [0.3] * 4
    rms = [0.4] * len(drives)
    roles = SectionPlanner.detect_measure_roles(drives, rms, 24)
    assert len(roles) == 24, len(roles)
    assert "CLIMAX" in roles, roles
    assert "BREAKDOWN" in roles, roles
    assert roles[-1] in ("COOLDOWN", "ENDING"), roles
    # measure đầu của câu CLIMAX phải là RAMP (build 1 khuôn)
    climax_idx = roles.index("CLIMAX")
    assert climax_idx % 4 != 0, "measure đầu câu CLIMAX phải là RAMP"
    print("[roles] len=%d climax=%d breakdown=%d last=%s" %
          (len(roles), roles.count("CLIMAX"), roles.count("BREAKDOWN"), roles[-1]))


def test_section_role_override():
    with open(PROFILES_PATH, "r", encoding="utf-8") as fh:
        profiles = json.load(fh)
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
    kwargs = dict(
        measure_idx=2, total_measures=40, intro_skip_beats=0.0,
        selected_meter=15, drive=0.50, rms_val=0.40,
        timing_map=timing, mapped_cats=["Runs", "Holds"], level_profiles=profiles
    )
    base = SectionPlanner.plan_measure_pacing(**kwargs)
    forced = SectionPlanner.plan_measure_pacing(**kwargs, section_role="CLIMAX")
    assert base.role != forced.role, (base.role, forced.role)
    assert forced.role == "CLIMAX"
    assert forced.effective_meter != base.effective_meter
    print("[override] role %s/S%d -> CLIMAX/S%d" %
          (base.role, base.effective_meter, forced.effective_meter))


def test_critique_overcharged_keeps_holds():
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
    event_map = {float(i) * 0.25: "00100" for i in range(8)}
    event_map[2.0] = "20000"   # hold head
    event_map[4.0] = "30000"   # hold tail

    crit = CritiqueItem(
        start_measure=0, end_measure=0, issue_type="OVERCHARGED",
        reason="Quá tải 1/16", suggested_mode="GROOVE_8TH",
        suggested_meter=15, suggested_style="SMOOTH_SWEEP"
    )
    repaired, applied, regen = AIChartJudge.apply_critique_to_event_map(
        event_map, [crit], timing, total_measures=4
    )
    before = sum(1 for b, row in event_map.items() if b < 4.0 and row.count("1") == 1)
    after = sum(1 for b, row in repaired.items() if b < 4.0 and row.count("1") == 1)
    assert after < before, (before, after)
    assert repaired.get(2.0) == "20000" and repaired.get(4.0) == "30000"
    assert not regen, regen
    assert applied, "phải có applied log"
    holds_ok, hold_errors = HoldValidator.validate_event_map_holds(repaired)
    assert holds_ok, hold_errors
    valid, errors, _stats = ChartValidator.validate_full_chart(repaired, timing, 15)
    assert valid, errors
    print("[critique] 1/16 %d -> %d, hold ok, applied=%s" % (before, after, applied))


def test_validator_strict_double_step():
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
    # BRACKET_L {0,2} -> lane 1 cùng chân trong 0.079s = DS thật
    event_map = {0.0: "10100", 0.25: "01000"}

    def _trace(beat, row, left, right):
        return FootTraceEvent(
            beat=beat, time_sec=beat * 60.0 / 190.0, row=row,
            left_assigned=left, right_assigned=right, active_holds={},
            orientation_before="FORWARD", orientation_after="FORWARD",
            transition_cost=0.0, accumulated_load_after=0.0,
            movement_family="FORWARD_RUN", pattern_name="ds_test",
            notes_or_reasons="",
        )

    # Assignment chân thật do generator quyết định (trace) — nguồn thẩm quyền.
    trace = [_trace(0.0, "10100", [0, 2], []), _trace(0.25, "01000", [1], [])]
    ok, errors, stats = ChartValidator.validate_full_chart(
        event_map, timing, 18, strict_smoothness=False, foot_trace=trace
    )
    assert ok, errors
    assert not any("double-step" in e for e in errors), errors
    assert stats["double_steps"] >= 1, stats

    ok_strict, errors_strict, stats_strict = ChartValidator.validate_full_chart(
        event_map, timing, 18, strict_smoothness=True, foot_trace=trace
    )
    assert not ok_strict
    assert any("double-step" in e for e in errors_strict), errors_strict
    assert stats_strict["double_steps"] >= 1

    # Không có trace -> FootSolver tự solve lại có tie-break khác generator:
    # DS vẫn được đếm stats nhưng KHÔNG được tạo error (tránh false-positive QA 5202).
    ok_nolabel, err_nolabel, _ = ChartValidator.validate_full_chart(
        event_map, timing, 18, strict_smoothness=True
    )
    assert ok_nolabel, err_nolabel
    print("[strict] DS=%d strict_errors=%s no_trace_errors=%s"
          % (stats_strict["double_steps"], errors_strict[:2], err_nolabel))


def test_report_quality_metrics():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ReportGenerator.export_reports(
            output_dir=tmp_dir,
            base_title="unit",
            generation_metadata={"test": True},
            foot_trace=[],
            rejected_candidates=[],
            pattern_usage={},
            quality_metrics={"smoke": 1}
        )
        path = os.path.join(tmp_dir, "unit_quality_metrics.json")
        assert os.path.exists(path), path
        with open(path, "r", encoding="utf-8") as fh:
            assert json.load(fh) == {"smoke": 1}
    print("[report] _quality_metrics.json OK")


def test_strict_allows_dense_but_smooth_chart():
    """Run 1/8 dài + 1 khuôn 16 nốt 1/16 là chart đặc hợp lệ, không phải lỗi mượt."""
    timing = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])

    event_map = {}
    seq_8 = [0, 4, 1, 3] * 6
    for i, b in enumerate([float(i) * 0.5 for i in range(24)]):
        lane = seq_8[i]
        event_map[round(b, 4)] = "".join("1" if j == lane else "0" for j in range(5))

    seq_16 = [0, 4, 2, 3] * 4
    for i, b in enumerate([12.0 + float(i) * 0.25 for i in range(16)]):
        lane = seq_16[i]
        event_map[round(b, 4)] = "".join("1" if j == lane else "0" for j in range(5))

    ok, errors, stats = ChartValidator.validate_full_chart(
        event_map, timing, 15, strict_smoothness=True
    )
    assert ok, errors
    assert stats["longest_run_1_8"] >= 24, stats
    assert stats["density_spikes"] >= 1, stats
    assert stats["double_steps"] == 0, stats
    print("[strict-dense] run1/8=%d density=%d DS=0 strict_errors=0" %
          (stats["longest_run_1_8"], stats["density_spikes"]))


if __name__ == "__main__":
    test_detect_measure_roles()
    test_section_role_override()
    test_critique_overcharged_keeps_holds()
    test_validator_strict_double_step()
    test_report_quality_metrics()
    test_strict_allows_dense_but_smooth_chart()
    print("[TEST_PHASE4_SMOOTHNESS PASSED]")
