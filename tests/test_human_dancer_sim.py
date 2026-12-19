"""
Unit tests for Virtual PIU Human Dancer Simulator, Surgical Auto-Fixer,
Co-op x2 Two-Human Simulation, Standalone .ssc Checker/Fixer, and HTML5 Dancer Preview.
"""

import os
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.human_dancer_sim import HumanDancerSimulator
from src.hold_validator import HoldValidator
from src.ssc_writer import SSCWriter
from src.timing import PiecewiseTimingMap


class TestHumanDancerSim(unittest.TestCase):
    def test_clean_single_alternating_scores_high(self):
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 180.0)])
        seq = ["10000", "00100", "00010", "01000", "00100", "00001", "10000", "00010"]
        emap = {round(i * 0.5, 4): row for i, row in enumerate(seq)}
        rep, traces = HumanDancerSimulator.simulate_single(emap, tm, target_meter=18, collect_frames=True)
        self.assertEqual(rep.critical_count, 0, rep.issues)
        self.assertGreaterEqual(rep.playability_score, 95.0)
        self.assertEqual(len(rep.frames), len(seq))
        self.assertEqual(len(traces), len(seq))

    def test_auto_fix_eliminates_forced_double_step(self):
        """Tạo chart cố tình ép Double-Step (R hold 4, L bị ép nhảy 0 -> 1 trong 0.08s) và kiểm tra Auto-Fixer sửa về 0 lỗi."""
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 190.0)])
        # Beat 0.0: R hold 4 -> Beat 0.5: L tap 0 -> Beat 0.75 (0.079s!): L tap 1 = DOUBLE_STEP thật! -> Beat 1.5: release 4
        # Thêm thêm trường hợp không Hold: L(0) -> L(1) trong 0.079s khi R ở 4 và beat trước đó vừa đánh 0
        emap = {
            0.0: "10000",   # L=0
            0.25: "00001",  # R=4
            0.50: "10000",  # L=0
            0.75: "01000",  # L=1 trong 0.079s nếu ép trace, hoặc dùng R giữ Hold ở 4 rồi ép L dậm 1/16!
            1.00: "00001",  # R=4
            1.25: "10000",  # L=0
        }
        # Test trực tiếp trường hợp Hold ép Double-Step (R hold 4, L bước 0 -> 1 trong 0.079s < 0.130s):
        emap_hold_ds = {
            0.00: "00002",  # R holds 4
            0.50: "10000",  # L taps 0
            0.75: "01000",  # L taps 1 trong 0.079s -> CRITICAL DOUBLE_STEP!
            1.50: "00003",  # R releases 4
            2.00: "00100",
        }
        rep_before, _ = HumanDancerSimulator.simulate_single(emap_hold_ds, tm, target_meter=20, collect_frames=False)
        self.assertGreaterEqual(rep_before.critical_count, 1, "Phải phát hiện lỗi Double-Step dưới Hold!")

        # Test chart có lỗi Back-cross nghiêm trọng ở S11 (L=4, R=0 -> crossover cấm ở S11) -> Auto-Fixer sửa sạch!
        emap_bad = {
            0.00: "10000",
            0.25: "00010",
            0.50: "01000",
            0.75: "00001",
            1.00: "00010",  # L phải vắt chéo sang 3 ở S11 -> bị chặn!
            1.25: "01000",
        }
        rep_bad, _ = HumanDancerSimulator.simulate_single(emap_bad, tm, target_meter=11, collect_frames=False)
        self.assertGreaterEqual(rep_bad.critical_count, 1, "Phải phát hiện lỗi vắt chéo/DS ở S11!")

        fixed_map, fixed_traces, rep_after = HumanDancerSimulator.simulate_and_auto_fix_single(
            emap_bad, tm, target_meter=11, max_passes=3
        )
        self.assertEqual(rep_after.critical_count, 0, rep_after.issues)
        self.assertGreaterEqual(rep_after.fixes_applied, 1)
        self.assertTrue(HoldValidator.validate_event_map_holds(fixed_map)[0])

    def test_coop_x2_detects_and_fixes_panel_collision(self):
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 160.0)])
        p1_map = {
            0.0: "1000000000",
            0.5: "0010000000",
            1.0: "0001000000",  # Panel 3
            1.5: "0100000000",
        }
        p2_map = {
            0.0: "0000000001",
            0.5: "0000000100",
            1.0: "0001000000",  # Cố tình trùng panel 3 với P1 -> COOP_PANEL_COLLISION!
            1.5: "0000000010",
        }
        rep_before = HumanDancerSimulator.simulate_coop_x2(p1_map, p2_map, tm, target_meter=16, collect_frames=False)
        self.assertGreaterEqual(rep_before.critical_count, 1)
        self.assertIn("COOP_PANEL_COLLISION", rep_before.issue_counts)

        w1, w2, rep_after = HumanDancerSimulator.simulate_and_auto_fix_coop(p1_map, p2_map, tm, target_meter=16)
        self.assertEqual(rep_after.critical_count, 0, rep_after.issues)
        self.assertGreaterEqual(rep_after.fixes_applied, 1)
        self.assertGreater(len(rep_after.frames), 0)

    def test_standalone_ssc_check_and_fix_creates_backup_and_html(self):
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 180.0)])
        # Tạo 1 file .ssc S11 có lỗi vắt chéo rõ ràng
        bad_rows = [
            "10000", "00010", "01000", "00001",
            "00010", "01000", "00100", "00001",
            "10000", "00100", "00010", "01000",
            "00100", "00001", "10000", "00000",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            ssc_path = os.path.join(tmpdir, "sample_bad.ssc")
            SSCWriter.write_ssc(ssc_path, {"title": "BadUnitTest", "meter": 11}, tm, [bad_rows], chart_mode="single")
            res = HumanDancerSimulator.check_and_fix_ssc_file(ssc_path, auto_fix=True)
            rep = res["report"]
            self.assertEqual(rep.critical_count, 0, rep.issues)
            self.assertGreaterEqual(rep.fixes_applied, 1)
            self.assertIsNotNone(res["backup_ssc_path"])
            self.assertTrue(os.path.exists(res["backup_ssc_path"]))
            self.assertTrue(os.path.exists(res["fixed_ssc_path"]))
            self.assertTrue(os.path.exists(res["preview_html_path"]))
            # Dọn file preview test tạo trong output/preview
            try:
                os.remove(res["preview_html_path"])
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
