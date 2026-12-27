import unittest
import os
import tempfile
from src.timing import PiecewiseTimingMap
from src.foot_state import FootState
from src.pattern_selector import PatternSelector
from src.gimmick_planner import GimmickPlanner
from src.ssc_writer import SSCWriter


class TestGimmickAndBrackets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        patterns_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "patterns"))
        cls.selector = PatternSelector(patterns_dir)

    def test_visual_scroll_gimmick_planner(self):
        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)])
        total_measures = 32
        drives = {m: (0.85 if 16 <= m <= 24 else 0.45) for m in range(total_measures)}
        
        res = GimmickPlanner.plan_visual_scroll_gimmicks(
            timing_map=tm,
            total_measures=total_measures,
            measure_drives=drives,
            directives=None,
            enable_visual_gimmicks=True
        )
        self.assertGreater(len(res.scrolls_entries), 0)
        self.assertIn("SCROLLS", tm.raw_tags)
        # Đảm bảo tuyệt đối KHÔNG có STOPS để tránh lệch nhịp
        self.assertEqual(tm.raw_tags.get("STOPS", ""), "")
        # Kiểm tra có mốc co nốt (<= 0.6x) rồi bật sạch về 1.00x (AV-safe, không vượt 1.0x làm hẹp AV 650!)
        ratios = [r for b, r in res.scrolls_entries]
        self.assertTrue(any(r <= 0.60 for r in ratios), "Phải có mốc co nốt / slow note!")
        self.assertTrue(any(abs(r - 1.0) < 1e-4 for r in ratios), "Phải bật sạch về 1.00x!")
        self.assertLessEqual(max(ratios), 1.0001, "Không được vượt 1.00x làm PumpSanity bóp hẹp AV!")

    def test_visual_scroll_gimmick_with_list_input(self):
        """Kiểm tra truyền dữ liệu measure_drives và measure_rms dạng list (như trong GUI)."""
        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)])
        total_measures = 30
        drives_list = [0.85 if 12 <= m <= 20 else 0.40 for m in range(total_measures)]
        rms_list = [0.70 if 12 <= m <= 20 else 0.25 for m in range(total_measures)]

        res = GimmickPlanner.plan_visual_scroll_gimmicks(
            timing_map=tm,
            total_measures=total_measures,
            measure_drives=drives_list,
            measure_rms=rms_list,
            directives=None,
            enable_visual_gimmicks=True
        )
        self.assertGreater(len(res.scrolls_entries), 0)
        self.assertIn("SCROLLS", tm.raw_tags)
        self.assertEqual(tm.raw_tags.get("STOPS", ""), "")

    def test_solve_hold_recovery_pattern(self):
        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)])
        state = FootState()
        state.reset_initial(0.0)

        pat, next_state, traces = self.selector.solve_sub_pattern(
            state,
            start_beat=2.0,
            target_duration=2.0,
            timing_map=tm,
            target_meter=17,
            required_categories=["Holds", "Runs"],
            energy_level=0.5,
            preferred_grid="HOLD_RECOVERY",
            choreography_style="ANCHOR_HOLD"
        )
        self.assertTrue(pat.has_holds, "Pattern giải ra cho HOLD_RECOVERY bắt buộc phải chứa Hold!")
        self.assertTrue(pat.is_closed_hold, "Hold recovery bắt buộc phải khép kín để không treo chân!")
        self.assertEqual(len(next_state.active_holds), 0, "Sau khi kết thúc hold 2 beat, hai chân phải được giải phóng!")

    def test_solve_bracket_pattern_s19(self):
        tm = PiecewiseTimingMap(0.0, [(0.0, 160.0)])
        state = FootState()
        state.reset_initial(0.0)

        pat, next_state, traces = self.selector.solve_sub_pattern(
            state,
            start_beat=0.0,
            target_duration=2.0,
            timing_map=tm,
            target_meter=19,
            required_categories=["Brackets"],
            energy_level=0.8,
            preferred_grid="bracket",
            choreography_style="AUTO"
        )
        self.assertEqual(pat.category, "Brackets")
        self.assertGreater(len(pat.rows), 0)

    def test_ssc_writer_with_pure_scrolls(self):
        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)], raw_tags={
            "STOPS": "",
            "SCROLLS": "0.000000=1.000000, 60.000000=0.400000, 64.000000=1.400000, 66.000000=1.000000"
        })
        measures = [["00000"] * 16]
        meta = {"title": "VisualScrollTest", "meter": 19}
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = os.path.join(tmp_dir, "test.ssc")
            SSCWriter.write_ssc(out_file, meta, tm, measures)
            with open(out_file, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("#STOPS:;", content)
            self.assertIn("#SCROLLS:0.000000=1.000000, 60.000000=0.400000, 64.000000=1.400000, 66.000000=1.000000;", content)

    def test_andamiro_full_gimmicks_single_and_coop_vanish_appear_fake_attack(self):
        """Kiểm định trọn bộ Gimmick Andamiro/PumpSanity: Speeds, Scrolls Freeze, Tickcounts, Vanish, Appear, Fake, Attacks."""
        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)])
        total_measures = 32
        drives = [0.35 if m < 4 or 10 <= m <= 13 else (0.85 if 16 <= m <= 24 else 0.55) for m in range(total_measures)]
        rms = [0.25 if m < 4 or 10 <= m <= 13 else 0.70 for m in range(total_measures)]
        roles = [
            "WARMUP" if m < 4 else ("BREAKDOWN" if 10 <= m <= 13 else ("CLIMAX" if 16 <= m <= 24 else "RAMP"))
            for m in range(total_measures)
        ]
        # Tạo measures giả lập có tap + long hold vắt qua biên vùng vanish để kiểm tra đồng bộ head/tail
        single_measures = []
        for m in range(total_measures):
            rows = ["00000"] * 16
            if m == 10:
                rows[0] = "00200"  # Long hold 2.5 beat bắt đầu trong vùng Breakdown Vanish
                rows[10] = "00300"
            elif m == 15:
                rows[0] = "10000"
                rows[4] = "00100"
                # rows[14] (beat 63.5 = drop_beat - 0.5) để trống cho Fake Wall
            else:
                rows[0] = "10000"
                rows[4] = "00100"
                rows[8] = "00001"
                rows[12] = "01000"
            single_measures.append(rows)

        res = GimmickPlanner.plan_andamiro_gimmicks(
            timing_map=tm,
            total_measures=total_measures,
            measure_drives=drives,
            measure_rms=rms,
            measure_roles=roles,
            measures=single_measures,
            gimmick_level="HEAVY",
            chart_mode="single",
        )
        new_single = GimmickPlanner.apply_note_gimmicks_to_measures(single_measures, res, chart_mode="single")

        self.assertEqual(tm.raw_tags.get("STOPS", ""), "", "Tuyệt đối không dùng #STOPS gây lệch nhạc!")
        self.assertGreater(len(res.speeds_entries), 1, "Phải sinh mốc #SPEEDS mượt!")
        self.assertTrue(any(r == 0.0 for _, r in res.scrolls_entries), "Mức STANDARD/HEAVY phải có Visual Freeze (0.00x)!")
        self.assertTrue(any(4 <= t <= 6 for _, t in res.tickcounts_entries), "Phải tăng nhẹ #TICKCOUNTS (4-6) cho Long Hold >= 2.5 beat ở Breakdown!")
        self.assertGreater(res.vanish_notes_applied, 0, "Phải có nốt Vanish ({102}/{202})!")
        self.assertGreater(res.appear_notes_applied, 0, "Phải có nốt Appear/Sudden ({101})!")
        self.assertGreater(res.fake_notes_applied, 0, "Mức HEAVY phải chèn được Fake Decoy Wall ({108})!")
        self.assertGreater(len(res.attacks_entries), 0, "Mức HEAVY phải có #ATTACKS ở đoạn Breakdown!")
        # Kiểm tra đồng bộ Hold Head {202} và Tail {302} trong M10
        self.assertIn("{202}", new_single[10][0])
        self.assertIn("{302}", new_single[10][10])

        # Kiểm tra ghi ra .ssc đầy đủ tag #SPEEDS, #SCROLLS, #TICKCOUNTS, #FAKES, #ATTACKS
        tm.raw_tags["FAKES"] = ",\n     ".join(f"{b:.6f}={l:.6f}" for b, l in res.fakes_entries)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = os.path.join(tmp_dir, "gimmick_heavy.ssc")
            SSCWriter.write_ssc(out_file, {"title": "GimmickTest", "meter": 19}, tm, new_single, chart_mode="single")
            with open(out_file, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("#SPEEDS:", txt)
            self.assertIn("#ATTACKS:TIME=", txt)
            self.assertIn("{102}", txt)
            self.assertIn("{108}{108}{108}{108}{108}", txt)

    def test_tickcounts_only_boost_rest_holds_not_normal_gameplay_holds(self):
        """Normal CLIMAX/WARMUP/intro walk holds stay at 1-2 ticks/beat; BREAKDOWN/REST long holds boost moderately to 4-6."""
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 212.0)])
        total_measures = 24
        roles = [
            "WARMUP" if m < 6 else ("BREAKDOWN" if 8 <= m <= 11 else ("CLIMAX" if 12 <= m <= 19 else "RAMP"))
            for m in range(total_measures)
        ]
        drives = [0.25 if (m < 6 or 8 <= m <= 11) else 0.85 for m in range(total_measures)]
        rms = [0.20 if (m < 6 or 8 <= m <= 11) else 0.75 for m in range(total_measures)]
        measures = [["00000"] * 16 for _ in range(total_measures)]
        # Intro walking holds at M04 (beats 16..18, 18..20) must NEVER trigger high tickcounts
        measures[4][0] = "00200"
        measures[4][8] = "02300"
        measures[5][0] = "03000"
        # Rest/Breakdown single long hold at M09 (beat 36.0 -> 39.0, dur=3.0)
        measures[9][0] = "00200"
        measures[9][12] = "00300"
        # Normal Climax long hold at M14 (beat 56.0 -> 59.0, dur=3.0)
        measures[14][0] = "00200"
        measures[14][12] = "00300"

        res = GimmickPlanner.plan_andamiro_gimmicks(
            timing_map=tm,
            total_measures=total_measures,
            measure_drives=drives,
            measure_rms=rms,
            measure_roles=roles,
            measures=measures,
            gimmick_level="STANDARD",
            chart_mode="double",
            target_meter=16,
        )
        tmap = dict(res.tickcounts_entries)
        self.assertEqual(tmap.get(0.0), 2, "D16 base tickcount must be 2 ticks/beat")
        self.assertNotIn(16.0, tmap, "Intro/WARMUP walking holds must NOT be boosted")
        self.assertIn(tmap.get(36.0, 0), (4, 6), "Breakdown/rest long hold must boost moderately to 4-6 ticks/beat")
        self.assertTrue(all(t <= 6 for _, t in res.tickcounts_entries), f"Tickcount too high: {res.tickcounts_entries}")
        self.assertNotIn(56.0, tmap, "Normal CLIMAX hold must NOT be boosted")

    def test_andamiro_gimmicks_preserve_pump_av_max_one(self):
        """All #SCROLLS and #SPEEDS in LIGHT/STANDARD/HEAVY/BEAT_PULSE must stay <= 1.000 so PumpSanity 650 AV never squishes."""
        for lv in ("LIGHT", "STANDARD", "HEAVY", "BEAT_PULSE"):
            tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 160.0)])
            total_m = 24
            roles = ["WARMUP"] * 4 + ["RAMP"] * 4 + ["PRE_DROP"] * 2 + ["CLIMAX"] * 10 + ["ENDING"] * 4
            drives = [0.40] * 4 + [0.60] * 4 + [0.78] * 2 + [0.88] * 10 + [0.35] * 4
            rms = [0.35] * 4 + [0.55] * 4 + [0.75] * 2 + [0.85] * 10 + [0.30] * 4
            measures = [["10001"] + ["00000"] * 3 + ["00100"] + ["00000"] * 11 for _ in range(total_m)]
            res = GimmickPlanner.plan_andamiro_gimmicks(
                timing_map=tm, total_measures=total_m, measure_drives=drives, measure_rms=rms,
                measure_roles=roles, measures=measures, gimmick_level=lv, chart_mode="single", target_meter=18,
            )
            max_sc = max((r for _, r in res.scrolls_entries), default=1.0)
            max_sp = max((sp for _, sp, _, _ in res.speeds_entries), default=1.0)
            self.assertLessEqual(max_sc, 1.0001, f"{lv} max #SCROLLS={max_sc} > 1.0 shrinks PumpSanity AV")
            self.assertLessEqual(max_sp, 1.0001, f"{lv} max #SPEEDS={max_sp} > 1.0 shrinks PumpSanity AV")


if __name__ == "__main__":
    unittest.main()
