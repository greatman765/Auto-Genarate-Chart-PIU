import unittest
from src.gemini_director import GeminiPhraseDirective
from src.ai_judge import AIChartJudge, CritiqueItem, JudgeReviewReport

class TestAIChartJudge(unittest.TestCase):
    def test_apply_critique_to_directives(self):
        initial_directives = [
            GeminiPhraseDirective(
                start_measure=0, end_measure=7, section_label="Intro",
                effective_meter=15, rhythm_mode="GROOVE_8TH", choreography_style="CALL_AND_RESPONSE_MIRROR"
            ),
            GeminiPhraseDirective(
                start_measure=8, end_measure=15, section_label="Breakdown",
                effective_meter=18, rhythm_mode="STREAM_16TH", choreography_style="SMOOTH_SWEEP"
            )
        ]

        # Giám khảo phê bình đoạn Breakdown (M8-M15) đang quá dày, yêu cầu giảm về HOLD_LYRICAL
        critiques = [
            CritiqueItem(
                start_measure=8, end_measure=15, issue_type="OVERCHARGED",
                reason="Đoạn vocal/piano êm mà rải stream 16th là quá dày, mất sức",
                suggested_mode="HOLD_LYRICAL", suggested_meter=15, suggested_style="ANCHOR_HOLD"
            )
        ]

        refined = AIChartJudge.apply_critique_to_directives(initial_directives, critiques)
        self.assertEqual(len(refined), 2)
        # Đoạn 2 phải được cập nhật theo lời khuyên của Giám khảo
        self.assertEqual(refined[1].rhythm_mode, "HOLD_LYRICAL")
        self.assertEqual(refined[1].effective_meter, 15)
        self.assertEqual(refined[1].choreography_style, "ANCHOR_HOLD")

    def test_judge_report_to_markdown(self):
        report = JudgeReviewReport(
            overall_score=92,
            musicality_score=95,
            ergonomics_score=90,
            choreography_score=92,
            general_verdict="Kịch bản rất xuất sắc, điểm drop bùng nổ đúng lúc.",
            critique_items=[]
        )
        md = report.to_markdown()
        self.assertIn("92/100", md)
        self.assertIn("Musicality", md)
        self.assertIn("XUẤT SẮC", md)

    def test_acoustic_selective_streaming_gate(self):
        """Kiểm tra chốt chặn cảm âm: Nhạc êm cấm sấy, chỉ sấy khi drive cao."""
        from src.gemini_director import GeminiChartDirector
        from src.timing import PiecewiseTimingMap

        tm = PiecewiseTimingMap(0.0, [(0.0, 150.0)])
        stream_directive = GeminiPhraseDirective(
            start_measure=10, end_measure=20, section_label="Fake Stream",
            effective_meter=19, rhythm_mode="STREAM_16TH", choreography_style="SMOOTH_SWEEP"
        )
        profiles = {"S19": {"target_nps": 9.5, "max_nps": 13.0}}

        # Case 1: Nhạc êm (drive=0.45) -> Tuyệt đối cấm sấy 16th, phải chuyển sang HOLD/BREAKDOWN
        plan_quiet = GeminiChartDirector.directive_to_measure_plan(
            directive=stream_directive, measure_idx=10, selected_meter=19,
            timing_map=tm, mapped_cats=["Runs", "Holds"], level_profiles=profiles,
            drive=0.45, rms_val=0.40
        )
        self.assertEqual(plan_quiet.role, "BREAKDOWN")
        self.assertFalse(any(g == "1/16" for g, _ in plan_quiet.slots), "Nhạc êm tuyệt đối không được có slot 1/16!")

        # Case 2: Nhạc nhịp 8th thông thường (drive=0.68) -> Ép hạ về GROOVE_8TH hoặc BURST_MIX ngắn
        plan_mid = GeminiChartDirector.directive_to_measure_plan(
            directive=stream_directive, measure_idx=10, selected_meter=19,
            timing_map=tm, mapped_cats=["Runs", "Holds"], level_profiles=profiles,
            drive=0.68, rms_val=0.60
        )
        self.assertIn(plan_mid.role, ("GROOVE", "RAMP"))
        sixteenth_durs = sum(dur for g, dur in plan_mid.slots if g == "1/16")
        self.assertLessEqual(sixteenth_durs, 2.0, "Nhịp 8th thông thường không được sấy quá 2 beat!")

        # Case 3: Nhạc cao trào thực sự (drive=0.88, rms=0.80) -> Cho phép sấy 16th
        plan_climax = GeminiChartDirector.directive_to_measure_plan(
            directive=stream_directive, measure_idx=10, selected_meter=19,
            timing_map=tm, mapped_cats=["Runs", "Stairs"], level_profiles=profiles,
            drive=0.88, rms_val=0.80
        )
        self.assertEqual(plan_climax.role, "CLIMAX")
        self.assertTrue(any(g == "1/16" for g, _ in plan_climax.slots), "Cao trào drive cao phải có slot 1/16!")

if __name__ == "__main__":
    unittest.main()
