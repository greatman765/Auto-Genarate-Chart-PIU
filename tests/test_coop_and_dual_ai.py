import os
import re
import tempfile
import unittest
from unittest.mock import patch

from src.ai_director import refine_directives_with_critique
from src.ai_judge import CritiqueItem
from src.coop_builder import CoopX2Builder
from src.gemini_director import GeminiPhraseDirective
from src.ssc_writer import SSCWriter
from src.timing import PiecewiseTimingMap


def _tokenize_coop_row(row: str):
    """Tách 1 dòng #NOTES: Co-op x2 thành danh sách token (mỗi token là 1 cột logic)."""
    return re.findall(r"\{[^}]+\}|.", row)


class TestCoopAndDualAI(unittest.TestCase):
    def _make_sample_single_chart(self, num_measures: int = 36):
        """Tạo single_event_map 5-panel hợp lệ gồm tap 1/8, jump và hold vắt ranh phrase."""
        event_map = {}
        roles = ["NORMAL"] * num_measures

        for m in range(4, num_measures):
            base_b = m * 4.0
            if m == 7:
                # Hold vắt qua ranh giới phrase 1 -> 2 (beat 30.0 -> 33.0)
                event_map[base_b + 2.0] = "20000"
            elif m == 8:
                event_map[base_b + 1.0] = "30000"
                event_map[base_b + 2.0] = "00100"
                event_map[base_b + 3.0] = "00010"
            elif m % 4 == 2:
                # Hold ngắn trong khuôn (đóng trước khuôn bridge cuối phrase)
                event_map[base_b] = "02000"
                event_map[base_b + 1.5] = "03000"
                event_map[base_b + 2.0] = "10001"
                event_map[base_b + 3.0] = "00100"
            else:
                lanes = (0, 2, 4, 2, 1, 3, 2, 0)
                for i, ln in enumerate(lanes):
                    row = ["0"] * 5
                    row[ln] = "1"
                    event_map[base_b + i * 0.5] = "".join(row)
        return event_map, roles

    def test_coop_builder_unison_mirror_side_switch_and_holds(self):
        num_measures = 36
        single_map, roles = self._make_sample_single_chart(num_measures)
        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, num_measures, roles)

        ok, errors, stats = CoopX2Builder.validate_coop(p1_map, p2_map)
        self.assertTrue(ok, f"Co-op validation failed: {errors}")
        self.assertEqual(errors, [])
        self.assertEqual(stats["collisions"], 0)
        self.assertEqual(stats["wide_jumps"], 0)
        self.assertEqual(stats["fast_big_leaps"], 0)
        self.assertEqual(stats["fast_jacks"], 0)
        self.assertGreaterEqual(stats["swap_count"], 3)
        self.assertGreaterEqual(stats["cross_measures"], 4)
        self.assertGreaterEqual(stats["unison_phrases"], 1)
        self.assertGreaterEqual(stats["mirror_phrases"], 1)

        # Chứng minh P1 và P2 thực sự đi sang pad của nhau thường xuyên (tỷ lệ cân bằng)
        p1_left = sum(1 for row in p1_map.values() for ln, ch in row.items() if ln < 5 and ch in ("1", "2"))
        p1_right = sum(1 for row in p1_map.values() for ln, ch in row.items() if ln >= 5 and ch in ("1", "2"))
        p2_left = sum(1 for row in p2_map.values() for ln, ch in row.items() if ln < 5 and ch in ("1", "2"))
        p2_right = sum(1 for row in p2_map.values() for ln, ch in row.items() if ln >= 5 and ch in ("1", "2"))

        self.assertGreater(p1_left, 0)
        self.assertGreater(p1_right, 0)
        self.assertGreater(p2_left, 0)
        self.assertGreater(p2_right, 0)
        self.assertGreaterEqual(min(p1_left, p1_right) / max(1, p1_left + p1_right), 0.20)
        self.assertGreaterEqual(min(p2_left, p2_right) / max(1, p2_left + p2_right), 0.20)

    def test_coop_builder_kpop_many_short_holds_swaps_and_2d_physics(self):
        # Giả lập bài K-Pop 48 khuôn có hold ngắn 0..1.5 beat ở hầu hết mọi khuôn (kể cả khuôn cuối phrase)
        num_measures = 48
        single_map = {}
        roles = ["NORMAL"] * num_measures
        for m in range(4, num_measures):
            b0 = m * 4.0
            if m % 2 == 0:
                single_map[b0] = "02000"
                single_map[b0 + 1.5] = "03000"
                single_map[b0 + 2.0] = "00100"
                single_map[b0 + 2.5] = "00010"
                single_map[b0 + 3.0] = "00001"
                single_map[b0 + 3.5] = "00100"
            else:
                # Khuôn lẻ có hold ở 0..1.5 VÀ jump ở 2.0 (vẫn còn cửa sổ sạch 2.0..4.0)
                single_map[b0] = "20000"
                single_map[b0 + 1.5] = "30000"
                single_map[b0 + 2.0] = "01010"
                single_map[b0 + 3.0] = "00100"

        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, num_measures, roles)
        ok, errors, stats = CoopX2Builder.validate_coop(p1_map, p2_map)
        self.assertTrue(ok, f"K-Pop short-hold Co-op failed: {errors}")
        self.assertEqual(stats["collisions"], 0)
        self.assertEqual(stats["wide_jumps"], 0)
        self.assertEqual(stats["fast_big_leaps"], 0)
        self.assertEqual(stats["fast_jacks"], 0)
        self.assertGreaterEqual(stats["swap_count"], 5)

        # Negative test: wide_jump (0+6 dist=3.61) và fast_big_leap (0->8 dt=0.5 dist=5.39) phải bị chặn
        bad_jump_p1 = {0.0: {0: "1", 6: "1"}}
        bad_jump_p2 = {0.0: {4: "1", 9: "1"}}
        ok_j, errs_j, st_j = CoopX2Builder.validate_coop(bad_jump_p1, bad_jump_p2)
        self.assertFalse(ok_j)
        self.assertGreaterEqual(st_j["wide_jumps"], 1)
        self.assertTrue(any("wide_jump" in e for e in errs_j))

        bad_leap_p1 = {0.0: {0: "1"}, 0.5: {8: "1"}}
        bad_leap_p2 = {0.0: {9: "1"}, 0.5: {1: "1"}}
        ok_l, errs_l, st_l = CoopX2Builder.validate_coop(bad_leap_p1, bad_leap_p2)
        self.assertFalse(ok_l)
        self.assertGreaterEqual(st_l["fast_big_leaps"], 1)
        self.assertTrue(any("fast_big_leap" in e for e in errs_l))

    def test_coop_seam_corridor_strictly_upper_3_6_and_lower_4_5(self):
        """Kiểm tra mọi bước đổi bên Pad 1 <-> Pad 2 bắt buộc phải qua Upper (3<->6) hoặc Lower (4<->5)."""
        num_measures = 48
        single_map, roles = self._make_sample_single_chart(num_measures)
        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, num_measures, roles)

        ok, errors, stats = CoopX2Builder.validate_coop(p1_map, p2_map)
        self.assertTrue(ok, f"Validation failed: {errors}")
        self.assertEqual(errors, [])

        # Kiểm tra chi tiết mọi bước di chuyển của P1 và P2 qua ranh giới pad
        all_beats = sorted(set(p1_map.keys()) | set(p2_map.keys()))
        for p_name, p_map in (("P1", p1_map), ("P2", p2_map)):
            prev_b = None
            prev_lns: set = set()
            for b in all_beats:
                lns = {ln for ln, ch in p_map.get(b, {}).items() if ch in ("1", "2")}
                if not lns:
                    continue
                if prev_b is not None and (b - prev_b) <= 1.0 + 1e-6:
                    for a in prev_lns:
                        for c in lns:
                            if (a < 5 and c >= 5) or (a >= 5 and c < 5):
                                pair = (min(a, c), max(a, c))
                                self.assertIn(
                                    pair,
                                    ((3, 6), (4, 5)),
                                    f"Lỗi: {p_name} tại beat {b} đổi pad {a} -> {c} không qua (3,6) hay (4,5)!"
                                )
                prev_b = b
                prev_lns = lns

        # Negative test: Bước chuyển vi phạm (ví dụ 2 -> 7 qua tâm hoặc 1 -> 6 hoặc 3 -> 5 chéo)
        bad_seam_p1 = {0.0: {2: "1"}, 0.5: {7: "1"}}  # Nhảy qua tâm 2 -> 7
        bad_seam_p2 = {0.0: {8: "1"}, 0.5: {9: "1"}}
        ok_bad, errs_bad, _ = CoopX2Builder.validate_coop(bad_seam_p1, bad_seam_p2)
        self.assertFalse(ok_bad)
        self.assertTrue(any("đổi pad không hợp lệ" in e for e in errs_bad))

    def test_coop_builder_auto_closes_unclosed_hold_and_rejects_bad_maps(self):
        single_map = {
            0.0: "20000",  # Hold mở nhưng không có tail
            1.0: "00100",
        }
        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, 4, ["NORMAL"] * 4)
        ok, errors, _ = CoopX2Builder.validate_coop(p1_map, p2_map)
        self.assertTrue(ok, f"Expected auto-closed hold to validate, got: {errors}")

        # Negative test: va chạm P1-P2 và orphan hold tail phải bị validate_coop chặn
        bad_p1 = {0.0: {2: "1"}, 1.0: {0: "3"}}
        bad_p2 = {0.0: {2: "1"}}
        bad_ok, bad_errors, bad_stats = CoopX2Builder.validate_coop(bad_p1, bad_p2)
        self.assertFalse(bad_ok)
        self.assertEqual(bad_stats["collisions"], 1)
        self.assertTrue(any("Va chạm" in e for e in bad_errors))
        self.assertTrue(any("orphan hold tail" in e for e in bad_errors))

    def test_ssc_writer_build_coop_measures_and_write_ssc(self):
        num_measures = 36
        single_map, roles = self._make_sample_single_chart(num_measures)
        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, num_measures, roles)
        measures = SSCWriter.build_coop_measures(p1_map, p2_map, num_measures * 16)

        self.assertEqual(len(measures), num_measures)
        for m in measures:
            self.assertEqual(len(m), 16)
            for row in m:
                cols = _tokenize_coop_row(row)
                self.assertEqual(len(cols), 10, f"Row must have 10 logical lanes: {row}")

        timing_map = PiecewiseTimingMap(offset=-0.025, bpms=[(0.0, 160.0)])
        meta = {
            "title": "QA Coop Test",
            "artist": "QA",
            "stepmaker": "PumpChartGen",
            "music_file": "test.mp3",
            "meter": 19,
            "chart_name": "QA_COOP_X2",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ssc_path = os.path.join(tmpdir, "qa_coop.ssc")
            SSCWriter.write_ssc(ssc_path, meta, timing_map, measures, chart_mode="coop_x2")
            with open(ssc_path, "r", encoding="utf-8") as f:
                content = f.read()

        for expected_tag in (
            "#STEPSTYPE:pump-double-p;",
            "#PLAYERS:2;",
            "#SEPARATENOTES:YES;",
            "#PRELOADNOTESKIN:perfor1,perfor2;",
            "#METER:50;",
            "#CHARTNAME:Co-op x2;",
        ):
            self.assertIn(expected_tag, content)

        # Parse ngược phần #NOTES: kiểm tra tách màu P1/P2, 0 va chạm và 0 hold hở
        notes_block = content.split("#NOTES:", 1)[1].strip()
        self.assertTrue(notes_block.endswith(";"))
        parsed_measures = notes_block[:-1].split(",")
        self.assertEqual(len(parsed_measures), num_measures)

        active_holds = {}
        p1_tokens_seen = set()
        p2_tokens_seen = set()
        for m_blk in parsed_measures:
            rows = [r.strip() for r in m_blk.strip().splitlines() if r.strip()]
            self.assertEqual(len(rows), 16)
            for row in rows:
                cols = _tokenize_coop_row(row)
                self.assertEqual(len(cols), 10)
                for lane, tok in enumerate(cols):
                    if tok == "0":
                        continue
                    if tok in ("{110}", "{210}", "{310}"):
                        p1_tokens_seen.add(tok)
                    elif tok in ("{120}", "{220}", "{320}"):
                        p2_tokens_seen.add(tok)
                    else:
                        self.fail(f"Unexpected Co-op token: {tok}")

                    if tok in ("{210}", "{220}"):
                        self.assertNotIn(lane, active_holds)
                        active_holds[lane] = tok
                    elif tok in ("{310}", "{320}"):
                        self.assertIn(lane, active_holds)
                        expected_head = "{210}" if tok == "{310}" else "{220}"
                        self.assertEqual(active_holds.pop(lane), expected_head)

        self.assertEqual(active_holds, {})
        self.assertEqual(p1_tokens_seen, {"{110}", "{210}", "{310}"})
        self.assertEqual(p2_tokens_seen, {"{120}", "{220}", "{320}"})

    def test_refine_directives_with_critique_fallbacks_and_success(self):
        timing_map = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 160.0)])
        total_measures = 8
        drives = [0.6] * total_measures
        rms = [0.5] * total_measures
        directives = [
            GeminiPhraseDirective(0, 3, "Verse", 16, "STREAM_16TH", "SMOOTH_SWEEP"),
            GeminiPhraseDirective(4, 7, "Chorus", 18, "BURST_MIX", "CALL_AND_RESPONSE_MIRROR"),
        ]
        critiques = [
            CritiqueItem(
                start_measure=0,
                end_measure=3,
                issue_type="OVERCHARGED",
                reason="Đoạn verse chưa cần stream 16th",
                suggested_mode="GROOVE_8TH",
                suggested_meter=15,
                suggested_style="CALL_AND_RESPONSE_MIRROR",
            )
        ]

        # 1. Thiếu API key -> fallback sạch sang AIChartJudge.apply_critique_to_directives
        logs = []
        res_empty_key = refine_directives_with_critique(
            provider="gemini",
            api_key="",
            song_title="Test",
            selected_meter=18,
            total_measures=total_measures,
            timing_map=timing_map,
            measure_drives=drives,
            measure_rms=rms,
            directives=directives,
            critique_items=critiques,
            log_fn=logs.append,
        )
        self.assertEqual(res_empty_key[0].rhythm_mode, "GROOVE_8TH")
        self.assertEqual(res_empty_key[0].effective_meter, 15)
        self.assertTrue(any("Fallback" in line for line in logs))

        # 2. API lỗi -> fallback sạch sang AIChartJudge.apply_critique_to_directives
        with patch("src.ai_director._call_text_provider", side_effect=RuntimeError("API down")):
            res_err = refine_directives_with_critique(
                provider="openai",
                api_key="sk-fake",
                song_title="Test",
                selected_meter=18,
                total_measures=total_measures,
                timing_map=timing_map,
                measure_drives=drives,
                measure_rms=rms,
                directives=directives,
                critique_items=critiques,
            )
        self.assertEqual(res_err[0].rhythm_mode, "GROOVE_8TH")
        self.assertEqual(res_err[0].effective_meter, 15)

        # 3. API trả JSON hợp lệ -> parse thành directives mới
        mock_payload = {
            "phrases": [
                {
                    "start_measure": 0,
                    "end_measure": 3,
                    "section_label": "Verse Refined",
                    "effective_meter": 15,
                    "rhythm_mode": "SYNCOPATED",
                    "choreography_style": "CALL_AND_RESPONSE_MIRROR",
                },
                {
                    "start_measure": 4,
                    "end_measure": 7,
                    "section_label": "Chorus",
                    "effective_meter": 18,
                    "rhythm_mode": "BURST_MIX",
                    "choreography_style": "TECH_TWIST",
                },
            ]
        }
        with patch("src.ai_director._call_text_provider", return_value=mock_payload):
            res_ok = refine_directives_with_critique(
                provider="deepseek",
                api_key="ds-fake",
                song_title="Test",
                selected_meter=18,
                total_measures=total_measures,
                timing_map=timing_map,
                measure_drives=drives,
                measure_rms=rms,
                directives=directives,
                critique_items=critiques,
            )
        self.assertEqual(len(res_ok), 2)
        self.assertEqual(res_ok[0].rhythm_mode, "SYNCOPATED")
        self.assertEqual(res_ok[1].choreography_style, "TECH_TWIST")

    def test_build_coop_measures_preserves_hold_tail_past_num_rows(self):
        # Hold kết thúc tại beat 16.0 (row index 64), vượt quá num_rows=64 (4 khuôn = index 0..63)
        single_map = {
            0.0: "20000",
            15.0: "00100",
        }
        p1_map, p2_map = CoopX2Builder.build_from_single(single_map, 4, ["NORMAL"] * 4)
        measures = SSCWriter.build_coop_measures(p1_map, p2_map, num_rows=64)

        self.assertEqual(len(measures), 5)
        all_tokens = [tok for m in measures for row in m for tok in _tokenize_coop_row(row)]
        self.assertIn("{210}", all_tokens)
        self.assertIn("{310}", all_tokens)
        self.assertIn("{220}", all_tokens)
        self.assertIn("{320}", all_tokens)

    def test_resolve_judge_credentials_no_cross_provider_key_leak(self):
        from src.gui import GenerationJobConfig, PumpChartGenGUI

        # 1. Tắt Giám khảo AI -> luôn trả api_key="" để chạy local audit
        cfg_off = GenerationJobConfig(
            audio_path="a.mp3", title="T", artist="A", step_artist="S",
            difficulty="S19", intro_skip_beats=16.0, target_bpm=160.0,
            auto_detect_bpm=True, manual_offset_str="0", auto_align_offset=True,
            open_output_folder=False, use_ai_judge=False,
            ai_provider="gemini", ai_api_key="gem-secret",
            judge_provider="openai", judge_api_key="oa-secret",
        )
        self.assertEqual(PumpChartGenGUI._resolve_judge_credentials(cfg_off), ("gemini", ""))

        # 2. Chọn Judge khác hãng nhưng chưa có key riêng -> fallback về cả provider & key của Maker
        cfg_missing_judge_key = GenerationJobConfig(
            audio_path="a.mp3", title="T", artist="A", step_artist="S",
            difficulty="S19", intro_skip_beats=16.0, target_bpm=160.0,
            auto_detect_bpm=True, manual_offset_str="0", auto_align_offset=True,
            open_output_folder=False, use_ai_judge=True,
            ai_provider="gemini", ai_api_key="gem-secret",
            judge_provider="openai", judge_api_key="",
        )
        self.assertEqual(
            PumpChartGenGUI._resolve_judge_credentials(cfg_missing_judge_key),
            ("gemini", "gem-secret"),
        )

        # 3. Có key riêng cho Judge khác hãng -> dùng đúng provider & key của Judge
        cfg_dual = GenerationJobConfig(
            audio_path="a.mp3", title="T", artist="A", step_artist="S",
            difficulty="S19", intro_skip_beats=16.0, target_bpm=160.0,
            auto_detect_bpm=True, manual_offset_str="0", auto_align_offset=True,
            open_output_folder=False, use_ai_judge=True,
            ai_provider="gemini", ai_api_key="gem-secret",
            judge_provider="openai", judge_api_key="oa-secret",
        )
        self.assertEqual(
            PumpChartGenGUI._resolve_judge_credentials(cfg_dual),
            ("openai", "oa-secret"),
        )

    def test_coop_builder_stamina_preserves_16ths_and_genre_coop_detection(self):
        from src.genre_manager import MusicGenre, MusicGenreDetector

        # 1. Đảm bảo Boss Stamina vẫn được nhận diện khi ở chế độ coop_x2 (selected_meter=18)
        boss_drives = [0.82] * 32
        self.assertTrue(
            MusicGenreDetector.is_stamina_boss_song(
                boss_drives, [0.4] * 32, bpm=150.0, selected_meter=18,
                music_genre=MusicGenre.EXPLOSIVE_EDM, chart_mode="coop_x2"
            )
        )
        self.assertFalse(
            MusicGenreDetector.is_stamina_boss_song(
                boss_drives, [0.4] * 32, bpm=150.0, selected_meter=18,
                music_genre=MusicGenre.KPOP_VOCAL, chart_mode="coop_x2"
            )
        )
        self.assertFalse(
            MusicGenreDetector.is_stamina_boss_song(
                [0.45] * 32, [0.2] * 32, bpm=128.0, selected_meter=18,
                music_genre=MusicGenre.EXPLOSIVE_EDM, chart_mode="coop_x2"
            )
        )

        # 2. Giả lập chuỗi chạy 1/16 liên tục qua nhiều ranh Unison<->Mirror & Side-Switch
        num_measures = 24
        roles = ["WARMUP"] * 4 + ["CLIMAX"] * 20
        single_map = {}
        # Sequence xoáy 1/16 5-panel mượt (chỉ đổi chân mỗi step 0.25)
        seq = (0, 2, 4, 2, 1, 3, 2, 0, 4, 2, 0, 1, 3, 4, 2, 1)
        for m in range(num_measures):
            b0 = m * 4.0
            if m < 4:
                for step in range(4):
                    row = ["0"] * 5
                    row[step % 5] = "1"
                    single_map[b0 + float(step)] = "".join(row)
            else:
                for step, ln in enumerate(seq):
                    row = ["0"] * 5
                    row[ln] = "1"
                    single_map[b0 + step * 0.25] = "".join(row)

        p1_map, p2_map = CoopX2Builder.build_from_single(
            single_map, num_measures, roles, is_stamina_song=True
        )
        ok, errors, stats = CoopX2Builder.validate_coop(p1_map, p2_map)
        self.assertTrue(ok, f"Stamina Co-op x2 failed: {errors}")
        self.assertEqual(stats["collisions"], 0)
        self.assertEqual(stats["wide_jumps"], 0)
        self.assertEqual(stats["fast_big_leaps"], 0)
        self.assertEqual(stats["fast_jacks"], 0)
        self.assertGreaterEqual(stats["total_notes_p1"], 240)
        self.assertGreaterEqual(stats["swap_count"], 1)
        self.assertGreaterEqual(stats["cross_measures"], 6)
        # Kiểm tra có các cặp đối xứng tâm hàng trên / hàng dưới: (1,9), (3,5), (6,4), (8,0), (2,7)
        pt_pairs = {
            (next(iter(p1_map[b].keys())), next(iter(p2_map[b].keys())))
            for b in sorted(set(p1_map) & set(p2_map))
            if len(p1_map[b]) == 1 and len(p2_map[b]) == 1
        }
        self.assertTrue(
            bool(pt_pairs & {(1, 9), (9, 1), (3, 5), (5, 3), (6, 4), (4, 6), (8, 0), (0, 8)}),
            f"Expected Upper/Lower Point-Mirror pairs, got {sorted(pt_pairs)}",
        )


if __name__ == "__main__":
    unittest.main()
