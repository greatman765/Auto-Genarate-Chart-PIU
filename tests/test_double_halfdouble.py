import os
import tempfile
import unittest

from src.coop_builder import CoopX2Builder
from src.double_builder import (
    DoubleChartBuilder,
    DoubleFootSolver,
    DoubleFootState,
    HalfDoubleChartBuilder,
    _get_phoenix_skill_profile,
    _level_tier_key,
    _load_phoenix_skills,
)
from src.ssc_writer import SSCWriter
from src.timing import PiecewiseTimingMap


class TestDoubleHalfDoubleAndCoop(unittest.TestCase):
    def _make_sample_single_map(self, n_bars: int = 16):
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 150.0)])
        ev = {}
        seq = [0, 2, 1, 3, 2, 4, 1, 2]
        for m in range(n_bars):
            for s in range(8):
                b = m * 4.0 + s * 0.5
                if m in (4, 12) and s == 0:
                    ev[b] = "10001"  # Jump
                elif m == 8 and s == 0:
                    ev[b] = "00200"  # Hold head
                elif m == 8 and s == 4:
                    ev[b] = "00300"  # Hold tail
                elif m == 8 and s in (1, 2, 3):
                    continue
                else:
                    row = ["0"] * 5
                    row[seq[(m * 8 + s) % len(seq)]] = "1"
                    ev[b] = "".join(row)
        roles = ["WARMUP"] * 4 + ["RAMP"] * 4 + ["BREAKDOWN"] * 2 + ["CLIMAX"] * (n_bars - 10)
        return ev, tm, roles

    def test_double_foot_solver_rejects_impossible_split(self):
        st = DoubleFootState(left_lane=0, right_lane=2, last_foot="R", last_time_sec=1.0)
        ok, _, _, _ = DoubleFootSolver.solve_single_step(
            st, lane=9, cur_time=1.1, target_meter=20, is_halfdouble=False
        )
        self.assertFalse(ok)

    def test_double_builder_valid_10_panel_and_ssc(self):
        ev, tm, roles = self._make_sample_single_map(16)
        mp, stats = DoubleChartBuilder.build_from_single(
            single_event_map=ev,
            timing_map=tm,
            total_measures=16,
            selected_meter=18,
            measure_roles=roles,
        )
        ok, errs, vstats = DoubleChartBuilder.validate_chart(mp, tm, 18)
        self.assertTrue(ok, f"Double validation errors: {errs}")
        self.assertEqual(vstats["wide_splits"], 0)
        self.assertGreater(stats["playable_notes"], 60)
        self.assertTrue(all(len(r) == 10 for r in mp.values()))

        measures = SSCWriter.build_multipanel_measures(mp, 16 * 16, 10)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "test_d18.ssc")
            SSCWriter.write_ssc(p, {"title": "Test", "meter": 18}, tm, measures, chart_mode="double")
            with open(p, encoding="utf-8") as fh:
                txt = fh.read()
            self.assertIn("#STEPSTYPE:pump-double;", txt)
            self.assertIn("#METER:18;", txt)

    def test_halfdouble_builder_valid_6_panel_and_ssc(self):
        ev, tm, roles = self._make_sample_single_map(16)
        mp, stats = HalfDoubleChartBuilder.build_from_single(
            single_event_map=ev,
            timing_map=tm,
            total_measures=16,
            selected_meter=15,
            measure_roles=roles,
        )
        ok, errs, vstats = HalfDoubleChartBuilder.validate_chart(mp, tm, 15)
        self.assertTrue(ok, f"Half-Double validation errors: {errs}")
        self.assertEqual(vstats["wide_splits"], 0)
        self.assertGreater(stats["playable_notes"], 60)
        self.assertTrue(all(len(r) == 6 for r in mp.values()))

        measures = SSCWriter.build_multipanel_measures(mp, 16 * 16, 6)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "test_hd15.ssc")
            SSCWriter.write_ssc(p, {"title": "Test", "meter": 15}, tm, measures, chart_mode="halfdouble")
            with open(p, encoding="utf-8") as fh:
                txt = fh.read()
            self.assertIn("#STEPSTYPE:pump-halfdouble;", txt)
            self.assertIn("#METER:15;", txt)

    def test_coop_vertical_flip_isometry(self):
        p1, p2 = CoopX2Builder._map_base_lanes(0, swapped=False, is_mirror=False, vertical_flip=True)
        self.assertEqual((p1, p2), (0, 6))  # P1 DL(0) <-> P2 UL(6)
        p1b, p2b = CoopX2Builder._map_base_lanes(3, swapped=False, is_mirror=False, vertical_flip=True)
        self.assertEqual((p1b, p2b), (3, 9))  # P1 UR(3) <-> P2 DR(9)

    def test_double_hold_walk_no_two_column_spam(self):
        """Regression test: rapid hold-walk chains must walk across panels, never spam 2-4-2-4 mini-holds."""
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 212.0)])
        ev = {}
        # 16 consecutive overlapping walking holds (like Imagination Hold-Walk)
        for i in range(16):
            b0 = 16.0 + i * 1.0
            b1 = b0 + 1.0
            ln = i % 5
            r0 = list(ev.get(b0, "00000"))
            r0[ln] = "2"
            ev[b0] = "".join(r0)
            r1 = list(ev.get(b1, "00000"))
            r1[ln] = "3"
            ev[b1] = "".join(r1)
        mp, _ = DoubleChartBuilder.build_from_single(
            single_event_map=ev, timing_map=tm, total_measures=12,
            selected_meter=16, measure_roles=["RAMP"] * 12,
        )
        ok, errs, vstats = DoubleChartBuilder.validate_chart(mp, tm, 16)
        self.assertTrue(ok, f"Hold-walk errors: {errs}")
        hold_lanes = [r.index("2") for b, r in sorted(mp.items()) if "2" in r]
        # Must use at least 4 distinct panels across 16 walking holds (never stuck on 2 columns!)
        self.assertGreaterEqual(len(set(hold_lanes)), 4, f"Hold-walk stuck on too few lanes: {hold_lanes}")
        # Check no immediate back-to-back hold head on the same lane within <= 1.0 beat of its own tail
        open_h = {}
        last_tail = {}
        for b, r in sorted(mp.items()):
            for ln, ch in enumerate(r):
                if ch == "3":
                    open_h.pop(ln, None)
                    last_tail[ln] = b
                elif ch == "2":
                    if ln in last_tail:
                        self.assertGreater(b - last_tail[ln], 1.0 - 1e-6, f"Back-to-back hold on lane {ln} at beat {b}")
                    open_h[ln] = b

    def test_phoenix_skill_bank_and_level_tiers(self):
        """Phoenix skill bank loads all 6 skills and tiers cleanly, and Drop Skills validate across D12/D18/D22 & HD24."""
        bank = _load_phoenix_skills().get("skills", {})
        for sk in ("TWIST_D", "RUN_D", "DRILL_D", "BRACKET_D", "LONGNOTE_D", "HALF"):
            self.assertIn(sk, bank, f"Missing Phoenix skill category: {sk}")
            for meter, expected_tier in ((12, "LOW"), (18, "MID"), (20, "HIGH"), (24, "BOSS")):
                self.assertEqual(_level_tier_key(meter), expected_tier)
                prof = _get_phoenix_skill_profile(sk, meter)
                self.assertIsNotNone(prof, f"No profile for {sk} at meter {meter}")
                self.assertIn("transitions", prof)

        ev, tm, roles = self._make_sample_single_map(16)
        for meter in (12, 18, 22):
            for skill in ("TWIST", "RUN_STAIR", "DRILL_JACK", "BRACKET_JUMP", "LONGNOTE"):
                mp, stats = DoubleChartBuilder.build_from_single(
                    single_event_map=ev,
                    timing_map=tm,
                    total_measures=16,
                    selected_meter=meter,
                    measure_roles=roles,
                    skill_focus=skill,
                )
                ok, errs, vstats = DoubleChartBuilder.validate_chart(mp, tm, meter)
                self.assertTrue(ok, f"D{meter} {skill} errors: {errs}")
                self.assertEqual(vstats["wide_splits"], 0)
                self.assertGreater(stats["playable_notes"], 60)

        mp_hd24, stats_hd24 = HalfDoubleChartBuilder.build_from_single(
            single_event_map=ev,
            timing_map=tm,
            total_measures=16,
            selected_meter=24,
            measure_roles=roles,
            skill_focus="TWIST,RUN_STAIR",
        )
        ok_hd, errs_hd, vstats_hd = HalfDoubleChartBuilder.validate_chart(mp_hd24, tm, 24)
        self.assertTrue(ok_hd, f"HD24 errors: {errs_hd}")
        self.assertEqual(vstats_hd["wide_splits"], 0)
        self.assertTrue(all(len(r) == 6 for r in mp_hd24.values()))

    def test_coop_shoe_overhang_safety(self):
        """When P1 stands on outer wall {0,1}, P2 tap on adjacent P1_C (lane 2) must be relocated."""
        p1 = {4.0: {0: "1", 1: "1"}, 8.0: {8: "1", 9: "1"}}
        p2 = {4.0: {2: "1"}, 8.0: {7: "1"}}
        fixes = CoopX2Builder._enforce_shoe_overhang_safety(p1, p2)
        self.assertEqual(fixes, 2)
        self.assertNotIn(2, p2[4.0])
        self.assertNotIn(7, p2[8.0])

    def test_ssc_section_labels_generation(self):
        roles = ["WARMUP"] * 4 + ["RAMP"] * 4 + ["CLIMAX"] * 4 + ["BREAKDOWN"] * 2 + ["CLIMAX"] * 4 + ["ENDING"] * 2
        lbls = SSCWriter.build_section_labels(roles)
        self.assertIn("0.000000=Intro", lbls)
        self.assertIn("16.000000=Verse", lbls)
        self.assertIn("32.000000=Drop 1", lbls)
        self.assertIn("48.000000=Breakdown", lbls)
        self.assertIn("56.000000=Drop 2", lbls)
        self.assertIn("72.000000=Outro", lbls)

    def test_double_music_follow_and_hold_gap(self):
        ev, tm, roles = self._make_sample_single_map(16)
        mp, stats = DoubleChartBuilder.build_from_single(
            single_event_map=ev,
            timing_map=tm,
            total_measures=16,
            selected_meter=18,
            measure_roles=roles,
            music_follow=True,
        )
        ok, errs, vstats = DoubleChartBuilder.validate_chart(mp, tm, 18)
        self.assertTrue(ok, f"Double music_follow errors: {errs}")
        self.assertEqual(vstats["wide_splits"], 0)
        self.assertGreater(stats["playable_notes"], 60)

    def test_d24_boss_skills_richness_and_validity(self):
        """D24 must emit rich Boss Double skills (Brackets, Triples, Quads, Holds) with 0 splits."""
        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 162.0)])
        roles = ["WARMUP"] * 4 + ["RAMP"] * 4 + ["PRE_DROP"] * 4 + ["CLIMAX"] * 20
        ev = {}
        seq = [0, 2, 1, 3, 2, 4, 1, 2]
        for m, role in enumerate(roles):
            step = 0.25 if role in ("CLIMAX", "PRE_DROP") else 0.5
            for k in range(int(round(4.0 / step))):
                b = round(m * 4.0 + k * step, 4)
                r = ["0"] * 5
                r[seq[(m * 16 + k) % len(seq)]] = "1"
                ev[b] = "".join(r)
        mp, st = DoubleChartBuilder.build_from_single(
            ev, tm, len(roles), 24, roles, skill_focus="MIX", audio_duration_sec=80.0
        )
        ok, errs, vst = DoubleChartBuilder.validate_chart(mp, tm, 24)
        self.assertTrue(ok, f"D24 validation errors: {errs}")
        self.assertEqual(vst["wide_splits"], 0)
        self.assertGreaterEqual(st["brackets"], 30)
        self.assertGreaterEqual(st["triples"], 5)
        self.assertGreaterEqual(st["quads"], 1)
        self.assertGreaterEqual(st["holds"], 4)

    def test_hold_bracket_rejects_outer_split_span(self):
        """Regression test: holding lane 8 + bracketing (3, 6) has outer span 3.20 > 2.86 and must be rejected."""
        st = DoubleFootState(
            left_lane=4, right_lane=8, last_foot="R", last_time_sec=1.0,
            active_holds={8: "R"},
        )
        ok, _, _, _ = DoubleFootSolver.solve_pair_step(
            st, (3, 6), cur_time=1.25, target_meter=24, is_halfdouble=False, allow_bracket=True
        )
        self.assertFalse(ok, "Hold on 8 + bracket (3,6) exceeds MAX_JUMP_STRIDE (3.20 > 2.86)")

    def test_native_triplet_detection_and_12_row_ssc(self):
        import numpy as np
        from src.native_musicality import NativeAudioListener, ThematicPhraseEvolution

        tm = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 120.0)])
        probs = np.zeros(1200, dtype=np.float32)
        for q in range(4):
            for sub in (0.0, 1.0 / 3.0, 2.0 / 3.0):
                t_s = tm.beat_to_time(8.0 + q + sub)
                probs[int(round(t_s * 100.0))] = 0.90
        for s in range(16):
            t_s = tm.beat_to_time(12.0 + s * 0.25)
            probs[int(round(t_s * 100.0))] = 0.90

        tri_bars = NativeAudioListener.detect_triplet_measures(
            probs_100hz=probs,
            timing_map=tm,
            total_measures=6,
            intro_skip_beats=4.0,
            last_active_measure=5,
            measure_roles=["WARMUP", "RAMP", "CLIMAX", "CLIMAX", "RAMP", "ENDING"],
            selected_meter=16,
        )
        self.assertIn(2, tri_bars)
        self.assertNotIn(3, tri_bars)

        ev_map = {round(8.0 + k / 3.0, 6): ("10000" if k % 2 == 0 else "00001") for k in range(12)}
        ev_map[12.0] = "01000"
        ev_map[12.25] = "00010"
        measures = SSCWriter.build_single_measures(ev_map, 4)
        self.assertEqual(len(measures[2]), 12)
        self.assertEqual(len(measures[3]), 16)

        b_early = ThematicPhraseEvolution.lane_evolution_bonus(12, 4, 0, "STAIRCASE", "ARC_FLOW", True)
        b_late = ThematicPhraseEvolution.lane_evolution_bonus(48, 4, 0, "STAIRCASE", "ARC_FLOW", True)
        self.assertLess(b_early, 0.0)
        self.assertGreater(b_late, 0.0)

    def test_native_instrument_lock_classification(self):
        import numpy as np
        from src.native_musicality import NativeAudioListener

        stem_grid = np.zeros((16 * 12, 4), dtype=np.float32)
        stem_grid[0:64, 2] = 0.75
        stem_grid[64:128, 3] = 0.72
        stem_grid[128:192, 0] = 0.85
        roles = ["WARMUP"] * 4 + ["RAMP"] * 4 + ["CLIMAX"] * 4
        drives = [0.35] * 4 + [0.50] * 4 + [0.85] * 4
        rms = [0.40] * 4 + [0.55] * 4 + [0.85] * 4
        fmap = NativeAudioListener.analyze_phrase_instruments(12, roles, drives, rms, stem_grid=stem_grid)
        self.assertEqual(fmap[0], "VOCAL")
        self.assertEqual(fmap[1], "MELODY")
        self.assertEqual(fmap[2], "FULL_DROP")

    def test_merge_ssc_files_split_timing_sorting_and_dedup(self):
        """Merging S12 (105 BPM) + S22 (210 BPM x2) + HD18 + D20 + Co-op x2 preserves Split Timing & sorts cleanly."""
        with tempfile.TemporaryDirectory() as td:
            def _mk_chart(sub, title, mode, meter, bpm, tick_val, rows_fn):
                d = os.path.join(td, sub)
                os.makedirs(d, exist_ok=True)
                audio = os.path.join(d, "song.mp3")
                with open(audio, "wb") as fh:
                    fh.write(b"ID3DUMMY")
                tm = PiecewiseTimingMap(offset=-0.02, bpms=[(0.0, bpm)], raw_tags={"TICKCOUNTS": f"0.000000={tick_val}"})
                p = os.path.join(d, "song.ssc")
                SSCWriter.write_ssc(p, {"title": title, "artist": "Art", "music_file": "song.mp3", "meter": meter}, tm, rows_fn(), chart_mode=mode)
                return p

            p_coop = _mk_chart("c", "MySong", "coop_x2", 50, 105.0, 2, lambda: [["{110}00000000{120}"] + ["0" * 10] * 15])
            p_d20 = _mk_chart("d", "MySong", "double", 20, 210.0, 1, lambda: [["1000000000"] + ["0" * 10] * 15])
            p_s22 = _mk_chart("s22", "MySong", "single", 22, 210.0, 1, lambda: [["10000"] + ["00000"] * 15])
            p_hd18 = _mk_chart("hd18", "MySong", "halfdouble", 18, 105.0, 2, lambda: [["100000"] + ["000000"] * 15])
            p_s12 = _mk_chart("s12", "MySong", "single", 12, 105.0, 2, lambda: [["00100"] + ["00000"] * 15])

            pack_dir = os.path.join(td, "MySong_PACK")
            # Intentionally pass in scrambled order to verify arcade sorting
            out_ssc, merged = SSCWriter.merge_ssc_files([p_coop, p_d20, p_s22, p_hd18, p_s12], pack_dir, song_title="MySong")
            self.assertTrue(os.path.isfile(out_ssc))
            self.assertTrue(os.path.isfile(os.path.join(pack_dir, "MySong.mp3")))
            self.assertEqual(
                [(c["stepstype"], c["meter"]) for c in merged],
                [("pump-single", 12), ("pump-single", 22), ("pump-halfdouble", 18), ("pump-double", 20), ("pump-double-p", 50)],
            )
            # Re-parse merged SSC and verify per-chart Split Timing preserved (105 BPM vs 210 BPM)
            _, reparsed = SSCWriter.parse_ssc_charts(out_ssc)
            self.assertEqual(len(reparsed), 5)
            self.assertIn("105.000", reparsed[0]["timing_tags"]["BPMS"])
            self.assertIn("210.000", reparsed[1]["timing_tags"]["BPMS"])
            self.assertEqual(reparsed[0]["timing_tags"]["TICKCOUNTS"], "0.000000=2")
            self.assertEqual(reparsed[1]["timing_tags"]["TICKCOUNTS"], "0.000000=1")

            # Re-merge existing pack + updated D20 -> must replace D20 cleanly (still 5 charts total!)
            p_d20_new = _mk_chart("d_new", "MySong", "double", 20, 210.0, 4, lambda: [["0000100000"] + ["0" * 10] * 15])
            out_ssc2, merged2 = SSCWriter.merge_ssc_files([out_ssc, p_d20_new], pack_dir, song_title="MySong")
            self.assertEqual(len(merged2), 5)
            d20_block = [c for c in merged2 if c["stepstype"] == "pump-double" and c["meter"] == 20][0]
            self.assertEqual(d20_block["timing_tags"]["TICKCOUNTS"], "0.000000=4")


if __name__ == "__main__":
    unittest.main()
