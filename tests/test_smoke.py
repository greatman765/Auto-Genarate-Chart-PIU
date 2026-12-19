import json
import math
import os
import struct
import sys
import wave

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)


def create_synthetic_wav(file_path: str, duration: float = 6.0, freq: float = 440.0, sr: int = 22050):
    """Tạo wav sine đơn giản để chạy smoke test mà không cần asset âm thanh ngoài."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    num_samples = int(duration * sr)
    with wave.open(file_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        frames = bytearray()
        for i in range(num_samples):
            val = int(math.sin(2.0 * math.pi * freq * (i / sr)) * 16383.0)
            frames.extend(struct.pack("<h", val))
        wav_file.writeframes(frames)


def test_smoke():
    # 1) Kiểm tra cấu hình level profiles S10..S23 (Pump-Single).
    profiles_path = os.path.join(ROOT_DIR, "assets", "config", "level_profiles.json")
    assert os.path.exists(profiles_path), "level_profiles.json not found."
    with open(profiles_path, "r", encoding="utf-8") as f:
        profiles = json.load(f)
    for lvl in range(10, 24):
        key = f"S{lvl}"
        assert key in profiles, f"Missing profile {key}"

    # 2) Import đúng API hiện tại (không dùng app / TimingMap cũ).
    from src.audio_analysis import AudioAnalyzer
    from src.timing import PiecewiseTimingMap
    from src.section_planner import SectionPlanner
    from src.pattern_parser import PatternParser
    from src.foot_validator import FootFlowValidator
    from src.pattern_selector import PatternSelector, PatternSelectionError
    from src.foot_state import FootState
    from src.hold_validator import HoldValidator
    from src.chart_validator import ChartValidator
    from src.ssc_writer import SSCWriter
    from src.gui import PumpChartGenGUI

    # 3) map_pattern_category (fix số 2 ở GUI).
    assert PumpChartGenGUI.map_pattern_category("Extracted-Runs.ini") == "Runs"
    assert PumpChartGenGUI.map_pattern_category("Extracted-Brackets.ini") == "Brackets"
    assert PumpChartGenGUI.map_pattern_category("unknown.ini") == "Runs"

    # 4) Âm thanh tổng hợp -> analyze -> SectionPlanner (kiểm chứng fix onset_profile).
    test_wav = os.path.join(ROOT_DIR, "output", "test_cache", "smoke_synth.wav")
    create_synthetic_wav(test_wav, duration=6.0, sr=22050)

    analyzer = AudioAnalyzer(target_sr=22050)
    features = analyzer.analyze(test_wav, target_bpm=120.0)

    timing_map = PiecewiseTimingMap(offset=0.0, bpms=[(0.0, 120.0)])
    total_beats = timing_map.time_to_beat(features.duration)

    sections = SectionPlanner(block_size_beats=4.0).plan_sections(
        total_beats, 0.0, timing_map, features
    )
    assert sections, "SectionPlanner trả về rỗng."
    valid_roles = {"intro", "outro", "break", "recovery", "chorus", "build", "verse"}
    for block in sections:
        assert block.role in valid_roles, f"Role không hợp lệ: {block.role}"
        assert block.onset_density >= 0.0, "onset_density âm."

    # 5) FootFlowValidator.evaluate_pattern trên pattern thật (kiểm chứng fix count/NPS).
    patterns_dir = os.path.join(ROOT_DIR, "assets", "patterns")
    assert os.path.isdir(patterns_dir), "assets/patterns not found."
    real_patterns = PatternParser.parse_ini_file(os.path.join(patterns_dir, "Extracted-Runs.ini"))
    assert real_patterns, "Không đọc được pattern thật từ Extracted-Runs.ini."

    foot_val = FootFlowValidator()
    ok, score, reason = foot_val.evaluate_pattern(
        real_patterns[0], level=12, allow_twists=True, allow_brackets=True,
        allow_hold_conflicts=False, active_holds={}
    )
    assert ok and score > 0.0, f"FootFlowValidator từ chối pattern thật: {reason}, score={score}"

    # 6) Sinh vài slot 2 beat bằng PatternSelector.solve_sub_pattern -> event_map.
    selector = PatternSelector(patterns_dir)
    assert selector.loaded_patterns, "PatternSelector không nạp được pattern nào."

    state = FootState()
    state.reset_initial(initial_time=timing_map.beat_to_time(0.0))
    target_meter = 12
    event_map = {}

    for slot in range(4):
        start_beat = float(slot * 2)
        try:
            pat, state, trace = selector.solve_sub_pattern(
                current_state=state,
                start_beat=start_beat,
                target_duration=2.0,
                timing_map=timing_map,
                target_meter=target_meter,
                required_categories=["Runs", "Stairs"],
                energy_level=0.6,
                preferred_grid="1/8",
            )
        except PatternSelectionError as exc:
            # Slot không tìm được ứng viên hợp lệ -> bỏ qua, thử slot sau.
            print(f"[smoke] Bỏ qua slot beat {start_beat}: {exc}")
            continue

        for ev in trace:
            b = round(float(ev.beat) * 4.0) / 4.0
            if b < 0.0 or b >= total_beats:
                continue
            if b in event_map:
                # Beat này đã có nốt -> bỏ row mới.
                continue
            row = ev.row
            if len(row) != 5 or not any(c in ('1', '2', '3') for c in row):
                continue
            event_map[b] = row

    assert event_map, "Không có nốt nào được sinh ra từ solve_sub_pattern."

    # 7) Validate hold + chart (chỉ pump-single).
    holds_ok, hold_errors = HoldValidator.validate_event_map_holds(event_map)
    assert holds_ok, f"Hold validation errors: {hold_errors}"

    chart_ok, chart_errors, stats = ChartValidator.validate_full_chart(
        event_map, timing_map=timing_map, target_meter=target_meter
    )
    assert chart_ok, f"Chart validation errors: {chart_errors}"

    # 8) Dựng measures 16 dòng/measure rồi ghi SSC.
    total_measures = int(math.ceil(total_beats / 4.0))
    measures = [["00000" for _ in range(16)] for _ in range(total_measures)]
    for b, row in event_map.items():
        m_idx = int(b // 4.0)
        r_idx = int(round((b % 4.0) / 0.25))
        if 0 <= m_idx < total_measures and 0 <= r_idx < 16:
            measures[m_idx][r_idx] = row

    out_ssc = os.path.join(ROOT_DIR, "output", "test_cache", "smoke_test.ssc")
    os.makedirs(os.path.dirname(out_ssc), exist_ok=True)
    meta = {
        "title": "SmokeTest",
        "artist": "SmokeArtist",
        "stepmaker": "PumpChartGen",
        "music_file": "smoke_synth.wav",
        "meter": target_meter,
        "chart_name": "SmokeTest_S12",
    }
    SSCWriter.write_ssc(out_ssc, meta, timing_map, measures)
    assert os.path.exists(out_ssc), "SSC output file was not written."

    total_notes = int(stats["playable_notes"])
    print(f"[SMOKE TEST PASSED] Valid notes: {total_notes}, SSC: {out_ssc}")


if __name__ == "__main__":
    test_smoke()
