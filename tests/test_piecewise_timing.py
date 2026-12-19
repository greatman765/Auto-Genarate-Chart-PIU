import os
import sys
import math

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.timing import PiecewiseTimingMap, BPMPoint


def test_piecewise_timing_conversions():
    # Giả lập một Megamix đổi tempo:
    # 0.0 -> 64.0: 150 BPM (Audio time: 2.0s -> 27.6s)
    # 64.0 -> 128.0: 180 BPM
    # 128.0+: 200 BPM
    offset = -2.0  # Beat 0 tại 2.0s
    bpms = [
        (0.0, 150.0),
        (64.0, 180.0),
        (128.0, 200.0)
    ]
    tmap = PiecewiseTimingMap(offset=offset, bpms=bpms)

    # 1. Kiểm tra tại mốc beat 0.0
    t0 = tmap.beat_to_time(0.0)
    assert math.isclose(t0, 2.0, abs_tol=1e-5), f"Lỗi tại beat 0: {t0} != 2.0"
    assert math.isclose(tmap.time_to_beat(2.0), 0.0, abs_tol=1e-5)

    # 2. Kiểm tra trước và sau mốc đổi BPM thứ nhất (beat 64.0)
    # Đoạn 1: 64 beats tại 150 BPM = 64 * (60/150) = 25.6s. Thời điểm mốc là 2.0 + 25.6 = 27.6s
    t_boundary_1 = 2.0 + 25.6
    assert math.isclose(tmap.beat_to_time(64.0), t_boundary_1, abs_tol=1e-5)

    # Trước mốc 64.0 (beat 63.9)
    t_before = tmap.beat_to_time(63.9)
    assert t_before < t_boundary_1
    b_before = tmap.time_to_beat(t_before)
    assert math.isclose(b_before, 63.9, abs_tol=1e-5)

    # Sau mốc 64.0 (beat 64.1)
    t_after = tmap.beat_to_time(64.1)
    assert t_after > t_boundary_1
    b_after = tmap.time_to_beat(t_after)
    assert math.isclose(b_after, 64.1, abs_tol=1e-5)

    # 3. Kiểm tra trước và sau mốc đổi BPM thứ hai (beat 128.0)
    # Đoạn 2: 64 beats tại 180 BPM = 64 * (60/180) = 21.333333s. Thời điểm mốc là 27.6 + 21.333333 = 48.933333s
    t_boundary_2 = t_boundary_1 + (64.0 * 60.0 / 180.0)
    assert math.isclose(tmap.beat_to_time(128.0), t_boundary_2, abs_tol=1e-5)

    t_before2 = tmap.beat_to_time(127.99)
    assert math.isclose(tmap.time_to_beat(t_before2), 127.99, abs_tol=1e-5)

    t_after2 = tmap.beat_to_time(128.01)
    assert math.isclose(tmap.time_to_beat(t_after2), 128.01, abs_tol=1e-5)

    # 4. Kiểm tra Round-trip ngẫu nhiên qua các đoạn
    test_beats = [-5.0, 0.0, 16.0, 63.999, 64.0, 64.001, 100.5, 127.999, 128.0, 150.25, 300.0]
    for b in test_beats:
        t = tmap.beat_to_time(b)
        recovered_b = tmap.time_to_beat(t)
        assert math.isclose(recovered_b, b, abs_tol=1e-5), f"Lỗi Round-trip tại beat {b}: Ra {recovered_b}"

    # 5. Kiểm tra khoảng cách an toàn tới BPM boundary
    assert math.isclose(tmap.get_max_safe_beats_until_boundary(30.0), 34.0, abs_tol=1e-5)
    assert math.isclose(tmap.get_max_safe_beats_until_boundary(64.0), 64.0, abs_tol=1e-5)

    print("[PIECEWISE TIMING TEST PASSED] Đã vượt qua 100% các bài test round-trip và boundary.")


def test_ddc_multiscale_mel_and_offset():
    import numpy as np
    from src.audio_analysis import AudioAnalyzer

    sr = 22050
    duration = 4.0
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    # Tổng hợp nhịp Kick đều 120 BPM (0.5s mỗi beat), beat đầu tiên tại t = 0.20s
    y = np.zeros_like(t)
    for k in range(int(duration / 0.5)):
        kick_t = 0.20 + k * 0.5
        idx = int(kick_t * sr)
        if idx < len(y):
            # Cú kick 60Hz suy giảm
            kick_len = int(0.08 * sr)
            env = np.exp(-40.0 * np.linspace(0, 0.08, kick_len))
            sine = np.sin(2 * np.pi * 60.0 * np.linspace(0, 0.08, kick_len))
            y[idx:idx + kick_len] += env * sine

    analyzer = AudioAnalyzer(target_sr=sr)
    onset_env, kick_flux, fr = analyzer.extract_ddc_multiscale_mel(y, hop_length=256)
    assert len(onset_env) == len(kick_flux), "Độ dài Onset và Kick flux không khớp."
    assert np.max(kick_flux) > 0.5, "Không phát hiện được năng lượng Kick flux."

    det_bpm, best_offset = analyzer.detect_bpm_and_offset(y, "synth_kick.wav", target_bpm=120.0)
    # Với kick đầu ở 0.20s, beat 0 tại t=0.20s -> offset quanh -0.20s (-0.015s lag = -0.215s)
    assert -0.26 <= best_offset <= -0.16, f"Offset tính ra ngoài dải mong đợi: {best_offset}"
    print(f"[DDC TIMING TEST PASSED] BPM: {det_bpm}, Offset khóa Kick: {best_offset:.4f}s")


if __name__ == "__main__":
    test_piecewise_timing_conversions()
    test_ddc_multiscale_mel_and_offset()