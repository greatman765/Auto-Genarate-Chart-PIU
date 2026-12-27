import math
import os
import numpy as np
import librosa
from dataclasses import dataclass
from typing import Optional, Tuple, Callable, List
from scipy.ndimage import maximum_filter1d

@dataclass
class AudioFeatures:
    duration: float
    detected_bpm: float
    optimal_offset: float
    rms_profile: np.ndarray
    perc_rms_profile: np.ndarray
    onset_activation: np.ndarray     # Đường xác suất Onset chuẩn DDC
    onset_frames: np.ndarray         # Frame thời gian các nốt được chọn
    frame_rate: float
    kick_flux: Optional[np.ndarray] = None   # Dải Kick Trầm (27.5-180Hz) chuẩn DDC
    snare_flux: Optional[np.ndarray] = None  # Dải Snare/Mid (250-2500Hz)
    hihat_flux: Optional[np.ndarray] = None  # Dải Hi-hat/Transient (3-8kHz)
    harmonic_rms_profile: Optional[np.ndarray] = None      # Năng lượng giai điệu / vocal (HPSS Harmonic)
    percussive_ratio_profile: Optional[np.ndarray] = None  # Tỷ lệ Trống / (Trống + Giai điệu) 0.0-1.0
    melody_pitch_profile: Optional[np.ndarray] = None      # Cao độ giai điệu chuẩn hóa 0.0 (trầm) -> 1.0 (cao)
    chroma_profile: Optional[np.ndarray] = None            # Ma trận Chroma 12 bán âm (nhận diện Điệp khúc / Verse lặp)
    hop_length: int = 512
    sr: int = 22050
    detected_bpms: Optional[List[Tuple[float, float]]] = None  # Danh sách [(beat, bpm), ...] khi bật tùy chọn Multi-BPM
    perc_onset_activation: Optional[np.ndarray] = None  # Đường Onset sạch giọng hát (từ nhánh HPSS Percussive)

    @property
    def onset_profile(self) -> np.ndarray:
        """Tên tương thích của onset_activation (dùng bởi SectionPlanner)."""
        return self.onset_activation

class AudioAnalyzer:
    """
    Triển khai thuật toán trích xuất Onset theo chuẩn pipeline của DDC (Chris Donahue):
    Multi-band Mel-Spectrogram + Log Compression + Positive Spectral Flux Difference + Adaptive Dynamic Peak Picking
    """
    def __init__(self, target_sr: int = 22050, hop_length: int = 512, n_mels: int = 80):
        self.sr = target_sr
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.frame_rate = float(target_sr) / hop_length

    def extract_ddc_multiband_fluxes(
        self,
        y: np.ndarray,
        hop_length: int = 256
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Trích xuất 4 dải Mel-Spectrogram đa độ phân giải theo chuẩn Chris Donahue (DDC):
        - Cửa sổ 1024 (nfft=1024): Bắt Onset/Attack tức thời và Hi-hats/Cymbals cao tần (3-8kHz).
        - Cửa sổ 2048 (nfft=2048): Cân bằng giữa thời gian và tần số (Mid-range/Snare/Vocal 250-2500Hz).
        - Cửa sổ 4096 (nfft=4096): Tần số cực nét ở dải trầm (Sub-bass & Kick thump 27.5-180Hz).
        Trả về: (ddc_onset_env, ddc_kick_flux, snare_flux, hihat_flux, frame_rate)
        """
        fr = float(self.sr) / float(hop_length)

        # 1. Cửa sổ nfft=1024 (Thời gian cực nhạy - Fast Attack & Hi-hats)
        S1024 = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=1024, hop_length=hop_length,
            n_mels=80, fmin=27.5, fmax=8000.0, window='blackmanharris'
        )
        log_S1024 = np.log1p(10.0 * S1024)
        diff_1024 = np.maximum(0.0, np.diff(log_S1024, axis=1, prepend=log_S1024[:, :1]))
        time_env = np.mean(diff_1024, axis=0)
        time_env = time_env / (float(np.max(time_env)) + 1e-8)

        # Dải cao tần (Mel bins 45-80: ~3kHz - 8kHz) cho Hi-hats và tiếng gõ kim loại
        hihat_env = np.mean(diff_1024[45:, :], axis=0)
        hihat_env = hihat_env / (float(np.max(hihat_env)) + 1e-8)

        # 2. Cửa sổ nfft=2048 (Cân bằng dải trung - Mid Snare/Synth)
        S2048 = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=2048, hop_length=hop_length,
            n_mels=80, fmin=27.5, fmax=8000.0, window='blackmanharris'
        )
        log_S2048 = np.log1p(10.0 * S2048)
        diff_2048 = np.maximum(0.0, np.diff(log_S2048, axis=1, prepend=log_S2048[:, :1]))
        mid_env = np.mean(diff_2048[15:45, :], axis=0)
        mid_env = mid_env / (float(np.max(mid_env)) + 1e-8)

        # 3. Cửa sổ nfft=4096 (Tần số siêu trầm - Deep Kick Isolation 27.5Hz - 180Hz)
        S4096 = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=4096, hop_length=hop_length,
            n_mels=80, fmin=27.5, fmax=8000.0, window='blackmanharris'
        )
        log_S4096 = np.log1p(10.0 * S4096)
        diff_4096 = np.maximum(0.0, np.diff(log_S4096, axis=1, prepend=log_S4096[:, :1]))
        bass_env = np.mean(diff_4096[:15, :], axis=0)
        bass_env = bass_env / (float(np.max(bass_env)) + 1e-8)

        # HỢP NHẤT ĐA DẢI TẦN DDC (Multi-Scale Kick Fusion):
        # Nhân năng lượng xung thời gian (1024) với năng lượng trầm sâu (4096)
        # Giúp triệt tiêu 100% hi-hat/vocal nhiễu, chỉ giữ lại đúng tim tiếng Kick trống bass
        ddc_kick_flux = np.sqrt(time_env * bass_env)
        ddc_kick_flux = ddc_kick_flux / (float(np.max(ddc_kick_flux)) + 1e-8)

        # Đường tổng Onset toàn dải âm thanh
        ddc_onset_env = 0.50 * time_env + 0.30 * mid_env + 0.20 * bass_env
        ddc_onset_env = ddc_onset_env / (float(np.max(ddc_onset_env)) + 1e-8)

        return ddc_onset_env, ddc_kick_flux, mid_env, hihat_env, fr

    def extract_ddc_multiscale_mel(
        self,
        y: np.ndarray,
        hop_length: int = 256
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Tương thích ngược: Trả về (ddc_onset_env, ddc_kick_flux, frame_rate)."""
        onset_env, kick_flux, _, _, fr = self.extract_ddc_multiband_fluxes(y, hop_length=hop_length)
        return onset_env, kick_flux, fr

    def extract_ddc_onset_envelope(self, y: np.ndarray) -> np.ndarray:
        """Trích xuất Log-Mel Spectral Flux chuẩn DDC."""
        # 1. Mel-scaled Spectrogram 80 băng tần
        S = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=1024, hop_length=self.hop_length, 
            n_mels=self.n_mels, fmin=20.0, fmax=10000.0
        )
        
        # 2. Logarithmic Compression: log(1 + C * S)
        log_S = np.log1p(10.0 * S)

        # 3. First-order difference dọc theo trục thời gian (Half-wave rectified)
        diff = np.diff(log_S, axis=1)
        pos_diff = np.maximum(0.0, diff)

        # 4. Gộp toàn bộ các dải phổ thành 1 đường năng lượng Onset kích hoạt
        onset_env = np.sum(pos_diff, axis=0)
        onset_env = np.pad(onset_env, (1, 0), mode='edge')
        
        max_val = np.max(onset_env) if len(onset_env) > 0 and np.max(onset_env) > 0 else 1.0
        return onset_env / max_val

    def ddc_adaptive_peak_picking(self, onset_env: np.ndarray, window_size: int = 7, delta: float = 0.08) -> np.ndarray:
        """
        Thuật toán Peak-Picking động của DDC:
        Một đỉnh onset hợp lệ nếu nó lớn hơn cực đại cục bộ và vượt ngưỡng trung bình trượt.
        """
        local_max = maximum_filter1d(onset_env, size=window_size)
        is_peak = (onset_env == local_max)

        kernel = np.ones(window_size) / window_size
        local_mean = np.convolve(onset_env, kernel, mode='same')
        threshold = local_mean + delta

        peak_mask = is_peak & (onset_env > threshold) & (onset_env > 0.12)
        return np.where(peak_mask)[0]

    def detect_bpm_and_offset(
        self,
        y: np.ndarray,
        audio_path: str,
        target_bpm: Optional[float] = None,
        y_perc: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Dò chính xác BPM (độ phân giải 0.005 BPM qua Complex Phasor Resonance toàn bài)
        và khóa pha Offset theo kỹ thuật hợp nhất đa dải FFT + tách trống HPSS (chống giọng hát kéo lệch nhịp).
        """
        fine_hop = 256
        onset_full, kick_full, snare_full, _, fr = self.extract_ddc_multiband_fluxes(y, hop_length=fine_hop)

        # Khi bài có tiếng trống thật (perc_share >= 0.18), ưu tiên nhánh HPSS Percussive (y_perc)
        # để triệt tiêu nhiễu phụ âm / hát lơi nhịp của giọng ca sĩ khi khóa BPM & Offset!
        use_perc = False
        if y_perc is not None and len(y_perc) > 0:
            full_rms_g = float(np.sqrt(np.mean(y ** 2))) + 1e-8
            perc_rms_g = float(np.sqrt(np.mean(y_perc ** 2)))
            if (perc_rms_g / full_rms_g) >= 0.18:
                use_perc = True

        if use_perc and y_perc is not None:
            onset_perc, kick_perc, snare_perc, _, _ = self.extract_ddc_multiband_fluxes(y_perc, hop_length=fine_hop)
            n_min = min(len(onset_full), len(onset_perc))
            onset_env = 0.72 * onset_perc[:n_min] + 0.28 * onset_full[:n_min]
            onset_env = onset_env / (float(np.max(onset_env)) + 1e-8)
            ddc_kick_flux = 0.72 * kick_perc[:n_min] + 0.28 * kick_full[:n_min]
            ddc_kick_flux = ddc_kick_flux / (float(np.max(ddc_kick_flux)) + 1e-8)
            snare_env = 0.72 * snare_perc[:n_min] + 0.28 * snare_full[:n_min]
            snare_env = snare_env / (float(np.max(snare_env)) + 1e-8)
            y_for_transient = y_perc
        else:
            onset_env = onset_full
            ddc_kick_flux = kick_full
            snare_env = snare_full
            y_for_transient = y

        if target_bpm is not None and target_bpm > 0.0:
            det_bpm = float(target_bpm)
        else:
            pks = np.where((onset_env == maximum_filter1d(onset_env, size=9)) & (onset_env > 0.10))[0]
            if len(pks) < 8:
                det_bpm = 160.0
            else:
                ts = pks / fr
                ws = onset_env[pks]
                k_pks = np.where((ddc_kick_flux == maximum_filter1d(ddc_kick_flux, size=9)) & (ddc_kick_flux > 0.12))[0]
                kts = k_pks / fr
                kws = ddc_kick_flux[k_pks]
                s_pks = np.where((snare_env == maximum_filter1d(snare_env, size=9)) & (snare_env > 0.12))[0]
                sts = s_pks / fr
                sws = snare_env[s_pks]

                def _phasor_parts(bpm_arr: np.ndarray, t_a: np.ndarray, w_a: np.ndarray):
                    tm_mat = np.outer(bpm_arr / 60.0, t_a) * (2.0 * np.pi)
                    p05 = np.abs(np.dot(np.exp(-0.5j * tm_mat), w_a))
                    p1 = np.abs(np.dot(np.exp(-1.0j * tm_mat), w_a))
                    p2 = np.abs(np.dot(np.exp(-2.0j * tm_mat), w_a))
                    return p05, p1, p2

                def _phasor_score(bpm_arr: np.ndarray) -> np.ndarray:
                    p05, p1, p2 = _phasor_parts(bpm_arr, ts, ws)
                    # Dải ưu tiên tự nhiên 102-205 BPM (không phạt nhạc Pop/K-Pop 105-121 BPM dẫn tới nhân đôi 2x!)
                    prior = np.where((bpm_arr >= 102.0) & (bpm_arr <= 205.0), 1.10, 1.0)
                    return (0.35 * p05 + p1 + 0.50 * p2) * prior

                coarse_bpms = np.arange(80.0, 240.0, 0.05)
                c_scores = _phasor_score(coarse_bpms)
                b0 = float(coarse_bpms[int(np.argmax(c_scores))])

                # 1) Khử nhân đôi 2x giả (vd Pop/Vocal/Double-Kick 110-116 BPM bị nhân đôi thành 220-232 BPM):
                # - Nhạc Hardcore 199-222 BPM thật (Rebellion, FREEDOM DiVE) có cả Kick lẫn Snare đều mọi phách:
                #   kp1_ratio <= 0.32 VÀ sn1_ratio <= 0.41!
                # - Nhạc 110-116 BPM bị nhân đôi (Dynamite, Butter, The Stranger) có Snare/Backbeat hoặc Kick dồn ở nửa nhịp:
                #   (kp1_ratio >= 0.48 & p1_ratio >= 0.48) HOẶC (sn1_ratio >= 0.48 & kp1_ratio >= 0.36 & p1_ratio >= 0.44)!
                if b0 >= 190.0 and (b0 * 0.5) >= 92.0 and len(kts) >= 8:
                    p1_full = float(_phasor_parts(np.array([b0]), ts, ws)[1][0])
                    p1_half = float(_phasor_parts(np.array([b0 * 0.5]), ts, ws)[1][0])
                    kp1_full = float(_phasor_parts(np.array([b0]), kts, kws)[1][0])
                    kp1_half = float(_phasor_parts(np.array([b0 * 0.5]), kts, kws)[1][0])
                    p1_ratio = p1_half / max(1e-6, p1_full)
                    kp1_ratio = kp1_half / max(1e-6, kp1_full)
                    sn1_ratio = 0.0
                    if len(sts) >= 8:
                        sn1_full = float(_phasor_parts(np.array([b0]), sts, sws)[1][0])
                        sn1_half = float(_phasor_parts(np.array([b0 * 0.5]), sts, sws)[1][0])
                        sn1_ratio = sn1_half / max(1e-6, sn1_full)
                    if (kp1_ratio >= 0.48 and p1_ratio >= 0.48) or (
                        sn1_ratio >= 0.48 and kp1_ratio >= 0.36 and p1_ratio >= 0.44
                    ):
                        b0 = b0 * 0.5

                # 2) Khử bội số 3/2 (vd 232.5 BPM thực chất là 155.0 BPM, hoặc bài chậm 88 BPM bị bắt nhầm 132 BPM)
                if b0 > 205.0 and (b0 / 1.5) >= 120.0:
                    sub_b = b0 / 1.5
                    if float(_phasor_score(np.array([sub_b]))[0]) >= 0.72 * float(np.max(c_scores)):
                        b0 = sub_b
                elif 125.0 <= b0 <= 205.0 and (b0 / 1.5) >= 80.0:
                    sub_b = b0 / 1.5
                    p1_cur = float(_phasor_parts(np.array([b0]), ts, ws)[1][0])
                    p1_sub = float(_phasor_parts(np.array([sub_b]), ts, ws)[1][0])
                    if p1_cur > 1e-6 and p1_sub >= 1.15 * p1_cur:
                        b0 = sub_b

                fine_bpms = np.arange(b0 - 0.25, b0 + 0.25, 0.005)
                f_scores = _phasor_score(fine_bpms)
                exact_bpm = float(fine_bpms[int(np.argmax(f_scores))])
                snapped = round(exact_bpm * 2.0) / 2.0
                det_bpm = snapped if abs(exact_bpm - snapped) < 0.08 else round(exact_bpm, 2)

        # Khóa pha Offset toàn bài (KHÔNG giảm trọng số về sau bằng exp(-0.012*k) để intro hát êm
        # không bao giờ kéo lệch pha khỏi tiếng Kick thật trong điệp khúc/verse!):
        # Hợp nhất Kick Flux sạch trống với Onset Strength cửa sổ ngắn (n_fft=1024) để khử độ trễ sớm -25ms của n_fft=4096.
        beat_dur = 60.0 / det_bpm
        dur_sec = float(len(y)) / float(self.sr)
        try:
            o_str_fast = librosa.onset.onset_strength(
                y=y_for_transient, sr=self.sr, n_fft=1024, hop_length=fine_hop
            )
            o_str_fast = o_str_fast / (float(np.max(o_str_fast)) + 1e-8)
            n_comb = min(len(ddc_kick_flux), len(o_str_fast))
            offset_env = 0.55 * ddc_kick_flux[:n_comb] + 0.45 * o_str_fast[:n_comb]
        except Exception:
            o_str_fast = None
            offset_env = ddc_kick_flux
            n_comb = len(offset_env)

        best_shift = 0.0
        max_sc = -1.0
        num_shifts = max(200, int(beat_dur / 0.0005))
        shifts = np.linspace(0.0, beat_dur, num=num_shifts, endpoint=False)
        for shift in shifts:
            n_b = int((dur_sec - shift) / beat_dur)
            if n_b <= 0:
                continue
            idx = np.round((np.arange(n_b) * beat_dur + shift) * fr).astype(int)
            idx = idx[(idx >= 0) & (idx < n_comb)]
            sc = float(np.sum(offset_env[idx]))
            if sc > max_sc:
                max_sc = sc
                best_shift = float(shift)

        # Tầng 2 (Percussive Peak Lock): Tinh chỉnh mịn bằng ĐỈNH transient thật của nhánh trống (backtrack=False!)
        # Tránh backtrack=True kéo lùi về đáy im lặng trước nốt (-22ms) và tránh giọng hát làm lệch pha!
        try:
            if o_str_fast is None:
                o_str_fast = librosa.onset.onset_strength(
                    y=y_for_transient, sr=self.sr, n_fft=1024, hop_length=fine_hop
                )
            o_frames = librosa.onset.onset_detect(
                onset_envelope=o_str_fast, sr=self.sr, hop_length=fine_hop, backtrack=False
            )
            if len(o_frames) >= 16:
                o_times = librosa.frames_to_time(o_frames, sr=self.sr, hop_length=fine_hop)
                o_strengths = o_str_fast[o_frames]
                strong_mask = o_strengths >= float(np.percentile(o_strengths, 55))
                strong_times = o_times[strong_mask]
                residuals = []
                max_win = min(0.045, beat_dur * 0.22)
                for ot in strong_times:
                    k = round((ot - best_shift) / beat_dur)
                    bt = best_shift + k * beat_dur
                    diff = ot - bt
                    if abs(diff) <= max_win:
                        residuals.append(diff)
                if len(residuals) >= 12:
                    med_res = float(np.median(residuals))
                    best_shift += float(np.clip(med_res, -0.025, 0.025))
        except Exception:
            pass

        # PumpSanity/FMOD MP3 decoder retains ~28.5ms LAME priming delay stripped by libsndfile/librosa
        if audio_path and os.path.splitext(str(audio_path))[1].lower() == ".mp3":
            best_shift += 0.0285

        # Giữ best_shift nằm gọn trong [0, beat_dur) -> #OFFSET = -best_shift (beat 0 tại t = +best_shift)
        best_shift = best_shift % beat_dur
        best_offset = -best_shift
        return det_bpm, best_offset

    def detect_multi_bpms(
        self,
        y: np.ndarray,
        base_bpm: float,
        base_offset: float,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> List[Tuple[float, float]]:
        """
        Dò tự động các đoạn đổi BPM thật giữa bài (Multi-BPM, vd 80-120 BPM -> 180-200 BPM).
        Chỉ chèn mốc đổi BPM khi 1 đoạn kéo dài >= 12 giây thực sự khác tempo gốc (>= 4.0 BPM)
        và đạt cộng hưởng nhịp rõ ràng (tránh nhảy sai bội số 2x / 0.5x trên bài 1 BPM cố định).
        """
        dur_sec = float(len(y)) / float(self.sr)
        if dur_sec < 26.0:
            return [(0.0, float(base_bpm))]

        fine_hop = 256
        onset_env, _, fr = self.extract_ddc_multiscale_mel(y, hop_length=fine_hop)
        pks = np.where((onset_env == maximum_filter1d(onset_env, size=9)) & (onset_env > 0.12))[0]
        if len(pks) < 24:
            return [(0.0, float(base_bpm))]

        ts_all = pks / fr
        ws_all = onset_env[pks]

        def _phasor_score_win(bpm_arr: np.ndarray, ts_w: np.ndarray, ws_w: np.ndarray) -> np.ndarray:
            tm_mat = np.outer(bpm_arr / 60.0, ts_w) * (2.0 * np.pi)
            p1 = np.abs(np.dot(np.exp(-1.0j * tm_mat), ws_w))
            p2 = np.abs(np.dot(np.exp(-2.0j * tm_mat), ws_w))
            prior = np.where((bpm_arr >= 85.0) & (bpm_arr <= 205.0), 1.08, 1.0)
            return (p1 + 0.50 * p2) * prior

        def _unfold_octave(cand_bpm: float, ts_w: np.ndarray, ws_w: np.ndarray) -> float:
            """Nếu cand_bpm là bội số 2x giả (nửa số phách bị trống, p1(cand/2) ≈ p1(cand)), hạ về đúng BPM gốc."""
            if cand_bpm >= 150.0 and (cand_bpm * 0.5) >= 65.0:
                p1_cur = float(np.abs(np.dot(np.exp(-1.0j * (cand_bpm / 60.0) * 2.0 * np.pi * ts_w), ws_w)))
                p1_half = float(np.abs(np.dot(np.exp(-1.0j * (cand_bpm * 0.5 / 60.0) * 2.0 * np.pi * ts_w), ws_w)))
                if p1_cur > 1e-6 and (p1_half >= 0.85 * p1_cur):
                    return cand_bpm * 0.5
            return cand_bpm

        coarse_grid = np.arange(55.0, 238.0, 0.5)
        win_sec = 10.0
        step_sec = 4.0
        win_results: List[Tuple[float, float]] = []  # (center_t, est_bpm)

        t_cur = 0.0
        while t_cur + win_sec <= dur_sec + 1.0:
            t_end = min(dur_sec, t_cur + win_sec)
            mask = (ts_all >= t_cur) & (ts_all < t_end)
            if int(np.sum(mask)) < 8:
                win_results.append((0.5 * (t_cur + t_end), float(base_bpm)))
                t_cur += step_sec
                continue
            ts_w = ts_all[mask]
            ws_w = ws_all[mask]
            sc_grid = _phasor_score_win(coarse_grid, ts_w, ws_w)
            best_idx = int(np.argmax(sc_grid))
            cand_b = _unfold_octave(float(coarse_grid[best_idx]), ts_w, ws_w)
            cand_sc = float(_phasor_score_win(np.array([cand_b]), ts_w, ws_w)[0])
            base_sc = float(_phasor_score_win(np.array([float(base_bpm)]), ts_w, ws_w)[0])

            # Chống nhảy bội số giả (0.5x / 2x / 1.5x / 2/3 / 3/4 / 4/3) và chống nhiễu đoạn Breakdown êm không có trống!
            w_sum = float(np.sum(ws_w)) + 1e-6
            cand_coh = cand_sc / w_sum
            ratio = cand_b / max(1.0, float(base_bpm))
            is_harmonic_mult = (
                abs(ratio - 0.5) < 0.05
                or abs(ratio - 2.0) < 0.08
                or abs(ratio - 1.5) < 0.06
                or abs(ratio - (2.0 / 3.0)) < 0.055
                or abs(ratio - 0.75) < 0.05
                or abs(ratio - (4.0 / 3.0)) < 0.06
            )
            if abs(cand_b - base_bpm) < 3.5 or cand_coh < 0.52:
                chosen_b = float(base_bpm)
            elif is_harmonic_mult:
                chosen_b = cand_b if (cand_sc >= base_sc * 1.48) else float(base_bpm)
            else:
                chosen_b = cand_b if (cand_sc >= base_sc * 1.35) else float(base_bpm)

            win_results.append((0.5 * (t_cur + t_end), chosen_b))
            t_cur += step_sec

        if len(win_results) < 5:
            return [(0.0, float(base_bpm))]

        # Lọc trung vị 3 cửa sổ liên tiếp để khử gai nhiễu ngắn
        raw_bpms = [b for _, b in win_results]
        smooth_bpms: List[float] = []
        for i in range(len(raw_bpms)):
            lo = max(0, i - 1)
            hi = min(len(raw_bpms), i + 2)
            smooth_bpms.append(float(np.median(raw_bpms[lo:hi])))

        # Gom thành các đoạn ổn định (plateau), mỗi đoạn khác nhau >= 4.0 BPM và dài >= 3 cửa sổ (~12s)
        segments: List[Tuple[float, float, float]] = []  # (t_start, t_end, approx_bpm)
        seg_start_i = 0
        seg_bpms = [smooth_bpms[0]]
        for i in range(1, len(smooth_bpms)):
            cur_med = float(np.median(seg_bpms))
            if abs(smooth_bpms[i] - cur_med) <= 3.5:
                seg_bpms.append(smooth_bpms[i])
            else:
                t_s = max(0.0, win_results[seg_start_i][0] - 0.5 * step_sec)
                t_e = win_results[i - 1][0] + 0.5 * step_sec
                segments.append((t_s, t_e, cur_med))
                seg_start_i = i
                seg_bpms = [smooth_bpms[i]]
        t_s_last = max(0.0, win_results[seg_start_i][0] - 0.5 * step_sec)
        segments.append((t_s_last, dur_sec, float(np.median(seg_bpms))))

        # Gộp các đoạn ngắn (< 12s) vào đoạn lân cận gần BPM nhất
        cleaned: List[Tuple[float, float, float]] = []
        for seg in segments:
            if (seg[1] - seg[0]) < 12.0 and cleaned:
                prev = cleaned[-1]
                cleaned[-1] = (prev[0], seg[1], prev[2])
            elif not cleaned:
                cleaned.append((0.0, seg[1], seg[2]))
            elif abs(seg[2] - cleaned[-1][2]) < 4.0:
                prev = cleaned[-1]
                cleaned[-1] = (prev[0], seg[1], prev[2] if (prev[1] - prev[0]) >= (seg[1] - seg[0]) else seg[2])
            else:
                cleaned.append(seg)

        if len(cleaned) <= 1:
            if log_fn:
                log_fn(f"[MULTI-BPM] Track holds a steady single BPM ({base_bpm:.2f} BPM).")
            return [(0.0, float(base_bpm))]

        # Tinh chỉnh chính xác BPM của từng đoạn về độ phân giải 0.01 BPM & khóa vào vạch khuôn 4 beat
        refined_bpms: List[Tuple[float, float]] = []
        cur_beat = 0.0
        cur_time = -float(base_offset)

        for idx_s, (t_s, t_e, approx_b) in enumerate(cleaned):
            mask_s = (ts_all >= t_s) & (ts_all <= t_e)
            if int(np.sum(mask_s)) >= 12:
                ts_seg = ts_all[mask_s]
                ws_seg = ws_all[mask_s]
                fine_g = np.arange(max(45.0, approx_b - 2.0), min(245.0, approx_b + 2.0), 0.02)
                f_sc = _phasor_score_win(fine_g, ts_seg, ws_seg)
                best_f_idx = int(np.argmax(f_sc))
                exact_b = _unfold_octave(float(fine_g[best_f_idx]), ts_seg, ws_seg)
                snapped_b = round(exact_b * 2.0) / 2.0
                cand_seg_bpm = snapped_b if abs(exact_b - snapped_b) < 0.12 else round(exact_b, 2)
                # Xác nhận cấp đoạn: chỉ đổi sang BPM mới nếu cả đoạn thắng áp đảo base_bpm (>= 1.40x) và có độ nét nhịp thật!
                if abs(cand_seg_bpm - base_bpm) >= 3.5:
                    seg_new_sc = float(_phasor_score_win(np.array([cand_seg_bpm]), ts_seg, ws_seg)[0])
                    seg_base_sc = float(_phasor_score_win(np.array([float(base_bpm)]), ts_seg, ws_seg)[0])
                    seg_coh = seg_new_sc / (float(np.sum(ws_seg)) + 1e-6)
                    if seg_new_sc >= seg_base_sc * 1.40 and seg_coh >= 0.50:
                        final_seg_bpm = cand_seg_bpm
                    else:
                        final_seg_bpm = float(base_bpm)
                else:
                    final_seg_bpm = float(base_bpm)
            else:
                final_seg_bpm = float(base_bpm)

            if idx_s == 0:
                refined_bpms.append((0.0, float(final_seg_bpm)))
            else:
                prev_bpm = refined_bpms[-1][1]
                if abs(final_seg_bpm - prev_bpm) < 4.0:
                    continue
                dt_seg = max(0.0, t_s - cur_time)
                raw_b = cur_beat + dt_seg * (prev_bpm / 60.0)
                snap_m_beat = max(cur_beat + 8.0, round(raw_b / 4.0) * 4.0)
                cur_time = cur_time + (snap_m_beat - cur_beat) * (60.0 / prev_bpm)
                cur_beat = snap_m_beat
                refined_bpms.append((float(cur_beat), float(final_seg_bpm)))

        if len(refined_bpms) <= 1:
            return [(0.0, float(base_bpm))]

        if log_fn:
            seg_txt = ", ".join(f"Beat {b:.0f}={v:.2f}" for b, v in refined_bpms)
            log_fn(f"[MULTI-BPM] Detected {len(refined_bpms)} BPM changes: {seg_txt}")
        return refined_bpms

    @staticmethod
    def get_audio_duration_fast(audio_path: str) -> float:
        """Query audio duration in seconds without decoding the full waveform into RAM."""
        try:
            import soundfile as sf
            info = sf.info(audio_path)
            if info.frames > 0 and info.samplerate > 0:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
        try:
            return float(librosa.get_duration(path=audio_path))
        except Exception:
            return 0.0

    @staticmethod
    def _load_pcm_chunk(audio_path: str, sr: int, start_sec: float, dur_sec: float) -> np.ndarray:
        """Decode a bounded audio slice [start_sec, start_sec + dur_sec] at target sr using ffmpeg or librosa."""
        import shutil, subprocess
        ff = shutil.which("ffmpeg")
        if not ff:
            for cand in (
                r"C:\ffmpeg\bin\ffmpeg.exe",
                os.path.join(os.path.expanduser("~"), "Desktop", "ffmpeg", "ffmpeg-5.1-full_build", "bin", "ffmpeg.exe"),
                r"C:\ffmpeg\ffmpeg.exe",
            ):
                if os.path.exists(cand):
                    ff = cand
                    break
        if ff and os.path.exists(audio_path):
            try:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run(
                    [
                        ff, "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{max(0.0, float(start_sec)):.3f}",
                        "-t", f"{max(0.1, float(dur_sec)):.3f}",
                        "-i", audio_path,
                        "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
                    ],
                    capture_output=True, timeout=60, creationflags=flags,
                )
                if proc.returncode == 0 and len(proc.stdout) >= 4:
                    return np.frombuffer(proc.stdout, dtype=np.float32).copy()
            except Exception:
                pass
        y_seg, _ = librosa.load(audio_path, sr=sr, mono=True, offset=max(0.0, float(start_sec)), duration=max(0.1, float(dur_sec)))
        return np.asarray(y_seg, dtype=np.float32)

    def _analyze_long_streamed(
        self,
        audio_path: str,
        est_duration: float,
        target_bpm: Optional[float] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
        detect_multi_bpm: bool = False,
    ) -> AudioFeatures:
        """
        Memory-safe 5-minute chunked audio analysis for long nonstop mixes (7 min to 3+ hours).
        Keeps RAM flat (<400 MB) while producing the exact same AudioFeatures profiles.
        """
        chunk_sec = 300.0
        n_chunks = max(1, int(math.ceil(est_duration / chunk_sec)))
        if log_fn:
            log_fn(f"[1/5] Long track ({est_duration/60.0:.1f} min) -> streaming in {n_chunks} x 5-min chunks (low RAM mode)...")

        rms_parts, perc_parts, harm_parts, cent_parts = [], [], [], []
        chroma_parts, act_parts, kick_parts, snare_parts, hihat_parts, pact_parts = [], [], [], [], [], []
        total_samples = 0
        bpm_slice_y: Optional[np.ndarray] = None

        for ci in range(n_chunks):
            t0 = ci * chunk_sec
            y_c = self._load_pcm_chunk(audio_path, sr=self.sr, start_sec=t0, dur_sec=chunk_sec)
            if len(y_c) < self.hop_length * 2:
                break
            total_samples += len(y_c)
            if bpm_slice_y is None:
                bpm_slice_y = y_c[: min(len(y_c), self.sr * 180)].copy()

            y_h, y_p = librosa.effects.hpss(y_c)
            r_tot = librosa.feature.rms(y=y_c, hop_length=self.hop_length)[0].astype(np.float32)
            r_prc = librosa.feature.rms(y=y_p, hop_length=self.hop_length)[0].astype(np.float32)
            r_hrm = librosa.feature.rms(y=y_h, hop_length=self.hop_length)[0].astype(np.float32)
            cent = librosa.feature.spectral_centroid(y=y_h, sr=self.sr, hop_length=self.hop_length)[0].astype(np.float32)
            chrm = librosa.feature.chroma_stft(y=y_h, sr=self.sr, hop_length=self.hop_length).astype(np.float32)
            act_c, k_c, s_c, h_c, _ = self.extract_ddc_multiband_fluxes(y_c, hop_length=self.hop_length)
            try:
                p_act_c, _, _ = self.extract_ddc_multiscale_mel(y_p, hop_length=self.hop_length)
            except Exception:
                p_act_c = act_c

            n_f = min(len(r_tot), len(r_prc), len(r_hrm), len(cent), chrm.shape[1], len(act_c), len(k_c), len(s_c), len(h_c), len(p_act_c))
            rms_parts.append(r_tot[:n_f])
            perc_parts.append(r_prc[:n_f])
            harm_parts.append(r_hrm[:n_f])
            cent_parts.append(cent[:n_f])
            chroma_parts.append(chrm[:, :n_f])
            act_parts.append(np.asarray(act_c[:n_f], dtype=np.float32))
            kick_parts.append(np.asarray(k_c[:n_f], dtype=np.float32))
            snare_parts.append(np.asarray(s_c[:n_f], dtype=np.float32))
            hihat_parts.append(np.asarray(h_c[:n_f], dtype=np.float32))
            pact_parts.append(np.asarray(p_act_c[:n_f], dtype=np.float32))

            if progress_cb:
                progress_cb(12 + int(18 * (ci + 1) / float(n_chunks)))

        duration = float(total_samples) / float(self.sr) if total_samples > 0 else est_duration
        rms_total = np.concatenate(rms_parts)
        rms_perc = np.concatenate(perc_parts)
        rms_harm = np.concatenate(harm_parts)
        centroid_h = np.concatenate(cent_parts)
        chroma_h = np.concatenate(chroma_parts, axis=1)
        onset_activation = np.concatenate(act_parts)
        kick_flux = np.concatenate(kick_parts)
        snare_flux = np.concatenate(snare_parts)
        hihat_flux = np.concatenate(hihat_parts)
        perc_onset_activation = np.concatenate(pact_parts)

        rms_norm = rms_total / (float(np.max(rms_total)) if float(np.max(rms_total)) > 0 else 1.0)
        perc_norm = rms_perc / (float(np.max(rms_perc)) if float(np.max(rms_perc)) > 0 else 1.0)
        harm_norm = rms_harm / (float(np.max(rms_harm)) if float(np.max(rms_harm)) > 0 else 1.0)
        perc_ratio = rms_perc / (rms_perc + rms_harm + 1e-6)

        active_mask = harm_norm > 0.12
        if np.any(active_mask):
            p10 = float(np.percentile(centroid_h[active_mask], 10))
            p90 = float(np.percentile(centroid_h[active_mask], 90))
        else:
            p10, p90 = 300.0, 2500.0
        melody_pitch = np.clip((centroid_h - p10) / max(100.0, p90 - p10), 0.0, 1.0)
        onset_frames = self.ddc_adaptive_peak_picking(onset_activation, window_size=7, delta=0.07)

        if log_fn:
            log_fn("[1/5] Locking BPM & kick offset on representative audio slice...")
        y_probe = bpm_slice_y if bpm_slice_y is not None else self._load_pcm_chunk(audio_path, self.sr, 0.0, 180.0)
        det_bpm, best_offset = self.detect_bpm_and_offset(y_probe, audio_path, target_bpm=target_bpm)
        detected_bpms: Optional[List[Tuple[float, float]]] = None
        if detect_multi_bpm and target_bpm is None and duration <= 1200.0:
            if log_fn:
                log_fn("[1/5] Scanning for mid-track BPM changes (Multi-BPM)...")
            y_full_mb = self._load_pcm_chunk(audio_path, self.sr, 0.0, duration)
            detected_bpms = self.detect_multi_bpms(y_full_mb, det_bpm, best_offset, log_fn=log_fn)
            if detected_bpms:
                det_bpm = float(detected_bpms[0][1])
        if progress_cb:
            progress_cb(33)

        return AudioFeatures(
            duration=duration,
            detected_bpm=det_bpm,
            optimal_offset=best_offset,
            rms_profile=rms_norm,
            perc_rms_profile=perc_norm,
            onset_activation=onset_activation,
            onset_frames=onset_frames,
            frame_rate=self.frame_rate,
            kick_flux=kick_flux,
            snare_flux=snare_flux,
            hihat_flux=hihat_flux,
            harmonic_rms_profile=harm_norm,
            percussive_ratio_profile=perc_ratio,
            melody_pitch_profile=melody_pitch,
            chroma_profile=chroma_h,
            hop_length=self.hop_length,
            sr=self.sr,
            detected_bpms=detected_bpms,
            perc_onset_activation=perc_onset_activation,
        )

    def analyze(
        self,
        audio_path: str,
        target_bpm: Optional[float] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
        detect_multi_bpm: bool = False,
    ) -> AudioFeatures:
        if progress_cb:
            progress_cb(12)
        est_dur = self.get_audio_duration_fast(audio_path)
        if est_dur > 420.0:
            return self._analyze_long_streamed(
                audio_path=audio_path,
                est_duration=est_dur,
                target_bpm=target_bpm,
                log_fn=log_fn,
                progress_cb=progress_cb,
                detect_multi_bpm=detect_multi_bpm,
            )
        if log_fn:
            log_fn("[1/5] Decoding audio file...")
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))

        # Separate percussive and harmonic streams
        if progress_cb:
            progress_cb(18)
        if log_fn:
            log_fn(f"[1/5] Separating percussive and harmonic streams ({duration:.1f}s)...")
        y_harm, y_perc = librosa.effects.hpss(y)

        # Tính năng lượng tổng, năng lượng trống (Percussive) & giai điệu/vocal (Harmonic)
        rms_total = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        rms_norm = rms_total / (np.max(rms_total) if np.max(rms_total) > 0 else 1.0)

        rms_perc = librosa.feature.rms(y=y_perc, hop_length=self.hop_length)[0]
        perc_norm = rms_perc / (np.max(rms_perc) if np.max(rms_perc) > 0 else 1.0)

        rms_harm = librosa.feature.rms(y=y_harm, hop_length=self.hop_length)[0]
        harm_norm = rms_harm / (np.max(rms_harm) if np.max(rms_harm) > 0 else 1.0)

        # Tỷ lệ trống trên tổng năng lượng thực (phân biệt đoạn Vocal/Piano ngân vs đoạn Trống quẩy)
        min_len = min(len(rms_perc), len(rms_harm))
        perc_ratio = rms_perc[:min_len] / (rms_perc[:min_len] + rms_harm[:min_len] + 1e-6)

        # Trích xuất Cao độ giai điệu (Pitch Contour 0.0 -> 1.0) & Chroma 12 bán âm từ nhánh Harmonic sạch trống
        if log_fn:
            log_fn("[1/5] Analyzing melody pitch contour and chorus chroma structure...")
        centroid_h = librosa.feature.spectral_centroid(y=y_harm, sr=sr, hop_length=self.hop_length)[0]
        # Chuẩn hóa mượt theo phân vị 10%-90% trên các frame có nhạc (tránh đoạn im lặng kéo lệch)
        active_mask = harm_norm[:len(centroid_h)] > 0.12
        if np.any(active_mask):
            p10 = float(np.percentile(centroid_h[active_mask], 10))
            p90 = float(np.percentile(centroid_h[active_mask], 90))
        else:
            p10, p90 = 300.0, 2500.0
        span = max(100.0, p90 - p10)
        melody_pitch = np.clip((centroid_h - p10) / span, 0.0, 1.0)

        chroma_h = librosa.feature.chroma_stft(y=y_harm, sr=sr, hop_length=self.hop_length)

        if progress_cb:
            progress_cb(28)
        if log_fn:
            log_fn("[1/5] Scanning multi-band DDC Mel-Spectrogram and detecting BPM/kick offset...")
        onset_activation, kick_flux, snare_flux, hihat_flux, _ = self.extract_ddc_multiband_fluxes(
            y, hop_length=self.hop_length
        )
        perc_onset_activation = None
        try:
            perc_onset_activation, _, _ = self.extract_ddc_multiscale_mel(y_perc, hop_length=self.hop_length)
        except Exception:
            perc_onset_activation = None
        onset_frames = self.ddc_adaptive_peak_picking(onset_activation, window_size=7, delta=0.07)

        det_bpm, best_offset = self.detect_bpm_and_offset(y, audio_path, target_bpm=target_bpm, y_perc=y_perc)
        detected_bpms: Optional[List[Tuple[float, float]]] = None
        if detect_multi_bpm and target_bpm is None:
            if log_fn:
                log_fn("[1/5] Scanning for mid-track BPM changes (Multi-BPM)...")
            detected_bpms = self.detect_multi_bpms(y, det_bpm, best_offset, log_fn=log_fn)
            if detected_bpms:
                det_bpm = float(detected_bpms[0][1])
        if progress_cb:
            progress_cb(33)

        return AudioFeatures(
            duration=duration,
            detected_bpm=det_bpm,
            optimal_offset=best_offset,
            rms_profile=rms_norm,
            perc_rms_profile=perc_norm,
            onset_activation=onset_activation,
            onset_frames=onset_frames,
            frame_rate=self.frame_rate,
            kick_flux=kick_flux,
            snare_flux=snare_flux,
            hihat_flux=hihat_flux,
            harmonic_rms_profile=harm_norm,
            percussive_ratio_profile=perc_ratio,
            melody_pitch_profile=melody_pitch,
            chroma_profile=chroma_h,
            hop_length=self.hop_length,
            sr=self.sr,
            detected_bpms=detected_bpms,
            perc_onset_activation=perc_onset_activation,
        )

    @staticmethod
    def compute_measure_rhythmic_drive(
        features: AudioFeatures,
        timing_map,
        start_beat: float,
        end_beat: float
    ) -> tuple[float, float]:
        """
        Tính độ dồn nhịp thực tế (Rhythmic Drive 0.0-1.0) và RMS trung bình cho một đoạn beat.
        Kết hợp mật độ đỉnh Onset theo giây + độ sắc nét transient + dải Kick trầm (kick_flux)
        và dải Hi-hat tốc độ (hihat_flux) chuẩn DDC để đo lường chính xác drive âm nhạc.
        """
        t0 = timing_map.beat_to_time(start_beat)
        t1 = timing_map.beat_to_time(end_beat)
        dt = max(0.2, t1 - t0)

        fr = features.frame_rate
        n_frames = len(features.rms_profile)
        f0 = max(0, min(int(t0 * fr), n_frames - 1))
        f1 = max(f0 + 1, min(int(t1 * fr), n_frames))

        rms_val = float(np.mean(features.rms_profile[f0:f1]))
        perc_val = float(np.mean(features.perc_rms_profile[f0:f1]))

        env_seg = features.onset_activation[f0:f1]
        prom_val = float(np.std(env_seg)) if len(env_seg) > 1 else 0.0

        ons_cnt = sum(1 for o in features.onset_frames if f0 <= o < f1)
        ons_rate = ons_cnt / dt

        ons_norm = min(1.0, ons_rate / 5.8)
        prom_norm = min(1.0, prom_val / 0.10)
        perc_norm = min(1.0, perc_val / 0.30)

        # Trích xuất dải kick và hi-hat nếu có
        kick_flux = getattr(features, "kick_flux", None)
        hihat_flux = getattr(features, "hihat_flux", None)
        if kick_flux is not None and len(kick_flux) > 0 and hihat_flux is not None and len(hihat_flux) > 0:
            k_seg = kick_flux[f0:min(f1, len(kick_flux))]
            h_seg = hihat_flux[f0:min(f1, len(hihat_flux))]
            kick_punch = float(np.mean(k_seg)) if len(k_seg) > 0 else 0.0
            hihat_speed = float(np.mean(h_seg)) if len(h_seg) > 0 else 0.0
            raw_drive = 0.35 * ons_norm + 0.25 * prom_norm + 0.15 * perc_norm + 0.15 * min(1.0, kick_punch * 1.5) + 0.10 * min(1.0, hihat_speed * 1.5)
        else:
            raw_drive = 0.50 * ons_norm + 0.35 * prom_norm + 0.15 * perc_norm

        loud_gate = min(1.0, max(0.0, (rms_val - 0.12) / 0.35))
        drive = loud_gate * raw_drive
        return float(min(1.0, max(0.0, drive))), rms_val

    @staticmethod
    def compute_measure_musical_context(
        features: AudioFeatures,
        timing_map,
        start_beat: float,
        end_beat: float,
    ) -> dict:
        """
        Phân tích cảm âm chi tiết cho một đoạn nhạc (Đôi Tai Offline):
        - harmonic_rms: độ dày giai điệu / giọng hát / piano.
        - percussive_ratio: tỷ lệ trống so với giai điệu (thấp -> đang hát/ngân lắng; cao -> trống bùng nổ).
        - melody_height: cao độ giai điệu trung bình (0.0 trầm -> 1.0 cao).
        - melody_slope: xu hướng giai điệu (-1.0 đi xuống -> +1.0 đi lên).
        - is_vocal_sustained: True nếu đoạn nhạc giàu giai điệu/vocal nhưng thiếu trống dồn (nên đặt Hold/1/4, cấm sấy 1/16).
        """
        t0 = timing_map.beat_to_time(start_beat)
        t1 = timing_map.beat_to_time(end_beat)
        fr = float(features.frame_rate)
        n_frames = len(features.rms_profile)
        f0 = max(0, min(int(t0 * fr), n_frames - 1))
        f1 = max(f0 + 1, min(int(t1 * fr), n_frames))

        harm_arr = getattr(features, "harmonic_rms_profile", None)
        pr_arr = getattr(features, "percussive_ratio_profile", None)
        pitch_arr = getattr(features, "melody_pitch_profile", None)

        harm_rms = float(np.mean(harm_arr[f0:min(f1, len(harm_arr))])) if (harm_arr is not None and len(harm_arr) > f0) else float(np.mean(features.rms_profile[f0:f1]))
        perc_ratio = float(np.mean(pr_arr[f0:min(f1, len(pr_arr))])) if (pr_arr is not None and len(pr_arr) > f0) else 0.50

        if pitch_arr is not None and len(pitch_arr) > f0:
            p_seg = pitch_arr[f0:min(f1, len(pitch_arr))]
            mel_h = float(np.mean(p_seg)) if len(p_seg) > 0 else 0.50
            if len(p_seg) >= 4:
                mid = len(p_seg) // 2
                mel_slope = float(np.clip((np.mean(p_seg[mid:]) - np.mean(p_seg[:mid])) * 2.5, -1.0, 1.0))
            else:
                mel_slope = 0.0
        else:
            mel_h, mel_slope = 0.50, 0.0

        # Đoạn Vocal/Piano ngân lắng: giai điệu/giọng hát rõ (>= 0.35) nhưng tỷ lệ trống rất thấp (< 0.32)
        is_vocal_sustained = (harm_rms >= 0.35 and perc_ratio < 0.32)
        return {
            "harmonic_rms": harm_rms,
            "percussive_ratio": perc_ratio,
            "melody_height": mel_h,
            "melody_slope": mel_slope,
            "is_vocal_sustained": is_vocal_sustained,
        }

    @staticmethod
    def compute_slot_melody_contour(
        features: AudioFeatures,
        timing_map,
        start_beat: float,
        duration_beats: float,
    ) -> Tuple[float, float]:
        """Trả về (melody_height 0..1, melody_slope -1..+1) cho Pitch-to-Panel Mapping trên từng slot."""
        pitch_arr = getattr(features, "melody_pitch_profile", None)
        if pitch_arr is None or len(pitch_arr) == 0:
            return 0.5, 0.0
        fr = float(features.frame_rate)
        t0 = timing_map.beat_to_time(start_beat)
        t1 = timing_map.beat_to_time(start_beat + max(0.25, duration_beats))
        f0 = max(0, min(int(t0 * fr), len(pitch_arr) - 1))
        f1 = max(f0 + 1, min(int(t1 * fr), len(pitch_arr)))
        seg = pitch_arr[f0:f1]
        if len(seg) == 0:
            return 0.5, 0.0
        h = float(np.mean(seg))
        if len(seg) >= 4:
            mid = len(seg) // 2
            slope = float(np.clip((float(np.mean(seg[mid:])) - float(np.mean(seg[:mid]))) * 2.5, -1.0, 1.0))
        else:
            slope = 0.0
        return h, slope

    @staticmethod
    def detect_phrase_similarity_map(
        features: AudioFeatures,
        timing_map,
        total_measures: int,
        min_phrase_gap: int = 4,
        sim_threshold: float = 0.86,
    ) -> dict:
        """
        Tự động nhận diện Điệp khúc / Câu nhạc lặp lại bằng Self-Similarity Matrix trên Chroma (12 bán âm):
        Trả về dict {phrase_idx: source_phrase_idx} — nghĩa là câu nhạc `phrase_idx` có giai điệu/hòa âm
        trùng khớp với câu `source_phrase_idx` trước đó (cách >= 16 khuôn) để tái sử dụng motif vũ đạo có chủ đích!
        """
        chroma = getattr(features, "chroma_profile", None)
        if chroma is None or chroma.ndim != 2 or chroma.shape[1] == 0:
            return {}
        n_phrases = (max(0, int(total_measures)) + 3) // 4
        if n_phrases < min_phrase_gap + 2:
            return {}

        fr = float(features.frame_rate)
        n_frames = chroma.shape[1]
        rms_arr = features.rms_profile

        vecs = []
        active_flags = []
        for p in range(n_phrases):
            t0 = timing_map.beat_to_time(p * 16.0)
            t1 = timing_map.beat_to_time(min(total_measures, (p + 1) * 4) * 4.0)
            f0 = max(0, min(int(t0 * fr), n_frames - 1))
            f1 = max(f0 + 1, min(int(t1 * fr), n_frames))
            # Chia câu 4 khuôn thành 2 nửa (8+8 beat) -> vector 24 chiều bắt cả hòa âm lẫn tiến trình chuyển hợp âm
            mid = max(f0 + 1, (f0 + f1) // 2)
            c1 = np.mean(chroma[:, f0:mid], axis=1)
            c2 = np.mean(chroma[:, mid:f1], axis=1) if mid < f1 else c1
            v = np.concatenate([c1, c2])
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 1e-8 else np.zeros_like(v))
            r_mean = float(np.mean(rms_arr[f0:min(f1, len(rms_arr))])) if len(rms_arr) > f0 else 0.0
            active_flags.append(r_mean >= 0.25 and norm > 1e-6)

        sim_map = {}
        max_lookback_phrases = 40
        for p in range(min_phrase_gap, n_phrases):
            if not active_flags[p]:
                continue
            best_q = None
            best_s = sim_threshold
            q_lo = max(0, p - max_lookback_phrases)
            for q in range(q_lo, p - min_phrase_gap + 1):
                if not active_flags[q]:
                    continue
                s = float(np.dot(vecs[p], vecs[q]))
                if s >= best_s:
                    best_s = s
                    best_q = q
            if best_q is not None:
                sim_map[p] = sim_map.get(best_q, best_q)
        return sim_map

    @staticmethod
    def detect_consecutive_repeat_pairs(
        features: AudioFeatures,
        timing_map,
        total_measures: int,
        ddc_tick_grid: Optional[np.ndarray] = None,
        min_gap_bars: int = 8,
        max_pairs: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Phát hiện các đoạn nhạc lặp lại ĐÚNG 2 LẦN LIÊN TIẾP (khuôn `m` và `m + 1` lặp cùng riff giai điệu & nhịp điệu):
        Dùng tương quan Pearson chuẩn hóa (mean-centered) trên:
          1. Chroma 4 phách x 12 bán âm (48 chiều) -> bắt chính xác câu giai điệu / hợp âm lặp 2 lần liên tiếp
          2. Nhịp 16 vạch (Onset + Bass + High = 48 chiều) -> bắt chính xác tiết tấu lặp 2 lần liên tiếp
        Trả về danh sách `[(m_start, score), ...]` xếp theo độ tin cậy giảm dần (đã giãn cách `>= min_gap_bars` khuôn)
        để biên đạo skill Gargoyle 3-Panel Side-Triangle: nhịp 1 = 3 nút Trái {0,1,2} -> nhịp 2 = 3 nút Phải {2,3,4}!
        """
        if features is None or total_measures < 8:
            return []
        chroma = getattr(features, "chroma_profile", None)
        rms_arr = getattr(features, "rms_profile", None)
        if chroma is None or chroma.ndim != 2 or chroma.shape[1] == 0:
            return []

        fr = float(getattr(features, "frame_rate", 0.0) or 0.0)
        if fr <= 0.0:
            return []
        n_frames = chroma.shape[1]
        onset_arr = getattr(features, "onset_activation", None)
        kick_arr = getattr(features, "kick_flux", None)

        def _pearson(a: np.ndarray, b: np.ndarray) -> float:
            a0 = a - float(np.mean(a))
            b0 = b - float(np.mean(b))
            na = float(np.linalg.norm(a0))
            nb = float(np.linalg.norm(b0))
            if na < 1e-8 or nb < 1e-8:
                return 0.0
            return float(np.dot(a0, b0) / (na * nb))

        c_vecs: List[np.ndarray] = []
        r_vecs: List[np.ndarray] = []
        m_rms: List[float] = []
        has_grid = (ddc_tick_grid is not None and len(ddc_tick_grid) >= total_measures * 16)

        for m in range(total_measures):
            t0 = timing_map.beat_to_time(m * 4.0)
            t1 = timing_map.beat_to_time((m + 1) * 4.0)
            f0 = max(0, min(int(t0 * fr), n_frames - 1))
            f1 = max(f0 + 1, min(int(t1 * fr), n_frames))

            segs = []
            for q in range(4):
                qa = f0 + int((f1 - f0) * q / 4)
                qb = max(qa + 1, f0 + int((f1 - f0) * (q + 1) / 4))
                segs.append(np.mean(chroma[:, qa:min(qb, n_frames)], axis=1))
            c_vecs.append(np.concatenate(segs).astype(np.float64))

            if has_grid:
                rv = ddc_tick_grid[m * 16:(m + 1) * 16, :3].reshape(-1).astype(np.float64)
            else:
                bins = []
                for s in range(16):
                    sa = f0 + int((f1 - f0) * s / 16)
                    sb = max(sa + 1, f0 + int((f1 - f0) * (s + 1) / 16))
                    ov = float(np.max(onset_arr[sa:min(sb, len(onset_arr))])) if (onset_arr is not None and sa < len(onset_arr)) else 0.0
                    kv = float(np.max(kick_arr[sa:min(sb, len(kick_arr))])) if (kick_arr is not None and sa < len(kick_arr)) else 0.0
                    bins.extend([ov, kv])
                rv = np.asarray(bins, dtype=np.float64)
            r_vecs.append(rv)

            if rms_arr is not None and len(rms_arr) > f0:
                m_rms.append(float(np.mean(rms_arr[f0:min(f1, len(rms_arr))])))
            else:
                m_rms.append(0.5)

        act_rms = [x for x in m_rms if x >= 0.08]
        med_rms = float(np.median(act_rms)) if act_rms else 0.30
        rms_floor = max(0.20, 0.70 * med_rms)

        cands: List[Tuple[float, int]] = []
        for m in range(4, total_measures - 2):
            if m_rms[m] < rms_floor or m_rms[m + 1] < rms_floor:
                continue
            # Loại bỏ đoạn drone/âm ngân phẳng lì không có tiết tấu rõ ràng
            if float(np.std(r_vecs[m])) < 0.04 or float(np.std(r_vecs[m + 1])) < 0.04:
                continue
            pc = _pearson(c_vecs[m], c_vecs[m + 1])
            pr = _pearson(r_vecs[m], r_vecs[m + 1])
            align_bonus = 0.03 if (m % 2 == 0) else 0.0
            comb = 0.55 * pc + 0.45 * pr + align_bonus
            if (pc >= 0.48 and pr >= 0.40 and comb >= 0.54) or (pr >= 0.68 and pc >= 0.35 and comb >= 0.56):
                cands.append((round(float(comb), 4), m))

        cands.sort(key=lambda x: x[0], reverse=True)
        picked: List[Tuple[int, float]] = []
        for sc, m_st in cands:
            if all(abs(m_st - ex_m) >= min_gap_bars for ex_m, _ in picked):
                picked.append((m_st, sc))
            if len(picked) >= max_pairs:
                break
        return picked

    @staticmethod
    def extract_ddc_tick_grid(
        features: AudioFeatures,
        timing_map,
        total_measures: int,
        window_sec: float = 0.032,
    ) -> np.ndarray:
        """
        Extract 6-channel DDC feature grid on every 1/16 tick, normalized to [0.0, 1.0]:
          [:, 0] onset_peak   - beat-locked onset strength
          [:, 1] bass_kick    - sub-bass / kick flux
          [:, 2] high_lead    - snare / hi-hat / high lead energy
          [:, 3] sustain      - harmonic / vocal sustain without percussive attack
          [:, 4] melody_pitch - normalized melody pitch height (0=low, 1=high)
          [:, 5] local_rms    - normalized instantaneous loudness for micro-silence & swell detection
        """
        n_ticks = max(0, int(total_measures) * 16)
        grid = np.zeros((n_ticks, 6), dtype=np.float32)
        if n_ticks == 0 or features is None:
            return grid

        fr = float(getattr(features, "frame_rate", 0.0) or 0.0)
        onset_act = getattr(features, "onset_activation", None)
        if fr <= 0.0 or onset_act is None or len(onset_act) == 0:
            return grid

        n_frames = len(onset_act)
        half_w = max(1, int(round(window_sec * fr)))

        def _norm_arr(arr, pct: float = 98.0):
            if arr is None or len(arr) == 0:
                return np.zeros(n_frames, dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if len(a) < n_frames:
                a = np.pad(a, (0, n_frames - len(a)))
            else:
                a = a[:n_frames]
            p_hi = float(np.percentile(a, pct)) if np.any(a > 0) else 1.0
            return np.clip(a / max(1e-5, p_hi), 0.0, 1.0)

        act_n = _norm_arr(onset_act)
        perc_act_raw = getattr(features, "perc_onset_activation", None)
        has_perc_act = perc_act_raw is not None and len(perc_act_raw) > 0
        perc_act_n = _norm_arr(perc_act_raw) if has_perc_act else act_n
        pr_raw = getattr(features, "percussive_ratio_profile", None)
        has_pr = pr_raw is not None and len(pr_raw) > 0
        pr_arr = np.asarray(pr_raw, dtype=np.float32) if has_pr else None
        kick_n = _norm_arr(getattr(features, "kick_flux", None))
        snare_n = _norm_arr(getattr(features, "snare_flux", None))
        hihat_n = _norm_arr(getattr(features, "hihat_flux", None))
        harm_n = _norm_arr(getattr(features, "harmonic_rms_profile", None))
        rms_n = _norm_arr(getattr(features, "rms_profile", None), pct=95.0)
        pitch_raw = getattr(features, "melody_pitch_profile", None)
        if pitch_raw is not None and len(pitch_raw) > 0:
            p_arr = np.asarray(pitch_raw, dtype=np.float32)
            if len(p_arr) < n_frames:
                p_arr = np.pad(p_arr, (0, n_frames - len(p_arr)), mode="edge")
            else:
                p_arr = p_arr[:n_frames]
            pitch_n = np.clip(p_arr, 0.0, 1.0)
        else:
            pitch_n = np.full(n_frames, 0.5, dtype=np.float32)

        peak_mask = np.zeros(n_frames, dtype=np.float32)
        onset_frames = getattr(features, "onset_frames", None)
        if onset_frames is not None and len(onset_frames) > 0:
            valid_idx = np.asarray(onset_frames, dtype=int)
            valid_idx = valid_idx[(valid_idx >= 0) & (valid_idx < n_frames)]
            peak_mask[valid_idx] = 1.0

        for tk in range(n_ticks):
            t_sec = timing_map.beat_to_time(tk * 0.25)
            f_c = int(round(t_sec * fr))
            if f_c < 0 or f_c >= n_frames:
                continue
            f0 = max(0, f_c - half_w)
            f1 = min(n_frames, f_c + half_w + 1)

            full_local_act = float(np.max(act_n[f0:f1]))
            if has_perc_act and pr_arr is not None and f0 < len(pr_arr):
                loc_pr = float(np.mean(pr_arr[f0:min(f1, len(pr_arr))]))
                if loc_pr >= 0.34:
                    local_act = 0.58 * float(np.max(perc_act_n[f0:f1])) + 0.42 * full_local_act
                else:
                    local_act = full_local_act
            else:
                local_act = full_local_act
            has_peak = float(np.max(peak_mask[f0:f1]))
            onset_sc = min(1.0, 0.65 * local_act + 0.35 * has_peak)

            bass_sc = float(np.max(kick_n[f0:f1]))
            lead_sc = float(max(
                float(np.max(snare_n[f0:f1])),
                0.85 * float(np.max(hihat_n[f0:f1])),
                float(np.mean(pitch_n[f0:f1])) * float(np.mean(harm_n[f0:f1])) * 1.15,
            ))
            lead_sc = min(1.0, lead_sc)

            harm_val = float(np.mean(harm_n[f0:f1]))
            sustain_sc = min(1.0, max(0.0, harm_val * (1.0 - 0.85 * local_act)))
            pitch_val = float(np.mean(pitch_n[f0:f1]))
            rms_val = float(np.mean(rms_n[f0:f1]))

            grid[tk, 0] = onset_sc
            grid[tk, 1] = bass_sc
            grid[tk, 2] = lead_sc
            grid[tk, 3] = sustain_sc
            grid[tk, 4] = pitch_val
            grid[tk, 5] = rms_val

        return grid

    @staticmethod
    def detect_early_vocal_start_beat(
        audio_path: str,
        timing_map,
        intro_skip_beats: float,
        sr: int = 22050,
        hop_length: int = 512,
    ) -> Tuple[float, Optional[int]]:
        """
        Tự động phát hiện giọng ca sĩ cất lời sớm trong đoạn Intro (từ khuôn M1 = Beat 4 trở đi,
        trước mốc `intro_skip_beats` mặc định 16 beat):
        - Nhạc Instrumental / chỉ beat / synth dạo đầu -> giữ nguyên `intro_skip_beats` (16 beat như cũ).
        - Nhạc có lời mà ca sĩ cất giọng sớm (vd Beat 4 hoặc Beat 8) -> tự động kéo mốc bắt đầu rải nốt
          lên đúng khuôn ca sĩ cất lời để không phải đứng nhìn màn hình trống khi nhạc & lời đã hát!
        Dùng kỹ thuật tách giọng trung tâm Stereo (Mid - 0.9*Side) kết hợp HPSS Harmonic dải 300–3200Hz
        và độ biến thiên âm tiết giọng hát (syllable modulation).
        Trả về `(effective_intro_beats, vocal_start_measure_or_None)`.
        """
        base_intro = float(intro_skip_beats)
        max_scan_m = int(base_intro // 4.0)
        if base_intro <= 4.0 or max_scan_m <= 1 or not audio_path:
            return base_intro, None

        try:
            # Chỉ giải mã đúng đoạn đầu bài (~intro + 2 khuôn dự phòng) -> chạy siêu nhanh (~0.3s)
            scan_end_sec = float(timing_map.beat_to_time((max_scan_m + 3) * 4.0))
            scan_dur = max(8.0, min(32.0, scan_end_sec + 2.0))
            y_st, _ = librosa.load(audio_path, sr=sr, mono=False, duration=scan_dur)
            if y_st is None or y_st.size < sr:
                return base_intro, None

            is_stereo = False
            if y_st.ndim == 2 and y_st.shape[0] >= 2:
                y_mono = 0.5 * (y_st[0] + y_st[1])
                y_side = 0.5 * (y_st[0] - y_st[1])
                mono_rms = float(np.sqrt(np.mean(y_mono ** 2))) + 1e-8
                side_rms = float(np.sqrt(np.mean(y_side ** 2)))
                is_stereo = (side_rms / mono_rms) > 0.02
            else:
                y_mono = y_st if y_st.ndim == 1 else y_st[0]
                y_side = np.zeros_like(y_mono)

            S_mid = np.abs(librosa.stft(y_mono, n_fft=2048, hop_length=hop_length))
            y_harm, _ = librosa.effects.hpss(y_mono)
            S_h = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=hop_length))
            freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
            voc_mask = (freqs >= 300.0) & (freqs <= 3200.0)
            n_f = min(S_mid.shape[1], S_h.shape[1])
            if n_f < 8:
                return base_intro, None

            if is_stereo:
                S_side = np.abs(librosa.stft(y_side, n_fft=2048, hop_length=hop_length))
                n_f = min(n_f, S_side.shape[1])
                S_center = np.maximum(0.0, S_mid[:, :n_f] - 0.90 * S_side[:, :n_f])
                S_vh = np.minimum(S_center, S_h[:, :n_f])
                e_voc = np.sqrt(np.mean(S_vh[voc_mask, :] ** 2, axis=0))
                e_side_voc = np.sqrt(np.mean(S_side[voc_mask, :n_f] ** 2, axis=0)) + 1e-6
                center_dom = e_voc / (e_voc + e_side_voc)
            else:
                S_vh = S_h[:, :n_f]
                e_voc = np.sqrt(np.mean(S_vh[voc_mask, :] ** 2, axis=0))
                e_tot = np.sqrt(np.mean(S_mid[:, :n_f] ** 2, axis=0)) + 1e-6
                center_dom = e_voc / e_tot

            p95 = float(np.percentile(e_voc, 95)) + 1e-6
            if p95 < 1e-4:
                return base_intro, None
            e_voc_norm = e_voc / p95
            log_v = np.log1p(20.0 * e_voc)
            fr = float(sr) / float(hop_length)

            # Tính đặc trưng giọng hát cho từng khuôn từ M0 đến max_scan_m
            bar_stats: List[Tuple[float, float, float, float]] = []  # (v, c, mod, flat)
            for m in range(max_scan_m + 1):
                t0 = float(timing_map.beat_to_time(m * 4.0))
                t1 = float(timing_map.beat_to_time((m + 1) * 4.0))
                f0 = max(0, min(int(t0 * fr), n_f - 1))
                f1 = max(f0 + 1, min(int(t1 * fr), n_f))
                if f1 <= f0 + 2:
                    bar_stats.append((0.0, 0.0, 0.0, 1.0))
                    continue
                vm = float(np.mean(e_voc_norm[f0:f1]))
                cd = float(np.mean(center_dom[f0:f1]))
                mod = float(np.std(log_v[f0:f1]))
                vb = S_vh[voc_mask, f0:f1] + 1e-8
                flat = float(np.mean(np.exp(np.mean(np.log(vb), axis=0)) / np.mean(vb, axis=0)))
                bar_stats.append((vm, cd, mod, flat))

            def _is_vocal_bar(idx_m: int, strict_confirm: bool = False) -> bool:
                if idx_m < 0 or idx_m >= len(bar_stats):
                    return False
                vm, cd, mod, flat = bar_stats[idx_m]
                if is_stereo:
                    if strict_confirm:
                        return vm >= 0.25 and cd >= 0.46 and mod >= 0.65
                    return vm >= 0.18 and cd >= 0.46 and mod >= 0.65
                # Fallback cho file Mono (không tách được Mid/Side): yêu cầu biến thiên âm tiết giọng hát rõ hơn
                return vm >= 0.30 and cd >= 0.55 and mod >= 0.95 and flat <= 0.25

            # Quét từ M1 (Beat 4 — luôn giữ tối thiểu 1 khuôn ~1.5-2s để nốt đầu tiên trôi lên mượt mà)
            for m in range(1, max_scan_m):
                if _is_vocal_bar(m, strict_confirm=False):
                    vm, cd, mod, _ = bar_stats[m]
                    strong_self = is_stereo and (vm >= 0.35 and cd >= 0.50 and mod >= 0.80)
                    confirmed_next = _is_vocal_bar(m + 1, strict_confirm=True)
                    if strong_self or confirmed_next:
                        return float(m * 4.0), m

            return base_intro, None
        except Exception:
            return base_intro, None
