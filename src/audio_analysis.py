import numpy as np
import librosa
from dataclasses import dataclass
from typing import Optional, Tuple, Callable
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
        target_bpm: Optional[float] = None
    ) -> Tuple[float, float]:
        """
        Dò chính xác BPM (độ phân giải 0.005 BPM qua Complex Phasor Resonance toàn bài)
        và khóa pha Offset theo kỹ thuật hợp nhất đa dải FFT (1024/2048/4096) từ DDC.
        """
        fine_hop = 256
        onset_env, ddc_kick_flux, fr = self.extract_ddc_multiscale_mel(y, hop_length=fine_hop)

        if target_bpm is not None and target_bpm > 0.0:
            det_bpm = float(target_bpm)
        else:
            pks = np.where((onset_env == maximum_filter1d(onset_env, size=9)) & (onset_env > 0.12))[0]
            if len(pks) < 8:
                det_bpm = 160.0
            else:
                ts = pks / fr
                ws = onset_env[pks]

                def _phasor_score(bpm_arr: np.ndarray) -> np.ndarray:
                    tm_mat = np.outer(bpm_arr / 60.0, ts) * (2.0 * np.pi)
                    p05 = np.abs(np.dot(np.exp(-0.5j * tm_mat), ws))
                    p1 = np.abs(np.dot(np.exp(-1.0j * tm_mat), ws))
                    p2 = np.abs(np.dot(np.exp(-2.0j * tm_mat), ws))
                    prior = np.where((bpm_arr >= 122.0) & (bpm_arr <= 208.0), 1.12, 1.0)
                    return (0.35 * p05 + p1 + 0.50 * p2) * prior

                coarse_bpms = np.arange(95.0, 240.0, 0.05)
                c_scores = _phasor_score(coarse_bpms)
                b0 = float(coarse_bpms[int(np.argmax(c_scores))])

                # Khử bội số 3/2 (ví dụ 232.5 BPM thực chất là nhịp 155.0 BPM)
                if b0 > 205.0 and (b0 / 1.5) >= 120.0:
                    sub_b = b0 / 1.5
                    if float(_phasor_score(np.array([sub_b]))[0]) >= 0.72 * float(np.max(c_scores)):
                        b0 = sub_b

                fine_bpms = np.arange(b0 - 0.25, b0 + 0.25, 0.005)
                f_scores = _phasor_score(fine_bpms)
                exact_bpm = float(fine_bpms[int(np.argmax(f_scores))])
                snapped = round(exact_bpm * 2.0) / 2.0
                det_bpm = snapped if abs(exact_bpm - snapped) < 0.08 else round(exact_bpm, 2)

        # Khóa pha Offset DDC: Quét xung Kick đa dải tần với lưới quét siêu mịn 0.5ms (0.0005s)
        beat_dur = 60.0 / det_bpm
        dur_sec = float(len(y)) / float(self.sr)
        best_shift = 0.0
        max_sc = -1.0

        num_shifts = max(100, int(beat_dur / 0.0005))
        shifts = np.linspace(0.0, beat_dur, num=num_shifts, endpoint=False)
        for shift in shifts:
            n_b = int((dur_sec - shift) / beat_dur)
            if n_b <= 0:
                continue
            idx = np.round((np.arange(n_b) * beat_dur + shift) * fr).astype(int)
            idx = idx[(idx >= 0) & (idx < len(ddc_kick_flux))]
            # Trọng số ưu tiên phần mở đầu bài hát (xác lập nhịp phách ban đầu)
            weights = np.exp(-0.012 * np.arange(len(idx)))
            sc = float(np.sum(ddc_kick_flux[idx] * weights))
            if sc > max_sc:
                max_sc = sc
                best_shift = float(shift)

        # Tầng 2 (Transient Phase Lock): Tinh chỉnh mịn bằng đỉnh Onset đã backtrack về đúng sườn tấn công thực tế!
        # Loại bỏ hoàn toàn lỗi lệch +38ms trước đây (librosa melspectrogram mặc định center=True không cần trừ lag -0.038s).
        try:
            o_env = librosa.onset.onset_strength(y=y, sr=self.sr, hop_length=fine_hop)
            o_frames = librosa.onset.onset_detect(
                onset_envelope=o_env, sr=self.sr, hop_length=fine_hop, backtrack=True
            )
            if len(o_frames) >= 16:
                o_times = librosa.frames_to_time(o_frames, sr=self.sr, hop_length=fine_hop)
                o_strengths = o_env[o_frames]
                strong_mask = o_strengths >= float(np.percentile(o_strengths, 50))
                strong_times = o_times[strong_mask]
                # Tính độ lệch có dấu (onset_time - nearest_beat_time) quanh best_shift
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
                    # Kẹp biên an toàn +/-22ms để không bao giờ nhảy sai phách, khóa chết về 0ms (+/-5ms)!
                    best_shift += float(np.clip(med_res, -0.022, 0.022))
        except Exception:
            pass

        # Giữ best_shift nằm gọn trong [0, beat_dur) -> #OFFSET = -best_shift (beat 0 tại t = +best_shift)
        best_shift = best_shift % beat_dur
        best_offset = -best_shift
        return det_bpm, best_offset

    def analyze(
        self,
        audio_path: str,
        target_bpm: Optional[float] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> AudioFeatures:
        if progress_cb:
            progress_cb(12)
        if log_fn:
            log_fn("[1/5] Đang giải mã file âm thanh...")
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))

        # Tách dải Trống (Percussive) và Giai điệu (Harmonic)
        if progress_cb:
            progress_cb(18)
        if log_fn:
            log_fn(f"[1/5] Đang tách dải Trống & Giai điệu ({duration:.1f}s)...")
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
            log_fn("[1/5] Đang phân tích đường giai điệu (Pitch Contour) & cấu trúc Điệp khúc (Chroma)...")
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
            log_fn("[1/5] Đang quét Mel-Spectrogram DDC đa dải tần & dò BPM/Offset Kick...")
        onset_activation, kick_flux, snare_flux, hihat_flux, _ = self.extract_ddc_multiband_fluxes(
            y, hop_length=self.hop_length
        )
        onset_frames = self.ddc_adaptive_peak_picking(onset_activation, window_size=7, delta=0.07)

        det_bpm, best_offset = self.detect_bpm_and_offset(y, audio_path, target_bpm=target_bpm)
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
            sr=self.sr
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
        for p in range(min_phrase_gap, n_phrases):
            if not active_flags[p]:
                continue
            best_q = None
            best_s = sim_threshold
            for q in range(0, p - min_phrase_gap + 1):
                if not active_flags[q]:
                    continue
                s = float(np.dot(vecs[p], vecs[q]))
                if s >= best_s:
                    best_s = s
                    best_q = q
            if best_q is not None:
                # Truy về câu gốc đầu tiên nếu q cũng là bản lặp
                sim_map[p] = sim_map.get(best_q, best_q)
        return sim_map

    @staticmethod
    def extract_ddc_tick_grid(
        features: AudioFeatures,
        timing_map,
        total_measures: int,
        window_sec: float = 0.032,
    ) -> np.ndarray:
        """
        Trích xuất lưới đặc trưng bắt beat chuẩn DDC (Dance Dance Convolution) trên từng vạch 1/16:
        Trả về mảng shape (total_measures * 16, 4) với 4 kênh chuẩn hóa [0.0 .. 1.0]:
          - [:, 0] onset_peak : Cường độ đỉnh Onset / Beat thực sự trúng vạch 1/16 này (ưu tiên cực mạnh đỉnh onset_frames)
          - [:, 1] bass_kick  : Xung Kick / Sub-bass trầm -> ánh xạ xuống hàng dưới (0=↙, 4=↘) và tâm (2=⏹)
          - [:, 2] high_lead  : Xung Snare / Hi-hat / Vocal-Lead cao -> ánh xạ lên hàng trên (1=↖, 3=↗)
          - [:, 3] sustain    : Mức ngân giai điệu / vocal không có xung trống -> ưu tiên Hold dài & Anchor Tap-Hold
        """
        n_ticks = max(0, int(total_measures) * 16)
        grid = np.zeros((n_ticks, 4), dtype=np.float32)
        if n_ticks == 0 or features is None:
            return grid

        fr = float(getattr(features, "frame_rate", 0.0) or 0.0)
        onset_act = getattr(features, "onset_activation", None)
        if fr <= 0.0 or onset_act is None or len(onset_act) == 0:
            return grid

        n_frames = len(onset_act)
        half_w = max(1, int(round(window_sec * fr)))

        def _norm_arr(arr):
            if arr is None or len(arr) == 0:
                return np.zeros(n_frames, dtype=np.float32)
            a = np.asarray(arr, dtype=np.float32)
            if len(a) < n_frames:
                a = np.pad(a, (0, n_frames - len(a)))
            else:
                a = a[:n_frames]
            p98 = float(np.percentile(a, 98)) if np.any(a > 0) else 1.0
            return np.clip(a / max(1e-5, p98), 0.0, 1.0)

        act_n = _norm_arr(onset_act)
        kick_n = _norm_arr(getattr(features, "kick_flux", None))
        snare_n = _norm_arr(getattr(features, "snare_flux", None))
        hihat_n = _norm_arr(getattr(features, "hihat_flux", None))
        harm_n = _norm_arr(getattr(features, "harmonic_rms_profile", None))
        pitch_n = _norm_arr(getattr(features, "melody_pitch_profile", None))

        # Đánh dấu các frame đỉnh DDC (onset_frames) vào mặt nạ nhị phân để thưởng bắt beat chính xác từng mili-giây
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

            local_act = float(np.max(act_n[f0:f1]))
            has_peak = float(np.max(peak_mask[f0:f1]))
            # DDC onset peak score: vừa sắc nét ở đỉnh onset_frames vừa giữ độ nhạy với transient phụ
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

            grid[tk, 0] = onset_sc
            grid[tk, 1] = bass_sc
            grid[tk, 2] = lead_sc
            grid[tk, 3] = sustain_sc

        return grid
