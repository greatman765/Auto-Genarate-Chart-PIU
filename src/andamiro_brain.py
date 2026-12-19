"""
Andamiro Musical Brain (Cách 3) — Module dùng chung cho:
1. Trích xuất dataset từ kho chart chính chủ Andamiro (nhẹ RAM < 1 GB).
2. Huấn luyện trên GPU miễn phí (Kaggle / Google Colab) hoặc CPU.
3. Suy luận Offline siêu nhanh (~1-2s trên CPU) bên trong Auto Generate Chart PIU.

Kiến trúc 2 tầng (Hierarchical Conv1D + 2-Layer BiGRU, ~240K tham số):
- Nhánh mịn (1/16): học đặt Note, Hold, Jump/Bracket, Breakthrough Hold và 5 Panel Single.
- Nhánh toàn bài (theo từng khuôn 4-beat): nhìn xuyên suốt cả bài để dự đoán:
  + Measure Role (REST / BREAKDOWN_HOLD / GROOVE_8TH / PRE_DROP_HOLD / BURST_MIX / CLIMAX_16TH)
  + Gimmick Trigger (Speed-Scroll / Vanish / Appear-Fake)
  + Co-op x2 Role (REST / RELAY_SOLO / UNISON / MIRROR / SWITCH_INTERLOCK) & Co-op Hold Break
"""

import os
import shutil
import subprocess
from typing import Any, Dict, Optional, Tuple
import numpy as np
import librosa

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch
import torch.nn as nn

_FFMPEG_CACHE: Optional[str] = None
_FFMPEG_CHECKED: bool = False


def _get_ffmpeg_bin() -> Optional[str]:
    """Tìm ffmpeg.exe trên máy để giải mã MP3/OGG nhanh gấp 20x so với audioread."""
    global _FFMPEG_CACHE, _FFMPEG_CHECKED
    if _FFMPEG_CHECKED:
        return _FFMPEG_CACHE
    _FFMPEG_CHECKED = True
    found = shutil.which("ffmpeg")
    if found:
        _FFMPEG_CACHE = found
        return found
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    for cand in (
        r"C:\ffmpeg\bin\ffmpeg.exe",
        os.path.join(desktop, "ffmpeg", "ffmpeg-5.1-full_build", "bin", "ffmpeg.exe"),
        os.path.join(desktop, "ffmpeg", "bin", "ffmpeg.exe"),
    ):
        if os.path.exists(cand):
            _FFMPEG_CACHE = cand
            return cand
    return None


def _fast_load_mono_audio(audio_path: str, sr: int = 16000, max_duration_sec: float = 360.0) -> Tuple[Optional[np.ndarray], int]:
    """Đọc audio mono 16kHz siêu tốc qua ffmpeg pipe (fallback về librosa nếu không có ffmpeg)."""
    ff = _get_ffmpeg_bin()
    if ff is not None:
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    ff, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-t", str(max_duration_sec),
                    "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
                ],
                capture_output=True,
                timeout=25,
                creationflags=creation_flags,
            )
            if proc.returncode == 0 and len(proc.stdout) >= sr * 4:
                y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                return y, sr
        except Exception:
            pass
    y, sr_loaded = librosa.load(audio_path, sr=sr, mono=True, duration=max_duration_sec)
    return y, sr_loaded


# Hằng số chuẩn dùng chung giữa Extractor, Trainer và Inference
AUDIO_FEAT_DIM = 28      # 11 multi-band + 5 HPSS/Pitch + 12 Chroma
COND_FEAT_DIM = 8        # 4 phase sin/cos + beat_strength + sec_per_16th + meter_norm + progress
TOTAL_FEAT_DIM = AUDIO_FEAT_DIM + COND_FEAT_DIM  # 36 chiều

MEASURE_ROLE_NAMES = (
    "REST",
    "BREAKDOWN_HOLD",
    "GROOVE_8TH",
    "PRE_DROP_HOLD",
    "BURST_MIX",
    "CLIMAX_16TH",
)

COOP_ROLE_NAMES = (
    "REST",
    "RELAY_SOLO",
    "UNISON_PARALLEL",
    "MIRROR_SYMMETRY",
    "SWITCH_INTERLOCK",
)


def extract_andamiro_audio_grid(
    audio_path: str,
    timing_map,
    sr: int = 16000,
    hop_length: int = 256,
    max_duration_sec: float = 360.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Trích xuất ma trận đặc trưng âm thanh 28 chiều khóa cứng theo từng vạch 1/16 (float32).
    Tối ưu RAM thấp: chỉ tải mono 16kHz (~23MB tối đa), chạy HPSS nhẹ & giải phóng ngay.

    Trả về:
      - audio_feats: np.ndarray shape (N_16th, 28), float32
      - sec_per_16th: np.ndarray shape (N_16th,), float32
      - duration_sec: float
    """
    y, sr_loaded = _fast_load_mono_audio(audio_path, sr=sr, max_duration_sec=max_duration_sec)
    if y is None or len(y) < sr_loaded:
        return np.zeros((0, AUDIO_FEAT_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32), 0.0

    duration_sec = float(len(y)) / float(sr_loaded)
    total_beats = timing_map.time_to_beat(duration_sec)
    n_16th = int(np.floor(total_beats * 4.0))
    # Làm tròn xuống bội số 16 (tròn khuôn 4-beat) để nhánh toàn bài gom khuôn sạch sẽ
    n_16th = (n_16th // 16) * 16
    if n_16th < 16:
        return np.zeros((0, AUDIO_FEAT_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32), duration_sec

    # 1. Tính 1 lần STFT duy nhất rồi tách Trống/Giai điệu trực tiếp trên phổ (nhanh gấp 4x so với iSTFT!)
    D_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop_length)).astype(np.float32)
    del y  # Giải phóng ngay mảng PCM thô
    mag_h, mag_p = librosa.decompose.hpss(D_mag, margin=1.0)
    power_total = D_mag ** 2
    power_h = mag_h ** 2

    # 2. Mel-Spectrogram 32 band trên âm thanh gốc (11 đặc trưng đa dải chuẩn)
    S = librosa.feature.melspectrogram(
        S=power_total, sr=sr_loaded, n_mels=32, fmin=30.0, fmax=7800.0
    )
    log_S = np.log1p(10.0 * S).astype(np.float32)
    diff_S = np.maximum(0.0, np.diff(log_S, axis=1, prepend=log_S[:, :1]))

    def _norm(arr: np.ndarray) -> np.ndarray:
        mx = float(np.max(arr))
        return (arr / mx).astype(np.float32) if mx > 1e-6 else np.zeros_like(arr, dtype=np.float32)

    b0 = _norm(np.mean(log_S[0:6, :], axis=0))     # Sub-bass / Kick
    b1 = _norm(np.mean(log_S[6:14, :], axis=0))    # Low-mid
    b2 = _norm(np.mean(log_S[14:24, :], axis=0))   # Mid / Snare / Vocal
    b3 = _norm(np.mean(log_S[24:32, :], axis=0))   # Hi-hat / Air
    f0 = _norm(np.mean(diff_S[0:6, :], axis=0))
    f1 = _norm(np.mean(diff_S[6:14, :], axis=0))
    f2 = _norm(np.mean(diff_S[14:24, :], axis=0))
    f3 = _norm(np.mean(diff_S[24:32, :], axis=0))
    onset_all = _norm(np.mean(diff_S, axis=0))
    rms_all = _norm(librosa.feature.rms(S=D_mag, frame_length=1024)[0])
    contrast = _norm(np.std(log_S, axis=0))

    # 3. 5 đặc trưng HPSS + Pitch Contour sạch trống
    rms_h_raw = librosa.feature.rms(S=mag_h, frame_length=1024)[0]
    rms_p_raw = librosa.feature.rms(S=mag_p, frame_length=1024)[0]
    harm_rms = _norm(rms_h_raw)
    perc_rms = _norm(rms_p_raw)
    mlen = min(len(rms_h_raw), len(rms_p_raw))
    perc_ratio = (rms_p_raw[:mlen] / (rms_p_raw[:mlen] + rms_h_raw[:mlen] + 1e-6)).astype(np.float32)

    cent_h = librosa.feature.spectral_centroid(S=mag_h, sr=sr_loaded)[0]
    active_m = harm_rms[:len(cent_h)] > 0.12
    if np.any(active_m):
        p10 = float(np.percentile(cent_h[active_m], 10))
        p90 = float(np.percentile(cent_h[active_m], 90))
    else:
        p10, p90 = 250.0, 2200.0
    mel_pitch = np.clip((cent_h - p10) / max(100.0, p90 - p10), 0.0, 1.0).astype(np.float32)
    mel_slope = np.clip(np.diff(mel_pitch, prepend=mel_pitch[:1]) * 4.0, -1.0, 1.0).astype(np.float32)

    # 4. 12 đặc trưng Chroma trên nhánh Harmonic
    chroma_h = librosa.feature.chroma_stft(S=power_h, sr=sr_loaded).astype(np.float32)

    # Hợp nhất toàn bộ frame-level features [28, n_frames]
    n_frames = min(
        len(b0), len(rms_all), len(harm_rms), len(perc_rms),
        len(perc_ratio), len(mel_pitch), chroma_h.shape[1]
    )
    frame_mat = np.vstack([
        b0[:n_frames], b1[:n_frames], b2[:n_frames], b3[:n_frames],
        f0[:n_frames], f1[:n_frames], f2[:n_frames], f3[:n_frames],
        onset_all[:n_frames], rms_all[:n_frames], contrast[:n_frames],
        harm_rms[:n_frames], perc_rms[:n_frames], perc_ratio[:n_frames],
        mel_pitch[:n_frames], mel_slope[:n_frames],
        chroma_h[:, :n_frames],
    ])  # (28, n_frames)

    # Lấy mẫu khóa chính xác vào từng vạch nhịp 1/16 theo thời gian thực
    fr = float(sr_loaded) / float(hop_length)
    beats = np.arange(n_16th, dtype=np.float64) * 0.25
    times = np.array([timing_map.beat_to_time(float(b)) for b in beats], dtype=np.float64)
    next_times = np.empty_like(times)
    next_times[:-1] = times[1:]
    next_times[-1] = times[-1] + (times[-1] - times[-2] if len(times) > 1 else 0.1)
    sec_per_16th = np.clip(next_times - times, 0.02, 0.80).astype(np.float32)

    audio_feats = np.zeros((n_16th, AUDIO_FEAT_DIM), dtype=np.float32)
    half_win = 1  # lấy cửa sổ nhỏ quanh tâm mỗi vạch 1/16 để chống nhiễu 1 frame
    frame_idxs = np.clip(np.round(times * fr).astype(np.int32), 0, n_frames - 1)
    for i, fi in enumerate(frame_idxs):
        lo = max(0, fi - half_win)
        hi = min(n_frames, fi + half_win + 1)
        # Flux/Onset lấy max cục bộ để không mờ đỉnh trống; năng lượng/chroma lấy mean
        seg = frame_mat[:, lo:hi]
        audio_feats[i] = np.mean(seg, axis=1)
        audio_feats[i, 4:9] = np.max(seg[4:9], axis=1)

    return audio_feats, sec_per_16th, duration_sec


def build_andamiro_input_tensor(
    audio_feats: np.ndarray,
    sec_per_16th: np.ndarray,
    target_meter: int,
) -> np.ndarray:
    """Ghép 28 chiều âm thanh + 8 chiều ngữ cảnh nhịp/độ khó thành tensor (T, 36) float32."""
    n = len(audio_feats)
    if n == 0:
        return np.zeros((0, TOTAL_FEAT_DIM), dtype=np.float32)

    idx = np.arange(n, dtype=np.float32)
    bar_angle = (2.0 * np.pi) * ((idx % 16.0) / 16.0)
    phrase_angle = (2.0 * np.pi) * ((idx % 64.0) / 64.0)

    mod16 = np.arange(n) % 16
    beat_strength = np.zeros(n, dtype=np.float32)
    beat_strength[mod16 == 0] = 1.0
    beat_strength[(mod16 == 8)] = 0.75
    beat_strength[(mod16 == 4) | (mod16 == 12)] = 0.55
    beat_strength[(mod16 % 4 == 2)] = 0.25

    dt_norm = np.clip((sec_per_16th.astype(np.float32) - 0.05) / 0.20, 0.0, 1.5)
    meter_norm = np.full(n, np.clip((float(target_meter) - 8.0) / 15.0, 0.0, 1.2), dtype=np.float32)
    progress = idx / max(1.0, float(n - 1))

    cond = np.stack([
        np.sin(bar_angle),
        np.cos(bar_angle),
        np.sin(phrase_angle),
        np.cos(phrase_angle),
        beat_strength,
        dt_norm,
        meter_norm,
        progress,
    ], axis=1).astype(np.float32)

    return np.concatenate([audio_feats.astype(np.float32), cond], axis=1)


class AndamiroMusicalBrainNet(nn.Module):
    """
    Mạng cảm nhạc 2 tầng chuẩn Andamiro (~240K tham số, < 1.2MB checkpoint):
    - Nhánh mịn (T bước 1/16): Conv1D đa tỷ lệ + BiGRU 2 tầng.
    - Nhánh toàn bài (M = T // 16 khuôn): Pool từng khuôn -> BiGRU 2 tầng nhìn toàn bài hát!
    - Cross-scale fusion: đưa hiểu biết toàn bài phản hồi lại từng vạch 1/16.
    """
    def __init__(self, in_features: int = TOTAL_FEAT_DIM, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fine_conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.fine_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        # Nhánh toàn bài (gom 16 bước = 1 khuôn -> mean + max = 4*H -> project về H)
        self.measure_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.measure_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        # Các đầu dự đoán cấp KHUÔN NHẠC (toàn bài)
        self.measure_role_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(MEASURE_ROLE_NAMES)),  # 6 lớp vai trò câu nhạc
        )
        self.gimmick_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),  # [speed/scroll, vanish, appear/fake]
        )
        self.coop_role_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(COOP_ROLE_NAMES)),  # 5 lớp đội hình Co-op x2
        )
        self.coop_break_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),  # Xác suất Hold nghỉ đột phá Co-op
        )
        # Cross-scale fusion -> dự đoán cấp VẠCH 1/16
        self.grid_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),  # [p_note, p_hold, p_jump, p_breakthrough_hold]
        )
        self.panel_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 5),  # 5 panel Single (DL, UL, C, UR, DR)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: (B, T, 36), yêu cầu T là bội số 16 (tự pad nếu lẻ)
        bsz, t_orig, fdim = x.shape
        rem = t_orig % 16
        if rem != 0:
            pad_len = 16 - rem
            x = torch.cat([x, x[:, -1:, :].repeat(1, pad_len, 1)], dim=1)
        t_pad = x.shape[1]
        n_m = t_pad // 16

        h = self.fine_conv(x.transpose(1, 2)).transpose(1, 2)  # (B, T, H)
        h_fine, _ = self.fine_gru(h)                           # (B, T, 2H)

        # Gom từng khuôn 16 vạch 1/16
        h_m_view = h_fine.view(bsz, n_m, 16, self.hidden_dim * 2)
        m_mean = h_m_view.mean(dim=2)
        m_max = h_m_view.max(dim=2).values
        m_in = self.measure_proj(torch.cat([m_mean, m_max], dim=-1))  # (B, M, H)
        h_meas, _ = self.measure_gru(m_in)                             # (B, M, 2H)

        # Phát ngược bối cảnh toàn bài xuống từng vạch 1/16
        h_meas_up = h_meas.repeat_interleave(16, dim=1)               # (B, T, 2H)
        h_fused = torch.cat([h_fine, h_meas_up], dim=-1)              # (B, T, 4H)

        grid_logits = self.grid_head(h_fused)[:, :t_orig, :]
        panel_logits = self.panel_head(h_fused)[:, :t_orig, :]

        return {
            "grid": grid_logits,                                # (B, T, 4)
            "panel": panel_logits,                              # (B, T, 5)
            "measure_role": self.measure_role_head(h_meas),     # (B, M, 6)
            "gimmick": self.gimmick_head(h_meas),               # (B, M, 3)
            "coop_role": self.coop_role_head(h_meas),           # (B, M, 5)
            "coop_break": self.coop_break_head(h_meas),         # (B, M, 1)
        }


class AndamiroBrainAdvisor:
    """
    Wrapper suy luận Offline cho model `assets/models/andamiro_brain.pt` sau khi train xong.
    - Nếu chưa có file `andamiro_brain.pt`: `is_ready = False` -> tool tự dùng Đôi Tai Offline hiện tại.
    - Khi người dùng thả file `andamiro_brain.pt` vào `assets/models/`: tự động kích hoạt 100%!
    """
    DEFAULT_MODEL_PATH = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "assets", "models", "andamiro_brain.pt")
    )

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.model: Optional[AndamiroMusicalBrainNet] = None
        self.is_ready: bool = False

        if os.path.exists(self.model_path):
            try:
                ckpt = torch.load(self.model_path, map_location="cpu")
                ver = str(ckpt.get("version", "")) if isinstance(ckpt, dict) else ""
                if ver != "andamiro_brain_v2":
                    print(
                        f"[AndamiroBrain] Bỏ qua checkpoint cũ '{ver or 'unknown'}' "
                        "(bị lỗi lệch nhịp split-BPM ở dataset v1). Hãy train lại bản v2 (~2 phút trên Colab)!"
                    )
                    return
                sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                hdim = int(ckpt.get("hidden_dim", 64)) if isinstance(ckpt, dict) else 64
                net = AndamiroMusicalBrainNet(in_features=TOTAL_FEAT_DIM, hidden_dim=hdim)
                net.load_state_dict(sd, strict=True)
                net.eval()
                self.model = net
                self.is_ready = True
            except Exception as exc:
                print(f"[AndamiroBrain] Không thể nạp model tại {self.model_path}: {exc}")

    def predict(
        self,
        audio_path: str,
        timing_map,
        target_meter: int,
    ) -> Optional[Dict[str, np.ndarray]]:
        if not self.is_ready or self.model is None:
            return None
        audio_feats, sec_per_16th, _ = extract_andamiro_audio_grid(audio_path, timing_map)
        if len(audio_feats) < 16:
            return None
        x_np = build_andamiro_input_tensor(audio_feats, sec_per_16th, target_meter)
        n_ticks = len(x_np)
        n_m = n_ticks // 16
        win_m = 64

        with torch.no_grad():
            if n_m <= win_m:
                x_t = torch.from_numpy(x_np).unsqueeze(0)
                out = self.model(x_t)
                grid_p = torch.sigmoid(out["grid"][0]).cpu().numpy()
                panel_p = torch.sigmoid(out["panel"][0]).cpu().numpy()
                role_p = torch.softmax(out["measure_role"][0], dim=-1).cpu().numpy()
                gimmick_p = torch.sigmoid(out["gimmick"][0]).cpu().numpy()
                coop_p = torch.softmax(out["coop_role"][0], dim=-1).cpu().numpy()
                coop_brk_p = torch.sigmoid(out["coop_break"][0, :, 0]).cpu().numpy()
            else:
                # Cửa sổ trượt chồng lấp 64 khuôn (trùng kích thước train v2) để BiGRU giữ ổn định suốt bài dài
                stride_m = 32
                grid_acc = np.zeros((n_ticks, 4), dtype=np.float32)
                panel_acc = np.zeros((n_ticks, 5), dtype=np.float32)
                t_w = np.zeros((n_ticks, 1), dtype=np.float32)
                role_acc = np.zeros((n_m, len(MEASURE_ROLE_NAMES)), dtype=np.float32)
                gim_acc = np.zeros((n_m, 3), dtype=np.float32)
                coop_acc = np.zeros((n_m, len(COOP_ROLE_NAMES)), dtype=np.float32)
                cbrk_acc = np.zeros((n_m,), dtype=np.float32)
                m_w = np.zeros((n_m, 1), dtype=np.float32)

                starts = list(range(0, max(1, n_m - win_m + 1), stride_m))
                if starts[-1] + win_m < n_m:
                    starts.append(max(0, n_m - win_m))

                for sm in starts:
                    em = min(n_m, sm + win_m)
                    st, et = sm * 16, em * 16
                    xw = torch.from_numpy(x_np[st:et]).unsqueeze(0)
                    ow = self.model(xw)
                    # Trọng số tam giác ưu tiên phần giữa cửa sổ để chuyển tiếp siêu mượt
                    lm = em - sm
                    mw = np.hanning(lm + 2)[1:-1].astype(np.float32) if lm > 2 else np.ones(lm, dtype=np.float32)
                    mw = np.maximum(mw, 0.15)
                    tw = np.repeat(mw, 16)[:, None]
                    mw2 = mw[:, None]

                    grid_acc[st:et] += torch.sigmoid(ow["grid"][0]).cpu().numpy() * tw
                    panel_acc[st:et] += torch.sigmoid(ow["panel"][0]).cpu().numpy() * tw
                    t_w[st:et] += tw

                    role_acc[sm:em] += torch.softmax(ow["measure_role"][0], dim=-1).cpu().numpy() * mw2
                    gim_acc[sm:em] += torch.sigmoid(ow["gimmick"][0]).cpu().numpy() * mw2
                    coop_acc[sm:em] += torch.softmax(ow["coop_role"][0], dim=-1).cpu().numpy() * mw2
                    cbrk_acc[sm:em] += torch.sigmoid(ow["coop_break"][0, :, 0]).cpu().numpy() * mw
                    m_w[sm:em] += mw2

                grid_p = grid_acc / np.maximum(t_w, 1e-6)
                panel_p = panel_acc / np.maximum(t_w, 1e-6)
                role_p = role_acc / np.maximum(m_w, 1e-6)
                gimmick_p = gim_acc / np.maximum(m_w, 1e-6)
                coop_p = coop_acc / np.maximum(m_w, 1e-6)
                coop_brk_p = cbrk_acc / np.maximum(m_w[:, 0], 1e-6)

        return {
            "grid_probs": grid_p,
            "panel_probs": panel_p,
            "measure_role_probs": role_p,
            "gimmick_probs": gimmick_p,
            "coop_role_probs": coop_p,
            "coop_break_probs": coop_brk_p,
        }
