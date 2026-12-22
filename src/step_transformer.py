"""
PIU Stepmaker Transformer (Offline CPU Inference) cho Pump-Single (5 nút) & Co-op x2 (10 nút).

Hỗ trợ tự động cả 2 thế hệ model (ưu tiên V2 nếu đã train trên Colab A100, fallback mượt về V1):
  - `assets/models/piu_step_transformer_v2.pt` (V2: 36 token gồm 3-nút chụm 10101/01110/01101/10110/11100/00111
                                                 + Hold đôi 20002/02020/20020/02002 + 22 đặc trưng lặp sắc âm & ngân!)
  - `assets/models/piu_step_transformer.pt`    (V1: 26 token, 16 đặc trưng — tương thích ngược 100%)
  - `assets/models/piu_coop_transformer.pt`    (Co-op x2 10 nút tách P1/P2)

Chạy 100% offline trên CPU bình thường, tự fallback êm nếu không có file `.pt`.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.app_paths import resource_path
from src.timing import PiecewiseTimingMap

SINGLE_VOCAB = 26
SINGLE_VOCAB_V2 = 36
COOP_VOCAB = 32
FEAT_DIM = 16
FEAT_DIM_V2 = 22

SINGLE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 3), (0, 3), (1, 4),
    (0, 2), (1, 2), (2, 3), (2, 4),
    (0, 1), (3, 4),
)
PAIR_TO_ID: Dict[Tuple[int, int], int] = {p: 10 + i for i, p in enumerate(SINGLE_PAIRS)}

# 6 dáng 3 nút chụm chân chuẩn PIU (IDs 26..31 trong V2)
SINGLE_TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (1, 2, 4),  # 26: 01101 (chéo trái-trên + tâm + phải-dưới)
    (0, 2, 3),  # 27: 10110 (chéo trái-dưới + tâm + phải-trên)
    (0, 1, 2),  # 28: 11100 (3 nút bên trái)
    (2, 3, 4),  # 29: 00111 (3 nút bên phải)
    (0, 2, 4),  # 30: 10101 (chữ V dưới)
    (1, 2, 3),  # 31: 01110 (chữ V trên)
)
TRIPLE_TO_ID: Dict[Tuple[int, int, int], int] = {t: 26 + i for i, t in enumerate(SINGLE_TRIPLES)}
TRIPLE_ID_TO_ROW: Dict[int, str] = {
    26 + i: "".join("1" if ln in t else "0" for ln in range(5))
    for i, t in enumerate(SINGLE_TRIPLES)
}

# 4 dáng Hold đôi 2 chân mở câu chuẩn PIU (IDs 32..35 trong V2)
DOUBLE_HOLD_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4),  # 32: 20002 (2 xanh)
    (1, 3),  # 33: 02020 (2 đỏ)
    (0, 3),  # 34: 20020 (chéo ↙+↗)
    (1, 4),  # 35: 02002 (chéo ↖+↘)
)
DOUBLE_HOLD_TO_ID: Dict[Tuple[int, int], int] = {p: 32 + i for i, p in enumerate(DOUBLE_HOLD_PAIRS)}
DOUBLE_HOLD_ID_TO_ROW: Dict[int, str] = {
    32 + i: "".join("2" if ln in p else "0" for ln in range(5))
    for i, p in enumerate(DOUBLE_HOLD_PAIRS)
}

_SINGLE_MODEL_CACHE: Dict[str, "PIUStepTransformer"] = {}
_COOP_MODEL_CACHE: Dict[str, "PIUCoopTransformer"] = {}
_AUDIO_FRAME_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}


def _find_ffmpeg() -> Optional[str]:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    for cand in (
        r"C:\ffmpeg\bin\ffmpeg.exe",
        os.path.join(os.path.expanduser("~"), "Desktop", "ffmpeg", "ffmpeg-5.1-full_build", "bin", "ffmpeg.exe"),
        r"C:\ffmpeg\ffmpeg.exe",
    ):
        if os.path.exists(cand):
            return cand
    return None


def _extract_fast_audio_frames(
    audio_path: str, sr: int = 16000, hop: int = 256, nfft: int = 1024
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Trích xuất nhanh đặc trưng âm thanh 8 chiều + chữ ký sắc âm 12 dải (khớp 100% với tools/extract_step_dataset.py).
    Trả về `(feats_8d, timbre_12d_norm, frame_rate, dur_sec)`.
    """
    ap = os.path.abspath(audio_path)
    if ap in _AUDIO_FRAME_CACHE:
        return _AUDIO_FRAME_CACHE[ap]

    y = None
    ff = _find_ffmpeg()
    if ff and os.path.exists(ap):
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    ff, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", ap, "-t", "360",
                    "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
                ],
                capture_output=True, timeout=20, creationflags=flags,
            )
            if proc.returncode == 0 and len(proc.stdout) >= sr * 4:
                y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        except Exception:
            y = None
    if y is None:
        import librosa
        y, _ = librosa.load(ap, sr=sr, mono=True, duration=360.0)
        y = y.astype(np.float32)

    dur_sec = max(1.0, float(len(y)) / float(sr))
    n_frames = max(1, (len(y) - nfft) // hop + 1)
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
        n_frames = 1
    stride = y.strides[0]
    frames = np.lib.stride_tricks.as_strided(y, shape=(n_frames, nfft), strides=(hop * stride, stride))
    win = np.hanning(nfft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)).astype(np.float32)
    log_s = np.log1p(10.0 * spec)

    freqs = np.linspace(0.0, sr / 2.0, nfft // 2 + 1, dtype=np.float32)
    b_mask = (freqs >= 25.0) & (freqs < 200.0)
    m_mask = (freqs >= 200.0) & (freqs < 2200.0)
    h_mask = (freqs >= 2200.0) & (freqs <= 8000.0)

    def _norm98(a: np.ndarray) -> np.ndarray:
        p98 = float(np.percentile(a, 98)) if len(a) > 0 and np.any(a > 0) else 1.0
        return np.clip(a / max(1e-5, p98), 0.0, 1.0)

    bass = _norm98(np.mean(log_s[:, b_mask], axis=1))
    mid = _norm98(np.mean(log_s[:, m_mask], axis=1))
    high = _norm98(np.mean(log_s[:, h_mask], axis=1))

    diff = np.maximum(0.0, np.diff(log_s, axis=0, prepend=log_s[:1]))
    onset = _norm98(np.mean(diff, axis=1))
    rms = _norm98(np.sqrt(np.mean(frames * frames, axis=1) + 1e-10))
    sustain = np.clip(rms * (1.0 - 0.8 * onset), 0.0, 1.0)

    denom = np.sum(spec, axis=1) + 1e-6
    centroid = np.sum(spec * freqs[None, :], axis=1) / denom
    pitch_h = np.clip((centroid - 200.0) / 3800.0, 0.0, 1.0)
    pitch_slope = np.clip(np.diff(pitch_h, prepend=pitch_h[:1]) * 4.0, -1.0, 1.0)

    # Chữ ký sắc âm 12 dải tần log (40Hz..7000Hz) đã chuẩn hóa L2 để đo độ giống nhau giữa các cú đánh liên tiếp!
    band_edges = np.geomspace(40.0, 7000.0, 13, dtype=np.float32)
    timbre12 = np.zeros((n_frames, 12), dtype=np.float32)
    for bi in range(12):
        msk = (freqs >= band_edges[bi]) & (freqs < band_edges[bi + 1])
        if np.any(msk):
            timbre12[:, bi] = np.mean(log_s[:, msk], axis=1)
    t_norm = np.linalg.norm(timbre12, axis=1, keepdims=True) + 1e-6
    timbre12 = timbre12 / t_norm

    feats = np.stack([bass, mid, high, onset, sustain, pitch_h, pitch_slope, rms], axis=1).astype(np.float32)
    fr = float(sr) / float(hop)
    _AUDIO_FRAME_CACHE[ap] = (feats, timbre12, fr, dur_sec)
    return feats, timbre12, fr, dur_sec


def build_event_feature_matrix(
    beats: List[float],
    timing_map: PiecewiseTimingMap,
    audio_path: str,
    meter: int,
    feat_dim: int = FEAT_DIM,
) -> np.ndarray:
    """
    Xây ma trận đặc trưng sự kiện `(N, feat_dim)` float32:
      - `feat_dim == 16`: chuẩn V1 & Co-op (100% tương thích ngược).
      - `feat_dim == 22`: chuẩn V2 Musical (bổ sung `sim_prev1`, `sim_prev2`, `sustain_span`,
                          `bass_contrast`, `vocal_mid_ratio`, `active_hold_flag`).
    """
    n = len(beats)
    dim_out = FEAT_DIM_V2 if feat_dim >= FEAT_DIM_V2 else FEAT_DIM
    out = np.zeros((n, dim_out), dtype=np.float32)
    if n == 0:
        return out
    audio_frames, timbre12, fr, dur_sec = _extract_fast_audio_frames(audio_path)
    times = [timing_map.beat_to_time(b) for b in beats]
    n_f = len(audio_frames)

    bar_sim_cache: Dict[int, float] = {}

    def _bar_sim(m_idx: int) -> float:
        if m_idx in bar_sim_cache:
            return bar_sim_cache[m_idx]
        if m_idx <= 0:
            bar_sim_cache[m_idx] = 0.0
            return 0.0
        fa = max(0, min(int(timing_map.beat_to_time((m_idx - 1) * 4.0) * fr), n_f - 1))
        fb = max(fa + 1, min(int(timing_map.beat_to_time(m_idx * 4.0) * fr), n_f))
        fc = max(fb + 1, min(int(timing_map.beat_to_time((m_idx + 1) * 4.0) * fr), n_f))
        if fb - fa < 4 or fc - fb < 4:
            bar_sim_cache[m_idx] = 0.0
            return 0.0
        idx1 = np.linspace(fa, fb - 1, 8).astype(int)
        idx2 = np.linspace(fb, fc - 1, 8).astype(int)
        v1 = audio_frames[idx1, :4].reshape(-1)
        v2 = audio_frames[idx2, :4].reshape(-1)
        v1 = v1 - float(np.mean(v1))
        v2 = v2 - float(np.mean(v2))
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        s = float(np.dot(v1, v2) / (n1 * n2)) if (n1 > 1e-6 and n2 > 1e-6) else 0.0
        bar_sim_cache[m_idx] = max(-1.0, min(1.0, s))
        return bar_sim_cache[m_idx]

    meter_norm = float(np.clip((meter - 8.0) / 16.0, 0.0, 1.0))
    dur_safe = max(10.0, float(dur_sec))
    f_indices = [max(0, min(int(round(t * fr)), n_f - 1)) for t in times]

    for i in range(n):
        b = beats[i]
        t = times[i]
        dt_prev = min(2.0, max(0.0, t - times[i - 1])) if i > 0 else 0.5
        dt_next = min(2.0, max(0.0, times[i + 1] - t)) if i + 1 < n else 0.5
        phase = (b % 4.0) * (0.5 * math.pi)
        bpm_loc = float(timing_map.get_bpm_at_beat(b))
        bpm_norm = float(np.clip((bpm_loc - 100.0) / 140.0, 0.0, 1.5))
        prog = float(np.clip(t / dur_safe, 0.0, 1.0))
        fi = f_indices[i]

        out[i, 0] = dt_prev
        out[i, 1] = dt_next
        out[i, 2] = math.sin(phase)
        out[i, 3] = math.cos(phase)
        out[i, 4] = bpm_norm
        out[i, 5] = meter_norm
        out[i, 6] = prog
        out[i, 7:15] = audio_frames[fi]
        out[i, 15] = _bar_sim(int(b // 4.0))

        if dim_out >= FEAT_DIM_V2:
            # 16: Độ giống sắc âm với cú đánh ngay trước (phát hiện chuỗi lặp tằng-tằng-tằng / đùng-đùng-đùng!)
            if i >= 1 and dt_prev <= 1.2:
                sim1 = float(np.dot(timbre12[fi], timbre12[f_indices[i - 1]]))
                out[i, 16] = float(np.clip(sim1, 0.0, 1.0))
            # 17: Độ giống sắc âm với cú đánh cách 2 bước (nhận diện lặp 3 phát liên tiếp!)
            if i >= 2 and (t - times[i - 2]) <= 2.0:
                sim2 = float(np.dot(timbre12[fi], timbre12[f_indices[i - 2]]))
                out[i, 17] = float(np.clip(sim2, 0.0, 1.0))
            # 18: Độ ngân nền (sustain) trải dài từ cú đánh hiện tại sang cú kế tiếp -> kích hoạt Short/Long Hold!
            fi_nxt = f_indices[i + 1] if i + 1 < n else min(n_f - 1, fi + int(round(0.35 * fr)))
            fi_hi = max(fi + 1, min(n_f, max(fi_nxt, fi + 2)))
            out[i, 18] = float(np.mean(audio_frames[fi:fi_hi, 4]))
            # 19: Độ tương phản bass đột ngột (so với vùng 0.10–0.32s trước) -> đỉnh ĐÙNG chụm 3 nút!
            pre_lo = max(0, fi - int(round(0.32 * fr)))
            pre_hi = max(pre_lo + 1, fi - int(round(0.08 * fr)))
            pre_bass = float(np.min(audio_frames[pre_lo:pre_hi, 0])) if pre_hi > pre_lo else 0.0
            out[i, 19] = float(np.clip(audio_frames[fi, 0] - pre_bass, 0.0, 1.0))
            # 20: Tỉ lệ dải mid/vocal so với tổng phổ (phân biệt câu hát với trống kick)
            b_v, m_v, h_v = float(audio_frames[fi, 0]), float(audio_frames[fi, 1]), float(audio_frames[fi, 2])
            out[i, 20] = float(m_v / max(1e-4, b_v + m_v + h_v))
            # 21: active_hold_flag (sẽ được cập nhật động lúc suy luận hoặc gán từ ground-truth lúc trích xuất dataset)
            out[i, 21] = 0.0
    return out


def row_to_single_token(row: str, vocab_size: int = SINGLE_VOCAB) -> Optional[int]:
    """Chuyển hàng 5 ký tự ('0','1','2','3') sang token ID (0..25 cho V1 hoặc 0..35 cho V2)."""
    if len(row) != 5:
        return None
    taps = [i for i, c in enumerate(row) if c == "1"]
    heads = [i for i, c in enumerate(row) if c == "2"]
    tails = [i for i, c in enumerate(row) if c == "3"]
    active = sorted(taps + heads)
    if not active and tails:
        return 25
    if len(active) == 1:
        ln = active[0]
        if heads:
            return (20 + ln) if tails else (5 + ln)
        return ln
    if len(active) == 2:
        pair = (active[0], active[1])
        if vocab_size >= SINGLE_VOCAB_V2 and len(heads) == 2 and pair in DOUBLE_HOLD_TO_ID:
            return DOUBLE_HOLD_TO_ID[pair]
        return PAIR_TO_ID.get(pair)
    if len(active) == 3 and vocab_size >= SINGLE_VOCAB_V2:
        return TRIPLE_TO_ID.get((active[0], active[1], active[2]))
    return None


class PIUStepTransformer(nn.Module):
    """Causal Transformer Decoder (5-panel Pump-Single Stepmaker — hỗ trợ cả V1 26-tok & V2 36-tok)."""

    def __init__(
        self,
        vocab_size: int = SINGLE_VOCAB,
        feat_dim: int = FEAT_DIM,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        max_len: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.feat_dim = feat_dim
        self.bos_id = vocab_size
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, prev_tokens: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        _, T = prev_tokens.shape
        pos = torch.arange(T, device=prev_tokens.device).unsqueeze(0)
        x = self.tok_emb(prev_tokens) + self.feat_proj(feats) + self.pos_emb(pos)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=prev_tokens.device), diagonal=1)
        h = self.blocks(x, mask=mask)
        return self.head(self.ln_f(h))


class PIUCoopTransformer(nn.Module):
    """Causal Transformer Decoder (Co-op x2 10-panel dual P1+P2 heads)."""

    def __init__(
        self,
        vocab_size: int = COOP_VOCAB,
        feat_dim: int = FEAT_DIM,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        max_len: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.feat_dim = feat_dim
        self.bos_id = vocab_size
        self.max_len = max_len
        self.p1_emb = nn.Embedding(vocab_size + 1, d_model)
        self.p2_emb = nn.Embedding(vocab_size + 1, d_model)
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head_p1 = nn.Linear(d_model, vocab_size)
        self.head_p2 = nn.Linear(d_model, vocab_size)

    def forward(self, prev_p1: torch.Tensor, prev_p2: torch.Tensor, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, T = prev_p1.shape
        pos = torch.arange(T, device=prev_p1.device).unsqueeze(0)
        x = self.p1_emb(prev_p1) + self.p2_emb(prev_p2) + self.feat_proj(feats) + self.pos_emb(pos)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=prev_p1.device), diagonal=1)
        h = self.ln_f(self.blocks(x, mask=mask))
        return self.head_p1(h), self.head_p2(h)


class PIUStepAdvisor:
    """Bộ cố vấn Stepmaker Transformer 5 nút cho Pump-Single (tự động ưu tiên V2, fallback V1)."""

    V2_PATH = resource_path("assets", "models", "piu_step_transformer_v2.pt")
    DEFAULT_PATH = resource_path("assets", "models", "piu_step_transformer.pt")

    def __init__(self, model_path: Optional[str] = None, ctx_len: int = 48) -> None:
        if model_path:
            self.model_path = os.path.abspath(model_path)
        elif os.path.exists(self.V2_PATH):
            self.model_path = os.path.abspath(self.V2_PATH)
        else:
            self.model_path = os.path.abspath(self.DEFAULT_PATH)
        self.ctx_len = max(16, min(128, int(ctx_len)))
        self.model: Optional[PIUStepTransformer] = None
        self.vocab_size: int = SINGLE_VOCAB
        self.feat_dim: int = FEAT_DIM
        self.is_v2: bool = False
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _SINGLE_MODEL_CACHE:
            net = _SINGLE_MODEL_CACHE[self.model_path]
            self.model = net
            self.vocab_size = net.vocab_size
            self.feat_dim = net.feat_dim
            self.is_v2 = (self.vocab_size >= SINGLE_VOCAB_V2 and self.feat_dim >= FEAT_DIM_V2)
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            v_sz = int(ckpt.get("vocab_size", SINGLE_VOCAB))
            f_dim = int(ckpt.get("feat_dim", FEAT_DIM))
            net = PIUStepTransformer(
                vocab_size=v_sz,
                feat_dim=f_dim,
                d_model=int(ckpt.get("d_model", 256)),
                nhead=int(ckpt.get("nhead", 8)),
                num_layers=int(ckpt.get("num_layers", 6)),
                max_len=int(ckpt.get("max_len", 128)),
                dropout=0.0,
            )
            sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
            net.load_state_dict(sd, strict=True)
            net.eval()
            _SINGLE_MODEL_CACHE[self.model_path] = net
            self.model = net
            self.vocab_size = v_sz
            self.feat_dim = f_dim
            self.is_v2 = (v_sz >= SINGLE_VOCAB_V2 and f_dim >= FEAT_DIM_V2)
            self.is_ready = True
        except Exception:
            self.is_ready = False

    def predict_next_logprobs(
        self,
        history_tokens: List[int],
        feats_matrix: np.ndarray,
        cur_idx: int,
        active_hold_now: bool = False,
    ) -> Optional[np.ndarray]:
        """Trả về log-softmax `(vocab_size,)` cho bước tại `cur_idx` dựa trên tối đa `ctx_len` bước trước + đặc trưng nhạc."""
        if not self.is_ready or self.model is None or cur_idx < 0 or cur_idx >= len(feats_matrix):
            return None
        w_start = max(0, cur_idx - self.ctx_len + 1)
        L = cur_idx - w_start + 1
        prev_arr = np.full(L, self.vocab_size, dtype=np.int64)
        hist_len = len(history_tokens)
        if L > 1 and hist_len > 0:
            take = min(L - 1, hist_len)
            prev_arr[L - take:L] = history_tokens[hist_len - take:hist_len]
        f_win = feats_matrix[w_start:cur_idx + 1, :self.feat_dim].copy()
        if self.feat_dim >= FEAT_DIM_V2 and f_win.shape[1] >= FEAT_DIM_V2:
            f_win[-1, 21] = 1.0 if active_hold_now else 0.0
        with torch.no_grad():
            pt = torch.from_numpy(prev_arr).unsqueeze(0)
            ft = torch.from_numpy(f_win).unsqueeze(0)
            logits = self.model(pt, ft)[0, -1]
            lp = F.log_softmax(logits, dim=-1).numpy()
        return lp


class PIUCoopAdvisor:
    """Bộ cố vấn Co-op x2 10 nút (tách P1/P2) đã train từ 321 chart Co-op chính hãng."""

    DEFAULT_PATH = resource_path("assets", "models", "piu_coop_transformer.pt")

    def __init__(self, model_path: Optional[str] = None, ctx_len: int = 48) -> None:
        self.model_path = os.path.abspath(model_path or self.DEFAULT_PATH)
        self.ctx_len = max(16, min(128, int(ctx_len)))
        self.model: Optional[PIUCoopTransformer] = None
        self.feat_dim: int = FEAT_DIM
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _COOP_MODEL_CACHE:
            net = _COOP_MODEL_CACHE[self.model_path]
            self.model = net
            self.feat_dim = net.feat_dim
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            f_dim = int(ckpt.get("feat_dim", FEAT_DIM))
            net = PIUCoopTransformer(
                vocab_size=int(ckpt.get("vocab_size", COOP_VOCAB)),
                feat_dim=f_dim,
                d_model=int(ckpt.get("d_model", 192)),
                nhead=int(ckpt.get("nhead", 6)),
                num_layers=int(ckpt.get("num_layers", 4)),
                max_len=int(ckpt.get("max_len", 128)),
                dropout=0.0,
            )
            sd = {k: v.float() for k, v in ckpt["state_dict"].items()}
            net.load_state_dict(sd, strict=True)
            net.eval()
            _COOP_MODEL_CACHE[self.model_path] = net
            self.model = net
            self.feat_dim = f_dim
            self.is_ready = True
        except Exception:
            self.is_ready = False

    def predict_next_pair_logprobs(
        self,
        hist_p1: List[int],
        hist_p2: List[int],
        feats_matrix: np.ndarray,
        cur_idx: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Trả về `(logp_p1 (32,), logp_p2 (32,))` cho bước Co-op x2 tại `cur_idx`."""
        if not self.is_ready or self.model is None or cur_idx < 0 or cur_idx >= len(feats_matrix):
            return None
        w_start = max(0, cur_idx - self.ctx_len + 1)
        L = cur_idx - w_start + 1
        pp1 = np.full(L, COOP_VOCAB, dtype=np.int64)
        pp2 = np.full(L, COOP_VOCAB, dtype=np.int64)
        if L > 1 and hist_p1:
            take = min(L - 1, len(hist_p1))
            pp1[L - take:L] = hist_p1[len(hist_p1) - take:]
            pp2[L - take:L] = hist_p2[len(hist_p2) - take:]
        f_win = feats_matrix[w_start:cur_idx + 1, :self.feat_dim]
        with torch.no_grad():
            t1 = torch.from_numpy(pp1).unsqueeze(0)
            t2 = torch.from_numpy(pp2).unsqueeze(0)
            ft = torch.from_numpy(f_win).unsqueeze(0)
            l1, l2 = self.model(t1, t2, ft)
            return F.log_softmax(l1[0, -1], dim=-1).numpy(), F.log_softmax(l2[0, -1], dim=-1).numpy()
