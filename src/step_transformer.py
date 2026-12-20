"""
PIU Stepmaker Transformer (Offline CPU Inference) cho Pump-Single (5 nút) & Co-op x2 (10 nút).

Tự động nạp 2 model đã train trên Google Colab từ 4.359 chart Single & 321 chart Co-op x2 chính hãng Andamiro:
  - `assets/models/piu_step_transformer.pt`  (Top-1: 64.2%, Top-3: 89.1%)
  - `assets/models/piu_coop_transformer.pt`  (Dual P1 + P2 10-panel heads)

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
COOP_VOCAB = 32
FEAT_DIM = 16

SINGLE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 3), (0, 3), (1, 4),
    (0, 2), (1, 2), (2, 3), (2, 4),
    (0, 1), (3, 4),
)
PAIR_TO_ID: Dict[Tuple[int, int], int] = {p: 10 + i for i, p in enumerate(SINGLE_PAIRS)}

_SINGLE_MODEL_CACHE: Dict[str, "PIUStepTransformer"] = {}
_COOP_MODEL_CACHE: Dict[str, "PIUCoopTransformer"] = {}
_AUDIO_FRAME_CACHE: Dict[str, Tuple[np.ndarray, float, float]] = {}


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


def _extract_fast_audio_frames(audio_path: str, sr: int = 16000, hop: int = 256, nfft: int = 1024) -> Tuple[np.ndarray, float, float]:
    """Trích xuất nhanh đặc trưng âm thanh 8 chiều (khớp 100% với tools/extract_step_dataset.py), có cache theo bài."""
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

    feats = np.stack([bass, mid, high, onset, sustain, pitch_h, pitch_slope, rms], axis=1).astype(np.float32)
    fr = float(sr) / float(hop)
    _AUDIO_FRAME_CACHE[ap] = (feats, fr, dur_sec)
    return feats, fr, dur_sec


def build_event_feature_matrix(
    beats: List[float],
    timing_map: PiecewiseTimingMap,
    audio_path: str,
    meter: int,
) -> np.ndarray:
    """Xây ma trận 16 chiều (N, 16) float32 cho danh sách beat sự kiện."""
    n = len(beats)
    out = np.zeros((n, FEAT_DIM), dtype=np.float32)
    if n == 0:
        return out
    audio_frames, fr, dur_sec = _extract_fast_audio_frames(audio_path)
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

    for i in range(n):
        b = beats[i]
        t = times[i]
        dt_prev = min(2.0, max(0.0, t - times[i - 1])) if i > 0 else 0.5
        dt_next = min(2.0, max(0.0, times[i + 1] - t)) if i + 1 < n else 0.5
        phase = (b % 4.0) * (0.5 * math.pi)
        bpm_loc = float(timing_map.get_bpm_at_beat(b))
        bpm_norm = float(np.clip((bpm_loc - 100.0) / 140.0, 0.0, 1.5))
        prog = float(np.clip(t / dur_safe, 0.0, 1.0))
        fi = max(0, min(int(round(t * fr)), n_f - 1))

        out[i, 0] = dt_prev
        out[i, 1] = dt_next
        out[i, 2] = math.sin(phase)
        out[i, 3] = math.cos(phase)
        out[i, 4] = bpm_norm
        out[i, 5] = meter_norm
        out[i, 6] = prog
        out[i, 7:15] = audio_frames[fi]
        out[i, 15] = _bar_sim(int(b // 4.0))
    return out


def row_to_single_token(row: str) -> Optional[int]:
    """Chuyển hàng 5 ký tự ('0','1','2','3') sang token ID 0..25."""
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
        return PAIR_TO_ID.get((active[0], active[1]))
    return None


class PIUStepTransformer(nn.Module):
    """Causal Transformer Decoder (5-panel Pump-Single Stepmaker)."""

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
    """Bộ cố vấn Stepmaker Transformer 5 nút cho Pump-Single (CPU offline)."""

    DEFAULT_PATH = resource_path("assets", "models", "piu_step_transformer.pt")

    def __init__(self, model_path: Optional[str] = None, ctx_len: int = 48) -> None:
        self.model_path = os.path.abspath(model_path or self.DEFAULT_PATH)
        self.ctx_len = max(16, min(128, int(ctx_len)))
        self.model: Optional[PIUStepTransformer] = None
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _SINGLE_MODEL_CACHE:
            self.model = _SINGLE_MODEL_CACHE[self.model_path]
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            net = PIUStepTransformer(
                vocab_size=int(ckpt.get("vocab_size", SINGLE_VOCAB)),
                feat_dim=int(ckpt.get("feat_dim", FEAT_DIM)),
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
            self.is_ready = True
        except Exception:
            self.is_ready = False

    def predict_next_logprobs(
        self,
        history_tokens: List[int],
        feats_matrix: np.ndarray,
        cur_idx: int,
    ) -> Optional[np.ndarray]:
        """Trả về log-softmax (26,) cho bước tại `cur_idx` dựa trên tối đa `ctx_len` bước trước + đặc trưng nhạc."""
        if not self.is_ready or self.model is None or cur_idx < 0 or cur_idx >= len(feats_matrix):
            return None
        w_start = max(0, cur_idx - self.ctx_len + 1)
        L = cur_idx - w_start + 1
        prev_arr = np.full(L, SINGLE_VOCAB, dtype=np.int64)
        # Lấy các token đã commit ngay trước cur_idx
        hist_len = len(history_tokens)
        if L > 1 and hist_len > 0:
            take = min(L - 1, hist_len)
            prev_arr[L - take:L] = history_tokens[hist_len - take:hist_len]
        f_win = feats_matrix[w_start:cur_idx + 1]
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
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _COOP_MODEL_CACHE:
            self.model = _COOP_MODEL_CACHE[self.model_path]
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            net = PIUCoopTransformer(
                vocab_size=int(ckpt.get("vocab_size", COOP_VOCAB)),
                feat_dim=int(ckpt.get("feat_dim", FEAT_DIM)),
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
        f_win = feats_matrix[w_start:cur_idx + 1]
        with torch.no_grad():
            t1 = torch.from_numpy(pp1).unsqueeze(0)
            t2 = torch.from_numpy(pp2).unsqueeze(0)
            ft = torch.from_numpy(f_win).unsqueeze(0)
            l1, l2 = self.model(t1, t2, ft)
            return F.log_softmax(l1[0, -1], dim=-1).numpy(), F.log_softmax(l2[0, -1], dim=-1).numpy()
