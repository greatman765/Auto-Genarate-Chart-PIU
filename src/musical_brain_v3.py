"""
PIU Musical Event Brain V3 & Endgame 112D (Offline CPU Inference & Dual-Mode Feature Extractor).

Supports both:
  - Legacy V3 48D checkpoints (assets/models/piu_musical_brain_v3.pt)
  - Endgame 112D 2-stream checkpoints (assets/models/piu_musical_brain_v3_endgame.pt or v3.pt)

Dual audio listening modes on the exact same 112D 2-stream representation:
  - FAST: Fast Mel-domain HPSS separating Percussive (drums/kick/bass) vs Harmonic (vocal/melody/synth)
  - DEEP_STEM: Hybrid Demucs 4-stem separation via torchaudio (drums, bass, other, vocals)

Predicts at every 1/16 beat tick:
  1. 7-class musical event probabilities:
       0: NONE, 1: TAP, 2: HOLD_HEAD, 3: DOUBLE_HOLD, 4: JUMP_BRACKET, 5: TRIPLE3_SLAM, 6: HOLD_TAIL
  2. Binary onset probability (level-conditioned)
  3. 6-class measure role probabilities per 4-beat bar
  4. Continuous musical impact/accent score in [0, 1] (Endgame models)
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d

from src.app_paths import resource_path

V3_AUDIO_DIM = 40
V3_COND_DIM = 8
V3_FEAT_DIM = V3_AUDIO_DIM + V3_COND_DIM  # 48D legacy

V3_ENDGAME_AUDIO_DIM = 104
V3_ENDGAME_FEAT_DIM = V3_ENDGAME_AUDIO_DIM + V3_COND_DIM  # 112D 2-stream endgame

V3_EVENT_CLASSES = 7
V3_BAR_ROLES = 6

EV_NONE = 0
EV_TAP = 1
EV_HOLD_HEAD = 2
EV_DOUBLE_HOLD = 3
EV_JUMP_BRACKET = 4
EV_TRIPLE3_SLAM = 5
EV_HOLD_TAIL = 6

_V3_MODEL_CACHE: Dict[str, Tuple["PIUMusicalBrainV3", Dict[str, Any]]] = {}
_V3_FRAME_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}
_ENDGAME_FRAME_CACHE: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float, float, Optional[np.ndarray]]] = {}
_MEL_FB_CACHE: Dict[Tuple[int, int, int, float, float], np.ndarray] = {}
_CHROMA_FB_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_HDEMUCS_MODEL_CACHE: Optional[Tuple[nn.Module, int]] = None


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


def _pnorm(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    p_hi = float(np.percentile(arr, pct)) if arr.size > 0 else 1.0
    return np.clip(arr / max(1e-5, p_hi), 0.0, 1.0).astype(np.float32)


def _moving_avg_1d(arr: np.ndarray, k_win: int) -> np.ndarray:
    if k_win <= 1 or len(arr) == 0:
        return arr.astype(np.float32)
    pad_l = k_win // 2
    pad_r = k_win - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    csum = np.cumsum(np.insert(padded.astype(np.float64), 0, 0.0))
    return ((csum[k_win:] - csum[:-k_win]) / float(k_win)).astype(np.float32)


def _build_mel_filterbank(
    sr: int = 16000,
    nfft: int = 1024,
    n_mels: int = 16,
    fmin: float = 30.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    f_hi = float(fmax) if fmax is not None else min(float(sr) * 0.485, 10500.0)
    key = (sr, nfft, n_mels, float(fmin), round(f_hi, 1))
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(m: float) -> float:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_bins = nfft // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(f_hi), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float32)
    bin_pts = np.floor((nfft + 1) * hz_pts / float(sr)).astype(int)
    bin_pts = np.clip(bin_pts, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = int(bin_pts[m - 1]), int(bin_pts[m]), int(bin_pts[m + 1])
        if f_c <= f_l:
            f_c = min(n_bins - 1, f_l + 1)
        if f_r <= f_c:
            f_r = min(n_bins - 1, f_c + 1)
        for k in range(f_l, f_c):
            fb[m - 1, k] = (k - f_l) / max(1, f_c - f_l)
        for k in range(f_c, f_r + 1):
            fb[m - 1, k] = (f_r - k) / max(1, f_r - f_c)
    row_sum = np.sum(fb, axis=1, keepdims=True)
    fb /= np.maximum(1e-6, row_sum)
    _MEL_FB_CACHE[key] = fb
    return fb


def _build_chroma_filterbank(sr: int = 22050, nfft: int = 1024) -> np.ndarray:
    key = (sr, nfft)
    if key in _CHROMA_FB_CACHE:
        return _CHROMA_FB_CACHE[key]
    n_bins = nfft // 2 + 1
    freqs = np.linspace(0.0, float(sr) / 2.0, n_bins, dtype=np.float64)
    fb = np.zeros((12, n_bins), dtype=np.float32)
    for b in range(1, n_bins):
        hz = freqs[b]
        if hz < 55.0 or hz > 4400.0:
            continue
        midi = 69.0 + 12.0 * math.log2(hz / 440.0)
        pc = int(round(midi)) % 12
        # Smooth octave weighting favoring mid-harmonic pitch range (110 Hz - 1760 Hz)
        oct_dist = abs(math.log2(hz / 440.0))
        w = math.exp(-0.35 * oct_dist * oct_dist)
        fb[pc, b] += float(w)
    row_sum = np.sum(fb, axis=1, keepdims=True)
    fb /= np.maximum(1e-6, row_sum)
    _CHROMA_FB_CACHE[key] = fb
    return fb


def _decode_audio_pcm(audio_path: str, sr: int = 22050, mono: bool = True, max_sec: float = 10800.0, start_sec: float = 0.0) -> np.ndarray:
    ap = os.path.abspath(audio_path)
    ac = 1 if mono else 2
    ff = _find_ffmpeg()
    if ff and os.path.exists(ap):
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            cmd = [ff, "-nostdin", "-hide_banner", "-loglevel", "error"]
            if start_sec > 0.0:
                cmd += ["-ss", f"{float(start_sec):.3f}"]
            cmd += [
                "-t", str(max_sec),
                "-i", ap,
                "-ac", str(ac), "-ar", str(sr), "-f", "f32le", "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=60, creationflags=flags)
            if proc.returncode == 0 and len(proc.stdout) >= 4 * ac:
                raw = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                if mono:
                    return raw
                n_s = len(raw) // 2
                return raw[: n_s * 2].reshape(n_s, 2).T.copy()  # (2, N)
        except Exception:
            pass
    import librosa
    y, _ = librosa.load(ap, sr=sr, mono=mono, offset=max(0.0, float(start_sec)), duration=max_sec)
    y = np.asarray(y, dtype=np.float32)
    if not mono and y.ndim == 1:
        y = np.stack([y, y], axis=0)
    return y


# ---------------------------------------------------------------------------
# Legacy 48D feature pipeline (compatible with 4.97 MB V3 checkpoints)
# ---------------------------------------------------------------------------

def compute_v3_audio_frames_from_pcm(
    y: np.ndarray, sr: int = 16000, hop: int = 256, nfft: int = 1024
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Vectorized STFT + 16-band Log-Mel + 12-band Flux + Contrast/Pitch/Sustain extractor (48D pipeline).
    """
    n_frames = max(1, (len(y) - nfft) // hop + 1)
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
        n_frames = 1

    idx = np.arange(nfft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(nfft).astype(np.float32)
    frames = y[idx] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    power = spec * spec

    fb16 = _build_mel_filterbank(sr=sr, nfft=nfft, n_mels=16, fmin=30.0, fmax=7800.0)
    mel16 = np.log1p(12.0 * (power @ fb16.T)).astype(np.float32)
    flux16 = np.maximum(0.0, np.diff(mel16, axis=0, prepend=mel16[:1]))

    mel_n = np.zeros_like(mel16)
    for k in range(16):
        mel_n[:, k] = _pnorm(mel16[:, k], 98.0)

    flux12 = np.zeros((n_frames, 12), dtype=np.float32)
    for k in range(8):
        flux12[:, k] = _pnorm(flux16[:, k], 98.0)
    for k in range(4):
        pair_f = 0.5 * (flux16[:, 8 + 2 * k] + flux16[:, 9 + 2 * k])
        flux12[:, 8 + k] = _pnorm(pair_f, 98.0)

    rms = _pnorm(np.sqrt(np.mean(frames * frames, axis=1) + 1e-10), 96.0)
    flux_all = _pnorm(np.mean(flux16, axis=1), 98.0)
    rms_ma = _moving_avg_1d(rms, 63)
    rms_ratio = np.clip(rms / np.maximum(0.08, rms_ma) * 0.5, 0.0, 1.0).astype(np.float32)

    energy_mean = np.mean(mel_n[:, 2:12], axis=1)
    sustain = np.clip(energy_mean * (1.0 - 0.80 * flux_all), 0.0, 1.0).astype(np.float32)

    freqs = np.linspace(0.0, 1.0, spec.shape[1], dtype=np.float32)
    spec_sum = np.sum(spec, axis=1) + 1e-6
    centroid = np.clip((spec @ freqs) / spec_sum * 2.2, 0.0, 1.0).astype(np.float32)
    centroid_delta = np.clip(0.5 + 2.5 * np.diff(centroid, prepend=centroid[:1]), 0.0, 1.0).astype(np.float32)

    bass_lvl = np.mean(mel_n[:, 0:3], axis=1)
    mid_lvl = np.mean(mel_n[:, 5:11], axis=1)
    bass_mid_ratio = np.clip(bass_lvl / np.maximum(0.10, bass_lvl + mid_lvl), 0.0, 1.0).astype(np.float32)

    bass_flux = np.mean(flux12[:, 0:3], axis=1)
    bass_min_loc = minimum_filter1d(bass_lvl, size=25, mode="nearest")
    bass_prom = np.clip((bass_lvl - bass_min_loc) * 1.8 + 0.5 * bass_flux, 0.0, 1.0).astype(np.float32)

    extra8 = np.stack(
        [rms, rms_ratio, flux_all, sustain, centroid, centroid_delta, bass_mid_ratio, bass_prom],
        axis=1,
    ).astype(np.float32)

    frame_feats = np.concatenate([mel_n, flux12, extra8], axis=1).astype(np.float32)
    norms = np.linalg.norm(mel16, axis=1, keepdims=True) + 1e-6
    mel_unit = (mel16 / norms).astype(np.float32)
    frame_rate = float(sr) / float(hop)
    return frame_feats, mel_unit, frame_rate


def _load_v3_frames_cached(audio_path: str, sr: int = 16000, hop: int = 256) -> Tuple[np.ndarray, np.ndarray, float, float]:
    ap = os.path.abspath(audio_path)
    if ap in _V3_FRAME_CACHE:
        return _V3_FRAME_CACHE[ap]
    y = _decode_audio_pcm(ap, sr=sr, mono=True, max_sec=360.0)
    dur_sec = float(len(y)) / float(sr)
    ff_mat, mel_u, fr = compute_v3_audio_frames_from_pcm(y, sr=sr, hop=hop, nfft=1024)
    if len(_V3_FRAME_CACHE) >= 6:
        _V3_FRAME_CACHE.clear()
    _V3_FRAME_CACHE[ap] = (ff_mat, mel_u, fr, dur_sec)
    return ff_mat, mel_u, fr, dur_sec


def assemble_v3_grid_from_frames(
    frame_feats: np.ndarray,
    mel_unit: np.ndarray,
    frame_rate: float,
    dur_sec: float,
    timing_map,
    selected_meter: int,
    n_16th: Optional[int] = None,
) -> np.ndarray:
    """Assemble (N_16th, 48) float32 feature matrix locked to every 1/16 beat grid tick."""
    if n_16th is None:
        total_beats = timing_map.time_to_beat(dur_sec)
        n_16th = (int(math.floor(total_beats * 4.0)) // 16) * 16
    n_16th = max(0, int(n_16th))
    if n_16th < 16 or len(frame_feats) == 0:
        return np.zeros((0, V3_FEAT_DIM), dtype=np.float32)

    n_f = len(frame_feats)
    times = np.array([float(timing_map.beat_to_time(tk * 0.25)) for tk in range(n_16th)], dtype=np.float32)
    f_idx = np.clip(np.round(times * frame_rate).astype(np.int64), 0, n_f - 1)
    f_m1 = np.clip(f_idx - 1, 0, n_f - 1)
    f_p1 = np.clip(f_idx + 1, 0, n_f - 1)

    base36 = 0.5 * frame_feats[f_idx] + 0.25 * frame_feats[f_m1] + 0.25 * frame_feats[f_p1]
    base36[:, 16:28] = np.maximum(frame_feats[f_idx, 16:28], np.maximum(frame_feats[f_m1, 16:28], frame_feats[f_p1, 16:28]))
    base36[:, 30] = np.maximum(frame_feats[f_idx, 30], np.maximum(frame_feats[f_m1, 30], frame_feats[f_p1, 30]))

    u_tk = mel_unit[f_idx]
    sim4 = np.zeros((n_16th, 4), dtype=np.float32)
    for col_s, lag in enumerate((2, 4, 8, 16)):
        if n_16th > lag:
            dots = np.sum(u_tk[lag:] * u_tk[:-lag], axis=1)
            sim4[lag:, col_s] = np.clip(dots, 0.0, 1.0)

    cond8 = _build_cond8(times, n_16th, selected_meter)
    return np.concatenate([base36, sim4, cond8], axis=1).astype(np.float32)


def _build_cond8(times: np.ndarray, n_16th: int, selected_meter: int) -> np.ndarray:
    tks = np.arange(n_16th, dtype=np.float32)
    beat_phase = (tks % 4.0) * (2.0 * math.pi / 4.0)
    bar_phase = (tks % 16.0) * (2.0 * math.pi / 16.0)
    beat_str = np.where((tks % 16) == 0, 1.0, np.where((tks % 4) == 0, 0.75, np.where((tks % 2) == 0, 0.45, 0.20))).astype(np.float32)
    dt_arr = np.diff(times, append=times[-1] + (times[-1] - times[-2] if n_16th >= 2 else 0.1))
    sec16 = np.clip(dt_arr / 0.25, 0.0, 2.0).astype(np.float32)
    meter_norm = np.full(n_16th, min(1.0, max(0.0, (float(selected_meter) - 6.0) / 18.0)), dtype=np.float32)
    prog = (tks / max(1.0, float(n_16th - 1))).astype(np.float32)
    return np.stack(
        [
            np.sin(beat_phase),
            np.cos(beat_phase),
            np.sin(bar_phase),
            np.cos(bar_phase),
            beat_str,
            sec16,
            meter_norm,
            prog,
        ],
        axis=1,
    ).astype(np.float32)


def extract_v3_feature_grid(
    audio_path: str,
    timing_map,
    selected_meter: int,
    total_measures: Optional[int] = None,
) -> np.ndarray:
    ff_mat, mel_u, fr, dur_sec = _load_v3_frames_cached(audio_path)
    n_16th = (int(total_measures) * 16) if total_measures is not None else None
    return assemble_v3_grid_from_frames(ff_mat, mel_u, fr, dur_sec, timing_map, selected_meter, n_16th=n_16th)


# ---------------------------------------------------------------------------
# Endgame 112D 2-Stream feature pipeline (Fast HPSS + Deep Stem HDemucs)
# ---------------------------------------------------------------------------

def _stft_power(y: np.ndarray, nfft: int = 1024, hop: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    n_frames = max(1, (len(y) - nfft) // hop + 1)
    idx = np.arange(nfft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    win = np.hanning(nfft).astype(np.float32)
    frames = y[idx] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10).astype(np.float32)
    return spec * spec, rms


def _pack_endgame_100_frames(
    perc_mel32_raw: np.ndarray,
    harm_mel32_raw: np.ndarray,
    chroma12_raw: np.ndarray,
    total_rms_raw: np.ndarray,
    sr: int = 22050,
    hop: int = 256,
    vocal_mel_override: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Shared 100-channel frame builder fed by EITHER Fast HPSS OR Deep Stem HDemucs.
    Layout (100 frame channels -> +4 multi-scale sim +8 cond = 112D):
      [0:32]   Percussive 32-band Log-Mel (normalized)
      [32:48]  Percussive 16-band SuperFlux (max-filtered transient attack)
      [48:80]  Harmonic/Vocal 32-band Log-Mel (normalized)
      [80:92]  Harmonic 12-band Chroma (pitch classes C..B)
      [92:100] 8 high-level dynamics, vocal & contrast features:
               total_rms, perc_contrast_0.5s, perc_contrast_4s, sub_bass_prominence,
               vocal_band_energy, vocal_band_onset, harmonic_sustain, pitch_centroid_delta
    """
    n_frames = len(perc_mel32_raw)
    perc_log = np.log1p(12.0 * np.maximum(0.0, perc_mel32_raw)).astype(np.float32)
    harm_log = np.log1p(12.0 * np.maximum(0.0, harm_mel32_raw)).astype(np.float32)

    perc_n = np.zeros_like(perc_log)
    harm_n = np.zeros_like(harm_log)
    for k in range(32):
        perc_n[:, k] = _pnorm(perc_log[:, k], 98.0)
        harm_n[:, k] = _pnorm(harm_log[:, k], 98.0)

    # SuperFlux: compare each frame against max-filtered previous frame across adjacent bands
    perc_prev_max = maximum_filter1d(perc_log, size=3, axis=1, mode="nearest")
    perc_prev_max = np.vstack([perc_prev_max[:1], perc_prev_max[:-1]])
    sflux32 = np.maximum(0.0, perc_log - perc_prev_max)
    sflux16 = np.zeros((n_frames, 16), dtype=np.float32)
    for k in range(16):
        sflux16[:, k] = _pnorm(0.5 * (sflux32[:, 2 * k] + sflux32[:, 2 * k + 1]), 98.0)

    # Harmonic 12-band Chroma (per-frame L2 normalized blended with global energy)
    chroma_log = np.log1p(10.0 * np.maximum(0.0, chroma12_raw)).astype(np.float32)
    c_norm = np.linalg.norm(chroma_log, axis=1, keepdims=True) + 1e-5
    c_gate = _pnorm(np.mean(chroma_log, axis=1), 96.0)[:, None]
    chroma12 = np.clip((chroma_log / c_norm) * np.sqrt(c_gate + 1e-4), 0.0, 1.0).astype(np.float32)

    # 8 high-level musical dynamics channels
    total_rms = _pnorm(total_rms_raw, 96.0)
    perc_lvl = _pnorm(np.mean(perc_n[:, 0:18], axis=1), 97.0)
    perc_ma_short = _moving_avg_1d(perc_lvl, 43)   # ~0.5s at 86.1 Hz
    perc_ma_long = _moving_avg_1d(perc_lvl, 345)   # ~4.0s at 86.1 Hz
    perc_contrast_short = np.clip(perc_lvl / np.maximum(0.08, perc_ma_short) * 0.45, 0.0, 1.0).astype(np.float32)
    perc_contrast_long = np.clip(perc_lvl / np.maximum(0.08, perc_ma_long) * 0.45, 0.0, 1.0).astype(np.float32)

    # Sub-bass & kick boom prominence (bands 0..5 = ~30 Hz - 240 Hz)
    sub_bass = np.mean(perc_n[:, 0:6], axis=1)
    sub_flux = np.mean(sflux16[:, 0:3], axis=1)
    sub_min = minimum_filter1d(sub_bass, size=31, mode="nearest")  # +/- 0.18s valley
    sub_bass_prom = np.clip((sub_bass - sub_min) * 1.9 + 0.55 * sub_flux, 0.0, 1.0).astype(np.float32)

    # Vocal band energy & syllable onset (bands 6..23 of harmonic stream = ~250 Hz - 3.8 kHz)
    if vocal_mel_override is not None and len(vocal_mel_override) == n_frames:
        voc_e = _pnorm(vocal_mel_override, 97.0)
    else:
        voc_e = _pnorm(np.mean(harm_n[:, 6:23], axis=1), 97.0)
    voc_onset = _pnorm(np.maximum(0.0, np.diff(voc_e, prepend=voc_e[:1])), 98.0)

    # Harmonic sustain: strong harmonic body with low percussive attack
    harm_body = np.mean(harm_n[:, 4:24], axis=1)
    perc_attack_all = np.mean(sflux16, axis=1)
    harm_sustain = np.clip(harm_body * (1.0 - 0.75 * perc_attack_all), 0.0, 1.0).astype(np.float32)

    # Harmonic pitch centroid delta (melodic rise/fall)
    band_idx = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    harm_sum = np.sum(harm_n, axis=1) + 1e-5
    pitch_c = (harm_n @ band_idx) / harm_sum
    pitch_delta = np.clip(0.5 + 3.0 * np.diff(pitch_c, prepend=pitch_c[:1]), 0.0, 1.0).astype(np.float32)

    extra8 = np.stack(
        [
            total_rms,
            perc_contrast_short,
            perc_contrast_long,
            sub_bass_prom,
            voc_e,
            voc_onset,
            harm_sustain,
            pitch_delta,
        ],
        axis=1,
    ).astype(np.float32)

    frame_feats = np.concatenate([perc_n, sflux16, harm_n, chroma12, extra8], axis=1).astype(np.float32)  # (T, 100)

    # Unit-normalized timbre+chroma vector for multi-scale chorus/beat self-similarity
    sim_src = np.concatenate([harm_n[:, ::2], chroma12], axis=1).astype(np.float32)  # (T, 28)
    sim_unit = (sim_src / (np.linalg.norm(sim_src, axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    frame_rate = float(sr) / float(hop)
    return frame_feats, sim_unit, frame_rate


def compute_endgame_audio_frames_from_pcm(
    y: np.ndarray, sr: int = 22050, hop: int = 256, nfft: int = 1024
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fast 2-stream Mel-domain HPSS extractor (100 frame features -> 112D tick grid).
    Separates percussive transients and harmonic/vocal layers cleanly on CPU (~0.5s/song).
    """
    power, rms = _stft_power(y, nfft=nfft, hop=hop)

    # 64-band fine Mel spectrogram for clean log-frequency HPSS
    fb64 = _build_mel_filterbank(sr=sr, nfft=nfft, n_mels=64, fmin=30.0, fmax=10500.0)
    mel64 = (power @ fb64.T).astype(np.float32)
    mag64 = np.sqrt(np.maximum(0.0, mel64))

    # Median-filter HPSS: time=17 (~200ms harmonic), freq=11 (~1 octave percussive)
    h_med = median_filter(mag64, size=(17, 1))
    p_med = median_filter(mag64, size=(1, 11))
    h2 = h_med * h_med
    p2 = p_med * p_med
    denom = h2 + p2 + 1e-8
    m_harm = h2 / denom
    m_perc = p2 / denom

    perc_mel64 = mel64 * m_perc
    harm_mel64 = mel64 * m_harm

    # Pool 64 -> 32 bands cleanly (exact 2:1 pairs)
    perc_mel32 = 0.5 * (perc_mel64[:, 0::2] + perc_mel64[:, 1::2])
    harm_mel32 = 0.5 * (harm_mel64[:, 0::2] + harm_mel64[:, 1::2])

    # 12-band harmonic chroma smoothed along time to suppress transient click noise
    fb_chroma = _build_chroma_filterbank(sr=sr, nfft=nfft)
    chroma_raw = (power @ fb_chroma.T).astype(np.float32)
    chroma_harm = median_filter(chroma_raw, size=(9, 1))

    return _pack_endgame_100_frames(perc_mel32, harm_mel32, chroma_harm, rms, sr=sr, hop=hop)


def _get_hdemucs_model(log_fn: Optional[Callable[[str], None]] = None) -> Tuple[nn.Module, int]:
    global _HDEMUCS_MODEL_CACHE
    if _HDEMUCS_MODEL_CACHE is not None:
        return _HDEMUCS_MODEL_CACHE

    import torchaudio

    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    local_ckpt = resource_path("assets", "models", "hdemucs_high_musdbhq.pt")
    model = None
    if os.path.exists(local_ckpt):
        try:
            model = torchaudio.models.hdemucs_high(sources=["drums", "bass", "other", "vocals"])
            sd_raw = torch.load(local_ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict({k: v.float() for k, v in sd_raw.items()}, strict=True)
        except Exception:
            model = None
    if model is None:
        model = bundle.get_model()
        # Save a compact FP16 local copy once downloaded so future runs & packaged .exe builds stay 100% offline
        try:
            os.makedirs(os.path.dirname(local_ckpt), exist_ok=True)
            torch.save({k: v.half() for k, v in model.state_dict().items()}, local_ckpt)
            if log_fn:
                log_fn(f"[DEEP STEM] Cached HDemucs weights locally at {os.path.basename(local_ckpt)}")
        except Exception:
            pass
    model.eval()
    _HDEMUCS_MODEL_CACHE = (model, int(bundle.sample_rate))
    return _HDEMUCS_MODEL_CACHE


def separate_audio_stems_hdemucs(
    audio_path: str,
    target_sr: int = 22050,
    chunk_sec: float = 10.0,
    overlap_sec: float = 1.0,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, np.ndarray]:
    """
    Separate stereo track into 4 mono stems (drums, bass, other, vocals) via torchaudio HDemucs
    using memory-safe chunked overlap-add inference.
    """
    model, h_sr = _get_hdemucs_model(log_fn=log_fn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    n_cpu = max(1, int(os.cpu_count() or 4))
    prev_threads = int(torch.get_num_threads())
    deep_threads = max(1, min(max(1, prev_threads - 1), int(round(prev_threads * 0.70)))) if prev_threads > 1 else 1
    if device.type == "cpu":
        torch.set_num_threads(deep_threads)
        if log_fn:
            log_fn(f"[DEEP STEM] CPU cap active (~70%): using {deep_threads}/{prev_threads} worker threads ({n_cpu} logical).")

    try:
        wav_st = _decode_audio_pcm(audio_path, sr=h_sr, mono=False, max_sec=360.0)  # (2, N)
        n_samples = wav_st.shape[1]
        wav_t = torch.from_numpy(wav_st)
        ref = wav_t.mean(0)
        ref_mean = ref.mean()
        ref_std = ref.std() + 1e-6
        wav_norm = (wav_t - ref_mean) / ref_std

        chunk_len = int(chunk_sec * h_sr)
        overlap_len = int(overlap_sec * h_sr)
        stride = max(h_sr, chunk_len - overlap_len)

        out_acc = torch.zeros((4, 2, n_samples), dtype=torch.float32)
        weight_acc = torch.zeros((1, 1, n_samples), dtype=torch.float32)
        fade = torch.ones(chunk_len, dtype=torch.float32)
        if overlap_len > 0 and overlap_len * 2 < chunk_len:
            ramp = torch.linspace(0.0, 1.0, overlap_len, dtype=torch.float32)
            fade[:overlap_len] = ramp
            fade[-overlap_len:] = ramp.flip(0)

        with torch.no_grad():
            for start in range(0, n_samples, stride):
                end = min(n_samples, start + chunk_len)
                seg = wav_norm[:, start:end]
                seg_len = seg.shape[1]
                if seg_len < chunk_len:
                    seg = F.pad(seg, (0, chunk_len - seg_len))
                est = model(seg.unsqueeze(0).to(device))[0].cpu()  # (4, 2, chunk_len)
                w_cur = fade[:seg_len].clone()
                if start == 0:
                    w_cur[: min(overlap_len, seg_len)] = 1.0
                if end >= n_samples:
                    w_cur[max(0, seg_len - overlap_len) :] = 1.0
                out_acc[:, :, start:end] += est[:, :, :seg_len] * w_cur.view(1, 1, -1)
                weight_acc[:, :, start:end] += w_cur.view(1, 1, -1)
                if end >= n_samples:
                    break

        stems_st = (out_acc / weight_acc.clamp_min(1e-5)) * ref_std + ref_mean  # (4, 2, N)
        stems_mono = stems_st.mean(dim=1)  # (4, N) -> drums, bass, other, vocals

        if target_sr != h_sr:
            import torchaudio
            resampler = torchaudio.transforms.Resample(orig_freq=h_sr, new_freq=target_sr)
            stems_mono = resampler(stems_mono)

        stems_np = stems_mono.numpy().astype(np.float32)
        return {
            "drums": stems_np[0],
            "bass": stems_np[1],
            "other": stems_np[2],
            "vocals": stems_np[3],
        }
    finally:
        if device.type == "cpu":
            torch.set_num_threads(prev_threads)


def compute_endgame_audio_frames_from_stems(
    stems: Dict[str, np.ndarray], sr: int = 22050, hop: int = 256, nfft: int = 1024
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Build the exact same 100-frame feature layout + 4-channel clean stem boost
    [drum_punch, bass_slam, vocal_energy, vocal_onset] from 4-stem HDemucs output.
    """
    y_drums = stems["drums"]
    y_bass = stems["bass"]
    y_other = stems["other"]
    y_vocals = stems["vocals"]
    y_mix = y_drums + y_bass + y_other + y_vocals
    y_perc = y_drums + 0.70 * y_bass
    y_harm = y_vocals + 0.80 * y_other + 0.30 * y_bass

    p_perc, rms_perc = _stft_power(y_perc, nfft=nfft, hop=hop)
    p_harm, _ = _stft_power(y_harm, nfft=nfft, hop=hop)
    p_voc, rms_voc = _stft_power(y_vocals, nfft=nfft, hop=hop)
    p_bass, rms_bass = _stft_power(y_bass, nfft=nfft, hop=hop)
    _, rms_mix = _stft_power(y_mix, nfft=nfft, hop=hop)

    fb32 = _build_mel_filterbank(sr=sr, nfft=nfft, n_mels=32, fmin=30.0, fmax=10500.0)
    perc_mel32 = (p_perc @ fb32.T).astype(np.float32)
    harm_mel32 = (p_harm @ fb32.T).astype(np.float32)
    voc_mel32 = np.log1p(12.0 * np.maximum(0.0, (p_voc @ fb32.T).astype(np.float32)))
    voc_band = np.mean(voc_mel32[:, 6:24], axis=1)

    fb_chroma = _build_chroma_filterbank(sr=sr, nfft=nfft)
    chroma_harm = (p_harm @ fb_chroma.T).astype(np.float32)

    ff_mat, sim_u, fr = _pack_endgame_100_frames(
        perc_mel32, harm_mel32, chroma_harm, rms_mix, sr=sr, hop=hop, vocal_mel_override=voc_band
    )

    # Clean 4-stem guidance curves for engine fusion
    drum_p = _pnorm(rms_perc, 97.0)
    bass_s = _pnorm(np.mean(np.log1p(12.0 * np.maximum(0.0, (p_bass @ fb32[:6].T))), axis=1), 97.0)
    bass_min = minimum_filter1d(bass_s, size=31, mode="nearest")
    bass_slam = np.clip((bass_s - bass_min) * 2.0 + 0.45 * drum_p, 0.0, 1.0).astype(np.float32)
    voc_e = _pnorm(rms_voc, 96.0)
    voc_on = _pnorm(np.maximum(0.0, np.diff(voc_e, prepend=voc_e[:1])), 98.0)
    stem_extra4 = np.stack([drum_p, bass_slam, voc_e, voc_on], axis=1).astype(np.float32)
    return ff_mat, sim_u, fr, stem_extra4


def _load_endgame_frames_cached(
    audio_path: str,
    listen_mode: str = "FAST",
    sr: int = 22050,
    hop: int = 256,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, Optional[np.ndarray]]:
    mode_key = "DEEP_STEM" if str(listen_mode).upper().strip() == "DEEP_STEM" else "FAST"
    ap = os.path.abspath(audio_path)
    ck = (ap, mode_key)
    if ck in _ENDGAME_FRAME_CACHE:
        return _ENDGAME_FRAME_CACHE[ck]

    stem_extra4: Optional[np.ndarray] = None
    if mode_key == "DEEP_STEM":
        try:
            if log_fn:
                log_fn("[DEEP STEM] Separating Drums / Bass / Vocals / Other via HDemucs...")
            stems = separate_audio_stems_hdemucs(ap, target_sr=sr, log_fn=log_fn)
            dur_sec = float(len(stems["drums"])) / float(sr)
            ff_mat, sim_u, fr, stem_extra4 = compute_endgame_audio_frames_from_stems(stems, sr=sr, hop=hop, nfft=1024)
        except Exception as exc:
            if log_fn:
                log_fn(f"[DEEP STEM] Stem separator unavailable ({exc}) -> falling back cleanly to Fast HPSS.")
            y = _decode_audio_pcm(ap, sr=sr, mono=True, max_sec=360.0)
            dur_sec = float(len(y)) / float(sr)
            ff_mat, sim_u, fr = compute_endgame_audio_frames_from_pcm(y, sr=sr, hop=hop, nfft=1024)
    else:
        from src.audio_analysis import AudioAnalyzer
        est_dur = AudioAnalyzer.get_audio_duration_fast(ap)
        if est_dur > 420.0:
            chunk_sec = 300.0
            n_chunks = max(1, int(math.ceil(est_dur / chunk_sec)))
            ff_parts, sim_parts = [], []
            tot_samp = 0
            fr = float(sr) / float(hop)
            for ci in range(n_chunks):
                y_c = _decode_audio_pcm(ap, sr=sr, mono=True, start_sec=ci * chunk_sec, max_sec=chunk_sec)
                if len(y_c) < 1024:
                    break
                tot_samp += len(y_c)
                ff_c, sim_c, fr = compute_endgame_audio_frames_from_pcm(y_c, sr=sr, hop=hop, nfft=1024)
                ff_parts.append(ff_c)
                sim_parts.append(sim_c)
            dur_sec = float(tot_samp) / float(sr) if tot_samp > 0 else est_dur
            ff_mat = np.concatenate(ff_parts, axis=0) if ff_parts else np.zeros((0, 100), dtype=np.float32)
            sim_u = np.concatenate(sim_parts, axis=0) if sim_parts else np.zeros((0, 28), dtype=np.float32)
        else:
            y = _decode_audio_pcm(ap, sr=sr, mono=True, max_sec=10800.0)
            dur_sec = float(len(y)) / float(sr)
            ff_mat, sim_u, fr = compute_endgame_audio_frames_from_pcm(y, sr=sr, hop=hop, nfft=1024)

    if len(_ENDGAME_FRAME_CACHE) >= 4:
        _ENDGAME_FRAME_CACHE.clear()
    _ENDGAME_FRAME_CACHE[ck] = (ff_mat, sim_u, fr, dur_sec, stem_extra4)
    return ff_mat, sim_u, fr, dur_sec, stem_extra4


def assemble_endgame_grid_from_frames(
    frame_feats: np.ndarray,
    sim_unit: np.ndarray,
    frame_rate: float,
    dur_sec: float,
    timing_map,
    selected_meter: int,
    n_16th: Optional[int] = None,
) -> np.ndarray:
    """Assemble (N_16th, 112) float32 2-stream feature matrix locked to every 1/16 beat grid tick."""
    if n_16th is None:
        total_beats = timing_map.time_to_beat(dur_sec)
        n_16th = (int(math.floor(total_beats * 4.0)) // 16) * 16
    n_16th = max(0, int(n_16th))
    if n_16th < 16 or len(frame_feats) == 0:
        return np.zeros((0, V3_ENDGAME_FEAT_DIM), dtype=np.float32)

    n_f = len(frame_feats)
    times = np.array([float(timing_map.beat_to_time(tk * 0.25)) for tk in range(n_16th)], dtype=np.float32)
    f_idx = np.clip(np.round(times * frame_rate).astype(np.int64), 0, n_f - 1)
    f_m1 = np.clip(f_idx - 1, 0, n_f - 1)
    f_p1 = np.clip(f_idx + 1, 0, n_f - 1)

    base100 = 0.5 * frame_feats[f_idx] + 0.25 * frame_feats[f_m1] + 0.25 * frame_feats[f_p1]
    # Keep sharp transient peaks for SuperFlux [32:48], sub-bass prominence [95], and vocal onset [97]
    base100[:, 32:48] = np.maximum(frame_feats[f_idx, 32:48], np.maximum(frame_feats[f_m1, 32:48], frame_feats[f_p1, 32:48]))
    base100[:, 95] = np.maximum(frame_feats[f_idx, 95], np.maximum(frame_feats[f_m1, 95], frame_feats[f_p1, 95]))
    base100[:, 97] = np.maximum(frame_feats[f_idx, 97], np.maximum(frame_feats[f_m1, 97], frame_feats[f_p1, 97]))

    # 4 multi-scale musical self-similarity channels: 1 beat (4), 1 bar (16), 4 bars (64), 8 bars (128)
    u_tk = sim_unit[f_idx]
    sim4 = np.zeros((n_16th, 4), dtype=np.float32)
    for col_s, lag in enumerate((4, 16, 64, 128)):
        if n_16th > lag:
            dots = np.sum(u_tk[lag:] * u_tk[:-lag], axis=1)
            sim4[lag:, col_s] = np.clip(dots, 0.0, 1.0)

    cond8 = _build_cond8(times, n_16th, selected_meter)
    return np.concatenate([base100, sim4, cond8], axis=1).astype(np.float32)


def _sample_stem_extra_grid(
    stem_extra4: Optional[np.ndarray],
    frame_rate: float,
    timing_map,
    n_16th: int,
) -> Optional[np.ndarray]:
    if stem_extra4 is None or len(stem_extra4) == 0 or n_16th < 16:
        return None
    n_f = len(stem_extra4)
    times = np.array([float(timing_map.beat_to_time(tk * 0.25)) for tk in range(n_16th)], dtype=np.float32)
    f_idx = np.clip(np.round(times * frame_rate).astype(np.int64), 0, n_f - 1)
    f_m1 = np.clip(f_idx - 1, 0, n_f - 1)
    f_p1 = np.clip(f_idx + 1, 0, n_f - 1)
    out = 0.5 * stem_extra4[f_idx] + 0.25 * stem_extra4[f_m1] + 0.25 * stem_extra4[f_p1]
    out[:, 0] = np.maximum(stem_extra4[f_idx, 0], np.maximum(stem_extra4[f_m1, 0], stem_extra4[f_p1, 0]))
    out[:, 1] = np.maximum(stem_extra4[f_idx, 1], np.maximum(stem_extra4[f_m1, 1], stem_extra4[f_p1, 1]))
    out[:, 3] = np.maximum(stem_extra4[f_idx, 3], np.maximum(stem_extra4[f_m1, 3], stem_extra4[f_p1, 3]))
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Neural Network (Compatible with BOTH Legacy 48D V3 and Endgame 112D)
# ---------------------------------------------------------------------------

class _DilatedResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class PIUMusicalBrainV3(nn.Module):
    """Multi-scale dilated ResConv1D + BiGRU + global bar-level Transformer."""

    def __init__(
        self,
        feat_dim: int = V3_ENDGAME_FEAT_DIM,
        d_model: int = 384,
        gru_layers: int = 3,
        bar_layers: int = 4,
        bar_heads: int = 8,
        bar_ffn_dim: Optional[int] = None,
        conv_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 1),
        max_bars: int = 512,
        use_bar_pos_emb: bool = True,
        has_impact_head: bool = True,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.conv_dilations = tuple(conv_dilations)
        self.max_bars = max_bars
        self.use_bar_pos_emb = bool(use_bar_pos_emb)
        self.has_impact_head = bool(has_impact_head)

        self.in_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.conv_blocks = nn.Sequential(
            *[_DilatedResBlock1D(d_model, dilation=d, dropout=dropout) for d in self.conv_dilations]
        )
        self.tick_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.tick_ln = nn.LayerNorm(d_model)

        self.bar_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        if self.use_bar_pos_emb:
            self.bar_pos_emb = nn.Embedding(max_bars, d_model)
        ffn_dim = int(bar_ffn_dim) if bar_ffn_dim is not None else int(d_model * 4)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=bar_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bar_encoder = nn.TransformerEncoder(enc_layer, num_layers=bar_layers, enable_nested_tensor=False)
        self.bar_ln = nn.LayerNorm(d_model)

        self.fuse_ln = nn.LayerNorm(d_model)
        self.event_head = nn.Linear(d_model, V3_EVENT_CLASSES)
        self.onset_head = nn.Linear(d_model, 1)
        self.bar_role_head = nn.Linear(d_model, V3_BAR_ROLES)
        if self.has_impact_head:
            self.impact_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = x.shape
        h = self.in_proj(x)
        h_c = self.conv_blocks(h.transpose(1, 2)).transpose(1, 2)
        h_g, _ = self.tick_gru(h_c)
        h_tick = self.tick_ln(h_c + h_g)

        n_bars = T // 16
        if n_bars > 0:
            usable = n_bars * 16
            h_bar_view = h_tick[:, :usable, :].reshape(B, n_bars, 16, self.d_model)
            bar_mean = h_bar_view.mean(dim=2)
            bar_max = h_bar_view.max(dim=2).values
            b_in = self.bar_proj(torch.cat([bar_mean, bar_max], dim=-1))
            if self.use_bar_pos_emb:
                pos_idx = torch.arange(n_bars, device=x.device).clamp_max(self.max_bars - 1).unsqueeze(0)
                b_in = b_in + self.bar_pos_emb(pos_idx)
            b_ctx = self.bar_ln(self.bar_encoder(b_in))
            bar_role_logits = self.bar_role_head(b_ctx)

            b_up = b_ctx.unsqueeze(2).expand(B, n_bars, 16, self.d_model).reshape(B, usable, self.d_model)
            if usable < T:
                pad_tail = b_up[:, -1:, :].expand(B, T - usable, self.d_model)
                b_up = torch.cat([b_up, pad_tail], dim=1)
            h_fused = self.fuse_ln(h_tick + b_up)
        else:
            h_fused = h_tick
            bar_role_logits = torch.zeros((B, 0, V3_BAR_ROLES), device=x.device, dtype=x.dtype)

        event_logits = self.event_head(h_fused)
        onset_logits = self.onset_head(h_fused).squeeze(-1)
        impact_logits = self.impact_head(h_fused).squeeze(-1) if self.has_impact_head else None
        return event_logits, onset_logits, bar_role_logits, impact_logits


class MusicalBrainV3Advisor:
    """Offline CPU wrapper auto-selecting Endgame 112D or Legacy 48D checkpoints."""

    ENDGAME_PATH = resource_path("assets", "models", "piu_musical_brain_v3_endgame.pt")
    DEFAULT_PATH = resource_path("assets", "models", "piu_musical_brain_v3.pt")

    def __init__(self, model_path: Optional[str] = None) -> None:
        if model_path:
            self.model_path = os.path.abspath(model_path)
        elif os.path.exists(self.ENDGAME_PATH):
            self.model_path = os.path.abspath(self.ENDGAME_PATH)
        else:
            self.model_path = os.path.abspath(self.DEFAULT_PATH)
        self.model: Optional[PIUMusicalBrainV3] = None
        self.meta: Dict[str, Any] = {}
        self.feat_dim: int = V3_FEAT_DIM
        self.is_endgame: bool = False
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _V3_MODEL_CACHE:
            net, meta = _V3_MODEL_CACHE[self.model_path]
            self.model = net
            self.meta = meta
            self.feat_dim = int(net.feat_dim)
            self.is_endgame = (self.feat_dim >= V3_ENDGAME_FEAT_DIM)
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            sd_raw = ckpt["state_dict"]
            sd = {k: v.float() for k, v in sd_raw.items()}

            in_w = sd["in_proj.0.weight"]
            inferred_d = int(in_w.shape[0])
            inferred_feat = int(in_w.shape[1])
            conv_ids = sorted(set(int(k.split(".")[1]) for k in sd if k.startswith("conv_blocks.")))
            default_dil = (1, 2, 4, 8) if len(conv_ids) == 4 else (1, 2, 4, 8, 16, 1)[: max(1, len(conv_ids))]
            conv_dilations = tuple(ckpt.get("conv_dilations", default_dil))
            if len(conv_dilations) != len(conv_ids):
                conv_dilations = default_dil

            gru_layers = int(
                ckpt.get(
                    "gru_layers",
                    sum(1 for k in sd if k.startswith("tick_gru.weight_ih_l") and not k.endswith("_reverse")),
                )
            )
            bar_layers = int(
                ckpt.get(
                    "bar_layers",
                    len(set(k.split(".")[2] for k in sd if k.startswith("bar_encoder.layers."))),
                )
            )
            bar_heads = int(ckpt.get("bar_heads", 8 if inferred_d >= 320 else 4))
            bar_ffn_dim = int(
                sd["bar_encoder.layers.0.linear1.weight"].shape[0]
                if "bar_encoder.layers.0.linear1.weight" in sd
                else ckpt.get("bar_ffn_dim", inferred_d * 4)
            )
            use_bar_pos = ("bar_pos_emb.weight" in sd)
            max_bars = int(sd["bar_pos_emb.weight"].shape[0]) if use_bar_pos else int(ckpt.get("max_bars", 512))
            has_impact = ("impact_head.weight" in sd)

            net = PIUMusicalBrainV3(
                feat_dim=inferred_feat,
                d_model=inferred_d,
                gru_layers=gru_layers,
                bar_layers=bar_layers,
                bar_heads=bar_heads,
                bar_ffn_dim=bar_ffn_dim,
                conv_dilations=conv_dilations,
                max_bars=max_bars,
                use_bar_pos_emb=use_bar_pos,
                has_impact_head=has_impact,
                dropout=0.0,
            )
            net.load_state_dict(sd, strict=True)
            net.eval()

            meta = {
                "feat_dim": inferred_feat,
                "d_model": inferred_d,
                "gru_layers": gru_layers,
                "bar_layers": bar_layers,
                "bar_heads": bar_heads,
                "has_impact": has_impact,
                "onset_f1": float(ckpt.get("onset_f1", 0.0)),
                "file_mb": os.path.getsize(self.model_path) / (1024.0 * 1024.0),
            }
            _V3_MODEL_CACHE[self.model_path] = (net, meta)
            self.model = net
            self.meta = meta
            self.feat_dim = inferred_feat
            self.is_endgame = (inferred_feat >= V3_ENDGAME_FEAT_DIM)
            self.is_ready = True
        except Exception:
            self.is_ready = False

    def predict(
        self,
        audio_path: str,
        timing_map,
        selected_meter: int,
        total_measures: Optional[int] = None,
        listen_mode: str = "FAST",
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.is_ready or self.model is None:
            return None

        n_16th = (int(total_measures) * 16) if total_measures is not None else None
        mode_key = "DEEP_STEM" if str(listen_mode).upper().strip() == "DEEP_STEM" else "FAST"
        stem_grid: Optional[np.ndarray] = None

        if self.is_endgame:
            ff_mat, sim_u, fr, dur_sec, stem_extra4 = _load_endgame_frames_cached(
                audio_path, listen_mode=mode_key, log_fn=log_fn
            )
            grid = assemble_endgame_grid_from_frames(
                ff_mat, sim_u, fr, dur_sec, timing_map, selected_meter, n_16th=n_16th
            )
            if stem_extra4 is not None and len(grid) >= 16:
                stem_grid = _sample_stem_extra_grid(stem_extra4, fr, timing_map, len(grid))
        else:
            grid = extract_v3_feature_grid(audio_path, timing_map, selected_meter, total_measures=total_measures)
            if mode_key == "DEEP_STEM" and len(grid) >= 16:
                _, _, fr, _, stem_extra4 = _load_endgame_frames_cached(
                    audio_path, listen_mode="DEEP_STEM", log_fn=log_fn
                )
                if stem_extra4 is not None:
                    stem_grid = _sample_stem_extra_grid(stem_extra4, fr, timing_map, len(grid))

        if len(grid) < 16:
            return None

        with torch.no_grad():
            n_t = len(grid)
            # Chunk long nonstop mixes (>256 bars = 4096 ticks) so Transformer attention stays O(N) & low RAM
            if n_t <= 4096:
                xt = torch.from_numpy(grid).unsqueeze(0)
                ev_logits, on_logits, br_logits, imp_logits = self.model(xt)
                ev_probs = F.softmax(ev_logits[0], dim=-1).numpy().astype(np.float32)
                on_probs = torch.sigmoid(on_logits[0]).numpy().astype(np.float32)
                br_probs = F.softmax(br_logits[0], dim=-1).numpy().astype(np.float32)
                imp_probs = (
                    torch.sigmoid(imp_logits[0]).numpy().astype(np.float32)
                    if imp_logits is not None else None
                )
            else:
                win_bars = 256
                stride_bars = 224
                pad_bars = (win_bars - stride_bars) // 2  # 16 bars edge margin
                win_t = win_bars * 16
                stride_t = stride_bars * 16
                pad_t = pad_bars * 16
                n_bars_tot = n_t // 16

                ev_probs = np.zeros((n_t, V3_EVENT_CLASSES), dtype=np.float32)
                on_probs = np.zeros(n_t, dtype=np.float32)
                br_probs = np.zeros((n_bars_tot, V3_BAR_ROLES), dtype=np.float32)
                imp_probs = np.zeros(n_t, dtype=np.float32) if self.model.has_impact_head else None

                for st_t in range(0, n_t, stride_t):
                    ed_t = min(n_t, st_t + win_t)
                    if ed_t - st_t < 16:
                        break
                    xt = torch.from_numpy(grid[st_t:ed_t]).unsqueeze(0)
                    ev_l, on_l, br_l, imp_l = self.model(xt)
                    ev_c = F.softmax(ev_l[0], dim=-1).numpy().astype(np.float32)
                    on_c = torch.sigmoid(on_l[0]).numpy().astype(np.float32)
                    br_c = F.softmax(br_l[0], dim=-1).numpy().astype(np.float32)
                    imp_c = torch.sigmoid(imp_l[0]).numpy().astype(np.float32) if imp_l is not None else None

                    keep_l = 0 if st_t == 0 else pad_t
                    keep_r = (ed_t - st_t) if ed_t >= n_t else max(keep_l, (ed_t - st_t) - pad_t)
                    ev_probs[st_t + keep_l:st_t + keep_r] = ev_c[keep_l:keep_r]
                    on_probs[st_t + keep_l:st_t + keep_r] = on_c[keep_l:keep_r]
                    if imp_probs is not None and imp_c is not None:
                        imp_probs[st_t + keep_l:st_t + keep_r] = imp_c[keep_l:keep_r]

                    st_b = st_t // 16
                    kb_l = keep_l // 16
                    kb_r = min(len(br_c), keep_r // 16)
                    if st_b + kb_r <= n_bars_tot and kb_r > kb_l:
                        br_probs[st_b + kb_l:st_b + kb_r] = br_c[kb_l:kb_r]
                    if ed_t >= n_t:
                        break

        return {
            "event_probs": ev_probs,
            "onset_probs": on_probs,
            "bar_role_probs": br_probs,
            "impact_probs": imp_probs,
            "stem_grid": stem_grid,
            "is_endgame": self.is_endgame,
            "listen_mode": mode_key,
        }
