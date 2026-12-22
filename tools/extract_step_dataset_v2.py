"""
Trích xuất dataset V2 Musical (.npz) từ 19 pack chính hãng Andamiro trong D:\\PumpSanity\\PumpSanity\\Songs
cho PIUStepTransformer V2 (36 token + 22 đặc trưng cảm nhạc & lặp sắc âm):
  - 0..4   : Single Tap (↙, ↖, ⏹, ↗, ↘)
  - 5..9   : Single Hold Head '2'
  - 10..19 : 10 cặp Jump / Bracket 2 nút
  - 20..24 : Hold-Walk nối đuôi ('3' + '2' chung hàng)
  - 25     : Pure Hold Tail '3'
  - 26..31 : 6 dáng 3 nút chụm chân (01101, 10110, 11100, 00111, 10101, 01110)
  - 32..35 : 4 dáng Hold đôi 2 chân (20002, 02020, 20020, 02002)

Chạy:
    python tools/extract_step_dataset_v2.py
Xuất ra:
    tools/datasets/piu_single_v2_dataset.npz  (~48-65 MB)
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import minimum_filter1d

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.step_transformer import (
    DOUBLE_HOLD_PAIRS,
    DOUBLE_HOLD_TO_ID,
    FEAT_DIM_V2,
    PAIR_TO_ID,
    SINGLE_PAIRS,
    SINGLE_TRIPLES,
    SINGLE_VOCAB_V2,
    TRIPLE_TO_ID,
)
from src.timing import PiecewiseTimingMap

SONGS_ROOT = r"D:\PumpSanity\PumpSanity\Songs"
OUT_DIR = os.path.join(ROOT_DIR, "tools", "datasets")
EXCLUDED_PACK_PREFIXES = {"14", "16", "42", "61", "62", "99"}


def build_single_v2_mirror_lut() -> np.ndarray:
    lut = np.arange(SINGLE_VOCAB_V2, dtype=np.uint8)
    for ln in range(5):
        lut[ln] = 4 - ln
        lut[5 + ln] = 5 + (4 - ln)
        lut[20 + ln] = 20 + (4 - ln)
    for pair, tid in PAIR_TO_ID.items():
        mp = tuple(sorted((4 - pair[0], 4 - pair[1])))
        lut[tid] = PAIR_TO_ID[mp]
    lut[25] = 25
    for tri, tid in TRIPLE_TO_ID.items():
        mt = tuple(sorted(4 - x for x in tri))
        lut[tid] = TRIPLE_TO_ID[mt]
    for pair, tid in DOUBLE_HOLD_TO_ID.items():
        mp = tuple(sorted((4 - pair[0], 4 - pair[1])))
        lut[tid] = DOUBLE_HOLD_TO_ID[mp]
    return lut


def find_ffmpeg() -> Optional[str]:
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


FFMPEG_BIN = find_ffmpeg()


def load_mono_16k(audio_path: str, sr: int = 16000, max_sec: float = 360.0) -> Optional[np.ndarray]:
    if not audio_path or not os.path.exists(audio_path):
        return None
    if FFMPEG_BIN:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                [
                    FFMPEG_BIN, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", audio_path, "-t", str(max_sec),
                    "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
                ],
                capture_output=True, timeout=20, creationflags=flags,
            )
            if proc.returncode == 0 and len(proc.stdout) >= sr * 4:
                return np.frombuffer(proc.stdout, dtype=np.float32).copy()
        except Exception:
            pass
    try:
        import librosa
        y, _ = librosa.load(audio_path, sr=sr, mono=True, duration=max_sec)
        return y.astype(np.float32)
    except Exception:
        return None


def compute_v2_audio_frames(
    y: np.ndarray, sr: int = 16000, hop: int = 256, nfft: int = 1024
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Khớp 100% bit-identical với `src/step_transformer._extract_fast_audio_frames`!"""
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
    return feats, timbre12, fr


def parse_ssc_header(txt: str) -> Tuple[str, str, float, List[Tuple[float, float]]]:
    hdr = txt.split("#NOTEDATA:")[0]
    tm = re.search(r"#TITLE:([^;]*);", hdr)
    mm = re.search(r"#MUSIC:([^;]*);", hdr)
    om = re.search(r"#OFFSET:([^;]*);", hdr)
    bm = re.search(r"#BPMS:([^;]*);", hdr)
    title = tm.group(1).strip() if tm else ""
    music = mm.group(1).strip() if mm else ""
    try:
        offset = float(om.group(1).strip()) if om else 0.0
    except ValueError:
        offset = 0.0
    bpms: List[Tuple[float, float]] = []
    if bm:
        for ent in bm.group(1).replace("\n", "").split(","):
            if "=" in ent:
                k, v = ent.strip().split("=", 1)
                try:
                    bv = float(v.strip())
                    if bv > 10.0:
                        bpms.append((float(k.strip()), bv))
                except ValueError:
                    pass
    bpms.sort(key=lambda x: x[0])
    if not bpms:
        bpms = [(0.0, 150.0)]
    return title, music, offset, bpms


def tokenize_row_raw(row: str) -> List[str]:
    toks: List[str] = []
    i = 0
    n = len(row)
    while i < n:
        if row[i] == "{":
            j = row.find("}", i)
            if j == -1:
                break
            toks.append(row[i:j + 1])
            i = j + 1
        else:
            toks.append(row[i])
            i += 1
    return toks


def strip_single_token(tok: str) -> str:
    if tok.startswith("{") and len(tok) >= 4:
        inner = tok[1:-1]
        if "|" in inner:
            c = inner.split("|")[0]
            return c if c in ("0", "1", "2", "3") else "0"
        if inner.endswith("8"):
            return "0"
        return inner[0] if inner[0] in ("0", "1", "2", "3") else "0"
    return tok if tok in ("0", "1", "2", "3") else "0"


def encode_single_row_v2(toks5: List[str]) -> Tuple[Optional[int], List[int], List[int]]:
    """Trả về `(token_id_0_35, heads_opened, tails_closed)`."""
    if len(toks5) != 5:
        return None, [], []
    s = [strip_single_token(t) for t in toks5]
    taps = [i for i, c in enumerate(s) if c == "1"]
    heads = [i for i, c in enumerate(s) if c == "2"]
    tails = [i for i, c in enumerate(s) if c == "3"]
    active = sorted(taps + heads)
    if not active and not tails:
        return None, [], []
    if not active and tails:
        return 25, heads, tails
    if len(active) == 1:
        ln = active[0]
        if heads:
            return ((20 + ln) if tails else (5 + ln)), heads, tails
        return ln, heads, tails
    if len(active) == 2:
        pair = (active[0], active[1])
        if len(heads) == 2 and pair in DOUBLE_HOLD_TO_ID:
            return DOUBLE_HOLD_TO_ID[pair], heads, tails
        return PAIR_TO_ID.get(pair), heads, tails
    if len(active) == 3:
        return TRIPLE_TO_ID.get((active[0], active[1], active[2])), heads, tails
    return None, heads, tails


def build_v2_event_features(
    beats: List[float],
    hold_flags: List[float],
    timing_map: PiecewiseTimingMap,
    audio_frames: np.ndarray,
    timbre12: np.ndarray,
    fr: float,
    meter: int,
    duration_sec: float,
) -> np.ndarray:
    """Xây ma trận đặc trưng 22 chiều float16 khớp 100% với `src/step_transformer.build_event_feature_matrix`."""
    n = len(beats)
    out = np.zeros((n, FEAT_DIM_V2), dtype=np.float16)
    if n == 0:
        return out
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
    dur_safe = max(10.0, float(duration_sec))
    times_arr = np.asarray(times, dtype=np.float32)
    beats_arr = np.asarray(beats, dtype=np.float32)
    f_arr = np.clip(np.rint(times_arr * fr).astype(np.int32), 0, n_f - 1)

    dt_prev = np.empty(n, dtype=np.float32)
    dt_prev[0] = 0.5
    if n > 1:
        dt_prev[1:] = np.clip(times_arr[1:] - times_arr[:-1], 0.0, 2.0)
    dt_next = np.empty(n, dtype=np.float32)
    dt_next[-1] = 0.5
    if n > 1:
        dt_next[:-1] = np.clip(times_arr[1:] - times_arr[:-1], 0.0, 2.0)

    phase = (beats_arr % 4.0) * (0.5 * math.pi)
    bpms_arr = np.asarray([float(timing_map.get_bpm_at_beat(float(b))) for b in beats], dtype=np.float32)
    bpm_norm = np.clip((bpms_arr - 100.0) / 140.0, 0.0, 1.5)
    prog = np.clip(times_arr / dur_safe, 0.0, 1.0)
    af_sel = audio_frames[f_arr]
    bar_sims = np.asarray([_bar_sim(int(b // 4.0)) for b in beats], dtype=np.float32)

    # Vector hóa hoàn toàn 6 đặc trưng V2 (nhanh gấp ~20x vòng lặp Python!)
    t_sel = timbre12[f_arr]  # (n, 12)
    sim1 = np.zeros(n, dtype=np.float32)
    if n > 1:
        m1 = dt_prev[1:] <= 1.2
        dots1 = np.sum(t_sel[1:] * t_sel[:-1], axis=1)
        sim1[1:] = np.where(m1, np.clip(dots1, 0.0, 1.0), 0.0)
    sim2 = np.zeros(n, dtype=np.float32)
    if n > 2:
        m2 = (times_arr[2:] - times_arr[:-2]) <= 2.0
        dots2 = np.sum(t_sel[2:] * t_sel[:-2], axis=1)
        sim2[2:] = np.where(m2, np.clip(dots2, 0.0, 1.0), 0.0)

    # Prefix-sum cho sustain_span O(1)/event!
    sust_cs = np.concatenate([[0.0], np.cumsum(audio_frames[:, 4], dtype=np.float64)])
    f_nxt = np.empty(n, dtype=np.int32)
    if n > 1:
        f_nxt[:-1] = f_arr[1:]
    f_nxt[-1] = np.minimum(n_f - 1, f_arr[-1] + int(round(0.35 * fr)))
    f_hi = np.clip(np.maximum(f_nxt, f_arr + 2), f_arr + 1, n_f)
    sust_span = ((sust_cs[f_hi] - sust_cs[f_arr]) / np.maximum(1, f_hi - f_arr)).astype(np.float32)

    # Min bass trong cửa sổ [0.08s..0.32s] trước cú đánh (1 lần gọi C minimum_filter1d -> nhanh gấp 100x!)
    w_lo = max(2, int(round(0.32 * fr)))
    w_hi = max(1, int(round(0.08 * fr)))
    win_sz = max(2, w_lo - w_hi + 1)
    bass_col = audio_frames[:, 0]
    # minimum_filter1d với origin = -(win_sz // 2) tính min của đoạn [k - win_sz + 1 .. k]
    roll_min = minimum_filter1d(bass_col, size=win_sz, origin=-(win_sz // 2), mode="nearest")
    shift_idx = np.clip(f_arr - w_hi, 0, n_f - 1)
    pre_min = np.where(f_arr > w_hi, roll_min[shift_idx], bass_col[0])
    bass_contrast = np.clip(af_sel[:, 0] - pre_min, 0.0, 1.0)
    vocal_mid_ratio = af_sel[:, 1] / np.maximum(1e-4, af_sel[:, 0] + af_sel[:, 1] + af_sel[:, 2])

    out[:, 0] = dt_prev
    out[:, 1] = dt_next
    out[:, 2] = np.sin(phase)
    out[:, 3] = np.cos(phase)
    out[:, 4] = bpm_norm
    out[:, 5] = meter_norm
    out[:, 6] = prog
    out[:, 7:15] = af_sel
    out[:, 15] = bar_sims
    out[:, 16] = sim1
    out[:, 17] = sim2
    out[:, 18] = sust_span
    out[:, 19] = bass_contrast
    out[:, 20] = vocal_mid_ratio
    out[:, 21] = np.asarray(hold_flags, dtype=np.float32)
    return out


def parse_notes_rows(notes_raw: str) -> List[Tuple[float, List[str]]]:
    rows_out: List[Tuple[float, List[str]]] = []
    for m_idx, m_blk in enumerate(notes_raw.split(",")):
        lines = [ln.strip() for ln in m_blk.splitlines() if ln.strip() and not ln.strip().startswith("//")]
        n_r = len(lines)
        if n_r == 0:
            continue
        for r_idx, line in enumerate(lines):
            if set(line) <= {"0"}:
                continue
            toks = tokenize_row_raw(line)
            beat = m_idx * 4.0 + (4.0 * r_idx / n_r)
            rows_out.append((beat, toks))
    return rows_out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    print(f"[EXTRACT V2] Quét 19 pack chính hãng tại: {SONGS_ROOT}")
    print(f"[EXTRACT V2] Vocab={SINGLE_VOCAB_V2} (gồm 6 dáng 3-nút + 4 Hold đôi) | Feats={FEAT_DIM_V2}D")

    ssc_files: List[Tuple[str, str]] = []
    for pk in sorted(os.listdir(SONGS_ROOT)):
        pdir = os.path.join(SONGS_ROOT, pk)
        if not os.path.isdir(pdir):
            continue
        m = re.match(r"^(\d+)", pk)
        if not m or m.group(1) in EXCLUDED_PACK_PREFIXES:
            continue
        for dp, _, fs in os.walk(pdir):
            for fn in fs:
                if fn.lower().endswith(".ssc"):
                    ssc_files.append((pk, os.path.join(dp, fn)))

    print(f"[EXTRACT V2] Tìm thấy {len(ssc_files)} file .ssc trong 19 pack chính hãng.")

    def _process_one_ssc(item: Tuple[str, str]):
        _pk, ssc_path = item
        try:
            txt = open(ssc_path, encoding="utf-8", errors="ignore").read()
        except OSError:
            return ("skip", [])

        title, music_fn, offset, bpms = parse_ssc_header(txt)
        blocks = txt.split("#NOTEDATA:")[1:]
        if not blocks:
            return ("skip", [])

        valid_single_blks = []
        for blk in blocks:
            st_m = re.search(r"#STEPSTYPE:([^;]*);", blk)
            desc_m = re.search(r"#DESCRIPTION:([^;]*);", blk)
            cn_m = re.search(r"#CHARTNAME:([^;]*);", blk)
            mt_m = re.search(r"#METER:([^;]*);", blk)
            st = st_m.group(1).strip().lower() if st_m else ""
            desc = ((desc_m.group(1) if desc_m else "") + " " + (cn_m.group(1) if cn_m else "")).strip().lower()
            if "ucs" in desc or "#notes:" not in blk.lower():
                continue
            if st == "pump-single":
                mt = int(mt_m.group(1).strip()) if (mt_m and mt_m.group(1).strip().isdigit()) else 0
                if 8 <= mt <= 24:
                    valid_single_blks.append((mt, blk))

        if not valid_single_blks:
            return ("skip", [])

        folder = os.path.dirname(ssc_path)
        audio_path = os.path.join(folder, music_fn) if music_fn else ""
        if not os.path.exists(audio_path):
            for fn_a in os.listdir(folder):
                if fn_a.lower().endswith((".mp3", ".ogg", ".wav")):
                    audio_path = os.path.join(folder, fn_a)
                    break

        y = load_mono_16k(audio_path)
        if y is None or len(y) < 16000 * 10:
            return ("audio_skip", [])
        dur_sec = float(len(y)) / 16000.0
        audio_frames, timbre12, fr = compute_v2_audio_frames(y)
        base_tm = PiecewiseTimingMap(offset=offset, bpms=bpms)
        title_norm = re.sub(r"[^a-z0-9]+", "", title.lower()) or os.path.basename(folder).lower()

        charts_out = []
        for mt, blk in valid_single_blks:
            notes_raw = blk.split("#NOTES:")[1].split(";")[0]
            rows = parse_notes_rows(notes_raw)
            if len(rows) < 64:
                continue
            beats_c: List[float] = []
            toks_c: List[int] = []
            hold_flags_c: List[float] = []
            open_holds: Set[int] = set()
            for b, t5 in rows:
                tid, heads, tails = encode_single_row_v2(t5)
                was_holding = 1.0 if bool(open_holds - set(tails)) else 0.0
                for tl in tails:
                    open_holds.discard(tl)
                for hd in heads:
                    open_holds.add(hd)
                if tid is not None:
                    beats_c.append(b)
                    toks_c.append(tid)
                    hold_flags_c.append(was_holding)
            if len(toks_c) < 64:
                continue
            feats_c = build_v2_event_features(beats_c, hold_flags_c, base_tm, audio_frames, timbre12, fr, mt, dur_sec)
            charts_out.append(((title_norm, mt, len(rows)), mt, np.asarray(toks_c, dtype=np.uint8), feats_c))
        return ("ok", charts_out)

    s_tokens_list: List[np.ndarray] = []
    s_feats_list: List[np.ndarray] = []
    s_meters: List[int] = []
    s_seen = set()
    audio_ok = 0
    audio_skip = 0

    n_workers = min(6, max(2, (os.cpu_count() or 4)))
    print(f"[EXTRACT V2] Giải mã song song {n_workers} luồng (FFmpeg + NumPy C)...", flush=True)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_process_one_ssc, item) for item in ssc_files]
        done_cnt = 0
        for fut in as_completed(futs):
            done_cnt += 1
            status, charts_out = fut.result()
            if status == "ok":
                audio_ok += 1
                for dedup_key, mt, tok_arr, feat_arr in charts_out:
                    if dedup_key in s_seen:
                        continue
                    s_seen.add(dedup_key)
                    s_tokens_list.append(tok_arr)
                    s_feats_list.append(feat_arr)
                    s_meters.append(mt)
            elif status == "audio_skip":
                audio_skip += 1
            if done_cnt % 150 == 0 or done_cnt == len(ssc_files):
                el = time.time() - t0
                print(
                    f"  [{done_cnt:4d}/{len(ssc_files)}] {el:5.1f}s | Single V2={len(s_meters)} charts | audio_ok={audio_ok}",
                    flush=True,
                )

    if s_tokens_list:
        all_toks = np.concatenate(s_tokens_list)
        s_offsets = np.zeros(len(s_tokens_list) + 1, dtype=np.int32)
        for i, arr in enumerate(s_tokens_list):
            s_offsets[i + 1] = s_offsets[i] + len(arr)
        s_path = os.path.join(OUT_DIR, "piu_single_v2_dataset.npz")
        np.savez_compressed(
            s_path,
            tokens=all_toks,
            feats=np.concatenate(s_feats_list, axis=0),
            chart_offsets=s_offsets,
            chart_meters=np.asarray(s_meters, dtype=np.uint8),
            mirror_lut=build_single_v2_mirror_lut(),
            vocab_size=np.int32(SINGLE_VOCAB_V2),
            feat_dim=np.int32(FEAT_DIM_V2),
        )
        sz_mb = os.path.getsize(s_path) / (1024 * 1024)
        cnt_tap = int(np.sum((all_toks >= 0) & (all_toks <= 4)))
        cnt_h = int(np.sum((all_toks >= 5) & (all_toks <= 9)))
        cnt_jb = int(np.sum((all_toks >= 10) & (all_toks <= 19)))
        cnt_hw = int(np.sum((all_toks >= 20) & (all_toks <= 24)))
        cnt_tri = int(np.sum((all_toks >= 26) & (all_toks <= 31)))
        cnt_dh = int(np.sum((all_toks >= 32) & (all_toks <= 35)))
        print(f"[DONE V2] {len(s_meters)} charts, {len(all_toks):,} events -> {s_path} ({sz_mb:.2f} MB)")
        print(
            f"  Phân bố token: Single={cnt_tap:,} | Hold={cnt_h:,} | Jump/Brk={cnt_jb:,} | "
            f"HoldWalk={cnt_hw:,} | Triple3={cnt_tri:,} | DoubleHold={cnt_dh:,}"
        )

    print(f"[FINISH V2] Tổng thời gian: {time.time() - t0:.1f}s (audio_ok={audio_ok}, skip={audio_skip})")


if __name__ == "__main__":
    main()
