"""
Trích xuất dataset siêu gọn (.npz) từ 19 pack chính hãng Andamiro trong D:\\PumpSanity\\PumpSanity\\Songs
để train Stepmaker Transformer (Pump-Single 5 nút & Co-op x2 10 nút tách P1/P2) trên Google Colab (GPU T4 miễn phí).

Chạy:
    python tools/extract_step_dataset.py
Xuất ra:
    tools/datasets/piu_single_dataset.npz  (~35-55 MB)
    tools/datasets/piu_coop_dataset.npz    (~6-12 MB)
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Đảm bảo import được từ thư mục gốc dự án
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.timing import PiecewiseTimingMap

SONGS_ROOT = r"D:\PumpSanity\PumpSanity\Songs"
OUT_DIR = os.path.join(ROOT_DIR, "tools", "datasets")
EXCLUDED_PACK_PREFIXES = {"14", "16", "42", "61", "62", "99"}

# ── Bảng từ vựng 26 lớp cho Pump-Single (5 nút: 0=↙, 1=↖, 2=⏹, 3=↗, 4=↘) ──
# 0..4   : Single Tap 0..4
# 5..9   : Hold Head '2' trên lane 0..4
# 10..19 : 10 cặp Jump / Bracket 2 nút
# 20..24 : Hold-Walk nối đuôi ('3' + '2' trên lane 0..4 trong cùng 1 hàng)
# 25     : Pure Hold Tail ('3' nhả thuần)
SINGLE_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 3), (0, 3), (1, 4),
    (0, 2), (1, 2), (2, 3), (2, 4),
    (0, 1), (3, 4),
)
PAIR_TO_ID: Dict[Tuple[int, int], int] = {p: 10 + i for i, p in enumerate(SINGLE_PAIRS)}
SINGLE_VOCAB_SIZE = 26


def build_single_mirror_lut() -> np.ndarray:
    lut = np.arange(SINGLE_VOCAB_SIZE, dtype=np.uint8)
    for ln in range(5):
        lut[ln] = 4 - ln
        lut[5 + ln] = 5 + (4 - ln)
        lut[20 + ln] = 20 + (4 - ln)
    for pair, tid in PAIR_TO_ID.items():
        mp = tuple(sorted((4 - pair[0], 4 - pair[1])))
        lut[tid] = PAIR_TO_ID[mp]
    lut[25] = 25
    return lut


# ── Bảng từ vựng 32 lớp cho mỗi người chơi Co-op x2 (10 nút: 0..9) ──
# 0      : Đứng nghỉ / không có nốt của người này tại hàng này
# 1..10  : Tap trên nút 0..9
# 11..20 : Hold Head '2' trên nút 0..9
# 21..30 : Hold Tail '3' trên nút 0..9
# 31     : Jump / Multi-panel (>= 2 nút cùng lúc của người này)
COOP_VOCAB_SIZE = 32


def build_coop_mirror_lut() -> np.ndarray:
    lut = np.arange(COOP_VOCAB_SIZE, dtype=np.uint8)
    lut[0] = 0
    for ln in range(10):
        lut[1 + ln] = 1 + (9 - ln)
        lut[11 + ln] = 11 + (9 - ln)
        lut[21 + ln] = 21 + (9 - ln)
    lut[31] = 31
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


def compute_fast_audio_frames(y: np.ndarray, sr: int = 16000, hop: int = 256, nfft: int = 1024) -> Tuple[np.ndarray, float]:
    """
    Trích xuất nhanh ma trận đặc trưng âm thanh 8 chiều (T_frames, 8) hoàn toàn bằng NumPy FFT (~0.08s/bài!):
      0: bass (25-200 Hz)
      1: mid (200-2200 Hz)
      2: high (2200-8000 Hz)
      3: onset (positive spectral flux)
      4: sustain (năng lượng ngân mượt không có xung attack)
      5: pitch_height (spectral centroid chuẩn hóa 0..1)
      6: pitch_slope (độ dốc cao độ)
      7: rms (âm lượng chuẩn hóa 0..1)
    """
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
    return feats, fr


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
        if inner.endswith("8"):  # Fake decoy note
            return "0"
        return inner[0] if inner[0] in ("0", "1", "2", "3") else "0"
    return tok if tok in ("0", "1", "2", "3") else "0"


def encode_single_row(toks5: List[str]) -> Optional[int]:
    if len(toks5) != 5:
        return None
    s = [strip_single_token(t) for t in toks5]
    taps = [i for i, c in enumerate(s) if c == "1"]
    heads = [i for i, c in enumerate(s) if c == "2"]
    tails = [i for i, c in enumerate(s) if c == "3"]
    active = sorted(taps + heads)
    if not active and not tails:
        return None
    if not active and tails:
        return 25
    if len(active) == 1:
        ln = active[0]
        if heads:
            return (20 + ln) if tails else (5 + ln)
        return ln
    if len(active) == 2:
        pair = (active[0], active[1])
        return PAIR_TO_ID.get(pair)
    return None  # Bỏ qua hàng >= 3 nút hiếm


def encode_coop_row(toks10: List[str]) -> Optional[Tuple[int, int]]:
    """Tách P1 (thẻ {x1y} hoặc |1|) và P2 (thẻ {x2y} hoặc |2|) trên 10 nút."""
    if len(toks10) != 10:
        return None
    p1_taps, p1_heads, p1_tails = [], [], []
    p2_taps, p2_heads, p2_tails = [], [], []
    for ln, tok in enumerate(toks10):
        if tok == "0":
            continue
        if tok.startswith("{") and tok.endswith("}"):
            inner = tok[1:-1]
            if "|" in inner:
                parts = inner.split("|")
                nt = parts[0]
                pl = parts[1] if len(parts) > 1 else ""
            elif len(inner) >= 3:
                if inner.endswith("8"):
                    continue
                nt, pl = inner[0], inner[1]
            else:
                continue
            if pl == "1":
                if nt == "1": p1_taps.append(ln)
                elif nt == "2": p1_heads.append(ln)
                elif nt == "3": p1_tails.append(ln)
            elif pl == "2":
                if nt == "1": p2_taps.append(ln)
                elif nt == "2": p2_heads.append(ln)
                elif nt == "3": p2_tails.append(ln)
        elif tok in ("1", "2", "3"):
            # Fallback cho pump-routine/couple không gắn màu: 0..4 -> P1, 5..9 -> P2
            if ln < 5:
                if tok == "1": p1_taps.append(ln)
                elif tok == "2": p1_heads.append(ln)
                elif tok == "3": p1_tails.append(ln)
            else:
                if tok == "1": p2_taps.append(ln)
                elif tok == "2": p2_heads.append(ln)
                elif tok == "3": p2_tails.append(ln)

    def _enc(taps, heads, tails) -> int:
        act = taps + heads
        if len(act) >= 2:
            return 31
        if len(heads) == 1:
            return 11 + heads[0]
        if len(taps) == 1:
            return 1 + taps[0]
        if len(tails) >= 1:
            return 21 + tails[0]
        return 0

    t1 = _enc(p1_taps, p1_heads, p1_tails)
    t2 = _enc(p2_taps, p2_heads, p2_tails)
    if t1 == 0 and t2 == 0:
        return None
    return t1, t2


def build_event_features(
    beats: List[float],
    timing_map: PiecewiseTimingMap,
    audio_frames: np.ndarray,
    fr: float,
    meter: int,
    duration_sec: float,
) -> np.ndarray:
    """Xây ma trận đặc trưng 16 chiều float16 cho từng sự kiện trong chart."""
    n = len(beats)
    out = np.zeros((n, 16), dtype=np.float16)
    if n == 0:
        return out
    times = [timing_map.beat_to_time(b) for b in beats]
    n_f = len(audio_frames)

    # Tính trước độ tương đồng giữa khuôn m và khuôn m-1 (để AI tự nhận đoạn lặp 2 lần như Gargoyle Side-3!)
    bar_sim_cache: Dict[int, float] = {}

    def _bar_sim(m_idx: int) -> float:
        if m_idx in bar_sim_cache:
            return bar_sim_cache[m_idx]
        if m_idx <= 0:
            bar_sim_cache[m_idx] = 0.0
            return 0.0
        t_a = timing_map.beat_to_time((m_idx - 1) * 4.0)
        t_b = timing_map.beat_to_time(m_idx * 4.0)
        t_c = timing_map.beat_to_time((m_idx + 1) * 4.0)
        fa = max(0, min(int(t_a * fr), n_f - 1))
        fb = max(fa + 1, min(int(t_b * fr), n_f))
        fc = max(fb + 1, min(int(t_c * fr), n_f))
        if fb - fa < 4 or fc - fb < 4:
            bar_sim_cache[m_idx] = 0.0
            return 0.0
        # Lấy 8 điểm mẫu đều trên mỗi khuôn cho 4 kênh (bass, mid, high, onset)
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
        af = audio_frames[fi]
        rsim = _bar_sim(int(b // 4.0))

        out[i, 0] = dt_prev
        out[i, 1] = dt_next
        out[i, 2] = math.sin(phase)
        out[i, 3] = math.cos(phase)
        out[i, 4] = bpm_norm
        out[i, 5] = meter_norm
        out[i, 6] = prog
        out[i, 7:15] = af
        out[i, 15] = rsim
    return out


def parse_notes_rows(notes_raw: str) -> List[Tuple[float, List[str]]]:
    rows_out: List[Tuple[float, List[str]]] = []
    measures = notes_raw.split(",")
    for m_idx, m_blk in enumerate(measures):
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
    print(f"[EXTRACT] Quét 19 pack chính hãng tại: {SONGS_ROOT}")
    print(f"[EXTRACT] FFmpeg: {FFMPEG_BIN or 'librosa fallback'}")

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

    print(f"[EXTRACT] Tìm thấy {len(ssc_files)} file .ssc trong 19 pack chính hãng.")

    s_tokens_list: List[np.ndarray] = []
    s_feats_list: List[np.ndarray] = []
    s_meters: List[int] = []
    s_seen = set()

    c_p1_list: List[np.ndarray] = []
    c_p2_list: List[np.ndarray] = []
    c_feats_list: List[np.ndarray] = []
    c_seen = set()

    audio_ok = 0
    audio_skip = 0

    for idx_f, (pk, ssc_path) in enumerate(ssc_files, 1):
        if idx_f % 150 == 0 or idx_f == len(ssc_files):
            el = time.time() - t0
            print(
                f"  [{idx_f:4d}/{len(ssc_files)}] {el:5.1f}s | Single={len(s_meters)} charts | Co-op={len(c_p1_list)} charts | audio_ok={audio_ok}",
                flush=True,
            )
        try:
            txt = open(ssc_path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue

        title, music_fn, offset, bpms = parse_ssc_header(txt)
        blocks = txt.split("#NOTEDATA:")[1:]
        if not blocks:
            continue

        # Lọc nhanh xem file này có chart Single (S8-S24) hay Co-op x2 hợp lệ nào không trước khi giải mã audio
        valid_single_blks = []
        valid_coop_blks = []
        for blk in blocks:
            st_m = re.search(r"#STEPSTYPE:([^;]*);", blk)
            desc_m = re.search(r"#DESCRIPTION:([^;]*);", blk)
            cn_m = re.search(r"#CHARTNAME:([^;]*);", blk)
            mt_m = re.search(r"#METER:([^;]*);", blk)
            st = st_m.group(1).strip().lower() if st_m else ""
            desc = ((desc_m.group(1) if desc_m else "") + " " + (cn_m.group(1) if cn_m else "")).strip()
            dl = desc.lower()
            if "ucs" in dl or "#notes:" not in blk.lower():
                continue
            if st == "pump-single":
                mt = int(mt_m.group(1).strip()) if (mt_m and mt_m.group(1).strip().isdigit()) else 0
                if 8 <= mt <= 24:
                    valid_single_blks.append((mt, blk))
            elif st in ("pump-double-p", "pump-routine", "pump-couple"):
                if any(x in dl for x in ("x3", "x4", "x5", "three", "four")):
                    continue
                has_p1p2 = ("{110}" in blk and "{120}" in blk) or ("{210}" in blk and "{220}" in blk) or ("|1|" in blk and "|2|" in blk)
                if st in ("pump-routine", "pump-couple") or has_p1p2 or "co-op" in dl or "coop" in dl:
                    valid_coop_blks.append(blk)

        if not valid_single_blks and not valid_coop_blks:
            continue

        # Tìm file nhạc trong cùng thư mục
        folder = os.path.dirname(ssc_path)
        audio_path = os.path.join(folder, music_fn) if music_fn else ""
        if not os.path.exists(audio_path):
            for fn_a in os.listdir(folder):
                if fn_a.lower().endswith((".mp3", ".ogg", ".wav")):
                    audio_path = os.path.join(folder, fn_a)
                    break

        y = load_mono_16k(audio_path)
        if y is None or len(y) < 16000 * 10:
            audio_skip += 1
            continue
        audio_ok += 1
        dur_sec = float(len(y)) / 16000.0
        audio_frames, fr = compute_fast_audio_frames(y)
        base_tm = PiecewiseTimingMap(offset=offset, bpms=bpms)
        title_norm = re.sub(r"[^a-z0-9]+", "", title.lower()) or os.path.basename(folder).lower()

        # 1. Trích xuất Pump-Single (S8–S24)
        for mt, blk in valid_single_blks:
            notes_raw = blk.split("#NOTES:")[1].split(";")[0]
            rows = parse_notes_rows(notes_raw)
            if len(rows) < 64:
                continue
            dedup_key = (title_norm, mt, len(rows))
            if dedup_key in s_seen:
                continue
            s_seen.add(dedup_key)

            beats_c: List[float] = []
            toks_c: List[int] = []
            for b, t5 in rows:
                tid = encode_single_row(t5)
                if tid is not None:
                    beats_c.append(b)
                    toks_c.append(tid)
            if len(toks_c) < 64:
                continue
            feats_c = build_event_features(beats_c, base_tm, audio_frames, fr, mt, dur_sec)
            s_tokens_list.append(np.asarray(toks_c, dtype=np.uint8))
            s_feats_list.append(feats_c)
            s_meters.append(mt)

        # 2. Trích xuất Co-op x2 (10 nút tách P1/P2)
        for blk in valid_coop_blks:
            notes_raw = blk.split("#NOTES:")[1].split(";")[0]
            rows = parse_notes_rows(notes_raw)
            if len(rows) < 64:
                continue
            dedup_key = (title_norm, len(rows))
            if dedup_key in c_seen:
                continue
            c_seen.add(dedup_key)

            beats_c: List[float] = []
            p1_c: List[int] = []
            p2_c: List[int] = []
            for b, t10 in rows:
                enc = encode_coop_row(t10)
                if enc is not None:
                    beats_c.append(b)
                    p1_c.append(enc[0])
                    p2_c.append(enc[1])
            if len(p1_c) < 64:
                continue
            feats_c = build_event_features(beats_c, base_tm, audio_frames, fr, 15, dur_sec)
            c_p1_list.append(np.asarray(p1_c, dtype=np.uint8))
            c_p2_list.append(np.asarray(p2_c, dtype=np.uint8))
            c_feats_list.append(feats_c)

    # Lưu Single dataset
    if s_tokens_list:
        s_offsets = np.zeros(len(s_tokens_list) + 1, dtype=np.int32)
        for i, arr in enumerate(s_tokens_list):
            s_offsets[i + 1] = s_offsets[i] + len(arr)
        s_path = os.path.join(OUT_DIR, "piu_single_dataset.npz")
        np.savez_compressed(
            s_path,
            tokens=np.concatenate(s_tokens_list),
            feats=np.concatenate(s_feats_list, axis=0),
            chart_offsets=s_offsets,
            chart_meters=np.asarray(s_meters, dtype=np.uint8),
            mirror_lut=build_single_mirror_lut(),
        )
        sz_mb = os.path.getsize(s_path) / (1024 * 1024)
        print(f"[DONE SINGLE] {len(s_meters)} charts, {int(s_offsets[-1]):,} events -> {s_path} ({sz_mb:.2f} MB)")

    # Lưu Co-op x2 dataset
    if c_p1_list:
        c_offsets = np.zeros(len(c_p1_list) + 1, dtype=np.int32)
        for i, arr in enumerate(c_p1_list):
            c_offsets[i + 1] = c_offsets[i] + len(arr)
        c_path = os.path.join(OUT_DIR, "piu_coop_dataset.npz")
        np.savez_compressed(
            c_path,
            p1_tokens=np.concatenate(c_p1_list),
            p2_tokens=np.concatenate(c_p2_list),
            feats=np.concatenate(c_feats_list, axis=0),
            chart_offsets=c_offsets,
            mirror_lut=build_coop_mirror_lut(),
        )
        sz_mb = os.path.getsize(c_path) / (1024 * 1024)
        print(f"[DONE COOP]   {len(c_p1_list)} charts, {int(c_offsets[-1]):,} events -> {c_path} ({sz_mb:.2f} MB)")

    print(f"[FINISH] Tổng thời gian: {time.time() - t0:.1f}s (audio_ok={audio_ok}, skip={audio_skip})")


if __name__ == "__main__":
    main()
