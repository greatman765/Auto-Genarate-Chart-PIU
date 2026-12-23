"""
Parallel dataset extractor for Endgame PIUMusicalBrainV3 (112D 2-Stream HPSS).
Extracts 22,050 Hz 2-stream Percussive/Harmonic+Vocal+Chroma 1/16-grid features
plus 7-class musical event labels and 6-class bar role labels from official PIU charts.

Usage:
    python tools/extract_musical_brain_endgame_dataset.py
Output:
    tools/datasets/piu_musical_brain_v3_endgame_dataset.npz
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
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.musical_brain_v3 import (
    EV_DOUBLE_HOLD,
    EV_HOLD_HEAD,
    EV_HOLD_TAIL,
    EV_JUMP_BRACKET,
    EV_NONE,
    EV_TAP,
    EV_TRIPLE3_SLAM,
    V3_ENDGAME_AUDIO_DIM,
    V3_ENDGAME_FEAT_DIM,
    assemble_endgame_grid_from_frames,
    compute_endgame_audio_frames_from_pcm,
)
from src.timing import PiecewiseTimingMap

SONGS_ROOT = r"D:\PumpSanity\PumpSanity\Songs"
OUT_DIR = os.path.join(ROOT_DIR, "tools", "datasets")
EXCLUDED_PACK_PREFIXES = {"14", "16", "42", "61", "62", "99"}
MAX_BARS_PER_CHART = 160
TARGET_SR = 22050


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


FFMPEG_BIN = _find_ffmpeg()


def load_mono_22k(audio_path: str, sr: int = TARGET_SR, max_sec: float = 360.0) -> Optional[np.ndarray]:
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
                capture_output=True, timeout=25, creationflags=flags,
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


def _parse_kv_pairs(raw: str) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for item in raw.replace("\r", "").replace("\n", "").split(","):
        item = item.strip()
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            out.append((float(k.strip()), float(v.strip())))
        except ValueError:
            pass
    out.sort(key=lambda x: x[0])
    return out


def _clean_row_5(raw_row: str) -> Optional[str]:
    toks = re.findall(r"\{[^}]+\}|.", raw_row.strip())
    if len(toks) < 5:
        return None
    out = []
    for tok in toks[:5]:
        if tok.startswith("{") and len(tok) >= 2:
            c = tok[1]
            attr = tok[3] if len(tok) >= 4 else "0"
            if attr in ("8", "9", "a", "A"):
                out.append("0")
                continue
        else:
            c = tok
        if c in ("1", "2", "3"):
            out.append(c)
        elif c == "4":
            out.append("2")
        else:
            out.append("0")
    return "".join(out)


def _row_to_event_class(row5: str) -> int:
    heads = [i for i, c in enumerate(row5) if c == "2"]
    taps = [i for i, c in enumerate(row5) if c == "1"]
    tails = [i for i, c in enumerate(row5) if c == "3"]
    n_active = len(heads) + len(taps)
    if n_active >= 3:
        return EV_TRIPLE3_SLAM
    if len(heads) == 2 and not taps:
        return EV_DOUBLE_HOLD
    if n_active == 2:
        return EV_JUMP_BRACKET
    if len(heads) == 1:
        return EV_HOLD_HEAD
    if len(taps) == 1:
        return EV_TAP
    if tails:
        return EV_HOLD_TAIL
    return EV_NONE


def _classify_bar_role(bar_ev: np.ndarray) -> int:
    active_mask = (bar_ev >= EV_TAP) & (bar_ev <= EV_TRIPLE3_SLAM)
    n_act = int(np.sum(active_mask))
    if n_act == 0:
        return 0
    n_holds = int(np.sum((bar_ev == EV_HOLD_HEAD) | (bar_ev == EV_DOUBLE_HOLD)))
    n_16 = int(np.sum(active_mask[1::2]))
    if n_act <= 4 and n_holds >= 1:
        return 1
    if n_act >= 11 and n_16 >= 5:
        return 5
    if n_act >= 8 and n_16 >= 2:
        return 4
    if n_act >= 6 and (bar_ev[12:].max() >= EV_TAP and int(np.sum(active_mask[8:])) >= int(np.sum(active_mask[:8])) + 2):
        return 3
    return 2


def parse_ssc_charts(ssc_path: str) -> Tuple[Optional[str], List[Tuple[PiecewiseTimingMap, List[Tuple[int, Dict[int, int]]]]]]:
    try:
        txt = open(ssc_path, "r", encoding="utf-8", errors="replace").read()
    except Exception:
        return None, []

    blocks = txt.split("#NOTEDATA:;")
    hdr = blocks[0]
    m_mus = re.search(r"#MUSIC:(.*?);", hdr, re.S)
    m_off = re.search(r"#OFFSET:(.*?);", hdr, re.S)
    m_bpm = re.search(r"#BPMS:(.*?);", hdr, re.S)

    song_dir = os.path.dirname(ssc_path)
    music_path = os.path.join(song_dir, m_mus.group(1).strip()) if m_mus else ""
    if not music_path or not os.path.exists(music_path):
        music_path = ""
        for fn in os.listdir(song_dir):
            if os.path.splitext(fn)[1].lower() in (".mp3", ".ogg", ".wav"):
                music_path = os.path.join(song_dir, fn)
                break
    if not music_path or not os.path.exists(music_path):
        return None, []

    try:
        hdr_offset = float(m_off.group(1).strip()) if m_off else 0.0
    except ValueError:
        hdr_offset = 0.0
    hdr_bpms = _parse_kv_pairs(m_bpm.group(1)) if m_bpm else []

    grouped_by_timing: Dict[Tuple[float, Tuple[Tuple[float, float], ...]], Tuple[PiecewiseTimingMap, List[Tuple[int, Dict[int, int]]]]] = {}

    for blk in blocks[1:]:
        m_st = re.search(r"#STEPSTYPE:(.*?);", blk)
        m_mt = re.search(r"#METER:(.*?);", blk)
        if not m_st or not m_mt or "#NOTES:" not in blk:
            continue
        if m_st.group(1).strip().lower() != "pump-single":
            continue
        try:
            meter = int(m_mt.group(1).strip())
        except ValueError:
            continue
        if not (8 <= meter <= 24):
            continue

        c_off_m = re.search(r"#OFFSET:(.*?);", blk, re.S)
        c_bpm_m = re.search(r"#BPMS:(.*?);", blk, re.S)
        try:
            c_offset = float(c_off_m.group(1).strip()) if (c_off_m and c_off_m.group(1).strip()) else hdr_offset
        except ValueError:
            c_offset = hdr_offset
        c_bpms = _parse_kv_pairs(c_bpm_m.group(1)) if (c_bpm_m and c_bpm_m.group(1).strip()) else hdr_bpms
        if not c_bpms:
            continue

        t_key = (round(c_offset, 4), tuple((round(b, 3), round(v, 3)) for b, v in c_bpms[:16]))
        if t_key not in grouped_by_timing:
            grouped_by_timing[t_key] = (PiecewiseTimingMap(offset=c_offset, bpms=c_bpms), [])

        notes_str = blk.split("#NOTES:", 1)[1].split(";", 1)[0]
        measures = notes_str.split(",")
        tick_labels: Dict[int, int] = {}
        for m_idx, m_raw in enumerate(measures):
            if m_idx >= MAX_BARS_PER_CHART:
                break
            rows = [r.strip() for r in m_raw.splitlines() if r.strip() and not r.strip().startswith("//")]
            nr = len(rows)
            if nr == 0:
                continue
            for r_idx, raw_r in enumerate(rows):
                c5 = _clean_row_5(raw_r)
                if not c5 or c5 == "00000":
                    continue
                ev_cls = _row_to_event_class(c5)
                if ev_cls == EV_NONE:
                    continue
                tk = int(round((m_idx * 4.0 + 4.0 * r_idx / float(nr)) * 4.0))
                if 0 <= tk < MAX_BARS_PER_CHART * 16:
                    prev_cls = tick_labels.get(tk, EV_NONE)
                    if ev_cls > prev_cls:
                        tick_labels[tk] = ev_cls
        if len(tick_labels) >= 64:
            grouped_by_timing[t_key][1].append((meter, tick_labels))

    valid_groups = [(tm, chs) for tm, chs in grouped_by_timing.values() if chs]
    return music_path, valid_groups


def process_song_ssc(ssc_path: str):
    try:
        return _process_song_ssc_inner(ssc_path)
    except Exception:
        return None


def _process_song_ssc_inner(ssc_path: str):
    music_path, groups = parse_ssc_charts(ssc_path)
    if not music_path or not groups:
        return None
    y = load_mono_22k(music_path, sr=TARGET_SR)
    if y is None or len(y) < TARGET_SR * 15:
        return None
    dur_sec = float(len(y)) / float(TARGET_SR)
    ff_mat, sim_u, fr = compute_endgame_audio_frames_from_pcm(y, sr=TARGET_SR, hop=256, nfft=1024)

    out_bundles = []
    for tmap, charts in groups:
        total_beats = tmap.time_to_beat(dur_sec)
        n_bars = min(MAX_BARS_PER_CHART, int(math.floor(total_beats / 4.0)))
        if n_bars < 16:
            continue
        n_ticks = n_bars * 16
        grid_base = assemble_endgame_grid_from_frames(
            ff_mat, sim_u, fr, dur_sec, tmap, selected_meter=15, n_16th=n_ticks
        )
        if len(grid_base) != n_ticks:
            continue

        audio_u8 = np.clip(np.round(grid_base[:, :V3_ENDGAME_AUDIO_DIM] * 255.0), 0, 255).astype(np.uint8)
        cond_base = grid_base[:, V3_ENDGAME_AUDIO_DIM:].copy()
        cond_pack = np.zeros_like(cond_base)
        cond_pack[:, 0:4] = 0.5 * (cond_base[:, 0:4] + 1.0)
        cond_pack[:, 4] = cond_base[:, 4]
        cond_pack[:, 5] = np.clip(cond_base[:, 5] * 0.5, 0.0, 1.0)
        cond_pack[:, 6] = cond_base[:, 6]
        cond_pack[:, 7] = cond_base[:, 7]
        cond_u8 = np.clip(np.round(cond_pack * 255.0), 0, 255).astype(np.uint8)

        chart_entries = []
        for meter, tick_labels in charts:
            ev_arr = np.zeros(n_ticks, dtype=np.uint8)
            for tk, cls_id in tick_labels.items():
                if tk < n_ticks:
                    ev_arr[tk] = cls_id
            role_arr = np.zeros(n_bars, dtype=np.uint8)
            for b_i in range(n_bars):
                role_arr[b_i] = _classify_bar_role(ev_arr[b_i * 16:(b_i + 1) * 16])
            chart_entries.append((int(meter), ev_arr, role_arr))

        if chart_entries:
            out_bundles.append((audio_u8, cond_u8, chart_entries))

    return out_bundles if out_bundles else None


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    ssc_files: List[str] = []
    for pack_name in sorted(os.listdir(SONGS_ROOT)):
        pack_dir = os.path.join(SONGS_ROOT, pack_name)
        if not os.path.isdir(pack_dir):
            continue
        pref = pack_name[:2]
        if pref in EXCLUDED_PACK_PREFIXES:
            continue
        for song_name in sorted(os.listdir(pack_dir)):
            sdir = os.path.join(pack_dir, song_name)
            if not os.path.isdir(sdir):
                continue
            for fn in os.listdir(sdir):
                if fn.lower().endswith(".ssc"):
                    ssc_files.append(os.path.join(sdir, fn))
                    break

    print(f"Found {len(ssc_files)} official song .ssc files. Extracting 112D 2-stream HPSS with 6 threads...", flush=True)

    song_audio_list: List[np.ndarray] = []
    song_cond_list: List[np.ndarray] = []
    song_offsets: List[int] = [0]

    chart_song_ids: List[int] = []
    chart_meters: List[int] = []
    chart_ev_list: List[np.ndarray] = []
    chart_role_list: List[np.ndarray] = []
    chart_ev_offsets: List[int] = [0]
    chart_role_offsets: List[int] = [0]

    class_totals = np.zeros(7, dtype=np.int64)
    done_songs = 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_song_ssc, p): p for p in ssc_files}
        for fut in as_completed(futs):
            res = fut.result()
            done_songs += 1
            if done_songs % 100 == 0 or done_songs == len(ssc_files):
                print(
                    f"  [{done_songs}/{len(ssc_files)}] songs_ok={len(song_audio_list)} "
                    f"charts={len(chart_meters)} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
            if res is None:
                continue
            for audio_u8, cond_u8, chart_entries in res:
                sid = len(song_audio_list)
                song_audio_list.append(audio_u8)
                song_cond_list.append(cond_u8)
                song_offsets.append(song_offsets[-1] + len(audio_u8))

                for meter, ev_arr, role_arr in chart_entries:
                    chart_song_ids.append(sid)
                    chart_meters.append(meter)
                    chart_ev_list.append(ev_arr)
                    chart_role_list.append(role_arr)
                    chart_ev_offsets.append(chart_ev_offsets[-1] + len(ev_arr))
                    chart_role_offsets.append(chart_role_offsets[-1] + len(role_arr))
                    for c_i in range(7):
                        class_totals[c_i] += int(np.sum(ev_arr == c_i))

    out_path = os.path.join(OUT_DIR, "piu_musical_brain_v3_endgame_dataset.npz")
    np.savez_compressed(
        out_path,
        song_audio_u8=np.concatenate(song_audio_list, axis=0),
        song_cond_u8=np.concatenate(song_cond_list, axis=0),
        song_offsets=np.asarray(song_offsets, dtype=np.int64),
        chart_song_ids=np.asarray(chart_song_ids, dtype=np.int32),
        chart_meters=np.asarray(chart_meters, dtype=np.uint8),
        chart_events=np.concatenate(chart_ev_list, axis=0),
        chart_roles=np.concatenate(chart_role_list, axis=0),
        chart_ev_offsets=np.asarray(chart_ev_offsets, dtype=np.int64),
        chart_role_offsets=np.asarray(chart_role_offsets, dtype=np.int64),
        feat_dim=np.int32(V3_ENDGAME_FEAT_DIM),
        audio_dim=np.int32(V3_ENDGAME_AUDIO_DIM),
    )

    mb = os.path.getsize(out_path) / 1048576.0
    print(f"\nDONE in {time.time() - t0:.1f}s -> {out_path} ({mb:.2f} MB)", flush=True)
    print(f"Songs={len(song_audio_list)} Charts={len(chart_meters)} TotalTicks={chart_ev_offsets[-1]:,}", flush=True)
    names = ("NONE", "TAP", "HOLD_HEAD", "DOUBLE_HOLD", "JUMP_BRK", "TRIPLE3_SLAM", "HOLD_TAIL")
    for idx_n, nm in enumerate(names):
        print(f"  {idx_n} {nm:12s}: {int(class_totals[idx_n]):,}", flush=True)


if __name__ == "__main__":
    main()
