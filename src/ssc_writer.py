import math
import os
import re
import shutil
import unicodedata
from typing import List, Dict, Any, Optional, Tuple
from src.timing import PiecewiseTimingMap


class SSCWriter:
    @staticmethod
    def sanitize(text: str) -> str:
        return text.replace(";", "").replace("\n", " ").replace("\r", " ").strip()

    @staticmethod
    def ascii_filename(text: str, fallback: str = "PIU_Track", max_len: int = 60) -> str:
        """
        Chuyển tên bài hát (kể cả tiếng Việt có dấu, chữ Nhật/Hàn 【太鼓の達人】...) thành tên file/thư mục
        100% ASCII sạch để PumpSanity / StepP1 / StepF2 (Windows ANSI) mở file .ssc và .mp3 không bao giờ lỗi!
        """
        s = str(text or "").replace("đ", "d").replace("Đ", "D")
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
        s = re.sub(r"[^A-Za-z0-9 _-]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip(" _-.")
        if max_len > 0 and len(s) > max_len:
            s = s[:max_len].strip(" _-.")
        return s or fallback

    @staticmethod
    def clamp_single_events_to_audio(
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        audio_duration_sec: float,
        margin_sec: float = 0.35,
    ) -> Dict[float, str]:
        """Cắt sạch mọi nốt tràn quá cuối file nhạc và tự đóng kín Hold Tail ('3') nếu bị cắt ngang."""
        if not event_map or audio_duration_sec <= 1.5:
            return dict(event_map)
        max_beat = max(4.0, timing_map.time_to_beat(max(1.0, float(audio_duration_sec) - margin_sec)))
        max_beat_q = math.floor(max_beat * 4.0) * 0.25

        kept: Dict[float, str] = {}
        open_holds: Dict[int, float] = {}
        for b in sorted(event_map.keys()):
            if b > max_beat_q + 1e-6:
                break
            row = event_map[b]
            kept[b] = row
            for ln, ch in enumerate(row):
                if ch == "2":
                    open_holds[ln] = b
                elif ch == "3":
                    open_holds.pop(ln, None)

        # Nếu còn Hold đang mở tại biên cắt -> đóng đuôi '3' gọn tại max_beat_q (hoặc biến '2' thành '1' nếu quá sát)
        if open_holds:
            for ln, start_b in list(open_holds.items()):
                close_b = max(start_b + 0.5, max_beat_q)
                if close_b > max_beat_q + 0.25:
                    # Hold mở quá sát cuối bài -> đổi '2' thành tap '1' để giữ 0 lỗi Hold
                    r_arr = list(kept[start_b])
                    r_arr[ln] = "1"
                    kept[start_b] = "".join(r_arr)
                else:
                    r_arr = list(kept.get(close_b, "00000"))
                    r_arr[ln] = "3"
                    kept[close_b] = "".join(r_arr)
        return kept

    @staticmethod
    def clamp_coop_maps_to_audio(
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
        timing_map: PiecewiseTimingMap,
        audio_duration_sec: float,
        margin_sec: float = 0.35,
    ) -> Tuple[Dict[float, Dict[int, str]], Dict[float, Dict[int, str]]]:
        """Cắt sạch mọi nốt Co-op x2 tràn quá cuối file nhạc & tự đóng kín mọi Hold đang mở."""
        if audio_duration_sec <= 1.5:
            return dict(p1_map), dict(p2_map)
        max_beat = max(4.0, timing_map.time_to_beat(max(1.0, float(audio_duration_sec) - margin_sec)))
        max_beat_q = math.floor(max_beat * 4.0) * 0.25

        def _clamp_one(pmap: Dict[float, Dict[int, str]]) -> Dict[float, Dict[int, str]]:
            out: Dict[float, Dict[int, str]] = {}
            open_h: Dict[int, float] = {}
            for b in sorted(pmap.keys()):
                if b > max_beat_q + 1e-6:
                    break
                rd = dict(pmap[b])
                out[b] = rd
                for ln, ch in rd.items():
                    if ch == "2":
                        open_h[ln] = b
                    elif ch == "3":
                        open_h.pop(ln, None)
            for ln, sb in list(open_h.items()):
                if sb + 0.5 > max_beat_q + 1e-6:
                    out[sb][ln] = "1"
                else:
                    out.setdefault(max_beat_q, {})[ln] = "3"
            return out

        return _clamp_one(p1_map), _clamp_one(p2_map)

    @staticmethod
    def build_char_grid(event_map: Dict[float, str], num_rows: int) -> List[List[str]]:
        """Chuyển event_map sang lưới 5 lane x num_rows, ghi nhập thay vì ghi đè.

        Mỗi event được làm tròn tới row 1/16 (b * 4). Nếu 2 event rơi cùng row,
        ta giữ cả note ở các lane khác nhau và ưu tiên hold head/tail ('2'/'3')
        hơn tap ('1'); hold đã có không bị tail hay tap khác ghi mất.
        """
        grid = [['0'] * 5 for _ in range(num_rows)]
        for b, row in sorted(event_map.items()):
            idx = int(round(b * 4.0))
            if not (0 <= idx < num_rows):
                continue
            for lane, ch in enumerate(row):
                if ch == '0':
                    continue
                current = grid[idx][lane]
                if current == '0' or (current == '1' and ch in ('2', '3')):
                    grid[idx][lane] = ch
                # Ngược lại giữ nguyên ô hiện tại (không làm mất hold đã có).
        return grid

    @staticmethod
    def build_coop_measures(
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
        num_rows: int,
    ) -> List[List[str]]:
        """Chuyển p1_map & p2_map (10 lane) thành các measure 16-row chuẩn PumpSanity Co-op x2."""
        max_idx = -1
        for p_map in (p1_map, p2_map):
            for b in p_map.keys():
                idx = int(round(float(b) * 4.0))
                if idx > max_idx:
                    max_idx = idx
        effective_rows = max(int(num_rows), max_idx + 1)
        total_rows = max(16, ((effective_rows + 15) // 16) * 16)
        grid = [["0"] * 10 for _ in range(total_rows)]

        token_specs = (
            (p1_map, {"1": "{110}", "2": "{210}", "3": "{310}"}, "{110}"),
            (p2_map, {"1": "{120}", "2": "{220}", "3": "{320}"}, "{120}"),
        )
        for p_map, tokens, tap_tok in token_specs:
            for b, row_dict in sorted(p_map.items()):
                idx = int(round(float(b) * 4.0))
                if not (0 <= idx < total_rows):
                    continue
                for lane, ch in row_dict.items():
                    if not (0 <= lane < 10) or ch not in tokens:
                        continue
                    tok = tokens[ch]
                    current = grid[idx][lane]
                    if current == "0" or (current == tap_tok and ch in ("2", "3")):
                        grid[idx][lane] = tok

        flat_rows = ["".join(r) for r in grid]
        return [flat_rows[i:i + 16] for i in range(0, len(flat_rows), 16)]

    @staticmethod
    def _quantize_measure_rows(
        measure_events: List[Tuple[float, str]],
        num_lanes: int,
    ) -> List[str]:
        """
        Quantize one measure's events into 16 rows (standard 1/16), 12 rows (native 1/12 triplet),
        or 48 rows (mixed 1/16 + 1/12) with zero timing drift.
        """
        if not measure_events:
            return ["0" * num_lanes] * 16

        need_16 = False
        need_12 = False
        for frac, _ in measure_events:
            f16 = frac * 16.0
            f12 = frac * 12.0
            err16 = abs(f16 - round(f16))
            err12 = abs(f12 - round(f12))
            if err12 < 0.04 and err16 > 0.08:
                need_12 = True
            elif err16 < 0.08 and err12 > 0.04:
                need_16 = True

        n_rows = 48 if (need_16 and need_12) else (12 if need_12 else 16)
        grid = [["0"] * num_lanes for _ in range(n_rows)]
        for frac, row in measure_events:
            idx = int(round(frac * n_rows))
            if idx >= n_rows:
                idx = n_rows - 1
            if idx < 0:
                idx = 0
            for lane, ch in enumerate(str(row)[:num_lanes]):
                if ch == "0":
                    continue
                cur = grid[idx][lane]
                if cur == "0" or (cur == "1" and ch in ("2", "3")):
                    grid[idx][lane] = ch
        return ["".join(r) for r in grid]

    @classmethod
    def build_single_measures(
        cls,
        event_map: Dict[float, str],
        num_measures: int,
    ) -> List[List[str]]:
        """Build 5-panel Single measures supporting native 16-row (1/16), 12-row (1/12 triplet), and 48-row mixed bars."""
        max_m = max((int(math.floor((float(b) + 1e-5) / 4.0)) for b in event_map.keys()), default=-1)
        total_m = max(1, int(num_measures), max_m + 1)
        by_m: Dict[int, List[Tuple[float, str]]] = {}
        for b, row in sorted(event_map.items()):
            bf = float(b)
            m_idx = int(math.floor((bf + 1e-5) / 4.0))
            frac = max(0.0, (bf - m_idx * 4.0) / 4.0)
            if frac >= 1.0 - 1e-5:
                m_idx += 1
                frac = 0.0
            if 0 <= m_idx < total_m:
                by_m.setdefault(m_idx, []).append((frac, str(row)))
        return [cls._quantize_measure_rows(by_m.get(m, []), 5) for m in range(total_m)]

    @classmethod
    def build_multipanel_measures(
        cls,
        event_map: Dict[float, str],
        num_rows: int,
        num_lanes: int,
    ) -> List[List[str]]:
        """Convert a 10-panel Double or 6-panel Half-Double event_map into 16/12/48-row measures."""
        max_m = max((int(math.floor((float(b) + 1e-5) / 4.0)) for b in event_map.keys()), default=-1)
        total_m = max(1, (int(num_rows) + 15) // 16, max_m + 1)
        by_m: Dict[int, List[Tuple[float, str]]] = {}
        for b, row in sorted(event_map.items()):
            bf = float(b)
            m_idx = int(math.floor((bf + 1e-5) / 4.0))
            frac = max(0.0, (bf - m_idx * 4.0) / 4.0)
            if frac >= 1.0 - 1e-5:
                m_idx += 1
                frac = 0.0
            if 0 <= m_idx < total_m:
                by_m.setdefault(m_idx, []).append((frac, str(row)))
        return [cls._quantize_measure_rows(by_m.get(m, []), num_lanes) for m in range(total_m)]

    @staticmethod
    def build_section_labels(measure_roles: List[str]) -> str:
        """Build PumpSanity/ArrowVortex #LABELS entries from per-measure musical roles."""
        if not measure_roles:
            return "0.000000=Song Start"
        role_title = {
            "INTRO": "Intro",
            "WARMUP": "Intro",
            "RAMP": "Verse",
            "PRE_DROP": "Buildup",
            "CLIMAX": "Drop",
            "BREAKDOWN": "Breakdown",
            "REST": "Break",
            "COOLDOWN": "Cooldown",
            "ENDING": "Outro",
        }
        entries: List[str] = []
        drop_idx = 0
        prev_lbl = ""
        for m_i, r_raw in enumerate(measure_roles):
            lbl_base = role_title.get(str(r_raw or "").upper().strip(), "Section")
            if m_i == 0:
                lbl = "Intro" if lbl_base in ("Intro", "Verse", "Break") else lbl_base
            elif lbl_base == prev_lbl:
                continue
            elif lbl_base == "Drop":
                drop_idx += 1
                lbl = f"Drop {drop_idx}"
            else:
                lbl = lbl_base
            entries.append(f"{m_i * 4.0:.6f}={lbl}")
            prev_lbl = lbl_base
        return ",\n     ".join(entries) if entries else "0.000000=Song Start"

    @classmethod
    def write_ssc(
        cls,
        output_path: str,
        meta: Dict[str, Any],
        timing_map: PiecewiseTimingMap,
        measures: List[List[str]],
        chart_mode: str = "single",
    ):
        # 1. Format #OFFSET và #BPMS
        offset_val = f"{timing_map.offset:.6f}"
        bpms_entries = [f"{p.beat:.6f}={p.bpm:.6f}" for p in timing_map.points]
        bpms_str = ",\n     ".join(bpms_entries)

        # 2. Bảo lưu nguyên vẹn các tag khác nếu có từ file nguồn
        raw = timing_map.raw_tags
        stops_str = raw.get("STOPS", "")
        delays_str = raw.get("DELAYS", "")
        warps_str = raw.get("WARPS", "")
        tickcounts_str = raw.get("TICKCOUNTS", "0.000000=4")
        speeds_str = raw.get("SPEEDS", "0.000000=1.000000=0.000000=0")
        scrolls_str = raw.get("SCROLLS", "0.000000=1.000000")
        fakes_str = raw.get("FAKES", "")
        attacks_str = raw.get("ATTACKS", "")
        labels_str = str(meta.get("labels") or raw.get("LABELS") or "0.000000=Song Start")

        credit_val = cls.sanitize(str(meta.get('stepmaker', 'PumpChartGen')))
        mode = str(chart_mode or "single").lower().strip()
        attack_line = [f"#ATTACKS:{attacks_str};"] if attacks_str else []
        if mode == "coop_x2":
            notedata_header = [
                "//---------------pump-double-p - CO-OP x2----------------",
                "#NOTEDATA:;",
                "#CHARTNAME:Co-op x2;",
                "#STEPSTYPE:pump-double-p;",
                "#DESCRIPTION:CO-OP x2;",
                "#LABELTYPE:UCS;",
                "#PLAYERS:2;",
                "#SEPARATENOTES:YES;",
                "#PRELOADNOTESKIN:perfor1,perfor2;",
                "#DIFFICULTY:Challenge;",
                "#METER:50;",
                "#RADARVALUES:0,0,0,0,0;",
                f"#CREDIT:{credit_val};",
                *attack_line,
                "#NOTES:",
            ]
        elif mode == "double":
            notedata_header = [
                "//---------------pump-double - ----------------",
                "#NOTEDATA:;",
                f"#CHARTNAME:{cls.sanitize(str(meta.get('chart_name', 'PumpChartGen')))};",
                "#STEPSTYPE:pump-double;",
                f"#DESCRIPTION:D{meta.get('meter', 16)};",
                "#DIFFICULTY:Challenge;",
                f"#METER:{meta.get('meter', 16)};",
                "#RADARVALUES:0,0,0,0,0;",
                f"#CREDIT:{credit_val};",
                *attack_line,
                "#NOTES:",
            ]
        elif mode == "halfdouble":
            notedata_header = [
                "//---------------pump-halfdouble - ----------------",
                "#NOTEDATA:;",
                f"#CHARTNAME:{cls.sanitize(str(meta.get('chart_name', 'PumpChartGen')))};",
                "#STEPSTYPE:pump-halfdouble;",
                f"#DESCRIPTION:D{meta.get('meter', 14)} HALFDOUBLE;",
                "#DIFFICULTY:Challenge;",
                f"#METER:{meta.get('meter', 14)};",
                "#RADARVALUES:0,0,0,0,0;",
                f"#CREDIT:{credit_val};",
                *attack_line,
                "#NOTES:",
            ]
        else:
            notedata_header = [
                "//---------------pump-single - ----------------",
                "#NOTEDATA:;",
                f"#CHARTNAME:{cls.sanitize(str(meta.get('chart_name', 'PumpChartGen')))};",
                "#STEPSTYPE:pump-single;",
                f"#DESCRIPTION:S{meta.get('meter', 15)};",
                "#DIFFICULTY:Challenge;",
                f"#METER:{meta.get('meter', 15)};",
                "#RADARVALUES:0,0,0,0,0;",
                f"#CREDIT:{credit_val};",
                *attack_line,
                "#NOTES:",
            ]

        banner_file = cls.sanitize(str(meta.get("banner_file", "")))
        bg_file = cls.sanitize(str(meta.get("background_file", "")))
        previewvid_file = cls.sanitize(str(meta.get("previewvid_file", "")))
        bgchanges_str = cls.sanitize(str(meta.get("bgchanges", "")))
        sample_start = float(meta.get("sample_start", 0.0) or 0.0)
        sample_len = float(meta.get("sample_length", 15.0) or 15.0)
        display_bpm_val = meta.get("display_bpm")
        if display_bpm_val is None and timing_map.points:
            bpms_only = [p.bpm for p in timing_map.points]
            lo_b, hi_b = min(bpms_only), max(bpms_only)
            display_bpm_str = f"{lo_b:.0f}" if abs(hi_b - lo_b) < 0.5 else f"{lo_b:.0f}:{hi_b:.0f}"
        else:
            display_bpm_str = cls.sanitize(str(display_bpm_val or ""))

        lines = [
            "#VERSION:0.83;",
            f"#TITLE:{cls.sanitize(str(meta.get('title', 'Untitled')))};",
            f"#SUBTITLE:{cls.sanitize(str(meta.get('subtitle', '')))};",
            f"#ARTIST:{cls.sanitize(str(meta.get('artist', 'Unknown')))};",
            "#CATEGORY:ORIGINAL;",
            "#HEARTS:2;",
            "#VOLUME:100;",
            f"#CREDIT:{credit_val};",
            f"#BANNER:{banner_file};",
            f"#BACKGROUND:{bg_file};",
            f"#PREVIEWVID:{previewvid_file};",
            f"#BGCHANGES:{bgchanges_str};",
            f"#MUSIC:{cls.sanitize(str(meta.get('music_file', 'audio.mp3')))};",
            f"#OFFSET:{offset_val};",
            f"#SAMPLESTART:{sample_start:.6f};",
            f"#SAMPLELENGTH:{sample_len:.6f};",
            "#SELECTABLE:YES;",
            "#SONGTYPE:ARCADE;",
            f"#DISPLAYBPM:{display_bpm_str};",
            f"#BPMS:{bpms_str};",
            f"#STOPS:{stops_str};" if stops_str else "#STOPS:;",
            f"#DELAYS:{delays_str};" if delays_str else "#DELAYS:;",
            f"#WARPS:{warps_str};" if warps_str else "#WARPS:;",
            "#TIMESIGNATURES:0.000000=4=4;",
            f"#TICKCOUNTS:{tickcounts_str};",
            "#COMBOS:0.000000=1;",
            f"#SPEEDS:{speeds_str};" if speeds_str else "#SPEEDS:;",
            f"#SCROLLS:{scrolls_str};",
            f"#FAKES:{fakes_str};" if fakes_str else "#FAKES:;",
            f"#LABELS:{labels_str};",
            "",
            *notedata_header,
        ]

        for i, m in enumerate(measures):
            for row in m:
                lines.append(row)
            lines.append(";" if i == len(measures) - 1 else ",")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    _SPLIT_TIMING_TAGS: Tuple[str, ...] = (
        "OFFSET", "BPMS", "STOPS", "DELAYS", "WARPS",
        "TIMESIGNATURES", "TICKCOUNTS", "COMBOS",
        "SPEEDS", "SCROLLS", "FAKES", "LABELS",
    )

    _CHART_META_TAGS: Tuple[str, ...] = (
        "CHARTNAME", "STEPSTYPE", "DESCRIPTION", "LABELTYPE",
        "PLAYERS", "SEPARATENOTES", "PRELOADNOTESKIN",
        "DIFFICULTY", "METER", "RADARVALUES", "CREDIT", "ATTACKS",
    )

    @classmethod
    def _parse_ssc_tags(cls, text: str) -> Dict[str, str]:
        """Extract `#TAG:VALUE;` pairs from an SSC header or NOTEDATA block (excluding #NOTES)."""
        tags: Dict[str, str] = {}
        for m in re.finditer(r"#([A-Za-z0-9_]+):(.*?);", text, re.S):
            key = m.group(1).upper().strip()
            if key in ("NOTEDATA", "NOTES"):
                continue
            tags[key] = m.group(2).strip()
        return tags

    @classmethod
    def parse_ssc_charts(cls, ssc_path: str) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
        """
        Parse an `.ssc` file into `(song_header_tags, charts)` where each chart carries
        its own metadata, notes body, and resolved per-chart Split Timing tags.
        """
        with open(ssc_path, "r", encoding="utf-8", errors="ignore") as fh:
            raw = fh.read()

        parts = re.split(r"#NOTEDATA:\s*;", raw, flags=re.I)
        song_tags = cls._parse_ssc_tags(parts[0]) if parts else {}
        charts: List[Dict[str, Any]] = []

        for blk in parts[1:]:
            m_notes = re.search(r"#NOTES:\s*(.*?);", blk, re.S | re.I)
            if not m_notes:
                continue
            head_part = blk[:m_notes.start()]
            c_tags = cls._parse_ssc_tags(head_part)
            notes_body = m_notes.group(1).strip()

            # Inherit missing timing/gimmick tags from the source song header for clean Split Timing
            timing_tags: Dict[str, str] = {}
            for tk in cls._SPLIT_TIMING_TAGS:
                if tk in c_tags:
                    timing_tags[tk] = c_tags[tk]
                elif tk in song_tags:
                    timing_tags[tk] = song_tags[tk]

            if "CREDIT" not in c_tags and "CREDIT" in song_tags:
                c_tags["CREDIT"] = song_tags["CREDIT"]
            if str(c_tags.get("DIFFICULTY", "")).strip().lower() == "edit" or not c_tags.get("DIFFICULTY"):
                c_tags["DIFFICULTY"] = "Challenge"

            st = str(c_tags.get("STEPSTYPE", "pump-single")).strip().lower()
            try:
                mt = int(float(str(c_tags.get("METER", "15")).strip()))
            except ValueError:
                mt = 15

            charts.append({
                "source_path": os.path.abspath(ssc_path),
                "stepstype": st,
                "meter": mt,
                "description": str(c_tags.get("DESCRIPTION", "")).strip(),
                "meta_tags": c_tags,
                "timing_tags": timing_tags,
                "notes_body": notes_body,
            })

        return song_tags, charts

    @classmethod
    def merge_ssc_files(
        cls,
        ssc_paths: List[str],
        output_dir: str,
        song_title: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Merge multiple tested `.ssc` files into a single multi-chart `.ssc` song folder
        with full per-chart Split Timing, arcade difficulty ordering, and deduplication.
        Returns `(merged_ssc_path, merged_charts)`.
        """
        valid_paths = [os.path.abspath(p) for p in ssc_paths if p and os.path.isfile(p)]
        if not valid_paths:
            raise ValueError("No valid .ssc files selected to merge.")

        base_header: Dict[str, str] = {}
        audio_src_path: Optional[str] = None
        all_charts: List[Dict[str, Any]] = []

        for p in valid_paths:
            s_tags, charts = cls.parse_ssc_charts(p)
            if not base_header:
                base_header = dict(s_tags)
            else:
                for k_fill in ("TITLE", "ARTIST", "CREDIT", "SAMPLESTART", "SAMPLELENGTH", "DISPLAYBPM"):
                    if not base_header.get(k_fill) and s_tags.get(k_fill):
                        base_header[k_fill] = s_tags[k_fill]
            if audio_src_path is None:
                m_file = str(s_tags.get("MUSIC", "")).strip()
                cand_audio = os.path.join(os.path.dirname(p), m_file) if m_file else ""
                if cand_audio and os.path.isfile(cand_audio):
                    audio_src_path = cand_audio
                else:
                    for fn in os.listdir(os.path.dirname(p)):
                        if fn.lower().endswith((".mp3", ".ogg", ".wav")):
                            audio_src_path = os.path.join(os.path.dirname(p), fn)
                            break
            all_charts.extend(charts)

        if not all_charts:
            raise ValueError("Selected .ssc files contain no playable #NOTEDATA charts.")

        # Deduplicate by (stepstype, meter, description): later selection replaces older chart cleanly
        dedup_map: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
        for ch in all_charts:
            key = (ch["stepstype"], int(ch["meter"]), ch["description"].upper())
            dedup_map[key] = ch

        mode_order = {
            "pump-single": 0,
            "pump-halfdouble": 1,
            "pump-double": 2,
            "pump-double-p": 3,
            "pump-routine": 4,
        }
        merged_charts = sorted(
            dedup_map.values(),
            key=lambda c: (mode_order.get(c["stepstype"], 9), int(c["meter"]), c["description"]),
        )

        final_title = cls.sanitize(song_title) if (song_title and song_title.strip()) else cls.sanitize(base_header.get("TITLE", "Merged_PIU_Song"))
        clean_name = cls.ascii_filename(final_title, fallback="Merged_PIU_Song")
        os.makedirs(output_dir, exist_ok=True)

        music_filename = base_header.get("MUSIC", f"{clean_name}.mp3")
        if audio_src_path and os.path.isfile(audio_src_path):
            ext = os.path.splitext(audio_src_path)[1].lower() or ".mp3"
            music_filename = f"{clean_name}{ext}"
            dest_audio = os.path.join(output_dir, music_filename)
            if os.path.abspath(audio_src_path) != os.path.abspath(dest_audio):
                shutil.copy2(audio_src_path, dest_audio)

        # Build clean global song header from the base chart
        def _h(tag: str, default: str = "") -> str:
            return base_header.get(tag, default)

        lines: List[str] = [
            "#VERSION:0.83;",
            f"#TITLE:{final_title};",
            f"#SUBTITLE:{_h('SUBTITLE')};",
            f"#ARTIST:{_h('ARTIST', 'Unknown')};",
            f"#CATEGORY:{_h('CATEGORY', 'ORIGINAL')};",
            f"#HEARTS:{_h('HEARTS', '2')};",
            f"#VOLUME:{_h('VOLUME', '100')};",
            f"#CREDIT:{_h('CREDIT', 'PumpChartGen')};",
            f"#BANNER:{_h('BANNER')};",
            f"#BACKGROUND:{_h('BACKGROUND')};",
            f"#PREVIEWVID:{_h('PREVIEWVID')};",
            f"#BGCHANGES:{_h('BGCHANGES')};",
            f"#MUSIC:{music_filename};",
            f"#OFFSET:{_h('OFFSET', '0.000000')};",
            f"#SAMPLESTART:{_h('SAMPLESTART', '0.000000')};",
            f"#SAMPLELENGTH:{_h('SAMPLELENGTH', '15.000000')};",
            "#SELECTABLE:YES;",
            f"#SONGTYPE:{_h('SONGTYPE', 'ARCADE')};",
            f"#DISPLAYBPM:{_h('DISPLAYBPM', '150')};",
            f"#BPMS:{_h('BPMS', '0.000000=150.000')};",
            f"#STOPS:{_h('STOPS')};",
            f"#DELAYS:{_h('DELAYS')};",
            f"#WARPS:{_h('WARPS')};",
            f"#TIMESIGNATURES:{_h('TIMESIGNATURES', '0.000000=4=4')};",
            f"#TICKCOUNTS:{_h('TICKCOUNTS', '0.000000=4')};",
            f"#COMBOS:{_h('COMBOS', '0.000000=1')};",
            f"#SPEEDS:{_h('SPEEDS', '0.000000=1.000000=0.000000=0')};",
            f"#SCROLLS:{_h('SCROLLS', '0.000000=1.000000')};",
            f"#FAKES:{_h('FAKES')};",
            f"#LABELS:{_h('LABELS', '0.000000=Song Start')};",
        ]

        # Append every chart block with full Split Timing tags directly inside #NOTEDATA:;
        for ch in merged_charts:
            mt_tags = ch["meta_tags"]
            tm_tags = ch["timing_tags"]
            st_lbl = ch["stepstype"]
            desc_lbl = ch["description"] or f"M{ch['meter']}"
            lines.append("")
            lines.append(f"//---------------{st_lbl} - {desc_lbl}----------------")
            lines.append("#NOTEDATA:;")
            for mk in cls._CHART_META_TAGS:
                if mk in mt_tags and (mt_tags[mk] != "" or mk in ("CHARTNAME", "DESCRIPTION")):
                    lines.append(f"#{mk}:{mt_tags[mk]};")
            for tk in cls._SPLIT_TIMING_TAGS:
                if tk in tm_tags:
                    lines.append(f"#{tk}:{tm_tags[tk]};")
            lines.append("#NOTES:")
            lines.append(ch["notes_body"])
            lines.append(";")

        out_ssc = os.path.join(output_dir, f"{clean_name}.ssc")
        with open(out_ssc, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

        return out_ssc, merged_charts