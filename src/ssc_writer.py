import math
import os
import re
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
        labels_str = raw.get("LABELS", "0.000000=Song Start")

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