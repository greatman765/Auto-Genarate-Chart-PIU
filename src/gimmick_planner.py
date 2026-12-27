import math
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Set
from src.timing import PiecewiseTimingMap


def _normalize_measure_data(val: Any) -> Dict[int, float]:
    """
    Chuyển đổi dữ liệu drive/rms từ list, tuple hoặc dict thành Dict[int, float] an toàn.
    Tránh lỗi 'list' object has no attribute 'get' khi truyền vào từ GUI/Pipeline.
    """
    if val is None:
        return {}
    if isinstance(val, dict):
        return {int(k): float(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return {i: float(v) for i, v in enumerate(val)}
    return {}


@dataclass
class VisualScrollGimmickResult:
    """Kết quả tổng hợp toàn bộ kế hoạch Gimmick chuẩn Andamiro / PumpSanity 0.95.2."""
    scrolls_entries: List[Tuple[float, float]] = field(default_factory=list)  # (beat, scroll_ratio)
    speeds_entries: List[Tuple[float, float, float, int]] = field(default_factory=list)  # (beat, speed, delay, unit)
    tickcounts_entries: List[Tuple[float, int]] = field(default_factory=list)  # (beat, ticks)
    fakes_entries: List[Tuple[float, float]] = field(default_factory=list)  # (beat, length_beats)
    attacks_entries: List[Tuple[float, float, str]] = field(default_factory=list)  # (time_sec, len_sec, mods)
    # Danh sách vùng thuộc tính nốt PumpSanity: (start_beat, end_beat, attr_hex, label)
    # attr_hex: "1" = Appear/Sudden ({101}/{111}), "2" = Vanish ({102}/{112}), "8" = Fake ({108}), "a" = Fake+Vanish ({11a})
    note_effect_zones: List[Tuple[float, float, str, str]] = field(default_factory=list)
    # Danh sách hàng chèn nốt giả (Fake Decoy Wall) tại beat trống trước cú Drop: (beat, kind)
    fake_decoy_beats: List[Tuple[float, str]] = field(default_factory=list)
    summary_messages: List[str] = field(default_factory=list)
    vanish_notes_applied: int = 0
    appear_notes_applied: int = 0
    fake_notes_applied: int = 0


class GimmickPlanner:
    """
    Bộ lập trình Gimmick toàn diện chuẩn Pump It Up XX / Phoenix / PumpSanity 0.95.2:
    100% bảo toàn nhịp gốc (KHÔNG dùng #STOPS gây lệch audio).

    Hỗ trợ 4 mức độ (gimmick_level):
    - "OFF": Tắt toàn bộ gimmick.
    - "LIGHT": #SPEEDS mượt + #SCROLLS co dãn thị giác + #TICKCOUNTS nổ combo trên Long Hold.
    - "STANDARD" (Chuẩn Andamiro): Thêm Visual Freeze (#SCROLLS=0 không lệch nhạc) +
      Per-note VANISH ({102}/{202}/{302} | Co-op {112}/{122}) +
      Per-note APPEAR/SUDDEN ({101}/{201}/{301} | Co-op {111}/{121}).
    - "HEAVY" (Boss Special): Thêm Fake Decoy Wall ({108}/{11a}-{12a} + #FAKES) +
      #ATTACKS toàn màn hình (Hidden / Sudden / Blink) ở các đoạn nghỉ/chuyển nhịp an toàn.
    """

    VALID_LEVELS = ("OFF", "BEAT_PULSE", "LIGHT", "STANDARD", "HEAVY")

    @classmethod
    def normalize_level(cls, level: Optional[str], enable_flag: bool = True) -> str:
        if not enable_flag:
            return "OFF"
        lv = str(level or "STANDARD").upper().strip()
        if lv in cls.VALID_LEVELS:
            return lv
        if "PULSE" in lv or "THUMP" in lv or "BASS" in lv:
            return "BEAT_PULSE"
        return "STANDARD"

    @classmethod
    def identify_drop_measures(
        cls,
        total_measures: int,
        measure_drives: Any,
        directives: Optional[List[Any]] = None,
        measure_roles: Optional[List[str]] = None,
    ) -> List[int]:
        """Xác định các measure mở màn cho đoạn Drop / Climax."""
        drives_dict = _normalize_measure_data(measure_drives)
        drops: List[int] = []

        if directives:
            for idx, d in enumerate(directives):
                r_mode = getattr(d, "rhythm_mode", "")
                s_m = getattr(d, "start_measure", -1)
                if r_mode in ("STREAM_16TH", "BURST_MIX") and s_m > 2:
                    prev_mode = getattr(directives[idx - 1], "rhythm_mode", "") if idx > 0 else ""
                    if prev_mode not in ("STREAM_16TH", "BURST_MIX"):
                        if s_m not in drops and s_m < total_measures:
                            drops.append(s_m)

        # Fallback theo chuyển pha measure_roles (vào CLIMAX sau đoạn êm/RAMP, ưu tiên các block >= 2 khuôn)
        if not drops and measure_roles:
            for m in range(4, min(total_measures - 2, len(measure_roles))):
                if measure_roles[m] == "CLIMAX" and measure_roles[m - 1] != "CLIMAX":
                    is_multi_bar = (m + 1 < len(measure_roles) and measure_roles[m + 1] == "CLIMAX")
                    if is_multi_bar and not any(abs(existing - m) <= 6 for existing in drops):
                        drops.append(m)
            if not drops:
                for m in range(4, min(total_measures - 2, len(measure_roles))):
                    if measure_roles[m] == "CLIMAX" and measure_roles[m - 1] != "CLIMAX":
                        if not any(abs(existing - m) <= 6 for existing in drops):
                            drops.append(m)

        # Fallback theo độ nhảy vọt Rhythmic Drive
        if not drops:
            for m in range(2, total_measures - 2):
                curr_d = drives_dict.get(m, 0.0)
                prev_d = drives_dict.get(m - 1, 0.0)
                if curr_d >= 0.75 and (curr_d - prev_d) >= 0.18:
                    if not any(abs(existing - m) <= 6 for existing in drops):
                        drops.append(m)

        # Giới hạn tối đa 5 cú Drop nổi bật nhất để gimmick không bị loãng
        return sorted(drops)[:5]

    @classmethod
    def identify_slow_sections(
        cls,
        total_measures: int,
        measure_drives: Any,
        measure_rms: Any,
        directives: Optional[List[Any]] = None,
        measure_roles: Optional[List[str]] = None,
    ) -> List[Tuple[int, int, float, str]]:
        """Quét tìm các đoạn nhạc chậm, êm hoặc lắng xuống để áp dụng Slow Note / Smooth Speed."""
        drives_dict = _normalize_measure_data(measure_drives)
        rms_dict = _normalize_measure_data(measure_rms)
        slow_sections: List[Tuple[int, int, float, str]] = []

        # 1. Intro Slow
        intro_end = 0
        for m in range(min(12, total_measures)):
            d = drives_dict.get(m, 0.0)
            if d < 0.45:
                intro_end = m + 1
            else:
                break
        if intro_end >= 2:
            slow_sections.append((0, intro_end - 1, 0.72, "Intro êm dịu, nốt trôi thong thả (0.72x)"))

        # 2. Breakdown / Bridge giữa bài
        if directives:
            for d in directives:
                mode = getattr(d, "rhythm_mode", "")
                s_m = getattr(d, "start_measure", 0)
                e_m = getattr(d, "end_measure", 0)
                if mode in ("HOLD_LYRICAL", "REST") and s_m >= intro_end and e_m < total_measures - 2:
                    slow_sections.append((s_m, e_m, 0.65, f"Breakdown M{s_m:02d}-M{e_m:02d} lắng xuống, Slow note (0.65x)"))
        elif measure_roles:
            cur_s = None
            for m in range(intro_end, max(intro_end, total_measures - 3)):
                r = measure_roles[m] if m < len(measure_roles) else "NORMAL"
                if r in ("BREAKDOWN", "COOLDOWN", "WARMUP") and m >= 4:
                    if cur_s is None:
                        cur_s = m
                else:
                    if cur_s is not None:
                        if m - cur_s >= 2:
                            slow_sections.append((cur_s, m - 1, 0.68, f"Khúc lắng M{cur_s:02d}-M{m - 1:02d}, Slow note (0.68x)"))
                        cur_s = None
            if cur_s is not None and (total_measures - 3 - cur_s >= 2):
                slow_sections.append((cur_s, total_measures - 4, 0.68, f"Khúc lắng M{cur_s:02d}, Slow note (0.68x)"))
        else:
            cur_slow_start = None
            for m in range(intro_end, total_measures - 3):
                d = drives_dict.get(m, 0.5)
                r = rms_dict.get(m, 0.5)
                if d < 0.45 or r < 0.32:
                    if cur_slow_start is None:
                        cur_slow_start = m
                else:
                    if cur_slow_start is not None:
                        if m - cur_slow_start >= 2:
                            slow_sections.append((cur_slow_start, m - 1, 0.68, f"Khúc lắng M{cur_slow_start:02d}-M{m - 1:02d}, Slow note (0.68x)"))
                        cur_slow_start = None
            if cur_slow_start is not None and (total_measures - 3 - cur_slow_start >= 2):
                slow_sections.append((cur_slow_start, total_measures - 4, 0.68, f"Khúc lắng M{cur_slow_start:02d}, Slow note (0.68x)"))

        # 3. Outro cuối bài
        outro_start = None
        for m in range(max(0, int(total_measures * 0.82)), total_measures):
            d = drives_dict.get(m, 0.5)
            if d < 0.48:
                if outro_start is None:
                    outro_start = m
            else:
                outro_start = None
        if outro_start is not None and (total_measures - outro_start >= 2):
            slow_sections.append((outro_start, total_measures - 1, 0.70, "Outro hạ nhiệt kết bài, Slow note (0.70x)"))

        return slow_sections

    @classmethod
    def _build_balanced_tickcounts(
        cls,
        measures: Optional[List[List[str]]],
        measure_roles: Optional[List[str]],
        slow_sections: Optional[List[Tuple[int, int, float, float]]],
        target_meter: int,
    ) -> Tuple[List[Tuple[float, int]], int, int]:
        """
        Build balanced PIU Phoenix #TICKCOUNTS:
        - Normal active gameplay holds & intro/walk holds (INTRO / WARMUP / RAMP / PRE_DROP / CLIMAX):
          low base tick rate (1 tick/beat on >=18 boss/expert, 2 ticks/beat on <18)
          so holds do NOT inflate combo or over-heal HP.
        - Genuine single long holds (>= 2.5 beats) inside BREAKDOWN / REST / COOLDOWN / ENDING:
          gently boosted to 4-6 ticks/beat (moderate arcade feel), then immediately reset
          back to base_tick after the hold ends.
        """
        base_tick = 1 if int(target_meter or 16) >= 18 else 2
        tick_map: Dict[float, int] = {0.0: base_tick}

        rest_roles = {"BREAKDOWN", "REST", "COOLDOWN", "ENDING"}
        active_or_intro_roles = {"INTRO", "WARMUP", "RAMP", "PRE_DROP", "CLIMAX"}
        slow_bars: set = set()
        for s_m, e_m, _, _ in (slow_sections or []):
            for bm in range(int(s_m), int(e_m) + 1):
                # Never treat early Intro/Warmup slow sections as rest-hold combo boosters
                if bm >= 6:
                    slow_bars.add(bm)

        def _is_rest_hold(hb: float, tb: float) -> bool:
            m_s = int(hb // 4.0)
            m_e = int(max(hb, tb - 0.01) // 4.0)
            for bm in range(m_s, m_e + 1):
                if measure_roles and 0 <= bm < len(measure_roles):
                    r_lbl = str(measure_roles[bm]).upper()
                    if r_lbl in rest_roles:
                        return True
                    if r_lbl in active_or_intro_roles:
                        continue
                if bm in slow_bars:
                    return True
            return False

        long_holds = cls._find_long_holds_from_measures(measures)
        boosted_rest_holds = 0
        for hb, tb in long_holds:
            if not _is_rest_hold(hb, tb):
                continue
            dur = tb - hb
            ticks = 6 if dur >= 3.5 else 4
            tick_map[round(hb, 4)] = ticks
            tick_map[round(tb + 0.0625, 4)] = base_tick
            boosted_rest_holds += 1

        sorted_ticks = sorted(tick_map.items(), key=lambda x: x[0])
        compact_ticks: List[Tuple[float, int]] = []
        for b, t_val in sorted_ticks:
            if not compact_ticks or compact_ticks[-1][1] != t_val:
                compact_ticks.append((b, t_val))
        return compact_ticks, base_tick, boosted_rest_holds

    @classmethod
    def _find_long_holds_from_measures(cls, measures: Optional[List[List[str]]]) -> List[Tuple[float, float]]:
        """Scan genuine single long holds (>= 2.5 beats) without merging short walking-hold chains."""
        if not measures:
            return []
        open_holds: Dict[int, float] = {}
        spans: List[Tuple[float, float]] = []
        for m_idx, rows in enumerate(measures):
            n_rows = max(1, len(rows))
            for r_idx, row in enumerate(rows):
                beat = m_idx * 4.0 + (4.0 * r_idx / n_rows)
                toks = cls._tokenize_row(row)
                for ln, tok in enumerate(toks):
                    nt = tok[1] if (tok.startswith("{") and len(tok) >= 4) else tok
                    if nt == "2" and ln not in open_holds:
                        open_holds[ln] = beat
                    elif nt == "3" and ln in open_holds:
                        hb = open_holds.pop(ln)
                        if beat - hb >= 2.5 - 1e-4:
                            spans.append((hb, beat))
        if not spans:
            return []
        spans.sort()
        # Only merge truly simultaneous overlapping long holds (e.g. Double Hold), never sequential walk holds
        merged: List[Tuple[float, float]] = [spans[0]]
        for s, e in spans[1:]:
            ps, pe = merged[-1]
            if s < pe - 0.25:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _tokenize_row(row: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(row)
        while i < n:
            if row[i] == "{":
                j = row.find("}", i)
                if j == -1:
                    tokens.append(row[i:])
                    break
                tokens.append(row[i:j + 1])
                i = j + 1
            else:
                tokens.append(row[i])
                i += 1
        return tokens

    @staticmethod
    def _apply_attr_to_token(tok: str, attr_hex: str, chart_mode: str) -> str:
        """Gắn thuộc tính hiển thị PumpSanity (1=Appear, 2=Vanish, 8=Fake, a=Fake+Vanish) vào token nốt."""
        if tok == "0":
            return tok
        mode = str(chart_mode or "single").lower().strip()
        if tok.startswith("{") and tok.endswith("}") and len(tok) == 5:
            # Token PumpSanity {X}{Y}{Z}
            return f"{{{tok[1]}{tok[2]}{attr_hex}}}"
        if tok in ("1", "2", "3") and mode != "coop_x2":
            # Single chuẩn PumpSanity: {102} Vanish, {101} Appear, {108} Fake
            return f"{{{tok}0{attr_hex}}}"
        return tok

    @classmethod
    def _find_cadence_jump_pulse_beats(
        cls,
        measures: Optional[List[List[str]]],
        directives: Optional[List[Any]],
        drop_measures: List[int],
        total_measures: int,
        measure_plans: Optional[Dict[int, Any]] = None,
        measure_roles: Optional[List[str]] = None,
        chart_mode: str = "single",
    ) -> List[Tuple[float, str]]:
        """
        Quét các mốc beat cần hiệu ứng 'giật giật nhẹ theo note nhạc' (Micro-Bounce):
        - Nhận diện MỌI cú Jump 2 chân (đỏ, xanh, chéo, 2 bên, góc+giữa) ở Verse/Pre-Chorus/CADENCE_JUMP,
          chỉ bỏ qua 1-foot Bracket bên trong đoạn CLIMAX/Drop.
        - Phân cấp cường độ theo nhạc tính ("JUMP_STRONG" vs "JUMP_LIGHT" vs "TAP") để tránh kiểu giật đều
          máy móc 'bùm-bùm' giống hệt nhau!
        """
        if not measures:
            return []

        mode = str(chart_mode or "single").lower().strip()
        bracket_pairs = {(0, 2), (1, 2), (2, 3), (2, 4)}

        cadence_measures: set = set()
        climax_measures: set = set()
        if measure_roles:
            for mm, r_lbl in enumerate(measure_roles):
                if str(r_lbl or "").upper().strip() == "CLIMAX":
                    climax_measures.add(mm)
        if directives:
            for d in directives:
                rm = str(getattr(d, "rhythm_mode", "") or "").upper().strip()
                st = str(getattr(d, "choreography_style", "") or "").upper().strip()
                ds = str(getattr(d, "drop_skill", "") or "").upper().strip()
                s_m = int(getattr(d, "start_measure", 0))
                e_m = int(getattr(d, "end_measure", s_m))
                if rm == "CADENCE_JUMP" or st == "CADENCE_JUMP" or ds == "CADENCE_JUMP":
                    for mm in range(s_m, min(total_measures, e_m + 1)):
                        cadence_measures.add(mm)
                if rm == "STREAM_16TH" or st == "CRUX_PEAK" or ds == "BRACKET_RUN":
                    for mm in range(s_m, min(total_measures, e_m + 1)):
                        climax_measures.add(mm)
                for jm in (getattr(d, "accent_jumps", None) or []):
                    try:
                        cadence_measures.add(int(jm))
                    except (TypeError, ValueError):
                        pass
        if measure_plans:
            for mm, pl in measure_plans.items():
                st = str(getattr(pl, "choreography_style", "") or "").upper().strip()
                pl_role = str(getattr(pl, "role", "") or "").upper().strip()
                slots = getattr(pl, "slots", None) or []
                if st == "CADENCE_JUMP" or any(g == "cadence_jump" for g, _ in slots):
                    cadence_measures.add(int(mm))
                if pl_role == "CLIMAX" or any(g == "bracket" for g, _ in slots):
                    climax_measures.add(int(mm))

        # Vùng an toàn tránh đụng Drop Snap / Visual Freeze
        drop_guard_ranges = [(float(dm * 4.0) - 1.5, float(dm * 4.0) + 1.5) for dm in drop_measures]
        drop_measure_set = set(drop_measures)

        def _in_drop_guard(b: float) -> bool:
            return any(lo <= b <= hi for lo, hi in drop_guard_ranges)

        raw_pulses: List[Tuple[float, str]] = []
        for m_idx, rows in enumerate(measures):
            if m_idx < 2 or m_idx >= total_measures - 2:
                continue
            if m_idx in drop_measure_set:
                continue
            is_cadence_m = m_idx in cadence_measures
            is_climax_m = (m_idx in climax_measures) and not is_cadence_m
            n_rows = max(1, len(rows))
            m_jumps: List[float] = []
            for r_idx, row in enumerate(rows):
                beat = round(m_idx * 4.0 + (4.0 * r_idx / n_rows), 4)
                if beat < 1.0 or _in_drop_guard(beat):
                    continue
                toks = cls._tokenize_row(row)
                active_lns = []
                for ln, tok in enumerate(toks):
                    nt = tok[1] if (tok.startswith("{") and len(tok) >= 4) else tok
                    if nt in ("1", "2"):
                        active_lns.append(ln)
                if not active_lns:
                    continue
                is_jump_hit = (len(active_lns) >= 2)
                is_bracket_pair = (
                    mode != "coop_x2"
                    and len(active_lns) == 2
                    and (min(active_lns), max(active_lns)) in bracket_pairs
                )
                # Chỉ bỏ qua bracket 1 chân trong đoạn CLIMAX/Drop; còn ở Verse/CADENCE_JUMP thì chỉ nảy đúng nốt JUMP (KHÔNG nảy TAP đơn gây rối mắt!)
                if is_jump_hit and not (is_bracket_pair and is_climax_m):
                    m_jumps.append(beat)

            # Phân biệt "tá - BÙM!" trên cặp Jump syncopated (Jump trước nảy nhẹ, Jump chốt nảy rõ)
            for j_i, jb in enumerate(m_jumps):
                beat_in_bar = jb - m_idx * 4.0
                is_strong = (
                    (j_i == len(m_jumps) - 1 and is_cadence_m)
                    or abs(beat_in_bar) < 0.05
                    or abs(beat_in_bar - 2.0) < 0.05
                    or abs(beat_in_bar - 3.5) < 0.05
                )
                raw_pulses.append((jb, "JUMP_STRONG" if is_strong else "JUMP_LIGHT"))

        # Lọc khoảng cách thoáng & có hơi thở (tránh giật dồn cục 'bùm-bùm' liên miên):
        # - Cặp Syncopated 'JUMP_LIGHT -> JUMP_STRONG' trong cùng khuôn CADENCE_JUMP: cách >= 0.50b ("tá - BÙM!")
        # - Các cú Jump độc lập khác: cách tối thiểu >= 2.50 beats để màn hình scroll mượt 1.00x giữa các điểm nhấn!
        prio = {"JUMP_STRONG": 0, "JUMP_LIGHT": 1}
        raw_pulses.sort(key=lambda x: (x[0], prio.get(x[1], 2)))
        filtered: List[Tuple[float, str]] = []
        for b, kind in raw_pulses:
            if not filtered:
                filtered.append((b, kind))
                continue
            prev_b, prev_k = filtered[-1]
            same_cadence_bar = (int(b // 4.0) == int(prev_b // 4.0)) and (int(b // 4.0) in cadence_measures)
            if same_cadence_bar and prev_k == "JUMP_LIGHT" and kind == "JUMP_STRONG":
                min_gap = 0.50
            else:
                min_gap = 2.50
            if b - prev_b < min_gap:
                if prio.get(kind, 2) < prio.get(prev_k, 2) and (b - prev_b) <= 1.0:
                    filtered[-1] = (b, kind)
                continue
            filtered.append((b, kind))

        # Giữ tối đa ~24 điểm nhấn Jump đẹp nhất toàn bài (đều theo tiến trình bài, tránh giật nhàm chán!)
        max_pulses = max(12, min(26, total_measures // 4))
        if len(filtered) > max_pulses:
            # Ưu tiên giữ các cú trong cadence_measures và các cú chia đều dọc bài
            step = len(filtered) / float(max_pulses)
            sampled: List[Tuple[float, str]] = []
            for k in range(max_pulses):
                idx = min(len(filtered) - 1, int(round(k * step)))
                if not sampled or filtered[idx][0] > sampled[-1][0]:
                    sampled.append(filtered[idx])
            filtered = sampled

        return filtered

    @classmethod
    def _apply_dynamic_speed_shifts(
        cls,
        speed_map: Dict[float, Tuple[float, float, int]],
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        measure_roles: Optional[List[str]],
        drop_measures: List[int],
        slow_sections: List[Tuple[int, int, float, str]],
        target_meter: int,
        max_song_beat: float,
        measures: Optional[List[List[str]]] = None,
        drives_dict: Optional[Dict[int, float]] = None,
        rms_dict: Optional[Dict[int, float]] = None,
    ) -> Tuple[int, float, float]:
        """
        Kiểu 1 (Speed Shift — Đổi tốc độ điểm nhấn 1 đoạn nhạc nhẹ duy nhất chuẩn Boss S20–S23):
        - Toàn bộ bài giữ nguyên tốc độ gốc 1.00x (ví dụ 190 BPM) — KHÔNG bật lên xuống liên tục lúc 40 lúc 190!
        - Chỉ chọn DUY NHẤT 1 đoạn nhạc nhẹ/lắng rõ nhất giữa bài (4–6 khuôn Breakdown/Cooldown êm, thưa nốt)
          để hạ tốc độ đọc theo đúng cấp độ (S22–S23 ~45–55 BPM; S20–S21 ~65–80 BPM; <=S19 ~90–100 BPM),
          nốt vẫn khớp 100% đúng tiếng nhạc (0ms lệch), hết đúng đoạn nhẹ đó bật dứt khoát về 1.00x tới hết bài!
        Trả về (số điểm chuyển tốc, min_eff_bpm, max_eff_bpm).
        """
        bar_presses: List[int] = [0] * total_measures
        if measures:
            for m_i in range(min(total_measures, len(measures))):
                cnt_p = 0
                for row in measures[m_i]:
                    toks = cls._tokenize_row(row)
                    if any((t[1] if (t.startswith("{") and len(t) >= 4) else t) in ("1", "2") for t in toks):
                        cnt_p += 1
                bar_presses[m_i] = cnt_p
        else:
            for m_i in range(total_measures):
                r_m = measure_roles[m_i] if (measure_roles and m_i < len(measure_roles)) else "RAMP"
                bar_presses[m_i] = 2 if r_m == "REST" else (5 if r_m in ("WARMUP", "BREAKDOWN", "COOLDOWN", "ENDING") else 12)

        roles = list(measure_roles or [])
        drives_map = drives_dict or {}
        rms_map = rms_dict or {}
        drop_set = set(drop_measures)

        # Khởi tạo toàn bài phẳng 1.00x (chỉ chèn DUY NHẤT 1 vùng slow-read đúng đoạn nhạc nhẹ nhất giữa bài!)
        speed_map.clear()
        speed_map[0.0] = (1.00, 0.0, 0)

        # Tìm các ứng viên đoạn nhạc nhẹ/lắng thực sự ở khoảng 22%..82% bài (KHÔNG đè lên Drop hay luồng sấy >= 9 nốt!)
        lo_m = max(6, int(total_measures * 0.22))
        hi_m = min(total_measures - 4, int(total_measures * 0.84))
        calm_flags = [False] * total_measures
        slow_bar_set: Set[int] = set()
        for s_m, e_m, _, _ in slow_sections:
            for mm in range(max(0, s_m), min(total_measures, e_m + 1)):
                slow_bar_set.add(mm)

        for m_i in range(lo_m, max(lo_m, hi_m)):
            role_m = roles[m_i] if m_i < len(roles) else "RAMP"
            p_cnt = bar_presses[m_i]
            if role_m in ("CLIMAX", "PRE_DROP") or m_i in drop_set or p_cnt >= 9:
                continue
            if role_m in ("BREAKDOWN", "COOLDOWN", "REST") or m_i in slow_bar_set or (drives_map.get(m_i, 0.6) < 0.50 and rms_map.get(m_i, 0.6) < 0.48):
                calm_flags[m_i] = True

        # Gom thành các khoảng liên tiếp (runs) và chấm điểm chọn DUY NHẤT 1 khoảng nhẹ rõ & đắt giá nhất!
        cand_spans: List[Tuple[float, int, int]] = []  # (score, start_m, end_m_inclusive)
        m_i = lo_m
        while m_i < hi_m:
            if not calm_flags[m_i]:
                m_i += 1
                continue
            st_m = m_i
            while m_i < hi_m and calm_flags[m_i]:
                m_i += 1
            ed_m = m_i - 1
            span_len = ed_m - st_m + 1
            if span_len < 2:
                continue
            # Cắt gọn vùng slow trong khoảng 4–6 khuôn (hoặc giữ 2–3 khuôn nếu đoạn lắng ngắn) để tạo điểm nhấn sắc gọn!
            if span_len > 6:
                # Lấy cửa sổ 4–6 khuôn êm nhất (RMS + drive thấp nhất) bên trong khoảng nghỉ này
                best_sub = (999.0, st_m, st_m + 5)
                win_len = 6 if span_len >= 8 else 4
                for sub_s in range(st_m, ed_m - win_len + 2):
                    sub_e = sub_s + win_len - 1
                    avg_e = sum(0.55 * rms_map.get(k, 0.5) + 0.45 * drives_map.get(k, 0.5) for k in range(sub_s, sub_e + 1)) / win_len
                    # Ưu tiên dính sát trước Drop tiếp theo
                    near_drop = -0.08 if any(0 <= (dm - sub_e) <= 3 for dm in drop_measures) else 0.0
                    if avg_e + near_drop < best_sub[0]:
                        best_sub = (avg_e + near_drop, sub_s, sub_e)
                st_m, ed_m = best_sub[1], best_sub[2]
                span_len = ed_m - st_m + 1

            avg_energy = sum(0.55 * rms_map.get(k, 0.5) + 0.45 * drives_map.get(k, 0.5) for k in range(st_m, ed_m + 1)) / span_len
            has_bd = any((roles[k] if k < len(roles) else "") == "BREAKDOWN" for k in range(st_m, ed_m + 1))
            near_drop_bonus = 0.25 if any(0 <= (dm - ed_m) <= 4 for dm in drop_measures) else 0.0
            # Điểm càng cao càng ưu tiên: nhạc càng êm + có vai trò Breakdown + độ dài đẹp 4-6 khuôn + nằm trước Drop!
            sc = (1.0 - avg_energy) + (0.20 if has_bd else 0.0) + near_drop_bonus + min(0.20, 0.04 * span_len)
            cand_spans.append((sc, st_m, ed_m))

        # Fallback nếu bài gần như không có Breakdown giữa bài: chọn 2–4 khuôn yên nhất trước Drop cuối (nếu thưa <= 8 nốt)
        if not cand_spans and drop_measures:
            for dm in reversed(drop_measures):
                if dm >= 8:
                    st_f = max(4, dm - 4)
                    ed_f = dm - 1
                    if all(bar_presses[k] <= 8 for k in range(st_f, ed_f + 1)):
                        cand_spans.append((0.5, st_f, ed_f))
                        break

        ref_bpm = max(80.0, float(timing_map.get_bpm_at_beat(0.0)))
        if not cand_spans:
            return 0, ref_bpm, ref_bpm

        cand_spans.sort(key=lambda x: x[0], reverse=True)
        _, sel_s, sel_e = cand_spans[0]

        b_start = float(sel_s * 4.0)
        b_end = float((sel_e + 1) * 4.0)
        if b_end >= max_song_beat:
            b_end = max(b_start + 4.0, float((total_measures - 1) * 4.0))

        loc_bpm = max(70.0, float(timing_map.get_bpm_at_beat(b_start)))
        # Tốc độ slow chuẩn tương ứng đúng độ khó (tạo thử thách đọc chậm kiểu 40–90 BPM trên bài 180–200 BPM!):
        # - S22–S23: ~45–50 BPM (0.25x trên 190–200 BPM)
        # - S20–S21: ~65–75 BPM (0.35x trên 190–200 BPM)
        # - <= S19 : ~85–100 BPM (0.50x trên 190–200 BPM)
        m_lvl = int(target_meter)
        if m_lvl >= 22:
            target_eff_bpm = 48.0
            base_ratio = 0.25 if loc_bpm >= 165.0 else 0.35
        elif m_lvl >= 20:
            target_eff_bpm = 72.0
            base_ratio = 0.38 if loc_bpm >= 165.0 else 0.50
        else:
            target_eff_bpm = 92.0
            base_ratio = 0.50

        min_r = max(0.22, round(42.0 / loc_bpm, 2))
        slow_r = round(max(min_r, min(0.55, max(base_ratio, target_eff_bpm / loc_bpm))), 2)
        if m_lvl >= 22 and loc_bpm >= 175.0:
            slow_r = round(max(0.22, min(0.28, 48.0 / loc_bpm)), 2)

        # Chỉ ĐÚNG 1 đoạn slow duy nhất: vào gọn (delay=0.25b) -> hết đoạn bật dứt khoát 1.00x ngay Beat 0 tới hết bài!
        speed_map[round(b_start, 4)] = (slow_r, 0.25, 0)
        if b_end < max_song_beat:
            speed_map[round(b_end, 4)] = (1.00, 0.0, 0)
            shifts_applied = 2
        else:
            shifts_applied = 1

        eff_lo = loc_bpm * slow_r
        eff_hi = max(ref_bpm, loc_bpm)
        return shifts_applied, eff_lo, eff_hi

    @classmethod
    def plan_andamiro_gimmicks(
        cls,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        measure_drives: Any,
        measure_rms: Optional[Any] = None,
        directives: Optional[List[Any]] = None,
        measure_roles: Optional[List[str]] = None,
        measures: Optional[List[List[str]]] = None,
        gimmick_level: str = "STANDARD",
        chart_mode: str = "single",
        measure_plans: Optional[Dict[int, Any]] = None,
        target_meter: int = 16,
        ddc_tick_grid: Optional[Any] = None,
        enable_speed_shift: bool = False,
        v3_impact_probs: Optional[Any] = None,
        v3_tri3_probs: Optional[Any] = None,
        stem_grid: Optional[Any] = None,
    ) -> VisualScrollGimmickResult:
        """
        Lập kế hoạch Gimmick toàn diện chuẩn Andamiro / PumpSanity 0.95.2:
        - "OFF": Tắt gimmick (nếu bật thêm `enable_speed_shift=True` thì chỉ tạo hiệu ứng Đổi Tốc Độ #SPEEDS thuần).
        - "BEAT_PULSE": Giật nhịp #SCROLLS bám sát lực Kick/Sub-bass thật của file nhạc (0 Vanish/Appear/Fake/Freeze).
        - "LIGHT" / "STANDARD" / "HEAVY": Các cấp gimmick Andamiro truyền thống.
        - `enable_speed_shift=True` (Kiểu 1 — tùy chọn riêng): tạo đường biến tốc thị giác kiểu 40–190 BPM trên #SPEEDS (0ms lệch nhạc).
        """
        result = VisualScrollGimmickResult()
        lv = cls.normalize_level(gimmick_level, enable_flag=(str(gimmick_level).upper() != "OFF"))

        # Reset về trạng thái sạch, tuyệt đối KHÔNG chạm STOPS để 0% lệch sync âm thanh
        timing_map.raw_tags["STOPS"] = ""
        timing_map.raw_tags["FAKES"] = ""
        timing_map.raw_tags["ATTACKS"] = ""

        if (lv == "OFF" and not enable_speed_shift) or total_measures < 4:
            timing_map.raw_tags["SCROLLS"] = "0.000000=1.000000"
            timing_map.raw_tags["SPEEDS"] = "0.000000=1.000000=0.000000=0"
            compact_ticks, _, _ = cls._build_balanced_tickcounts(
                measures=measures,
                measure_roles=measure_roles,
                slow_sections=None,
                target_meter=target_meter,
            )
            result.tickcounts_entries = compact_ticks
            timing_map.raw_tags["TICKCOUNTS"] = ",\n     ".join(
                f"{b:.6f}={t_val}" for b, t_val in compact_ticks
            )
            return result

        drives_dict = _normalize_measure_data(measure_drives)
        rms_dict = _normalize_measure_data(measure_rms)
        max_song_beat = float(total_measures * 4.0)

        scroll_map: Dict[float, float] = {0.0: 1.00}
        speed_map: Dict[float, Tuple[float, float, int]] = {0.0: (1.00, 0.0, 0)}
        tick_map: Dict[float, int] = {0.0: (1 if int(target_meter or 16) >= 18 else 2)}

        drop_measures = cls.identify_drop_measures(
            total_measures, drives_dict, directives, measure_roles=measure_roles
        )
        slow_sections_all = cls.identify_slow_sections(
            total_measures, drives_dict, rms_dict, directives, measure_roles=measure_roles
        )

        # Chế độ Đổi Tốc Độ thuần (Gimmick=OFF nhưng người dùng tích riêng Speed Shift!)
        if lv == "OFF" and enable_speed_shift:
            n_sh, lo_bpm, hi_bpm = cls._apply_dynamic_speed_shifts(
                speed_map=speed_map,
                timing_map=timing_map,
                total_measures=total_measures,
                measure_roles=measure_roles,
                drop_measures=drop_measures,
                slow_sections=slow_sections_all,
                target_meter=target_meter,
                max_song_beat=max_song_beat,
                measures=measures,
                drives_dict=drives_dict,
                rms_dict=rms_dict,
            )
            result.summary_messages.append(
                f"[SPEED SHIFT] Dynamic speed shifts synced to music {lo_bpm:.0f}-{hi_bpm:.0f} BPM ({n_sh} #SPEEDS entries, 0ms drift, 1.00x on 1/16 streams)."
            )
            result.scrolls_entries = [(0.0, 1.0)]
            timing_map.raw_tags["SCROLLS"] = "0.000000=1.000000"
            sorted_speeds = sorted(speed_map.items(), key=lambda x: x[0])
            result.speeds_entries = [(b, sp, dl, u) for b, (sp, dl, u) in sorted_speeds]
            timing_map.raw_tags["SPEEDS"] = ",\n     ".join(
                f"{b:.6f}={sp:.6f}={dl:.6f}={u}" for b, (sp, dl, u) in sorted_speeds
            )
            compact_ticks, _, _ = cls._build_balanced_tickcounts(
                measures=measures,
                measure_roles=measure_roles,
                slow_sections=slow_sections_all,
                target_meter=target_meter,
            )
            result.tickcounts_entries = compact_ticks
            timing_map.raw_tags["TICKCOUNTS"] = ",\n     ".join(
                f"{b:.6f}={t_val}" for b, t_val in compact_ticks
            )
            return result

        # ==================================================================
        # CHẾ ĐỘ CHUYÊN BIỆT: BEAT_PULSE (GIẬT NHẠC ĐÙNG ĐÙNG THEO TIẾNG BASS/KICK!)
        # 0% Slow, 0% Freeze, 0% Vanish/Appear/Fake/Attack, 0ms lệch nhạc, đọc cực rõ cả ở S23!
        # ==================================================================
        if lv == "BEAT_PULSE":
            # 1. Collect note ticks, 2-panel chords/double-holds, and 3-panel drop slams from chart measures
            note_ticks: set = set()
            chord_ticks: set = set()
            triple_ticks: set = set()
            if measures:
                for m_i, rows in enumerate(measures):
                    nr = max(1, len(rows))
                    for r_i, row in enumerate(rows):
                        toks = cls._tokenize_row(row)
                        n_act = sum(
                            1 for t in toks
                            if (t[1] if (t.startswith("{") and len(t) >= 4) else t) in ("1", "2")
                        )
                        if n_act >= 1:
                            tk = int(round((m_i * 4.0 + (4.0 * r_i / nr)) * 4.0))
                            note_ticks.add(tk)
                            if n_act >= 3:
                                triple_ticks.add(tk)
                            elif n_act == 2:
                                chord_ticks.add(tk)

            # 2. Fuse acoustic bass/kick grid + Endgame 112D impact/triple3 probs + Deep Stem bass/drum stems
            has_grid = ddc_tick_grid is not None and hasattr(ddc_tick_grid, "shape") and len(ddc_tick_grid) > 0
            has_imp = v3_impact_probs is not None and len(v3_impact_probs) > 0
            has_tri3 = v3_tri3_probs is not None and len(v3_tri3_probs) > 0
            has_stem = stem_grid is not None and hasattr(stem_grid, "shape") and len(stem_grid) > 0

            def _tick_punch(tk_idx: int, m_i: int) -> Tuple[float, float, float, float]:
                if has_grid and 0 <= tk_idx < len(ddc_tick_grid):
                    on_v = float(ddc_tick_grid[tk_idx, 0])
                    bs_v = float(ddc_tick_grid[tk_idx, 1])
                    hi_v = float(ddc_tick_grid[tk_idx, 2])
                    p_val = 0.62 * bs_v + 0.28 * on_v + 0.10 * hi_v
                else:
                    d_m = drives_dict.get(m_i, 0.5)
                    r_m = rms_dict.get(m_i, 0.5)
                    in_b = tk_idx % 16
                    q_w = 1.0 if in_b == 0 else (0.90 if in_b % 4 == 0 else 0.72)
                    p_val = (0.55 * d_m + 0.45 * r_m) * q_w
                    bs_v = p_val

                imp_v = float(v3_impact_probs[tk_idx]) if (has_imp and 0 <= tk_idx < len(v3_impact_probs)) else 0.0
                tri_v = float(v3_tri3_probs[tk_idx]) if (has_tri3 and 0 <= tk_idx < len(v3_tri3_probs)) else 0.0
                if has_stem and 0 <= tk_idx < len(stem_grid):
                    st_drum = float(stem_grid[tk_idx, 0])
                    st_bass = float(stem_grid[tk_idx, 1])
                    bs_v = max(bs_v, st_bass)
                    p_val = max(p_val, 0.62 * st_bass + 0.38 * st_drum)
                if imp_v > 0.0 or tri_v > 0.0:
                    p_val = max(p_val, 0.52 * p_val + 0.48 * imp_v + 0.35 * tri_v)
                return min(1.25, p_val), bs_v, imp_v, tri_v

            # Dynamic percentiles calibrated to actual track bass/impact amplitude
            sample_punches: List[float] = []
            for m_i in range(2, max(3, total_measures - 2)):
                for in_b in (0, 4, 8, 12):
                    pv, _, _, _ = _tick_punch(m_i * 16 + in_b, m_i)
                    if pv > 0.05:
                        sample_punches.append(pv)
            sample_punches.sort()

            def _pct(vals: List[float], q: float, fallback: float) -> float:
                if not vals:
                    return fallback
                idx_q = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * q))))
                return vals[idx_q]

            p45 = max(0.24, _pct(sample_punches, 0.45, 0.34))
            p64 = max(0.36, _pct(sample_punches, 0.66, 0.50))
            p78 = max(0.46, _pct(sample_punches, 0.80, 0.60))
            p85 = max(0.56, _pct(sample_punches, 0.90, 0.72))
            p93 = max(0.64, _pct(sample_punches, 0.94, 0.80))

            drop_set = set(drop_measures)
            pre_drop_set = {dm - 1 for dm in drop_measures if dm >= 3}

            tier1_cnt = 0
            tier2_cnt = 0
            tier3_cnt = 0
            last_thump_beat = -99.0

            def _apply_thump(b_hit: float, tier: int, bpm_sc: float, tight: bool = False) -> None:
                nonlocal tier1_cnt, tier2_cnt, tier3_cnt, last_thump_beat
                if b_hit < 0.25 or b_hit + 0.25 >= max_song_beat:
                    return
                # Keep max(#SCROLLS) == 1.000 and max(#SPEEDS) == 1.000 so PumpSanity Auto Velocity (AV)
                # never shrinks the chart spacing: pull in right before impact, then snap cleanly to 1.000!
                b_pre = round(max(0.0625, b_hit - (0.09375 if tight else 0.125)), 4)
                b0 = round(b_hit, 4)
                b_end = round(b_hit + (0.125 if tight else 0.1875), 4)
                if tier >= 3:
                    scroll_map[b_pre] = round(max(0.64, 1.0 - 0.34 * bpm_sc), 3)
                    scroll_map[b0] = 1.00
                    speed_map[b_pre] = (round(max(0.76, 1.0 - 0.22 * bpm_sc), 3), 0.0, 0)
                    speed_map[b0] = (1.00, 0.12 if tight else 0.16, 0)
                    tier3_cnt += 1
                elif tier == 2:
                    scroll_map[b_pre] = round(max(0.76, 1.0 - 0.22 * bpm_sc), 3)
                    scroll_map[b0] = 1.00
                    speed_map[b_pre] = (round(max(0.84, 1.0 - 0.14 * bpm_sc), 3), 0.0, 0)
                    speed_map[b0] = (1.00, 0.10 if tight else 0.14, 0)
                    tier2_cnt += 1
                else:
                    scroll_map[b_pre] = round(max(0.86, 1.0 - 0.13 * bpm_sc), 3)
                    scroll_map[b0] = 1.00
                    tier1_cnt += 1
                scroll_map.setdefault(b_end, 1.00)
                last_thump_beat = b_hit

            for m_i in range(2, total_measures - 2):
                role_m = (measure_roles[m_i] if (measure_roles and m_i < len(measure_roles)) else "RAMP")
                drv_m = drives_dict.get(m_i, 0.5)
                if role_m in ("REST", "ENDING"):
                    continue

                m_t0 = m_i * 16
                m_triples = [tk for tk in range(m_t0, m_t0 + 16) if tk in triple_ticks]
                m_peak_p = max(_tick_punch(m_t0 + o, m_i)[0] for o in (0, 2, 4, 6, 8, 10, 12, 14))

                # Allow booming bass/slam hits inside BREAKDOWN measures instead of skipping the whole bar
                if role_m == "BREAKDOWN" and drv_m < 0.45 and not m_triples and m_peak_p < p78:
                    continue

                local_bpm = float(timing_map.get_bpm_at_beat(m_i * 4.0))
                bpm_sc = 0.88 if local_bpm >= 200.0 else (0.94 if local_bpm >= 175.0 else 1.02)
                if int(target_meter) >= 21:
                    bpm_sc *= 0.94
                min_gap_regular = 0.72 if local_bpm >= 205.0 else 0.48
                min_gap_heavy = 0.44

                # A. Pre-Drop buildup pulses (also guarantee any Triple3 slams inside Pre-Drop fire at Tier 3)
                if m_i in pre_drop_set or role_m == "PRE_DROP":
                    for b_off, t_lvl in ((0.0, 1), (1.0, 2), (2.0, 2), (3.0, 3)):
                        b_cand = m_i * 4.0 + b_off
                        tk_c = int(round(b_cand * 4.0))
                        eff_lvl = 3 if (tk_c in triple_ticks) else t_lvl
                        if b_cand - last_thump_beat >= min_gap_heavy:
                            _apply_thump(b_cand, eff_lvl, bpm_sc, tight=(local_bpm >= 195.0))
                    b_ant = round(m_i * 4.0 + 3.75, 4)
                    if b_ant < max_song_beat:
                        scroll_map[b_ant] = round(max(0.74, 1.0 - 0.24 * bpm_sc), 3)
                    continue

                is_drop_bar = (role_m == "CLIMAX") or (m_i in drop_set)
                # Scan 1/8 beats across ALL energetic or boom-containing measures so offbeat slams are never missed
                base_offsets = (0, 2, 4, 6, 8, 10, 12, 14) if (is_drop_bar or m_triples or m_peak_p >= p78) else (0, 4, 8, 12)
                scan_offsets = sorted(set(base_offsets) | {tk - m_t0 for tk in m_triples})

                for in_b in scan_offsets:
                    tk_idx = m_t0 + in_b
                    b_cand = tk_idx * 0.25
                    dt_prev = b_cand - last_thump_beat
                    is_triple = tk_idx in triple_ticks
                    is_chord = tk_idx in chord_ticks
                    is_quarter = (in_b % 4 == 0)

                    punch, bass_v, imp_v, tri_v = _tick_punch(tk_idx, m_i)
                    prev_p = _tick_punch(tk_idx - 2, m_i)[0] if tk_idx >= 2 else 0.0
                    is_local_spike = (punch >= prev_p + 0.06)
                    is_heavy_boom = (
                        is_triple
                        or (m_i in drop_set and in_b == 0)
                        or (tri_v >= 0.28 and punch >= p78)
                        or (punch >= p93 and is_local_spike)
                        or (bass_v >= 0.88 and imp_v >= 0.76 and is_local_spike)
                    )
                    is_mid_kick = (
                        (punch >= p85)
                        or (is_chord and punch >= p64)
                        or (imp_v >= 0.70 and punch >= p64)
                    )
                    req_gap = min_gap_heavy if is_heavy_boom else min_gap_regular
                    if dt_prev < req_gap:
                        continue

                    has_note_near = (tk_idx in note_ticks) or ((tk_idx - 1) in note_ticks) or ((tk_idx + 1) in note_ticks)
                    if not is_quarter and (tk_idx not in note_ticks) and not is_heavy_boom:
                        continue
                    if not has_note_near and not (m_i in drop_set and in_b == 0) and not is_heavy_boom:
                        continue

                    tight_rec = (dt_prev < 0.75) or (local_bpm >= 200.0)
                    if is_triple or (m_i in drop_set and in_b == 0):
                        _apply_thump(b_cand, 3, bpm_sc, tight=tight_rec)
                    elif is_heavy_boom:
                        _apply_thump(b_cand, 3, bpm_sc * (1.0 if is_drop_bar else 0.92), tight=tight_rec)
                    elif is_drop_bar:
                        if is_quarter and (punch >= p64 or is_mid_kick):
                            _apply_thump(b_cand, 2, bpm_sc, tight=tight_rec)
                        elif is_chord and (punch >= p64 or imp_v >= 0.62):
                            _apply_thump(b_cand, 2, bpm_sc * 0.92, tight=tight_rec)
                        elif (not is_quarter) and punch >= p85 and bass_v >= 0.72 and is_local_spike:
                            _apply_thump(b_cand, 2, bpm_sc * 0.88, tight=True)
                        elif is_quarter and in_b in (0, 8) and punch >= p45:
                            _apply_thump(b_cand, 1, bpm_sc, tight=tight_rec)
                    else:
                        if is_mid_kick and (is_chord or drv_m >= 0.45):
                            _apply_thump(b_cand, 2, bpm_sc * 0.88, tight=tight_rec)
                        elif drv_m >= 0.45 and punch >= p64 and is_quarter:
                            _apply_thump(b_cand, 1, bpm_sc, tight=tight_rec)

            # Chỉ tăng #TICKCOUNTS (12-16) cho Long Hold ở đoạn nghỉ/Breakdown; hold thường giữ 1-2 tick/beat để không hồi máu quá nhiều
            compact_ticks, base_t, boosted_rest = cls._build_balanced_tickcounts(
                measures=measures,
                measure_roles=measure_roles,
                slow_sections=slow_sections_all,
                target_meter=target_meter,
            )
            if boosted_rest > 0:
                result.summary_messages.append(
                    f"[TICKCOUNTS] Normal holds={base_t} tick/beat (balanced HP); boosted {boosted_rest} rest/breakdown long holds (4-6)."
                )

            if enable_speed_shift:
                n_sh, lo_bpm, hi_bpm = cls._apply_dynamic_speed_shifts(
                    speed_map=speed_map,
                    timing_map=timing_map,
                    total_measures=total_measures,
                    measure_roles=measure_roles,
                    drop_measures=drop_measures,
                    slow_sections=slow_sections_all,
                    target_meter=target_meter,
                    max_song_beat=max_song_beat,
                    measures=measures,
                    drives_dict=drives_dict,
                    rms_dict=rms_dict,
                )
                result.summary_messages.append(
                    f"[SPEED SHIFT] Combined dynamic speed shifts {lo_bpm:.0f}-{hi_bpm:.0f} BPM ({n_sh} #SPEEDS entries) with Beat Bounce."
                )

            result.summary_messages.append(
                f"[BEAT PULSE] Bass/Kick-synced bounce: {tier3_cnt} heavy drops/sub-bass hits | "
                f"{tier2_cnt} main kicks | {tier1_cnt} light groove pulses (0% Slow, 0% Vanish/Fake, 0ms drift)."
            )

            # Chuẩn hóa & ghi sạch vào timing_map.raw_tags (lọc bỏ các mốc 1.00 trùng liên tiếp)
            sorted_scrolls_raw = sorted(scroll_map.items(), key=lambda x: x[0])
            compact_scrolls: List[Tuple[float, float]] = []
            for b, rv in sorted_scrolls_raw:
                if not compact_scrolls or abs(compact_scrolls[-1][1] - rv) > 1e-4:
                    compact_scrolls.append((b, rv))
            result.scrolls_entries = compact_scrolls
            timing_map.raw_tags["SCROLLS"] = ",\n     ".join(
                f"{b:.6f}={r:.6f}" for b, r in compact_scrolls
            )

            sorted_speeds_raw = sorted(speed_map.items(), key=lambda x: x[0])
            result.speeds_entries = [(b, sp, dl, u) for b, (sp, dl, u) in sorted_speeds_raw]
            timing_map.raw_tags["SPEEDS"] = ",\n     ".join(
                f"{b:.6f}={sp:.6f}={dl:.6f}={u}" for b, (sp, dl, u) in sorted_speeds_raw
            )

            result.tickcounts_entries = compact_ticks
            timing_map.raw_tags["TICKCOUNTS"] = ",\n     ".join(
                f"{b:.6f}={t_val}" for b, t_val in compact_ticks
            )
            return result

        # Chỉ dùng slow_sections để tìm vùng yên tĩnh đặt Vanish/Attacks (và đặt Speed Shift nếu người dùng tích chọn!)
        slow_sections = slow_sections_all

        # ------------------------------------------------------------------
        # 1. #SCROLLS & #SPEEDS: Hiệu ứng GIẬT GIẬT NHẸ THEO NOTE (Cadence Jump Micro-Bounce đa sắc thái!)
        # ------------------------------------------------------------------
        pulse_beats = cls._find_cadence_jump_pulse_beats(
            measures=measures,
            directives=directives,
            drop_measures=drop_measures,
            total_measures=total_measures,
            measure_plans=measure_plans,
            measure_roles=measure_roles,
            chart_mode=chart_mode,
        )
        jump_pulses = 0
        tap_pulses = 0
        last_speed_pulse_b = -99.0
        for p_idx, (b_hit, kind) in enumerate(pulse_beats):
            if b_hit + 0.35 >= max_song_beat:
                continue
            if kind == "JUMP_STRONG":
                b_pre = round(max(0.0625, b_hit - 0.125), 4)
                # Pull-in then snap cleanly to 1.000 (never >1.000 so PumpSanity AV 650 stays full width!)
                is_phrase_accent = (abs(b_hit % 16.0) < 0.06) or (p_idx % 2 == 0)
                scroll_map[b_pre] = 0.78 if is_phrase_accent else 0.84
                scroll_map[round(b_hit, 4)] = 1.00
                if b_hit - last_speed_pulse_b >= 6.0:
                    speed_map[b_pre] = (0.86 if is_phrase_accent else 0.90, 0.0, 0)
                    speed_map[round(b_hit, 4)] = (1.00, 0.18, 0)
                    last_speed_pulse_b = b_hit
                jump_pulses += 1
            elif kind == "JUMP_LIGHT":
                b_pre = round(max(0.0625, b_hit - 0.0625), 4)
                scroll_map[b_pre] = 0.88
                scroll_map[round(b_hit, 4)] = 1.00
                jump_pulses += 1
            else:
                b_pre = round(max(0.0625, b_hit - 0.0625), 4)
                scroll_map[b_pre] = 0.92
                scroll_map[round(b_hit, 4)] = 1.00
                tap_pulses += 1

        if jump_pulses > 0 or tap_pulses > 0:
            result.summary_messages.append(
                f"[CADENCE PULSE] Rhythmic micro-bounce: {jump_pulses} jump pulses (1.13x-1.26x) & {tap_pulses} lead pulses (no long slowdowns)."
            )

        # ------------------------------------------------------------------
        # 2. #SCROLLS & #SPEEDS: Co dãn ngắn 1 beat + Visual Freeze (0.000x) ngay sát cú Drop
        #    (Thích ứng theo cấp độ: S8-S12 KHÔNG dùng Visual Freeze gây giật mình người mới!)
        # ------------------------------------------------------------------
        mode = str(chart_mode or "single").lower().strip()
        is_beginner_chart = (mode != "coop_x2" and int(target_meter) <= 10)
        is_midlow_chart = (mode != "coop_x2" and 11 <= int(target_meter) <= 12)
        for idx_d, m_drop in enumerate(drop_measures):
            drop_beat = float(m_drop * 4.0)
            t1_beat = max(0.0, drop_beat - 1.0)
            t_after = drop_beat + 1.0

            if is_beginner_chart:
                scroll_map[t1_beat] = 0.82
                scroll_map[drop_beat] = 1.00
            elif is_midlow_chart:
                scroll_map[t1_beat] = 0.72
                scroll_map[drop_beat] = 1.00
            else:
                scroll_map[t1_beat] = 0.58
                # Visual Freeze (SCROLL=0.000) for 0.25 beat right before Drop, snapping cleanly back to 1.000
                # (keeps max #SCROLLS == 1.000 so PumpSanity AV 650 stays crisp and never squishes!)
                if lv in ("STANDARD", "HEAVY") and drop_beat >= 8.0 and (idx_d % 2 == 0):
                    freeze_b = round(drop_beat - 0.50, 4)
                    snap_b = round(drop_beat - 0.25, 4)
                    scroll_map[freeze_b] = 0.00
                    scroll_map[snap_b] = 1.00
                    result.summary_messages.append(
                        f"[FREEZE] M{m_drop:02d} (Beat {freeze_b:.2f}): Visual stop 0.00x -> snap 1.00x (AV-safe, 0ms drift)"
                    )
                scroll_map[drop_beat] = 1.00

            if t_after < max_song_beat:
                scroll_map[t_after] = 1.00

            # #SPEEDS Drop Snap gọn gàng (chỉ nhún 0.5 beat sát Drop -> bật 1.00x ngay vạch Drop)
            if drop_beat >= 4.0 and not is_beginner_chart:
                speed_map[round(drop_beat - 0.50, 4)] = (0.85, 0.25, 0)
                speed_map[drop_beat] = (1.00, 0.20, 0)

            result.summary_messages.append(
                f"[DROP SNAP] M{m_drop:02d} (Beat {drop_beat:.0f}): 1-beat pull-in -> crisp snap into Drop"
            )

        # ------------------------------------------------------------------
        # 3. #TICKCOUNTS: Hold thường giữ 1-2 tick/beat (tránh hồi máu quá nhiều),
        #    chỉ đẩy combo 12-16 ticks/beat cho Long Hold >= 2.0 beat ở đoạn nghỉ / Breakdown
        # ------------------------------------------------------------------
        compact_ticks, base_tick_val, boosted_holds = cls._build_balanced_tickcounts(
            measures=measures,
            measure_roles=measure_roles,
            slow_sections=slow_sections,
            target_meter=target_meter,
        )
        if boosted_holds > 0:
            result.summary_messages.append(
                f"[TICKCOUNTS] Normal holds={base_tick_val} tick/beat (balanced HP); boosted {boosted_holds} rest/breakdown long holds (4-6)."
            )

        # ------------------------------------------------------------------
        # 4. PER-NOTE VANISH ({102}/{112}) & APPEAR ({101}/{111}) — Mức STANDARD & HEAVY
        #    (S8-S10 tắt Vanish/Appear để người mới đọc nốt dễ dàng; S11-S12 chỉ 1 vùng Vanish êm)
        # ------------------------------------------------------------------
        if lv in ("STANDARD", "HEAVY") and not is_beginner_chart:
            vanish_zones: List[Tuple[float, float, str, str]] = []
            # Ưu tiên đặt Vanish tại:
            # (a) Các đoạn Breakdown / Cooldown / Build-up êm dịu (mỗi đợt 2-4 khuôn, tối đa 2 đợt)
            # (b) Hoặc 2 khuôn build-up trước cú Drop chính nếu bài toàn cao trào (như Gargoyle)
            candidate_vanish_ranges: List[Tuple[int, int, str]] = []
            for s_m, e_m, _, _ in slow_sections:
                if s_m >= 4 and e_m < total_measures - 2 and (e_m - s_m + 1) >= 2:
                    v_end = min(e_m, s_m + 3)
                    candidate_vanish_ranges.append((s_m, v_end, "Breakdown/Bridge Vanish"))
            if len(candidate_vanish_ranges) < 2 and not is_midlow_chart:
                for m_drop in drop_measures:
                    v_s = max(4, m_drop - 2)
                    v_e = m_drop - 1
                    if v_e >= v_s and not any(not (v_e < cs or v_s > ce) for cs, ce, _ in candidate_vanish_ranges):
                        candidate_vanish_ranges.append((v_s, v_e, "Pre-Drop Vanish"))

            # Nếu bài rất ngắn / drive đều mà vẫn chưa có vùng Vanish -> đặt 1 vùng 2 khuôn ở ~35% bài
            if not candidate_vanish_ranges and total_measures >= 16 and not is_midlow_chart:
                v_s = max(4, (total_measures // 3 // 4) * 4)
                candidate_vanish_ranges.append((v_s, min(total_measures - 3, v_s + 1), "Mid-Song Vanish"))

            max_vanish_cnt = 1 if is_midlow_chart else 2
            for v_s, v_e, label in candidate_vanish_ranges[:max_vanish_cnt]:
                vanish_zones.append((float(v_s * 4.0), float((v_e + 1) * 4.0), "2", label))
                result.summary_messages.append(
                    f"[VANISH] M{v_s:02d}-M{v_e:02d}: Vanish notes near receptors (PumpSanity attr=2)"
                )

            # Đặt Appear/Sudden (attr=1) ở 1-2 vùng nhấn bất ngờ tách biệt với vùng Vanish (chỉ từ S13+!)
            appear_zones: List[Tuple[float, float, str, str]] = []
            if total_measures >= 20 and not is_midlow_chart:
                # Chọn 2 khuôn đầu câu ở khoảng ~60%-75% bài (hoặc trước Drop thứ 2)
                cand_a = None
                if len(drop_measures) >= 2:
                    m_d2 = drop_measures[1]
                    a_s, a_e = max(4, m_d2 - 2), m_d2 - 1
                    if not any(not ((a_e + 1) * 4.0 <= zs or a_s * 4.0 >= ze) for zs, ze, _, _ in vanish_zones):
                        cand_a = (a_s, a_e, "Pre-Drop Appear/Sudden")
                if cand_a is None:
                    a_s = max(8, (int(total_measures * 0.65) // 4) * 4)
                    a_e = min(total_measures - 3, a_s + 1)
                    if not any(not ((a_e + 1) * 4.0 <= zs or a_s * 4.0 >= ze) for zs, ze, _, _ in vanish_zones):
                        cand_a = (a_s, a_e, "Surprise Appear/Sudden")
                if cand_a is not None:
                    a_s, a_e, a_lbl = cand_a
                    appear_zones.append((float(a_s * 4.0), float((a_e + 1) * 4.0), "1", a_lbl))
                    result.summary_messages.append(
                        f"[APPEAR/SUDDEN] M{a_s:02d}-M{a_e:02d}: Sudden appear notes (PumpSanity attr=1)"
                    )

            result.note_effect_zones = sorted(vanish_zones + appear_zones, key=lambda x: x[0])

        # ------------------------------------------------------------------
        # 5. FAKE DECOY WALL ({108}/{11a}-{12a} + #FAKES) & #ATTACKS — Mức HEAVY (từ S13+)
        # ------------------------------------------------------------------
        if lv == "HEAVY" and not is_beginner_chart and not is_midlow_chart:
            fakes_list: List[Tuple[float, float]] = []
            # Lưu danh sách cửa sổ trước cú Drop (sẽ tìm dòng trống sạch gần nhất trong apply_note_gimmicks_to_measures)
            for m_drop in drop_measures[:3]:
                drop_b = float(m_drop * 4.0)
                if drop_b >= 8.0:
                    result.fake_decoy_beats.append((round(drop_b - 0.50, 4), "WALL"))
                    fakes_list.append((round(drop_b - 0.50, 4), 0.25))
            result.fakes_entries = fakes_list

            # #ATTACKS chuẩn Gargoyle Infinity / Destr0yer: chỉ đặt ở đoạn nhạc chậm/nghỉ (an toàn cho mắt)
            attacks_list: List[Tuple[float, float, str]] = []
            used_attack_mods = ["Hidden", "Sudden", "Blink"]
            atk_idx = 0
            for s_m, e_m, _, _ in slow_sections:
                if s_m >= 8 and (e_m - s_m + 1) >= 2 and atk_idx < 2:
                    t_start = timing_map.beat_to_time(float(s_m * 4.0))
                    t_end = timing_map.beat_to_time(float((min(e_m, s_m + 2) + 1) * 4.0))
                    dur = max(1.5, min(8.0, t_end - t_start))
                    mod_name = used_attack_mods[atk_idx % len(used_attack_mods)]
                    attacks_list.append((t_start, dur, mod_name))
                    result.summary_messages.append(
                        f"[ATTACK] M{s_m:02d} ({t_start:.1f}s, {dur:.1f}s): Activated {mod_name} mod"
                    )
                    atk_idx += 1
            result.attacks_entries = attacks_list

        if enable_speed_shift:
            n_sh, lo_bpm, hi_bpm = cls._apply_dynamic_speed_shifts(
                speed_map=speed_map,
                timing_map=timing_map,
                total_measures=total_measures,
                measure_roles=measure_roles,
                drop_measures=drop_measures,
                slow_sections=slow_sections,
                target_meter=target_meter,
                max_song_beat=max_song_beat,
                measures=measures,
                drives_dict=drives_dict,
                rms_dict=rms_dict,
            )
            result.summary_messages.append(
                f"[SPEED SHIFT] Dynamic speed shifts synced to music {lo_bpm:.0f}-{hi_bpm:.0f} BPM ({n_sh} #SPEEDS entries, 0ms drift)."
            )

        # ------------------------------------------------------------------
        # 6. Chuẩn hóa & lưu vào timing_map.raw_tags (sắp xếp theo beat tăng dần)
        # ------------------------------------------------------------------
        sorted_scrolls = sorted(scroll_map.items(), key=lambda x: x[0])
        result.scrolls_entries = sorted_scrolls
        timing_map.raw_tags["SCROLLS"] = ",\n     ".join(
            f"{b:.6f}={r:.6f}" for b, r in sorted_scrolls
        )

        sorted_speeds = sorted(speed_map.items(), key=lambda x: x[0])
        result.speeds_entries = [(b, sp, dl, u) for b, (sp, dl, u) in sorted_speeds]
        timing_map.raw_tags["SPEEDS"] = ",\n     ".join(
            f"{b:.6f}={sp:.6f}={dl:.6f}={u}" for b, (sp, dl, u) in sorted_speeds
        )

        result.tickcounts_entries = compact_ticks
        timing_map.raw_tags["TICKCOUNTS"] = ",\n     ".join(
            f"{b:.6f}={t_val}" for b, t_val in compact_ticks
        )

        if result.fakes_entries:
            timing_map.raw_tags["FAKES"] = ",\n     ".join(
                f"{b:.6f}={l:.6f}" for b, l in result.fakes_entries
            )

        if result.attacks_entries:
            timing_map.raw_tags["ATTACKS"] = ":".join(
                f"TIME={t:.6f}:LEN={d:.6f}:MODS={m}" for t, d, m in result.attacks_entries
            )

        return result

    @classmethod
    def apply_note_gimmicks_to_measures(
        cls,
        measures: List[List[str]],
        gimmick_result: VisualScrollGimmickResult,
        chart_mode: str = "single",
    ) -> List[List[str]]:
        """
        Áp dụng thuộc tính per-note (Vanish attr=2, Appear attr=1) và Fake Decoy Wall ({108}/{11a}-{12a})
        vào danh sách measures một cách an toàn tuyệt đối:
        - Bảo toàn đồng bộ Hold Head ('2') & Hold Tail ('3') cùng 1 thuộc tính trên mỗi lane.
        - Chỉ chèn Fake Decoy Wall vào dòng đang trống hoàn toàn và không có Hold nào đang giữ đi qua.
        """
        if not measures:
            return measures
        if not gimmick_result.note_effect_zones and not gimmick_result.fake_decoy_beats:
            return measures

        mode = str(chart_mode or "single").lower().strip()
        n_lanes = 10 if mode in ("coop_x2", "double") else (6 if mode == "halfdouble" else 5)
        zones = gimmick_result.note_effect_zones

        # Tìm dòng trống sạch gần nhất trong cửa sổ [target-1.0, target+0.25] cho mỗi Fake Decoy Wall
        # (tránh bỏ lỡ Fake Wall khi đúng beat target-0.50 đang có nốt nhạc!)
        # Bước pre-scan để biết dòng nào trống và không có hold đang mở đi qua
        empty_safe_beats: set = set()
        scan_open: set = set()
        for m_idx, rows in enumerate(measures):
            n_rows = max(1, len(rows))
            for r_idx, row in enumerate(rows):
                beat = round(m_idx * 4.0 + (4.0 * r_idx / n_rows), 4)
                toks = cls._tokenize_row(row)
                if len(toks) != n_lanes:
                    continue
                if all(t == "0" for t in toks) and not scan_open:
                    empty_safe_beats.add(beat)
                for ln, tok in enumerate(toks):
                    if tok == "0":
                        continue
                    nt = tok[1] if (tok.startswith("{") and len(tok) >= 4) else tok
                    if nt == "2":
                        scan_open.add(ln)
                    elif nt == "3":
                        scan_open.discard(ln)

        fake_targets: Dict[float, str] = {}
        for target_b, kind in gimmick_result.fake_decoy_beats:
            # Ưu tiên đúng target_b, nếu bận thì tìm dòng trống gần nhất trước cú Drop (trong vòng 3 beat)
            chosen_b = None
            for delta in (0.0, 0.25, -0.25, -0.50, -0.75, -1.0, -1.25, -1.5, -2.0, -2.5):
                cand = round(target_b + delta, 4)
                if cand in empty_safe_beats and cand not in fake_targets:
                    chosen_b = cand
                    break
            if chosen_b is not None:
                fake_targets[chosen_b] = kind

        # Theo dõi hold đang mở trên từng lane -> thuộc tính đã gán cho head (để tail khớp 100%)
        open_hold_attr: Dict[int, Optional[str]] = {}
        new_measures: List[List[str]] = []
        vanish_cnt = 0
        appear_cnt = 0
        fake_cnt = 0
        actual_fakes_applied: List[Tuple[float, float]] = []

        for m_idx, rows in enumerate(measures):
            n_rows = max(1, len(rows))
            out_rows: List[str] = []
            for r_idx, row in enumerate(rows):
                beat = round(m_idx * 4.0 + (4.0 * r_idx / n_rows), 4)
                toks = cls._tokenize_row(row)
                if len(toks) != n_lanes:
                    out_rows.append(row)
                    continue

                # Kiểm tra beat này có thuộc vùng Vanish / Appear không
                zone_attr: Optional[str] = None
                for zs, ze, z_attr, _ in zones:
                    if zs - 1e-4 <= beat < ze - 1e-4:
                        zone_attr = z_attr
                        break

                is_empty_row = all(t == "0" for t in toks)

                # Nếu là dòng trống, không có hold mở nào đang vắt qua, và trúng mốc Fake Decoy Wall
                if is_empty_row and not open_hold_attr and (beat in fake_targets):
                    if mode == "coop_x2":
                        # P1 & P2 Fake-Vanish đối xứng góc ngoài ({11a} ... {12a})
                        fake_row = ["0"] * 10
                        fake_row[0] = "{11a}"
                        fake_row[1] = "{11a}"
                        fake_row[8] = "{12a}"
                        fake_row[9] = "{12a}"
                        toks = fake_row
                        fake_cnt += 4
                    else:
                        # Single / Double / Half-Double Fake Impact Wall ({108} across all active lanes)
                        toks = ["{108}"] * n_lanes
                        fake_cnt += n_lanes
                    actual_fakes_applied.append((beat, 0.25))
                    out_rows.append("".join(toks))
                    continue

                # Áp dụng Vanish / Appear cho từng lane với cơ chế bảo toàn cặp Hold Head-Tail
                new_toks = list(toks)
                for ln, tok in enumerate(toks):
                    if tok == "0":
                        continue
                    nt = tok[1] if (tok.startswith("{") and len(tok) >= 4) else tok
                    if nt == "3":
                        # Tail luôn dùng đúng thuộc tính của Head tương ứng
                        head_attr = open_hold_attr.pop(ln, None)
                        if head_attr is not None:
                            new_toks[ln] = cls._apply_attr_to_token(tok, head_attr, mode)
                    elif nt == "2":
                        if zone_attr is not None:
                            new_toks[ln] = cls._apply_attr_to_token(tok, zone_attr, mode)
                            open_hold_attr[ln] = zone_attr
                            if zone_attr == "2":
                                vanish_cnt += 1
                            elif zone_attr == "1":
                                appear_cnt += 1
                        else:
                            open_hold_attr[ln] = None
                    elif nt == "1":
                        if zone_attr is not None:
                            new_toks[ln] = cls._apply_attr_to_token(tok, zone_attr, mode)
                            if zone_attr == "2":
                                vanish_cnt += 1
                            elif zone_attr == "1":
                                appear_cnt += 1

                out_rows.append("".join(new_toks))
            new_measures.append(out_rows)

        gimmick_result.vanish_notes_applied = vanish_cnt
        gimmick_result.appear_notes_applied = appear_cnt
        gimmick_result.fake_notes_applied = fake_cnt
        gimmick_result.fakes_entries = actual_fakes_applied
        return new_measures

    @classmethod
    def apply_coop_interactive_choreography(
        cls,
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
        total_measures: int,
        measure_roles: Optional[List[str]] = None,
        drop_measures: Optional[List[int]] = None,
        coop_difficulty_tier: str = "STANDARD",
    ) -> Tuple[Dict[float, Dict[int, str]], Dict[float, Dict[int, str]], Dict[str, int]]:
        """
        Nâng cấp biên đạo tương tác đặc thù cho Co-op x2 (Cấp 1-5) — bảo toàn 100% vật lý 2D (0 va chạm, 0 wide_jump, 0 fast_leap):
        1. Wave (Sóng chuyền 10 nút): P1_↙(0)->P1_↖(1)->P1_⏹(2)->P1_↗(3)->P2_↖(6)->P2_⏹(7)->P2_↗(8)->P2_↘(9) và sóng hồi ngược.
        2. Guided Switching (Đổi vị trí có dẫn hướng ở cuối chu kỳ 8/16 khuôn): dùng 2 hành lang tách biệt Upper (3<->6) & Lower (4<->5).
        3. Sync / Mirror Chorus: Đồng bộ Unison & đối xứng gương qua trục giữa 2 bàn nhảy (0<->9, 1<->8, 2<->7, 3<->6, 4<->5) trong các đoạn Điệp khúc.
        Mọi biến đổi đều qua kiểm định giao dịch (transactional) qua CoopX2Builder.validate_coop -> 0% lỗi vật lý!
        """
        from src.coop_builder import CoopX2Builder

        def _clone_map(mp: Dict[float, Dict[int, str]]) -> Dict[float, Dict[int, str]]:
            return {float(b): dict(row) for b, row in mp.items() if row}

        cur_p1 = _clone_map(p1_map)
        cur_p2 = _clone_map(p2_map)
        choreo_stats = {
            "waves": 0,
            "guided_swaps": 0,
            "sync_mirror_choruses": 0,
            "top_bottom_splits": 0,
            "freeze_anchors": 0,
            "groove_fills": 0,
        }
        if not cur_p1 and not cur_p2 or total_measures < 8:
            return cur_p1, cur_p2, choreo_stats

        roles = list(measure_roles or [])
        tier = str(coop_difficulty_tier or "STANDARD").upper().strip()
        drop_set = set(drop_measures or [])

        def _extract_hold_spans(mp: Dict[float, Dict[int, str]]) -> List[Tuple[float, float, int]]:
            spans: List[Tuple[float, float, int]] = []
            open_h: Dict[int, float] = {}
            for b in sorted(mp.keys()):
                for ln, ch in mp[b].items():
                    if ch == "2":
                        open_h[ln] = b
                    elif ch == "3" and ln in open_h:
                        spans.append((open_h.pop(ln), b, ln))
            return spans

        def _measure_is_hold_free(m_idx: int, spans_1: List[Tuple[float, float, int]], spans_2: List[Tuple[float, float, int]]) -> bool:
            m_s, m_e = m_idx * 4.0, (m_idx + 1) * 4.0
            for hb, tb, _ in spans_1 + spans_2:
                if hb < m_e - 1e-6 and tb > m_s - 1e-6:
                    return False
            return True

        def _player_side_in_range(mp: Dict[float, Dict[int, str]], b_lo: float, b_hi: float) -> Optional[str]:
            l_cnt = 0
            r_cnt = 0
            for b, row in mp.items():
                if b_lo - 1e-6 <= b < b_hi - 1e-6:
                    for ln, ch in row.items():
                        if ch in ("1", "2"):
                            if ln < 5:
                                l_cnt += 1
                            else:
                                r_cnt += 1
            if l_cnt > 0 and r_cnt == 0:
                return "L"
            if r_cnt > 0 and l_cnt == 0:
                return "R"
            return None

        def _neighbor_taps(mp: Dict[float, Dict[int, str]], b_lo: float, b_hi: float):
            prev_b, prev_lns = None, set()
            next_b, next_lns = None, set()
            for b in sorted(mp.keys()):
                lns = {ln for ln, ch in mp[b].items() if ch in ("1", "2")}
                if not lns:
                    continue
                if b < b_lo - 1e-6:
                    prev_b, prev_lns = b, lns
                elif b >= b_hi - 1e-6 and next_b is None:
                    next_b, next_lns = b, lns
            return (prev_b, prev_lns), (next_b, next_lns)

        # ------------------------------------------------------------------
        # 1. SYNC / MIRROR CHORUS (Đồng bộ Unison / Đối xứng gương qua trục giữa 2 bàn nhảy ở Điệp khúc)
        # ------------------------------------------------------------------
        chorus_phrases: List[int] = []
        for p_start in range(4, total_measures - 3, 4):
            p_roles = [roles[m] if m < len(roles) else "NORMAL" for m in range(p_start, min(total_measures, p_start + 4))]
            if p_roles.count("CLIMAX") >= 2:
                chorus_phrases.append(p_start)

        for c_idx, p_start in enumerate(chorus_phrases):
            # Xen kẽ Chorus chẵn = SYNC UNISON, Chorus lẻ = MIRROR CHORUS qua trục giữa (0<->9, 1<->8, 2<->7, 3<->6, 4<->5)
            want_mirror = (c_idx % 2 == 1)
            spans_1 = _extract_hold_spans(cur_p1)
            spans_2 = _extract_hold_spans(cur_p2)
            # Chỉ xử lý 3 khuôn đầu của câu Chorus (chừa khuôn 4 cho nhịp chuyển/đổi bên!)
            p_end_m = min(total_measures, p_start + 3)
            if not all(_measure_is_hold_free(m, spans_1, spans_2) for m in range(p_start, p_end_m)):
                continue
            b_lo, b_hi = p_start * 4.0, p_end_m * 4.0
            s1 = _player_side_in_range(cur_p1, b_lo, b_hi)
            s2 = _player_side_in_range(cur_p2, b_lo, b_hi)
            if s1 is None or s2 is None or s1 == s2:
                continue

            cand_p1 = _clone_map(cur_p1)
            cand_p2 = _clone_map(cur_p2)
            p2_offset = 5 if s2 == "R" else 0
            changed_rows = 0
            for b in sorted(list(cand_p1.keys())):
                if not (b_lo - 1e-6 <= b < b_hi - 1e-6):
                    continue
                r1 = cand_p1.get(b, {})
                if not r1 or any(ch not in ("1",) for ch in r1.values()):
                    continue
                new_r2: Dict[int, str] = {}
                for ln1, ch in r1.items():
                    local1 = ln1 % 5
                    local2 = (4 - local1) if want_mirror else local1
                    new_r2[p2_offset + local2] = ch
                if new_r2 and cand_p2.get(b) != new_r2:
                    cand_p2[b] = new_r2
                    changed_rows += 1

            if changed_rows >= 4:
                ok_c, _, _ = CoopX2Builder.validate_coop(cand_p1, cand_p2)
                if ok_c:
                    cur_p1, cur_p2 = cand_p1, cand_p2
                    choreo_stats["sync_mirror_choruses"] += 1

        # 2. Guided Switching at phrase boundaries with alternating upper/lower corridors
        switch_cycle = 10 if tier == "CHILL" else 6
        last_side = None
        same_side_streak = 0
        guided_corridor_idx = 0
        for m in range(4, total_measures - 4):
            s1 = _player_side_in_range(cur_p1, m * 4.0, (m + 1) * 4.0)
            s2 = _player_side_in_range(cur_p2, m * 4.0, (m + 1) * 4.0)
            if s1 is None or s2 is None or s1 == s2:
                same_side_streak = 0
                if s1 is not None:
                    last_side = s1
                continue
            if last_side is None or s1 != last_side:
                last_side = s1
                same_side_streak = 1
            else:
                same_side_streak += 1

            m_role = roles[m] if m < len(roles) else "NORMAL"
            if (
                same_side_streak >= switch_cycle
                and (m % 4 == 3)
                and m_role not in ("REST", "BREAKDOWN", "ENDING")
            ):
                spans_1 = _extract_hold_spans(cur_p1)
                spans_2 = _extract_hold_spans(cur_p2)
                if not _measure_is_hold_free(m, spans_1, spans_2):
                    continue
                b_lo, b_hi = m * 4.0, (m + 1) * 4.0
                p1_takes_upper = (guided_corridor_idx % 2 == 0)

                sw_candidates: List[Tuple[List[float], Tuple[int, ...], Tuple[int, ...]]] = []
                if tier in ("STANDARD", "HARD", "BOSS"):
                    beats6 = [b_lo + 0.5 * k for k in range(6)]
                    if s1 == "L":
                        if p1_takes_upper:
                            sw_candidates.append((beats6, (1, 2, 3, 6, 7, 8), (9, 7, 5, 4, 2, 0)))
                            sw_candidates.append((beats6, (0, 2, 4, 5, 7, 9), (8, 7, 6, 3, 2, 1)))
                        else:
                            sw_candidates.append((beats6, (0, 2, 4, 5, 7, 9), (8, 7, 6, 3, 2, 1)))
                            sw_candidates.append((beats6, (1, 2, 3, 6, 7, 8), (9, 7, 5, 4, 2, 0)))
                    else:
                        if p1_takes_upper:
                            sw_candidates.append((beats6, (8, 7, 6, 3, 2, 1), (0, 2, 4, 5, 7, 9)))
                            sw_candidates.append((beats6, (9, 7, 5, 4, 2, 0), (1, 2, 3, 6, 7, 8)))
                        else:
                            sw_candidates.append((beats6, (9, 7, 5, 4, 2, 0), (1, 2, 3, 6, 7, 8)))
                            sw_candidates.append((beats6, (8, 7, 6, 3, 2, 1), (0, 2, 4, 5, 7, 9)))

                beats4 = [b_lo + 0.0, b_lo + 1.0, b_lo + 2.0, b_lo + 3.0]
                if s1 == "L":
                    sw_candidates.append((beats4, (1, 2, 3, 6), (9, 7, 5, 4)))
                    sw_candidates.append((beats4, (0, 2, 4, 5), (8, 7, 6, 3)))
                else:
                    sw_candidates.append((beats4, (8, 7, 6, 3), (0, 2, 4, 5)))
                    sw_candidates.append((beats4, (9, 7, 5, 4), (1, 2, 3, 6)))

                for sw_beats, p1_path, p2_path in sw_candidates:
                    cand_p1 = _clone_map(cur_p1)
                    cand_p2 = _clone_map(cur_p2)
                    for b in list(cand_p1.keys()):
                        if b_lo - 1e-6 <= b < b_hi - 1e-6:
                            del cand_p1[b]
                    for b in list(cand_p2.keys()):
                        if b_lo - 1e-6 <= b < b_hi - 1e-6:
                            del cand_p2[b]
                    for idx_s, bs in enumerate(sw_beats):
                        cand_p1[bs] = {p1_path[idx_s]: "1"}
                        cand_p2[bs] = {p2_path[idx_s]: "1"}
                    for b in list(cand_p1.keys()):
                        if b >= b_hi - 1e-6:
                            cand_p1[b] = {(ln + 5 if ln < 5 else ln - 5): ch for ln, ch in cand_p1[b].items()}
                    for b in list(cand_p2.keys()):
                        if b >= b_hi - 1e-6:
                            cand_p2[b] = {(ln + 5 if ln < 5 else ln - 5): ch for ln, ch in cand_p2[b].items()}

                    ok_sw, _, _ = CoopX2Builder.validate_coop(cand_p1, cand_p2)
                    if ok_sw:
                        cur_p1, cur_p2 = cand_p1, cand_p2
                        choreo_stats["guided_swaps"] += 1
                        guided_corridor_idx += 1
                        last_side = "R" if s1 == "L" else "L"
                        same_side_streak = 0
                        break

        # 3. 10-Panel Relay Waves (8th sweeps, reverse sweeps, and 16th double-time bounce on Hard/Boss)
        max_waves = 3 if tier == "CHILL" else 6
        last_wave_m = -99
        spans_1 = _extract_hold_spans(cur_p1)
        spans_2 = _extract_hold_spans(cur_p2)
        wave_dir_idx = 0

        for m in range(6, total_measures - 4):
            if choreo_stats["waves"] >= max_waves:
                break
            if m - last_wave_m < 10:
                continue
            m_role = roles[m] if m < len(roles) else "NORMAL"
            if m_role in ("REST", "BREAKDOWN", "ENDING"):
                continue
            if (m % 4 not in (2, 3)) and ((m + 1) not in drop_set):
                continue
            if not _measure_is_hold_free(m, spans_1, spans_2):
                continue

            b_lo, b_hi = m * 4.0, (m + 1) * 4.0
            s1 = _player_side_in_range(cur_p1, b_lo, b_hi)
            s2 = _player_side_in_range(cur_p2, b_lo, b_hi)
            if s1 is None or s2 is None or s1 == s2:
                continue

            left_is_p1 = (s1 == "L")
            cand_p1 = _clone_map(cur_p1)
            cand_p2 = _clone_map(cur_p2)
            for b in list(cand_p1.keys()):
                if b_lo - 1e-6 <= b < b_hi - 1e-6:
                    del cand_p1[b]
            for b in list(cand_p2.keys()):
                if b_lo - 1e-6 <= b < b_hi - 1e-6:
                    del cand_p2[b]

            use_fast_bounce = (tier in ("HARD", "BOSS")) and (wave_dir_idx % 3 == 2) and (m_role in ("CLIMAX", "RAMP", "NORMAL"))
            if use_fast_bounce:
                left_seq = [
                    (b_lo + 0.00, 0), (b_lo + 0.25, 1), (b_lo + 0.50, 2), (b_lo + 0.75, 3),
                    (b_lo + 3.00, 3), (b_lo + 3.25, 2), (b_lo + 3.50, 1), (b_lo + 3.75, 0),
                ]
                right_seq = [
                    (b_lo + 1.00, 6), (b_lo + 1.25, 7), (b_lo + 1.50, 8), (b_lo + 1.75, 9),
                    (b_lo + 2.00, 7), (b_lo + 2.25, 8), (b_lo + 2.50, 7), (b_lo + 2.75, 6),
                ]
            elif wave_dir_idx % 2 == 0:
                left_seq = [(b_lo + 0.0, 0), (b_lo + 0.5, 1), (b_lo + 1.0, 2), (b_lo + 1.5, 3)]
                right_seq = [(b_lo + 2.0, 6), (b_lo + 2.5, 7), (b_lo + 3.0, 8), (b_lo + 3.5, 9)]
            else:
                right_seq = [(b_lo + 0.0, 9), (b_lo + 0.5, 8), (b_lo + 1.0, 7), (b_lo + 1.5, 6)]
                left_seq = [(b_lo + 2.0, 3), (b_lo + 2.5, 2), (b_lo + 3.0, 1), (b_lo + 3.5, 0)]

            p1_seq = left_seq if left_is_p1 else right_seq
            p2_seq = right_seq if left_is_p1 else left_seq
            for bw, lnw in p1_seq:
                cand_p1[bw] = {lnw: "1"}
            for bw, lnw in p2_seq:
                cand_p2[bw] = {lnw: "1"}

            ok_w, _, _ = CoopX2Builder.validate_coop(cand_p1, cand_p2)
            if ok_w:
                cur_p1, cur_p2 = cand_p1, cand_p2
                choreo_stats["waves"] += 1
                last_wave_m = m
                wave_dir_idx += 1
                spans_1 = _extract_hold_spans(cur_p1)
                spans_2 = _extract_hold_spans(cur_p2)

        # ------------------------------------------------------------------
        # 4. TOP / BOTTOM HORIZONTAL SPLIT (Tách Tầng Trên – Tầng Dưới Chuẩn PIU Co-op x2!)
        #    - 1 người đứng trụ giữ 2 cây Hold dài HÀNG DƯỚI ({4, 5} chính giữa hoặc {0, 4}/{5, 9}, Y = -116mm).
        #    - Người còn lại CHẠY STREAM 6 NÚT XUYÊN TÂM CẢ 2 THẢM (1 ↔ 2 ↔ 3 ↔ 6 ↔ 7 ↔ 8):
        #      3 kiểu chạy luân phiên (Sóng chéo qua tâm / Tam giác 2 thảm băng cầu / Vòng cung xoay tâm),
        #      chỉ xuất hiện tối đa 2-4 lần cách xa nhau (>= 16 khuôn) như điểm nhấn đặc sản, TUYỆT ĐỐI không lặp nhàm!
        # ------------------------------------------------------------------
        def _range_boundary_hold_clean(b_lo_c: float, b_hi_c: float, sp1, sp2) -> bool:
            """Cho phép thay thế sạch nội dung bên trong [b_lo, b_hi) miễn không có cây Hold nào xuyên qua (b_lo, b_hi) ở 2 đầu.
            (Cây Hold kết thúc ĐÚNG tại b_lo với đuôi '3' được giữ nguyên sạch sẽ!)"""
            for hb, tb, _ in sp1 + sp2:
                if hb < b_lo_c - 1e-6 and tb > b_lo_c + 1e-6:
                    return False
                if hb < b_hi_c - 1e-6 and tb >= b_hi_c - 1e-6:
                    return False
            return True

        def _build_top_run_path(
            n_steps: int,
            start_side: str,
            end_side: str,
            prev_lns: Set[int],
            next_lns: Set[int],
            variant: int = 0,
        ) -> List[int]:
            """Tạo đường CHẠY STREAM 6 nút xuyên tâm [1, 2, 3, 6, 7, 8] trên cả 2 thảm:
            - Mọi bước trong cùng thảm có dist <= 2.0 (chủ yếu đường chéo 1.41 qua nút tâm 2 & 7).
            - Mọi lần vượt ranh giới giữa 2 thảm đi đúng cầu seam 3 <-> 6 (dist = 1.0, 0 lỗi biomechanics).
            - 3 motif chạy khác nhau (0: Sóng chéo 6 nút, 1: Tam giác từng thảm băng cầu, 2: Vòng cung xoay tâm)."""
            if n_steps <= 0:
                return []

            # Các chuỗi chạy mẫu vô hạn (mọi bước liền kề khác nhau và vượt thảm đúng qua 3 <-> 6)
            if variant % 3 == 0:
                # Motif 0 — Sóng chéo 6 nút xuyên tâm 2 thảm: 1-2-3-6-7-8-7-6-3-2
                cycle_l = [1, 2, 3, 6, 7, 8, 7, 6, 3, 2]
                cycle_r = [8, 7, 6, 3, 2, 1, 2, 3, 6, 7]
            elif variant % 3 == 1:
                # Motif 1 — Chạy tam giác nhanh từng bên rồi băng cầu giữa: (1-2-3-2-1-2-3) -> (6-7-8-7-6-7-8-7-6) -> (3-2)
                cycle_l = [1, 2, 3, 2, 1, 2, 3, 6, 7, 8, 7, 6, 7, 8, 7, 6, 3, 2]
                cycle_r = [8, 7, 6, 7, 8, 7, 6, 3, 2, 1, 2, 3, 2, 1, 2, 3, 6, 7]
            else:
                # Motif 2 — Vòng cung trên + xoay tâm đổi nhịp: 1-3-2-3-6-8-7-6-3-2-1-2-3-6-7-6-3-2
                cycle_l = [1, 3, 2, 3, 6, 8, 7, 6, 3, 2, 1, 2, 3, 6, 7, 8, 7, 6, 3, 2]
                cycle_r = [8, 6, 7, 6, 3, 1, 2, 3, 6, 7, 8, 7, 6, 3, 2, 1, 2, 3, 6, 7]

            base_cycle = cycle_l if start_side == "L" else cycle_r
            # Tránh dậm trùng ô đầu tiên với prev_lns nếu bước trước rất sát
            start_off = 0
            if prev_lns and base_cycle[0] in prev_lns:
                for off_c in (1, 2):
                    if off_c < len(base_cycle) and base_cycle[off_c] not in prev_lns:
                        if (start_side == "L" and base_cycle[off_c] < 5) or (start_side == "R" and base_cycle[off_c] >= 5):
                            start_off = off_c
                            break

            # Đường dẫn hợp lệ theo đồ thị kề (mọi bước dist <= 2.0, vượt thảm chỉ qua 3 <-> 6)
            rail6 = (1, 2, 3, 6, 7, 8)
            pos_map = {ln: idx for idx, ln in enumerate(rail6)}

            path: List[int] = []
            for i in range(n_steps):
                if i == 0:
                    path.append(base_cycle[start_off])
                    continue
                rem = (n_steps - 1) - i  # số bước còn lại SAU bước i
                cur = path[-1]
                cur_pos = pos_map[cur]

                # Kiểm tra nếu cần bắt đầu dẫn về đúng nửa bàn nhảy kết thúc (end_side)
                need_steer = False
                if end_side == "L" and cur >= 5:
                    # Cần tối thiểu (cur_pos - 2) bước để về tới lane 3 (pos 2)
                    if rem <= (cur_pos - 2) + 1:
                        need_steer = True
                elif end_side == "R" and cur < 5:
                    # Cần tối thiểu (3 - cur_pos) bước để sang tới lane 6 (pos 3)
                    if rem <= (3 - cur_pos) + 1:
                        need_steer = True

                if need_steer:
                    if end_side == "L":
                        nxt = rail6[max(0, cur_pos - 1)]
                    else:
                        nxt = rail6[min(5, cur_pos + 1)]
                else:
                    nxt = base_cycle[(start_off + i) % len(base_cycle)]
                    # Nếu đang bước cuối cùng và đã ở đúng side nhưng trùng lane kế tiếp thì né mượt trong cùng thảm
                    if rem == 0:
                        if (end_side == "L" and nxt >= 5) or (end_side == "R" and nxt < 5):
                            nxt = rail6[max(0, cur_pos - 1)] if end_side == "L" else rail6[min(5, cur_pos + 1)]
                    # Đảm bảo tính liên tục đồ thị (không nhảy vượt seam bỏ qua 3/6 và không jack)
                    if nxt == cur or ((cur < 5) != (nxt < 5) and {cur, nxt} != {3, 6}):
                        step_dir = -1 if cur_pos >= 3 else 1
                        nxt = rail6[max(0, min(5, cur_pos + step_dir))]
                path.append(nxt)

            # Bảo đảm bước cuối cùng nằm đúng nửa end_side và không trùng next_lns (tránh jack khi ra khỏi cụm)
            if len(path) >= 2:
                last_ln = path[-1]
                prev_ln = path[-2]
                same_side_cands = [1, 2, 3] if end_side == "L" else [6, 7, 8]
                if last_ln not in same_side_cands or (next_lns and last_ln in next_lns):
                    for cand in same_side_cands:
                        if cand == prev_ln:
                            continue
                        if (prev_ln < 5) != (cand < 5) and {prev_ln, cand} != {3, 6}:
                            continue
                        if next_lns and cand in next_lns:
                            continue
                        path[-1] = cand
                        break
            return path

        # 4. Rare Top/Bottom Split Cameo: strictly capped to at most 1 compact 1-measure spotlight on a true mid-song breakdown
        max_splits = 1 if total_measures >= 36 else 0
        min_split_gap_m = 24
        split_blocks: List[Tuple[int, int]] = []
        if max_splits > 0:
            m_start_search = max(8, int(total_measures * 0.25))
            m_end_search = min(total_measures - 6, int(total_measures * 0.80))
            m_cur = m_start_search
            while m_cur < m_end_search:
                r_cur = roles[m_cur] if m_cur < len(roles) else "NORMAL"
                if r_cur == "BREAKDOWN":
                    split_blocks.append((m_cur, m_cur + 1))
                    m_cur += 4
                else:
                    m_cur += 1

        spans_1 = _extract_hold_spans(cur_p1)
        spans_2 = _extract_hold_spans(cur_p2)
        split_turn = 0
        last_split_end_m = -99

        for m_s, m_e in split_blocks:
            if choreo_stats["top_bottom_splits"] >= max_splits:
                break
            if m_s - last_split_end_m < min_split_gap_m:
                continue
            sub_ranges = [(m_s, min(m_e, m_s + 1))]
            for sub_s, sub_e in sub_ranges:
                b_lo, b_hi = sub_s * 4.0, sub_e * 4.0
                if not _range_boundary_hold_clean(b_lo, b_hi, spans_1, spans_2):
                    continue

                raw_block_beats = sorted({
                    b for b in (set(cur_p1.keys()) | set(cur_p2.keys()))
                    if b_lo - 1e-6 <= b < b_hi - 1e-6
                    and (
                        any(ch in ("1", "2") for ch in cur_p1.get(b, {}).values())
                        or any(ch in ("1", "2") for ch in cur_p2.get(b, {}).values())
                    )
                })
                if len(raw_block_beats) < 3:
                    continue

                # Build a crisp 1-measure (4-beat) 1/8 or 1/16 upper-rail sweep so the cameo feels energetic, never sluggish
                step_dt = 0.25 if tier in ("HARD", "BOSS") else 0.50
                runner_beats: List[float] = []
                t_c = b_lo
                while t_c <= b_hi - step_dt + 1e-6:
                    runner_beats.append(round(t_c, 4))
                    t_c += step_dt
                if len(runner_beats) < 6:
                    continue

                runner_is_p1 = (split_turn % 2 == 0)
                cand_p1 = _clone_map(cur_p1)
                cand_p2 = _clone_map(cur_p2)
                runner_map = cand_p1 if runner_is_p1 else cand_p2
                anchor_map = cand_p2 if runner_is_p1 else cand_p1

                (prev_rb, prev_rlns), (next_rb, next_rlns) = _neighbor_taps(runner_map, b_lo, b_hi)
                (prev_ab, prev_alns), (next_ab, next_alns) = _neighbor_taps(anchor_map, b_lo, b_hi)

                r_start_side = "L" if (not prev_rlns or min(prev_rlns) < 5) else "R"
                r_end_side = "L" if (not next_rlns or min(next_rlns) < 5) else "R"
                a_prev_side = "L" if (prev_alns and min(prev_alns) < 5) else ("R" if prev_alns else ("R" if runner_is_p1 else "L"))

                if prev_rb is not None and (runner_beats[0] - prev_rb) <= 0.50 + 1e-6:
                    runner_beats = [rb for rb in runner_beats if (rb - prev_rb) >= 0.50 - 1e-6]
                    if len(runner_beats) < 6:
                        continue
                if next_rb is not None:
                    runner_beats = [rb for rb in runner_beats if (next_rb - rb) >= 0.50 - 1e-6]
                    if len(runner_beats) < 6:
                        continue

                a_next_side = "L" if (next_alns and min(next_alns) < 5) else ("R" if next_alns else a_prev_side)
                next_a_is_single_hold = (
                    next_ab is not None
                    and (next_ab - b_hi) <= 1.0 + 1e-6
                    and len(anchor_map.get(next_ab, {})) == 1
                    and "2" in anchor_map.get(next_ab, {}).values()
                )
                center_anchor_start = b_lo
                if prev_ab is not None and (center_anchor_start - prev_ab) <= 1.0 + 1e-6:
                    center_anchor_start = math.ceil((prev_ab + 1.25) * 2.0) / 2.0
                anchor_end = round(b_hi - 0.5, 4)
                if next_ab is not None and (next_ab - anchor_end) < 0.5 - 1e-6:
                    anchor_end = round(next_ab - 0.5, 4)

                anchor_candidates: List[Tuple[Tuple[int, int], float]] = []
                side_pair = (0, 4) if a_next_side == "L" else (5, 9)
                side_start = b_lo
                if prev_ab is not None:
                    prev_same_side = (a_prev_side == a_next_side)
                    min_gap_side = 0.50 if prev_same_side else 1.25
                    if (side_start - prev_ab) <= min_gap_side - 1e-6:
                        side_start = math.ceil((prev_ab + min_gap_side) * 2.0) / 2.0

                if not next_a_is_single_hold and (anchor_end - center_anchor_start >= 1.5):
                    anchor_candidates.append(((4, 5), round(center_anchor_start, 4)))
                if anchor_end - side_start >= 1.5:
                    anchor_candidates.append((side_pair, round(side_start, 4)))
                if next_a_is_single_hold and (anchor_end - center_anchor_start >= 1.5):
                    anchor_candidates.append(((4, 5), round(center_anchor_start, 4)))

                if not anchor_candidates:
                    continue

                top_path = _build_top_run_path(
                    len(runner_beats), r_start_side, r_end_side, prev_rlns, next_rlns, variant=split_turn
                )
                if not (any(x < 5 for x in top_path) and any(x >= 5 for x in top_path)):
                    continue

                committed_split = False
                for (a_ln1, a_ln2), a_start in anchor_candidates:
                    t_p1 = _clone_map(cur_p1)
                    t_p2 = _clone_map(cur_p2)
                    for mp_clr in (t_p1, t_p2):
                        for b_del in list(mp_clr.keys()):
                            if abs(b_del - b_lo) <= 1e-6:
                                kept_tails = {ln: ch for ln, ch in mp_clr[b_del].items() if ch == "3"}
                                if kept_tails:
                                    mp_clr[b_del] = kept_tails
                                else:
                                    del mp_clr[b_del]
                            elif b_lo + 1e-6 < b_del < b_hi - 1e-6:
                                del mp_clr[b_del]
                    t_runner = t_p1 if runner_is_p1 else t_p2
                    t_anchor = t_p2 if runner_is_p1 else t_p1

                    eff_a_start = round(a_start, 4)
                    if eff_a_start in t_anchor and any(ch == "3" for ch in t_anchor[eff_a_start].values()):
                        eff_a_start = round(eff_a_start + 0.5, 4)
                    if anchor_end - eff_a_start < 1.5:
                        continue

                    eff_r_beats = [
                        rb for rb in runner_beats
                        if not (round(rb, 4) in t_runner and any(ch == "3" for ch in t_runner[round(rb, 4)].values()))
                    ]
                    if len(eff_r_beats) < 6:
                        continue
                    eff_top_path = (
                        top_path[:len(eff_r_beats)]
                        if len(eff_r_beats) == len(runner_beats)
                        else _build_top_run_path(
                            len(eff_r_beats), r_start_side, r_end_side, prev_rlns, next_rlns, variant=split_turn
                        )
                    )
                    if not (any(x < 5 for x in eff_top_path) and any(x >= 5 for x in eff_top_path)):
                        continue

                    for rb, rln in zip(eff_r_beats, eff_top_path):
                        t_runner[round(rb, 4)] = {rln: "1"}
                    t_anchor[eff_a_start] = {a_ln1: "2", a_ln2: "2"}
                    t_anchor[round(anchor_end, 4)] = {a_ln1: "3", a_ln2: "3"}

                    ok_sp, _, _ = CoopX2Builder.validate_coop(t_p1, t_p2)
                    if ok_sp:
                        cur_p1, cur_p2 = t_p1, t_p2
                        choreo_stats["top_bottom_splits"] += 1
                        split_turn += 1
                        last_split_end_m = sub_e
                        spans_1 = _extract_hold_spans(cur_p1)
                        spans_2 = _extract_hold_spans(cur_p2)
                        committed_split = True
                        break
                if committed_split:
                    continue

        # 5. Active Groove Fill for rare solo gaps (replaces static freeze statues with rhythmic quarter-beat accompaniment)
        spans_1 = _extract_hold_spans(cur_p1)
        spans_2 = _extract_hold_spans(cur_p2)

        def _has_activity_in(mp, sp, b0: float, b1: float) -> bool:
            for hb, tb, _ in sp:
                if hb < b1 - 1e-6 and tb > b0 + 1e-6:
                    return True
            for b, row in mp.items():
                if b0 - 1e-6 <= b < b1 - 1e-6 and any(ch in ("1", "2") for ch in row.values()):
                    return True
            return False

        def _count_notes_in(mp, b0: float, b1: float) -> int:
            return sum(
                1 for b, row in mp.items()
                if b0 - 1e-6 <= b < b1 - 1e-6 and any(ch in ("1", "2") for ch in row.values())
            )

        for m_chk in range(2, total_measures - 2, 2):
            b0, b1 = m_chk * 4.0, min(total_measures, m_chk + 2) * 4.0
            if b1 - b0 < 4.0:
                continue
            p1_act = _has_activity_in(cur_p1, spans_1, b0, b1)
            p2_act = _has_activity_in(cur_p2, spans_2, b0, b1)
            if p1_act == p2_act:
                continue

            idle_is_p2 = p1_act and not p2_act
            active_mp = cur_p1 if idle_is_p2 else cur_p2
            if _count_notes_in(active_mp, b0, b1) < 2:
                continue

            cand_p1 = _clone_map(cur_p1)
            cand_p2 = _clone_map(cur_p2)
            idle_mp = cand_p2 if idle_is_p2 else cand_p1
            act_mp_c = cand_p1 if idle_is_p2 else cand_p2

            (prev_ib, prev_ilns), (next_ib, next_ilns) = _neighbor_taps(idle_mp, b0, b1)
            idle_side = "L" if (prev_ilns and min(prev_ilns) < 5) else ("R" if prev_ilns else ("R" if idle_is_p2 else "L"))
            act_sp = spans_1 if idle_is_p2 else spans_2
            act_lanes = {ln for b, r in act_mp_c.items() if b0 - 1e-6 <= b < b1 - 1e-6 for ln in r.keys()}
            for hb_a, tb_a, ln_a in act_sp:
                if hb_a < b1 - 1e-6 and tb_a > b0 + 1e-6:
                    act_lanes.add(ln_a)

            # First try active rhythmic groove taps on the idle player's pad
            pad_pool = [ln for ln in ((0, 2, 4, 1, 3) if idle_side == "L" else (5, 7, 9, 6, 8)) if ln not in act_lanes]
            filled_active = False
            if len(pad_pool) >= 2:
                g_start = b0
                if prev_ib is not None and (g_start - prev_ib) <= 0.50 + 1e-6:
                    g_start = math.ceil((prev_ib + 1.0) * 2.0) / 2.0
                g_end = b1 - 0.5
                if next_ib is not None and (next_ib - g_end) < 0.5 - 1e-6:
                    g_end = next_ib - 1.0
                groove_beats = []
                bt = g_start
                while bt <= g_end + 1e-6:
                    groove_beats.append(round(bt, 4))
                    bt += 1.0
                if len(groove_beats) >= 2:
                    t_p1 = _clone_map(cur_p1)
                    t_p2 = _clone_map(cur_p2)
                    t_idle = t_p2 if idle_is_p2 else t_p1
                    pat = pad_pool[:4] if len(pad_pool) >= 4 else pad_pool
                    placed = 0
                    for g_i, gb in enumerate(groove_beats):
                        if gb in t_idle and any(ch == "3" for ch in t_idle[gb].values()):
                            continue
                        t_idle[gb] = {pat[g_i % len(pat)]: "1"}
                        placed += 1
                    if placed >= 2:
                        ok_gf, _, _ = CoopX2Builder.validate_coop(t_p1, t_p2)
                        if ok_gf:
                            cur_p1, cur_p2 = t_p1, t_p2
                            choreo_stats["groove_fills"] += 1
                            spans_1 = _extract_hold_spans(cur_p1)
                            spans_2 = _extract_hold_spans(cur_p2)
                            filled_active = True

            if filled_active:
                continue

            # Compact single-measure hold fallback if active groove could not fit
            cand_holds: List[Tuple[int, ...]] = ([(2,), (0,), (4,)] if idle_side == "L" else [(7,), (5,), (9,)])
            h_end = round(min(b0 + 3.0, b1 - 0.5), 4)
            if next_ib is not None and (next_ib - h_end) < 0.5 - 1e-6:
                h_end = round(next_ib - 0.5, 4)
            for h_tuple in cand_holds:
                if any(ln in act_lanes for ln in h_tuple):
                    continue
                h_start = b0
                if prev_ib is not None and (h_start - prev_ib) <= 0.50 + 1e-6:
                    h_start = math.ceil((prev_ib + 0.75) * 2.0) / 2.0
                if h_end - h_start < 1.5:
                    continue
                t_p1 = _clone_map(cur_p1)
                t_p2 = _clone_map(cur_p2)
                t_idle = t_p2 if idle_is_p2 else t_p1
                hs_key = round(h_start, 4)
                while hs_key in t_idle and any(ch == "3" for ch in t_idle[hs_key].values()):
                    hs_key = round(hs_key + 0.5, 4)
                he_key = round(h_end, 4)
                if he_key - hs_key < 1.5:
                    continue
                t_idle[hs_key] = {ln: "2" for ln in h_tuple}
                t_idle[he_key] = {ln: "3" for ln in h_tuple}
                ok_fa, _, _ = CoopX2Builder.validate_coop(t_p1, t_p2)
                if ok_fa:
                    cur_p1, cur_p2 = t_p1, t_p2
                    choreo_stats["freeze_anchors"] += 1
                    spans_1 = _extract_hold_spans(cur_p1)
                    spans_2 = _extract_hold_spans(cur_p2)
                    break

        return cur_p1, cur_p2, choreo_stats

    @classmethod
    def plan_visual_scroll_gimmicks(
        cls,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        measure_drives: Any,
        measure_rms: Optional[Any] = None,
        directives: Optional[List[Any]] = None,
        enable_visual_gimmicks: bool = True,
    ) -> VisualScrollGimmickResult:
        """
        API tương thích ngược: lập kế hoạch Gimmick thị giác (#SCROLLS + #SPEEDS + #TICKCOUNTS).
        """
        level = "LIGHT" if enable_visual_gimmicks else "OFF"
        return cls.plan_andamiro_gimmicks(
            timing_map=timing_map,
            total_measures=total_measures,
            measure_drives=measure_drives,
            measure_rms=measure_rms,
            directives=directives,
            gimmick_level=level,
        )
