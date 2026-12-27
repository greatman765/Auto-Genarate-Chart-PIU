import os
import glob
import json
import math
import functools
import logging
import random
from typing import List, Dict, Tuple, Optional, Any
from src.app_paths import resource_path
from src.pattern_parser import PatternParser
from src.pattern_adapter import AdaptedPattern
from src.foot_state import FootState, FootTraceEvent, MovementFamily
from src.foot_solver import FootSolver, transition_prob
from src.timing import PiecewiseTimingMap
from src.piu_knowledge import get_tier_profile, is_anatomical_bracket


_CONFIG_DIR = resource_path("assets", "config")


@functools.lru_cache(maxsize=1)
def _load_transition_matrix() -> dict:
    try:
        with open(os.path.join(_CONFIG_DIR, "foot_transition_matrix.json"),
                  "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@functools.lru_cache(maxsize=1)
def _load_run_rules() -> dict:
    try:
        with open(os.path.join(_CONFIG_DIR, "run_rules.json"),
                  "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _clamp01(p: float) -> float:
    return max(0.0, min(1.0, p))


def _action_feet(action: Optional[str]) -> set[str]:
    """Chân tham gia của một action (BRACKET_* chỉ dùng 1 chân, JUMP dùng cả 2)."""
    if action in ("L", "BRACKET_L"):
        return {"L"}
    if action in ("R", "BRACKET_R"):
        return {"R"}
    if action in ("JUMP", "JUMP_3PANEL", "B"):
        return {"L", "R"}
    return set()


def _action_foot(action: Optional[str]) -> Optional[str]:
    """Chân đại diện cho transition_prob (API chỉ nhận L/R/B)."""
    if action in ("L", "BRACKET_L"):
        return "L"
    if action in ("R", "BRACKET_R"):
        return "R"
    if action in ("JUMP", "JUMP_3PANEL", "B"):
        return "B"
    return None


def _prev_lanes_for(state: FootState, action: Optional[str]) -> set[int]:
    """Mọi ô đang đứng của các chân trong action trước (bracket lấy toàn bộ lane)."""
    lanes: set[int] = set()
    for foot in _action_feet(action):
        foot_obj = state.left_foot if foot == "L" else state.right_foot
        if foot_obj.primary_lane is not None:
            lanes.add(foot_obj.primary_lane)
        lanes.update(foot_obj.occupied_lanes)
    return lanes


def is_16th_grid_compatible(pat: AdaptedPattern) -> bool:
    """Kiểm tra pattern có biểu diễn được trong khung 16 row/measure của SSC hay không.

    step = duration_beats / số row. Bộ sinh này chỉ ghi 16 row/measure nên mỗi
    row phải ứng với bội của 0.25 beat (1/4, 1/8, 1/16...). Các pattern 1/12,
    1/24, 1/32 dù được trích từ chart thật vẫn KHÔNG biểu diễn được ở khung
    này: khi làm tròn tới chỉ số row, 2 event lân cận bị ghi đè, mất hold
    head/tail. Đây là giới hạn biểu diễn của định dạng, KHÔNG phải lỗi scoring
    chân, vì vậy phải loại ngay khâu nạp (và phòng trường hợp inject trực tiếp).
    """
    step = pat.duration_beats / max(1, len(pat.rows))
    return step > 0 and abs(step / 0.25 - round(step / 0.25)) < 1e-6


class PatternSelectionError(Exception):
    pass


class PatternSelector:
    def __init__(self, patterns_dir: str, include_samples: bool = False,
                 seed: Optional[int] = None, verbose: bool = False):
        self.patterns_dir = patterns_dir
        self.include_samples = include_samples
        self.verbose = verbose
        # Jitter có seed riêng: cùng seed -> cùng chuỗi lựa chọn, không đổi caller 1-arg.
        self._jitter_rng = random.Random(seed)
        self.loaded_patterns: List[AdaptedPattern] = []
        self.category_counts: Dict[str, int] = {}
        self.rejected_candidates_log: List[dict] = []
        # Dữ liệu học được từ 4.710 chart Single thật (Phase 2).
        self.transition_matrix = _load_transition_matrix()
        self.run_rules = _load_run_rules()
        # Bộ đếm run LIÊN SLOT: mỗi pattern 1/16 chỉ dài <= 8 tap, nhưng các slot
        # nối nhau có thể tạo run 12/16/20. Theo dõi mạch đang chạy để ngắt đúng chỗ.
        self._run_len = 0
        self._run_step = 0.0
        self._run_last_time = -1.0
        # Bộ theo dõi đa dạng kỹ năng: chống 1 bài 1 skill từ đầu đến cuối
        self._last_chosen_cat: Optional[str] = None
        self._consecutive_cat_count: int = 0
        self._last_had_bracket: bool = False
        self._last_had_jump: bool = False
        self._slots_since_jump: int = 99
        self._recent_jump_pairs: List[Tuple[int, int]] = []
        self._last_tail_lanes: List[int] = []
        self.load_all_patterns()

    @staticmethod
    def _has_micro_holds(pat: AdaptedPattern) -> bool:
        """Kiểm tra xem pattern có nốt hold cụt rác <= 0.25 beat (1/16 tick hold do cắt lát) hay không.

        Ngoại lệ: Các pattern thuộc thể loại HoldStreams hoặc có tag 'hold_stream'
        là kỹ năng chuỗi chạy bằng cây hold (Hold Stream / Hold Walk kiểu PIU Imagination/Super Fantasy)
        với các nốt hold ngắn hợp lệ, tuyệt đối không bị coi là rác.
        """
        if not pat.has_holds:
            return False
        if pat.category in ("HoldStreams", "Hold-Streams") or "hold_stream" in pat.tags:
            return False
        step_dur = pat.duration_beats / max(1, len(pat.rows))
        head_pos = {}
        for r_i, r in enumerate(pat.rows):
            for l_i, ch in enumerate(r):
                if ch == '2':
                    head_pos[l_i] = r_i
                elif ch == '3' and l_i in head_pos:
                    if (r_i - head_pos[l_i]) * step_dur < 0.35:
                        return True
                    del head_pos[l_i]
        return False

    def load_all_patterns(self) -> None:
        """Chỉ nạp *.ini trực tiếp trong patterns_dir (KHÔNG đệ quy).

        Mặc định chỉ nạp Extracted-*.ini; luôn bỏ qua tên chứa 'sample'/'backup'.
        """
        self.loaded_patterns = []
        self.category_counts = {}
        if not os.path.isdir(self.patterns_dir):
            logging.getLogger(__name__).warning("patterns_dir not found: %s", self.patterns_dir)
            if self.verbose:
                print("[PatternSelector] patterns_dir not found: %s" % self.patterns_dir)
            return

        ini_files = sorted(glob.glob(os.path.join(self.patterns_dir, "*.ini")))
        skipped: List[str] = []
        skipped_grid = 0
        loaded_files = 0
        for f in ini_files:
            base = os.path.basename(f)
            lower = base.lower()
            if "sample" in lower or "backup" in lower:
                skipped.append(base)
                continue
            if not self.include_samples and not lower.startswith("extracted-"):
                skipped.append(base)
                continue

            file_count = 0
            raw_patterns = PatternParser.parse_ini_file(f)
            for rp in raw_patterns:
                adapted = AdaptedPattern.from_xsanity(rp)
                # Chỉ bỏ qua nếu hold không khép kín hoặc là mẩu hold rác < 0.70 beat
                if adapted.has_holds and (not adapted.is_closed_hold or self._has_micro_holds(adapted)):
                    continue
                # Loại pattern không nằm trên lưới 1/16 (xem is_16th_grid_compatible).
                if not is_16th_grid_compatible(adapted):
                    skipped_grid += 1
                    continue
                # Triệt tiêu spam 3 nút: Pump-Single 5 panel tối đa chỉ 2 panel (Jump hoặc 2-panel Bracket).
                if any(sum(1 for ch in r if ch in ('1', '2', 'X')) >= 3 for r in adapted.rows):
                    continue
                self.loaded_patterns.append(adapted)
                self.category_counts[adapted.category] = self.category_counts.get(adapted.category, 0) + 1
                file_count += 1

                # Tự động trích xuất các mẫu 4.0b (lưới 1/8, 8 rows) thành các nửa khuôn 2.0b (4 rows)
                # cho Runs, Twists, Drills để làm giàu kho ứng viên 1/8 cho slot 2.0 beat
                if adapted.category in ("Runs", "Twists", "Drills") and adapted.duration_beats == 4.0 and len(adapted.rows) == 8 and not adapted.has_holds:
                    for s_idx, s_rows in enumerate((adapted.rows[:4], adapted.rows[4:])):
                        s_fp, s_mfp = AdaptedPattern.compute_fingerprints(s_rows)
                        s_has_jumps = any(sum(1 for ch in r if ch in ('1', '2')) > 1 for r in s_rows)
                        sub_ad = AdaptedPattern(
                            name=f"{adapted.name}_sub{s_idx}",
                            category=adapted.category,
                            meter=adapted.meter,
                            grid="1/8",
                            duration_beats=2.0,
                            rows=s_rows,
                            tags=list(adapted.tags),
                            feet=adapted.feet[s_idx * 4:(s_idx + 1) * 4] if adapted.feet and len(adapted.feet) >= 8 else None,
                            is_closed_hold=True,
                            has_holds=False,
                            has_jumps=s_has_jumps,
                            has_brackets=False,
                            fingerprint=s_fp,
                            mirror_fingerprint=s_mfp,
                            nps=adapted.nps,
                            source_pack=adapted.source_pack,
                            source_meter=adapted.source_meter
                        )
                        self.loaded_patterns.append(sub_ad)
                        self.category_counts[adapted.category] = self.category_counts.get(adapted.category, 0) + 1
                        file_count += 1
            loaded_files += 1
            logging.getLogger(__name__).debug("%s: %d patterns", base, file_count)
            if self.verbose:
                print("[PatternSelector] %s: %d patterns" % (base, file_count))

        # Bổ sung các mẫu Cầu thang (Stairs 5-panel) kinh điển từ piu-analysis (singles_stair_in_singles):
        # 1-7-5-9-3 (Left-to-Right qua panel 5) và 3-9-5-7-1 (Right-to-Left qua panel 5)
        stair_templates = [
            ("Stairs_piu_classic_ltr_4b8th", ["10000", "01000", "00100", "00010"], 2.0, "1/8", 15),
            ("Stairs_piu_classic_rtl_4b8th", ["00001", "00010", "00100", "01000"], 2.0, "1/8", 15),
            ("Stairs_piu_classic_ltr_5n8th", ["01000", "00100", "00010", "00001"], 2.0, "1/8", 15),
            ("Stairs_piu_classic_rtl_5n8th", ["00010", "00100", "01000", "10000"], 2.0, "1/8", 15),
            ("Stairs_piu_sweep_ltr_8n16th", ["10000", "01000", "00100", "00010", "00001", "00010", "00100", "01000"], 2.0, "1/16", 16),
            ("Stairs_piu_sweep_rtl_8n16th", ["00001", "00010", "00100", "01000", "10000", "01000", "00100", "00010"], 2.0, "1/16", 16),
        ]
        for st_name, st_rows, st_dur, st_grid, st_meter in stair_templates:
            st_fp, st_mfp = AdaptedPattern.compute_fingerprints(st_rows)
            st_pat = AdaptedPattern(
                name=st_name,
                category="Stairs",
                meter=st_meter,
                grid=st_grid,
                duration_beats=st_dur,
                rows=st_rows,
                tags=["stair", "sweep", "piu-analysis"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=st_fp,
                mirror_fingerprint=st_mfp,
                nps=len(st_rows) / st_dur * 2.5
            )
            self.loaded_patterns.append(st_pat)
            self.category_counts["Stairs"] = self.category_counts.get("Stairs", 0) + 1

        # Bổ sung các chuỗi Runs 16th (8 nốt / 2.0 beat) chuẩn giải đấu PIU (S18-S23):
        # Trích xuất từ các chuỗi luân phiên chân mượt qua panel trung tâm 5 và 4 góc 7, 9, 1, 3
        canonical_run_seqs = [
            [0, 2, 1, 3, 4, 2, 3, 1],
            [3, 2, 4, 1, 0, 2, 1, 3],
            [4, 2, 3, 1, 0, 2, 1, 3],
            [1, 2, 0, 3, 4, 2, 3, 1],
            [1, 3, 2, 4, 0, 4, 2, 3],
            [4, 0, 2, 1, 3, 1, 2, 0],
            [0, 4, 2, 3, 1, 3, 2, 4],
            [3, 1, 2, 0, 4, 0, 2, 1],
            [2, 3, 1, 2, 4, 2, 3, 1],
            [0, 3, 2, 4, 1, 0, 2, 3],
            [3, 2, 4, 0, 1, 2, 4, 3],
            [4, 3, 2, 1, 0, 1, 2, 3],
            [0, 1, 2, 3, 4, 3, 2, 1],
            [1, 0, 2, 4, 3, 2, 4, 1],
            [4, 2, 1, 3, 2, 4, 0, 1],
            [3, 2, 0, 1, 2, 3, 4, 1],
            [1, 2, 4, 3, 2, 1, 0, 3],
            [0, 2, 3, 4, 2, 1, 0, 3],
            [4, 2, 1, 0, 2, 3, 4, 1],
            # Các chuỗi ĐẢO CHÂN (Twists & Crossovers) chuẩn giải đấu PIU qua 4 góc (1, 7, 9, 3):
            [0, 3, 2, 1, 4, 1, 2, 3],  # Full crossover twist
            [4, 1, 2, 3, 0, 3, 2, 1],  # Mirror crossover twist
            [0, 1, 3, 4, 3, 1, 0, 1],  # Corner sweep 4 góc (zero center)
            [4, 3, 1, 0, 1, 3, 4, 3],  # Mirror corner sweep
            [1, 3, 0, 3, 1, 3, 0, 3],  # Tri-step crossover candle
            [3, 1, 4, 1, 3, 1, 4, 1],  # Tri-step crossover candle mirror
            [1, 4, 2, 0, 3, 2, 1, 4],  # Crossover anchor
            [3, 0, 2, 4, 1, 2, 3, 0],  # Crossover anchor mirror
            [0, 1, 2, 4, 3, 2, 1, 0],  # S-curve sweep
            [4, 3, 2, 0, 1, 2, 3, 4],  # S-curve sweep mirror
        ]
        for r_idx, r_seq in enumerate(canonical_run_seqs):
            r_rows = []
            for p_idx in r_seq:
                row_str = ['0'] * 5
                row_str[p_idx] = '1'
                r_rows.append(''.join(row_str))
            r_fp, r_mfp = AdaptedPattern.compute_fingerprints(r_rows)
            r_pat = AdaptedPattern(
                name=f"Runs_piu_canonical_16th_{r_idx:02d}",
                category="Runs",
                meter=21,
                grid="1/16",
                duration_beats=2.0,
                rows=r_rows,
                tags=["runs", "stream", "canonical-piu", "meter=21", "grid=1/16"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=r_fp,
                mirror_fingerprint=r_mfp,
                nps=10.0,
                source_pack="PIU-Canonical",
                source_meter=21
            )
            self.loaded_patterns.append(r_pat)
            self.category_counts["Runs"] = self.category_counts.get("Runs", 0) + 1

        # Authentic pure forward stamina runs mined from 8,033 official PIU Pump-Single S15-S24 charts.
        # Isolated under category "MarathonRuns" so non-marathon / DDC modes are 100% unaffected.
        # Every sequence guarantees: 0 jacks, 0 double-steps, 0 crossovers (L in {0,1,2}, R in {2,3,4}),
        # 4-5 panel coverage, and max monotonic run == 2 (zero 3/4/5-panel staircases).
        marathon_run_16th_seqs = [
            [4, 1, 2, 0, 4, 2, 3, 0], [4, 2, 3, 0, 4, 1, 2, 0],
            [4, 1, 2, 0, 3, 2, 4, 0], [4, 0, 2, 1, 4, 0, 3, 2],
            [0, 4, 1, 2, 0, 4, 2, 3], [3, 2, 4, 0, 2, 1, 4, 0],
            [2, 3, 0, 4, 1, 2, 0, 4], [4, 0, 2, 0, 4, 2, 3, 0],
            [0, 3, 2, 4, 0, 2, 0, 4], [4, 2, 3, 0, 2, 1, 4, 0],
            [1, 2, 0, 4, 2, 3, 2, 4], [4, 0, 2, 1, 4, 0, 3, 0],
            [0, 2, 1, 4, 0, 3, 0, 4], [2, 0, 3, 2, 4, 0, 2, 1],
            [4, 2, 3, 2, 4, 0, 2, 1], [3, 0, 4, 1, 2, 0, 4, 2],
            [4, 0, 2, 1, 4, 2, 3, 0], [2, 0, 4, 2, 3, 0, 4, 1],
            [0, 2, 1, 4, 0, 4, 2, 3], [3, 2, 4, 0, 2, 1, 4, 2],
            [1, 4, 2, 3, 0, 4, 1, 2], [4, 0, 3, 0, 4, 1, 2, 0],
            [0, 4, 1, 2, 0, 4, 2, 4], [3, 2, 4, 0, 4, 1, 2, 0],
            [0, 3, 0, 4, 1, 2, 0, 4], [3, 2, 4, 0, 2, 0, 4, 2],
            [1, 2, 0, 3, 2, 4, 0, 2], [4, 0, 3, 2, 4, 1, 2, 0],
            [2, 3, 0, 4, 0, 2, 1, 4], [3, 2, 4, 1, 2, 0, 3, 2],
            [2, 0, 3, 2, 4, 1, 2, 0], [1, 2, 0, 2, 1, 3, 2, 4],
            # Signature Eurobeat Is Fantastic Nonstop Mix (S18) bottom+center stamina runs
            [0, 3, 2, 4, 0, 2, 1, 4], [0, 4, 2, 4, 0, 2, 1, 4],
            [4, 1, 2, 0, 4, 2, 4, 0], [0, 2, 0, 4, 2, 3, 0, 4],
            [0, 2, 1, 4, 0, 3, 2, 4], [0, 4, 1, 4, 0, 3, 2, 4],
            [4, 2, 3, 0, 4, 1, 4, 0], [2, 1, 4, 0, 3, 2, 4, 0],
            [4, 0, 2, 1, 2, 0, 3, 2], [0, 4, 1, 4, 0, 4, 2, 3],
            # Signature Gargoyle Full Song (S20) center-anchored 4-corner stamina runs
            [0, 3, 0, 2, 1, 4, 1, 2], [1, 2, 1, 4, 2, 3, 1, 2],
            [0, 3, 0, 2, 1, 3, 2, 4], [2, 1, 3, 1, 2, 0, 4, 2],
            [3, 2, 3, 0, 2, 1, 3, 2], [1, 2, 1, 4, 2, 3, 2, 4],
            [2, 1, 4, 2, 3, 2, 4, 1], [4, 0, 4, 2, 3, 1, 3, 2],
            [0, 3, 2, 3, 0, 2, 1, 3], [2, 4, 1, 4, 2, 3, 0, 3],
            [2, 4, 1, 4, 2, 3, 1, 2], [1, 4, 2, 3, 0, 3, 2, 4],
            [3, 2, 4, 2, 3, 1, 2, 0], [3, 2, 3, 0, 2, 1, 2, 0],
        ]
        for mr_idx, mr_seq in enumerate(marathon_run_16th_seqs):
            mr_rows = []
            for p_idx in mr_seq:
                row_str = ['0'] * 5
                row_str[p_idx] = '1'
                mr_rows.append(''.join(row_str))
            mr_fp, mr_mfp = AdaptedPattern.compute_fingerprints(mr_rows)
            mr_pat = AdaptedPattern(
                name=f"MarathonRuns_piu_16th_{mr_idx:02d}",
                category="MarathonRuns",
                meter=20,
                grid="1/16",
                duration_beats=2.0,
                rows=mr_rows,
                tags=["marathon_run", "runs", "stream", "forward_stamina", "grid=1/16"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=mr_fp,
                mirror_fingerprint=mr_mfp,
                nps=10.0,
                source_pack="PIU-Official-Stamina",
                source_meter=20
            )
            self.loaded_patterns.append(mr_pat)
            self.category_counts["MarathonRuns"] = self.category_counts.get("MarathonRuns", 0) + 1

        marathon_run_8th_seqs = [
            [0, 3, 2, 4], [1, 3, 2, 4], [1, 2, 0, 4], [0, 2, 1, 4],
            [0, 2, 1, 3], [3, 2, 4, 1], [0, 4, 2, 3], [1, 4, 2, 3],
            [0, 4, 1, 2], [2, 3, 0, 4], [3, 0, 4, 1], [0, 3, 1, 4],
            [2, 4, 1, 3], [1, 3, 0, 4], [1, 4, 0, 2], [3, 1, 4, 2],
            [4, 1, 3, 2], [2, 4, 0, 3], [4, 0, 3, 1], [2, 3, 1, 4],
        ]
        for mr8_idx, mr8_seq in enumerate(marathon_run_8th_seqs):
            mr8_rows = []
            for p_idx in mr8_seq:
                row_str = ['0'] * 5
                row_str[p_idx] = '1'
                mr8_rows.append(''.join(row_str))
            mr8_fp, mr8_mfp = AdaptedPattern.compute_fingerprints(mr8_rows)
            mr8_pat = AdaptedPattern(
                name=f"MarathonRuns_piu_8th_{mr8_idx:02d}",
                category="MarathonRuns",
                meter=14,
                grid="1/8",
                duration_beats=2.0,
                rows=mr8_rows,
                tags=["marathon_run", "runs", "forward_stamina", "grid=1/8"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=mr8_fp,
                mirror_fingerprint=mr8_mfp,
                nps=5.0,
                source_pack="PIU-Official-Stamina",
                source_meter=14
            )
            self.loaded_patterns.append(mr8_pat)
            self.category_counts["MarathonRuns"] = self.category_counts.get("MarathonRuns", 0) + 1

        # Bổ sung các mẫu Drill 2-panel chuẩn PIU (1/16, 8 nốt luân phiên 100%, 0 jack, 0 double-step)
        # Dùng cho các đoạn Drill Surge (DL-DR, UL-UR, DL-C, C-DR, UL-C, C-UR, 1-7-5-9 transitions)
        canonical_drill_seqs = [
            [0, 4, 0, 4, 0, 4, 0, 4],  # DL-DR
            [1, 3, 1, 3, 1, 3, 1, 3],  # UL-UR
            [0, 2, 0, 2, 0, 2, 0, 2],  # DL-C
            [4, 2, 4, 2, 4, 2, 4, 2],  # DR-C
            [1, 2, 1, 2, 1, 2, 1, 2],  # UL-C
            [3, 2, 3, 2, 3, 2, 3, 2],  # UR-C
            [0, 1, 0, 1, 0, 1, 0, 1],  # DL-UL footswitch/side drill
            [4, 3, 4, 3, 4, 3, 4, 3],  # DR-UR footswitch/side drill
            [0, 2, 0, 2, 0, 2, 3, 4],  # DL-C drill -> crossover exit!
            [4, 2, 4, 2, 4, 2, 1, 0],  # DR-C drill -> crossover exit!
            [1, 2, 1, 2, 1, 2, 4, 3],  # UL-C drill -> exit!
            [3, 2, 3, 2, 3, 2, 0, 1],  # UR-C drill -> exit!
        ]
        for d_idx, d_seq in enumerate(canonical_drill_seqs):
            d_rows = []
            for p_idx in d_seq:
                row_str = ['0'] * 5
                row_str[p_idx] = '1'
                d_rows.append(''.join(row_str))
            d_fp, d_mfp = AdaptedPattern.compute_fingerprints(d_rows)
            d_pat = AdaptedPattern(
                name=f"Drills_piu_canonical_16th_{d_idx:02d}",
                category="Drills",
                meter=18,
                grid="1/16",
                duration_beats=2.0,
                rows=d_rows,
                tags=["drills", "canonical-piu", "meter=18", "grid=1/16"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=d_fp,
                mirror_fingerprint=d_mfp,
                nps=10.0,
                source_pack="PIU-Canonical",
                source_meter=18
            )
            self.loaded_patterns.append(d_pat)
            self.category_counts["Drills"] = self.category_counts.get("Drills", 0) + 1

        # Bổ sung các mẫu TWIST / CROSSOVER 1/16 kinh điển chuẩn giải đấu Andamiro (S16-S23)
        canonical_twist_seqs = [
            [0, 3, 2, 1, 4, 1, 2, 3],  # Full crossover M-twist
            [4, 1, 2, 3, 0, 3, 2, 1],  # Mirror full crossover M-twist
            [1, 4, 2, 0, 3, 2, 1, 4],  # Side-twist anchor
            [3, 0, 2, 4, 1, 2, 3, 0],  # Mirror side-twist anchor
            [0, 1, 3, 4, 3, 1, 0, 2],  # 4-corner back-twist
            [4, 3, 1, 0, 1, 3, 4, 2],  # Mirror 4-corner back-twist
            [0, 2, 3, 1, 2, 4, 3, 1],  # Deep crossover snake
            [4, 2, 1, 3, 2, 0, 1, 3],  # Mirror deep crossover snake
        ]
        for tw_idx, tw_seq in enumerate(canonical_twist_seqs):
            tw_rows = []
            for p_idx in tw_seq:
                row_str = ['0'] * 5
                row_str[p_idx] = '1'
                tw_rows.append(''.join(row_str))
            tw_fp, tw_mfp = AdaptedPattern.compute_fingerprints(tw_rows)
            tw_pat = AdaptedPattern(
                name=f"Twists_piu_canonical_16th_{tw_idx:02d}",
                category="Twists",
                meter=18,
                grid="1/16",
                duration_beats=2.0,
                rows=tw_rows,
                tags=["twists", "crossover", "canonical-piu", "meter=18", "grid=1/16"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=tw_fp,
                mirror_fingerprint=tw_mfp,
                nps=9.5,
                source_pack="PIU-Canonical",
                source_meter=18
            )
            self.loaded_patterns.append(tw_pat)
            self.category_counts["Twists"] = self.category_counts.get("Twists", 0) + 1

        # Bổ sung các mẫu BRACKET RUN 1/8 và 1/16 chuẩn giải phẫu PIU S18+ (gót-mũi chân cực êm, 0 DS)
        canonical_bracket_templates = [
            ("Brackets_piu_run_8th_L1", ["10100", "00001", "01100", "00010"], 2.0, "1/8", 18),
            ("Brackets_piu_run_8th_R1", ["00101", "10000", "00110", "01000"], 2.0, "1/8", 18),
            ("Brackets_piu_run_8th_alt1", ["10100", "00101", "01100", "00110"], 2.0, "1/8", 19),
            ("Brackets_piu_run_8th_alt2", ["00101", "10100", "00110", "01100"], 2.0, "1/8", 19),
            ("Brackets_piu_stream_16th_L1", ["10100", "00010", "01000", "00001", "10100", "00010", "00100", "00001"], 2.0, "1/16", 19),
            ("Brackets_piu_stream_16th_R1", ["00101", "01000", "00010", "10000", "00101", "01000", "00100", "10000"], 2.0, "1/16", 19),
            ("Brackets_piu_burst_16th_L2", ["01100", "00001", "10000", "00010", "00101", "01000", "00010", "10000"], 2.0, "1/16", 18),
            ("Brackets_piu_burst_16th_R2", ["00110", "10000", "00001", "01000", "10100", "00010", "01000", "00001"], 2.0, "1/16", 18),
        ]
        for br_name, br_rows, br_dur, br_grid, br_meter in canonical_bracket_templates:
            br_fp, br_mfp = AdaptedPattern.compute_fingerprints(br_rows)
            br_pat = AdaptedPattern(
                name=br_name,
                category="Brackets",
                meter=br_meter,
                grid=br_grid,
                duration_beats=br_dur,
                rows=br_rows,
                tags=["brackets", "canonical-piu", f"meter={br_meter}", f"grid={br_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=True,
                has_brackets=True,
                fingerprint=br_fp,
                mirror_fingerprint=br_mfp,
                nps=len(br_rows) / br_dur * 2.5,
                source_pack="PIU-Canonical",
                source_meter=br_meter
            )
            self.loaded_patterns.append(br_pat)
            self.category_counts["Brackets"] = self.category_counts.get("Brackets", 0) + 1

        # Bổ sung các mẫu HOLD STREAM chuẩn Andamiro (1 chân giữ Hold nghỉ, chân kia đi bước 1/4 hoặc 1/8)
        # Các mẫu 4.0 beat (1/4) đảm bảo dt >= 0.25s ở mọi BPM (kể cả 190–240 BPM S23!), cực êm để hồi sức!
        canonical_holdstream_templates = [
            ("HoldStream_piu_4b_L_DL_qtr", ["20000", "00100", "00010", "30001"], 4.0, "1/4", 15),
            ("HoldStream_piu_4b_R_DR_qtr", ["00002", "00100", "01000", "10003"], 4.0, "1/4", 15),
            ("HoldStream_piu_4b_L_UL_qtr", ["02000", "00100", "00001", "03010"], 4.0, "1/4", 16),
            ("HoldStream_piu_4b_R_UR_qtr", ["00020", "00100", "10000", "01030"], 4.0, "1/4", 16),
            ("HoldStream_piu_4b_L_CTR_qtr", ["00200", "00010", "00001", "00310"], 4.0, "1/4", 16),
            ("HoldStream_piu_4b_R_CTR_qtr", ["00200", "01000", "10000", "01300"], 4.0, "1/4", 16),
            ("HoldStream_piu_2b_L_DL_8th", ["20000", "00100", "00010", "30001"], 2.0, "1/8", 16),
            ("HoldStream_piu_2b_R_DR_8th", ["00002", "00100", "01000", "10003"], 2.0, "1/8", 16),
            ("HoldStream_piu_2b_L_UL_8th", ["02000", "00100", "00001", "03010"], 2.0, "1/8", 17),
            ("HoldStream_piu_2b_R_UR_8th", ["00020", "00100", "10000", "01030"], 2.0, "1/8", 17),
            ("HoldStream_piu_2b_alt_LR_16th", ["20000", "30000", "00200", "00300", "00020", "00030", "02000", "03000"], 2.0, "1/16", 18),
            ("HoldStream_piu_2b_alt_RL_16th", ["00002", "00003", "00200", "00300", "02000", "03000", "00020", "00030"], 2.0, "1/16", 18),
        ]
        # Hold NGHỈ DÀI (~3.0–3.5 beat) phân tầng rõ theo cấp độ:
        # - S15–S17 (longrest_qtr): 1 chân giữ Hold dài 3.5 beat + chân kia dậm 1/4 (~4 nốt/khuôn)
        # - S18–S20 (longrest_mid): 1 chân giữ Hold dài 3.5 beat + chân kia dậm 1/8 thưa (~6 nốt/khuôn)
        # - S21–S23 (longrest_boss): 1 chân giữ Hold dài 3.5 beat + chân kia dậm 1/8 liên tục (~7–8 nốt/khuôn, nghỉ kiểu Boss!)
        long_rest_bases = [
            ("L_DL", ["20000", "00000", "00100", "00000", "00001", "00000", "00010", "30000"]),
            ("R_DR", ["00002", "00000", "00100", "00000", "10000", "00000", "01000", "00003"]),
            ("L_UL", ["02000", "00000", "00100", "00000", "00010", "00000", "00001", "03000"]),
            ("R_UR", ["00020", "00000", "00100", "00000", "01000", "00000", "10000", "00030"]),
            # Biến thể có nhịp trễ đầu khuôn (Hold mở ở 0.5 beat) để nối mượt sau nốt cuối của đoạn dồn trước đó
            ("L_DL_lead", ["00000", "20000", "00000", "00100", "00000", "00001", "00000", "30000"]),
            ("R_DR_lead", ["00000", "00002", "00000", "00100", "00000", "10000", "00000", "00003"]),
            ("L_UL_lead", ["00000", "02000", "00000", "00100", "00000", "00010", "00000", "03000"]),
            ("R_UR_lead", ["00000", "00020", "00000", "00100", "00000", "01000", "00000", "00030"]),
        ]
        for lr_tag, lr_rows_base in long_rest_bases:
            canonical_holdstream_templates.append(
                (f"HoldStream_piu_4b_longrest_{lr_tag}_m15", list(lr_rows_base), 4.0, "1/8", 16)
            )

        mid_rest_bases = [
            ("L_DL", ["20000", "00100", "00010", "00000", "00001", "00100", "00010", "30000"]),
            ("R_DR", ["00002", "00100", "01000", "00000", "10000", "00100", "01000", "00003"]),
            ("L_UL", ["02000", "00100", "00001", "00000", "00010", "00100", "00001", "03000"]),
            ("R_UR", ["00020", "00100", "10000", "00000", "01000", "00100", "10000", "00030"]),
            ("L_DL_lead", ["00000", "20000", "00100", "00010", "00000", "00001", "00100", "30000"]),
            ("R_DR_lead", ["00000", "00002", "00100", "01000", "00000", "10000", "00100", "00003"]),
        ]
        for mr_tag, mr_rows_base in mid_rest_bases:
            canonical_holdstream_templates.append(
                (f"HoldStream_piu_4b_midrest_{mr_tag}_m19", list(mr_rows_base), 4.0, "1/8", 19)
            )

        boss_rest_bases = [
            ("L_DL", ["20000", "00100", "00010", "00001", "00100", "00010", "00001", "30000"]),
            ("R_DR", ["00002", "00100", "01000", "10000", "00100", "01000", "10000", "00003"]),
            ("L_UL", ["02000", "00100", "00001", "00010", "00100", "00001", "00010", "03000"]),
            ("R_UR", ["00020", "00100", "10000", "01000", "00100", "10000", "01000", "00030"]),
            ("L_CTR", ["00200", "00010", "00001", "00010", "00001", "00010", "00001", "00300"]),
            ("R_CTR", ["00200", "01000", "10000", "01000", "10000", "01000", "10000", "00300"]),
            ("SW_LR", ["20000", "00100", "00010", "30001", "00002", "00100", "01000", "10003"]),
            ("SW_RL", ["00002", "00100", "01000", "10003", "20000", "00100", "00010", "30001"]),
            ("L_DL_lead", ["00000", "20000", "00100", "00010", "00001", "00100", "00010", "30000"]),
            ("R_DR_lead", ["00000", "00002", "00100", "01000", "10000", "00100", "01000", "00003"]),
        ]
        for br_tag, br_rows_base in boss_rest_bases:
            canonical_holdstream_templates.append(
                (f"HoldStream_piu_4b_bossrest_{br_tag}_m21", list(br_rows_base), 4.0, "1/8", 21)
            )

        # ĐẶC SẢN S22–S23: THI THOẢNG ĐIỂM XUYẾT 1–2 CÚ BẤM BRACKET 2 NÚT (1 CHÂN) XEN BƯỚC ĐƠN DƯỚI CÂY HOLD 1 NÚT!
        # Lưu ý: Cây Hold LUÔN chỉ 1 nút (không tạo Hold 2 nút chân), 2 nút chỉ là 2 nút BẤM xen kẽ tự nhiên!
        boss_bracket_hold_templates = [
            # 4.0 beat: 1 chân giữ Hold 1 nút + chân kia đi bước 1 nút đơn, điểm xuyết 1–2 cú bấm 2 nút (Bracket Tap) trên phách nhấn!
            ("HoldStream_piu_4b_bossbrk_L_DL",      ["20000", "00100", "00010", "00101", "00010", "00001", "00110", "30000"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_R_DR",      ["00002", "00100", "01000", "10100", "01000", "10000", "01100", "00003"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_L_UL",      ["02000", "00100", "00001", "00110", "00001", "00010", "00101", "03000"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_R_UR",      ["00020", "00100", "10000", "01100", "10000", "01000", "10100", "00030"], 4.0, "1/8", 22),
            # Biến thể 1 cú nhấn 2 nút ở giữa khuôn (rất tự nhiên & gọn chân)
            ("HoldStream_piu_4b_bossbrk_L_DL_acc",  ["20000", "00100", "00010", "00001", "00101", "00010", "00001", "30000"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_R_DR_acc",  ["00002", "00100", "01000", "10000", "10100", "01000", "10000", "00003"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_L_UL_acc",  ["02000", "00100", "00001", "00010", "00110", "00001", "00010", "03000"], 4.0, "1/8", 23),
            ("HoldStream_piu_4b_bossbrk_R_UR_acc",  ["00020", "00100", "10000", "01000", "01100", "10000", "01000", "00030"], 4.0, "1/8", 23),
            # Đổi chân Hold trái <-> phải giữa khuôn kèm 1 cú bấm 2 nút nhấn phách
            ("HoldStream_piu_4b_bossbrk_SW_LR",     ["20000", "00101", "00010", "30000", "00002", "00100", "01000", "00003"], 4.0, "1/8", 22),
            ("HoldStream_piu_4b_bossbrk_SW_RL",     ["00002", "10100", "01000", "00003", "20000", "00100", "00010", "30000"], 4.0, "1/8", 22),
            # Bản 2.0 beat cho điểm nhấn Hold-Stream Climax S22–S23
            ("HoldStream_piu_2b_bossbrk_L_DL",      ["20000", "00101", "00010", "30000"], 2.0, "1/8", 22),
            ("HoldStream_piu_2b_bossbrk_R_DR",      ["00002", "10100", "01000", "00003"], 2.0, "1/8", 22),
            ("HoldStream_piu_2b_bossbrk_L_UL",      ["02000", "00110", "00001", "03000"], 2.0, "1/8", 23),
            ("HoldStream_piu_2b_bossbrk_R_UR",      ["00020", "01100", "10000", "00030"], 2.0, "1/8", 23),
        ]

        # ĐẶC SẢN IMAGINATION S15–S23: DẢI CÂY HOLD ĐI CHÂN NỐI TIẾP (SEQUENTIAL WALKING HOLD-RUN) & HOLD-INTO-1/16-SPAM!
        # Chuẩn bài mẫu Imagination (SHK): MỖI LÚC CHỈ 1 CHÂN GIỮ HOLD, nhả đuôi '3' ĐÚNG NGAY LÚC chân đối diện dậm cây Hold '2' kế tiếp
        # hoặc bung cụm 1/16 chéo chân — tạo dải cây dài uốn lượn tự nhiên qua 5 nút, đa dạng không lặp 1 kiểu!
        crossover_hold_walk_templates = [
            # 1) 4.0 beat Imagination Continuous Walking Hold-Ribbon (1/8 nối tiếp mượt qua 5 nút + vắt chéo 90-180°!)
            ("Imagination_4b_walk_LR1",     ["20000", "30200", "00320", "02030", "03200", "00302", "20003", "30000"], 4.0, "1/8", 16),
            ("Imagination_4b_walk_RL1",     ["00002", "00203", "02300", "03020", "00230", "20300", "30002", "00003"], 4.0, "1/8", 16),
            ("Imagination_4b_walk_diag1",   ["02000", "03002", "20003", "30020", "00230", "02300", "03002", "00003"], 4.0, "1/8", 17),
            ("Imagination_4b_walk_diag2",   ["00020", "20030", "30002", "02003", "03200", "00320", "20030", "30000"], 4.0, "1/8", 17),
            # 2) 4.0 beat Long Sustained Chained Holds (1.0 beat/cây nối đuôi chân Trái <-> Phải, giống 1:55-2:00 của Imagination!)
            ("Imagination_4b_long_LR",      ["20000", "00000", "30020", "00000", "02030", "00000", "03002", "00003"], 4.0, "1/8", 15),
            ("Imagination_4b_long_RL",      ["00002", "00000", "02003", "00000", "03020", "00000", "20030", "30000"], 4.0, "1/8", 15),
            # 3) 4.0 beat Hold-Into-1/16-Spam Hybrid (Cây Hold 1.0b -> bung 4 nốt 1/16 chéo chân -> Cây Hold 1.0b bên kia -> bung 1/16!)
            ("Imagination_4b_holdspam_LR",  [
                "02000", "00000", "00000", "00000", "03100", "00010", "01000", "00100",
                "00002", "00000", "00000", "00000", "10003", "00100", "00010", "01000"
            ], 4.0, "1/16", 20),
            ("Imagination_4b_holdspam_RL",  [
                "00020", "00000", "00000", "00000", "00130", "01000", "00010", "00100",
                "20000", "00000", "00000", "00000", "30001", "00100", "01000", "00010"
            ], 4.0, "1/16", 20),
            # 4) 2.0 beat Imagination Sequential Walking Hold (ghép trực tiếp với ("1/16", 2.0) thành Spam 1/16 <-> Dải Hold!)
            ("Imagination_2b_walk_LR",      ["20000", "30200", "00320", "00031"], 2.0, "1/8", 16),
            ("Imagination_2b_walk_RL",      ["00002", "00203", "02300", "13000"], 2.0, "1/8", 16),
            ("Imagination_2b_walk_UL",      ["02000", "03200", "00320", "00031"], 2.0, "1/8", 17),
            ("Imagination_2b_walk_UR",      ["00020", "00230", "02300", "13000"], 2.0, "1/8", 17),
            # 5) 2 mẫu 3-hold chồng hiếm hoi (chỉ điểm xuyết thi thoảng 1-2 lần ở S20+, không lặp cả bài!)
            ("HoldWalk_piu_2b_overlap3_LR", ["20000", "00200", "30020", "00331"], 2.0, "1/8", 21),
            ("HoldWalk_piu_2b_overlap3_RL", ["00002", "00200", "02003", "13300"], 2.0, "1/8", 21),
        ]
        for hs_name, hs_rows, hs_dur, hs_grid, hs_meter in canonical_holdstream_templates:
            hs_fp, hs_mfp = AdaptedPattern.compute_fingerprints(hs_rows)
            hs_pat = AdaptedPattern(
                name=hs_name,
                category="HoldStreams",
                meter=hs_meter,
                grid=hs_grid,
                duration_beats=hs_dur,
                rows=hs_rows,
                tags=["hold_stream", "canonical-piu", f"meter={hs_meter}", f"grid={hs_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=True,
                has_jumps=False,
                has_brackets=False,
                fingerprint=hs_fp,
                mirror_fingerprint=hs_mfp,
                nps=len(hs_rows) / hs_dur * 2.5,
                source_pack="PIU-Canonical",
                source_meter=hs_meter
            )
            self.loaded_patterns.append(hs_pat)
            self.category_counts["HoldStreams"] = self.category_counts.get("HoldStreams", 0) + 1

        for hs_name, hs_rows, hs_dur, hs_grid, hs_meter in boss_bracket_hold_templates:
            hs_fp, hs_mfp = AdaptedPattern.compute_fingerprints(hs_rows)
            hs_pat = AdaptedPattern(
                name=hs_name,
                category="HoldStreams",
                meter=hs_meter,
                grid=hs_grid,
                duration_beats=hs_dur,
                rows=hs_rows,
                tags=["hold_stream", "boss_bracket_hold", "canonical-piu", f"meter={hs_meter}", f"grid={hs_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=True,
                has_jumps=True,
                has_brackets=True,
                fingerprint=hs_fp,
                mirror_fingerprint=hs_mfp,
                nps=sum(r.count("1") + r.count("2") for r in hs_rows) / hs_dur * 2.5,
                source_pack="PIU-Canonical",
                source_meter=hs_meter
            )
            self.loaded_patterns.append(hs_pat)
            self.category_counts["HoldStreams"] = self.category_counts.get("HoldStreams", 0) + 1

        for hw_name, hw_rows, hw_dur, hw_grid, hw_meter in crossover_hold_walk_templates:
            hw_fp, hw_mfp = AdaptedPattern.compute_fingerprints(hw_rows)
            hw_pat = AdaptedPattern(
                name=hw_name,
                category="HoldStreams",
                meter=hw_meter,
                grid=hw_grid,
                duration_beats=hw_dur,
                rows=hw_rows,
                tags=["hold_stream", "crossover_hold_walk", "canonical-piu", f"meter={hw_meter}", f"grid={hw_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=True,
                has_jumps=False,
                has_brackets=False,
                fingerprint=hw_fp,
                mirror_fingerprint=hw_mfp,
                nps=sum(r.count("1") + r.count("2") for r in hw_rows) / hw_dur * 2.5,
                source_pack="PIU-Canonical",
                source_meter=hw_meter
            )
            self.loaded_patterns.append(hw_pat)
            self.category_counts["HoldStreams"] = self.category_counts.get("HoldStreams", 0) + 1
        # (2 đỏ UL+UR, chéo DL+UR, chéo UL+DR, 2 bên DL+UL / UR+DR, góc+vàng giữa, và 2 xanh DL+DR)
        # Các mẫu cạnh/góc+giữa luôn kết bằng hàng nghỉ "00000" (dt = 1.0 beat > 0.28s) để 0% seam double-step!
        canonical_cadence_jumps = [
            # 2 Đỏ trên (UL+UR = 01010)
            ("Jumps_piu_cadence_red_1",  ["10000", "00100", "00001", "01010"], 2.0, "1/8", 14),
            ("Jumps_piu_cadence_red_2",  ["00001", "00100", "01010", "00000"], 2.0, "1/8", 13),
            # Chéo Xanh trái + Đỏ phải (DL+UR = 10010)
            ("Jumps_piu_cadence_dg1_1",  ["01000", "00100", "00001", "10010"], 2.0, "1/8", 14),
            ("Jumps_piu_cadence_dg1_2",  ["00100", "00001", "10010", "00000"], 2.0, "1/8", 14),
            # Chéo Đỏ trái + Xanh phải (UL+DR = 01001)
            ("Jumps_piu_cadence_dg2_1",  ["00010", "00100", "10000", "01001"], 2.0, "1/8", 14),
            ("Jumps_piu_cadence_dg2_2",  ["00100", "10000", "01001", "00000"], 2.0, "1/8", 14),
            # 2 Bên Trái (DL+UL = 11000) & 2 Bên Phải (UR+DR = 00011) — có nhịp nghỉ sau Jump cho xoay hông sạch
            ("Jumps_piu_cadence_sideL",  ["00001", "00100", "11000", "00000"], 2.0, "1/8", 15),
            ("Jumps_piu_cadence_sideR",  ["10000", "00100", "00011", "00000"], 2.0, "1/8", 15),
            # 2 Xanh dưới (DL+DR = 10001) — chỉ giữ 2 mẫu để cân bằng, không áp đảo!
            ("Jumps_piu_cadence_blu_1",  ["01000", "00100", "00010", "10001"], 2.0, "1/8", 14),
            ("Jumps_piu_cadence_blu_2",  ["01000", "00010", "10001", "00000"], 2.0, "1/8", 13),
            # Góc dưới + Vàng giữa (DL+C, C+DR) & Góc trên + Vàng giữa (UL+C, C+UR) — kết bằng nghỉ 0.5b
            ("Jumps_piu_cadence_ctrDL",  ["00010", "00001", "10100", "00000"], 2.0, "1/8", 15),
            ("Jumps_piu_cadence_ctrDR",  ["01000", "10000", "00101", "00000"], 2.0, "1/8", 15),
            ("Jumps_piu_cadence_ctrUL",  ["00001", "00010", "01100", "00000"], 2.0, "1/8", 15),
            ("Jumps_piu_cadence_ctrUR",  ["10000", "01000", "00110", "00000"], 2.0, "1/8", 15),
            # Câu nhấn "la-ta-ta ... TÁ - TÀ!" đổi hình Jump giữa 2 cú nảy (KHÔNG lặp 2 xanh!)
            ("Jumps_piu_sync_dg_pair",   ["00100", "00000", "01000", "00001", "10010", "00000", "01001", "00000"], 2.0, "1/16", 15),
            ("Jumps_piu_sync_red_blu",   ["10000", "00000", "00100", "00010", "01010", "00000", "10001", "00000"], 2.0, "1/16", 16),
        ]
        for jmp_name, jmp_rows, jmp_dur, jmp_grid, jmp_meter in canonical_cadence_jumps:
            jmp_fp, jmp_mfp = AdaptedPattern.compute_fingerprints(jmp_rows)
            jmp_pat = AdaptedPattern(
                name=jmp_name,
                category="Jumps",
                meter=jmp_meter,
                grid=jmp_grid,
                duration_beats=jmp_dur,
                rows=jmp_rows,
                tags=["jumps", "cadence", "canonical-piu", f"meter={jmp_meter}", f"grid={jmp_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=True,
                has_brackets=False,
                fingerprint=jmp_fp,
                mirror_fingerprint=jmp_mfp,
                nps=len(jmp_rows) / jmp_dur * 2.5,
                source_pack="PIU-Canonical",
                source_meter=jmp_meter
            )
            self.loaded_patterns.append(jmp_pat)
            self.category_counts["Jumps"] = self.category_counts.get("Jumps", 0) + 1

        # Bổ sung 12 mẫu 1/4 thuần (không Jump, không Twist, luân phiên L/R chuẩn S8-S12)
        # và 12 mẫu 1/8 thuần mượt (Forward-Facing, đa dạng panel) để S8-S14 KHÔNG BAO GIỜ thiếu bước chạy đơn sạch!
        canonical_low_mid_runs = [
            # --- 1/4 thuần (2.0 beat = 2 nốt & 4.0 beat = 4 nốt) ---
            ("Runs_piu_qtr_2b_1",  ["10000", "00001"], 2.0, "1/4", 8),
            ("Runs_piu_qtr_2b_2",  ["01000", "00010"], 2.0, "1/4", 8),
            ("Runs_piu_qtr_2b_3",  ["10000", "00100"], 2.0, "1/4", 8),
            ("Runs_piu_qtr_2b_4",  ["00100", "00001"], 2.0, "1/4", 8),
            ("Runs_piu_qtr_2b_5",  ["01000", "00100"], 2.0, "1/4", 9),
            ("Runs_piu_qtr_2b_6",  ["00100", "00010"], 2.0, "1/4", 9),
            ("Runs_piu_qtr_4b_1",  ["10000", "00001", "01000", "00010"], 4.0, "1/4", 8),
            ("Runs_piu_qtr_4b_2",  ["01000", "00100", "00010", "00100"], 4.0, "1/4", 8),
            ("Runs_piu_qtr_4b_3",  ["10000", "00100", "00001", "00100"], 4.0, "1/4", 8),
            ("Runs_piu_qtr_4b_4",  ["01000", "00001", "10000", "00010"], 4.0, "1/4", 9),
            ("Runs_piu_qtr_4b_5",  ["10000", "00010", "00100", "00001"], 4.0, "1/4", 9),
            ("Runs_piu_qtr_4b_6",  ["00100", "00010", "01000", "00001"], 4.0, "1/4", 10),
            # --- 1/8 thuần mượt (2.0 beat = 4 nốt & 4.0 beat = 8 nốt, thẳng người L/R chuẩn S10-S15) ---
            ("Runs_piu_8th_2b_1",  ["10000", "00100", "01000", "00010"], 2.0, "1/8", 11),
            ("Runs_piu_8th_2b_2",  ["01000", "00100", "00001", "00010"], 2.0, "1/8", 11),
            ("Runs_piu_8th_2b_3",  ["10000", "00010", "01000", "00001"], 2.0, "1/8", 11),
            ("Runs_piu_8th_2b_4",  ["01000", "00001", "00100", "00010"], 2.0, "1/8", 12),
            ("Runs_piu_8th_2b_5",  ["10000", "00100", "00001", "00100"], 2.0, "1/8", 10),
            ("Runs_piu_8th_2b_6",  ["01000", "00100", "00010", "00100"], 2.0, "1/8", 10),
            ("Runs_piu_8th_2b_7",  ["10000", "00001", "01000", "00100"], 2.0, "1/8", 12),
            ("Runs_piu_8th_2b_8",  ["00100", "00001", "01000", "00010"], 2.0, "1/8", 12),
            ("Runs_piu_8th_4b_1",  ["10000", "00100", "00010", "01000", "00100", "00001", "01000", "00010"], 4.0, "1/8", 12),
            ("Runs_piu_8th_4b_2",  ["01000", "00010", "00100", "00001", "10000", "00100", "00010", "01000"], 4.0, "1/8", 12),
            ("Runs_piu_8th_4b_3",  ["10000", "00001", "00100", "00010", "01000", "00001", "00100", "01000"], 4.0, "1/8", 13),
            ("Runs_piu_8th_4b_4",  ["01000", "00100", "00001", "00100", "10000", "00100", "00010", "00100"], 4.0, "1/8", 11),
        ]
        for lr_name, lr_rows, lr_dur, lr_grid, lr_meter in canonical_low_mid_runs:
            lr_fp, lr_mfp = AdaptedPattern.compute_fingerprints(lr_rows)
            lr_pat = AdaptedPattern(
                name=lr_name,
                category="Runs",
                meter=lr_meter,
                grid=lr_grid,
                duration_beats=lr_dur,
                rows=lr_rows,
                tags=["runs", "clean-flow", "canonical-piu", f"meter={lr_meter}", f"grid={lr_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=False,
                has_jumps=False,
                has_brackets=False,
                fingerprint=lr_fp,
                mirror_fingerprint=lr_mfp,
                nps=len(lr_rows) / lr_dur * 2.3,
                source_pack="PIU-Canonical",
                source_meter=lr_meter,
            )
            self.loaded_patterns.append(lr_pat)
            self.category_counts["Runs"] = self.category_counts.get("Runs", 0) + 1

        # Bổ sung BỘ MOTIF CHUẨN STEPMAKER PIU (Staircase Sweep, Smooth Twist 0-2-3-1-2-4, Bracket/Triplet, Center Anchor Tap-Hold, Drop-Impact Jump):
        # 100% luân phiên chân L/R tự nhiên qua trục Center (2), 0 Double-Step nội bộ, 0 vặn ngược khớp!
        canonical_stepmaker_motifs = [
            # 1. Staircase / Sweep (0-1-2-3-4 & 4-3-2-1-0) đủ 3 lưới 1/4, 1/8, 1/16
            ("Stairs_motif_qtr_L2R",       "Stairs",      ["10000", "00100", "00010", "00001"], 4.0, "1/4", 9,  False, False, False, ["motif", "staircase"]),
            ("Stairs_motif_qtr_R2L",       "Stairs",      ["00001", "00100", "01000", "10000"], 4.0, "1/4", 9,  False, False, False, ["motif", "staircase"]),
            ("Stairs_motif_sweep_8th_L2R", "Stairs",      ["10000", "01000", "00100", "00010", "00001", "00010", "00100", "01000"], 4.0, "1/8", 13, False, False, False, ["motif", "staircase"]),
            ("Stairs_motif_sweep_8th_R2L", "Stairs",      ["00001", "00010", "00100", "01000", "10000", "01000", "00100", "00010"], 4.0, "1/8", 13, False, False, False, ["motif", "staircase"]),
            # 2. Smooth Twist (0-2-3-1-2-4 & 4-2-1-3-2-0, M-Run, W-Run, Pendulum)
            ("Twists_motif_0231_2b8th",    "Twists",      ["10000", "00100", "00010", "01000"], 2.0, "1/8", 14, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_4213_2b8th",    "Twists",      ["00001", "00100", "01000", "00010"], 2.0, "1/8", 14, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_023124_4b8th",  "Twists",      ["10000", "00100", "00010", "01000", "00100", "00001", "00100", "00010"], 4.0, "1/8", 15, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_421320_4b8th",  "Twists",      ["00001", "00100", "01000", "00010", "00100", "10000", "00100", "01000"], 4.0, "1/8", 15, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_023124_16th",   "Twists",      ["10000", "00100", "00010", "01000", "00100", "00001", "00100", "00010"], 2.0, "1/16", 16, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_421320_16th",   "Twists",      ["00001", "00100", "01000", "00010", "00100", "10000", "00100", "01000"], 2.0, "1/16", 16, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_wrun_16th",     "Twists",      ["01000", "10000", "00100", "00001", "00010", "00100", "10000", "01000"], 2.0, "1/16", 17, False, False, False, ["motif", "smooth_twist"]),
            ("Twists_motif_pendulum_16th", "Twists",      ["01000", "00100", "00010", "00100", "00001", "00100", "10000", "00100"], 2.0, "1/16", 16, False, False, False, ["motif", "smooth_twist"]),
            # 3. Bracket Accents chuẩn thảm Pump thật (chỉ 4 cặp chạm góc qua nút tâm: 0+2, 1+2, 2+3, 2+4 — CẤM 0+1 / 3+4!)
            ("Brackets_motif_02_16th",     "Brackets",    ["10100", "00010", "01000", "00001", "01100", "00010", "10000", "00001"], 2.0, "1/16", 18, False, True, True, ["motif", "brackets", "drop_impact"]),
            ("Brackets_motif_24_16th",     "Brackets",    ["00101", "01000", "00010", "10000", "00110", "01000", "00001", "10000"], 2.0, "1/16", 18, False, True, True, ["motif", "brackets", "drop_impact"]),
            ("Brackets_motif_12_23_16th",  "Brackets",    ["01100", "00001", "10000", "00110", "10000", "00010", "01000", "00001"], 2.0, "1/16", 19, False, True, True, ["motif", "brackets", "drop_impact"]),
            ("Brackets_motif_triple_drop", "Brackets",    ["10100", "00000", "01000", "00100", "00010", "00100", "10000", "00001"], 2.0, "1/16", 20, False, True, True, ["motif", "brackets", "drop_impact"]),
            # 4. Center Anchor & Tap-Hold + Mid-Level Long Hold-Stream / Walking Hold-Run (S10–S16+)
            ("HoldStream_motif_ctr_L_8th", "HoldStreams", ["00200", "10000", "01000", "10300"], 2.0, "1/8", 13, True, False, False, ["motif", "hold_stream", "center_anchor"]),
            ("HoldStream_motif_ctr_R_8th", "HoldStreams", ["00200", "00001", "00010", "00301"], 2.0, "1/8", 13, True, False, False, ["motif", "hold_stream", "center_anchor"]),
            ("HoldStream_motif_ctr_xL_8th","HoldStreams", ["00200", "01000", "10000", "01300"], 2.0, "1/8", 15, True, False, False, ["motif", "hold_stream", "center_anchor"]),
            ("HoldStream_motif_ctr_xR_8th","HoldStreams", ["00200", "00010", "00001", "00310"], 2.0, "1/8", 15, True, False, False, ["motif", "hold_stream", "center_anchor"]),
            # 4b. Walking Hold-Long Streams (nối chân 1 chân giữ 1 chân bước cực mượt chuẩn PIU S10–S16!)
            ("HoldLong_walk_4b_fwd_L",     "HoldStreams", ["20000", "00000", "30200", "00000", "02300", "00000", "03020", "00030"], 4.0, "1/8", 10, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_walk_4b_fwd_R",     "HoldStreams", ["00002", "00000", "00203", "00000", "00320", "00000", "02030", "03000"], 4.0, "1/8", 10, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_walk_4b_tw_L",      "HoldStreams", ["20000", "00000", "30020", "00000", "00230", "00000", "00302", "00003"], 4.0, "1/8", 12, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_walk_4b_tw_R",      "HoldStreams", ["00002", "00000", "02003", "00000", "03200", "00000", "20300", "30000"], 4.0, "1/8", 12, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_walk_2b_L",         "HoldStreams", ["20000", "30200", "02300", "03000"], 2.0, "1/8", 11, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_walk_2b_R",         "HoldStreams", ["00002", "00203", "00320", "00030"], 2.0, "1/8", 11, True, False, False, ["motif", "hold_stream", "hold_walk"]),
            ("HoldLong_tap_2b_L",          "HoldStreams", ["20000", "00100", "00010", "30001"], 2.0, "1/8", 12, True, False, False, ["motif", "hold_stream"]),
            ("HoldLong_tap_2b_R",          "HoldStreams", ["00002", "00100", "01000", "10003"], 2.0, "1/8", 12, True, False, False, ["motif", "hold_stream"]),
            # 5. Drop-Impact Openers: Phách 0 nổ Jump 2 chân -> bung thẳng luồng chạy 1/8 (S12-S14) hoặc 1/16 (S15-S17)!
            ("DropImpact_jmp_8th_red",     "Jumps",       ["01010", "10000", "00100", "00001"], 2.0, "1/8", 12, False, True, False, ["motif", "drop_impact", "drop_8th"]),
            ("DropImpact_jmp_8th_dg1",     "Jumps",       ["10010", "01000", "00100", "00001"], 2.0, "1/8", 12, False, True, False, ["motif", "drop_impact", "drop_8th"]),
            ("DropImpact_jmp_8th_dg2",     "Jumps",       ["01001", "00010", "00100", "10000"], 2.0, "1/8", 12, False, True, False, ["motif", "drop_impact", "drop_8th"]),
            ("DropImpact_jmp_8th_blu",     "Jumps",       ["10001", "01000", "00100", "00010"], 2.0, "1/8", 12, False, True, False, ["motif", "drop_impact", "drop_8th"]),
            ("DropImpact_jmp_16th_red",    "Jumps",       ["01010", "00000", "10000", "00100", "00010", "01000", "00100", "00001"], 2.0, "1/16", 15, False, True, False, ["motif", "drop_impact", "drop_16th"]),
            ("DropImpact_jmp_16th_dg1",    "Jumps",       ["10010", "00000", "00001", "00100", "01000", "00010", "00100", "10000"], 2.0, "1/16", 15, False, True, False, ["motif", "drop_impact", "drop_16th"]),
            ("DropImpact_jmp_16th_dg2",    "Jumps",       ["01001", "00000", "10000", "01000", "00100", "00010", "00001", "00100"], 2.0, "1/16", 15, False, True, False, ["motif", "drop_impact", "drop_16th"]),
            ("DropImpact_jmp_16th_blu",    "Jumps",       ["10001", "00000", "01000", "00100", "00010", "00001", "00100", "10000"], 2.0, "1/16", 15, False, True, False, ["motif", "drop_impact", "drop_16th"]),
        ]
        for (m_name, m_cat, m_rows, m_dur, m_grid, m_meter, m_hold, m_jmp, m_brk, m_tags) in canonical_stepmaker_motifs:
            m_fp, m_mfp = AdaptedPattern.compute_fingerprints(m_rows)
            m_pat = AdaptedPattern(
                name=m_name,
                category=m_cat,
                meter=m_meter,
                grid=m_grid,
                duration_beats=m_dur,
                rows=m_rows,
                tags=list(m_tags) + ["canonical-piu", f"meter={m_meter}", f"grid={m_grid}"],
                feet=None,
                is_closed_hold=True,
                has_holds=m_hold,
                has_jumps=m_jmp,
                has_brackets=m_brk,
                fingerprint=m_fp,
                mirror_fingerprint=m_mfp,
                nps=len(m_rows) / m_dur * 2.5,
                source_pack="PIU-Stepmaker-Motif",
                source_meter=m_meter,
            )
            self.loaded_patterns.append(m_pat)
            self.category_counts[m_cat] = self.category_counts.get(m_cat, 0) + 1

        # Nạp thêm 67 motif thực chiến đã kiểm định FootSolver/HoldValidator trích từ 48 bài chính hãng PIU RISE!
        try:
            from src.genre_manager import load_rise_skill_dna
            rise_skills = load_rise_skill_dna().get("skills", {})
            rise_cat_map = {
                "RUN_STAIR": ("Stairs", ["rise_run_stair", "staircase"]),
                "DRILL_JACK": ("Drills", ["rise_drill_jack", "drill"]),
                "BRACKET_JUMP": ("Brackets", ["rise_bracket_jump", "brackets"]),
                "LONGNOTE": ("HoldStreams", ["rise_longnote", "hold_stream", "hold_walk"]),
                "TWIST": ("Twists", ["phoenix_twist", "twist"]),
            }
            for r_sk, (r_cat, r_tags) in rise_cat_map.items():
                for idx_m, m_item in enumerate(rise_skills.get(r_sk, {}).get("verified_motifs", [])):
                    r_rows = list(m_item.get("rows") or [])
                    if not r_rows:
                        continue
                    r_dur = float(m_item.get("dur", 2.0))
                    r_grid = str(m_item.get("grid", "1/16"))
                    r_meter = int(m_item.get("meter", 16))
                    r_fp, r_mfp = AdaptedPattern.compute_fingerprints(r_rows)
                    has_h = any("2" in rw for rw in r_rows)
                    has_j = any(sum(1 for c in rw if c in "12") >= 2 for rw in r_rows)
                    has_b = (r_sk == "BRACKET_JUMP" and has_j)
                    r_pat = AdaptedPattern(
                        name=f"RISE_{r_sk}_{idx_m:02d}",
                        category=r_cat,
                        meter=r_meter,
                        grid=r_grid,
                        duration_beats=r_dur,
                        rows=r_rows,
                        tags=list(r_tags) + ["piu-rise-official", f"meter={r_meter}", f"grid={r_grid}"],
                        feet=None,
                        is_closed_hold=True,
                        has_holds=has_h,
                        has_jumps=has_j,
                        has_brackets=has_b,
                        fingerprint=r_fp,
                        mirror_fingerprint=r_mfp,
                        nps=sum(rw.count("1") + rw.count("2") for rw in r_rows) / max(0.5, r_dur) * 2.5,
                        source_pack=f"PIU-RISE ({m_item.get('source', r_sk)})",
                        source_meter=r_meter,
                    )
                    self.loaded_patterns.append(r_pat)
                    self.category_counts[r_cat] = self.category_counts.get(r_cat, 0) + 1
        except Exception:
            pass

        summary = (
            "[PatternSelector] loaded %d patterns from %d files; skipped %d: %s; skipped_grid %d"
            % (len(self.loaded_patterns), loaded_files, len(skipped), ", ".join(skipped), skipped_grid)
        )
        logging.getLogger(__name__).debug(summary)
        if self.verbose:
            print(summary)

    @staticmethod
    def _event_foot_lane(ev: FootTraceEvent) -> Tuple[Optional[str], Optional[int]]:
        """Chân/ô đại diện của một event trace (jump/bracket coi như 'B')."""
        if ev.left_assigned and ev.right_assigned:
            return "B", ev.left_assigned[0]
        if ev.left_assigned:
            return "L", ev.left_assigned[0]
        if ev.right_assigned:
            return "R", ev.right_assigned[0]
        return None, None

    @staticmethod
    def _first_actionable_foot(pat: AdaptedPattern) -> Optional[str]:
        """Chân actionable đầu tiên của pattern (None nếu row đầu không có tap)."""
        if not pat.rows or not any(ch in ('1', '2') for ch in pat.rows[0]):
            return None
        if pat.feet:
            for ch in pat.feet:
                if ch in ('L', 'R', 'B'):
                    return ch
        for lane, ch in enumerate(pat.rows[0]):
            if ch in ('1', '2'):
                if lane in (0, 1):
                    return "L"
                if lane in (3, 4):
                    return "R"
                return None  # Center: không tự đoán chân
        return None

    @staticmethod
    def _longest_single_tap_run(trace_events: List[FootTraceEvent]) -> Tuple[int, float]:
        """Chuỗi single-tap liên tiếp dài nhất -> (số tap, alternation ratio)."""
        best_len = 0
        best_alt = 0.0
        current: List[str] = []
        for ev in trace_events:
            taps_in_row = sum(1 for ch in ev.row if ch in ('1', '2'))
            assigned = len(ev.left_assigned) + len(ev.right_assigned)
            if ev.left_assigned and not ev.right_assigned:
                foot = "L"
            elif ev.right_assigned and not ev.left_assigned:
                foot = "R"
            else:
                foot = None
            if taps_in_row == 1 and assigned == 1 and foot is not None:
                current.append(foot)
                if len(current) >= 4:
                    changes = sum(1 for i in range(1, len(current))
                                  if current[i] != current[i - 1])
                    alt = changes / (len(current) - 1)
                    if len(current) > best_len or (len(current) == best_len and alt > best_alt):
                        best_len, best_alt = len(current), alt
            else:
                current = []
        return best_len, best_alt

    @staticmethod
    def _is_single_tap_row(row: str) -> bool:
        """1 tap/row, không có hold head/tail, không jump -> có thể nối vào run."""
        return row.count("1") + row.count("2") == 1 and "3" not in row

    @classmethod
    def _leading_single_run(cls, rows: List[str]) -> int:
        n = 0
        for row in rows:
            if cls._is_single_tap_row(row):
                n += 1
            else:
                break
        return n

    @classmethod
    def _trailing_single_run(cls, rows: List[str]) -> int:
        n = 0
        for row in reversed(rows):
            if cls._is_single_tap_row(row):
                n += 1
            else:
                break
        return n

    def solve_sub_pattern(
        self,
        current_state: FootState,
        start_beat: float,
        target_duration: float,
        timing_map: PiecewiseTimingMap,
        target_meter: int,
        required_categories: List[str],
        energy_level: float = 0.5,
        preferred_grid: Optional[str] = None,
        ml_grid_probs: Optional[Any] = None,
        choreography_style: str = "AUTO",
        strict_no_crossover: bool = False,
        base_meter: Optional[int] = None,
        melody_height: Optional[float] = None,
        melody_slope: float = 0.0,
        motif_fingerprints: Optional[set] = None,
        ddc_tick_grid: Optional[Any] = None,
    ) -> Tuple[AdaptedPattern, FootState, List[FootTraceEvent]]:
        """
        Chọn pattern tốt nhất cho vị trí beat hiện tại.
        energy_level: 0.0–1.0, năng lượng nhạc tại đoạn này (cao = ưu tiên pattern dài/phức tạp)
        """
        req_cats = list(required_categories)
        if any(str(c).startswith("Runs") for c in req_cats) and "Runs" not in req_cats:
            req_cats.append("Runs")
        if preferred_grid == "1/16":
            req_cats = [c for c in req_cats if c in ("Runs", "MarathonRuns", "Twists", "Stairs", "Drills")]
            if not req_cats:
                req_cats = ["Runs", "Twists", "Stairs"]

        # --- CANDIDATE FILTERING: ưu tiên pattern dài nhất vừa khít ---
        # Sắp xếp thử theo duration giảm dần để ưu tiên pattern dài
        all_matching = [
            p for p in self.loaded_patterns
            if p.category in req_cats
            and 0 < p.duration_beats <= target_duration + 0.01
        ]

        if not all_matching:
            # Fallback: lấy pattern ngắn nhất có sẵn trong categories,
            # nhưng VẪN phải filter theo duration để không vượt quá measure
            all_matching = [
                p for p in self.loaded_patterns
                if p.category in req_cats
                and p.duration_beats > 0
            ]
            # Sắp xếp theo duration tăng dần và chỉ giữ patterns ngắn nhất
            if all_matching:
                all_matching.sort(key=lambda p: p.duration_beats)
                min_dur = all_matching[0].duration_beats
                all_matching = [p for p in all_matching if p.duration_beats <= min_dur + 0.01]

        # Phòng vệ: pattern có thể được inject trực tiếp vào loaded_patterns,
        # nên lọc lại lưới 1/16 sau cả nhánh chính lẫn fallback (xem helper ở đầu file).
        all_matching = [p for p in all_matching if is_16th_grid_compatible(p)]

        if not all_matching:
            raise PatternSelectionError(
                f"Library thiếu pattern trong categories {required_categories}."
            )

        # Ưu tiên các pattern có bước lưới nhị phân (1/4, 1/8, 1/16) để khớp chuẩn khung 16 dòng/measure.
        # KHÔNG đưa 0.125 (1/32) vào pool: step 0.125 beat không biểu diễn được ở 16 row/measure.
        def _step_beats(pat: AdaptedPattern) -> float:
            return pat.duration_beats / max(1, len(pat.rows))

        binary_matching = [
            p for p in all_matching
            if any(abs(_step_beats(p) - g) < 0.02 for g in (0.25, 0.5, 1.0))
        ]
        pool = binary_matching if binary_matching else all_matching

        # Tính thời gian thực của 1 nốt 1/16 tại vị trí hiện tại qua timing_map
        sec_per_beat = max(0.05, timing_map.beat_to_time(start_beat + 1.0) - timing_map.beat_to_time(start_beat))
        sec_per_16th = sec_per_beat * 0.25
        current_load = current_state.load_tracker.accumulated_load

        # GIỚI HẠN TỐC ĐỘ STREAM 16TH — HIỆU CHỈNH THEO CHART THẬT:
        # Thống kê 4.710 chart sạch cho thấy S15 ở 190 BPM (sec_per_16th ≈ 0.079s)
        # VẪN có 1/16 run dài; ngưỡng cũ 0.081s chặn nhầm những đoạn này.
        # S15-S20: >= 0.070s (~214 BPM) | S21-S22: >= 0.062s (~242 BPM)
        # S23+: >= 0.050s (~300 BPM, vẫn chặn 16th máy khâu vô lý).
        speed_limit_16th = 0.070 if target_meter <= 20 else (0.062 if target_meter <= 22 else 0.050)
        allow_continuous_16th = (sec_per_16th >= speed_limit_16th)

        # Chọn mật độ lưới theo preferred_grid từ Pacing Arc (hoặc suy luận tự động nếu gọi trực tiếp)
        if preferred_grid == "HOLD_RECOVERY":
            # Ưu tiên tuyệt đối các pattern Holds khép kín có độ dài phù hợp (<= target_duration + 0.05)
            grid_filtered = [
                p for p in pool
                if p.has_holds and p.is_closed_hold and p.duration_beats <= target_duration + 0.05
            ]
            if not grid_filtered:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if p.category == "Holds" and p.has_holds and p.is_closed_hold and p.duration_beats <= target_duration + 0.05
                ]
        elif preferred_grid == "drop_impact":
            # Phách 0 cú Drop: bùng nổ Jump 2 chân -> bung luồng 1/16 (S15+) hoặc 1/8 (S12-S14)!
            eff_dm = base_meter if base_meter is not None else target_meter
            want_tag = "drop_16th" if (eff_dm >= 15 and allow_continuous_16th) else "drop_8th"
            grid_filtered = [
                p for p in self.loaded_patterns
                if want_tag in p.tags and p.duration_beats <= target_duration + 0.05
            ]
            if not grid_filtered:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if "drop_impact" in p.tags and not p.has_brackets and p.duration_beats <= target_duration + 0.05
                ]
        elif preferred_grid == "cadence_jump":
            # Ưu tiên tuyệt đối các mẫu "la ta ta tá tà -> 2-3 nốt đơn rồi Jump 2 chân đa dạng mọi hình!" (KHÔNG bracket 1 chân, KHÔNG hold)
            def _is_clean_cadence_jump(p: AdaptedPattern) -> bool:
                if not p.has_jumps or p.has_brackets or p.has_holds or p.duration_beats > target_duration + 0.05:
                    return False
                j_rows = [
                    [ln for ln, ch in enumerate(r) if ch in ('1', '2')]
                    for r in p.rows
                    if sum(1 for ch in r if ch in ('1', '2')) >= 2
                ]
                return 1 <= len(j_rows) <= 2

            grid_filtered = [p for p in pool if _is_clean_cadence_jump(p)]
            if not grid_filtered:
                grid_filtered = [p for p in self.loaded_patterns if _is_clean_cadence_jump(p)]
        elif preferred_grid == "bracket":
            # Prefer bracket patterns matching duration; restrict < S18 marathon brackets to 1/8 non-triple
            eff_brk_m = base_meter if base_meter is not None else target_meter
            if choreography_style == "MARATHON_BRACKET" and eff_brk_m < 18:
                grid_filtered = [
                    p for p in pool
                    if (p.category == "Brackets" or p.has_brackets)
                    and p.duration_beats <= target_duration + 0.05
                    and _step_beats(p) >= 0.45
                    and "triple" not in p.tags
                ]
            else:
                grid_filtered = [
                    p for p in pool
                    if (p.category == "Brackets" or p.has_brackets) and p.duration_beats <= target_duration + 0.05
                ]
            if not grid_filtered:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if (p.category == "Brackets" or p.has_brackets)
                    and p.duration_beats <= target_duration + 0.05
                    and (choreography_style != "MARATHON_BRACKET" or eff_brk_m >= 18 or (_step_beats(p) >= 0.45 and "triple" not in p.tags))
                ]
        elif preferred_grid in ("HOLD_STREAM", "HOLD_WALK") or (choreography_style == "HOLD_STREAM" and "HoldStreams" in required_categories):
            # Ưu tiên các pattern Cây Hold Đi Chân (Imagination Walking Hold-Run / Hold Streams) khớp duration
            eff_hs_filter_m = base_meter if base_meter is not None else target_meter
            if preferred_grid == "HOLD_WALK" and eff_hs_filter_m >= 15 and not strict_no_crossover:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if ("crossover_hold_walk" in p.tags or "hold_walk" in p.tags or "rise_longnote" in p.tags)
                    and p.has_holds
                    and p.duration_beats <= target_duration + 0.05
                    and (eff_hs_filter_m >= 20 or "overlap3" not in p.name)
                ]
            else:
                grid_filtered = []
            if not grid_filtered:
                grid_filtered = [
                    p for p in pool
                    if (p.category == "HoldStreams" or "hold_stream" in p.tags or (p.has_holds and p.is_closed_hold and len(p.rows) >= 4))
                    and p.duration_beats <= target_duration + 0.05
                    and (eff_hs_filter_m >= 22 or "boss_bracket_hold" not in p.tags)
                    and (energy_level >= 0.50 or "crossover_hold_walk" not in p.tags)
                ]
            if not grid_filtered:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if (p.category == "HoldStreams" or "hold_stream" in p.tags)
                    and p.duration_beats <= target_duration + 0.05
                    and (eff_hs_filter_m >= 22 or "boss_bracket_hold" not in p.tags)
                ]
        elif preferred_grid == "1/16":
            if allow_continuous_16th:
                grid_filtered = [
                    p for p in pool
                    if abs(_step_beats(p) - 0.25) < 0.02
                    and not p.has_holds
                    and not p.has_brackets
                    and not p.has_jumps
                    and all(sum(1 for ch in r if ch in ('1', '2')) == 1 for r in p.rows)
                ]
            else:
                # Ở BPM quá nhanh vượt ngưỡng S19 (như 220 BPM): Thay vì ép chạy 16th máy khâu (14.7 NPS),
                # chuyển sang chạy 1/8 (7.3 NPS) hoặc chỉ cho phép mẫu burst ngắn (<= 1.0 beat) để người chơi dẫm chuẩn xác
                grid_filtered = [
                    p for p in pool
                    if abs(_step_beats(p) - 0.50) < 0.02
                    or (abs(_step_beats(p) - 0.25) < 0.02 and p.duration_beats <= 1.05)
                ]
        elif preferred_grid == "syncopated" and sec_per_16th >= 0.055:
            # Cho phép cả mẫu 1/8 và mẫu 1/16 có khoảng nghỉ để bắt nhịp giật lẻ (offbeat)
            grid_filtered = [
                p for p in pool
                if abs(_step_beats(p) - 0.50) < 0.02
                or (abs(_step_beats(p) - 0.25) < 0.02 and any(r == "00000" or "2" in r for r in p.rows))
            ]
        elif preferred_grid == "1/8":
            grid_filtered = [
                p for p in pool
                if abs(_step_beats(p) - 0.50) < 0.02
                and not p.has_brackets
            ]
        elif preferred_grid == "1/4":
            grid_filtered = [
                p for p in pool
                if abs(_step_beats(p) - 1.00) < 0.03 and not p.has_jumps and not p.has_brackets
            ]
            if len(grid_filtered) < 4:
                grid_filtered = [
                    p for p in self.loaded_patterns
                    if p.category in ("Runs", "Stairs", "Holds")
                    and abs(_step_beats(p) - 1.00) < 0.03
                    and not p.has_jumps and not p.has_brackets
                    and 0 < p.duration_beats <= target_duration + 0.01
                ]
            if len(grid_filtered) < 4:
                grid_filtered = [p for p in pool if _step_beats(p) >= 0.48 and not p.has_jumps]
        else:
            measure_idx = int(start_beat // 4.0)
            in_phrase_tail = (measure_idx % 4 == 3) and ((start_beat % 4.0) >= 1.99)
            in_half_groove = (energy_level < 0.86) and ((start_beat % 4.0) >= 1.99)
            want_16th = (
                target_meter >= 17
                and energy_level >= 0.72
                and allow_continuous_16th
                and not in_phrase_tail
                and not in_half_groove
            )
            if want_16th:
                grid_filtered = [p for p in pool if abs(_step_beats(p) - 0.25) < 0.02]
            elif energy_level < 0.40:
                grid_filtered = [p for p in pool if _step_beats(p) >= 0.48]
            else:
                grid_filtered = [p for p in pool if abs(_step_beats(p) - 0.50) < 0.02]
                if len(grid_filtered) < 6 and target_meter >= 16 and sec_per_16th >= 0.055:
                    grid_filtered = [p for p in pool if _step_beats(p) <= 0.52]

        active_pool = grid_filtered if grid_filtered else pool

        # Slot ngắn: nếu lưới ưu tiên chỉ còn 1-2 mẫu, mở rộng về pool lưới nhị phân
        # (vẫn giới hạn duration & đúng lưới nhịp) để còn ứng viên thay thế sau khi lọc repeat.
        if (target_duration <= 2.05 and preferred_grid not in ("HOLD_RECOVERY", "HOLD_STREAM", "HOLD_WALK", "bracket", "cadence_jump")
                and len({p.fingerprint for p in active_pool}) < 8):
            for wider in (pool, all_matching):
                wider = [p for p in wider if p.duration_beats <= target_duration + 0.01]
                if preferred_grid == "1/16":
                    wider = [
                        p for p in wider
                        if abs(_step_beats(p) - 0.25) < 0.02
                        and not p.has_holds and not p.has_brackets and not p.has_jumps
                        and all(sum(1 for ch in r if ch in ('1', '2')) == 1 for r in p.rows)
                    ]
                elif preferred_grid == "1/8":
                    wider = [p for p in wider if _step_beats(p) >= 0.45]
                elif preferred_grid == "1/4":
                    wider = [p for p in wider if _step_beats(p) >= 0.85]
                if len({p.fingerprint for p in wider}) > len({p.fingerprint for p in active_pool}):
                    active_pool = wider
                if len({p.fingerprint for p in active_pool}) >= 8:
                    break

        # Nhóm candidates theo duration, ưu tiên cụm dài (4.0b, 2.0b) để giữ luồng chạy liền mạch
        duration_buckets: Dict[float, List[AdaptedPattern]] = {}
        for p in active_pool:
            d_key = round(p.duration_beats * 4) / 4
            duration_buckets.setdefault(d_key, []).append(p)

        sorted_durations = sorted(duration_buckets.keys(), reverse=True)

        candidates = []
        for d in sorted_durations:
            bucket = duration_buckets[d]
            close_meter = [p for p in bucket if abs(p.meter - target_meter) <= 4]
            candidates.extend(close_meter if close_meter else bucket)
            # Khi đã gom đủ kho ứng viên dài >= 2.0 beat cho đoạn cao trào thì dừng để giữ câu dài
            if energy_level >= 0.55 and len(candidates) >= 24 and d >= 2.0:
                break

        if not candidates:
            candidates = active_pool

        # Slot ngắn (<= ~2 beat): đảm bảo đủ fingerprint khác nhau trước khi lọc repeat,
        # nếu không thì chỉ còn 1-2 ứng viên và mọi slot sau đều bị reject oan.
        if target_duration <= 2.05 and len({p.fingerprint for p in candidates}) < 8:
            seen_extra = {p.fingerprint for p in candidates}
            extras = [
                p for p in active_pool
                if p.duration_beats <= target_duration and p.fingerprint not in seen_extra
            ]
            if preferred_grid == "1/16":
                extras = [
                    p for p in extras
                    if abs(_step_beats(p) - 0.25) < 0.02
                    and not p.has_holds and not p.has_brackets and not p.has_jumps
                    and all(sum(1 for ch in r if ch in ('1', '2')) == 1 for r in p.rows)
                ]
            extras.sort(key=lambda p: (abs(p.meter - target_meter), -p.duration_beats, p.name))
            for p in extras:
                if len(seen_extra) >= 8:
                    break
                candidates.append(p)
                seen_extra.add(p.fingerprint)

        # Xác định chân/ô vừa dậm ở cuối cụm trước để tránh dậm nhồi (seam jack) ngoài ý muốn.
        # FootSolver ghi BRACKET_L/R và JUMP, nên phải lấy toàn bộ ô của mọi chân tham gia.
        prev_action = current_state.previous_action
        prev_feet = _action_feet(prev_action)
        prev_lanes = _prev_lanes_for(current_state, prev_action)
        prev_last_lane = min(prev_lanes) if prev_lanes else None  # chỉ để tương thích chỗ cũ

        want_mirror_response = (
            choreography_style == "CALL_AND_RESPONSE_MIRROR"
            and len(current_state.recent_fingerprints) >= 1
            and ((start_beat % 4.0) >= 1.99 or (int(start_beat // 4.0) % 2 == 1))
        )

        # AUTO-MIRROR TOÀN DIỆN: mọi pattern trong PIU đều có thể dẫm thuận hoặc dẫm gương.
        # Nạp cả 2 bản giúp FootSolver luôn có ứng viên bắt đầu bằng chân nghịch, triệt tiêu Seam Double-Step.
        expanded_candidates: List[AdaptedPattern] = []
        seen_fp = set()
        for c_pat in candidates:
            if c_pat.fingerprint not in seen_fp:
                expanded_candidates.append(c_pat)
                seen_fp.add(c_pat.fingerprint)
            if c_pat.mirror_fingerprint not in seen_fp:
                expanded_candidates.append(c_pat.mirrored())
                seen_fp.add(c_pat.mirror_fingerprint)
        candidates = expanded_candidates

        scored_candidates = []
        strict_repeat_window = 6 if len(candidates) > 12 else 4
        strict_mirror_window = 3 if len(candidates) > 12 else 2
        if target_duration <= 2.05:
            strict_repeat_window = 4
            strict_mirror_window = 2

        for pat in candidates:
            recent_fps = current_state.recent_fingerprints
            if pat.fingerprint in recent_fps[-strict_repeat_window:]:
                self.rejected_candidates_log.append({
                    "beat": start_beat, "pattern": pat.name, "reason": "Recent exact repeat rejected"
                })
                continue

            # Cho phép đáp đối xứng gương (Câu A -> Gương A) khi đạo diễn yêu cầu CALL_AND_RESPONSE_MIRROR
            # hoặc khi đang nằm trong câu đối xứng 4/8 khuôn (motif_fingerprints)
            is_phrase_mirror_echo = bool(motif_fingerprints and (pat.mirror_fingerprint in motif_fingerprints))
            is_direct_mirror_reply = want_mirror_response and (pat.mirror_fingerprint == recent_fps[-1]) and (
                len(recent_fps) < 2 or pat.fingerprint != recent_fps[-2]
            )
            if not is_direct_mirror_reply and not is_phrase_mirror_echo and pat.mirror_fingerprint in recent_fps[-strict_mirror_window:]:
                self.rejected_candidates_log.append({
                    "beat": start_beat, "pattern": pat.name, "reason": "Mirror chain repeat rejected"
                })
                continue

            # 3. Transactional Simulation
            test_state = current_state.clone()
            trace_events = []
            grid_step = pat.duration_beats / len(pat.rows)
            valid = True
            total_cost = 0.0

            center_count = 0
            all_panels_used = set()
            for idx, row in enumerate(pat.rows):
                cur_beat = start_beat + idx * grid_step
                is_b = pat.has_brackets or (pat.feet and idx < len(pat.feet) and pat.feet[idx] == 'B')

                if row[2] in ('1', '2'):
                    center_count += 1

                for lane_i, ch in enumerate(row):
                    if ch in ('1', '2'):
                        all_panels_used.add(lane_i)

                solver_meter = base_meter if base_meter is not None else target_meter
                success, next_state, cost, reason, l_lanes, r_lanes = FootSolver.solve_row_assignment(
                    test_state, row, cur_beat, timing_map, solver_meter, is_b
                )

                if not success:
                    valid = False
                    self.rejected_candidates_log.append({
                        "beat": cur_beat, "pattern": pat.name, "reason": f"FootSolver: {reason}"
                    })
                    break

                ev = FootTraceEvent(
                    beat=cur_beat,
                    time_sec=timing_map.beat_to_time(cur_beat),
                    row=row,
                    left_assigned=l_lanes,
                    right_assigned=r_lanes,
                    active_holds=dict(next_state.active_holds),
                    orientation_before=test_state.body_facing.value,
                    orientation_after=next_state.body_facing.value,
                    transition_cost=cost,
                    accumulated_load_after=next_state.load_tracker.accumulated_load,
                    movement_family=MovementFamily.UNKNOWN.value,
                    pattern_name=pat.name,
                    notes_or_reasons=reason
                )
                trace_events.append(ev)
                total_cost += cost
                test_state = next_state

            if not valid:
                continue

            classified_family = FootSolver.classify_movement_from_trace(trace_events)
            for ev in trace_events:
                ev.movement_family = classified_family.value

            # ============================================================
            # SCORING — Ưu tiên THUẬN CHÂN (cost cơ học thấp) + Mở biên độ mượt + Đối xứng câu
            # ============================================================
            n_rows = len(pat.rows)
            avg_cost_per_step = total_cost / max(1, n_rows)
            center_ratio = center_count / max(1, n_rows)

            score = 0.0

            # (A) DURATION BONUS
            duration_bonus = min(pat.duration_beats, 4.0) * (0.9 + energy_level * 0.8)
            score -= duration_bonus

            # (B) ERGONOMIC COMFORT: phạt các thế vặn khớp có cost cao, ưu tiên chuyển chân mượt tự nhiên!
            score += avg_cost_per_step * 1.35

            dt_to_prev = (timing_map.beat_to_time(start_beat) - current_state.previous_event_time) if current_state.previous_event_time >= 0 else 999.0

            # 1. PHẠT SEAM DOUBLE STEP & SEAM JACK 1/16 THEO CHUẨN ANDAMIRO (xuyên qua hàng trống "00000" / tail "00300"!)
            first_active_ev = next(
                (ev for ev in trace_events if ev.left_assigned or ev.right_assigned),
                None,
            )
            if first_active_ev is not None:
                # Ưu tiên trạng thái chân đơn active chính xác xuyên qua hàng trống (khớp 100% ChartValidator!)
                prev_single = getattr(current_state, "last_active_single", None)
                if prev_single is not None:
                    ps_foot, ps_lanes_tup, ps_time = prev_single
                    ps_lanes_set = set(ps_lanes_tup)
                    cur_single_foot = (
                        "L" if (first_active_ev.left_assigned and not first_active_ev.right_assigned)
                        else ("R" if (first_active_ev.right_assigned and not first_active_ev.left_assigned) else None)
                    )
                    cur_single_lanes = set(first_active_ev.left_assigned or first_active_ev.right_assigned)
                    seam_active_dt = first_active_ev.time_sec - ps_time
                    if cur_single_foot == ps_foot and 0.0 <= seam_active_dt < 0.28:
                        new_active_lanes = cur_single_lanes - ps_lanes_set
                        if new_active_lanes:
                            score += 1200.0
                            self.rejected_candidates_log.append({
                                "beat": first_active_ev.beat, "pattern": pat.name,
                                "reason": "seam_ds_active (%s %s -> %s in %.3fs)" % (
                                    ps_foot, sorted(ps_lanes_set), sorted(new_active_lanes), seam_active_dt
                                )
                            })

                first_ev = first_active_ev
                first_foot = "L" if (first_ev.left_assigned and not first_ev.right_assigned) else (
                    "R" if (first_ev.right_assigned and not first_ev.left_assigned) else (
                        "L" if first_ev.left_assigned else ("R" if first_ev.right_assigned else None)
                    )
                )
                first_lanes = first_ev.left_assigned or first_ev.right_assigned
                first_row_taps = {i for i, ch in enumerate(first_ev.row) if ch in ('1', '2')}
                seam_dt_ev = (first_ev.time_sec - current_state.previous_event_time) if current_state.previous_event_time >= 0 else 999.0
                seam_beat_gap = (first_ev.beat - current_state.previous_event_beat) if current_state.previous_event_beat >= 0 else 999.0
                is_fast_16th_seam = (0.0 <= seam_beat_gap <= 0.32) or (0.0 <= seam_dt_ev < 0.17)

                if seam_dt_ev < 0.28 and first_foot is not None and first_foot in prev_feet:
                    # QA đếm DS khi có Ô MỚI: bracket L {0,2} -> {1,2} vẫn là DS
                    # (dẫn chung lane 2), nên xét new_lanes thay vì chỉ overlap rỗng.
                    new_lanes = set(first_lanes or []) - prev_lanes
                    if prev_lanes and new_lanes:
                        p_seam = _clamp01(transition_prob(
                            _action_foot(prev_action), min(prev_lanes),
                            first_foot, first_lanes[0], seam_dt_ev
                        ))
                        score += 500.0 + 50.0 * (1.0 - p_seam)
                        self.rejected_candidates_log.append({
                            "beat": first_ev.beat, "pattern": pat.name,
                            "reason": "seam_ds bracket-aware (%s -> %s)" % (prev_action, first_foot)
                        })
                    elif pat.category != "Jacks":
                        # Chặn tuyệt đối seam jack 1/16 (00001 -> 00001 giữa 2 cụm) chuẩn Andamiro
                        score += 180.0 if is_fast_16th_seam else 45.0
                elif (
                    pat.category != "Jacks"
                    and is_fast_16th_seam
                    and prev_lanes
                    and first_row_taps
                    and (first_row_taps & prev_lanes)
                ):
                    # Tránh trùng nút ngay tại biên 1/16 dù khác chân (trừ khi cố ý footswitch/jack)
                    score += 135.0

            # 2. PHẠT DOUBLE STEP BÊN TRONG PATTERN — theo dõi prev_active xuyên qua hàng trống "00000" / tail (khớp 100% ChartValidator!)
            internal_ds = 0
            internal_ds_penalty = 0.0
            prev_act_int = None  # (foot, lanes_set, time_sec)
            for c_ev in trace_events:
                lc, rc = c_ev.left_assigned, c_ev.right_assigned
                if not lc and not rc:
                    # Hàng trống / hold tail: giữ nguyên prev_act_int (KHÔNG reset để bắt DS xuyên qua "00000"!)
                    continue
                if lc and rc:
                    # Jump 2 chân: reset chân đơn trước đó (giống ChartValidator)
                    prev_act_int = None
                    continue
                cur_f = "L" if lc else "R"
                cur_lns = set(lc if lc else rc)
                if prev_act_int is not None and prev_act_int[0] == cur_f:
                    dt_step = c_ev.time_sec - prev_act_int[2]
                    opp_f = "R" if cur_f == "L" else "L"
                    eff_th_m = base_meter if base_meter is not None else target_meter
                    tap_hold_min_dt = 0.130 if eff_th_m >= 18 else 0.155
                    is_valid_tap_hold = (opp_f in c_ev.active_holds.values()) and (dt_step >= tap_hold_min_dt)
                    if 0.0 <= dt_step < 0.28 and not is_valid_tap_hold:
                        new_lns = cur_lns - prev_act_int[1]
                        if new_lns:
                            internal_ds += 1
                            p_internal = _clamp01(transition_prob(
                                cur_f, min(prev_act_int[1]), cur_f, min(new_lns), dt_step
                            ))
                            internal_ds_penalty += 1000.0 + 200.0 * (1.0 - p_internal)
                prev_act_int = (cur_f, cur_lns, c_ev.time_sec)
            score += internal_ds_penalty

            # 2a. CHỐNG XOẮN HÔNG ĐỘT NGỘT (OVER_TWIST >= 158° trong < 125ms — khớp chuẩn HumanDancerSimulator!)
            if trace_events:
                from src.foot_solver import PANEL_COORDINATES
                def _yaw_of(l_s: set, r_s: set, fb: float) -> float:
                    if not l_s or not r_s:
                        return fb
                    lx = sum(PANEL_COORDINATES[x][0] for x in l_s) / len(l_s)
                    ly = sum(PANEL_COORDINATES[x][1] for x in l_s) / len(l_s)
                    rx = sum(PANEL_COORDINATES[x][0] for x in r_s) / len(r_s)
                    ry = sum(PANEL_COORDINATES[x][1] for x in r_s) / len(r_s)
                    vx, vy = rx - lx, ry - ly
                    if math.hypot(vx, vy) < 0.08:
                        return fb
                    return math.degrees(math.atan2(-vy, vx))

                sim_l = set(current_state.left_foot.occupied_lanes) or {0}
                sim_r = set(current_state.right_foot.occupied_lanes) or {4}
                sim_yaw = _yaw_of(sim_l, sim_r, 0.0)
                sim_prev_t = current_state.previous_event_time if current_state.previous_event_beat >= 0 else -1.0
                over_twist_cnt = 0
                for c_ev in trace_events:
                    if c_ev.left_assigned:
                        sim_l = set(c_ev.left_assigned)
                    if c_ev.right_assigned:
                        sim_r = set(c_ev.right_assigned)
                    nyaw = _yaw_of(sim_l, sim_r, sim_yaw)
                    if sim_prev_t >= 0.0:
                        dt_tw = max(0.02, c_ev.time_sec - sim_prev_t)
                        ydiff = abs((nyaw - sim_yaw + 180.0) % 360.0 - 180.0)
                        if (ydiff >= 155.0 and dt_tw < 0.125) or (target_meter < 18 and abs(nyaw) >= 155.0 and dt_tw < 0.22):
                            over_twist_cnt += 1
                    sim_yaw = nyaw
                    sim_prev_t = c_ev.time_sec
                if over_twist_cnt > 0:
                    score += 240.0 * over_twist_cnt

                # 2a-ii. Natural opening / post-rest foot placement, post-open-jump anti-ambiguity, and high-speed hip-whip guard
                first_ev_f = trace_events[0]
                is_fresh_ps = (
                    current_state.previous_event_beat < 0
                    or (first_ev_f.time_sec - current_state.previous_event_time) >= 1.80
                )
                if is_fresh_ps:
                    fl_f = set(first_ev_f.left_assigned)
                    fr_f = set(first_ev_f.right_assigned)
                    if fr_f and not fl_f and (fr_f & {0, 1}):
                        score += 24.0
                    elif fl_f and not fr_f and (fl_f & {3, 4}):
                        score += 24.0
                    if first_ev_f.orientation_after in ("LEFT_CROSS", "RIGHT_CROSS"):
                        score += 18.0
                elif prev_action == "BOTH" and prev_lanes and (2 not in prev_lanes):
                    f_taps = set(first_ev_f.left_assigned) | set(first_ev_f.right_assigned)
                    if f_taps == {2}:
                        score += 5.0
                    if first_ev_f.orientation_after in ("LEFT_CROSS", "RIGHT_CROSS"):
                        score += 6.0
                    elif len(f_taps) == 1 and first_ev_f.orientation_after == "FORWARD":
                        score -= 2.5

                if preferred_grid == "1/16" and len(trace_events) >= 3:
                    _whip_3g = {(1, 4, 3), (3, 0, 1), (0, 3, 1), (4, 1, 3), (1, 4, 0), (3, 0, 4)}
                    _wall_traps = {(3, 0, 1), (4, 0, 1), (3, 1, 0), (4, 1, 0), (0, 3, 4), (1, 3, 4), (0, 4, 3), (1, 4, 3)}
                    sing_seq = []
                    for c_ev in trace_events:
                        act_lns = list(c_ev.left_assigned) + list(c_ev.right_assigned)
                        if len(act_lns) == 1:
                            sing_seq.append((act_lns[0], c_ev.time_sec, c_ev.orientation_after))
                    for si in range(2, len(sing_seq)):
                        dt_s = sing_seq[si][1] - sing_seq[si - 1][1]
                        tri_s = (sing_seq[si - 2][0], sing_seq[si - 1][0], sing_seq[si][0])
                        if 0.0 < dt_s < 0.145 and tri_s in _wall_traps:
                            score += 18.0
                        if 0.0 < dt_s < 0.105:
                            if tri_s in _whip_3g:
                                score += 16.0
                            o_prev, o_cur = sing_seq[si - 1][2], sing_seq[si][2]
                            if dt_s < 0.095 and ((o_prev == "LEFT_CROSS" and o_cur == "RIGHT_CROSS") or (o_prev == "RIGHT_CROSS" and o_cur == "LEFT_CROSS")):
                                score += 12.0

            # 2b. THƯỞNG LUỒNG PHỔ BIẾN THEO MA TRẬN (tối đa ~12 điểm)
            log_probs: List[float] = []
            if trace_events:
                first_ev = trace_events[0]
                seam_prev_foot = _action_foot(prev_action)
                if (prev_lanes and first_ev is not None and seam_prev_foot is not None
                        and current_state.previous_event_time >= 0.0):
                    seam_foot, seam_lane = self._event_foot_lane(first_ev)
                    seam_dt = first_ev.time_sec - current_state.previous_event_time
                    if seam_foot is not None and seam_lane is not None and seam_dt >= 0.0:
                        p_seam_flow = transition_prob(
                            seam_prev_foot, min(prev_lanes),
                            seam_foot, seam_lane, seam_dt
                        )
                        log_probs.append(math.log(max(1e-4, p_seam_flow)))
                for i in range(1, len(trace_events)):
                    p_foot, p_lane = self._event_foot_lane(trace_events[i - 1])
                    c_foot, c_lane = self._event_foot_lane(trace_events[i])
                    dt_flow = trace_events[i].time_sec - trace_events[i - 1].time_sec
                    if (p_foot is None or c_foot is None or p_lane is None
                            or c_lane is None or dt_flow < 0.0):
                        continue
                    p_flow = transition_prob(p_foot, p_lane, c_foot, c_lane, dt_flow)
                    log_probs.append(math.log(max(1e-4, p_flow)))
            if log_probs:
                mean_logp = sum(log_probs) / len(log_probs)
                score -= 2.0 * max(-6.0, min(0.0, mean_logp))

            # 2c. RUN RULES: alternation ratio / run length theo đúng level & grid
            if preferred_grid in ("1/8", "1/16"):
                run_len, run_alt = self._longest_single_tap_run(trace_events)
                if run_len >= 4:
                    rules = (self.run_rules.get("levels", {})
                             .get("S%d" % target_meter, {})
                             .get(preferred_grid, {}))
                    target_alt = rules.get("alternation_ratio")
                    if isinstance(target_alt, (int, float)):
                        score -= 3.0 * max(0.0, 1.0 - abs(run_alt - float(target_alt)))
                    len_p90 = rules.get("len_p90")
                    if isinstance(len_p90, (int, float)) and run_len > float(len_p90):
                        score += 2.0 * (run_len - float(len_p90))
                    # Phạt mềm run quá dài so với median chart thật (S15 1/16: p50=5).
                    if rules and rules.get("len_p50", 0) > 0 and run_len > 2.0 * rules["len_p50"]:
                        score += 1.5 * (run_len - 2.0 * rules["len_p50"])

                # 2d. RUN LIÊN SLOT — nguyên nhân thật của run 12/16/20 trong chart sinh.
                # Mỗi pattern 1/16 chỉ có <=8 single-tap liên tiếp; run dài hình thành khi
                # slot sau BẮT ĐẦU bằng single-tap nối tiếp mạch của slot trước. Ưu tiên
                # pattern có row đầu không phải single-tap (hold/jump/rest) để ngắt mạch.
                # Dùng CHÍNH lưới của pattern (duration/rows), không dùng preferred_grid:
                # các slot "syncopated"/"bracket" cũng có thể mang row 1/16 và nối mạch.
                if abs(grid_step - 0.25) < 1e-6 or abs(grid_step - 0.5) < 1e-6:
                    step_grid = grid_step
                    lead_run = self._leading_single_run(pat.rows)
                    trail_run = self._trailing_single_run(pat.rows)
                    continues = (
                        self._run_len > 0
                        and abs(self._run_step - step_grid) < 1e-6
                        and dt_to_prev >= 0.0 and dt_to_prev < 0.28
                    )
                    combined_run = (self._run_len + lead_run) if continues else lead_run
                    grid_rules = (self.run_rules.get("levels", {})
                                  .get("S%d" % target_meter, {})
                                  .get(preferred_grid, {}))
                    # Cho phép độ dài stream 1/16 tương ứng đúng theo level chuẩn Andamiro
                    level_run_caps = {
                        15: 16, 16: 24, 17: 32, 18: 40, 19: 52, 20: 64, 21: 96, 22: 160, 23: 9999
                    }
                    cap_run = level_run_caps.get(target_meter, 32)
                    if choreography_style in ("MARATHON_RUN", "MARATHON_TWIST", "MARATHON_BRACKET") and preferred_grid == "1/16":
                        # Allow long continuous stamina runs in Marathon mode matching Eurobeat S18 / Gargoyle S20
                        marathon_caps = {18: 128, 19: 192, 20: 384}
                        cap_run = 9999 if target_meter >= 21 else marathon_caps.get(target_meter, max(cap_run, 64))
                    elif target_meter >= 23 and preferred_grid == "1/16":
                        cap_run = 9999  # S23 Stamina Marathon: chạy xuyên suốt không phạt ngắt nhịp!
                    elif target_meter == 22 and preferred_grid == "1/16" and energy_level >= 0.78:
                        cap_run = 192
                    elif target_meter == 21 and preferred_grid == "1/16" and energy_level >= 0.78:
                        cap_run = 96
                    if combined_run > cap_run:
                        score += 12.0 * (combined_run - cap_run)

            # 3. KIỂM SOÁT BƯỚC VẮT CHÉO HÔNG (CROSSOVER & TWIST) THEO ĐÚNG CẤP ĐỘ S8-S23
            eff_base_m = base_meter if base_meter is not None else target_meter
            cross_steps = sum(1 for ev in trace_events if ev.orientation_after in ("LEFT_CROSS", "RIGHT_CROSS"))
            if strict_no_crossover:
                score += cross_steps * 35.0  # Chế độ chống chéo chân tuyệt đối: 100% thẳng người khi user yêu cầu
            elif choreography_style == "MARATHON_RUN":
                # Pure stamina marathon run: keep hips forward, avoid deep crossovers and twist spam
                if cross_steps >= 2:
                    score += 24.0 + cross_steps * 12.0
                elif cross_steps == 1:
                    score += 6.0
                if pat.category == "Twists" or classified_family.value == "TECHNICAL_TWIST":
                    score += 28.0
            elif eff_base_m <= 11:
                # S8-S11 (Chill / Dễ): ưu tiên tuyệt đối thẳng người dễ đọc, cấm xoắn hông khó!
                if cross_steps > 0:
                    score += cross_steps * 28.0
                if pat.category == "Twists" or classified_family.value == "TECHNICAL_TWIST":
                    score += 18.0
            elif eff_base_m <= 13:
                # S12-S13: chỉ điểm xuyết tối đa 1 bước crossover nhẹ, tránh vặn hông sâu
                if cross_steps == 1:
                    score -= 1.0
                elif cross_steps >= 2:
                    score += (cross_steps - 1) * 14.0
            else:
                # S14+: Cân bằng Twist/Crossover với Runs/Stairs/Drills — không để Twists độc chiếm toàn bài
                if pat.category == "Twists" or classified_family.value == "TECHNICAL_TWIST" or cross_steps > 0:
                    if eff_base_m >= 18:
                        score -= min(9.5, 3.0 + cross_steps * 1.4)
                    elif cross_steps in (1, 2):
                        score -= 5.0
                    elif cross_steps in (3, 4):
                        score -= 2.0
                    else:
                        score += (cross_steps - 4) * 3.5

            # 3-Bracket & 3-Jump. CHỐNG LẶP BRACKET / JUMP & KIỂM SOÁT MẬT ĐỘ JUMP THEO CẤP ĐỘ S8-S23:
            is_bracket_pat = pat.has_brackets or pat.category == "Brackets"
            if is_bracket_pat:
                marathon_low_brk_ok = (
                    choreography_style == "MARATHON_BRACKET"
                    and eff_base_m >= 13
                    and "triple" not in pat.tags
                )
                if (eff_base_m < 18 and not marathon_low_brk_ok) or ("triple" in pat.tags and eff_base_m < 20):
                    score += 120.0
                elif getattr(self, "_last_had_bracket", False):
                    score += 350.0
                elif preferred_grid != "bracket" and eff_base_m < 21:
                    score += 30.0
            elif pat.has_jumps and not pat.has_holds:
                slots_gap = getattr(self, "_slots_since_jump", 99)
                is_explicit_jump = preferred_grid in ("cadence_jump", "drop_impact")
                if eff_base_m <= 9 and not is_explicit_jump:
                    score += 80.0   # S8-S9: giữ bước đơn thoáng, chỉ Jump ở đúng phách chốt đặc biệt
                elif eff_base_m <= 11 and not is_explicit_jump:
                    if slots_gap < 5 or not (abs(start_beat % 16.0) < 0.05):
                        score += 48.0  # S10-S11: Jump rất thưa (tối đa đầu câu 4 khuôn)
                elif eff_base_m <= 14 and not is_explicit_jump:
                    if slots_gap < 3:
                        score += 42.0  # S12-S14: chặn tuyệt đối spam Jump (từ 119 -> ~18-24 cú chuẩn PIU!)
                elif getattr(self, "_last_had_jump", False) or (not is_explicit_jump and slots_gap < 2):
                    score += 22.0  # Không spam Jump 2 cụm liền nhau; giữ Jump làm điểm nhấn theo phách!
                # Trích xuất các cặp nút Jump của pattern để buộc xoay đa dạng (2 đỏ, chéo, 2 bên, 2 xanh...)
                pat_jpairs = []
                for r_str in pat.rows:
                    al = [ln for ln, ch in enumerate(r_str) if ch in ('1', '2')]
                    if len(al) == 2:
                        pat_jpairs.append((al[0], al[1]))
                recent_jp = getattr(self, "_recent_jump_pairs", [])
                if pat_jpairs and recent_jp:
                    if any(jp == recent_jp[-1] for jp in pat_jpairs):
                        score += 44.0  # Cấm lặp y nguyên cùng 1 cặp nút Jump (như 2 xanh -> 2 xanh liên tiếp)!
                    elif any(jp in recent_jp[-3:] for jp in pat_jpairs):
                        score += 20.0  # Hạn chế lặp lại cặp nút vừa dùng trong 3 cú Jump gần nhất
                    else:
                        score -= 14.0  # Thưởng lớn khi xoay sang thế Jump mới mẻ (đỏ / chéo / bên / góc-giữa)!
                    # Phạt tần suất nếu 1 cặp nút xuất hiện nhiều lần trong 6 cú Jump gần nhất (chặn độc quyền 2 xanh!)
                    max_freq_6 = max(recent_jp.count(jp) for jp in pat_jpairs)
                    if max_freq_6 >= 1:
                        score += 10.0 * max_freq_6

            # 3b. DYNAMIC SKILL DIVERSITY: Tránh 1 bài 1 skill từ đầu đến cuối (luân phiên Run, Twist, Drill, Stair, Bracket),
            # nhưng KHÔNG phá mạch khi đang đứng đúng slot chuyên biệt (TECH_TWIST / DRILL_SURGE / STAIRS_SWEEP)!
            style_locked_cat = (
                (choreography_style == "TECH_TWIST" and pat.category == "Twists")
                or (choreography_style == "MARATHON_TWIST" and pat.category == "Twists")
                or (choreography_style == "DRILL_SURGE" and pat.category == "Drills")
                or (choreography_style == "STAIRS_SWEEP" and pat.category == "Stairs")
                or (choreography_style == "MARATHON_RUN" and pat.category in ("MarathonRuns", "Runs"))
                or (choreography_style == "MARATHON_BRACKET" and (pat.category == "Brackets" or pat.has_brackets or pat.category == "Jumps"))
            )
            if self._last_chosen_cat is not None and not style_locked_cat:
                if pat.category == self._last_chosen_cat and self._consecutive_cat_count >= 2:
                    score += 9.0 * (self._consecutive_cat_count - 1)  # Phạt lũy tiến nếu lặp lại cùng 1 skill >= 3 lần liên tiếp
                elif pat.category != self._last_chosen_cat and self._consecutive_cat_count >= 2:
                    score -= 7.0  # Thưởng lớn khi đổi gió sang skill khác hợp lệ!

            # 3c. CHỐNG DÍNH JACK 16TH VÀ JUMP 16TH CHO MỌI LEVEL (trừ category Jacks chủ đích)
            if pat.category != "Jacks" and grid_step < 0.30:
                has_16th_jack = False
                for r_idx in range(1, len(pat.rows)):
                    for c_idx in range(5):
                        if pat.rows[r_idx][c_idx] in ('1', '2') and pat.rows[r_idx - 1][c_idx] in ('1', '2'):
                            has_16th_jack = True
                            break
                    if has_16th_jack:
                        break
                if has_16th_jack:
                    score += 140.0  # Triệt tiêu hoàn toàn 16th jack ngoài ý muốn (kể cả mẫu nhiễu từ Extracted-Twists)

                has_16th_consec_jumps = False
                for r_idx in range(1, len(pat.rows)):
                    j1 = sum(1 for ch in pat.rows[r_idx] if ch in ('1', '2')) >= 2
                    j0 = sum(1 for ch in pat.rows[r_idx - 1] if ch in ('1', '2')) >= 2
                    if j1 and j0:
                        has_16th_consec_jumps = True
                        break
                if has_16th_consec_jumps:
                    score += 85.0  # Triệt tiêu nhảy 2 chân liên tiếp trên 16th

            # Thưởng candidate bắt đầu bằng chân nghịch với chân vừa dậm để luồng chạy liên tục
            if pat.feet and prev_feet:
                if pat.feet[0] not in prev_feet:
                    score -= 3.5

            if is_direct_mirror_reply:
                score -= 5.0  # Thưởng câu trả lời đối xứng gương như người thật làm chart!
            elif choreography_style == "ANCHOR_HOLD" and pat.has_holds:
                score -= 12.0
            elif choreography_style == "DRILL_SURGE" and pat.category == "Drills" and internal_ds == 0:
                score -= 26.0  # Đúng đoạn Drill Surge: thắng dứt khoát Runs thường để bung Drill 2-panel sạch!
            elif choreography_style == "STAIRS_SWEEP" and (pat.category == "Stairs" or classified_family.value == "STAIRS"):
                score -= 22.0  # Đúng đoạn Stairs Sweep: ưu tiên cầu thang 5 panel 1-7-5-9-3 mượt!
            elif choreography_style == "MARATHON_RUN":
                # Pure forward stamina run: strictly ban 3/4/5-panel monotonic stairs (both internal and at slot seams)
                m_lanes = [
                    al[0] for r_m in pat.rows
                    for al in ([i for i, ch in enumerate(r_m) if ch in ("1", "2")],)
                    if len(al) == 1
                ]

                def _calc_max_mono(seq_l: List[int]) -> int:
                    mi = md = mm = 1
                    for li in range(1, len(seq_l)):
                        if seq_l[li] > seq_l[li - 1]:
                            mi += 1
                            md = 1
                        elif seq_l[li] < seq_l[li - 1]:
                            md += 1
                            mi = 1
                        else:
                            mi = md = 1
                        if mi > mm:
                            mm = mi
                        if md > mm:
                            mm = md
                    return mm

                max_mono = _calc_max_mono(m_lanes)
                prev_tail = getattr(self, "_last_tail_lanes", [])
                seam_mono = _calc_max_mono(prev_tail[-2:] + m_lanes[:2]) if (prev_tail and m_lanes) else 1
                is_stair_sweep = (pat.category == "Stairs" or classified_family.value == "STAIRS" or max_mono >= 3)
                if is_stair_sweep:
                    score += 75.0
                else:
                    if seam_mono >= 4:
                        score += 75.0
                    elif seam_mono >= 3:
                        score += 42.0
                    if pat.category == "MarathonRuns":
                        score -= 28.0
                        if cross_steps == 0:
                            score -= 6.0
                    elif pat.category == "Runs":
                        score -= 16.0
                        if classified_family.value == "FORWARD_RUN" and cross_steps == 0:
                            score -= 4.0
            elif choreography_style == "MARATHON_TWIST":
                # Compact body twist for marathon: reward twists while banning 4-5 panel staircase sweeps
                tw_lanes = [
                    al[0] for r_m in pat.rows
                    for al in ([i for i, ch in enumerate(r_m) if ch in ("1", "2")],)
                    if len(al) == 1
                ]
                mi = md = tw_mono = 1
                for li in range(1, len(tw_lanes)):
                    if tw_lanes[li] > tw_lanes[li - 1]:
                        mi += 1
                        md = 1
                    elif tw_lanes[li] < tw_lanes[li - 1]:
                        md += 1
                        mi = 1
                    else:
                        mi = md = 1
                    if mi > tw_mono:
                        tw_mono = mi
                    if md > tw_mono:
                        tw_mono = md
                if tw_mono >= 4 or pat.category == "Stairs" or classified_family.value == "STAIRS":
                    score += 80.0
                elif pat.category == "Twists" or classified_family.value == "TECHNICAL_TWIST" or cross_steps >= 2:
                    score -= 24.0 + min(12.0, cross_steps * 2.5)
                    if tw_mono <= 2:
                        score -= 8.0
            elif choreography_style == "MARATHON_BRACKET":
                if pat.has_brackets or pat.category == "Brackets":
                    score -= 24.0
                    if eff_base_m < 18 and abs(grid_step - 0.50) < 0.03:
                        score -= 10.0
                elif eff_base_m < 13 and pat.has_jumps and not pat.has_holds:
                    score -= 18.0
                elif preferred_grid != "bracket" and pat.category == "MarathonRuns":
                    score -= 22.0
            elif choreography_style == "SMOOTH_SWEEP" and classified_family.value in ("FORWARD_RUN", "STAIRS"):
                score -= 6.5
            elif choreography_style == "TECH_TWIST":
                # Đúng đoạn Tech Twist: thưởng cực mạnh mẫu có vắt chéo hông thật (Phoenix [TWIST S] & Crossover >= 2 bước),
                # hạn chế mẫu chạy thẳng 0-crossover cướp chỗ khi user đã tích Twist!
                if pat.category == "Twists" or classified_family.value == "TECHNICAL_TWIST" or cross_steps >= 2:
                    tw_bonus = 24.0 + min(14.0, cross_steps * 3.2)
                    if "phoenix_twist" in pat.tags or "crossover" in pat.tags:
                        tw_bonus += 6.0
                    score -= tw_bonus
                elif cross_steps == 0 and eff_base_m >= 15 and preferred_grid in ("1/16", "1/8"):
                    score += 12.0
            elif choreography_style == "CRUX_PEAK":
                # Crux Section (đỉnh cao trào): thưởng mạnh Bracket, Twist, Drill bùng nổ chuẩn PIU!
                if pat.has_brackets or pat.category == "Brackets":
                    score -= 22.0
                elif pat.category in ("Twists", "Drills") or classified_family.value in ("BRACKET_ACCENT", "TECHNICAL_TWIST"):
                    score -= 14.0
                elif classified_family.value == "FORWARD_RUN":
                    score -= 5.0
            if preferred_grid == "bracket" and (pat.has_brackets or pat.category == "Brackets"):
                score -= 24.0

            # (C) PANEL COVERAGE: nhiều panel khác nhau = flow tốt hơn
            coverage = len(all_panels_used)
            has_left_side = bool(all_panels_used & {0, 1})
            has_right_side = bool(all_panels_used & {3, 4})
            cross_pad = has_left_side and has_right_side

            score -= coverage * 1.2
            if cross_pad:
                score -= 3.0  # Thưởng mạnh sweep qua cả 2 nửa pad

            # (D) CENTER BRIDGE & ANTI-SPAM CHUẨN ANDAMIRO (mục tiêu 27%-35% Center)
            # Trong PIU thật, nút giữa (panel 2) là trục xoay & cầu nối giữa 2 nửa pad (DL-C-UR-C, M-run, Pendulum).
            # Chỉ cấm jack Center 2 nốt liền nhau (diff==1) và spam Center 1 bên quá mức (>42% không cross-pad).
            center_indices = [idx for idx, r in enumerate(pat.rows) if r[2] in ('1', '2')]
            has_consec_center = any(
                center_indices[c_i] - center_indices[c_i - 1] == 1
                for c_i in range(1, len(center_indices))
            )
            is_clean_2panel_drill = (
                pat.category == "Drills"
                and len(all_panels_used) == 2
                and internal_ds == 0
                and not has_consec_center
                and center_ratio <= 0.50
            )
            if has_consec_center and pat.category != "Jacks":
                score += 75.0  # Cấm dậm jack nút giữa 2 nốt liền nhau

            if not is_clean_2panel_drill:
                if 0.22 <= center_ratio <= 0.38 and cross_pad:
                    # Vùng vàng Andamiro: Center làm cầu nối chuyển thế mượt qua cả 2 nửa pad
                    score -= 4.8
                elif 0.18 <= center_ratio <= 0.40:
                    score -= 2.2
                elif center_ratio > 0.42:
                    # Chỉ phạt khi spam Center dày bất thường (>42%)
                    score += (center_ratio - 0.42) * 35.0
                elif center_ratio == 0.0 and n_rows >= 4 and not pat.has_holds and not pat.has_jumps:
                    # Hạn chế dạt hẳn ra 4 góc thiếu trục Center (giữ bản sắc 5-panel PIU)
                    score += 3.5

                # Chỉ phạt Side-Center-Rocking 1 bên lặp dài (>= 4 lần Center mà không đổi nửa pad)
                if len(center_indices) >= 4 and not cross_pad and pat.category != "Drills":
                    score += 18.0

            # (D2) PHRASE DOWNBEAT ACCENT: Đầu câu 4 khuôn (beat % 16 == 0) thưởng điểm nhấn sạch chuẩn Andamiro
            is_phrase_downbeat = (abs(start_beat % 16.0) < 0.02) and (start_beat >= 16.0)
            if is_phrase_downbeat and energy_level >= 0.60 and preferred_grid != "1/16":
                first_taps_cnt = sum(1 for ch in pat.rows[0] if ch in ('1', '2')) if pat.rows else 0
                if first_taps_cnt == 2 and (pat.has_jumps or (pat.has_brackets and target_meter >= 18)):
                    score -= 5.0
                elif pat.has_holds and energy_level < 0.78:
                    score -= 2.5

            # (E) MOVEMENT FAMILY & MUSICAL CONTEXT BONUS & PIU KNOWLEDGE TIER CHECK
            tier_prof = get_tier_profile(target_meter)
            family_val = classified_family.value
            if pat.has_brackets:
                # Phạt nếu dùng bracket ở level thấp (< S13) hoặc bracket phi giải phẫu (chéo xa)
                if not tier_prof.get("allow_brackets", True):
                    score += 45.0
                else:
                    for r_str in pat.rows:
                        active_lanes = [idx for idx, ch in enumerate(r_str) if ch in ("1", "2")]
                        if len(active_lanes) == 2 and not is_anatomical_bracket(active_lanes[0], active_lanes[1]):
                            score += 35.0
                            break

            if preferred_grid == "HOLD_RECOVERY":
                if pat.has_holds:
                    score -= 30.0  # Thưởng tuyệt đối cho nốt Hold hồi máu trước Drop hoặc nghỉ ngơi
            elif preferred_grid in ("HOLD_STREAM", "HOLD_WALK") or choreography_style == "HOLD_STREAM":
                if pat.category == "HoldStreams" or "hold_stream" in pat.tags:
                    score -= 28.0  # Thưởng mạnh cho kỹ năng Cây Hold Đi Chân khi đúng slot/style được yêu cầu
                    # Tap-Hold thật: 1 chân giữ Hold, chân còn lại dậm nốt (1 nút hoặc Bracket 2 nút) trong lúc đang giữ.
                    # Mẫu chỉ có Hold nối đuôi (không có bước dậm dưới Hold) bị phạt để đoạn nghỉ đúng chất Tap-Hold.
                    open_h, taps_under = 0, 0
                    for r_hs in pat.rows:
                        if open_h > 0 and r_hs.count("1") > 0:
                            taps_under += r_hs.count("1")
                        open_h += r_hs.count("2") - r_hs.count("3")
                    eff_hs_m = base_meter if base_meter is not None else target_meter
                    if preferred_grid == "HOLD_WALK" and "crossover_hold_walk" in pat.tags:
                        # Ưu tiên tuyệt đối dải Hold nối tiếp kiểu Imagination; mẫu overlap3 chỉ để điểm xuyết hiếm hoi!
                        if "overlap3" in pat.name:
                            score -= 36.0
                        else:
                            score -= 50.0
                    elif taps_under == 0 and "crossover_hold_walk" not in pat.tags:
                        score += 26.0
                    elif "crossover_hold_walk" in pat.tags and energy_level < 0.45:
                        score += 35.0  # Đoạn nghỉ chậm vẫn ưu tiên Long Hold / Bracket Tap-Hold thay vì Hold-Walk gấp
                    else:
                        # Phân tầng độ dày & kỹ thuật Tap-Hold theo đúng cấp độ:
                        # S15–S17: 1/4 đơn (~4 n/b); S18–S20: 1/8 thưa (~6 n/b);
                        # S21: 1/8 đơn Boss (~7 n/b); S22–S23: mặc định 1/8 đơn Boss, THI THOẢNG (~1/3 số khuôn Hold) điểm xuyết 1-2 cú bấm 2 nút Bracket!
                        if eff_hs_m >= 22:
                            want_occasional_brk = (int(start_beat // 4.0) % 3 == 1)
                            if "boss_bracket_hold" in pat.tags:
                                if want_occasional_brk:
                                    score -= 32.0
                                else:
                                    score += 18.0  # Không dùng mặc định mọi khuôn — để 2/3 khuôn vẫn là Tap-Hold 1 nút gọn gàng!
                            elif taps_under >= 5:
                                score -= (26.0 if not want_occasional_brk else 18.0)
                            else:
                                score += 20.0
                        elif eff_hs_m >= 21:
                            if "boss_bracket_hold" in pat.tags:
                                score += 55.0
                            elif taps_under >= 5:
                                score -= 24.0 + 2.5 * min(6, taps_under)
                            else:
                                score += 18.0  # Không cho S21 nghỉ quá thưa kiểu S15!
                        elif eff_hs_m >= 18:
                            if 4 <= taps_under <= 5:
                                score -= 22.0
                            elif taps_under >= 6:
                                score -= 14.0
                            else:
                                score += 6.0
                        else:
                            if 2 <= taps_under <= 3:
                                score -= 22.0
                            else:
                                score -= 10.0
                    if "canonical-piu" in pat.tags:
                        score -= 10.0
                    # Đoạn nghỉ (energy thấp) KHÔNG dùng mẫu Hold-Stream 1/16 dồn (Hold ngắn liên tục = vẫn spam)
                    if energy_level < 0.45 and abs(_step_beats(pat) - 0.25) < 0.02:
                        score += 40.0
                    # Thưởng Hold nghỉ DÀI: đo độ dài từ hàng mở Hold đầu tiên đến đuôi Hold cuối cùng (tối đa 3.5 beat)
                    head_idx = next((i for i, r_hs in enumerate(pat.rows) if "2" in r_hs), None)
                    tail_idx = max((i for i, r_hs in enumerate(pat.rows) if "3" in r_hs), default=None)
                    if head_idx is not None and tail_idx is not None and tail_idx > head_idx:
                        span_beats = (tail_idx - head_idx) * pat.duration_beats / max(1, len(pat.rows))
                        score -= 7.0 * max(0.0, min(span_beats, 3.5) - 2.0)
            elif preferred_grid == "1/16":
                # KHI ĐANG YÊU CẦU LƯỚI 1/16 (STREAM / BURST):
                # Thưởng cực mạnh cho nốt chạy thuần 1/16 (Twists, Runs, Stairs, Drills)
                is_16th_step = abs(_step_beats(pat) - 0.25) < 0.02
                if is_16th_step:
                    score -= 22.0
                    if not pat.has_holds and not pat.has_brackets and not pat.has_jumps:
                        score -= 12.0
                    if pat.category in ("Twists", "Runs", "Stairs", "Drills", "MarathonRuns"):
                        score -= 16.0
                else:
                    score += 45.0
                if pat.has_holds or pat.has_brackets or pat.has_jumps:
                    score += 60.0  # Tuyệt đối cấm hold/jump/bracket lọt vào slot stream 16th
            elif preferred_grid == "bracket":
                if pat.category == "Brackets" or pat.has_brackets:
                    score -= 16.0
                    if center_ratio > 0.45:
                        score += 28.0  # Tránh spam bracket nút giữa 8 nốt liên tục
            elif preferred_grid == "drop_impact":
                if "drop_impact" in pat.tags and not pat.has_brackets and not pat.has_holds:
                    score -= 26.0  # Điểm nổ Jump phách 0 Drop -> bung luồng chạy!
                elif pat.has_holds:
                    score += 40.0
            elif preferred_grid == "cadence_jump":
                if pat.has_jumps and not pat.has_brackets and not pat.has_holds:
                    score -= 22.0  # Đúng slot Jump nhấn phách từ AI nghe nhạc!
                elif pat.has_brackets or pat.has_holds:
                    score += 40.0
            elif preferred_grid in ("syncopated", "1/8"):
                if preferred_grid == "syncopated" and abs(_step_beats(pat) - 0.25) < 0.02:
                    score -= 6.5
                if preferred_grid == "1/8":
                    if pat.has_holds:
                        score += 18.0  # Không cho Hold lẻ chen vào nhịp chạy 1/8 thường (tránh tụt còn 2-3 nốt/khuôn)
                    else:
                        score -= 5.0

                if pat.has_brackets:
                    score += 40.0  # Tuyệt đối không để Bracket 1 chân rớt vào Verse 1/8
                elif pat.has_jumps and not pat.has_holds:
                    jump_rows = [
                        [ln for ln, ch in enumerate(r) if ch in ('1', '2')]
                        for r in pat.rows
                        if sum(1 for ch in r if ch in ('1', '2')) >= 2
                    ]
                    jump_rows_cnt = len(jump_rows)
                    # Chỉ cho phép 2-foot jump sạch (kể cả 2 đỏ, chéo, 2 bên, góc+giữa từ Jumps_piu_cadence_*), tránh Extracted-Jumps lặp dày
                    is_too_dense_jump = (jump_rows_cnt > 2) or (
                        pat.category != "Jumps" and any(len(lns) == 2 and is_anatomical_bracket(lns[0], lns[1]) for lns in jump_rows)
                    )
                    if is_too_dense_jump:
                        score += 32.0
                    else:
                        max_jump_prob = 0.0
                        if ml_grid_probs is not None:
                            n_gp = len(ml_grid_probs)
                            for r_idx, r_str in enumerate(pat.rows):
                                if sum(1 for ch in r_str if ch in ('1', '2')) >= 2:
                                    tk = int(round((start_beat + r_idx * grid_step) * 4.0))
                                    if 0 <= tk < n_gp:
                                        max_jump_prob = max(max_jump_prob, float(ml_grid_probs[tk, 2]))
                        is_clause_cadence = (abs((start_beat + pat.duration_beats) % 8.0) < 0.05) or is_phrase_downbeat
                        min_j_gap = 5 if eff_base_m <= 11 else (3 if eff_base_m <= 14 else 2)
                        if (
                            eff_base_m >= 10
                            and 1 <= jump_rows_cnt <= 2
                            and getattr(self, "_slots_since_jump", 99) >= min_j_gap
                            and (is_clause_cadence or (eff_base_m >= 15 and max_jump_prob >= 0.48))
                        ):
                            # Thưởng phrasing "la ta ta tá tà -> 2 nút đơn rồi Jump 2 chân đa dạng hình theo phách!"
                            j_bonus = 4.5 if eff_base_m <= 14 else (7.5 + 10.0 * max(0.0, max_jump_prob - 0.42))
                            score -= j_bonus
                        else:
                            score += 24.0 if eff_base_m <= 14 else 14.0

            if energy_level < 0.40:
                # Đoạn êm / breakdown: ưu tiên Hold ngân dài và bước chuyển nhẹ nhàng
                if pat.has_holds:
                    score -= 4.5
                if pat.category == "Jacks":
                    score += 5.0
                elif pat.category == "Drills":
                    score -= 2.0
                if family_val in ("RECOVERY_STEP", "STAIRS", "FORWARD_RUN"):
                    score -= 1.5
            else:
                # Đoạn groove / cao trào: ưu tiên luồng chạy FORWARD_RUN, STAIRS, TWIST mượt mà
                if pat.category in ("Runs", "Stairs", "Twists"):
                    score -= 5.0 * energy_level
                elif pat.category == "Drills":
                    score -= 1.0 * energy_level
                elif pat.category == "Jacks":
                    score += 3.5  # Chỉ điểm xuyết Jack khi hợp nhạc
                elif pat.category == "Jumps":
                    # Đầu câu nhấn nhịp cho phép Jump sạch, tránh spam liên tục
                    score += -1.5 if (abs(start_beat % 8.0) < 0.02 and energy_level >= 0.65) else 2.5

                if family_val == "FORWARD_RUN":
                    score -= 3.0 * energy_level
                elif family_val == "STAIRS":
                    score -= 2.5 * energy_level
                elif family_val == "TECHNICAL_TWIST" and target_meter >= 16:
                    score -= 1.5 * energy_level
                elif family_val == "SIDE_ROCKING":
                    score += 2.0
                elif family_val == "RECOVERY_STEP":
                    if current_load > 24.0:
                        score -= 2.5
                    else:
                        score += 2.0

            # (F) VARIETY: phạt lặp lại fingerprint trong lịch sử 24 cụm gần nhất + phạt lặp family
            reuse_cnt = sum(1 for fp in recent_fps if fp == pat.fingerprint or fp == pat.mirror_fingerprint)
            if reuse_cnt > 0:
                score += reuse_cnt * 7.0

            recent_fams = current_state.recent_families
            if family_val == "BRACKET_ACCENT" and "BRACKET_ACCENT" in recent_fams[-2:]:
                score += 5.0  # Không dồn Bracket liên tục gây gãy luồng chạy
            elif family_val in recent_fams[-2:] and family_val not in ("FORWARD_RUN", "STAIRS"):
                score += 3.0
            elif family_val in recent_fams[-3:] and family_val in ("FORWARD_RUN", "STAIRS"):
                score += 1.2

            # (G) PAD-CROSSING CONTINUATION: thưởng khi tiếp tục flow cross-pad
            if test_state.right_foot.primary_lane in (3, 4) and current_state.left_foot.primary_lane in (0, 1):
                score -= 2.0

            # (H) ML SUB-BEAT RHYTHM ALIGNMENT: khớp từng vạch 1/16 với xác suất cảm nhạc của Micro-ML
            if ml_grid_probs is not None:
                n_probs = len(ml_grid_probs)
                t_start = int(round(start_beat * 4.0))
                t_end = min(n_probs, int(round((start_beat + pat.duration_beats) * 4.0)))
                if t_end > t_start:
                    tap_by_tick: Dict[int, int] = {}
                    hold_ticks = set()
                    open_h = set()
                    for idx, row in enumerate(pat.rows):
                        tk = int(round((start_beat + idx * grid_step) * 4.0))
                        taps_here = sum(1 for c in row if c in ('1', '2'))
                        tap_by_tick[tk] = taps_here
                        for ln, ch in enumerate(row):
                            if ch == '2':
                                open_h.add(ln)
                            elif ch == '3':
                                open_h.discard(ln)
                        if open_h:
                            hold_ticks.add(tk)

                    ml_bonus = 0.0
                    for tk in range(t_start, t_end):
                        p_note = float(ml_grid_probs[tk, 0])
                        p_hold = float(ml_grid_probs[tk, 1])
                        p_jump = float(ml_grid_probs[tk, 2])
                        taps_here = tap_by_tick.get(tk, 0)
                        if taps_here >= 1:
                            ml_bonus += (p_note - 0.36) * 3.8
                            if taps_here >= 2:
                                ml_bonus += (p_jump - 0.16) * 6.0
                        else:
                            ml_bonus += (0.36 - p_note) * 2.0
                        if tk in hold_ticks:
                            ml_bonus += (p_hold - 0.22) * 2.5

                    span_scale = max(1.0, (t_end - t_start) / 8.0)
                    score -= ml_bonus / span_scale

            # (H2) DDC AUDIO ONSET BEAT-SNAP & PER-ROW FREQUENCY-TO-PANEL MAPPING:
            # Khớp từng vạch 1/16 với đỉnh xung âm thanh DDC thực tế (bắt beat nhạy như DDC!)
            # và phân tầng tần số: Kick/Sub-Bass -> hàng dưới (0=↙, 4=↘) & tâm (2=⏹); Vocal/Synth cao -> hàng trên (1=↖, 3=↗)
            if ddc_tick_grid is not None and len(ddc_tick_grid) > 0:
                n_ddc = len(ddc_tick_grid)
                t_s = int(round(start_beat * 4.0))
                t_e = min(n_ddc, int(round((start_beat + pat.duration_beats) * 4.0)))
                if t_e > t_s:
                    row_by_tk: Dict[int, str] = {}
                    for idx_r, r_str in enumerate(pat.rows):
                        tk_r = int(round((start_beat + idx_r * grid_step) * 4.0))
                        row_by_tk[tk_r] = r_str

                    ddc_onset_bonus = 0.0
                    ddc_pitch_bonus = 0.0
                    sustain_sum = 0.0
                    active_ticks = 0
                    for tk in range(t_s, t_e):
                        on_v = float(ddc_tick_grid[tk, 0])
                        bass_v = float(ddc_tick_grid[tk, 1])
                        high_v = float(ddc_tick_grid[tk, 2])
                        sus_v = float(ddc_tick_grid[tk, 3])
                        sustain_sum += sus_v

                        r_str = row_by_tk.get(tk)
                        if r_str is not None:
                            tapped_lns = [ln for ln, ch in enumerate(r_str) if ch in ('1', '2')]
                        else:
                            tapped_lns = []

                        if tapped_lns:
                            active_ticks += 1
                            # Thưởng mạnh khi nốt rơi đúng đỉnh Onset DDC; phạt nhẹ nếu rải vào khoảng lặng
                            ddc_onset_bonus += (on_v - 0.34) * 5.2
                            # Đỉnh kép Kick + Snare mạnh -> thưởng Jump/Bracket đúng phách nổ
                            if len(tapped_lns) >= 2 and (bass_v >= 0.50 or on_v >= 0.72):
                                ddc_onset_bonus += 2.8 * (on_v + 0.5 * bass_v)

                            # Phân tầng bàn nhảy theo tần số từng nốt:
                            low_cnt = sum(1 for ln in tapped_lns if ln in (0, 2, 4))
                            high_cnt = sum(1 for ln in tapped_lns if ln in (1, 3))
                            frac_low = low_cnt / len(tapped_lns)
                            frac_high = high_cnt / len(tapped_lns)
                            freq_diff = high_v - bass_v
                            if freq_diff > 0.10:
                                # Âm cao / Vocal / Lead Synth -> ưu tiên hàng trên (1=↖, 3=↗)
                                ddc_pitch_bonus += min(1.0, freq_diff * 1.8) * (frac_high - 0.35) * 3.4
                            elif freq_diff < -0.10:
                                # Âm trầm / Kick / Sub-Bass -> ưu tiên hàng dưới (0=↙, 4=↘) & tâm (2=⏹)
                                ddc_pitch_bonus += min(1.0, (-freq_diff) * 1.8) * (frac_low - 0.45) * 3.4
                        else:
                            # Hàng trống trùng khoảng lặng âm thanh -> tạo độ thở đúng nhịp nhạc!
                            ddc_onset_bonus += (0.30 - on_v) * 2.2

                    span_ticks = max(1, t_e - t_s)
                    scale_ddc = max(1.0, span_ticks / 8.0)
                    score -= (ddc_onset_bonus / scale_ddc)
                    score -= (ddc_pitch_bonus / max(1.0, active_ticks / 4.0))

                    # Đoạn nhạc ngân dài (sustain cao, ít xung trống) -> thưởng Hold / Tap-Hold để hồi sức theo ca sĩ
                    avg_sustain = sustain_sum / span_ticks
                    if avg_sustain >= 0.42 and energy_level < 0.65 and pat.has_holds:
                        score -= 4.5 * avg_sustain

            # Thưởng nhẹ các cụm Motif Stepmaker chuẩn PIU (Staircase / Smooth Twist / Center Anchor / Drop Impact)
            if "motif" in pat.tags:
                score -= 3.2

            # (I) MUSICAL EAR — PITCH-TO-PANEL MAPPING & CHORUS MOTIF MEMORY (chuẩn stepmaker Andamiro)
            # 1. Pitch-to-Panel: giai điệu đi lên cao -> ưu tiên góc trên (UL=1, UR=3); trầm xuống -> góc dưới (DL=0, DR=4)
            if melody_height is not None and pat.rows:
                _panel_y = (0.0, 1.0, 0.5, 1.0, 0.0)
                row_ys = []
                for r_str in pat.rows:
                    ys_here = [_panel_y[ln] for ln, ch in enumerate(r_str) if ch in ('1', '2')]
                    if ys_here:
                        row_ys.append(sum(ys_here) / len(ys_here))
                if row_ys:
                    avg_y = sum(row_ys) / len(row_ys)
                    # Thưởng khớp độ cao tương đối của giai điệu (tối đa -2.4 điểm)
                    score -= 2.4 * max(0.0, 1.0 - abs(avg_y - float(melody_height)) * 1.4)
                    # Thưởng cùng hướng lên/xuống giữa giai điệu và bước chân (tối đa -1.6 điểm)
                    if len(row_ys) >= 2 and abs(float(melody_slope)) >= 0.15:
                        mid_y = len(row_ys) // 2
                        pat_slope = (sum(row_ys[mid_y:]) / max(1, len(row_ys) - mid_y)) - (sum(row_ys[:mid_y]) / max(1, mid_y))
                        if pat_slope * float(melody_slope) > 0.0:
                            score -= min(1.6, abs(pat_slope) * abs(float(melody_slope)) * 3.0)

            # 2. Phrasing & Chorus Motif Memory:
            #    - Đối xứng câu 4/8 khuôn (4 khuôn A -> 4 khuôn Mirror(A)) hoặc lặp Điệp khúc 1 -> Điệp khúc 2!
            if motif_fingerprints:
                if pat.mirror_fingerprint in motif_fingerprints:
                    score -= 10.5  # Ưu tiên mạnh bản Mirror đối xứng Trái <-> Phải của câu trước!
                elif pat.fingerprint in motif_fingerprints:
                    score -= 5.0   # Tái sử dụng motif vũ đạo có chủ đích của Điệp khúc / câu nhạc

            # (J) CONTROLLED RANDOMNESS: thêm jitter nhỏ để phá vòng xoay cố định
            score += self._jitter_rng.uniform(-0.9, 0.9)

            scored_candidates.append((pat, test_state, trace_events, classified_family, score))

        if not scored_candidates:
            reasons = [f"{log['pattern']}: {log['reason']}" for log in self.rejected_candidates_log if log['beat'] == start_beat]
            raise PatternSelectionError(
                f"Toàn bộ {len(candidates)} candidates ({target_duration}b) bị reject tại Beat {start_beat:.2f}.\n"
                f"Lý do chi tiết:\n" + "\n".join(reasons[:5])
            )

        scored_candidates.sort(key=lambda x: x[4])
        best_pat, final_state, final_trace, family, _ = scored_candidates[0]

        final_state.recent_fingerprints.append(best_pat.fingerprint)
        if len(final_state.recent_fingerprints) > 24:
            final_state.recent_fingerprints.pop(0)

        final_state.recent_families.append(family.value)
        if len(final_state.recent_families) > 12:
            final_state.recent_families.pop(0)

        # Cập nhật last_active_single khớp 100% với cách đếm prev_active của ChartValidator
        cur_last_single = current_state.last_active_single
        for ev in final_trace:
            if ev.left_assigned and not ev.right_assigned:
                cur_last_single = ("L", tuple(sorted(ev.left_assigned)), ev.time_sec)
            elif ev.right_assigned and not ev.left_assigned:
                cur_last_single = ("R", tuple(sorted(ev.right_assigned)), ev.time_sec)
            elif ev.left_assigned and ev.right_assigned:
                cur_last_single = None
        final_state.last_active_single = cur_last_single

        # Cập nhật bộ đếm đa dạng kỹ năng cho slot kế tiếp
        if best_pat.category == self._last_chosen_cat:
            self._consecutive_cat_count += 1
        else:
            self._last_chosen_cat = best_pat.category
            self._consecutive_cat_count = 1
        self._last_had_bracket = (best_pat.has_brackets or best_pat.category == "Brackets")
        self._last_had_jump = bool(best_pat.has_jumps and not best_pat.has_brackets)
        if self._last_had_jump:
            self._slots_since_jump = 0
        else:
            self._slots_since_jump = getattr(self, "_slots_since_jump", 0) + 1
        if not best_pat.has_brackets and best_pat.category != "Brackets":
            added_jp = False
            for r_str in best_pat.rows:
                al = [ln for ln, ch in enumerate(r_str) if ch in ('1', '2')]
                if len(al) == 2:
                    self._recent_jump_pairs.append((al[0], al[1]))
                    added_jp = True
            if added_jp and len(self._recent_jump_pairs) > 6:
                self._recent_jump_pairs = self._recent_jump_pairs[-6:]

        # Cập nhật mạch run cho slot tiếp theo (chặn run nối dài qua nhiều slot).
        best_step = best_pat.duration_beats / max(1, len(best_pat.rows))
        if abs(best_step - 0.25) < 1e-6 or abs(best_step - 0.5) < 1e-6:
            still_continues = (
                self._run_len > 0
                and abs(self._run_step - best_step) < 1e-6
                and 0.0 <= dt_to_prev < 0.28
            )
            if still_continues:
                self._run_len += self._leading_single_run(best_pat.rows)
            else:
                self._run_len = self._trailing_single_run(best_pat.rows)
            self._run_step = best_step
        else:
            self._run_len = 0
            self._run_step = 0.0
        if final_trace:
            self._run_last_time = final_trace[-1].time_sec
        tail_singles = [
            al[0] for r_t in best_pat.rows
            for al in ([i for i, ch in enumerate(r_t) if ch in ("1", "2")],)
            if len(al) == 1
        ]
        self._last_tail_lanes = tail_singles[-2:] if tail_singles else []

        return best_pat, final_state, final_trace