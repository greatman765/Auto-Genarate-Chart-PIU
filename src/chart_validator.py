import json
import os
from typing import Dict, List, Tuple, Optional

from src.app_paths import resource_path
from src.hold_validator import HoldValidator
from src.foot_solver import FootSolver
from src.foot_state import FootState, FootTraceEvent
from src.timing import PiecewiseTimingMap


class ChartValidationError(Exception):
    pass


_RUN_RULES_CACHE = None
_LEVEL_NPS_CACHE = None


def _load_run_rules() -> dict:
    """Lazy-load ngưỡng run theo level từ run_rules.json (trả {} nếu thiếu)."""
    global _RUN_RULES_CACHE
    if _RUN_RULES_CACHE is not None:
        return _RUN_RULES_CACHE
    path = resource_path("assets", "config", "run_rules.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            _RUN_RULES_CACHE = json.load(fh).get("levels", {})
    except (OSError, ValueError, TypeError):
        _RUN_RULES_CACHE = {}
    return _RUN_RULES_CACHE


def _load_target_nps(target_meter: int) -> Optional[float]:
    global _LEVEL_NPS_CACHE
    if _LEVEL_NPS_CACHE is None:
        path = resource_path("assets", "config", "level_profiles.json")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                _LEVEL_NPS_CACHE = json.load(fh)
        except (OSError, ValueError, TypeError):
            _LEVEL_NPS_CACHE = {}
    profile = _LEVEL_NPS_CACHE.get(f"S{target_meter}", {}) if isinstance(_LEVEL_NPS_CACHE, dict) else {}
    try:
        return float(profile.get("target_nps"))
    except (TypeError, ValueError):
        return None


def _load_max_stream_length(target_meter: int) -> float:
    if target_meter >= 21:
        # Cấp độ Boss / Stamina Marathon (S21-S23): Không áp trần cưỡng bức ngắn,
        # cho phép sấy marathon hàng ngàn nốt như chart Arcade gốc (Gargoyle S23 chạy 2.200 nốt liên tục).
        return 9999.0
    global _LEVEL_NPS_CACHE
    if _LEVEL_NPS_CACHE is None:
        path = resource_path("assets", "config", "level_profiles.json")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                _LEVEL_NPS_CACHE = json.load(fh)
        except (OSError, ValueError, TypeError):
            _LEVEL_NPS_CACHE = {}
    profile = _LEVEL_NPS_CACHE.get(f"S{target_meter}", {}) if isinstance(_LEVEL_NPS_CACHE, dict) else {}
    try:
        return float(profile.get("max_stream_length", 48.0))
    except (TypeError, ValueError):
        return 48.0
    except (TypeError, ValueError):
        return 48.0


def _run_grid_of(dt_beats: float) -> Optional[str]:
    if abs(float(dt_beats) - 0.25) <= 0.02:
        return "1/16"
    if abs(float(dt_beats) - 0.5) <= 0.02:
        return "1/8"
    return None


class ChartValidator:
    @classmethod
    def validate_full_chart(
        cls,
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        target_meter: int,
        warps: Optional[List[Tuple[float, float]]] = None,
        strict_smoothness: bool = False,
        foot_trace: Optional[List[FootTraceEvent]] = None,
        max_run_16_override: Optional[float] = None
    ) -> Tuple[bool, List[str], Dict[str, float]]:
        errors = []
        warps = warps or []
        sorted_beats = sorted(event_map.keys())

        if not sorted_beats:
            raise ChartValidationError("Chart sinh ra không có bất kỳ event nào (0 playable notes).")

        playable_notes = 0
        total_time_span = timing_map.beat_to_time(sorted_beats[-1]) - timing_map.beat_to_time(sorted_beats[0])
        # 6 hình 3 nút chụm chân (Triple-Bracket Jump) hợp lệ 100% bằng 2 chân qua tâm ⏹ ở S16+
        valid_triple_shapes = {
            frozenset((1, 2, 4)),  # 01101 (↖+⏹+↘)
            frozenset((0, 2, 3)),  # 10110 (↙+⏹+↗)
            frozenset((0, 1, 2)),  # 11100 (3 nút bên trái)
            frozenset((2, 3, 4)),  # 00111 (3 nút bên phải)
            frozenset((0, 2, 4)),  # 10101 (chữ V dưới)
            frozenset((1, 2, 3)),  # 01110 (chữ V trên)
        }
        triple_rows_count = 0
        last_triple_beat = -99.0

        for b in sorted_beats:
            row = event_map[b]
            if len(row) != 5:
                errors.append(f"Beat {b}: Chiều dài row != 5 ('{row}')")
            for c in row:
                if c not in ('0', '1', '2', '3'):
                    errors.append(f"Beat {b}: Ký tự không hợp lệ '{c}' trong row '{row}'")
                if c in ('1', '2'):
                    playable_notes += 1
            if b < 0.0:
                errors.append(f"Beat {b}: Event rơi vào beat âm.")

            # CHỐT CHẶN VẬT LÝ & THẨM MỸ PUMP-SINGLE:
            # - Cấm tuyệt đối >= 4 nút cùng lúc (không thể dậm bằng 2 chân).
            # - 3 nút chụm chân (Triple-Bracket Jump): chỉ cho phép từ S16+, đúng 6 hình qua tâm ⏹ và giãn >= 0.70 beat (cấm spam!).
            active_lanes = [ln for ln, c in enumerate(row) if c in ('1', '2')]
            active_taps_count = len(active_lanes)
            if active_taps_count >= 4:
                errors.append(f"Beat {b}: Hàng có {active_taps_count} nút cùng lúc ('{row}'), con người không thể dậm bằng 2 chân!")
            elif active_taps_count == 3:
                if target_meter < 16 or frozenset(active_lanes) not in valid_triple_shapes:
                    errors.append(f"Beat {b}: Hàng có 3 nút cùng lúc ('{row}') không hợp lệ ở S{target_meter}!")
                elif (b - last_triple_beat) < 0.70 - 1e-6:
                    errors.append(f"Beat {b}: Spam 3 nút chụm chân quá sát nhau ({b - last_triple_beat:.2f} beat < 0.70 beat)!")
                else:
                    triple_rows_count += 1
                    last_triple_beat = b

            for w_start, w_end in warps:
                if w_start <= b < w_end and any(c in ('1', '2', '3') for c in row):
                    errors.append(f"Beat {b}: Note nằm trong khoảng Warp [{w_start}, {w_end}].")

        if playable_notes == 0:
            raise ChartValidationError("Chart có đúng 0 playable note.")
        if triple_rows_count > max(12, int(playable_notes * 0.04)):
            errors.append(f"Tỷ lệ nốt 3 nút chụm chân quá dày ({triple_rows_count} hàng), vi phạm quy tắc chống spam!")

        holds_ok, hold_errors = HoldValidator.validate_event_map_holds(event_map)
        if not holds_ok:
            errors.extend(hold_errors)

        state = FootState()
        state.reset_initial(timing_map.beat_to_time(sorted_beats[0]))

        jump_count = 0
        hold_count = 0
        max_accumulated_load = 0.0

        # ── Smoothness metrics (luôn ghi stats; chỉ error khi strict_smoothness=True)
        double_steps = 0
        jacks = 0
        density_spikes = 0
        longest_run = {"1/8": 0, "1/16": 0}
        notes_per_measure: Dict[int, int] = {}
        prev_active = None        # (foot, lanes:set, time_sec)
        prev_row_beat = None
        run_grid = None
        run_length = 0
        run_start_beat = 0.0
        run_rules = _load_run_rules().get(f"S{target_meter}", {})
        target_nps = _load_target_nps(target_meter)

        # Assignment chân THẬT do generator quyết định. KHÔNG tự solve lại để phán DS:
        # FootSolver thuần tie-break khác solve_sub_pattern -> DS giả (QA phase4 seed 5202
        # beat 364.5: generator L[2]->R[3] mượt, solve lại R[2]->R[3]).
        trace_assign: Dict[float, Tuple[List[int], List[int]]] = {}
        if foot_trace:
            for ev in foot_trace:
                trace_assign[round(float(ev.beat), 6)] = (
                    list(ev.left_assigned or []), list(ev.right_assigned or [])
                )

        def _finalize_run(grid: Optional[str], length: int, start_beat: float) -> None:
            if not grid or length <= 0:
                return
            # Stats luôn đầy đủ cho CẢ 2 grid; nhưng chỉ 1/16 mới là rule mượt.
            if length > longest_run.get(grid, 0):
                longest_run[grid] = length
            if not strict_smoothness or not run_rules or grid != "1/16":
                return
            max_limit = _load_max_stream_length(target_meter)
            if target_meter <= 16:
                rule = run_rules.get(grid, {}) if run_rules else {}
                try:
                    p90 = float(rule["len_p90"])
                    limit = min(max_limit, p90)
                except (KeyError, TypeError, ValueError):
                    limit = max_limit
            else:
                limit = max_limit
            if max_run_16_override is not None:
                limit = max(limit, float(max_run_16_override))

            if length > limit:
                errors.append(
                    f"Run 1/16 dài {length} tại beat {start_beat:.3f} vượt trần cho phép {limit:.1f} "
                    f"(level S{target_meter})."
                )

        for b in sorted_beats:
            row = event_map[b]
            taps = sum(1 for c in row if c in ('1', '2'))
            if taps >= 2:
                jump_count += 1
            if '2' in row:
                hold_count += 1

            measure_idx = int(b // 4.0)
            notes_per_measure[measure_idx] = notes_per_measure.get(measure_idx, 0) + taps

            current_time = timing_map.beat_to_time(b)
            is_single_tap = (taps == 1 and '2' not in row and '3' not in row)
            step_grid = _run_grid_of(b - prev_row_beat) if (is_single_tap and prev_row_beat is not None) else None
            if is_single_tap and step_grid is not None:
                if run_grid == step_grid:
                    run_length += 1
                else:
                    _finalize_run(run_grid, run_length, run_start_beat)
                    run_grid = step_grid
                    run_length = 1
                    run_start_beat = b
            else:
                _finalize_run(run_grid, run_length, run_start_beat)
                run_grid = None
                run_length = 0
            prev_row_beat = b

            success, next_state, cost, reason, l_assign, r_assign = FootSolver.solve_row_assignment(
                state, row, b, timing_map, target_meter, False
            )

            if not success:
                errors.append(f"Beat {b:.3f} ('{row}'): Vi phạm cơ học chân -> {reason}")
                break

            # Metric DS/JACK chuẩn QA giai đoạn 3: xét chân đang đạm duy nhất,
            # bracket [0,2] -> [1] là DS, [0,2] -> [2] là jack.
            # Ưu tiên assignment thật từ foot_trace. Giải lại bằng FootSolver chỉ là dự phòng
            # để đếm stats — tie-break của nó khác generator nên KHÔNG được kết luận DS.
            assigned = trace_assign.get(round(float(b), 6))
            authoritative = assigned is not None
            if authoritative:
                left_lanes, right_lanes = assigned
            else:
                left_lanes, right_lanes = list(l_assign or []), list(r_assign or [])
            cur_active = None
            if left_lanes and not right_lanes:
                cur_active = ("L", set(left_lanes), current_time)
            elif right_lanes and not left_lanes:
                cur_active = ("R", set(right_lanes), current_time)
            if prev_active and cur_active and prev_active[0] == cur_active[0]:
                dt = cur_active[2] - prev_active[2]
                opp_foot = "R" if cur_active[0] == "L" else "L"
                # Tap-Hold chuẩn PIU: 1 chân đang giữ Hold cố định, chân tự do bước nhịp 1/8 KHÔNG phải lỗi double-step!
                # S18+ (Boss 190-230 BPM): 1/8 có dt ~ 0.13-0.16s; dưới S18: dt >= 0.155s.
                tap_hold_min_dt = 0.130 if target_meter >= 18 else 0.155
                is_valid_tap_hold = (opp_foot in state.active_holds.values()) and (dt >= tap_hold_min_dt)
                if 0.0 <= dt < 0.28 and not is_valid_tap_hold:
                    new_lanes = cur_active[1] - prev_active[1]
                    if new_lanes:
                        double_steps += 1
                        if strict_smoothness and authoritative:
                            errors.append(
                                f"Beat {b:.3f}: phát hiện double-step (cùng chân {cur_active[0]} "
                                f"chuyển sang lane mới {sorted(new_lanes)} trong {dt:.3f}s)."
                            )
                    else:
                        jacks += 1
            prev_active = cur_active

            if next_state.load_tracker.accumulated_load > max_accumulated_load:
                max_accumulated_load = next_state.load_tracker.accumulated_load

            state = next_state

        _finalize_run(run_grid, run_length, run_start_beat)

        # Chỉ số khối lượng, không phải lỗi cơ học — chart 1/16 đỉnh luôn vượt target_nps.
        if target_nps is not None:
            for m_idx, n_count in sorted(notes_per_measure.items()):
                m_sec = timing_map.beat_to_time((m_idx + 1) * 4.0) - timing_map.beat_to_time(m_idx * 4.0)
                if m_sec <= 0.0:
                    continue
                if n_count > 1.35 * target_nps * m_sec:
                    density_spikes += 1

        stats = {
            "playable_notes": float(playable_notes),
            "jumps": float(jump_count),
            "holds": float(hold_count),
            "duration_sec": total_time_span,
            "max_accumulated_load": round(max_accumulated_load, 2),
            "double_steps": float(double_steps),
            "jacks": float(jacks),
            "longest_run_1_8": float(longest_run["1/8"]),
            "longest_run_1_16": float(longest_run["1/16"]),
            "nps": round(playable_notes / total_time_span, 3) if total_time_span > 0 else 0.0,
            "density_spikes": float(density_spikes),
            "ds_authoritative": 1.0 if trace_assign else 0.0
        }

        return len(errors) == 0, errors, stats
