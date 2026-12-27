"""
Biomechanical Pump It Up Virtual Human Dancer Simulator & Auto-Fixer.

Mô phỏng cơ thể người nhảy PIU thật trên thảm Arcade chuẩn kích thước (mm):
- Pump-Single (5 panel): 1 người nhảy ảo với tọa độ chân Trái/Phải (mm), góc xoay hông liên tục (-180°..+180°),
  góc giày Bracket (270mm), tốc độ vung chân (m/s), tải thể lực và chốt chống kẹt Hold / vặn khớp / Double-Step.
- Co-op x2 (10 panel): 2 người nhảy ảo (P1 & P2) đồng thời trên thảm đôi, phát hiện va chạm nút & va chạm hông/vai.
- Auto-Fixer: Khi người nhảy ảo phát hiện lỗi nghiêm trọng (RED), tự động sửa cục bộ đúng 1–3 nốt (giữ nguyên nhịp beat
  và tính toàn vẹn Hold) rồi cho nhảy thử lại đến khi sạch lỗi trước khi xuất .ssc.
- Standalone .ssc Inspector & Fixer: Cho phép nạp bất kỳ file .ssc có sẵn nào để người nhảy ảo chấm điểm, tự fix
  (luôn tạo backup .ssc.bak trước khi lưu _fixed.ssc) và xuất trang HTML5 mô phỏng trực quan khớp nhạc.
"""

from __future__ import annotations

import copy
import math
import os
import re
import shutil
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from src.foot_solver import FootSolver, ALLOWED_BRACKETS
from src.foot_state import FootState, FootTraceEvent, BodyOrientation
from src.hold_validator import HoldValidator
from src.timing import PiecewiseTimingMap


# Tọa độ vật lý thật (đơn vị: mm) chuẩn thảm Pump It Up Arcade quanh tâm panel 2 (0, 0)
SINGLE_PANEL_MM: Dict[int, Tuple[float, float]] = {
    0: (-183.0, -116.0),  # DL ↙
    1: (-185.0,  106.0),  # UL ↖
    2: (   0.0,    0.0),  # C  ⏹
    3: ( 184.0,  106.0),  # UR ↗
    4: ( 185.0, -116.0),  # DR ↘
}

# Thảm đôi Co-op x2 (10 panel: P1 = 0..4 bên trái, P2 = 5..9 bên phải, khoảng cách tâm 2 pad = 740mm)
COOP_PAD_HALF_SEP_MM = 370.0
COOP_PANEL_MM: Dict[int, Tuple[float, float]] = {
    **{i: (SINGLE_PANEL_MM[i][0] - COOP_PAD_HALF_SEP_MM, SINGLE_PANEL_MM[i][1]) for i in range(5)},
    **{i + 5: (SINGLE_PANEL_MM[i][0] + COOP_PAD_HALF_SEP_MM, SINGLE_PANEL_MM[i][1]) for i in range(5)},
}

ALL_SINGLE_PAIRS: List[Tuple[int, int]] = [
    (0, 4), (1, 3), (0, 3), (1, 4),
    (0, 2), (1, 2), (2, 3), (2, 4),
]

COOP_ALLOWED_BRACKETS: Set[Tuple[int, int]] = {
    (0, 2), (1, 2), (2, 3), (2, 4),
    (5, 7), (6, 7), (7, 8), (7, 9),
    (3, 6), (4, 5),  # Cầu giữa 2 bàn nhảy (Center-bridge brackets chạm cạnh)
}


@dataclass
class DancerIssue:
    beat: float
    time_sec: float
    measure: int
    severity: str  # "CRITICAL" | "WARNING"
    code: str      # DOUBLE_STEP | HOLD_LEG_TANGLE | OVER_TWIST | REVERSE_ANKLE_BRACKET | IMPOSSIBLE_VELOCITY | FAST_JACK | SOLVER_FAIL | COOP_PANEL_COLLISION | COOP_BODY_COLLISION
    player: str    # "P1" | "P2" | "COOP"
    message: str
    row: str = ""


@dataclass
class DancerFrame:
    beat: float
    time_sec: float
    row: str
    l_lanes: List[int]
    r_lanes: List[int]
    l_xy: Tuple[float, float]
    r_xy: Tuple[float, float]
    com_xy: Tuple[float, float]
    hip_yaw_deg: float
    l_shoe_deg: float
    r_shoe_deg: float
    active_holds: Dict[int, str]
    stress: float  # 0..100
    issues: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DancerReport:
    chart_mode: str  # "single" | "coop_x2"
    target_meter: int
    total_events: int
    playability_score: float  # 0..100
    critical_count: int
    warning_count: int
    max_hip_twist_deg: float
    max_foot_vel_ms: float
    avg_stress: float
    fixes_applied: int = 0
    fix_log: List[str] = field(default_factory=list)
    issue_counts: Dict[str, int] = field(default_factory=dict)
    issues: List[DancerIssue] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "chart_mode": self.chart_mode,
            "target_meter": self.target_meter,
            "total_events": self.total_events,
            "playability_score": round(self.playability_score, 1),
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "max_hip_twist_deg": round(self.max_hip_twist_deg, 1),
            "max_foot_vel_ms": round(self.max_foot_vel_ms, 2),
            "avg_stress": round(self.avg_stress, 1),
            "fixes_applied": self.fixes_applied,
            "fix_log": list(self.fix_log[:30]),
            "issue_counts": dict(self.issue_counts),
            "issues": [asdict(it) for it in self.issues[:120]],
        }


def _avg_xy(lanes: Set[int], coord_map: Dict[int, Tuple[float, float]], fallback: Tuple[float, float]) -> Tuple[float, float]:
    if not lanes:
        return fallback
    xs = [coord_map[ln][0] for ln in lanes if ln in coord_map]
    ys = [coord_map[ln][1] for ln in lanes if ln in coord_map]
    if not xs:
        return fallback
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def _compute_hip_yaw_deg(l_xy: Tuple[float, float], r_xy: Tuple[float, float], prev_yaw: float) -> float:
    """
    Tính góc xoay hông liên tục (-180°..+180°) từ vị trí 2 bàn chân:
    0° = nhìn thẳng màn hình (+Y), +90° = quay mặt sang phải (+X), -90° = quay mặt sang trái (-X), ±180° = quay lưng.
    """
    vx = r_xy[0] - l_xy[0]
    vy = r_xy[1] - l_xy[1]
    if math.hypot(vx, vy) < 15.0:
        return prev_yaw
    # Vector hướng ngực = xoay (R - L) ngược chiều kim đồng hồ 90° -> (-vy, +vx)
    fx = -vy
    fy = vx
    return math.degrees(math.atan2(fx, fy))


def _angle_diff_deg(a: float, b: float) -> float:
    """Hiệu góc ngắn nhất (-180°..+180°)."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return d


def _compute_shoe_deg(lanes: Set[int], hip_yaw: float, coord_map: Dict[int, Tuple[float, float]]) -> float:
    """Tính góc hướng mũi giày (độ, 0° = +Y); nếu kẹp Bracket 2 nút thì hướng giày theo đường nối 2 panel."""
    if len(lanes) == 2:
        a, b = sorted(lanes)
        if a in coord_map and b in coord_map:
            ax, ay = coord_map[a]
            bx, by = coord_map[b]
            # Chọn chiều gót->mũi gần với hip_yaw nhất
            ang1 = math.degrees(math.atan2(bx - ax, by - ay))
            ang2 = math.degrees(math.atan2(ax - bx, ay - by))
            if abs(_angle_diff_deg(ang1, hip_yaw)) <= abs(_angle_diff_deg(ang2, hip_yaw)):
                return ang1
            return ang2
    return hip_yaw


def _strip_gimmick_braces(row_raw: str) -> str:
    """Gỡ thẻ PumpSanity {102}/{202}/{108}/{110}/{120} về ký tự nốt thuần ('0','1','2','3')."""
    out = []
    i = 0
    n = len(row_raw)
    while i < n:
        ch = row_raw[i]
        if ch == "{":
            j = row_raw.find("}", i)
            if j != -1:
                inner = row_raw[i + 1:j]
                if inner.endswith("8"):  # Fake decoy note {108} -> bỏ qua không bắt người chơi dậm!
                    out.append("0")
                else:
                    out.append(inner[0] if inner and inner[0] in "01234" else "0")
                i = j + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


class HumanDancerSimulator:
    """
    Bộ mô phỏng người nhảy Pump It Up thực thụ + Auto-Fixer cho cả Single (5 nút) và Co-op x2 (10 nút).
    """

    # =========================================================================
    # 1. MÔ PHỎNG PUMP-SINGLE (5 PANEL)
    # =========================================================================
    @classmethod
    def simulate_single(
        cls,
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        target_meter: int = 18,
        foot_trace: Optional[List[FootTraceEvent]] = None,
        collect_frames: bool = True,
    ) -> Tuple[DancerReport, List[FootTraceEvent]]:
        """
        Cho 1 người nhảy ảo đứng trên thảm 5 nút nhảy thử toàn bộ chart.
        Trả về `(DancerReport, simulated_foot_traces)`.
        """
        sorted_beats = sorted(event_map.keys())
        if not sorted_beats:
            empty = DancerReport(
                chart_mode="single", target_meter=target_meter, total_events=0,
                playability_score=100.0, critical_count=0, warning_count=0,
                max_hip_twist_deg=0.0, max_foot_vel_ms=0.0, avg_stress=0.0,
            )
            return empty, []

        trace_lookup: Dict[float, Tuple[List[int], List[int]]] = {}
        if foot_trace:
            for ev in foot_trace:
                trace_lookup[round(float(ev.beat), 4)] = (
                    list(ev.left_assigned or []),
                    list(ev.right_assigned or []),
                )

        state = FootState()
        first_t = timing_map.beat_to_time(sorted_beats[0])
        state.reset_initial(first_t)

        l_xy = SINGLE_PANEL_MM[0]
        r_xy = SINGLE_PANEL_MM[4]
        hip_yaw = 0.0
        l_last_time = first_t - 0.5
        r_last_time = first_t - 0.5
        prev_active: Optional[Tuple[str, Set[int], float]] = None
        consec_extreme_twist = 0

        issues: List[DancerIssue] = []
        frames: List[Dict[str, Any]] = []
        sim_traces: List[FootTraceEvent] = []
        stress_values: List[float] = []
        max_twist = 0.0
        max_vel = 0.0
        tap_hold_min_dt = 0.130 if target_meter >= 18 else 0.155

        for b in sorted_beats:
            row = event_map[b]
            if len(row) != 5:
                continue
            t_sec = timing_map.beat_to_time(b)
            m_idx = int(b // 4.0)
            row_issues: List[DancerIssue] = []

            prev_l_xy = l_xy
            prev_r_xy = r_xy
            prev_yaw = hip_yaw
            state_before = state.clone()

            ok, next_state, mech_cost, reason, l_assign, r_assign = FootSolver.solve_row_assignment(
                state, row, b, timing_map, target_meter, False
            )

            if not ok or next_state is None:
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="SOLVER_FAIL", player="P1",
                    message=f"Bước không thể thực hiện ({row}): {reason}", row=row,
                )
                row_issues.append(iss)
                issues.append(iss)
                # Tiếp tục mô phỏng sau lỗi bằng trạng thái sạch hơn để quét trọn cả bài
                if collect_frames:
                    frames.append({
                        "b": round(b, 4), "t": round(t_sec, 3), "row": row,
                        "l": sorted(state.left_foot.occupied_lanes),
                        "r": sorted(state.right_foot.occupied_lanes),
                        "l_xy": [round(l_xy[0], 1), round(l_xy[1], 1)],
                        "r_xy": [round(r_xy[0], 1), round(r_xy[1], 1)],
                        "com": [round(0.5 * (l_xy[0] + r_xy[0]), 1), round(0.5 * (l_xy[1] + r_xy[1]), 1)],
                        "yaw": round(hip_yaw, 1),
                        "ls": round(hip_yaw, 1), "rs": round(hip_yaw, 1),
                        "holds": {str(k): v for k, v in state.active_holds.items()},
                        "stress": 100.0,
                        "err": 2,
                        "msg": iss.message,
                    })
                stress_values.append(100.0)
                continue

            # Nếu có trace gốc từ generator (đồng nhất và không xung đột hold) thì ưu tiên assignment thật
            tr_pair = trace_lookup.get(round(float(b), 4))
            if tr_pair is not None:
                tr_l, tr_r = tr_pair
                active_taps_set = {i for i, ch in enumerate(row) if ch in ("1", "2")}
                if set(tr_l) | set(tr_r) == active_taps_set:
                    l_assign, r_assign = list(tr_l), list(tr_r)

            # Cập nhật tọa độ vật lý 2 bàn chân (mm)
            cur_l_set = set(l_assign) if l_assign else set(next_state.left_foot.occupied_lanes)
            cur_r_set = set(r_assign) if r_assign else set(next_state.right_foot.occupied_lanes)
            l_xy = _avg_xy(cur_l_set, SINGLE_PANEL_MM, l_xy)
            r_xy = _avg_xy(cur_r_set, SINGLE_PANEL_MM, r_xy)
            hip_yaw = _compute_hip_yaw_deg(l_xy, r_xy, prev_yaw)
            abs_yaw = abs(hip_yaw)
            if abs_yaw > max_twist:
                max_twist = abs_yaw

            l_shoe = _compute_shoe_deg(cur_l_set, hip_yaw, SINGLE_PANEL_MM)
            r_shoe = _compute_shoe_deg(cur_r_set, hip_yaw, SINGLE_PANEL_MM)

            # Tốc độ vung chân thực tế (m/s)
            step_vel = 0.0
            if l_assign:
                dt_l = max(0.02, t_sec - l_last_time)
                dist_l = math.hypot(l_xy[0] - prev_l_xy[0], l_xy[1] - prev_l_xy[1])
                v_l = (dist_l / 1000.0) / dt_l
                if dist_l > 5.0:
                    step_vel = max(step_vel, v_l)
                l_last_time = t_sec
            if r_assign:
                dt_r = max(0.02, t_sec - r_last_time)
                dist_r = math.hypot(r_xy[0] - prev_r_xy[0], r_xy[1] - prev_r_xy[1])
                v_r = (dist_r / 1000.0) / dt_r
                if dist_r > 5.0:
                    step_vel = max(step_vel, v_r)
                r_last_time = t_sec
            if step_vel > max_vel:
                max_vel = step_vel

            # --- KIỂM ĐỊNH 6 QUY TẮC CƠ SINH HỌC NGƯỜI THẬT ---
            # 1) Double-Step & Fast Jack
            cur_active = None
            if l_assign and not r_assign:
                cur_active = ("L", set(l_assign), t_sec)
            elif r_assign and not l_assign:
                cur_active = ("R", set(r_assign), t_sec)

            if prev_active and cur_active and prev_active[0] == cur_active[0]:
                dt_ev = cur_active[2] - prev_active[2]
                opp_foot = "R" if cur_active[0] == "L" else "L"
                is_valid_tap_hold = (opp_foot in state_before.active_holds.values()) and (dt_ev >= tap_hold_min_dt)
                if 0.0 <= dt_ev < 0.28 and not is_valid_tap_hold:
                    new_lanes = cur_active[1] - prev_active[1]
                    if new_lanes:
                        iss = DancerIssue(
                            beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                            severity="CRITICAL", code="DOUBLE_STEP", player="P1",
                            message=f"Double-Step chân {cur_active[0]} ({sorted(prev_active[1])} -> {sorted(cur_active[1])} trong {dt_ev*1000:.0f}ms)",
                            row=row,
                        )
                        row_issues.append(iss)
                        issues.append(iss)
                    elif dt_ev < 0.135 and not (target_meter >= 21 and opp_foot in state_before.active_holds.values() and dt_ev >= 0.065):
                        iss = DancerIssue(
                            beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                            severity="WARNING", code="FAST_JACK", player="P1",
                            message=f"Jack nhanh chân {cur_active[0]} tại nút {sorted(cur_active[1])} ({dt_ev*1000:.0f}ms)",
                            row=row,
                        )
                        row_issues.append(iss)
                        issues.append(iss)
            if l_assign or r_assign:
                prev_active = cur_active

            # 2) Kẹt chân / Giữ Hold góc sau sai chân (HOLD_LEG_TANGLE)
            if (0 in next_state.active_holds and next_state.active_holds[0] == "R") or (
                4 in next_state.active_holds and next_state.active_holds[4] == "L"
            ):
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="HOLD_LEG_TANGLE", player="P1",
                    message=f"Giữ Hold góc sau ngược chân (holds={next_state.active_holds})",
                    row=row,
                )
                row_issues.append(iss)
                issues.append(iss)
            elif state_before.active_holds and cur_active is not None:
                # Chân kia đang neo Hold mà chân tự do vặn lưng ngược > 148° quá nhanh
                dt_prev = max(0.02, t_sec - max(0.0, state_before.previous_event_time))
                if abs_yaw >= 148.0 and dt_prev < 0.24 and ((cur_active[0] == "L" and 4 in cur_active[1]) or (cur_active[0] == "R" and 0 in cur_active[1])):
                    iss = DancerIssue(
                        beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                        severity="CRITICAL", code="HOLD_LEG_TANGLE", player="P1",
                        message=f"Chân {cur_active[0]} vắt chéo ra sau gót khi chân kia đang giữ Hold (góc hông {hip_yaw:+.0f}°)",
                        row=row,
                    )
                    row_issues.append(iss)
                    issues.append(iss)

            # 3) Vặn cổ chân Bracket bất hợp lý (REVERSE_ANKLE_BRACKET)
            for f_tag, f_lanes in (("L", l_assign), ("R", r_assign)):
                if len(f_lanes) == 2:
                    pair = tuple(sorted(f_lanes))
                    if pair not in ALLOWED_BRACKETS:
                        iss = DancerIssue(
                            beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                            severity="CRITICAL", code="REVERSE_ANKLE_BRACKET", player="P1",
                            message=f"Bracket phi giải phẫu chân {f_tag}: {pair}",
                            row=row,
                        )
                        row_issues.append(iss)
                        issues.append(iss)
                    elif state_before.active_holds and abs_yaw >= 145.0:
                        iss = DancerIssue(
                            beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                            severity="CRITICAL", code="REVERSE_ANKLE_BRACKET", player="P1",
                            message=f"Kẹp Bracket {pair} trong thế xoay ngược {hip_yaw:+.0f}° gây vặn cổ chân",
                            row=row,
                        )
                        row_issues.append(iss)
                        issues.append(iss)

            # 4) Xoắn hông quá góc (OVER_TWIST)
            yaw_delta = abs(_angle_diff_deg(hip_yaw, prev_yaw))
            dt_step = max(0.02, t_sec - max(0.0, state_before.previous_event_time)) if state_before.previous_event_beat >= 0 else 0.5
            if abs_yaw >= 158.0:
                consec_extreme_twist += 1
            else:
                consec_extreme_twist = 0

            if (target_meter < 18 and abs_yaw >= 155.0 and dt_step < 0.22) or (yaw_delta >= 165.0 and dt_step < 0.12):
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="OVER_TWIST", player="P1",
                    message=f"Xoắn hông đột ngột ({prev_yaw:+.0f}° -> {hip_yaw:+.0f}° trong {dt_step*1000:.0f}ms)",
                    row=row,
                )
                row_issues.append(iss)
                issues.append(iss)
            elif consec_extreme_twist >= 4 and dt_step < 0.25:
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="WARNING", code="OVER_TWIST", player="P1",
                    message=f"Giữ tư thế xoay ngược kéo dài {consec_extreme_twist} bước liên tiếp ({hip_yaw:+.0f}°)",
                    row=row,
                )
                row_issues.append(iss)
                issues.append(iss)

            # 5) Tốc độ vung chân phi nhân tính (IMPOSSIBLE_VELOCITY)
            if step_vel > 7.2 and (l_assign or r_assign) and not (l_assign and r_assign):
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="IMPOSSIBLE_VELOCITY", player="P1",
                    message=f"Vận tốc vung chân quá giới hạn người thật ({step_vel:.1f} m/s)",
                    row=row,
                )
                row_issues.append(iss)
                issues.append(iss)
            elif step_vel > 5.4 and (l_assign or r_assign) and not (l_assign and r_assign):
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="WARNING", code="HIGH_VELOCITY", player="P1",
                    message=f"Sải chân rất nhanh ({step_vel:.1f} m/s)",
                    row=row,
                )
                row_issues.append(iss)
                issues.append(iss)

            # Tính chỉ số tải cơ học (0..100)
            vel_load = min(45.0, step_vel * 8.0)
            yaw_load = min(35.0, (abs_yaw / 160.0) * 32.0)
            brk_load = 12.0 if (len(l_assign) > 1 or len(r_assign) > 1) else 0.0
            err_load = 40.0 if any(x.severity == "CRITICAL" for x in row_issues) else (15.0 if row_issues else 0.0)
            step_stress = min(100.0, round(vel_load + yaw_load + brk_load + err_load, 1))
            stress_values.append(step_stress)

            if collect_frames:
                err_lvl = 2 if any(x.severity == "CRITICAL" for x in row_issues) else (1 if row_issues else 0)
                frames.append({
                    "b": round(b, 4),
                    "t": round(t_sec, 3),
                    "row": row,
                    "l": sorted(cur_l_set),
                    "r": sorted(cur_r_set),
                    "l_act": sorted(l_assign),
                    "r_act": sorted(r_assign),
                    "l_xy": [round(l_xy[0], 1), round(l_xy[1], 1)],
                    "r_xy": [round(r_xy[0], 1), round(r_xy[1], 1)],
                    "com": [round(0.5 * (l_xy[0] + r_xy[0]), 1), round(0.5 * (l_xy[1] + r_xy[1]), 1)],
                    "yaw": round(hip_yaw, 1),
                    "ls": round(l_shoe, 1),
                    "rs": round(r_shoe, 1),
                    "holds": {str(k): v for k, v in next_state.active_holds.items()},
                    "stress": step_stress,
                    "err": err_lvl,
                    "msg": row_issues[0].message if row_issues else "",
                })

            sim_traces.append(FootTraceEvent(
                beat=b,
                time_sec=t_sec,
                row=row,
                left_assigned=list(l_assign),
                right_assigned=list(r_assign),
                active_holds=dict(next_state.active_holds),
                orientation_before=state_before.body_facing.value,
                orientation_after=next_state.body_facing.value,
                transition_cost=mech_cost,
                accumulated_load_after=next_state.load_tracker.accumulated_load,
                movement_family="DANCER_SIM",
                pattern_name="HumanDancerSim",
                notes_or_reasons=reason,
            ))
            state = next_state

        crit_cnt = sum(1 for x in issues if x.severity == "CRITICAL")
        warn_cnt = sum(1 for x in issues if x.severity == "WARNING")
        issue_counts: Dict[str, int] = {}
        for x in issues:
            issue_counts[x.code] = issue_counts.get(x.code, 0) + 1
        avg_stress = sum(stress_values) / max(1, len(stress_values))
        # Điểm mượt cơ học (0..100): mỗi lỗi nghiêm trọng trừ nặng (6 điểm), cảnh báo trừ nhẹ (0.4 điểm)
        score = max(0.0, min(100.0, 100.0 - crit_cnt * 6.0 - warn_cnt * 0.4 - max(0.0, avg_stress - 38.0) * 0.25))

        report = DancerReport(
            chart_mode="single",
            target_meter=target_meter,
            total_events=len(sorted_beats),
            playability_score=round(score, 1),
            critical_count=crit_cnt,
            warning_count=warn_cnt,
            max_hip_twist_deg=round(max_twist, 1),
            max_foot_vel_ms=round(max_vel, 2),
            avg_stress=round(avg_stress, 1),
            issue_counts=issue_counts,
            issues=issues,
            frames=frames,
        )
        return report, sim_traces

    # =========================================================================
    # 2. TỰ ĐỘNG FIX LỖI THẾ CHÂN PUMP-SINGLE (SURGICAL AUTO-FIXER)
    # =========================================================================
    @classmethod
    def simulate_and_auto_fix_single(
        cls,
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        target_meter: int = 18,
        foot_trace: Optional[List[FootTraceEvent]] = None,
        max_passes: int = 3,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Dict[float, str], List[FootTraceEvent], DancerReport]:
        """
        Cho người nhảy ảo nhảy thử -> nếu có lỗi CRITICAL thì tự động sửa cục bộ đúng beat sai
        (giữ nguyên nhịp nhạc & tính khép kín của Hold) -> nhảy thử lại để xác nhận sạch lỗi!
        """
        working_map = dict(event_map)
        report, sim_traces = cls.simulate_single(
            working_map, timing_map, target_meter=target_meter, foot_trace=foot_trace, collect_frames=False
        )
        initial_crit = report.critical_count
        total_fixes = 0
        fix_logs: List[str] = []

        if initial_crit == 0:
            final_rep, final_tr = cls.simulate_single(
                working_map, timing_map, target_meter=target_meter, foot_trace=foot_trace,
                collect_frames=(len(working_map) <= 5000),
            )
            if log_fn:
                log_fn(
                    f"[HUMAN DANCER] 5-panel simulation: 0 critical errors, {final_rep.warning_count} warnings | "
                    f"Smoothness: {final_rep.playability_score:.1f}/100 | Max Twist: {final_rep.max_hip_twist_deg:.0f} deg."
                )
            return working_map, (foot_trace if foot_trace else final_tr), final_rep

        for pass_idx in range(max_passes):
            crit_issues = [it for it in report.issues if it.severity == "CRITICAL"]
            if not crit_issues:
                break

            sorted_beats = sorted(working_map.keys())
            beat_to_idx = {round(b, 4): i for i, b in enumerate(sorted_beats)}
            fixed_this_pass = 0
            touched_beats: Set[float] = set()

            for iss in crit_issues:
                b_key = round(iss.beat, 4)
                if b_key in touched_beats or b_key not in beat_to_idx:
                    continue
                idx = beat_to_idx[b_key]
                orig_beat = sorted_beats[idx]
                orig_row = working_map[orig_beat]

                # Không đụng trực tiếp vào hàng chứa Hold Head/Tail ('2'/'3') để giữ tuyệt đối 0 lỗi Hold!
                # Nếu lỗi nằm ở hàng Hold, thử sửa bước liền trước/liền sau nếu là tap đơn.
                target_indices = [idx]
                if "2" in orig_row or "3" in orig_row:
                    target_indices = [k for k in (idx - 1, idx + 1) if 0 <= k < len(sorted_beats) and "2" not in working_map[sorted_beats[k]] and "3" not in working_map[sorted_beats[k]]]

                win_lo = max(0, idx - 6)
                win_hi = min(len(sorted_beats), idx + 5)
                base_win = {sorted_beats[k]: working_map[sorted_beats[k]] for k in range(win_lo, win_hi)}
                # Bound hold-closure expansion to +/-24 events so long charts never degrade to O(N^2)
                max_exp_lo = max(0, win_lo - 24)
                max_exp_hi = min(len(sorted_beats), win_hi + 24)
                while win_lo > max_exp_lo and not HoldValidator.validate_event_map_holds(base_win)[0]:
                    win_lo -= 1
                    base_win[sorted_beats[win_lo]] = working_map[sorted_beats[win_lo]]
                while win_hi < max_exp_hi and not HoldValidator.validate_event_map_holds(base_win)[0]:
                    base_win[sorted_beats[win_hi]] = working_map[sorted_beats[win_hi]]
                    win_hi += 1
                if not HoldValidator.validate_event_map_holds(base_win)[0]:
                    continue

                base_rep, _ = cls.simulate_single(base_win, timing_map, target_meter=target_meter, collect_frames=False)
                best_candidate = None  # (crit, warn, stress, lane_dist, t_beat, cand_row)

                for t_idx in target_indices:
                    tb = sorted_beats[t_idx]
                    tr_row = working_map[tb]
                    if "2" in tr_row or "3" in tr_row:
                        continue
                    n_taps = tr_row.count("1")
                    orig_lanes = [i for i, ch in enumerate(tr_row) if ch == "1"]
                    if n_taps == 1:
                        cand_rows = ["".join("1" if j == ln else "0" for j in range(5)) for ln in range(5)]
                    elif n_taps == 2:
                        cand_rows = ["".join("1" if j in pr else "0" for j in range(5)) for pr in ALL_SINGLE_PAIRS]
                    else:
                        continue

                    for cr in cand_rows:
                        if cr == tr_row:
                            continue
                        test_win = dict(base_win)
                        test_win[tb] = cr
                        rep_try, _ = cls.simulate_single(test_win, timing_map, target_meter=target_meter, collect_frames=False)
                        # Không bao giờ chấp nhận ứng viên làm tăng DOUBLE_STEP (kể cả WARNING) hoặc gây lỗi Hold!
                        if rep_try.issue_counts.get("DOUBLE_STEP", 0) > base_rep.issue_counts.get("DOUBLE_STEP", 0):
                            continue
                        if rep_try.critical_count < base_rep.critical_count:
                            new_lanes = [i for i, ch in enumerate(cr) if ch == "1"]
                            dist_bias = abs(sum(new_lanes) - sum(orig_lanes))
                            cand_key = (rep_try.critical_count, rep_try.warning_count, rep_try.avg_stress, dist_bias)
                            if best_candidate is None or cand_key < best_candidate[0]:
                                best_candidate = (cand_key, tb, tr_row, cr)

                if best_candidate is not None:
                    _, tb, old_r, new_r = best_candidate
                    working_map[tb] = new_r
                    touched_beats.add(round(tb, 4))
                    fixed_this_pass += 1
                    total_fixes += 1
                    fix_logs.append(f"Beat {tb:.2f} (M{int(tb // 4)}): {old_r} -> {new_r} (fix {iss.code})")

            if fixed_this_pass == 0:
                break

            # Kiểm tra an toàn HoldValidator sau mỗi vòng fix
            holds_ok, _ = HoldValidator.validate_event_map_holds(working_map)
            if not holds_ok:
                working_map = dict(event_map)
                total_fixes = 0
                fix_logs.clear()
                break

            report, sim_traces = cls.simulate_single(
                working_map, timing_map, target_meter=target_meter, foot_trace=None, collect_frames=False
            )

        # Chạy mô phỏng đầy đủ cuối cùng (bảo toàn foot_trace gốc ở các beat không sửa để không tạo DS giả!)
        merged_hint_trace = None
        if total_fixes > 0 and foot_trace:
            edited_keys = {round(b, 4) for b, r in working_map.items() if event_map.get(b) != r}
            # Chỉ giữ hint trace ở những beat không bị đụng chạm trực tiếp
            merged_hint_trace = [tr for tr in foot_trace if round(float(tr.beat), 4) not in edited_keys]
        elif total_fixes == 0:
            merged_hint_trace = foot_trace

        final_report, final_traces = cls.simulate_single(
            working_map, timing_map, target_meter=target_meter,
            foot_trace=merged_hint_trace,
            collect_frames=(len(working_map) <= 5000),
        )
        out_traces = final_traces if (total_fixes > 0 or not foot_trace) else foot_trace

        # Chốt an toàn tuyệt đối: nếu bản sau fix phát sinh lỗi ChartValidator (vd DS mới) -> rollback sạch về bản hợp lệ!
        if total_fixes > 0:
            try:
                from src.chart_validator import ChartValidator
                ok_after, _, _ = ChartValidator.validate_full_chart(
                    working_map, timing_map=timing_map, target_meter=target_meter,
                    strict_smoothness=True, foot_trace=out_traces
                )
                if not ok_after:
                    ok_orig, _, _ = ChartValidator.validate_full_chart(
                        event_map, timing_map=timing_map, target_meter=target_meter,
                        strict_smoothness=True, foot_trace=foot_trace
                    )
                    if ok_orig:
                        working_map = dict(event_map)
                        total_fixes = 0
                        fix_logs = []
                        final_report, final_traces = cls.simulate_single(
                            working_map, timing_map, target_meter=target_meter,
                            foot_trace=foot_trace, collect_frames=True,
                        )
                        out_traces = foot_trace if foot_trace else final_traces
            except Exception:
                pass

        final_report.fixes_applied = total_fixes
        final_report.fix_log = fix_logs

        if log_fn:
            log_fn(
                f"[HUMAN DANCER] 5-panel simulation: initial={initial_crit} errors -> auto-fixed={total_fixes} notes -> "
                f"remaining={final_report.critical_count} critical, {final_report.warning_count} warnings | "
                f"Smoothness: {final_report.playability_score:.1f}/100 | Max Twist: {final_report.max_hip_twist_deg:.0f} deg."
            )

        return working_map, out_traces, final_report

    # =========================================================================
    # 3. MÔ PHỎNG & AUTO-FIXER CO-OP X2 (10 PANEL — 2 NGƯỜI NHẢY ẢO P1 & P2!)
    # =========================================================================
    @classmethod
    def _solve_10p_step(
        cls,
        l_lanes: Set[int],
        r_lanes: Set[int],
        l_holds: Set[int],
        r_holds: Set[int],
        prev_foot: Optional[str],
        prev_time: float,
        row10: str,
        t_sec: float,
        tap_hold_min_dt: float,
    ) -> Tuple[bool, List[int], List[int], Set[int], Set[int], Set[int], Set[int], Optional[str], Optional[str]]:
        """
        Giải bước chân cơ sinh học cho 1 người trên thảm đôi 10 panel (0..9).
        Trả về: (ok, l_act, r_act, new_l_lanes, new_r_lanes, new_l_holds, new_r_holds, new_prev_foot, err_msg)
        """
        nl_holds = set(l_holds)
        nr_holds = set(r_holds)
        for ln, ch in enumerate(row10):
            if ch == "3":
                nl_holds.discard(ln)
                nr_holds.discard(ln)

        taps = [i for i, ch in enumerate(row10) if ch in ("1", "2")]
        if not taps:
            return True, [], [], set(l_lanes), set(r_lanes), nl_holds, nr_holds, prev_foot, None

        dt = max(0.0, t_sec - prev_time)
        l_xy = _avg_xy(l_lanes, COOP_PANEL_MM, COOP_PANEL_MM[0])
        r_xy = _avg_xy(r_lanes, COOP_PANEL_MM, COOP_PANEL_MM[4])

        if len(taps) == 1:
            ln = taps[0]
            tx, ty = COOP_PANEL_MM[ln]
            cands = []
            if not nl_holds:
                d_l = math.hypot(tx - l_xy[0], ty - l_xy[1])
                cross_pen = 220.0 if (tx > r_xy[0] + 120.0) else 0.0
                # Khi đổi pad (nhịp chậm 1/4) hoặc chân kia bị bỏ lại quá xa (> 480mm), người thật luôn luân phiên chân để kéo chân sau sang cùng!
                r_lag = math.hypot(tx - r_xy[0], ty - r_xy[1])
                alt_pen = (
                    900.0 if (dt < 0.28 and not (nr_holds and dt >= tap_hold_min_dt))
                    else (650.0 if (not nr_holds and (dt < 0.85 or r_lag > 480.0)) else 80.0)
                ) if prev_foot == "L" else 0.0
                cands.append((d_l + cross_pen + alt_pen, "L"))
            if not nr_holds:
                d_r = math.hypot(tx - r_xy[0], ty - r_xy[1])
                cross_pen = 220.0 if (tx < l_xy[0] - 120.0) else 0.0
                l_lag = math.hypot(tx - l_xy[0], ty - l_xy[1])
                alt_pen = (
                    900.0 if (dt < 0.28 and not (nl_holds and dt >= tap_hold_min_dt))
                    else (650.0 if (not nl_holds and (dt < 0.85 or l_lag > 480.0)) else 80.0)
                ) if prev_foot == "R" else 0.0
                cands.append((d_r + cross_pen + alt_pen, "R"))
            if not cands:
                return False, [], [], l_lanes, r_lanes, nl_holds, nr_holds, prev_foot, f"Cả 2 chân đang kẹt Hold, không thể dậm panel {ln}"
            cands.sort(key=lambda x: x[0])
            foot = cands[0][1]
            if foot == "L":
                if row10[ln] == "2":
                    nl_holds.add(ln)
                return True, [ln], [], {ln}, set(r_lanes), nl_holds, nr_holds, "L", None
            else:
                if row10[ln] == "2":
                    nr_holds.add(ln)
                return True, [], [ln], set(l_lanes), {ln}, nl_holds, nr_holds, "R", None

        elif len(taps) == 2:
            a, b = sorted(taps)
            if not nl_holds and not nr_holds:
                # Ưu tiên đặt chân Trái ở nút bên trái hơn (x nhỏ hơn)
                ax, _ = COOP_PANEL_MM[a]
                bx, _ = COOP_PANEL_MM[b]
                l_ln, r_ln = (a, b) if ax <= bx else (b, a)
                if row10[l_ln] == "2":
                    nl_holds.add(l_ln)
                if row10[r_ln] == "2":
                    nr_holds.add(r_ln)
                return True, [l_ln], [r_ln], {l_ln}, {r_ln}, nl_holds, nr_holds, None, None
            elif (a, b) in COOP_ALLOWED_BRACKETS and row10[a] == row10[b]:
                if not nl_holds:
                    if row10[a] == "2":
                        nl_holds.update((a, b))
                    return True, [a, b], [], {a, b}, set(r_lanes), nl_holds, nr_holds, "L", None
                if not nr_holds:
                    if row10[a] == "2":
                        nr_holds.update((a, b))
                    return True, [], [a, b], set(l_lanes), {a, b}, nl_holds, nr_holds, "R", None
            return False, [], [], l_lanes, r_lanes, nl_holds, nr_holds, prev_foot, f"Không thể giải Jump/Bracket 10-panel {taps} khi đang giữ Hold"

        return False, [], [], l_lanes, r_lanes, nl_holds, nr_holds, prev_foot, f"Quá 2 nút cùng lúc ({taps}) trên 1 người Co-op"

    @staticmethod
    def _coop_entry_to_row10(entry: Any) -> str:
        """Chuẩn hóa 1 beat Co-op x2 về chuỗi 10 ký tự (hỗ trợ cả Dict[int, str] của CoopX2Builder và str 10 ký tự)."""
        if isinstance(entry, dict):
            arr = ["0"] * 10
            for ln, ch in entry.items():
                try:
                    idx = int(ln)
                    if 0 <= idx < 10 and str(ch) in ("1", "2", "3"):
                        arr[idx] = str(ch)
                except (TypeError, ValueError):
                    pass
            return "".join(arr)
        s = str(entry or "")
        return (s + "0" * 10)[:10]

    @classmethod
    def simulate_coop_x2(
        cls,
        p1_map: Dict[float, Any],
        p2_map: Dict[float, Any],
        timing_map: PiecewiseTimingMap,
        target_meter: int = 16,
        collect_frames: bool = True,
    ) -> DancerReport:
        """
        Mô phỏng ĐỒNG THỜI 2 người nhảy ảo (P1 & P2) trên thảm đôi 10 panel (0..9).
        Phát hiện va chạm nút, va chạm thân người (hông/vai < 300mm), Double-Step và kẹt chân của cả 2 người!
        """
        all_beats = sorted(set(p1_map.keys()) | set(p2_map.keys()))
        if not all_beats:
            return DancerReport(
                chart_mode="coop_x2", target_meter=target_meter, total_events=0,
                playability_score=100.0, critical_count=0, warning_count=0,
                max_hip_twist_deg=0.0, max_foot_vel_ms=0.0, avg_stress=0.0,
            )

        first_t = timing_map.beat_to_time(all_beats[0])
        tap_hold_min_dt = 0.130 if target_meter >= 18 else 0.155

        # Trạng thái 2 người chơi P1 (bắt đầu pad trái 0..4) & P2 (bắt đầu pad phải 5..9)
        p_state = {
            "P1": {"l": {0}, "r": {4}, "lh": set(), "rh": set(), "prev_f": None, "prev_t": first_t - 0.5, "yaw": 0.0},
            "P2": {"l": {5}, "r": {9}, "lh": set(), "rh": set(), "prev_f": None, "prev_t": first_t - 0.5, "yaw": 0.0},
        }
        issues: List[DancerIssue] = []
        frames: List[Dict[str, Any]] = []
        stresses: List[float] = []
        max_twist = 0.0
        max_vel = 0.0

        for b in all_beats:
            r1 = cls._coop_entry_to_row10(p1_map.get(b))
            r2 = cls._coop_entry_to_row10(p2_map.get(b))
            t_sec = timing_map.beat_to_time(b)
            m_idx = int(b // 4.0)
            row_issues: List[DancerIssue] = []

            acts = {"P1": ([], []), "P2": ([], [])}
            for tag, row_p in (("P1", r1), ("P2", r2)):
                st = p_state[tag]
                old_l_xy = _avg_xy(st["l"], COOP_PANEL_MM, COOP_PANEL_MM[0 if tag == "P1" else 5])
                old_r_xy = _avg_xy(st["r"], COOP_PANEL_MM, COOP_PANEL_MM[4 if tag == "P1" else 9])
                prev_f_before = st["prev_f"]
                prev_t_before = st["prev_t"]
                lh_before, rh_before = set(st["lh"]), set(st["rh"])

                ok_p, l_a, r_a, nl, nr, nlh, nrh, npf, err_p = cls._solve_10p_step(
                    st["l"], st["r"], st["lh"], st["rh"], st["prev_f"], st["prev_t"], row_p, t_sec, tap_hold_min_dt
                )
                if not ok_p:
                    iss = DancerIssue(
                        beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                        severity="CRITICAL", code="SOLVER_FAIL", player=tag,
                        message=f"{tag}: {err_p}", row=row_p,
                    )
                    row_issues.append(iss)
                    issues.append(iss)
                else:
                    # Kiểm tra Double-Step của từng người
                    dt_p = t_sec - prev_t_before
                    if l_a and not r_a and prev_f_before == "L" and 0.0 <= dt_p < 0.28 and not (rh_before and dt_p >= tap_hold_min_dt):
                        if set(l_a) - st["l"]:
                            iss = DancerIssue(
                                beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                                severity="WARNING", code="DOUBLE_STEP", player=tag,
                                message=f"{tag} Double-Step chân Trái ({sorted(st['l'])} -> {l_a}, {dt_p*1000:.0f}ms)",
                                row=row_p,
                            )
                            row_issues.append(iss)
                            issues.append(iss)
                    elif r_a and not l_a and prev_f_before == "R" and 0.0 <= dt_p < 0.28 and not (lh_before and dt_p >= tap_hold_min_dt):
                        if set(r_a) - st["r"]:
                            iss = DancerIssue(
                                beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                                severity="WARNING", code="DOUBLE_STEP", player=tag,
                                message=f"{tag} Double-Step chân Phải ({sorted(st['r'])} -> {r_a}, {dt_p*1000:.0f}ms)",
                                row=row_p,
                            )
                            row_issues.append(iss)
                            issues.append(iss)

                    st["l"], st["r"], st["lh"], st["rh"] = nl, nr, nlh, nrh
                    if l_a or r_a:
                        st["prev_f"] = npf
                        st["prev_t"] = t_sec
                    new_l_xy = _avg_xy(nl, COOP_PANEL_MM, old_l_xy)
                    new_r_xy = _avg_xy(nr, COOP_PANEL_MM, old_r_xy)
                    st["yaw"] = _compute_hip_yaw_deg(new_l_xy, new_r_xy, st["yaw"])
                    max_twist = max(max_twist, abs(st["yaw"]))
                    if dt_p > 0.02:
                        if l_a:
                            max_vel = max(max_vel, (math.hypot(new_l_xy[0] - old_l_xy[0], new_l_xy[1] - old_l_xy[1]) / 1000.0) / dt_p)
                        if r_a:
                            max_vel = max(max_vel, (math.hypot(new_r_xy[0] - old_r_xy[0], new_r_xy[1] - old_r_xy[1]) / 1000.0) / dt_p)
                    acts[tag] = (l_a, r_a)

            # Kiểm tra va chạm giữa P1 và P2
            p1_occ = set(acts["P1"][0]) | set(acts["P1"][1]) | p_state["P1"]["lh"] | p_state["P1"]["rh"]
            p2_occ = set(acts["P2"][0]) | set(acts["P2"][1]) | p_state["P2"]["lh"] | p_state["P2"]["rh"]
            shared = p1_occ & p2_occ
            if shared:
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="COOP_PANEL_COLLISION", player="COOP",
                    message=f"Va chạm nút P1-P2 tại panel {sorted(shared)}", row=f"{r1}|{r2}",
                )
                row_issues.append(iss)
                issues.append(iss)

            p1_l_xy = _avg_xy(p_state["P1"]["l"], COOP_PANEL_MM, COOP_PANEL_MM[0])
            p1_r_xy = _avg_xy(p_state["P1"]["r"], COOP_PANEL_MM, COOP_PANEL_MM[4])
            p2_l_xy = _avg_xy(p_state["P2"]["l"], COOP_PANEL_MM, COOP_PANEL_MM[5])
            p2_r_xy = _avg_xy(p_state["P2"]["r"], COOP_PANEL_MM, COOP_PANEL_MM[9])
            p1_com = (0.5 * (p1_l_xy[0] + p1_r_xy[0]), 0.5 * (p1_l_xy[1] + p1_r_xy[1]))
            p2_com = (0.5 * (p2_l_xy[0] + p2_r_xy[0]), 0.5 * (p2_l_xy[1] + p2_r_xy[1]))
            torso_dist = math.hypot(p1_com[0] - p2_com[0], p1_com[1] - p2_com[1])
            same_y_corridor = abs(p1_com[1] - p2_com[1]) < 95.0
            both_active = bool((acts["P1"][0] or acts["P1"][1] or p_state["P1"]["lh"] or p_state["P1"]["rh"]) and (acts["P2"][0] or acts["P2"][1] or p_state["P2"]["lh"] or p_state["P2"]["rh"]))
            # Side-Switch chuẩn PIU (1 người đi hành lang trên 3↔6, 1 người đi hành lang dưới 4↔5) có |dy| >= 95mm -> đi lướt qua nhau hợp lệ!
            if both_active and same_y_corridor and torso_dist < 220.0:
                iss = DancerIssue(
                    beat=round(b, 4), time_sec=round(t_sec, 3), measure=m_idx,
                    severity="CRITICAL", code="COOP_BODY_COLLISION", player="COOP",
                    message=f"Va chạm thân người P1-P2 cùng hành lang (khoảng cách {torso_dist:.0f}mm < 220mm)",
                    row=f"{r1}|{r2}",
                )
                row_issues.append(iss)
                issues.append(iss)

            step_stress = min(100.0, round(
                (abs(p_state["P1"]["yaw"]) + abs(p_state["P2"]["yaw"])) * 0.14
                + (45.0 if any(x.severity == "CRITICAL" for x in row_issues) else (15.0 if row_issues else 0.0)),
                1
            ))
            stresses.append(step_stress)

            if collect_frames:
                err_lvl = 2 if any(x.severity == "CRITICAL" for x in row_issues) else (1 if row_issues else 0)
                frames.append({
                    "b": round(b, 4),
                    "t": round(t_sec, 3),
                    "r1": r1, "r2": r2,
                    "p1": {
                        "l": sorted(p_state["P1"]["l"]), "r": sorted(p_state["P1"]["r"]),
                        "l_act": sorted(acts["P1"][0]), "r_act": sorted(acts["P1"][1]),
                        "l_xy": [round(p1_l_xy[0], 1), round(p1_l_xy[1], 1)],
                        "r_xy": [round(p1_r_xy[0], 1), round(p1_r_xy[1], 1)],
                        "com": [round(p1_com[0], 1), round(p1_com[1], 1)],
                        "yaw": round(p_state["P1"]["yaw"], 1),
                        "holds": sorted(p_state["P1"]["lh"] | p_state["P1"]["rh"]),
                    },
                    "p2": {
                        "l": sorted(p_state["P2"]["l"]), "r": sorted(p_state["P2"]["r"]),
                        "l_act": sorted(acts["P2"][0]), "r_act": sorted(acts["P2"][1]),
                        "l_xy": [round(p2_l_xy[0], 1), round(p2_l_xy[1], 1)],
                        "r_xy": [round(p2_r_xy[0], 1), round(p2_r_xy[1], 1)],
                        "com": [round(p2_com[0], 1), round(p2_com[1], 1)],
                        "yaw": round(p_state["P2"]["yaw"], 1),
                        "holds": sorted(p_state["P2"]["lh"] | p_state["P2"]["rh"]),
                    },
                    "dist": round(torso_dist, 0),
                    "stress": step_stress,
                    "err": err_lvl,
                    "msg": row_issues[0].message if row_issues else "",
                })

        crit_cnt = sum(1 for x in issues if x.severity == "CRITICAL")
        warn_cnt = sum(1 for x in issues if x.severity == "WARNING")
        issue_counts: Dict[str, int] = {}
        for x in issues:
            issue_counts[x.code] = issue_counts.get(x.code, 0) + 1
        avg_stress = sum(stresses) / max(1, len(stresses))
        score = max(0.0, min(100.0, 100.0 - crit_cnt * 7.0 - warn_cnt * 0.4))

        return DancerReport(
            chart_mode="coop_x2",
            target_meter=target_meter,
            total_events=len(all_beats),
            playability_score=round(score, 1),
            critical_count=crit_cnt,
            warning_count=warn_cnt,
            max_hip_twist_deg=round(max_twist, 1),
            max_foot_vel_ms=round(max_vel, 2),
            avg_stress=round(avg_stress, 1),
            issue_counts=issue_counts,
            issues=issues,
            frames=frames,
        )

    @classmethod
    def simulate_and_auto_fix_coop(
        cls,
        p1_map: Dict[float, Any],
        p2_map: Dict[float, Any],
        timing_map: PiecewiseTimingMap,
        target_meter: int = 16,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Dict[float, Any], Dict[float, Any], DancerReport]:
        """Mô phỏng 2 người Co-op x2 và tự dịch nút tránh va chạm nếu phát hiện lỗi CRITICAL (hỗ trợ cả dict & str)."""
        w1 = copy.deepcopy(p1_map)
        w2 = copy.deepcopy(p2_map)
        dict_mode = any(isinstance(v, dict) for v in w1.values()) or any(isinstance(v, dict) for v in w2.values())
        rep = cls.simulate_coop_x2(w1, w2, timing_map, target_meter=target_meter, collect_frames=False)
        initial_crit = rep.critical_count
        fixes = 0
        fix_logs: List[str] = []

        if initial_crit > 0:
            cur_rep = rep
            for _pass in range(2):
                crit_list = [x for x in cur_rep.issues if x.severity == "CRITICAL"]
                if not crit_list:
                    break
                pass_fixed = 0
                for iss in crit_list:
                    b = iss.beat
                    b_match = next((k for k in (set(w1.keys()) | set(w2.keys())) if abs(k - b) < 1e-3), None)
                    if b_match is None:
                        continue
                    r1 = cls._coop_entry_to_row10(w1.get(b_match))
                    r2 = cls._coop_entry_to_row10(w2.get(b_match))
                    if iss.code in ("COOP_PANEL_COLLISION", "COOP_BODY_COLLISION"):
                        if "1" in r2 and "2" not in r2 and "3" not in r2 and r2.count("1") == 1:
                            old_ln = r2.index("1")
                            # Ưu tiên đẩy P2 ra các nút tâm/rìa XA đường giáp ranh giữa 2 thảm (7, 8, 9 bên phải; 2, 0, 1 bên trái)!
                            if old_ln >= 5:
                                same_pad = [ln for ln in (7, 8, 9, 6, 5) if ln != old_ln]
                            else:
                                same_pad = [ln for ln in (2, 0, 1, 3, 4) if ln != old_ln]
                            cand_pool = same_pad + ([ln for ln in (9, 8, 7, 0, 1, 2, 6, 5, 3, 4) if ln not in same_pad and ln != old_ln] if iss.code == "COOP_PANEL_COLLISION" else [])
                            prev_val = w2.get(b_match)
                            for cand_ln in cand_pool:
                                if r1[cand_ln] == "0":
                                    w2[b_match] = ({cand_ln: "1"} if dict_mode else "".join("1" if j == cand_ln else "0" for j in range(10)))
                                    if dict_mode:
                                        try:
                                            from src.coop_builder import CoopX2Builder
                                            ok_cb, _, _ = CoopX2Builder.validate_coop(w1, w2)
                                            if not ok_cb:
                                                w2[b_match] = prev_val
                                                continue
                                        except Exception:
                                            pass
                                    fixes += 1
                                    pass_fixed += 1
                                    fix_logs.append(f"Co-op Beat {b_match:.2f}: dịch P2 panel {old_ln} -> {cand_ln} ({iss.code})")
                                    break
                if pass_fixed == 0:
                    break
                cur_rep = cls.simulate_coop_x2(w1, w2, timing_map, target_meter=target_meter, collect_frames=False)

        final_rep = cls.simulate_coop_x2(w1, w2, timing_map, target_meter=target_meter, collect_frames=True)
        final_rep.fixes_applied = fixes
        final_rep.fix_log = fix_logs
        if log_fn:
            log_fn(
                f"[HUMAN DANCER CO-OP] 2-player (10-panel) simulation: initial={initial_crit} errors -> auto-fixed={fixes} -> "
                f"remaining={final_rep.critical_count} critical | Smoothness: {final_rep.playability_score:.1f}/100."
            )
        return w1, w2, final_rep

    # =========================================================================
    # 4. KIỂM TRA & TỰ FIX BẤT KỲ FILE .SSC CÓ SẴN NÀO (KÈM BACKUP .ssc.bak)
    # =========================================================================
    @classmethod
    def check_and_fix_ssc_file(
        cls,
        ssc_path: str,
        auto_fix: bool = True,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Đọc 1 file .ssc có sẵn (Single 5-panel hoặc Co-op x2 10-panel), cho Người Nhảy Pump Ảo nhảy thử,
        tự động sửa lỗi thế chân (luôn backup bản gốc thành .ssc.bak trước khi lưu _fixed.ssc)
        và xuất trang HTML5 mô phỏng người nhảy khớp nhạc!
        """
        if not os.path.exists(ssc_path):
            raise FileNotFoundError(f"Không tìm thấy file .ssc: {ssc_path}")

        with open(ssc_path, "r", encoding="utf-8", errors="replace") as fh:
            raw_txt = fh.read()

        def _tag(name: str, default: str = "") -> str:
            m = re.search(rf"#{name}:([^;]*);", raw_txt, re.I)
            return m.group(1).strip() if m else default

        title = _tag("TITLE", os.path.splitext(os.path.basename(ssc_path))[0])
        artist = _tag("ARTIST", "Unknown")
        music_name = _tag("MUSIC", "")
        stepstype = _tag("STEPSTYPE", "pump-single").lower()
        meter_str = _tag("METER", "18")
        try:
            meter = int(re.sub(r"[^0-9]", "", meter_str) or "18")
        except ValueError:
            meter = 18
        try:
            offset = float(_tag("OFFSET", "0.0") or "0.0")
        except ValueError:
            offset = 0.0

        bpms_raw = _tag("BPMS", "0.0=160.0")
        bpms: List[Tuple[float, float]] = []
        for part in bpms_raw.replace("\n", "").split(","):
            if "=" in part:
                try:
                    b_v, bpm_v = part.strip().split("=", 1)
                    bpms.append((float(b_v), float(bpm_v)))
                except ValueError:
                    pass
        if not bpms:
            bpms = [(0.0, 160.0)]
        timing_map = PiecewiseTimingMap(offset=offset, bpms=bpms)

        m_notes = re.search(r"#NOTES:\s*(.*?);", raw_txt, re.S)
        if not m_notes:
            raise ValueError("File .ssc không có khối #NOTES hợp lệ.")
        notes_body = m_notes.group(1).strip()
        raw_measures = []
        for blk in notes_body.split(","):
            rows = [ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("//")]
            if rows:
                raw_measures.append(rows)

        is_coop = ("double" in stepstype) or any("{110}" in r or "{120}" in r or len(_strip_gimmick_braces(r)) == 10 for m in raw_measures[:8] for r in m)
        audio_path = os.path.join(os.path.dirname(os.path.abspath(ssc_path)), music_name) if music_name else ""
        if audio_path and not os.path.exists(audio_path):
            audio_path = ""

        fixed_ssc_path: Optional[str] = None
        backup_ssc_path: Optional[str] = None

        if is_coop:
            p1_map: Dict[float, str] = {}
            p2_map: Dict[float, str] = {}
            for mi, rows in enumerate(raw_measures):
                step = 4.0 / max(1, len(rows))
                for ri, raw_r in enumerate(rows):
                    # Tách P1 ({110}/{210}/{310}) và P2 ({120}/{220}/{320}) hoặc 10 cột chuẩn
                    cells = []
                    i = 0
                    while i < len(raw_r):
                        if raw_r[i] == "{":
                            j = raw_r.find("}", i)
                            if j != -1:
                                cells.append(raw_r[i + 1:j])
                                i = j + 1
                                continue
                        cells.append(raw_r[i])
                        i += 1
                    if len(cells) != 10:
                        continue
                    c1, c2 = ["0"] * 10, ["0"] * 10
                    for idx_c, tok in enumerate(cells):
                        if len(tok) >= 3 and tok[1] == "1":
                            c1[idx_c] = tok[0]
                        elif len(tok) >= 3 and tok[1] == "2":
                            c2[idx_c] = tok[0]
                        elif len(tok) == 1 and tok in "123":
                            if idx_c < 5:
                                c1[idx_c] = tok
                            else:
                                c2[idx_c] = tok
                    beat = round(mi * 4.0 + ri * step, 4)
                    s1, s2 = "".join(c1), "".join(c2)
                    if any(ch in "123" for ch in s1):
                        p1_map[beat] = s1
                    if any(ch in "123" for ch in s2):
                        p2_map[beat] = s2

            if auto_fix:
                p1_map, p2_map, report = cls.simulate_and_auto_fix_coop(p1_map, p2_map, timing_map, meter, log_fn=log_fn)
            else:
                report = cls.simulate_coop_x2(p1_map, p2_map, timing_map, meter, collect_frames=True)

            if auto_fix and report.fixes_applied > 0:
                backup_ssc_path = ssc_path + ".bak"
                if not os.path.exists(backup_ssc_path):
                    shutil.copy2(ssc_path, backup_ssc_path)
                from src.ssc_writer import SSCWriter
                fixed_measures = SSCWriter.build_coop_measures(p1_map, p2_map, max(16, len(raw_measures) * 16))
                new_notes_str = "\n,\n".join("\n".join(m) for m in fixed_measures)
                fixed_txt = raw_txt[:m_notes.start(1)] + "\n" + new_notes_str + "\n" + raw_txt[m_notes.end(1):]
                base_no_ext = os.path.splitext(ssc_path)[0]
                fixed_ssc_path = f"{base_no_ext}_fixed.ssc"
                with open(fixed_ssc_path, "w", encoding="utf-8") as fh:
                    fh.write(fixed_txt)

            event_map_preview: Dict[float, str] = {}
            traces_preview: List[FootTraceEvent] = []
        else:
            event_map: Dict[float, str] = {}
            for mi, rows in enumerate(raw_measures):
                step = 4.0 / max(1, len(rows))
                for ri, raw_r in enumerate(rows):
                    clean = _strip_gimmick_braces(raw_r)
                    if len(clean) == 5 and any(ch in "123" for ch in clean):
                        beat = round(mi * 4.0 + ri * step, 4)
                        event_map[beat] = clean

            if auto_fix:
                event_map, traces_preview, report = cls.simulate_and_auto_fix_single(
                    event_map, timing_map, target_meter=meter, log_fn=log_fn
                )
            else:
                report, traces_preview = cls.simulate_single(
                    event_map, timing_map, target_meter=meter, collect_frames=True
                )

            if auto_fix and report.fixes_applied > 0:
                backup_ssc_path = ssc_path + ".bak"
                if not os.path.exists(backup_ssc_path):
                    shutil.copy2(ssc_path, backup_ssc_path)
                from src.ssc_writer import SSCWriter
                grid = SSCWriter.build_char_grid(event_map, max(16, len(raw_measures) * 16))
                flat = ["".join(r) for r in grid]
                fixed_measures = [flat[i:i + 16] for i in range(0, len(flat), 16)]
                new_notes_str = "\n,\n".join("\n".join(m) for m in fixed_measures)
                fixed_txt = raw_txt[:m_notes.start(1)] + "\n" + new_notes_str + "\n" + raw_txt[m_notes.end(1):]
                base_no_ext = os.path.splitext(ssc_path)[0]
                fixed_ssc_path = f"{base_no_ext}_fixed.ssc"
                with open(fixed_ssc_path, "w", encoding="utf-8") as fh:
                    fh.write(fixed_txt)

            event_map_preview = event_map

        # Xuất trang Timeline Preview sạch (tương thích 100% với bản TimelineViewer đã khôi phục)
        from src.app_paths import app_path
        out_root = app_path("output", "preview")
        os.makedirs(out_root, exist_ok=True)
        safe_name = "".join(c for c in title if c.isalnum() or c in (" ", "_", "-")).strip() or "ssc_check"
        preview_html_path = os.path.join(out_root, f"{safe_name}_dancer_check.html")
        from src.timeline_viewer import TimelineViewer
        TimelineViewer.generate_html(
            metadata={"title": title, "artist": artist, "meter": meter},
            event_map=event_map_preview,
            timing_map=timing_map,
            foot_traces=traces_preview,
            output_html_path=preview_html_path,
            section_plans=None,
        )

        return {
            "ssc_path": ssc_path,
            "fixed_ssc_path": fixed_ssc_path,
            "backup_ssc_path": backup_ssc_path,
            "preview_html_path": preview_html_path,
            "audio_path": audio_path,
            "title": title,
            "artist": artist,
            "meter": meter,
            "bpm": round(float(bpms[0][1]), 1) if bpms else 160.0,
            "timing_map": timing_map,
            "event_map": event_map_preview,
            "chart_mode": "coop_x2" if is_coop else "single",
            "report": report,
        }
