"""
Pump-Double (10-panel, 1 player) & Pump-HalfDouble (6-panel center, 1 player)
Biomechanical Chart Engine.

Built as a completely standalone module so Pump-Single & Single Marathon remain 100% untouched.
Incorporates:
  - Authentic 10-panel (8,213 charts) & 6-panel (902 charts) transition/trigram/pair statistics
    mined from official Pump It Up charts (`assets/config/double_transition_matrix.json`).
  - Core stepmaking principles from Luizsan/Keoma's PIU Stepmaking Fundamentals:
      * Natural opening stance (L on left half, R on right half)
      * Zero one-foots (strict L/R alternation on fast streams)
      * Zero accidental 360-deg spins & unhealthy high-speed back-twists
      * Anti-ambiguity transitions after open Jumps and Center steps
      * Pitch-relevance preservation (upper vs lower row) subordinate to foot flow
      * Anti-repetition / anti-copy-paste phrase variation
  - Exact PumpSanity / StepF2 .ssc row formatting:
      * pump-double: 10 columns (0..9 = P1 DL,UL,C,UR,DR | P2 DL,UL,C,UR,DR)
      * pump-halfdouble: 6 columns (0..5 = P1 C,UR,DR | P2 DL,UL,C)
"""

from __future__ import annotations

import functools
import json
import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from src.app_paths import resource_path
from src.native_musicality import DoubleBeamPhrasePlanner
from src.timing import PiecewiseTimingMap


# Real 2D pad coordinates (grid units, ~30cm per unit; 1.2u seam gap between P1 and P2)
DOUBLE_COORDS: Dict[int, Tuple[float, float]] = {
    0: (0.0, 0.0),  # P1 DL
    1: (0.0, 2.0),  # P1 UL
    2: (1.0, 1.0),  # P1 Center
    3: (2.0, 2.0),  # P1 UR
    4: (2.0, 0.0),  # P1 DR
    5: (3.2, 0.0),  # P2 DL
    6: (3.2, 2.0),  # P2 UL
    7: (4.2, 1.0),  # P2 Center
    8: (5.2, 2.0),  # P2 UR
    9: (5.2, 0.0),  # P2 DR
}

# Half-Double 6-column index -> corresponding 10-panel physical index (P1 C,UR,DR | P2 DL,UL,C)
HALFDOUBLE_TO_DOUBLE: Tuple[int, ...] = (2, 3, 4, 5, 6, 7)

# Anatomical 1-foot bracket pairs on 10-panel Double & 6-panel Half-Double
DOUBLE_ALLOWED_BRACKETS: Set[Tuple[int, int]] = {
    (0, 2), (1, 2), (2, 3), (2, 4),
    (5, 7), (6, 7), (7, 8), (7, 9),
    (3, 6), (4, 5),
}

HALFDOUBLE_ALLOWED_BRACKETS: Set[Tuple[int, int]] = {
    (0, 1), (0, 2), (3, 5), (4, 5), (1, 4), (2, 3),
}

# Upper vs lower row sets for pitch-relevance mapping
DOUBLE_UPPER_LANES: Set[int] = {1, 3, 6, 8}
DOUBLE_LOWER_LANES: Set[int] = {0, 4, 5, 9}
DOUBLE_CENTER_LANES: Set[int] = {2, 7}

HALFDOUBLE_UPPER_LANES: Set[int] = {1, 4}
HALFDOUBLE_LOWER_LANES: Set[int] = {2, 3}
HALFDOUBLE_CENTER_LANES: Set[int] = {0, 5}


@functools.lru_cache(maxsize=1)
def _load_double_stats() -> Dict[str, Any]:
    path = resource_path("assets", "config", "double_transition_matrix.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@functools.lru_cache(maxsize=1)
def _load_phoenix_skills() -> Dict[str, Any]:
    path = resource_path("assets", "config", "double_phoenix_skills.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _level_tier_key(meter: int) -> str:
    if meter <= 15:
        return "LOW"
    if meter <= 18:
        return "MID"
    if meter <= 21:
        return "HIGH"
    return "BOSS"


def _get_phoenix_skill_profile(skill_key: str, meter: int) -> Dict[str, Any]:
    """Return level-stratified Phoenix skill profile (LOW/MID/HIGH/BOSS) with fallback to ALL."""
    db = _load_phoenix_skills().get("skills", {})
    sk_dict = db.get(skill_key, {})
    if not isinstance(sk_dict, dict):
        return {}
    tier = _level_tier_key(meter)
    prof = sk_dict.get(tier)
    if isinstance(prof, dict) and prof.get("charts", 0) > 0:
        return prof
    return sk_dict.get("ALL", {}) if isinstance(sk_dict.get("ALL"), dict) else {}


def _panel_xy(lane: int, is_halfdouble: bool) -> Tuple[float, float]:
    phys = HALFDOUBLE_TO_DOUBLE[lane] if is_halfdouble else lane
    return DOUBLE_COORDS[phys]


def _panel_dist(a: int, b: int, is_halfdouble: bool) -> float:
    ax, ay = _panel_xy(a, is_halfdouble)
    bx, by = _panel_xy(b, is_halfdouble)
    return math.hypot(ax - bx, ay - by)


def _compute_hip_yaw_deg(l_lane: int, r_lane: int, is_halfdouble: bool) -> float:
    """
    Hip facing angle in degrees (0 deg = facing screen straight forward when R is right of L).
    Positive = turned right/clockwise; Negative = turned left/counter-clockwise.
    |yaw| > 90 deg means crossed/facing away from screen.
    """
    lx, ly = _panel_xy(l_lane, is_halfdouble)
    rx, ry = _panel_xy(r_lane, is_halfdouble)
    dx = rx - lx
    dy = ry - ly
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dy, dx))


@dataclass
class DoubleFootState:
    """Tracks physical 1-player stance on 10-panel Double or 6-panel Half-Double."""
    left_lane: int
    right_lane: int
    last_foot: Optional[str] = None          # "L", "R", or "B"
    last_time_sec: float = -10.0
    last_single_lane: Optional[int] = None
    active_holds: Dict[int, str] = field(default_factory=dict)  # lane -> "L" or "R"
    hip_yaw_deg: float = 0.0

    def clone(self) -> "DoubleFootState":
        return DoubleFootState(
            left_lane=self.left_lane,
            right_lane=self.right_lane,
            last_foot=self.last_foot,
            last_time_sec=self.last_time_sec,
            last_single_lane=self.last_single_lane,
            active_holds=dict(self.active_holds),
            hip_yaw_deg=self.hip_yaw_deg,
        )

    def foot_holding(self, foot: str) -> List[int]:
        return [ln for ln, f in self.active_holds.items() if f == foot]

    def center_x(self, is_halfdouble: bool) -> float:
        lx, _ = _panel_xy(self.left_lane, is_halfdouble)
        rx, _ = _panel_xy(self.right_lane, is_halfdouble)
        return 0.5 * (lx + rx)


class DoubleFootSolver:
    """Biomechanical feasibility and ergonomic cost solver for 1-player Double & Half-Double."""

    MAX_STEP_STRIDE = 2.68     # ~80cm physical reach between L and R during streams/holds
    MAX_JUMP_STRIDE = 2.86     # ~86cm max comfortable 2-foot jump span
    MAX_FOOT_TRAVEL_16TH = 2.35  # Max single-foot displacement in 1/16 step (no pad teleports)

    @classmethod
    def solve_single_step(
        cls,
        state: DoubleFootState,
        lane: int,
        cur_time: float,
        target_meter: int,
        is_halfdouble: bool,
        is_hold_head: bool = False,
        allow_twist: bool = True,
        marathon_forward: bool = False,
    ) -> Tuple[bool, Optional[DoubleFootState], float, str]:
        """Evaluate stepping onto `lane` with either L or R foot; return best valid next state."""
        if lane in state.active_holds:
            return False, None, float("inf"), "Lane already occupied by active hold"

        dt = cur_time - state.last_time_sec if state.last_time_sec > -5.0 else 1.0
        max_yaw = 58.0 if marathon_forward else (142.0 if (allow_twist and target_meter >= 16) else (105.0 if allow_twist else 68.0))
        if is_hold_head:
            max_yaw = min(max_yaw, 100.0)

        best: Optional[Tuple[float, DoubleFootState, str]] = None
        for foot in ("L", "R"):
            # Locked by an active hold on this foot
            if state.foot_holding(foot):
                continue

            other_foot = "R" if foot == "L" else "L"
            other_lane = state.right_lane if foot == "L" else state.left_lane
            own_prev_lane = state.left_lane if foot == "L" else state.right_lane

            # Cannot place both feet on the same panel
            if lane == other_lane:
                continue

            # Natural opening stance (PDF p.8): first step uses L on left half, R on right half
            if state.last_foot is None:
                mid_x = 2.6
                lx_cand, _ = _panel_xy(lane, is_halfdouble)
                if foot == "L" and lx_cand > mid_x:
                    continue
                if foot == "R" and lx_cand < mid_x:
                    continue

            # Strict L-R alternation / zero one-foots on fast steps (PDF p.9, 12-13)
            other_is_holding = bool(state.foot_holding(other_foot))
            if state.last_foot == foot:
                if other_is_holding:
                    # Tap-under-hold with free foot is allowed at readable cadence (>= 0.14s)
                    if dt < (0.135 if target_meter >= 18 else 0.165):
                        continue
                else:
                    # True double-step banned under 0.34s
                    if dt < 0.34:
                        continue

            # Check stride between L and R, plus outer span against any active holds
            new_l = lane if foot == "L" else state.left_lane
            new_r = lane if foot == "R" else state.right_lane
            stride = _panel_dist(new_l, new_r, is_halfdouble)
            stride_cap = cls.MAX_STEP_STRIDE if not other_is_holding else 2.55
            if stride > stride_cap:
                continue
            if any(_panel_dist(lane, hl, is_halfdouble) > cls.MAX_JUMP_STRIDE for hl in state.active_holds):
                continue

            # Check single-foot travel speed (v3 no-pad-teleport caps)
            travel = _panel_dist(own_prev_lane, lane, is_halfdouble)
            if dt < 0.15 and travel > cls.MAX_FOOT_TRAVEL_16TH:
                continue
            if dt < 0.28 and travel > 3.10:
                continue

            # Check hip yaw (prevents accidental 360-deg spins & unhealthy reverse twists, PDF p.8-9)
            yaw = _compute_hip_yaw_deg(new_l, new_r, is_halfdouble)
            if abs(yaw) > max_yaw:
                continue

            # Prevent violent instantaneous hip whips at high speed (PDF p.8)
            yaw_delta = abs(yaw - state.hip_yaw_deg)
            if dt < 0.16 and yaw_delta > 115.0:
                continue

            # Ergonomic cost
            cost = 0.45 * travel + 0.25 * max(0.0, stride - 1.5)
            if abs(yaw) > 75.0:
                cost += (abs(yaw) - 75.0) * 0.045
            if dt < 0.20 and yaw_delta > 75.0:
                cost += (yaw_delta - 75.0) * 0.05
            if state.last_foot == foot and not other_is_holding:
                cost += 8.0
            # Gentle bias toward keeping L left of R when otherwise tied
            lx_n, _ = _panel_xy(new_l, is_halfdouble)
            rx_n, _ = _panel_xy(new_r, is_halfdouble)
            if lx_n > rx_n + 0.1:
                cost += 1.6 if not marathon_forward else 12.0

            nxt = state.clone()
            nxt.left_lane = new_l
            nxt.right_lane = new_r
            nxt.last_foot = foot
            nxt.last_time_sec = cur_time
            nxt.last_single_lane = lane
            nxt.hip_yaw_deg = yaw
            if is_hold_head:
                nxt.active_holds[lane] = foot

            if best is None or cost < best[0]:
                best = (cost, nxt, foot)

        if best is None:
            return False, None, float("inf"), "No biomechanically valid foot assignment"
        return True, best[1], best[0], best[2]

    @classmethod
    def solve_pair_step(
        cls,
        state: DoubleFootState,
        pair: Tuple[int, int],
        cur_time: float,
        target_meter: int,
        is_halfdouble: bool,
        allow_bracket: bool = False,
        is_hold_pair: bool = False,
    ) -> Tuple[bool, Optional[DoubleFootState], float, str]:
        """Solve a 2-panel Jump, Double-Hold, or 1-foot Bracket."""
        a, b = min(pair), max(pair)
        if a == b or a in state.active_holds or b in state.active_holds:
            return False, None, float("inf"), "Occupied or identical pair"

        dt = cur_time - state.last_time_sec if state.last_time_sec > -5.0 else 1.0
        allowed_brk = HALFDOUBLE_ALLOWED_BRACKETS if is_halfdouble else DOUBLE_ALLOWED_BRACKETS
        best: Optional[Tuple[float, DoubleFootState, str]] = None

        # 1. Try 1-foot anatomical bracket if allowed and not holding on that foot
        if allow_bracket and not is_hold_pair and (a, b) in allowed_brk and target_meter >= 15:
            for foot in ("L", "R"):
                if state.foot_holding(foot):
                    continue
                if state.last_foot == foot and dt < 0.30:
                    continue
                other_lane = state.right_lane if foot == "L" else state.left_lane
                if a == other_lane or b == other_lane:
                    continue
                # Representative bracket foot position = midpoint of (a, b)
                ax, ay = _panel_xy(a, is_halfdouble)
                bx, by = _panel_xy(b, is_halfdouble)
                mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
                ox, oy = _panel_xy(other_lane, is_halfdouble)
                if math.hypot(mx - ox, my - oy) > cls.MAX_STEP_STRIDE:
                    continue
                # Enforce exact outer span against every active hold (prevents e.g. hold 8 + bracket (3,6) = 3.20!)
                if any(
                    _panel_dist(a, hl, is_halfdouble) > cls.MAX_JUMP_STRIDE
                    or _panel_dist(b, hl, is_halfdouble) > cls.MAX_JUMP_STRIDE
                    for hl in state.active_holds
                ):
                    continue
                # Use inner panel (closer to center bridge) as representative lane so consecutive
                # 1-foot bracket runs flow naturally across all 10 panels without artificial stride lock
                new_l = b if foot == "L" else state.left_lane
                new_r = a if foot == "R" else state.right_lane
                # Compute true biomechanical hip yaw from actual foot centers (bracket midpoint vs other foot)
                lx_y, ly_y = (mx, my) if foot == "L" else (ox, oy)
                rx_y, ry_y = (mx, my) if foot == "R" else (ox, oy)
                yaw = math.degrees(math.atan2(ry_y - ly_y, rx_y - lx_y)) if (abs(rx_y - lx_y) > 1e-6 or abs(ry_y - ly_y) > 1e-6) else 0.0
                max_brk_yaw = 122.0 if target_meter >= 20 else 105.0
                if abs(yaw) > max_brk_yaw:
                    continue
                nxt = state.clone()
                nxt.left_lane = new_l
                nxt.right_lane = new_r
                nxt.last_foot = foot
                nxt.last_time_sec = cur_time
                nxt.last_single_lane = None
                nxt.hip_yaw_deg = yaw
                # Prefer smooth 1-foot bracket flow over stopping on a 2-foot jump
                cost = 0.50 + abs(yaw) * 0.010
                if best is None or cost < best[0]:
                    best = (cost, nxt, f"BRK_{foot}")

        # 2. Try 2-foot Jump / Double-Hold (requires both feet free)
        if not state.active_holds:
            span = _panel_dist(a, b, is_halfdouble)
            if span <= cls.MAX_JUMP_STRIDE:
                ax, _ = _panel_xy(a, is_halfdouble)
                bx, _ = _panel_xy(b, is_halfdouble)
                # Assign left foot to leftmost panel to keep forward stance (PDF p.13 anti-ambiguity)
                l_ln, r_ln = (a, b) if ax <= bx else (b, a)
                yaw = _compute_hip_yaw_deg(l_ln, r_ln, is_halfdouble)
                if abs(yaw) <= 85.0:
                    t_l = _panel_dist(state.left_lane, l_ln, is_halfdouble)
                    t_r = _panel_dist(state.right_lane, r_ln, is_halfdouble)
                    if dt >= 0.20 or max(t_l, t_r) <= 2.45:
                        nxt = state.clone()
                        nxt.left_lane = l_ln
                        nxt.right_lane = r_ln
                        nxt.last_foot = "B"
                        nxt.last_time_sec = cur_time
                        nxt.last_single_lane = None
                        nxt.hip_yaw_deg = yaw
                        if is_hold_pair:
                            nxt.active_holds[l_ln] = "L"
                            nxt.active_holds[r_ln] = "R"
                        cost = 0.35 * (t_l + t_r) + 0.15 * span + abs(yaw) * 0.01
                        if best is None or cost < best[0]:
                            best = (cost, nxt, "JUMP")

        if best is None:
            return False, None, float("inf"), "No valid pair stance"
        return True, best[1], best[0], best[2]

    @classmethod
    def solve_triple_step(
        cls,
        state: DoubleFootState,
        lanes3: Tuple[int, int, int],
        cur_time: float,
        is_halfdouble: bool,
    ) -> Tuple[bool, Optional[DoubleFootState], float]:
        """Solve a 3-panel Hand/Triple Slam (1 anatomical bracket foot + 1 single tap foot)."""
        if state.active_holds:
            return False, None, float("inf")
        a, b, c = sorted(lanes3)
        allowed_brk = HALFDOUBLE_ALLOWED_BRACKETS if is_halfdouble else DOUBLE_ALLOWED_BRACKETS
        best: Optional[Tuple[float, DoubleFootState]] = None

        for brk_pair, tap_ln in (((a, b), c), ((b, c), a), ((a, c), b)):
            if brk_pair not in allowed_brk:
                continue
            max_outer = max(
                _panel_dist(a, b, is_halfdouble),
                _panel_dist(b, c, is_halfdouble),
                _panel_dist(a, c, is_halfdouble),
            )
            if max_outer > cls.MAX_JUMP_STRIDE:
                continue
            bx = 0.5 * (_panel_xy(brk_pair[0], is_halfdouble)[0] + _panel_xy(brk_pair[1], is_halfdouble)[0])
            by = 0.5 * (_panel_xy(brk_pair[0], is_halfdouble)[1] + _panel_xy(brk_pair[1], is_halfdouble)[1])
            tx, ty = _panel_xy(tap_ln, is_halfdouble)
            if math.hypot(bx - tx, by - ty) > cls.MAX_JUMP_STRIDE:
                continue
            if bx <= tx:
                l_ln, r_ln = brk_pair[0], tap_ln
            else:
                l_ln, r_ln = tap_ln, brk_pair[1]
            yaw = _compute_hip_yaw_deg(l_ln, r_ln, is_halfdouble)
            if abs(yaw) > 80.0:
                continue
            nxt = state.clone()
            nxt.left_lane = l_ln
            nxt.right_lane = r_ln
            nxt.last_foot = "B"
            nxt.last_time_sec = cur_time
            nxt.last_single_lane = None
            nxt.hip_yaw_deg = yaw
            cost = abs(yaw) * 0.02 + math.hypot(bx - tx, by - ty) * 0.4
            if best is None or cost < best[0]:
                best = (cost, nxt)

        if best is None:
            return False, None, float("inf")
        return True, best[1], best[0]

    @classmethod
    def solve_quad_step(
        cls,
        state: DoubleFootState,
        lanes4: Tuple[int, int, int, int],
        cur_time: float,
        is_halfdouble: bool,
    ) -> Tuple[bool, Optional[DoubleFootState], float]:
        """Solve a 4-panel Double-Bracket Quad (L-foot anatomical bracket + R-foot anatomical bracket)."""
        if state.active_holds:
            return False, None, float("inf")
        q = tuple(sorted(lanes4))
        if len(set(q)) != 4:
            return False, None, float("inf")
        max_outer = max(_panel_dist(q[i], q[j], is_halfdouble) for i in range(4) for j in range(i + 1, 4))
        if max_outer > cls.MAX_JUMP_STRIDE:
            return False, None, float("inf")
        allowed_brk = HALFDOUBLE_ALLOWED_BRACKETS if is_halfdouble else DOUBLE_ALLOWED_BRACKETS
        best: Optional[Tuple[float, DoubleFootState]] = None
        # Try all 3 partitions of 4 lanes into two pairs
        a, b, c, d = q
        for p1, p2 in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            if p1 not in allowed_brk or p2 not in allowed_brk:
                continue
            c1x = 0.5 * (_panel_xy(p1[0], is_halfdouble)[0] + _panel_xy(p1[1], is_halfdouble)[0])
            c1y = 0.5 * (_panel_xy(p1[0], is_halfdouble)[1] + _panel_xy(p1[1], is_halfdouble)[1])
            c2x = 0.5 * (_panel_xy(p2[0], is_halfdouble)[0] + _panel_xy(p2[1], is_halfdouble)[0])
            c2y = 0.5 * (_panel_xy(p2[0], is_halfdouble)[1] + _panel_xy(p2[1], is_halfdouble)[1])
            if math.hypot(c1x - c2x, c1y - c2y) > 2.45:
                continue
            l_pair, r_pair = (p1, p2) if c1x <= c2x else (p2, p1)
            l_ln, r_ln = l_pair[0], r_pair[1]
            yaw = _compute_hip_yaw_deg(l_ln, r_ln, is_halfdouble)
            if abs(yaw) > 85.0:
                continue
            nxt = state.clone()
            nxt.left_lane = l_ln
            nxt.right_lane = r_ln
            nxt.last_foot = "B"
            nxt.last_time_sec = cur_time
            nxt.last_single_lane = None
            nxt.hip_yaw_deg = yaw
            cost = abs(yaw) * 0.02 + math.hypot(c1x - c2x, c1y - c2y) * 0.35
            if best is None or cost < best[0]:
                best = (cost, nxt)
        if best is None:
            return False, None, float("inf")
        return True, best[1], best[0]


class _BaseMultiPanelBuilder:
    """Shared choreography engine for 10-panel Double and 6-panel Half-Double."""

    IS_HALFDOUBLE: bool = False
    NUM_LANES: int = 10

    @classmethod
    def _extract_single_events(
        cls,
        single_event_map: Dict[float, str],
    ) -> List[Dict[str, Any]]:
        """
        Extract timing, event class (TAP / HOLD / DOUBLE_HOLD / JUMP / TRIPLE),
        hold durations, and vertical pitch bias from the rhythmic event_map.
        """
        sorted_beats = sorted(single_event_map.keys())
        # Map each hold head beat & lane -> hold tail beat
        open_h: Dict[int, float] = {}
        hold_end_by_start: Dict[Tuple[float, int], float] = {}
        for b in sorted_beats:
            row = str(single_event_map[b])
            for ln, ch in enumerate(row):
                if ch == "2":
                    open_h[ln] = b
                elif ch == "3" and ln in open_h:
                    hold_end_by_start[(open_h.pop(ln), ln)] = b

        events: List[Dict[str, Any]] = []
        for b in sorted_beats:
            row = str(single_event_map[b])
            taps = [i for i, ch in enumerate(row) if ch == "1"]
            heads = [i for i, ch in enumerate(row) if ch == "2"]
            active = taps + heads
            if not active:
                continue

            # Vertical pitch hint from source 5-panel chart (upper {1,3} vs lower {0,4})
            up_c = sum(1 for i in active if i in (1, 3))
            lo_c = sum(1 for i in active if i in (0, 4))
            pitch_hint = 1 if up_c > lo_c else (-1 if lo_c > up_c else 0)

            if len(heads) >= 2:
                end_bs = [hold_end_by_start.get((b, ln), b + 2.0) for ln in heads[:2]]
                end_b = max(b + 0.5, min(end_bs))
                events.append({"beat": b, "kind": "DOUBLE_HOLD", "end_beat": end_b, "pitch": pitch_hint})
            elif len(heads) == 1:
                end_b = hold_end_by_start.get((b, heads[0]), b + 1.0)
                if end_b <= b + 0.25:
                    events.append({"beat": b, "kind": "TAP", "end_beat": None, "pitch": pitch_hint})
                else:
                    events.append({"beat": b, "kind": "HOLD", "end_beat": end_b, "pitch": pitch_hint})
            elif len(taps) >= 3:
                events.append({"beat": b, "kind": "TRIPLE", "end_beat": None, "pitch": pitch_hint})
            elif len(taps) == 2:
                events.append({"beat": b, "kind": "PAIR", "end_beat": None, "pitch": pitch_hint})
            else:
                events.append({"beat": b, "kind": "TAP", "end_beat": None, "pitch": pitch_hint})

        return events

    @classmethod
    def build_from_single(
        cls,
        single_event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        selected_meter: int,
        measure_roles: List[str],
        skill_focus: str = "MIX",
        marathon_mode: bool = False,
        audio_duration_sec: float = 0.0,
        music_follow: bool = False,
        measure_musical_ctx: Optional[List[Dict[str, Any]]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Dict[float, str], Dict[str, Any]]:
        """
        Choreograph a complete 10-panel Double or 6-panel Half-Double chart from rhythmic events.
        Returns `(event_map, stats)`.
        """
        is_hd = cls.IS_HALFDOUBLE
        n_lanes = cls.NUM_LANES
        stats_db = _load_double_stats()
        sub_db = stats_db.get("halfdouble" if is_hd else "double", {})
        trans_db: Dict[str, Dict[str, float]] = sub_db.get("transitions", {})
        trigram_db: Dict[str, float] = sub_db.get("top_trigrams", {})
        pair_db: Dict[str, float] = sub_db.get("top_pairs", {})
        target_panel_dist: Dict[int, float] = {
            int(k): float(v) for k, v in sub_db.get("panel_dist", {}).items()
        }

        events = cls._extract_single_events(single_event_map)
        if not events:
            return {}, {"playable_notes": 0, "holds": 0, "jumps": 0, "brackets": 0, "triples": 0}

        # Parse active Drop Skills into an ordered list for multi-skill Drop phrase rotation
        sf_upper = str(skill_focus or "MIX").upper()
        has_twist = "TWIST" in sf_upper
        has_drill = "DRILL" in sf_upper
        has_brk = "BRACKET" in sf_upper
        has_run = "RUN" in sf_upper
        has_ln = "LONG" in sf_upper
        active_drop_list: List[str] = []
        if has_run:
            active_drop_list.append("RUN_D")
        if has_twist:
            active_drop_list.append("TWIST_D")
        if has_drill:
            active_drop_list.append("DRILL_D")
        if has_brk:
            active_drop_list.append("BRACKET_D")
        if has_ln:
            active_drop_list.append("LONGNOTE_D")

        tier_key = _level_tier_key(selected_meter)

        # Load level-stratified Phoenix skill profiles (mined from 24/30 Phoenix Title charts + 739 specialist charts)
        phoenix_profiles: Dict[str, Dict[str, Any]] = {}
        for sk_name in ("RUN_D", "TWIST_D", "DRILL_D", "BRACKET_D", "LONGNOTE_D", "HALF"):
            phoenix_profiles[sk_name] = _get_phoenix_skill_profile(sk_name, selected_meter)

        # Extract clean non-drill 8-note Phoenix motifs per skill for Drop stream guidance
        def _clean_motifs(sk_name: str, expected_lanes: int) -> List[Tuple[int, ...]]:
            raw_m = phoenix_profiles.get(sk_name, {}).get("top_oct_motifs", [])
            out_m: List[Tuple[int, ...]] = []
            for s_m in raw_m:
                if not isinstance(s_m, str) or len(s_m) != 8 or not s_m.isdigit():
                    continue
                tup = tuple(int(c) for c in s_m)
                if any(x >= expected_lanes for x in tup):
                    continue
                if any(tup[k] == tup[k - 1] for k in range(1, 8)):
                    continue
                # Exclude pure 2-panel oscillation from RUN/TWIST/HALF motif pools
                if sk_name != "DRILL_D" and len(set(tup)) <= 2:
                    continue
                out_m.append(tup)
                # Include horizontal mirror for richer 10-panel / 6-panel symmetry
                mir = tuple((expected_lanes - 1) - x for x in tup)
                if mir != tup:
                    out_m.append(mir)
            return list(dict.fromkeys(out_m))

        skill_motifs: Dict[str, List[Tuple[int, ...]]] = {
            "RUN_D": _clean_motifs("RUN_D", 10),
            "TWIST_D": _clean_motifs("TWIST_D", 10),
            "HALF": _clean_motifs("HALF", 6),
        }

        # Build candidate pair list ranked by real official chart frequency (boosted by BRACKET_D if checked)
        brk_pair_db = phoenix_profiles.get("BRACKET_D", {}).get("top_pairs", {}) if (not is_hd and has_brk) else {}
        hd_pair_db = phoenix_profiles.get("HALF", {}).get("top_pairs", {}) if is_hd else {}
        merged_pair_db: Dict[str, float] = dict(pair_db)
        for pk, pv in (hd_pair_db if is_hd else brk_pair_db).items():
            merged_pair_db[pk] = 0.55 * float(pv) + 0.45 * float(merged_pair_db.get(pk, 0.01))

        cand_pairs: List[Tuple[int, int, float]] = []
        for pk, pv in merged_pair_db.items():
            try:
                pa, pb = (int(x) for x in pk.split("-"))
                if 0 <= pa < n_lanes and 0 <= pb < n_lanes and pa != pb:
                    if _panel_dist(pa, pb, is_hd) <= DoubleFootSolver.MAX_JUMP_STRIDE:
                        cand_pairs.append((min(pa, pb), max(pa, pb), float(pv)))
            except ValueError:
                continue
        if not cand_pairs:
            for pa in range(n_lanes):
                for pb in range(pa + 1, n_lanes):
                    if _panel_dist(pa, pb, is_hd) <= DoubleFootSolver.MAX_JUMP_STRIDE:
                        cand_pairs.append((pa, pb, 0.02))

        # Precompute legal 3-panel triple combinations prioritized by official BRACKET_D / HALF frequencies
        tri_freq_db = (
            phoenix_profiles.get("HALF", {}).get("top_triples", {})
            if is_hd else phoenix_profiles.get("BRACKET_D", {}).get("top_triples", {})
        )
        allowed_brk = HALFDOUBLE_ALLOWED_BRACKETS if is_hd else DOUBLE_ALLOWED_BRACKETS
        cand_triples: List[Tuple[int, int, int]] = []
        for ba, bb in sorted(allowed_brk):
            bx = 0.5 * (_panel_xy(ba, is_hd)[0] + _panel_xy(bb, is_hd)[0])
            by = 0.5 * (_panel_xy(ba, is_hd)[1] + _panel_xy(bb, is_hd)[1])
            for tc in range(n_lanes):
                if tc in (ba, bb):
                    continue
                tx, ty = _panel_xy(tc, is_hd)
                if math.hypot(bx - tx, by - ty) <= DoubleFootSolver.MAX_JUMP_STRIDE:
                    max_tri_span = max(
                        _panel_dist(ba, bb, is_hd),
                        _panel_dist(ba, tc, is_hd),
                        _panel_dist(bb, tc, is_hd),
                    )
                    if max_tri_span <= DoubleFootSolver.MAX_JUMP_STRIDE:
                        tri = tuple(sorted((ba, bb, tc)))
                        if tri not in cand_triples:
                            cand_triples.append(tri)
        cand_triples.sort(key=lambda t: -float(tri_freq_db.get(f"{t[0]}-{t[1]}-{t[2]}", 0.0)))

        # Center-pad grouped 3-note clusters ("nhay chum 3 nut o giua pad") on the inner bridge
        # Double: {2,3,4,5,6,7} with core seam {3,4,5,6}; Half-Double: inner {0..5}
        center_triples: Set[Tuple[int, int, int]] = set()
        core_bridge_triples: Set[Tuple[int, int, int]] = set()
        for tri in cand_triples:
            if is_hd:
                center_triples.add(tri)
                if sum(1 for x in tri if x in (1, 2, 3, 4)) >= 2:
                    core_bridge_triples.add(tri)
            else:
                if all(2 <= x <= 7 for x in tri):
                    center_triples.add(tri)
                    if sum(1 for x in tri if x in (3, 4, 5, 6)) >= 2:
                        core_bridge_triples.add(tri)

        # Precompute bar hit density so sparse heavy-beat ("dung dung") intro/breakdown bars are cleanly detected
        bar_hit_counts: Dict[int, int] = {}
        for _ev in events:
            _m = int(float(_ev["beat"]) // 4.0)
            bar_hit_counts[_m] = bar_hit_counts.get(_m, 0) + 1

        # Precompute legal 4-panel Double-Bracket Quads (L-foot bracket + R-foot bracket) for D22-D24 / HD22-HD24
        cand_quads: List[Tuple[int, int, int, int]] = []
        brk_sorted = sorted(allowed_brk)
        for i_b, b1 in enumerate(brk_sorted):
            for b2 in brk_sorted[i_b + 1:]:
                if set(b1) & set(b2):
                    continue
                q4 = tuple(sorted(b1 + b2))
                if q4 in cand_quads:
                    continue
                mx4 = max(_panel_dist(q4[i], q4[j], is_hd) for i in range(4) for j in range(i + 1, 4))
                c1x = 0.5 * (_panel_xy(b1[0], is_hd)[0] + _panel_xy(b1[1], is_hd)[0])
                c1y = 0.5 * (_panel_xy(b1[0], is_hd)[1] + _panel_xy(b1[1], is_hd)[1])
                c2x = 0.5 * (_panel_xy(b2[0], is_hd)[0] + _panel_xy(b2[1], is_hd)[0])
                c2y = 0.5 * (_panel_xy(b2[0], is_hd)[1] + _panel_xy(b2[1], is_hd)[1])
                if mx4 <= DoubleFootSolver.MAX_JUMP_STRIDE and math.hypot(c1x - c2x, c1y - c2y) <= 2.40:
                    cand_quads.append(q4)

        # Prioritize anatomical 1-foot bracket pairs inside cand_pairs for BOSS Bracket Runs & Bracket Drills
        bracket_pairs: List[Tuple[int, int, float]] = [
            (pa, pb, max(pv, 0.04)) for (pa, pb, pv) in cand_pairs if (pa, pb) in allowed_brk
        ]
        for ba, bb in brk_sorted:
            if not any(pa == ba and pb == bb for pa, pb, _ in bracket_pairs):
                bracket_pairs.append((ba, bb, 0.04))

        # Initial neutral forward stance on the center bridge (PDF p.8)
        if is_hd:
            state = DoubleFootState(left_lane=2, right_lane=3)  # P1-DR + P2-DL
        else:
            state = DoubleFootState(left_lane=4, right_lane=5)  # P1-DR + P2-DL

        out_map: Dict[float, List[str]] = {}
        pending_hold_tails: Dict[int, float] = {}  # lane -> end_beat
        pending_hold_heads: Dict[int, float] = {}  # lane -> start_beat
        last_hold_end_by_lane: Dict[int, float] = {}  # lane -> last closed tail beat
        recent_hold_lanes: deque = deque(maxlen=6)
        recent_lanes: deque = deque(maxlen=24)
        recent_pairs: deque = deque(maxlen=6)
        recent_triples: deque = deque(maxlen=4)
        panel_counts: List[int] = [0] * n_lanes
        total_emitted_taps = 0

        # Stats
        hold_cnt = 0
        jump_cnt = 0
        brk_cnt = 0
        triple_cnt = 0
        quad_cnt = 0
        last_jump_beat = -10.0
        last_pair_was_open_jump = False
        last_brk_pair: Optional[Tuple[int, int]] = None
        last_chord_lanes: Set[int] = set()
        last_chord_beat: float = -10.0
        brk_drill_pair_a: Optional[Tuple[int, int]] = None
        brk_drill_pair_b: Optional[Tuple[int, int]] = None
        brk_drill_rem: int = 0
        # Guided Phoenix 8-note motif state for authentic Drop streams (TWIST_D / RUN_D / HALF)
        guided_motif: List[int] = []
        guided_pos: int = 0
        guided_half_key: Tuple[int, int] = (-1, -1)
        recent_motifs: deque = deque(maxlen=12)
        motif_cursor: int = 0

        # Dynamic zone itinerary for 10-panel Double (cycles smoothly across pads via bridge!)
        # 0=BRIDGE (2.6), 1=LEFT_PAD (1.3), 2=BRIDGE (2.6), 3=RIGHT_PAD (3.9), 4=SWEEP_LR, 5=SWEEP_RL
        zone_cycle = ("BRIDGE", "LEFT_PAD", "BRIDGE", "RIGHT_PAD", "SWEEP_LR", "SWEEP_RL")

        def _put_char(beat_val: float, lane_i: int, ch: str) -> None:
            row_arr = out_map.setdefault(beat_val, ["0"] * n_lanes)
            cur = row_arr[lane_i]
            if cur == "0" or (cur == "1" and ch in ("2", "3")):
                row_arr[lane_i] = ch

        def _flush_tails_up_to(limit_beat: float, reserve_gap_for_chord: bool = False) -> None:
            due = [ln for ln, eb in pending_hold_tails.items() if eb <= limit_beat + 1e-6]
            for ln in due:
                eb = pending_hold_tails.pop(ln)
                sb = pending_hold_heads.pop(ln, eb - 1.0)
                close_b = eb
                # Leave a clean 1/16 release gap before jumps/brackets/triples when a tail lands on the exact same beat
                if reserve_gap_for_chord and abs(eb - limit_beat) < 1e-4 and (eb - 0.25) > sb + 1e-4:
                    close_b = round(eb - 0.25, 6)
                _put_char(close_b, ln, "3")
                state.active_holds.pop(ln, None)
                last_hold_end_by_lane[ln] = close_b

        upper_set = HALFDOUBLE_UPPER_LANES if is_hd else DOUBLE_UPPER_LANES
        lower_set = HALFDOUBLE_LOWER_LANES if is_hd else DOUBLE_LOWER_LANES

        # Determine safe last beat within audio duration
        max_beat_q = None
        if audio_duration_sec > 1.5:
            mb = max(4.0, timing_map.time_to_beat(max(1.0, float(audio_duration_sec) - 0.35)))
            max_beat_q = math.floor(mb * 4.0) * 0.25

        for ev_idx, ev in enumerate(events):
            b = float(ev["beat"])
            if max_beat_q is not None and b > max_beat_q + 1e-6:
                break
            cur_time = timing_map.beat_to_time(b)
            kind = str(ev["kind"])
            _flush_tails_up_to(b, reserve_gap_for_chord=(kind in ("PAIR", "TRIPLE", "HOLD")))

            m = int(b // 4.0)
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            is_drop = role in ("CLIMAX", "PRE_DROP")
            is_energetic_ramp = role in ("RAMP", "PRE_DROP")
            pitch_hint = int(ev.get("pitch", 0))
            in_bar = int(round((b % 4.0) * 4.0))
            end_b = ev.get("end_beat")

            # Marathon skill scheduling (same 60-70% Forward Run / 10% Stair / 10% Drill / 10% Bracket philosophy!)
            mar_skill = None
            if marathon_mode and role not in ("BREAKDOWN", "REST", "ENDING", "COOLDOWN"):
                s10 = (m // 2) % 10
                if s10 == 2:
                    mar_skill = "SWEEP"
                elif s10 == 4:
                    mar_skill = "DRILL"
                elif s10 == 7:
                    mar_skill = "BRACKET"
                else:
                    mar_skill = "RUN"

            # Resolve active Drop skill for this measure (level-aware Phoenix skill specialization)
            p_idx = m // 4
            if marathon_mode and mar_skill is not None:
                active_sk = {
                    "RUN": "HALF" if is_hd else "RUN_D",
                    "SWEEP": "HALF" if is_hd else "RUN_D",
                    "DRILL": "DRILL_D",
                    "BRACKET": "BRACKET_D",
                }.get(mar_skill, "HALF" if is_hd else "RUN_D")
            elif is_drop and active_drop_list:
                active_sk = active_drop_list[p_idx % len(active_drop_list)]
            elif is_drop:
                # Default MIX in Drops: blend authentic Phoenix Double / Half-Double skills scaled to level
                if is_hd:
                    if selected_meter >= 24:
                        active_sk = ("BRACKET_RUN_D", "BRACKET_D", "HALF", "DRILL_D", "LONGNOTE_D")[p_idx % 5]
                    elif selected_meter >= 22:
                        active_sk = ("HALF", "BRACKET_D", "HALF", "DRILL_D", "LONGNOTE_D")[p_idx % 5]
                    else:
                        active_sk = "HALF"
                elif selected_meter >= 24:
                    # D24 Overlord MIX: heavy 1-foot bracket walking/running DNA (di 1 ban chan 2 nut!)
                    # blended with Bracket Drills, Bracket-Twists, Triples/Quads & Hold-Brackets
                    active_sk = ("BRACKET_RUN_D", "BRACKET_D", "BRACKET_RUN_D", "DRILL_D", "TWIST_D", "LONGNOTE_D")[p_idx % 6]
                elif selected_meter >= 23:
                    # D23 True Boss MIX: rich bracket runs + twists + drills + holds
                    active_sk = ("BRACKET_RUN_D", "TWIST_D", "BRACKET_D", "DRILL_D", "LONGNOTE_D", "RUN_D")[p_idx % 6]
                elif selected_meter >= 22:
                    # D22 Entry Boss MIX: balanced speed runs, twists, true drills, moderate brackets & holds
                    active_sk = ("RUN_D", "TWIST_D", "BRACKET_D", "DRILL_D", "LONGNOTE_D", "TWIST_D")[p_idx % 6]
                elif selected_meter >= 19:
                    active_sk = ("RUN_D", "BRACKET_D", "TWIST_D", "DRILL_D", "LONGNOTE_D")[p_idx % 5]
                elif selected_meter >= 18:
                    active_sk = ("RUN_D", "TWIST_D", "BRACKET_D", "DRILL_D")[p_idx % 4]
                elif selected_meter >= 15:
                    active_sk = ("RUN_D", "TWIST_D", "RUN_D", "DRILL_D")[p_idx % 4]
                else:
                    active_sk = ("RUN_D", "TWIST_D")[p_idx % 2]
            else:
                if selected_meter >= 23 and is_energetic_ramp and not marathon_mode:
                    active_sk = ("BRACKET_D", "TWIST_D", "LONGNOTE_D", "RUN_D")[p_idx % 4]
                else:
                    active_sk = "HALF" if is_hd else "RUN_D"

            # Select active Phoenix statistical priors for this measure (level-stratified!)
            sk_prof_key = "HALF" if is_hd else ("BRACKET_D" if active_sk == "BRACKET_RUN_D" else active_sk)
            sk_prof = phoenix_profiles.get(sk_prof_key, {})
            sk_trans = sk_prof.get("transitions", {})
            sk_trigrams = sk_prof.get("top_trigrams", {})

            # Level-scaled Boss & Drop Skill event promotion
            # NOTE: On D10-D22 and ALL Half-Double drills, DRILL_D stays a PURE crisp 2-panel single drill!
            # Disjoint 1-foot Bracket Drills activate only on 10-panel D23-D24 odd bars (never mixing single taps mid-bracket!).
            want_bracket_run = (
                (active_sk == "BRACKET_RUN_D")
                or (active_sk == "BRACKET_D" and selected_meter >= 23)
                or (selected_meter >= 24 and is_drop and active_sk not in ("LONGNOTE_D", "DRILL_D"))
            )
            want_bracket_drill = (
                (not is_hd)
                and active_sk == "DRILL_D"
                and selected_meter >= 23
                and is_drop
                and (m % 2 == 1)
            )
            gap_prev_ev = (b - float(events[ev_idx - 1]["beat"])) if ev_idx > 0 else 4.0
            gap_next_ev = (float(events[ev_idx + 1]["beat"]) - b) if (ev_idx + 1 < len(events)) else 4.0
            bar_hits_here = bar_hit_counts.get(m, 8)
            m_ctx_here = (measure_musical_ctx[m] if (measure_musical_ctx and m < len(measure_musical_ctx)) else {}) or {}
            # Detect quiet vocal-only bars if audio context is available; otherwise allow bass/kick boom detection
            is_soft_vocal_bar = bool(m_ctx_here.get("is_vocal_sustained", False)) and float(m_ctx_here.get("bass_energy", 1.0)) < 0.28
            is_heavy_boom_hit = (
                selected_meter >= 20
                and not marathon_mode
                and not state.active_holds
                and not is_soft_vocal_bar
                and active_sk != "DRILL_D"
                and role in ("WARMUP", "BREAKDOWN", "RAMP", "PRE_DROP")
                and (
                    # Classic sparse BOOM-BOOM intro/breakdown kicks (e.g. Onslaught intro: 2-6 hits/bar, spaced >= 0.75-1.0b)
                    (bar_hits_here <= 6 and gap_next_ev >= 0.75 and (gap_prev_ev >= 0.75 or in_bar in (0, 4, 8, 12)))
                    or (bar_hits_here <= 7 and in_bar in (0, 4, 8, 12) and gap_prev_ev >= 0.75 and gap_next_ev >= 0.75)
                    or (selected_meter >= 23 and role in ("WARMUP", "BREAKDOWN") and gap_prev_ev >= 1.0 and gap_next_ev >= 0.75)
                )
            )
            prefer_center_triple = False
            if is_heavy_boom_hit and kind in ("TAP", "PAIR"):
                min_boom_gap = 0.75 if selected_meter >= 23 else 1.0
                if (b - last_jump_beat) >= min_boom_gap - 1e-6:
                    kind = "TRIPLE"
                    prefer_center_triple = True
                elif (b - last_jump_beat) >= 0.50 - 1e-6:
                    kind = "PAIR"

            if not marathon_mode and kind == "TAP":
                if is_drop:
                    if active_sk == "BRACKET_RUN_D":
                        # Signature D23-D24 1-Foot Bracket Run: continuous L-bracket -> R-bracket (1 chan 2 nut!)
                        if selected_meter >= 23 and in_bar == 0 and (m % 4 == 0) and not state.active_holds:
                            kind = "QUAD"
                        elif in_bar == 0 and (m % 2 == 1) and not state.active_holds:
                            kind = "TRIPLE"
                        elif selected_meter >= 24:
                            if in_bar not in (7, 15):
                                kind = "PAIR"
                        elif in_bar in (0, 2, 4, 6, 8, 10, 12, 14):
                            kind = "PAIR"
                    elif active_sk == "BRACKET_D":
                        if selected_meter >= 23 and in_bar == 0 and (m % 4 == 0) and not state.active_holds:
                            kind = "QUAD"
                        elif selected_meter >= 23 and in_bar in (0, 8) and (m % 2 == 0) and not state.active_holds:
                            kind = "TRIPLE"
                        elif selected_meter == 22 and in_bar == 0 and (m % 4 == 0) and not state.active_holds:
                            kind = "TRIPLE"
                        elif selected_meter >= 24 and in_bar not in (3, 11):
                            kind = "PAIR"
                        elif selected_meter >= 23 and in_bar in (0, 2, 4, 6, 8, 10, 12, 14):
                            kind = "PAIR"
                        elif selected_meter >= 19 and in_bar in (0, 4, 8, 12):
                            kind = "PAIR"
                        elif tier_key == "MID" and in_bar in (0, 8):
                            kind = "PAIR"
                        elif tier_key == "LOW" and in_bar == 0 and (m % 2 == 0):
                            kind = "PAIR"
                    elif want_bracket_drill:
                        # 10-panel D23-D24 1-Foot Bracket Drill: EVERY step is a strictly disjoint 1-foot bracket!
                        # (Never alternates bracket-then-same-panel-single!)
                        kind = "PAIR"
                    elif active_sk == "DRILL_D":
                        # Pure crisp 2-panel single drill! (No brackets injected mid-drill so drill stays clean!)
                        pass
                    elif active_sk == "LONGNOTE_D" and not state.active_holds and ev_idx + 1 < len(events):
                        nxt_b_ln = float(events[ev_idx + 1]["beat"])
                        gap_ln = nxt_b_ln - b
                        min_ln_gap = 0.25 if selected_meter >= 22 else (0.50 if selected_meter >= 16 else 0.75)
                        if selected_meter >= 22 and in_bar in (0, 8):
                            kind = "HOLD"
                            end_b = b + (2.0 if in_bar == 0 else 1.5)
                        elif min_ln_gap <= gap_ln <= 2.0 and in_bar in (0, 2, 4, 6, 8, 10, 12, 14):
                            kind = "HOLD"
                            end_b = min(nxt_b_ln, b + 1.5)
                    elif selected_meter >= 23 and active_sk in ("TWIST_D", "RUN_D", "HALF"):
                        # D23-D24 Twist/Run phrases walk heavily on 1-foot brackets instead of single-note spam!
                        if in_bar == 0 and (m % 2 == 0) and not state.active_holds:
                            kind = "TRIPLE"
                        elif selected_meter >= 24 and in_bar in (0, 2, 4, 6, 8, 10, 12, 14):
                            kind = "PAIR"
                        elif selected_meter >= 24 and in_bar in (1, 5, 9, 13) and (m % 2 == 1):
                            kind = "PAIR"
                        elif in_bar in (0, 4, 8, 12):
                            kind = "PAIR"
                    elif selected_meter == 22 and active_sk in ("TWIST_D", "RUN_D", "HALF"):
                        # D22 / HD22: clean, authentic 22 density (light 1/2-bar bracket accents, never over-charted!)
                        if in_bar == 0 and (m % 4 == 0) and not state.active_holds:
                            kind = "PAIR"
                        elif (not is_hd) and in_bar == 8 and (m % 2 == 0):
                            kind = "PAIR"
                elif is_energetic_ramp and selected_meter >= 20:
                    if selected_meter >= 23 and in_bar == 0 and (m % 4 == 0) and not state.active_holds:
                        kind = "TRIPLE"
                    elif active_sk == "LONGNOTE_D" and not state.active_holds and in_bar in (0, 8):
                        kind = "HOLD"
                        end_b = b + 1.5
                    elif selected_meter >= 24 and in_bar in (0, 2, 4, 6, 8, 10, 12, 14):
                        kind = "PAIR"
                    elif selected_meter >= 23 and in_bar in (0, 4, 8, 12):
                        kind = "PAIR"
                    elif (not is_hd or selected_meter >= 22) and in_bar in (0, 8) and (selected_meter >= 22 or m % 2 == 0):
                        kind = "PAIR"
                elif selected_meter >= 23 and state.active_holds and in_bar in (2, 4, 6, 10, 12, 14):
                    kind = "PAIR"
                elif selected_meter == 22 and state.active_holds and in_bar in (4, 12):
                    kind = "PAIR"
                elif selected_meter >= 24 and role in ("WARMUP", "BREAKDOWN") and not state.active_holds and in_bar in (0, 4, 8, 12):
                    kind = "PAIR"

            # Determine desired horizontal target X for 10-panel Double zone choreography
            if is_hd:
                target_x = 2.6  # Center of 6 inner panels
                zone_mode = "BRIDGE"
            elif marathon_mode and mar_skill == "RUN":
                # Keep marathon stamina runs centered smoothly across inner 6-8 panels (no exhausting edge sprints)
                target_x = (2.6, 2.0, 2.6, 3.2)[(m // 4) % 4]
                zone_mode = "BRIDGE"
            elif is_drop and active_sk == "TWIST_D":
                # Phoenix [TWIST D]: weave across bridge + left/right centers to enable rich crossover twists
                target_x = (2.6, 1.8, 3.4, 2.6)[(m // 2) % 4]
                zone_mode = "TWIST_WEAVE"
            elif is_drop and active_sk == "RUN_D" and selected_meter >= 18:
                # Phoenix [RUN D] D18-D24 (Yog-Sothoth, HTTP, Conflict, Gargoyle, Canon D): broad sweeping runs!
                frac = ((m % 4) + (in_bar / 16.0)) / 4.0
                if p_idx % 2 == 0:
                    zone_mode = "SWEEP_LR"
                    target_x = 0.6 + 4.0 * frac
                else:
                    zone_mode = "SWEEP_RL"
                    target_x = 4.6 - 4.0 * frac
            else:
                zone_mode = zone_cycle[p_idx % len(zone_cycle)]
                if role in ("WARMUP", "BREAKDOWN", "REST", "COOLDOWN", "ENDING"):
                    zone_mode = "BRIDGE"
                    target_x = 2.6
                elif zone_mode == "LEFT_PAD":
                    target_x = 1.45 if selected_meter >= 14 else 1.85
                elif zone_mode == "RIGHT_PAD":
                    target_x = 3.75 if selected_meter >= 14 else 3.35
                elif zone_mode == "SWEEP_LR":
                    frac = ((m % 4) + (in_bar / 16.0)) / 4.0
                    target_x = 0.8 + 3.6 * frac
                elif zone_mode == "SWEEP_RL":
                    frac = ((m % 4) + (in_bar / 16.0)) / 4.0
                    target_x = 4.4 - 3.6 * frac
                else:
                    target_x = 2.6

            # Clamp hold end beat (preserving any promoted hold end_b!) so it never exceeds audio end
            if end_b is not None:
                if max_beat_q is not None:
                    end_b = min(float(end_b), max_beat_q)
                if end_b <= b + 0.25:
                    kind = "TAP"
                    end_b = None

            # --- 0. QUAD / 4-PANEL DOUBLE-BRACKET SLAM (BOSS D23-D24 / HD23-HD24 peak impacts!) ---
            row_exist_now = out_map.get(b)
            if kind == "QUAD":
                if selected_meter >= 22 and is_drop and not state.active_holds and cand_quads:
                    best_q = None
                    cur_cx = state.center_x(is_hd)
                    for q4 in cand_quads:
                        if row_exist_now is not None and any(row_exist_now[x] != "0" for x in q4):
                            continue
                        ok_q, nst_q, c_q = DoubleFootSolver.solve_quad_step(state, q4, cur_time, is_hd)
                        if not ok_q or nst_q is None:
                            continue
                        qx_avg = sum(_panel_xy(x, is_hd)[0] for x in q4) / 4.0
                        sc_q = c_q + 0.45 * abs(qx_avg - cur_cx)
                        if best_q is None or sc_q < best_q[0]:
                            best_q = (sc_q, q4, nst_q)
                    if best_q is not None:
                        _, q4, nst_q = best_q
                        for ln_q in q4:
                            _put_char(b, ln_q, "1")
                            panel_counts[ln_q] += 1
                            total_emitted_taps += 1
                        state = nst_q
                        quad_cnt += 1
                        last_jump_beat = b
                        last_chord_lanes = set(q4)
                        last_chord_beat = b
                        last_pair_was_open_jump = True
                        guided_motif = []
                        guided_pos = 0
                        guided_half_key = (-1, -1)
                        continue
                kind = "TRIPLE"

            # --- 1. TRIPLE / HAND SLAM (D18+/HD18+, prioritizing center-pad grouped triples on heavy impacts!) ---
            if kind == "TRIPLE":
                allow_triple_role = (
                    is_drop
                    or (is_energetic_ramp and selected_meter >= 22)
                    or (prefer_center_triple and selected_meter >= 20)
                )
                if selected_meter >= 18 and allow_triple_role and not state.active_holds and cand_triples:
                    best_tri = None
                    cur_cx = state.center_x(is_hd)
                    center_bias_w = 5.5 if (prefer_center_triple or role in ("WARMUP", "BREAKDOWN")) else 2.6
                    for tri in cand_triples:
                        if row_exist_now is not None and any(row_exist_now[x] != "0" for x in tri):
                            continue
                        ok_t, nst_t, c_t = DoubleFootSolver.solve_triple_step(state, tri, cur_time, is_hd)
                        if not ok_t or nst_t is None:
                            continue
                        tx_avg = sum(_panel_xy(x, is_hd)[0] for x in tri) / 3.0
                        # Strongly prefer tight center-pad grouped triples ("nhay chum 3 nut o giua pad")
                        sc_t = c_t + 0.35 * abs(tx_avg - cur_cx) + 0.90 * abs(tx_avg - 2.6)
                        if tri in core_bridge_triples:
                            sc_t -= center_bias_w
                        elif tri in center_triples:
                            sc_t -= 0.72 * center_bias_w
                        elif prefer_center_triple:
                            sc_t += 6.0  # avoid outer edge triples on heavy center booms
                        # Vary consecutive center triples smoothly so BOOM-BOOM-BOOM feels dynamic
                        if recent_triples:
                            if tri == recent_triples[-1]:
                                sc_t += 7.5
                            elif tri in recent_triples:
                                sc_t += 2.8
                        if best_tri is None or sc_t < best_tri[0]:
                            best_tri = (sc_t, tri, nst_t)
                    if best_tri is not None:
                        _, tri, nst_t = best_tri
                        for ln_t in tri:
                            _put_char(b, ln_t, "1")
                            panel_counts[ln_t] += 1
                            total_emitted_taps += 1
                        state = nst_t
                        triple_cnt += 1
                        recent_triples.append(tri)
                        last_jump_beat = b
                        last_chord_lanes = set(tri)
                        last_chord_beat = b
                        last_pair_was_open_jump = True
                        guided_motif = []
                        guided_pos = 0
                        guided_half_key = (-1, -1)
                        continue
                kind = "PAIR"  # Cleanly downgrade to 2-panel jump/bracket if < D18 or busy

            # --- 2. DOUBLE HOLD / 2-PANEL PAIR (JUMP, 1-FOOT BRACKET, BRACKET RUN, BRACKET DRILL) ---
            # Keep pure single-panel drills clean (never inject random source-chart jumps into a pure DRILL_D section!)
            if kind == "PAIR" and active_sk == "DRILL_D" and not want_bracket_drill and is_drop:
                kind = "TAP"

            if kind in ("DOUBLE_HOLD", "PAIR"):
                is_dh = (kind == "DOUBLE_HOLD" and end_b is not None)
                allow_brk_here = (
                    (not is_dh)
                    and selected_meter >= 15
                    and (
                        selected_meter >= 22
                        or is_drop
                        or is_energetic_ramp
                        or has_brk
                        or mar_skill == "BRACKET"
                        or active_sk in ("BRACKET_D", "BRACKET_RUN_D")
                    )
                )
                # Level-scaled Jump/Bracket spacing: allow continuous 1/16 & 1/8 1-foot Bracket Runs at D23-D24!
                if want_bracket_run or want_bracket_drill or selected_meter >= 24:
                    min_pair_gap = 0.25
                elif active_sk == "BRACKET_D" and is_drop:
                    min_pair_gap = 0.25 if selected_meter >= 23 else (0.75 if selected_meter >= 20 else 1.00)
                elif selected_meter >= 23:
                    min_pair_gap = 0.50
                else:
                    min_pair_gap = 0.75 if allow_brk_here else 1.5

                if (not is_dh) and (b - last_jump_beat) < min_pair_gap - 1e-6 and not (mar_skill == "BRACKET"):
                    kind = "TAP"
                else:
                    best_pair = None
                    cur_cx = state.center_x(is_hd)
                    prefer_1foot_pool = (
                        (not is_dh)
                        and bool(bracket_pairs)
                        and (selected_meter >= 22 or want_bracket_run or want_bracket_drill or has_brk)
                    )
                    pair_pool = bracket_pairs if prefer_1foot_pool else cand_pairs
                    for pa, pb, p_prob in pair_pool:
                        if row_exist_now is not None and (row_exist_now[pa] != "0" or row_exist_now[pb] != "0"):
                            continue
                        # HARD BAN identical back-to-back pair jacks (e.g. [2,3]->[2,3] or [1,4]->[1,4])
                        if (not is_dh) and (b - last_chord_beat) < 0.75 - 1e-6 and last_chord_lanes == {pa, pb}:
                            continue
                        # HARD BAN overlapping panels on fast consecutive 1-foot brackets so L->R->L->R is strictly disjoint!
                        if (not is_dh) and (b - last_chord_beat) <= 0.50 + 1e-6 and (pa in last_chord_lanes or pb in last_chord_lanes):
                            continue
                        ok_p, nst_p, c_p, mode_p = DoubleFootSolver.solve_pair_step(
                            state, (pa, pb), cur_time, selected_meter, is_hd,
                            allow_bracket=allow_brk_here, is_hold_pair=is_dh,
                        )
                        if not ok_p or nst_p is None:
                            continue
                        # At D22-D24 / Bracket Runs, strongly prefer flowing 1-foot brackets over 2-foot jumps!
                        if prefer_1foot_pool and not mode_p.startswith("BRK_"):
                            c_p += 9.0
                        sc_p = c_p - 1.4 * math.log(max(p_prob, 1e-4))
                        px_mid = 0.5 * (_panel_xy(pa, is_hd)[0] + _panel_xy(pb, is_hd)[0])
                        sc_p += 0.30 * abs(px_mid - cur_cx) + 0.25 * abs(px_mid - target_x)
                        if want_bracket_drill and brk_drill_pair_a is not None and (pa, pb) == brk_drill_pair_a and (pa, pb) != last_brk_pair:
                            sc_p -= 6.5
                        elif (pa, pb) in recent_pairs:
                            sc_p += (1.8 if want_bracket_drill else 5.5)
                        if allow_brk_here and mode_p.startswith("BRK_"):
                            sc_p -= (4.8 if (prefer_1foot_pool or mar_skill == "BRACKET") else 1.8)
                        if best_pair is None or sc_p < best_pair[0]:
                            best_pair = (sc_p, (pa, pb), nst_p, mode_p)
                    if best_pair is not None:
                        _, (pa, pb), nst_p, mode_p = best_pair
                        ch_p = "2" if is_dh else "1"
                        _put_char(b, pa, ch_p)
                        _put_char(b, pb, ch_p)
                        panel_counts[pa] += 1
                        panel_counts[pb] += 1
                        total_emitted_taps += 2
                        if is_dh and end_b is not None:
                            pending_hold_tails[pa] = float(end_b)
                            pending_hold_tails[pb] = float(end_b)
                            pending_hold_heads[pa] = float(b)
                            pending_hold_heads[pb] = float(b)
                            hold_cnt += 2
                        elif mode_p.startswith("BRK_"):
                            brk_cnt += 1
                            if want_bracket_drill:
                                if brk_drill_rem <= 0:
                                    brk_drill_pair_a = last_brk_pair
                                    brk_drill_pair_b = (pa, pb)
                                    brk_drill_rem = 6
                                else:
                                    brk_drill_pair_a = last_brk_pair
                                    brk_drill_rem -= 1
                            else:
                                brk_drill_rem = 0
                                brk_drill_pair_a = None
                            last_brk_pair = (pa, pb)
                        else:
                            jump_cnt += 1
                            last_brk_pair = None
                        state = nst_p
                        recent_pairs.append((pa, pb))
                        last_jump_beat = b
                        last_chord_lanes = {pa, pb}
                        last_chord_beat = b
                        last_pair_was_open_jump = (mode_p == "JUMP")
                        guided_motif = []
                        guided_pos = 0
                        guided_half_key = (-1, -1)
                        continue
                    kind = "TAP"

            # --- 3. SINGLE TAP OR SINGLE HOLD HEAD ---
            is_hold = (kind == "HOLD" and end_b is not None)
            allow_tw_here = (
                (not marathon_mode or mar_skill != "RUN")
                and selected_meter >= 12
                and (not is_hold)
            )
            marathon_fwd_here = bool(marathon_mode and mar_skill == "RUN")
            prev1 = recent_lanes[-1] if len(recent_lanes) >= 1 else None
            prev2 = recent_lanes[-2] if len(recent_lanes) >= 2 else None
            dt_prev = cur_time - state.last_time_sec if state.last_time_sec > -5.0 else 1.0

            # Precompute recent 3-gram & 4-gram counts (PDF p.14-15 anti-repetition)
            rlist = list(recent_lanes)
            r3_cnt: Dict[Tuple[int, int, int], int] = {}
            r4_cnt: Dict[Tuple[int, int, int, int], int] = {}
            for idx_r in range(max(0, len(rlist) - 18), max(0, len(rlist) - 2)):
                k3 = (rlist[idx_r], rlist[idx_r + 1], rlist[idx_r + 2])
                r3_cnt[k3] = r3_cnt.get(k3, 0) + 1
            for idx_r in range(max(0, len(rlist) - 20), max(0, len(rlist) - 3)):
                k4 = (rlist[idx_r], rlist[idx_r + 1], rlist[idx_r + 2], rlist[idx_r + 3])
                r4_cnt[k4] = r4_cnt.get(k4, 0) + 1

            drill_active_here = (
                (not is_hold)
                and (active_sk == "DRILL_D" or mar_skill == "DRILL")
                and (not want_bracket_drill)
                and dt_prev <= (0.36 if active_sk == "DRILL_D" else 0.28)
            )
            drill_cap_here = 6 if tier_key == "LOW" else (8 if tier_key == "MID" else (12 if tier_key == "HIGH" else 16))

            # Optional guided Phoenix 8-note motif for Drop streams (TWIST_D / RUN_D / HALF)
            guided_lane: Optional[int] = None
            motif_pool_key = "HALF" if is_hd else (active_sk if active_sk in ("TWIST_D", "RUN_D") else None)
            if (
                not is_hold
                and not marathon_fwd_here
                and not drill_active_here
                and is_drop
                and selected_meter >= 16
                and motif_pool_key is not None
                and skill_motifs.get(motif_pool_key)
                and dt_prev <= 0.24
            ):
                half_k = (m, 0 if in_bar < 8 else 1)
                if half_k != guided_half_key or guided_pos >= len(guided_motif):
                    pool_m = skill_motifs[motif_pool_key]
                    picked_m = None
                    cur_cx = state.center_x(is_hd)
                    for off_m in range(len(pool_m)):
                        cand_m = pool_m[(motif_cursor + off_m) % len(pool_m)]
                        if cand_m in recent_motifs:
                            continue
                        if prev1 is not None and cand_m[0] == prev1:
                            continue
                        # Ensure smooth horizontal entry from current stance
                        if abs(_panel_xy(cand_m[0], is_hd)[0] - cur_cx) > 2.2:
                            continue
                        picked_m = cand_m
                        motif_cursor = (motif_cursor + off_m + 1) % len(pool_m)
                        break
                    if picked_m is not None:
                        guided_motif = list(picked_m)
                        guided_pos = 0
                        guided_half_key = half_k
                        recent_motifs.append(picked_m)
                    else:
                        guided_motif = []
                        guided_pos = 0
                        guided_half_key = half_k
                if guided_pos < len(guided_motif):
                    guided_lane = guided_motif[guided_pos]
                    guided_pos += 1
            else:
                guided_motif = []
                guided_pos = 0
                guided_half_key = (-1, -1)

            tap_cands: List[Tuple[float, int, DoubleFootState]] = []
            best_tap = None
            row_already = out_map.get(b)
            for lane in range(n_lanes):
                # Never overwrite a hold tail ('3') or existing note on the exact same beat & lane
                if row_already is not None and row_already[lane] != "0":
                    continue
                # Prevent immediate re-trigger on a lane whose hold just ended (kills 2-4-2-4 rapid mini-hold loops)
                if is_hold and (b - last_hold_end_by_lane.get(lane, -99.0)) <= 1.0 + 1e-6:
                    continue
                # Avoid accidental 1/16 jacks AND pseudo-jack taps on top of an immediately preceding chord/bracket
                # (kills `[2,3] -> [2] -> [2,3] -> [3]` garbage!)
                if prev1 is not None and lane == prev1 and dt_prev < 0.28:
                    continue
                if (b - last_chord_beat) <= 0.30 + 1e-6 and lane in last_chord_lanes:
                    continue

                ok_s, nst_s, cost_s, foot_used = DoubleFootSolver.solve_single_step(
                    state=state,
                    lane=lane,
                    cur_time=cur_time,
                    target_meter=selected_meter,
                    is_halfdouble=is_hd,
                    is_hold_head=is_hold,
                    allow_twist=allow_tw_here,
                    marathon_forward=marathon_fwd_here,
                )
                if not ok_s or nst_s is None:
                    continue

                sc = cost_s

                # A. Real Andamiro transition & trigram log-prior blended with active Phoenix skill profile
                if prev1 is not None:
                    base_tp = float(trans_db.get(str(prev1), {}).get(str(lane), 0.008))
                    sk_tp = float(sk_trans.get(str(prev1), {}).get(str(lane), base_tp)) if sk_trans else base_tp
                    t_prob = (0.65 * sk_tp + 0.35 * base_tp) if (is_drop or is_hd) else base_tp
                    sc -= 1.40 * math.log(max(t_prob, 0.004))
                    if prev2 is not None:
                        tri_k = f"{prev2}-{prev1}-{lane}"
                        base_tri = float(trigram_db.get(tri_k, 0.0))
                        sk_tri = float(sk_trigrams.get(tri_k, 0.0)) if sk_trigrams else 0.0
                        tri_p = (0.70 * sk_tri + 0.30 * base_tri) if (is_drop or is_hd) else base_tri
                        if tri_p > 0.0:
                            sc -= 1.85 * min(2.0, math.log1p(tri_p * 650.0))

                if guided_lane is not None and lane == guided_lane:
                    sc -= 4.20

                # B. Target horizontal zone guidance (smooth P1 <-> Bridge <-> P2 travel in Double)
                lx_c, _ = _panel_xy(lane, is_hd)
                sc += (0.55 if not is_hd else 0.15) * abs(lx_c - target_x)

                # Balance panel usage toward official Double / Half-Double distribution
                if total_emitted_taps >= 24 and lane in target_panel_dist:
                    cur_share = panel_counts[lane] / float(total_emitted_taps)
                    tgt_share = target_panel_dist[lane]
                    if cur_share > tgt_share + 0.055:
                        sc += 6.5 * (cur_share - tgt_share)
                    elif cur_share < tgt_share - 0.035 and abs(lx_c - target_x) <= 1.8:
                        sc -= 2.2 * (tgt_share - cur_share)

                # C. Post-Jump anti-ambiguity (PDF p.13): snap cleanly into forward stance after open jumps
                if last_pair_was_open_jump:
                    if abs(nst_s.hip_yaw_deg) <= 35.0:
                        sc -= 2.4
                    else:
                        sc += 3.5

                # D. Pitch Relevance (PDF p.11-12): upper vs lower row bias subordinate to flow (boosted in Music Follow)
                if not is_hold:
                    pitch_w = 1.60 if music_follow else 0.75
                    if pitch_hint > 0 and lane in upper_set:
                        sc -= pitch_w
                    elif pitch_hint < 0 and lane in lower_set:
                        sc -= pitch_w

                # E. Level-scaled Phoenix Skill & Marathon flavor shaping
                if marathon_fwd_here:
                    if abs(nst_s.hip_yaw_deg) <= 32.0:
                        sc -= 2.2
                    # Avoid 3+ panel monotonic linear stairs during marathon forward runs
                    if prev2 is not None and prev1 is not None:
                        if (prev2 < prev1 < lane) or (prev2 > prev1 > lane):
                            sc += 12.0
                elif drill_active_here and prev1 is not None and lane != prev1:
                    if prev2 is not None and lane == prev2:
                        recent_pair_cnt = sum(1 for x in rlist[-(drill_cap_here + 2):] if x in (lane, prev1))
                        if recent_pair_cnt < drill_cap_here:
                            sc -= (7.5 if tier_key in ("HIGH", "BOSS") else 5.8)
                            # Extra reward for crisp horizontal side-by-side drills (e.g. [2]<->[3], [1]<->[4], [4]<->[5], [3]<->[6])
                            _, y_p1 = _panel_xy(prev1, is_hd)
                            _, y_ln = _panel_xy(lane, is_hd)
                            if abs(y_p1 - y_ln) <= 0.15:
                                sc -= 1.8
                        else:
                            sc += 5.5
                    else:
                        # Starting a new drill pair: prefer clean horizontal side-by-side seam pairs
                        _, y_p1 = _panel_xy(prev1, is_hd)
                        _, y_ln = _panel_xy(lane, is_hd)
                        if abs(y_p1 - y_ln) <= 0.15:
                            sc -= 2.4
                elif is_drop and active_sk == "TWIST_D" and not is_hold:
                    # Level-scaled [TWIST D] LV.1 (D16) -> LV.10 (D24) hip crossover intensity
                    tw_lo = 35.0 if tier_key == "LOW" else (48.0 if tier_key == "MID" else (58.0 if tier_key == "HIGH" else 65.0))
                    tw_hi = 95.0 if tier_key == "LOW" else (125.0 if tier_key == "MID" else (138.0 if tier_key == "HIGH" else 145.0))
                    tw_bonus = 1.8 if tier_key == "LOW" else (2.8 if tier_key == "MID" else (3.6 if tier_key == "HIGH" else 4.2))
                    if tw_lo <= abs(nst_s.hip_yaw_deg) <= tw_hi:
                        sc -= tw_bonus
                    elif abs(nst_s.hip_yaw_deg) < 20.0 and tier_key in ("HIGH", "BOSS"):
                        sc += 1.4
                elif (is_drop and active_sk == "RUN_D") or mar_skill == "SWEEP" or zone_mode in ("SWEEP_LR", "SWEEP_RL"):
                    if prev1 is not None:
                        sweep_w = 1.9 if tier_key in ("HIGH", "BOSS") else 1.3
                        if zone_mode == "SWEEP_LR" and lane > prev1:
                            sc -= sweep_w
                        elif zone_mode == "SWEEP_RL" and lane < prev1:
                            sc -= sweep_w
                    if abs(nst_s.hip_yaw_deg) <= 65.0:
                        sc -= 1.0

                # F. Anti-repetition & anti-2-panel-oscillation (applies to BOTH taps AND holds! PDF p.14-15)
                if not drill_active_here:
                    if prev2 is not None and prev1 is not None:
                        c3 = r3_cnt.get((prev2, prev1, lane), 0)
                        if c3 >= 1:
                            sc += (4.5 if is_hold else 3.2) * min(c3, 3)
                    if len(rlist) >= 3:
                        c4 = r4_cnt.get((rlist[-3], rlist[-2], rlist[-1], lane), 0)
                        if c4 >= 1:
                            sc += (7.5 if is_hold else 5.5) * min(c4, 3)
                    if len(rlist) >= 3 and rlist[-3] == rlist[-1] and rlist[-3] != rlist[-2] and lane == rlist[-2]:
                        sc += (14.0 if is_hold else 7.5)
                    if len(rlist) >= 4 and len(set(rlist[-4:] + [lane])) <= 2:
                        sc += (24.0 if is_hold else 14.0)

                # G. Walk across varied panels on Hold-Walk chains & prefer Red-Hold (upper) over Blue-Hold (lower)
                if is_hold:
                    if lane in upper_set:
                        sc -= 1.35
                    elif lane in lower_set:
                        sc += 1.35
                    if recent_hold_lanes:
                        if lane == recent_hold_lanes[-1]:
                            sc += 24.0
                        elif len(recent_hold_lanes) >= 2 and lane == recent_hold_lanes[-2]:
                            sc += 18.0
                        elif lane in recent_hold_lanes:
                            sc += 7.5
                    # Prefer stepping to a fresh lane rather than zero-travel standing in place
                    if lane in (state.left_lane, state.right_lane):
                        sc += 8.5

                tap_cands.append((sc, lane, nst_s))
                if best_tap is None or sc < best_tap[0]:
                    best_tap = (sc, lane, nst_s)

            # Pillar 3: Receding-horizon Beam Search lookahead (3 steps) for Double / Half-Double tap runs
            if (
                not is_hold
                and not state.active_holds
                and len(tap_cands) >= 2
                and (ev_idx + 2) < len(events)
            ):
                fut_specs: List[Tuple[float, float, int]] = []
                prev_bf = b
                for lk_j in range(ev_idx + 1, min(len(events), ev_idx + 4)):
                    fev_d = events[lk_j]
                    if str(fev_d.get("kind", "TAP")) != "TAP":
                        break
                    fb_d = float(fev_d["beat"])
                    if (fb_d - prev_bf) > 1.05 or (fb_d - prev_bf) <= 0.0:
                        break
                    fut_specs.append((timing_map.beat_to_time(fb_d), target_x, int(fev_d.get("pitch", 0))))
                    prev_bf = fb_d
                if len(fut_specs) >= 2:
                    beam_pick = DoubleBeamPhrasePlanner.choose_best_lane_with_lookahead(
                        top_candidates=tap_cands,
                        future_tap_specs=fut_specs,
                        solver_cls=DoubleFootSolver,
                        panel_xy_fn=_panel_xy,
                        upper_set=upper_set,
                        lower_set=lower_set,
                        selected_meter=selected_meter,
                        is_halfdouble=is_hd,
                        allow_twist=allow_tw_here,
                        marathon_forward=marathon_fwd_here,
                        music_follow=music_follow,
                        n_lanes=n_lanes,
                        beam_width=6,
                    )
                    if beam_pick is not None:
                        best_tap = beam_pick

            # Safe fallback if strict rules filtered everything: relax hold-head or chord-overlap ban and retry
            if best_tap is None:
                is_hold = False
                end_b = None
                for lane in range(n_lanes):
                    if row_already is not None and row_already[lane] != "0":
                        continue
                    ok_s, nst_s, cost_s, _ = DoubleFootSolver.solve_single_step(
                        state, lane, cur_time, selected_meter, is_hd,
                        is_hold_head=False, allow_twist=True, marathon_forward=False,
                    )
                    if ok_s and nst_s is not None:
                        if best_tap is None or cost_s < best_tap[0]:
                            best_tap = (cost_s, lane, nst_s)

            if best_tap is not None:
                _, chosen_lane, nst_s = best_tap
                _put_char(b, chosen_lane, "2" if is_hold else "1")
                panel_counts[chosen_lane] += 1
                total_emitted_taps += 1
                if is_hold and end_b is not None:
                    pending_hold_tails[chosen_lane] = float(end_b)
                    pending_hold_heads[chosen_lane] = float(b)
                    recent_hold_lanes.append(chosen_lane)
                    hold_cnt += 1
                state = nst_s
                recent_lanes.append(chosen_lane)
                last_pair_was_open_jump = False

        # Close any remaining open holds cleanly inside audio bounds
        if pending_hold_tails:
            last_b = max(out_map.keys()) if out_map else 4.0
            for ln, eb in list(pending_hold_tails.items()):
                close_b = eb
                if max_beat_q is not None:
                    close_b = min(close_b, max_beat_q)
                if close_b <= last_b - 0.01:
                    close_b = last_b
                if max_beat_q is not None and close_b > max_beat_q:
                    # Convert tail-clipped head into a clean tap
                    for b_find in sorted(out_map.keys(), reverse=True):
                        if out_map[b_find][ln] == "2":
                            out_map[b_find][ln] = "1"
                            break
                else:
                    _put_char(close_b, ln, "3")
                state.active_holds.pop(ln, None)
            pending_hold_tails.clear()

        event_map_str = {b: "".join(arr) for b, arr in sorted(out_map.items())}
        stats = {
            "playable_notes": total_emitted_taps,
            "holds": hold_cnt,
            "jumps": jump_cnt,
            "brackets": brk_cnt,
            "triples": triple_cnt,
            "quads": quad_cnt,
            "panel_counts": list(panel_counts),
        }
        if log_fn:
            mode_lbl = "HALF-DOUBLE 6-PANEL" if is_hd else "DOUBLE 10-PANEL"
            log_fn(
                f"[{mode_lbl}] Choreographed {total_emitted_taps} notes | "
                f"Hold={hold_cnt} | Jump={jump_cnt} | Bracket={brk_cnt} | Triple={triple_cnt} | Quad={quad_cnt}"
            )
        return event_map_str, stats

    @classmethod
    def validate_chart(
        cls,
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        target_meter: int,
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Biomechanical & structural validator for 10-panel Double or 6-panel Half-Double."""
        is_hd = cls.IS_HALFDOUBLE
        n_lanes = cls.NUM_LANES
        errors: List[str] = []
        active_holds: Dict[int, float] = {}
        max_stride = 0.0
        max_yaw = 0.0
        playable_notes = 0
        double_steps = 0
        wide_splits = 0
        twists = 0

        state = DoubleFootState(left_lane=2 if is_hd else 4, right_lane=3 if is_hd else 5)

        for b in sorted(event_map.keys()):
            row = str(event_map[b])
            if len(row) != n_lanes:
                errors.append(f"Beat {b:.2f}: Row width {len(row)} != expected {n_lanes}.")
                continue
            t_sec = timing_map.beat_to_time(b)
            taps_now: List[int] = []
            for ln, ch in enumerate(row):
                if ch == "2":
                    if ln in active_holds:
                        errors.append(f"Beat {b:.2f}: Overlapping hold head on lane {ln}.")
                    active_holds[ln] = b
                    taps_now.append(ln)
                    playable_notes += 1
                elif ch == "3":
                    if ln not in active_holds:
                        errors.append(f"Beat {b:.2f}: Orphan hold tail on lane {ln}.")
                    else:
                        if b <= active_holds[ln]:
                            errors.append(f"Beat {b:.2f}: Hold tail before head on lane {ln}.")
                        del active_holds[ln]
                        state.active_holds.pop(ln, None)
                elif ch == "1":
                    taps_now.append(ln)
                    playable_notes += 1

            # Check simultaneous span (taps + active holds)
            sim = sorted(set(taps_now) | set(active_holds.keys()))
            if len(sim) >= 2:
                span = max(
                    _panel_dist(sim[i], sim[j], is_hd)
                    for i in range(len(sim)) for j in range(i + 1, len(sim))
                )
                max_stride = max(max_stride, span)
                if span > DoubleFootSolver.MAX_JUMP_STRIDE + 0.05:
                    wide_splits += 1
                    errors.append(f"Beat {b:.2f}: Impossible split span={span:.2f} on lanes {sim}.")

            # Simulate foot assignment
            if len(taps_now) == 1:
                ok_s, nst_s, _, _ = DoubleFootSolver.solve_single_step(
                    state, taps_now[0], t_sec, target_meter, is_hd,
                    is_hold_head=(row[taps_now[0]] == "2"), allow_twist=True, marathon_forward=False,
                )
                if ok_s and nst_s is not None:
                    state = nst_s
                    max_yaw = max(max_yaw, abs(state.hip_yaw_deg))
                    if abs(state.hip_yaw_deg) >= 50.0:
                        twists += 1
                else:
                    double_steps += 1
            elif len(taps_now) == 2:
                ok_p, nst_p, _, _ = DoubleFootSolver.solve_pair_step(
                    state, (taps_now[0], taps_now[1]), t_sec, target_meter, is_hd,
                    allow_bracket=(target_meter >= 15),
                    is_hold_pair=all(row[x] == "2" for x in taps_now),
                )
                if ok_p and nst_p is not None:
                    state = nst_p
                    max_yaw = max(max_yaw, abs(state.hip_yaw_deg))
            elif len(taps_now) == 3:
                ok_t, nst_t, _ = DoubleFootSolver.solve_triple_step(
                    state, (taps_now[0], taps_now[1], taps_now[2]), t_sec, is_hd
                )
                if ok_t and nst_t is not None:
                    state = nst_t
                    max_yaw = max(max_yaw, abs(state.hip_yaw_deg))
            elif len(taps_now) == 4:
                ok_q, nst_q, _ = DoubleFootSolver.solve_quad_step(
                    state, (taps_now[0], taps_now[1], taps_now[2], taps_now[3]), t_sec, is_hd
                )
                if ok_q and nst_q is not None:
                    state = nst_q
                    max_yaw = max(max_yaw, abs(state.hip_yaw_deg))

        for ln, hb in active_holds.items():
            errors.append(f"Lane {ln}: Unclosed hold started at beat {hb:.2f}.")
        if playable_notes == 0:
            errors.append("Generated chart has 0 playable notes.")

        smoothness = max(0.0, 100.0 - double_steps * 2.5 - wide_splits * 10.0)
        stats = {
            "playable_notes": playable_notes,
            "double_steps": double_steps,
            "wide_splits": wide_splits,
            "twists": twists,
            "max_stride": round(max_stride, 2),
            "max_yaw_deg": round(max_yaw, 1),
            "smoothness": round(smoothness, 1),
        }
        return (len(errors) == 0 and wide_splits == 0), errors, stats


class DoubleChartBuilder(_BaseMultiPanelBuilder):
    """10-panel Pump-Double (`pump-double`, D10-D24) generator and validator."""
    IS_HALFDOUBLE = False
    NUM_LANES = 10


class HalfDoubleChartBuilder(_BaseMultiPanelBuilder):
    """6-panel Pump-HalfDouble (`pump-halfdouble`, HD8-HD24) generator and validator."""
    IS_HALFDOUBLE = True
    NUM_LANES = 6
