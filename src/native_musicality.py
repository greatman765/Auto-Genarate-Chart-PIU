"""
Native Musicality Engine for Pump It Up (Single, Half-Double, Double).

Implements four core human-stepmaker capabilities:
  1. Per-Phrase Instrument Locking (`NativeAudioListener.analyze_phrase_instruments`)
  2. Automatic 1/12 Triplet Measure Detection (`NativeAudioListener.detect_triplet_measures`)
  3. Receding-Horizon Beam Search Phrase Planners (`SingleBeamPhrasePlanner`, `DoubleBeamPhrasePlanner`)
  4. Thematic Phrase Evolution (`ThematicPhraseEvolution`)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from src.foot_solver import FootSolver, PANEL_COORDINATES
from src.foot_state import BodyOrientation, FootState
from src.timing import PiecewiseTimingMap


_WALL_TRAP_TRIGRAMS: Set[Tuple[int, int, int]] = {
    (3, 0, 1), (4, 0, 1), (3, 1, 0), (4, 1, 0),
    (0, 3, 4), (1, 3, 4), (0, 4, 3), (1, 4, 3),
}

_WHIP_TRIGRAMS: Set[Tuple[int, int, int]] = {
    (1, 4, 3), (3, 0, 1),
    (0, 3, 1), (4, 1, 3),
    (1, 4, 0), (3, 0, 4),
}

_SINGLE_LANE_Y: Dict[int, float] = {0: 0.0, 4: 0.0, 2: 0.5, 1: 1.0, 3: 1.0}


def _single_hip_yaw_deg(l_lanes: Set[int], r_lanes: Set[int], fallback: float = 0.0) -> float:
    if not l_lanes or not r_lanes:
        return fallback
    lx = sum(PANEL_COORDINATES[ln][0] for ln in l_lanes) / len(l_lanes)
    ly = sum(PANEL_COORDINATES[ln][1] for ln in l_lanes) / len(l_lanes)
    rx = sum(PANEL_COORDINATES[ln][0] for ln in r_lanes) / len(r_lanes)
    ry = sum(PANEL_COORDINATES[ln][1] for ln in r_lanes) / len(r_lanes)
    vx, vy = rx - lx, ry - ly
    if math.hypot(vx, vy) < 0.08:
        return fallback
    return math.degrees(math.atan2(-vy, vx))


class NativeAudioListener:
    """Locks each 4-bar phrase to a coherent dominant instrument and detects true 1/12 triplet bars."""

    @staticmethod
    def analyze_phrase_instruments(
        total_measures: int,
        measure_roles: List[str],
        measure_drives: List[float],
        measure_rms: List[float],
        ddc_tick_grid: Optional[np.ndarray] = None,
        stem_grid: Optional[np.ndarray] = None,
        measure_musical_ctx: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, str]:
        """
        Assign each 4-bar phrase index `p = m // 4` a dominant focus layer:
        `VOCAL`, `MELODY`, `DRUMS`, or `FULL_DROP`.
        """
        n_phrases = max(1, (total_measures + 3) // 4)
        phrase_focus: Dict[int, str] = {}

        for p_idx in range(n_phrases):
            m0 = p_idx * 4
            m1 = min(total_measures, m0 + 4)
            if m0 >= m1:
                continue

            roles_p = [measure_roles[m] for m in range(m0, m1) if m < len(measure_roles)]
            climax_ratio = sum(1 for r in roles_p if r in ("CLIMAX", "PRE_DROP")) / max(1, len(roles_p))
            avg_drive = float(np.mean([measure_drives[m] for m in range(m0, m1) if m < len(measure_drives)])) if measure_drives else 0.5
            avg_rms = float(np.mean([measure_rms[m] for m in range(m0, m1) if m < len(measure_rms)])) if measure_rms else 0.5

            if climax_ratio >= 0.50 and avg_drive >= 0.62:
                phrase_focus[p_idx] = "FULL_DROP"
                continue

            t0, t1 = m0 * 16, m1 * 16
            if stem_grid is not None and len(stem_grid) > t0:
                seg = stem_grid[t0:min(len(stem_grid), t1)]
                if len(seg) > 0 and seg.shape[1] >= 4:
                    drums_e = float(np.mean(seg[:, 0]))
                    bass_e = float(np.mean(seg[:, 1]))
                    vocal_e = float(np.mean(seg[:, 2]))
                    other_e = float(np.mean(seg[:, 3]))
                    if vocal_e >= 0.34 and vocal_e >= max(drums_e * 0.85, other_e * 0.90):
                        phrase_focus[p_idx] = "VOCAL"
                    elif other_e >= 0.32 and other_e >= max(drums_e * 0.88, vocal_e):
                        phrase_focus[p_idx] = "MELODY"
                    elif (drums_e + 0.5 * bass_e) >= 0.45:
                        phrase_focus[p_idx] = "DRUMS"
                    else:
                        phrase_focus[p_idx] = "MELODY" if other_e >= vocal_e else "VOCAL"
                    continue

            # Fast mode fallback using HPSS musical context & 6-channel DDC tick grid
            voc_bars = 0
            harm_ratios: List[float] = []
            if measure_musical_ctx:
                for m in range(m0, m1):
                    if m < len(measure_musical_ctx):
                        ctx = measure_musical_ctx[m]
                        if ctx.get("is_vocal_sustained"):
                            voc_bars += 1
                        harm_ratios.append(float(ctx.get("harmonic_ratio", 0.5)))
            avg_harm = float(np.mean(harm_ratios)) if harm_ratios else 0.5

            bass_e = high_e = sust_e = onset_e = 0.5
            if ddc_tick_grid is not None and len(ddc_tick_grid) > t0:
                seg_g = ddc_tick_grid[t0:min(len(ddc_tick_grid), t1)]
                if len(seg_g) > 0 and seg_g.shape[1] >= 4:
                    onset_e = float(np.mean(seg_g[:, 0]))
                    bass_e = float(np.mean(seg_g[:, 1]))
                    high_e = float(np.mean(seg_g[:, 2]))
                    sust_e = float(np.mean(seg_g[:, 3]))

            if voc_bars >= 2 or (avg_harm >= 0.62 and sust_e >= 0.30 and avg_drive < 0.62):
                phrase_focus[p_idx] = "VOCAL"
            elif high_e >= bass_e + 0.08 and avg_harm >= 0.52:
                phrase_focus[p_idx] = "MELODY"
            elif avg_drive >= 0.54 or (bass_e >= high_e and onset_e >= 0.30):
                phrase_focus[p_idx] = "DRUMS"
            elif avg_rms >= 0.40:
                phrase_focus[p_idx] = "MELODY"
            else:
                phrase_focus[p_idx] = "VOCAL"

        return phrase_focus

    @staticmethod
    def compute_instrument_tick_bias(
        focus: str,
        tk: int,
        ddc_tick_grid: Optional[np.ndarray],
        stem_grid: Optional[np.ndarray],
    ) -> float:
        """
        Return an onset-selection score adjustment locking tick choice to the phrase's
        dominant instrument layer (suppresses stray background ticks, boosts primary layer).
        """
        if focus == "FULL_DROP":
            return 0.0

        if stem_grid is not None and tk < len(stem_grid) and stem_grid.shape[1] >= 4:
            dr = float(stem_grid[tk, 0])
            ba = float(stem_grid[tk, 1])
            vo = float(stem_grid[tk, 2])
            ot = float(stem_grid[tk, 3])
            if focus == "VOCAL":
                if vo >= 0.42:
                    return 0.16 * min(1.0, vo)
                if vo < 0.14 and dr < 0.65:
                    return -0.14
            elif focus == "MELODY":
                if ot >= 0.40:
                    return 0.15 * min(1.0, ot)
                if ot < 0.14 and dr < 0.65:
                    return -0.12
            elif focus == "DRUMS":
                perc = max(dr, 0.85 * ba)
                if perc >= 0.48:
                    return 0.14 * min(1.0, perc)
                if perc < 0.16:
                    return -0.10
            return 0.0

        if ddc_tick_grid is not None and tk < len(ddc_tick_grid) and ddc_tick_grid.shape[1] >= 4:
            on_v = float(ddc_tick_grid[tk, 0])
            ba_v = float(ddc_tick_grid[tk, 1])
            hi_v = float(ddc_tick_grid[tk, 2])
            su_v = float(ddc_tick_grid[tk, 3])
            if focus == "VOCAL":
                if (hi_v >= 0.44 or su_v >= 0.42) and on_v >= 0.25:
                    return 0.11
                if hi_v < 0.18 and su_v < 0.18 and ba_v < 0.55:
                    return -0.10
            elif focus == "MELODY":
                if hi_v >= 0.45 and on_v >= 0.28:
                    return 0.12
                if hi_v < 0.16 and on_v < 0.40:
                    return -0.09
            elif focus == "DRUMS":
                if (ba_v >= 0.48 or on_v >= 0.52):
                    return 0.11
                if ba_v < 0.18 and on_v < 0.26:
                    return -0.08
        return 0.0

    @staticmethod
    def detect_triplet_measures(
        probs_100hz: np.ndarray,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        intro_skip_beats: float,
        last_active_measure: int,
        measure_roles: List[str],
        selected_meter: int,
        marathon_mode: bool = False,
        busy_bars: Optional[Set[int]] = None,
    ) -> Set[int]:
        """
        Detect genuine 1/12 triplet measures by comparing 100 Hz onset energy on off-beat
        triplet positions (b + 1/3, b + 2/3) vs off-beat 1/16 positions (b + 1/4, 2/4, 3/4).
        Strict ratio threshold ensures straight 4/4 tracks never trigger false triplets.
        """
        triplet_bars: Set[int] = set()
        if marathon_mode or selected_meter < 12 or probs_100hz is None or len(probs_100hz) < 100:
            return triplet_bars

        n_frames = len(probs_100hz)
        intro_m = max(1, int(intro_skip_beats // 4.0))
        end_m = min(total_measures - 1, last_active_measure)
        busy = busy_bars or set()

        def _peak_at_beat(beat_val: float) -> float:
            t_s = timing_map.beat_to_time(beat_val)
            idx = int(round(t_s * 100.0))
            if idx < 1 or idx >= n_frames - 1:
                return 0.0
            return float(np.max(probs_100hz[max(0, idx - 2):min(n_frames, idx + 3)]))

        for m in range(intro_m, end_m):
            if m in busy:
                continue
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            if role in ("REST", "ENDING", "BREAKDOWN"):
                continue

            # Compare off-beat triplet positions (1/3, 2/3 of each beat) vs off-beat 1/16 (1/4, 1/2, 3/4)
            tri_vals = []
            six_vals = []
            b0 = m * 4.0
            for q in range(4):
                tri_vals.append(_peak_at_beat(b0 + q + 1.0 / 3.0))
                tri_vals.append(_peak_at_beat(b0 + q + 2.0 / 3.0))
                six_vals.append(_peak_at_beat(b0 + q + 0.25))
                six_vals.append(_peak_at_beat(b0 + q + 0.50))
                six_vals.append(_peak_at_beat(b0 + q + 0.75))

            tri_mean = float(np.mean(tri_vals))
            six_mean = float(np.mean(six_vals))
            tri_hits = sum(1 for v in tri_vals if v >= 0.26)
            if tri_hits >= 4 and tri_mean >= 0.24 and tri_mean >= 1.38 * max(six_mean, 0.05):
                triplet_bars.add(m)

        return triplet_bars

    @staticmethod
    def build_triplet_measure_events(
        measure_idx: int,
        probs_100hz: np.ndarray,
        timing_map: PiecewiseTimingMap,
        ddc_tick_grid: Optional[np.ndarray],
        role: str,
        selected_meter: int,
    ) -> List[Dict[str, Any]]:
        """Generate exact 1/12 triplet events (`beat = m*4 + k/3`) aligned to 100 Hz onset peaks."""
        n_frames = len(probs_100hz)
        b0 = measure_idx * 4.0
        # Target triplet density scales with difficulty level
        min_prob = 0.34 if selected_meter <= 14 else (0.24 if selected_meter <= 17 else 0.16)
        out: List[Dict[str, Any]] = []
        for k in range(12):
            b_val = round(b0 + k / 3.0, 6)
            t_s = timing_map.beat_to_time(b_val)
            f_idx = int(round(t_s * 100.0))
            if not (0 <= f_idx < n_frames):
                continue
            p_val = float(np.max(probs_100hz[max(0, f_idx - 2):min(n_frames, f_idx + 3)]))
            is_downbeat = (k % 3 == 0)
            if is_downbeat or p_val >= min_prob or (selected_meter >= 19 and role in ("CLIMAX", "PRE_DROP") and p_val >= 0.10):
                approx_tk = int(round(b_val * 4.0))
                bass_v = float(ddc_tick_grid[approx_tk, 1]) if (ddc_tick_grid is not None and 0 <= approx_tk < len(ddc_tick_grid)) else 0.5
                high_v = float(ddc_tick_grid[approx_tk, 2]) if (ddc_tick_grid is not None and 0 <= approx_tk < len(ddc_tick_grid)) else 0.5
                sust_v = float(ddc_tick_grid[approx_tk, 3]) if (ddc_tick_grid is not None and 0 <= approx_tk < len(ddc_tick_grid)) else 0.0
                pitch_v = float(ddc_tick_grid[approx_tk, 4]) if (ddc_tick_grid is not None and ddc_tick_grid.shape[1] >= 5 and 0 <= approx_tk < len(ddc_tick_grid)) else 0.5
                rms_v = float(ddc_tick_grid[approx_tk, 5]) if (ddc_tick_grid is not None and ddc_tick_grid.shape[1] >= 6 and 0 <= approx_tk < len(ddc_tick_grid)) else 0.5
                out.append({
                    "tick": approx_tk,
                    "beat": b_val,
                    "measure": measure_idx,
                    "in_bar": int(round((k / 12.0) * 16.0)),
                    "role": role,
                    "type": "TAP",
                    "hold_end_tick": None,
                    "hw_info": None,
                    "px_info": None,
                    "triple_row": None,
                    "prob": p_val,
                    "bass": bass_v,
                    "high": high_v,
                    "sustain": sust_v,
                    "pitch": pitch_v,
                    "local_rms": rms_v,
                    "is_triplet": True,
                })
        return out


class ThematicPhraseEvolution:
    """
    Develops recurring musical phrases like a human stepmaker:
      - First 62.5% of a repeated phrase echoes the mirrored thematic contour (familiarity)
      - Final 37.5% intentionally evolves the ending turnaround (variation & climax build)
    """

    @staticmethod
    def lane_evolution_bonus(
        rel_tick: int,
        lane: int,
        src_lane: Optional[int],
        phrase_motif: str,
        stream_flavor: str,
        is_drop_zone: bool,
    ) -> float:
        if src_lane is None or phrase_motif == "DEEP_TWIST":
            return 0.0

        mirrored_lane = 4 - src_lane
        # First ~2.5 bars of the 4-bar phrase (ticks 0..39): recognizable thematic contour echo
        if rel_tick < 40:
            if lane == mirrored_lane:
                return -1.35 if stream_flavor == "ARC_FLOW" else -0.85
            return 0.0

        # Final ~1.5 bars (ticks 40..63): deliberate turnaround evolution (avoid verbatim copy-paste ending!)
        if lane == mirrored_lane or lane == src_lane:
            return 2.20
        # Reward an elevated/contrasting turnaround in Drop climaxes
        if is_drop_zone and lane in (1, 3) and src_lane in (0, 4):
            return -0.75
        return 0.0


class SingleBeamPhrasePlanner:
    """
    Receding-horizon Beam Search (width=8, lookahead 4-6 steps) for 5-panel Pump-Single tap phrases.
    Evaluates full multi-step foot arcs so streams have intentional melodic shape, smooth torso
    flow, clean phrase landings, and zero greedy dead-ends.
    """

    @classmethod
    def choose_best_lane_with_lookahead(
        cls,
        base_candidates: List[Tuple[float, int, str, FootState, float, str, List[int], List[int]]],
        future_events: List[Dict[str, Any]],
        timing_map: PiecewiseTimingMap,
        selected_meter: int,
        strict_no_crossover: bool,
        allow_twists: bool,
        drop_twist_active: bool,
        phrase_focus: str,
        music_follow: bool,
        is_ds_fn: Callable[..., Tuple[bool, bool]],
        over_twist_fn: Callable[..., bool],
        prev_lane_before: int,
        last_lane: int,
        cur_time: float,
        beam_width: int = 8,
    ) -> Optional[Tuple[float, int, str, FootState, float, str, List[int], List[int]]]:
        """
        Given step-0 legal candidates (already scored by all single-step rules + Transformer v2),
        roll forward up to 4 future single taps via beam search to select the step-0 candidate
        that produces the highest-quality complete multi-step phrase.
        """
        if not base_candidates:
            return None
        if len(base_candidates) == 1 or not future_events:
            return min(base_candidates, key=lambda x: x[0])

        horizon = min(4, len(future_events))
        # Seed beam with step-0 candidates: (cum_score, step0_idx, state, prev_active, prev2, prev1, yaw, prev_pitch)
        beam: List[Tuple[float, int, FootState, Optional[Tuple[str, Set[int], float]], int, int, float, float]] = []
        base_sorted = sorted(base_candidates, key=lambda x: x[0])[:beam_width]
        for idx0, cand in enumerate(base_sorted):
            sc0, ln0, _, st0, _, _, l0, r0 = cand
            pa0 = ("L", set(l0), cur_time) if (l0 and not r0) else (("R", set(r0), cur_time) if (r0 and not l0) else None)
            y0 = _single_hip_yaw_deg(set(st0.left_foot.occupied_lanes), set(st0.right_foot.occupied_lanes), 0.0)
            p0 = float(future_events[0].get("pitch", 0.5))
            beam.append((sc0, idx0, st0, pa0, last_lane, ln0, y0, p0))

        pitch_w = 1.45 if (music_follow or phrase_focus in ("MELODY", "VOCAL")) else 0.70

        for step_k in range(horizon):
            fev = future_events[step_k]
            f_beat = float(fev["beat"])
            f_time = timing_map.beat_to_time(f_beat)
            f_pitch = float(fev.get("pitch", 0.5))
            is_last_step = (step_k == horizon - 1)
            next_beam: List[Tuple[float, int, FootState, Optional[Tuple[str, Set[int], float]], int, int, float, float]] = []

            for cum_sc, root_idx, st_b, pa_b, p2_b, p1_b, yaw_b, prev_p_b in beam:
                dt_k = f_time - (st_b.previous_event_time if st_b.previous_event_beat >= 0 else f_time - 0.25)
                expanded = 0
                for ln in range(5):
                    if ln in st_b.active_holds:
                        continue
                    if ln == p1_b and dt_k < 0.28:
                        continue
                    row_k = ["0", "0", "0", "0", "0"]
                    row_k[ln] = "1"
                    row_s = "".join(row_k)
                    ok_k, nst_k, cost_k, _, l_k, r_k = FootSolver.solve_row_assignment(
                        st_b, row_s, f_beat, timing_map, selected_meter, False
                    )
                    if not ok_k or nst_k is None:
                        continue
                    if strict_no_crossover and nst_k.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        continue
                    is_ds_k, is_jk_k = is_ds_fn(pa_b, l_k, r_k, f_time, st_b, selected_meter)
                    if is_ds_k or is_jk_k:
                        continue
                    if over_twist_fn(st_b, l_k, r_k, f_time, selected_meter):
                        continue

                    step_sc = 0.55 * cost_k
                    # Multi-step melodic arc coherence
                    p_diff = f_pitch - prev_p_b
                    y_cur, y_prev = _SINGLE_LANE_Y[ln], _SINGLE_LANE_Y.get(p1_b, 0.5)
                    if p_diff >= 0.06 and y_cur > y_prev:
                        step_sc -= pitch_w
                    elif p_diff <= -0.06 and y_cur < y_prev:
                        step_sc -= pitch_w

                    # Smooth torso flow & zero wall-trap / whip lookahead
                    tri_k = (p2_b, p1_b, ln)
                    if tri_k in _WALL_TRAP_TRIGRAMS:
                        step_sc += 9.0
                    if not drop_twist_active and dt_k < 0.110 and tri_k in _WHIP_TRIGRAMS:
                        step_sc += 11.0
                    if not allow_twists and nst_k.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        step_sc += 6.0

                    nyaw = _single_hip_yaw_deg(set(nst_k.left_foot.occupied_lanes), set(nst_k.right_foot.occupied_lanes), yaw_b)
                    ydelta = abs((nyaw - yaw_b + 180.0) % 360.0 - 180.0)
                    if ydelta <= 90.0:
                        step_sc -= 0.35
                    elif ydelta >= 135.0 and dt_k < 0.16:
                        step_sc += 4.5

                    # Avoid 2-panel oscillation inside lookahead
                    if ln == p2_b and ln != p1_b:
                        step_sc += 1.4

                    # Phrase-end clean landing reward
                    if is_last_step:
                        if nst_k.body_facing == BodyOrientation.FORWARD:
                            step_sc -= 1.25
                        elif abs(nyaw) <= 48.0:
                            step_sc -= 0.65

                    pa_k = ("L", set(l_k), f_time) if (l_k and not r_k) else (("R", set(r_k), f_time) if (r_k and not l_k) else None)
                    # Discount future steps gently so step-0 Transformer/skill fidelity remains primary
                    disc = 0.55 ** (step_k + 1)
                    next_beam.append((cum_sc + disc * step_sc, root_idx, nst_k, pa_k, p1_b, ln, nyaw, f_pitch))
                    expanded += 1

                if expanded == 0:
                    # Prune dead-end paths heavily so greedy traps are avoided proactively!
                    next_beam.append((cum_sc + 18.0, root_idx, st_b, pa_b, p2_b, p1_b, yaw_b, f_pitch))

            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0])
            beam = next_beam[:beam_width]

        if not beam:
            return base_sorted[0]
        best_root_idx = beam[0][1]
        return base_sorted[best_root_idx]


class DoubleBeamPhrasePlanner:
    """
    Receding-horizon Beam Search (width=6, lookahead 3 steps) for 10-panel Double & 6-panel Half-Double.
    Prevents sudden corner dead-ends and guides smooth P1 <-> Bridge <-> P2 transitions.
    """

    @classmethod
    def choose_best_lane_with_lookahead(
        cls,
        top_candidates: List[Tuple[float, int, Any]],
        future_tap_specs: List[Tuple[float, float, int]],  # (cur_time, target_x, pitch_hint)
        solver_cls: Any,
        panel_xy_fn: Callable[[int, bool], Tuple[float, float]],
        upper_set: Set[int],
        lower_set: Set[int],
        selected_meter: int,
        is_halfdouble: bool,
        allow_twist: bool,
        marathon_forward: bool,
        music_follow: bool,
        n_lanes: int,
        beam_width: int = 6,
    ) -> Optional[Tuple[float, int, Any]]:
        if not top_candidates:
            return None
        if len(top_candidates) == 1 or not future_tap_specs:
            return min(top_candidates, key=lambda x: x[0])

        horizon = min(3, len(future_tap_specs))
        base_sorted = sorted(top_candidates, key=lambda x: x[0])[:beam_width]
        beam: List[Tuple[float, int, Any, int]] = [(sc, idx, st, ln) for idx, (sc, ln, st) in enumerate(base_sorted)]
        pitch_w = 1.25 if music_follow else 0.55

        for step_k in range(horizon):
            f_time, f_tx, f_pitch = future_tap_specs[step_k]
            is_last = (step_k == horizon - 1)
            next_beam: List[Tuple[float, int, Any, int]] = []
            for cum_sc, root_idx, st_b, prev_ln in beam:
                expanded = 0
                # Evaluate top reachable lanes near current stance for speed
                for ln in range(n_lanes):
                    if ln == prev_ln:
                        continue
                    ok_s, nst_s, cost_s, _ = solver_cls.solve_single_step(
                        state=st_b,
                        lane=ln,
                        cur_time=f_time,
                        target_meter=selected_meter,
                        is_halfdouble=is_halfdouble,
                        is_hold_head=False,
                        allow_twist=allow_twist,
                        marathon_forward=marathon_forward,
                    )
                    if not ok_s or nst_s is None:
                        continue
                    lx_c, _ = panel_xy_fn(ln, is_halfdouble)
                    s_sc = 0.65 * cost_s + (0.40 if not is_halfdouble else 0.12) * abs(lx_c - f_tx)
                    if f_pitch > 0 and ln in upper_set:
                        s_sc -= pitch_w
                    elif f_pitch < 0 and ln in lower_set:
                        s_sc -= pitch_w
                    if is_last and abs(nst_s.hip_yaw_deg) <= 50.0:
                        s_sc -= 0.90
                    disc = 0.50 ** (step_k + 1)
                    next_beam.append((cum_sc + disc * s_sc, root_idx, nst_s, ln))
                    expanded += 1
                if expanded == 0:
                    next_beam.append((cum_sc + 16.0, root_idx, st_b, prev_ln))
            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0])
            beam = next_beam[:beam_width]

        return base_sorted[beam[0][1]] if beam else base_sorted[0]
