"""
Co-op x2 Builder — Biên đạo chế độ 2 người chơi (pump-double-p chuẩn PumpSanity).

Chuyển đổi bản đồ nốt Pump-Single (5 panel: 0..4) sang 10 panel (P1/P2 trên hai pad
0..4 và 5..9) với tọa độ vật lý 2D chuẩn xác để triệt tiêu hoàn toàn:
- wide_jumps (jump/hold đôi xoạc > 2.85 ô)
- fast_big_leaps (nhảy vọt > 2.85 ô ở tốc độ 1/8–1/16)
- fast_jacks (dẫm trùng ô ở tốc độ 1/16 do chuyển mode/wave/swap)
- va chạm P1-P2 và lỗi Hold.

Đồng thời kết hợp linh hoạt 4 phong cách Co-op x2:
1. UNISON & MIRROR
2. CENTER_SEAM_CROSSOVER (Viterbi DP có kiểm tra liên tục 2D)
3. PARALLEL_WAVE_TRAIN (Sóng 10 panel có lookahead biên khuôn)
4. FREQUENT_SIDE_SWITCH (Tìm cửa sổ sạch Hold 4-beat hoặc 2-beat linh hoạt)
"""

import math
import numpy as np
from typing import Any, Dict, List, Optional, Set, Tuple


class CoopX2Builder:
    """Biên đạo và kiểm định chart Co-op x2 (10 panel, 2 người chơi)."""

    # Tọa độ vật lý 2D của 10 panel (pad Trái 0..4, pad Phải 5..9)
    _PANEL_COORDS: Dict[int, Tuple[float, float]] = {
        0: (0.0, 0.0),
        1: (0.0, 2.0),
        2: (1.0, 1.0),
        3: (2.0, 2.0),
        4: (2.0, 0.0),
        5: (3.0, 0.0),
        6: (3.0, 2.0),
        7: (4.0, 1.0),
        8: (5.0, 2.0),
        9: (5.0, 0.0),
    }

    _MAX_JUMP_DIST = 2.85
    _MAX_EIGHTH_LEAP = 2.85
    _MAX_SIXTEENTH_LEAP = 2.55

    # Đối xứng tâm 180° qua trung điểm 10 panel (2.5, 1.0): (x, y) <-> (5 - x, 2 - y)
    # Tầng Trên (Upper Rail): {1, 2, 3, 6, 7, 8} <-> Tầng Dưới (Lower Rail): {9, 7, 5, 4, 2, 0}
    _POINT_MIRROR: Dict[int, int] = {
        0: 8, 1: 9, 2: 7, 3: 5, 4: 6,
        5: 3, 6: 4, 7: 2, 8: 0, 9: 1,
    }
    _POINT_MIRROR_LOCAL: Dict[int, int] = {0: 3, 1: 4, 2: 2, 3: 0, 4: 1}
    _UPPER_LEFT: Tuple[int, ...] = (1, 2, 3)
    _UPPER_RIGHT: Tuple[int, ...] = (6, 7, 8)
    _UPPER_RAIL: Tuple[int, ...] = (1, 2, 3, 6, 7, 8)

    # Danh mục cầu nối Side-Switch chuẩn xác 100% qua 2 hành lang seam:
    # 1. Upper Corridor: P1/P2 qua lại ranh giới 3 <-> 6 (Up-Right P1 <-> Up-Left P2, y = 2.0).
    #    Chỉ tiếp xúc các nút tầng trên: {1, 2, 3, 6, 7, 8}. Không chạm nút tầng dưới {0, 4, 5, 9}.
    # 2. Lower Corridor: P1/P2 qua lại ranh giới 4 <-> 5 (Down-Right P1 <-> Down-Left P2, y = 0.0).
    #    Chỉ tiếp xúc các nút tầng dưới: {0, 2, 4, 5, 7, 9}. Không chạm nút tầng trên {1, 3, 6, 8}.
    # Mỗi tuple gồm 4 đường: (up_lr, dn_rl, dn_lr, up_rl)
    # up_lr: Upper L -> R (bắt buộc qua 3 -> 6)
    # dn_rl: Lower R -> L (bắt buộc qua 5 -> 4)
    # dn_lr: Lower L -> R (bắt buộc qua 4 -> 5)
    # up_rl: Upper R -> L (bắt buộc qua 6 -> 3)
    _SWAP_3_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((2, 3, 6), (7, 5, 4), (2, 4, 5), (7, 6, 3)),
        ((1, 3, 6), (9, 5, 4), (0, 4, 5), (8, 6, 3)),
        ((3, 6, 7), (5, 4, 2), (4, 5, 7), (6, 3, 2)),
        ((3, 6, 8), (5, 4, 0), (4, 5, 9), (6, 3, 1)),
    )
    _SWAP_4_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((2, 3, 6, 7), (7, 5, 4, 2), (2, 4, 5, 7), (7, 6, 3, 2)),
        ((1, 3, 6, 8), (9, 5, 4, 0), (0, 4, 5, 9), (8, 6, 3, 1)),
        ((1, 3, 6, 7), (9, 5, 4, 2), (0, 4, 5, 7), (8, 6, 3, 2)),
        ((2, 3, 6, 8), (7, 5, 4, 0), (2, 4, 5, 9), (7, 6, 3, 1)),
    )
    _SWAP_5_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((1, 2, 3, 6, 7), (9, 7, 5, 4, 2), (0, 2, 4, 5, 7), (8, 7, 6, 3, 2)),
        ((1, 2, 3, 6, 8), (9, 7, 5, 4, 0), (0, 2, 4, 5, 9), (8, 7, 6, 3, 1)),
        ((2, 1, 3, 6, 7), (7, 9, 5, 4, 2), (2, 0, 4, 5, 7), (7, 8, 6, 3, 2)),
        ((2, 3, 6, 7, 8), (7, 5, 4, 2, 0), (2, 4, 5, 7, 9), (7, 6, 3, 2, 1)),
    )
    _SWAP_6_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((1, 2, 3, 6, 7, 8), (9, 7, 5, 4, 2, 0), (0, 2, 4, 5, 7, 9), (8, 7, 6, 3, 2, 1)),
        ((2, 1, 3, 6, 7, 8), (7, 9, 5, 4, 2, 0), (2, 0, 4, 5, 7, 9), (7, 8, 6, 3, 2, 1)),
        ((1, 2, 3, 6, 8, 7), (9, 7, 5, 4, 0, 2), (0, 2, 4, 5, 9, 7), (8, 7, 6, 3, 1, 2)),
    )
    _SWAP_7_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((2, 1, 2, 3, 6, 7, 8), (7, 9, 7, 5, 4, 2, 0), (2, 0, 2, 4, 5, 7, 9), (7, 8, 7, 6, 3, 2, 1)),
        ((1, 2, 1, 3, 6, 7, 8), (9, 7, 9, 5, 4, 2, 0), (0, 2, 0, 4, 5, 7, 9), (8, 7, 8, 6, 3, 2, 1)),
        ((1, 2, 3, 6, 7, 8, 7), (9, 7, 5, 4, 2, 0, 2), (0, 2, 4, 5, 7, 9, 7), (8, 7, 6, 3, 2, 1, 2)),
    )
    _SWAP_8_PAIRS: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...] = (
        ((1, 2, 1, 3, 6, 7, 8, 7), (9, 7, 9, 5, 4, 2, 0, 2), (0, 2, 0, 4, 5, 7, 9, 7), (8, 7, 8, 6, 3, 2, 1, 2)),
        ((2, 1, 2, 3, 6, 7, 8, 6), (7, 9, 7, 5, 4, 2, 0, 4), (2, 0, 2, 4, 5, 7, 9, 5), (7, 8, 7, 6, 3, 2, 1, 3)),
        ((1, 2, 3, 6, 7, 8, 7, 6), (9, 7, 5, 4, 2, 0, 2, 4), (0, 2, 4, 5, 7, 9, 7, 5), (8, 7, 6, 3, 2, 1, 2, 3)),
    )

    # Sóng chạy song song 10 panel (mọi bước liền kề dist <= 2.00)
    _WAVE_SEQ = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 1)

    @classmethod
    def _dist_2d(cls, lane_a: int, lane_b: int) -> float:
        ax, ay = cls._PANEL_COORDS[lane_a]
        bx, by = cls._PANEL_COORDS[lane_b]
        return math.hypot(ax - bx, ay - by)

    @classmethod
    def _step_limit(cls, dt_beats: float) -> float:
        if dt_beats <= 0.25 + 1e-6:
            return cls._MAX_SIXTEENTH_LEAP
        if dt_beats <= 0.5 + 1e-6:
            return cls._MAX_EIGHTH_LEAP
        return 99.0

    @classmethod
    def _is_transition_ok(
        cls,
        prev_lanes: Set[int],
        cur_lanes: Set[int],
        dt_beats: float,
        allow_jack: bool = False,
    ) -> bool:
        if not prev_lanes or not cur_lanes or dt_beats <= 0.0:
            return True

        # Ràng buộc ranh giới pad: Bước chuyển giữa Pad 1 (0..4) và Pad 2 (5..9)
        # BẮT BUỘC chỉ được thông qua Upper seam (3 <-> 6) hoặc Lower seam (4 <-> 5).
        # Cấm nhảy qua tâm (2 <-> 7) hoặc nhảy chéo seam (3 <-> 5, 4 <-> 6).
        if dt_beats <= 1.0 + 1e-6:
            for a in prev_lanes:
                for b in cur_lanes:
                    if (a < 5 and b >= 5) or (a >= 5 and b < 5):
                        if (min(a, b), max(a, b)) not in ((3, 6), (4, 5)):
                            return False

        if dt_beats <= 0.5 + 1e-6:
            limit = cls._step_limit(dt_beats)
            min_d = min(cls._dist_2d(a, b) for a in prev_lanes for b in cur_lanes)
            if min_d > limit:
                return False
        if not allow_jack and dt_beats <= 0.25 + 1e-6:
            if prev_lanes & cur_lanes:
                return False
        return True

    _VERTICAL_FLIP_LOCAL: Tuple[int, ...] = (1, 0, 2, 4, 3)

    @classmethod
    def _map_base_lanes(
        cls,
        lane: int,
        swapped: bool,
        is_mirror: bool,
        point_mirror: bool = False,
        vertical_flip: bool = False,
    ) -> Tuple[int, int]:
        p1_ln = (5 + lane) if swapped else lane
        if point_mirror:
            return p1_ln, cls._POINT_MIRROR[p1_ln]
        if vertical_flip:
            p2_local = cls._VERTICAL_FLIP_LOCAL[lane]
        else:
            p2_local = (4 - lane) if is_mirror else lane
        p2_ln = p2_local if swapped else (5 + p2_local)
        return p1_ln, p2_ln

    @classmethod
    def _is_wave_eligible(
        cls,
        single_event_map: Dict[float, str],
        m_beats: List[float],
        m_role: str,
    ) -> bool:
        """Khuôn Wave 10 panel bị vô hiệu hóa trong Co-op x2 để tránh ép 2 người cùng dồn lên 1 pad."""
        return False

    @classmethod
    def _find_swap_window(
        cls,
        p_start: int,
        p_end: int,
        hold_spans: List[Tuple[float, float, int]],
        sorted_beats: List[float],
        single_event_map: Dict[float, str],
        measure_roles: List[str],
        is_stamina_song: bool = False,
    ) -> Optional[Tuple[int, float, float, List[float]]]:
        """Tìm khuôn hoặc cửa sổ 2.0 beat sạch Hold trong phrase để Side-Switch."""
        has_future = lambda w_end: any(
            b >= w_end - 1e-6 and any(c in ("1", "2") for c in str(single_event_map[b]))
            for b in sorted_beats
        )
        has_prior = lambda w_start: any(
            b < w_start - 1e-6 and any(c in ("1", "2") for c in str(single_event_map[b]))
            for b in sorted_beats
        )
        is_clean = lambda w_s, w_e: not any(
            hb < w_e - 1e-6 and tb >= w_s - 1e-6 for hb, tb, _ in hold_spans
        )

        # Ưu tiên cửa sổ 4-beat trọn khuôn, rồi đến cửa sổ 2-beat sạch Hold (hữu ích cho K-Pop nhiều hold ngắn)
        candidate_offsets = [off for off in (3, 2, 1) if p_start + off < p_end]
        for off in candidate_offsets:
            m = p_start + off
            if (measure_roles[m] if m < len(measure_roles) else "NORMAL") == "REST":
                continue
            m_s, m_e = m * 4.0, (m + 1) * 4.0
            if is_clean(m_s, m_e) and has_prior(m_s) and has_future(m_e):
                m_beats = [b for b in sorted_beats if m_s - 1e-6 <= b < m_e - 1e-6]
                tap_beats = [
                    b for b in m_beats
                    if len(str(single_event_map[b])) == 5 and str(single_event_map[b]).count("1") == 1
                ]
                if 4 <= len(tap_beats) <= 8 and len(tap_beats) == len(m_beats):
                    return m, m_s, m_e, tap_beats
                if is_stamina_song and len(tap_beats) >= 10:
                    return m, m_s, m_e, [m_s + 0.5 * i for i in range(8)]
                return m, m_s, m_e, [m_s + float(i) for i in range(4)]

        for off in candidate_offsets:
            m = p_start + off
            if (measure_roles[m] if m < len(measure_roles) else "NORMAL") == "REST":
                continue
            m_s, m_e = m * 4.0, (m + 1) * 4.0
            half_windows = (
                (m_s + 2.0, m_e, [m_s + 2.0, m_s + 2.5, m_s + 3.0, m_s + 3.5]),
                (m_s + 2.5, m_e, [m_s + 2.5, m_s + 3.0, m_s + 3.5]),
                (m_s, m_s + 2.0, [m_s, m_s + 0.5, m_s + 1.0, m_s + 1.5]),
            )
            for w_s, w_e, default_beats in half_windows:
                if is_clean(w_s, w_e) and has_prior(w_s) and has_future(w_e):
                    w_beats = [b for b in sorted_beats if w_s - 1e-6 <= b < w_e - 1e-6]
                    tap_beats = [
                        b for b in w_beats
                        if len(str(single_event_map[b])) == 5 and str(single_event_map[b]).count("1") == 1
                    ]
                    if 3 <= len(tap_beats) <= 6 and len(tap_beats) == len(w_beats):
                        return m, w_s, w_e, tap_beats
                    return m, w_s, w_e, default_beats

        return None

    @classmethod
    def _pick_swap_paths(
        cls,
        n_steps: int,
        swapped_before: bool,
        prev_p1: Set[int],
        prev_p2: Set[int],
        dt_prev: float,
        next_p1: Set[int],
        next_p2: Set[int],
        dt_next: float,
        next_allow_jack: bool,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        catalog = {
            3: cls._SWAP_3_PAIRS,
            4: cls._SWAP_4_PAIRS,
            5: cls._SWAP_5_PAIRS,
            6: cls._SWAP_6_PAIRS,
            7: cls._SWAP_7_PAIRS,
            8: cls._SWAP_8_PAIRS,
        }.get(n_steps, cls._SWAP_4_PAIRS)

        best_pair = None
        best_score = -1e9
        for up_lr, dn_rl, dn_lr, up_rl in catalog:
            if not swapped_before:
                cand_options = [
                    (up_lr, dn_rl),  # Option A: P1 L->R qua 3->6, P2 R->L qua 5->4
                    (dn_lr, up_rl),  # Option B: P1 L->R qua 4->5, P2 R->L qua 6->3
                ]
            else:
                cand_options = [
                    (up_rl, dn_lr),  # Option A: P1 R->L qua 6->3, P2 L->R qua 4->5
                    (dn_rl, up_lr),  # Option B: P1 R->L qua 5->4, P2 L->R qua 3->6
                ]

            for p1_path, p2_path in cand_options:
                ok_in = (
                    cls._is_transition_ok(prev_p1, {p1_path[0]}, dt_prev, allow_jack=False)
                    and cls._is_transition_ok(prev_p2, {p2_path[0]}, dt_prev, allow_jack=False)
                )
                ok_out = (
                    cls._is_transition_ok({p1_path[-1]}, next_p1, dt_next, allow_jack=next_allow_jack)
                    and cls._is_transition_ok({p2_path[-1]}, next_p2, dt_next, allow_jack=next_allow_jack)
                )
                score = 0.0
                if ok_in:
                    score += 100.0
                if ok_out:
                    score += 100.0
                if prev_p1:
                    score -= min(cls._dist_2d(a, p1_path[0]) for a in prev_p1)
                if prev_p2:
                    score -= min(cls._dist_2d(a, p2_path[0]) for a in prev_p2)
                if next_p1:
                    score -= min(cls._dist_2d(p1_path[-1], a) for a in next_p1)
                if next_p2:
                    score -= min(cls._dist_2d(p2_path[-1], a) for a in next_p2)

                if score > best_score:
                    best_score = score
                    best_pair = (p1_path, p2_path)

        assert best_pair is not None
        return best_pair

    @classmethod
    def _pick_wave_paths(
        cls,
        m_beats: List[float],
        swapped: bool,
        prev_p1: Set[int],
        prev_p2: Set[int],
        dt_prev: float,
        next_p1: Set[int],
        next_p2: Set[int],
        dt_next: float,
        next_allow_jack: bool,
    ) -> Optional[Tuple[List[int], List[int]]]:
        seq_len = len(cls._WAVE_SEQ)
        n = len(m_beats)
        best: Optional[Tuple[List[int], List[int]]] = None
        best_score = -1e9

        for start_idx in range(seq_len):
            for direction in (1, -1):
                for gap in (3, -3):
                    p1_seq = [cls._WAVE_SEQ[(start_idx + direction * i) % seq_len] for i in range(n)]
                    p2_seq = [cls._WAVE_SEQ[(start_idx + direction * i + gap) % seq_len] for i in range(n)]

                    # Bước liền kề trong wave có thể là 1/16 -> kiểm tra fast_jack bên trong wave luôn
                    internal_ok = True
                    for i in range(1, n):
                        dt_i = m_beats[i] - m_beats[i - 1]
                        if not (
                            cls._is_transition_ok({p1_seq[i - 1]}, {p1_seq[i]}, dt_i, allow_jack=False)
                            and cls._is_transition_ok({p2_seq[i - 1]}, {p2_seq[i]}, dt_i, allow_jack=False)
                        ):
                            internal_ok = False
                            break
                    if not internal_ok:
                        continue

                    if not (
                        cls._is_transition_ok(prev_p1, {p1_seq[0]}, dt_prev, allow_jack=False)
                        and cls._is_transition_ok(prev_p2, {p2_seq[0]}, dt_prev, allow_jack=False)
                    ):
                        continue
                    if not (
                        cls._is_transition_ok({p1_seq[-1]}, next_p1, dt_next, allow_jack=next_allow_jack)
                        and cls._is_transition_ok({p2_seq[-1]}, next_p2, dt_next, allow_jack=next_allow_jack)
                    ):
                        continue

                    p1_cross = int(any(x < 5 for x in p1_seq) and any(x >= 5 for x in p1_seq))
                    p2_cross = int(any(x < 5 for x in p2_seq) and any(x >= 5 for x in p2_seq))
                    home_pref = 1 if (not swapped and p1_seq[0] < 5) or (swapped and p1_seq[0] >= 5) else 0
                    score = 20.0 * (p1_cross + p2_cross) + 2.0 * home_pref
                    if score > best_score:
                        best_score = score
                        best = (p1_seq, p2_seq)

        return best

    @classmethod
    def _solve_crossover_segment(
        cls,
        seg_items: List[Dict[str, Any]],
        prev_p1: Set[int],
        prev_p2: Set[int],
        prev_beat: Optional[float],
        prev_single_lanes: Set[int],
        next_p1: Set[int],
        next_p2: Set[int],
        next_beat: Optional[float],
        next_single_lanes: Set[int],
    ) -> List[Tuple[int, int]]:
        """Tìm lộ trình CROSSOVER mượt mà qua Center Seam bằng Viterbi DP có ràng buộc 2D."""
        n = len(seg_items)
        cands_per_step: List[List[Tuple[int, int, float]]] = []

        for item in seg_items:
            swapped = item["swapped"]
            is_mirror = item["is_mirror"]
            s_lane = item["single_lane"]
            h1: Set[int] = item["held_p1"]
            h2: Set[int] = item["held_p2"]
            p1_base, p2_base = cls._map_base_lanes(s_lane, swapped, is_mirror)

            # Phân vai tầng Upper vs Lower:
            # Người đi Upper chỉ dùng: {1, 2, 3, 6, 7, 8} (Upper seam: 3, 6)
            # Người đi Lower chỉ dùng: {0, 2, 4, 5, 7, 9} (Lower seam: 4, 5)
            p1_is_upper = not swapped

            if s_lane == 2:
                u_cands = [3, 6, 2, 7]
                l_cands = [4, 5, 2, 7]
            elif s_lane in (1, 0):
                u_cands = [1, 2, 6, 3]
                l_cands = [0, 2, 5, 4]
            else:  # s_lane in (3, 4)
                u_cands = [3, 7, 8, 6]
                l_cands = [4, 7, 9, 5]

            p1_pool = u_cands if p1_is_upper else l_cands
            p2_pool = l_cands if p1_is_upper else u_cands

            all_held = h1 | h2
            step_cands: List[Tuple[int, int, float]] = []
            for p1_ln in p1_pool:
                if p1_ln in all_held or any(cls._dist_2d(h, p1_ln) > cls._MAX_JUMP_DIST for h in h1):
                    continue
                for p2_ln in p2_pool:
                    if p1_ln == p2_ln or p2_ln in all_held:
                        continue
                    if cls._dist_2d(p1_ln, p2_ln) < 1.40:
                        continue
                    if any(cls._dist_2d(h, p2_ln) > cls._MAX_JUMP_DIST for h in h2):
                        continue

                    # Thưởng khi bước vào nút seam chuẩn (Upper: 3, 6; Lower: 4, 5)
                    reward = 0.0
                    u_ln = p1_ln if p1_is_upper else p2_ln
                    l_ln = p2_ln if p1_is_upper else p1_ln
                    if u_ln in (3, 6):
                        reward += 10.0
                    if l_ln in (4, 5):
                        reward += 10.0
                    if (u_ln >= 5 and not swapped) or (u_ln < 5 and swapped):
                        reward += 5.0
                    if (l_ln < 5 and not swapped) or (l_ln >= 5 and swapped):
                        reward += 5.0

                    step_cands.append((p1_ln, p2_ln, reward))

            if not step_cands:
                p1_base, p2_base = cls._map_base_lanes(s_lane, swapped, is_mirror)
                step_cands.append((p1_base, p2_base, 0.0))
            cands_per_step.append(step_cands)

        # Khởi tạo DP tại bước 0
        dp: List[Dict[int, Tuple[float, int]]] = []
        dp0: Dict[int, Tuple[float, int]] = {}
        dt0 = (seg_items[0]["beat"] - prev_beat) if prev_beat is not None else 99.0
        allow_j0 = ({seg_items[0]["single_lane"]} == prev_single_lanes) and bool(prev_single_lanes)
        for idx, (p1_ln, p2_ln, rew) in enumerate(cands_per_step[0]):
            if (
                cls._is_transition_ok(prev_p1, {p1_ln}, dt0, allow_jack=allow_j0)
                and cls._is_transition_ok(prev_p2, {p2_ln}, dt0, allow_jack=allow_j0)
            ):
                dp0[idx] = (rew, -1)
        if not dp0:
            for idx, (p1_ln, p2_ln, rew) in enumerate(cands_per_step[0]):
                dp0[idx] = (rew - 100.0, -1)
        dp.append(dp0)

        # Chuyển tiếp DP từ bước 1..n-1
        for k in range(1, n):
            dt_k = seg_items[k]["beat"] - seg_items[k - 1]["beat"]
            allow_jk = seg_items[k]["single_lane"] == seg_items[k - 1]["single_lane"]
            dp_k: Dict[int, Tuple[float, int]] = {}
            for cur_idx, (c1, c2, rew) in enumerate(cands_per_step[k]):
                best_sc = -1e12
                best_prev = -1
                for p_idx, (prev_sc, _) in dp[k - 1].items():
                    p1_prev, p2_prev, _ = cands_per_step[k - 1][p_idx]
                    if (
                        cls._is_transition_ok({p1_prev}, {c1}, dt_k, allow_jack=allow_jk)
                        and cls._is_transition_ok({p2_prev}, {c2}, dt_k, allow_jack=allow_jk)
                    ):
                        # Phạt nhẹ lặp lại cùng 1 lane liên tiếp ngay cả ở 1/8 để bước chân uyển chuyển
                        repeat_pen = -1.5 if (not allow_jk and (c1 == p1_prev or c2 == p2_prev)) else 0.0
                        sc = prev_sc + rew + repeat_pen
                        if sc > best_sc:
                            best_sc = sc
                            best_prev = p_idx
                if best_prev != -1:
                    dp_k[cur_idx] = (best_sc, best_prev)

            if not dp_k:
                # Fallback an toàn nếu đầu vào có bước biên quá chặt
                for cur_idx, (c1, c2, rew) in enumerate(cands_per_step[k]):
                    p_best = max(dp[k - 1].items(), key=lambda kv: kv[1][0])[0]
                    dp_k[cur_idx] = (dp[k - 1][p_best][0] + rew - 100.0, p_best)
            dp.append(dp_k)

        # Kiểm tra nối mượt ra anchor kế tiếp
        dt_end = (next_beat - seg_items[-1]["beat"]) if next_beat is not None else 99.0
        allow_jend = ({seg_items[-1]["single_lane"]} == next_single_lanes) and bool(next_single_lanes)
        best_last_idx = None
        best_last_sc = -1e12
        for idx, (sc, _) in dp[-1].items():
            c1, c2, _ = cands_per_step[-1][idx]
            ok_end = (
                cls._is_transition_ok({c1}, next_p1, dt_end, allow_jack=allow_jend)
                and cls._is_transition_ok({c2}, next_p2, dt_end, allow_jack=allow_jend)
            )
            final_sc = sc + (0.0 if ok_end else -200.0)
            if final_sc > best_last_sc:
                best_last_sc = final_sc
                best_last_idx = idx

        assert best_last_idx is not None
        chosen: List[Tuple[int, int]] = [(0, 0)] * n
        cur_idx = best_last_idx
        for k in range(n - 1, -1, -1):
            c1, c2, _ = cands_per_step[k][cur_idx]
            chosen[k] = (c1, c2)
            cur_idx = dp[k][cur_idx][1]
        return chosen

    @staticmethod
    def _row_to_coop_token(row: Dict[int, str]) -> int:
        if not row:
            return 0
        taps = [ln for ln, ch in row.items() if ch == "1"]
        heads = [ln for ln, ch in row.items() if ch == "2"]
        tails = [ln for ln, ch in row.items() if ch == "3"]
        if len(taps) + len(heads) >= 2:
            return 31
        if heads:
            return 11 + heads[0]
        if taps:
            return 1 + taps[0]
        if tails:
            return 21 + tails[0]
        return 0

    @classmethod
    def _solve_ai_interlock_segment(
        cls,
        seg_beats: List[float],
        prev_p1: Set[int],
        prev_p2: Set[int],
        prev_beat_p1: Optional[float],
        prev_beat_p2: Optional[float],
        next_p1: Set[int],
        next_p2: Set[int],
        next_beat: Optional[float],
        p1_start_right: bool,
        p1_upper: bool = True,
        ai_step_logprobs: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = None,
    ) -> Optional[List[Tuple[int, int]]]:
        """Solve a dual-active 10-panel upper/lower rail interlocking segment via 2D-constrained Viterbi DP."""
        n = len(seg_beats)
        if n < 4:
            return None

        upper_rail = (1, 2, 3, 6, 7, 8)
        lower_rail = (0, 2, 4, 5, 7, 9)
        p1_rail = upper_rail if p1_upper else lower_rail
        p2_rail = lower_rail if p1_upper else upper_rail

        valid_pairs: List[Tuple[int, int]] = []
        for c1 in p1_rail:
            x1, y1 = cls._PANEL_COORDS[c1]
            for c2 in p2_rail:
                if c1 == c2:
                    continue
                x2, y2 = cls._PANEL_COORDS[c2]
                # Keep upper and lower body corridors cleanly separated to prevent torso collisions
                if c1 == 2 and c2 < 5:
                    continue
                if c1 == 7 and c2 >= 5:
                    continue
                if c2 == 2 and c1 < 5:
                    continue
                if c2 == 7 and c1 >= 5:
                    continue
                if abs(y1 - y2) < 1.5 and abs(x1 - x2) < 2.0:
                    continue
                valid_pairs.append((c1, c2))

        if not valid_pairs:
            return None

        def _step_neural_bonus(step_k: int, c1: int, c2: int) -> float:
            if not ai_step_logprobs or step_k >= len(ai_step_logprobs):
                return 0.0
            lp_pair = ai_step_logprobs[step_k]
            if lp_pair is None:
                return 0.0
            lp1, lp2 = lp_pair
            return 2.6 * (float(lp1[1 + c1]) + float(lp2[1 + c2]))

        dt0_p1 = (seg_beats[0] - prev_beat_p1) if prev_beat_p1 is not None else 99.0
        dt0_p2 = (seg_beats[0] - prev_beat_p2) if prev_beat_p2 is not None else 99.0
        dt_end = (next_beat - seg_beats[-1]) if next_beat is not None else 99.0
        p1_opp_is_right = not p1_start_right

        dp: List[Dict[int, Tuple[float, int]]] = []
        dp0: Dict[int, Tuple[float, int]] = {}
        for idx, (c1, c2) in enumerate(valid_pairs):
            if dt0_p1 <= 2.0 + 1e-6 and dt0_p2 <= 2.0 + 1e-6:
                if (c1 in prev_p2) or (c2 in prev_p1):
                    continue
            if (
                cls._is_transition_ok(prev_p1, {c1}, dt0_p1, allow_jack=False)
                and cls._is_transition_ok(prev_p2, {c2}, dt0_p2, allow_jack=False)
            ):
                sc = _step_neural_bonus(0, c1, c2)
                if c1 in (3, 6, 4, 5):
                    sc += 1.5
                if c2 in (3, 6, 4, 5):
                    sc += 1.5
                dp0[idx] = (sc, -1)
        if not dp0:
            return None
        dp.append(dp0)

        for k in range(1, n):
            dt_k = seg_beats[k] - seg_beats[k - 1]
            dp_k: Dict[int, Tuple[float, int]] = {}
            for cur_idx, (c1, c2) in enumerate(valid_pairs):
                base_rew = _step_neural_bonus(k, c1, c2)
                if (c1 >= 5) == p1_opp_is_right:
                    base_rew += 2.2
                if (c2 < 5) == p1_opp_is_right:
                    base_rew += 2.2
                if c1 in (3, 6, 4, 5):
                    base_rew += 0.8
                if c2 in (3, 6, 4, 5):
                    base_rew += 0.8

                best_sc = -1e12
                best_prev = -1
                for prev_idx, (prev_sc, gp_idx) in dp[k - 1].items():
                    p1_prev, p2_prev = valid_pairs[prev_idx]
                    if c1 == p2_prev and c2 == p1_prev:
                        continue
                    if not (
                        cls._is_transition_ok({p1_prev}, {c1}, dt_k, allow_jack=False)
                        and cls._is_transition_ok({p2_prev}, {c2}, dt_k, allow_jack=False)
                    ):
                        continue
                    sc = prev_sc + base_rew
                    if c1 == p1_prev:
                        sc -= 14.0
                    if c2 == p2_prev:
                        sc -= 14.0
                    if (p1_prev < 5) != (c1 < 5):
                        sc += 4.2
                    if (p2_prev < 5) != (c2 < 5):
                        sc += 4.2
                    d1 = cls._dist_2d(p1_prev, c1)
                    d2 = cls._dist_2d(p2_prev, c2)
                    if 0.9 <= d1 <= 2.25:
                        sc += 1.0
                    if 0.9 <= d2 <= 2.25:
                        sc += 1.0
                    if gp_idx != -1:
                        gp1, gp2 = valid_pairs[gp_idx]
                        if c1 == gp1:
                            sc -= 6.5
                        if c2 == gp2:
                            sc -= 6.5
                    if sc > best_sc:
                        best_sc = sc
                        best_prev = prev_idx
                if best_prev != -1:
                    dp_k[cur_idx] = (best_sc, best_prev)
            if not dp_k:
                return None
            dp.append(dp_k)

        best_last: Optional[int] = None
        best_last_sc = -1e12
        for idx, (sc, _) in dp[-1].items():
            c1, c2 = valid_pairs[idx]
            if (
                cls._is_transition_ok({c1}, next_p1, dt_end, allow_jack=False)
                and cls._is_transition_ok({c2}, next_p2, dt_end, allow_jack=False)
            ):
                if sc > best_last_sc:
                    best_last_sc = sc
                    best_last = idx

        if best_last is None:
            return None

        out: List[Tuple[int, int]] = [(0, 0)] * n
        cur_i = best_last
        for k in range(n - 1, -1, -1):
            out[k] = valid_pairs[cur_i]
            cur_i = dp[k][cur_i][1]

        p1_seq = [a for a, _ in out]
        p2_seq = [b for _, b in out]
        p1_crossed = any(x < 5 for x in p1_seq) and any(x >= 5 for x in p1_seq)
        p2_crossed = any(x < 5 for x in p2_seq) and any(x >= 5 for x in p2_seq)
        if not (p1_crossed or p2_crossed) and (len(set(p1_seq)) < 3 or len(set(p2_seq)) < 3):
            return None
        return out

    @classmethod
    def _solve_seam_bridge(
        cls,
        bridge_beats: List[float],
        prev_p1: Set[int],
        prev_p2: Set[int],
        prev_beat: Optional[float],
        next_p1: Set[int],
        next_p2: Set[int],
        next_beat: Optional[float],
        from_right: bool,
        prefer_upper_seam: bool = True,
    ) -> Optional[List[Tuple[int, int]]]:
        """Tìm cầu nối 4-5 bước qua cầu (3<->6 hoặc 4<->5) sang pad đối diện dưới bố cục đối xứng tâm 10 panel.
        Trả về None nếu không tìm được cầu nối sạch 100% (0 jack, 0 leap, đúng seam, không lặp drill)."""
        n = len(bridge_beats)
        if n < 3:
            return None

        start_pool = (5, 6, 7, 8, 9) if from_right else (0, 1, 2, 3, 4)
        end_pool = (0, 1, 2, 3, 4) if from_right else (5, 6, 7, 8, 9)
        pref_seam = (3, 6) if prefer_upper_seam else (4, 5)

        dt0 = (bridge_beats[0] - prev_beat) if prev_beat is not None else 99.0
        dt_end = (next_beat - bridge_beats[-1]) if next_beat is not None else 99.0

        # Trạng thái DP tại bước k là (c1_cur, c1_prev) để chặn lặp drill a-b-a ngay trong cầu nối
        dp: List[Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]]] = []

        dp0: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]] = {}
        for c1 in start_pool:
            c2 = cls._POINT_MIRROR[c1]
            if dt0 <= 2.0 + 1e-6 and ((c1 in prev_p2) or (c2 in prev_p1)):
                continue
            if (
                cls._is_transition_ok(prev_p1, {c1}, dt0, allow_jack=False)
                and cls._is_transition_ok(prev_p2, {c2}, dt0, allow_jack=False)
            ):
                sc = 1.0 if c1 in pref_seam else 0.0
                dp0[(c1, -1)] = (sc, None)
        if not dp0:
            return None
        dp.append(dp0)

        for k in range(1, n):
            dt_k = bridge_beats[k] - bridge_beats[k - 1]
            pool_k = range(10) if k >= 1 else start_pool
            if k == n - 1:
                pool_k = end_pool
            dp_k: Dict[Tuple[int, int], Tuple[float, Optional[Tuple[int, int]]]] = {}
            for c1 in pool_k:
                c2 = cls._POINT_MIRROR[c1]
                for (p1, p1_prev2), (prev_sc, _) in dp[k - 1].items():
                    p2 = cls._POINT_MIRROR[p1]
                    if c1 == p2 and c2 == p1:
                        continue
                    if not (
                        cls._is_transition_ok({p1}, {c1}, dt_k, allow_jack=False)
                        and cls._is_transition_ok({p2}, {c2}, dt_k, allow_jack=False)
                    ):
                        continue
                    sc = prev_sc
                    if (p1 < 5) != (c1 < 5):
                        pair = (min(p1, c1), max(p1, c1))
                        sc += 5.0 if pair == pref_seam else 2.5
                    # Phạt nặng lặp a-b-a để bước cầu nối luôn đi tiến mượt (như 2->3->6->7)
                    if p1_prev2 != -1 and c1 == p1_prev2:
                        sc -= 12.0
                    # Khuyến khích giữ nốt cuối ở nửa sau trên pad đích
                    if k >= n // 2 and c1 in end_pool:
                        sc += 1.5
                    st = (c1, p1)
                    if st not in dp_k or sc > dp_k[st][0]:
                        dp_k[st] = (sc, (p1, p1_prev2))
            if not dp_k:
                return None
            dp.append(dp_k)

        best_st: Optional[Tuple[int, int]] = None
        best_sc = -1e12
        for st, (sc, _) in dp[-1].items():
            c1, _ = st
            c2 = cls._POINT_MIRROR[c1]
            if (
                cls._is_transition_ok({c1}, next_p1, dt_end, allow_jack=False)
                and cls._is_transition_ok({c2}, next_p2, dt_end, allow_jack=False)
            ):
                if sc > best_sc:
                    best_sc = sc
                    best_st = st

        if best_st is None:
            return None

        out: List[Tuple[int, int]] = [(0, 0)] * n
        cur_st: Optional[Tuple[int, int]] = best_st
        for k in range(n - 1, -1, -1):
            assert cur_st is not None
            c1 = cur_st[0]
            out[k] = (c1, cls._POINT_MIRROR[c1])
            cur_st = dp[k][cur_st][1]
        return out

    @classmethod
    def _smooth_stamina_boundaries(
        cls,
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
    ) -> None:
        """Khử dứt điểm fast_jack / fast_big_leap phát sinh tại biên đổi Unison<->Mirror hoặc Swap ở tốc độ 1/16."""
        all_beats = sorted(set(p1_map.keys()) | set(p2_map.keys()))
        if not all_beats:
            return

        # Ghi nhận trạng thái hold đang giữ và các bước tap theo từng beat cho P1 và P2
        active_p1: Set[int] = set()
        active_p2: Set[int] = set()
        beat_info: Dict[float, Dict[str, Any]] = {}
        p_beats: Dict[str, List[float]] = {"P1": [], "P2": []}

        for b in all_beats:
            r1 = p1_map.get(b, {})
            r2 = p2_map.get(b, {})
            for ln, ch in r1.items():
                if ch == "3":
                    active_p1.discard(ln)
            for ln, ch in r2.items():
                if ch == "3":
                    active_p2.discard(ln)

            t1 = {ln for ln, ch in r1.items() if ch in ("1", "2")}
            t2 = {ln for ln, ch in r2.items() if ch in ("1", "2")}
            beat_info[b] = {
                "other_busy_P1": t2 | active_p2,
                "other_busy_P2": t1 | active_p1,
                "held_P1": set(active_p1),
                "held_P2": set(active_p2),
            }
            if t1:
                p_beats["P1"].append(b)
            if t2:
                p_beats["P2"].append(b)

            for ln, ch in r1.items():
                if ch == "2":
                    active_p1.add(ln)
            for ln, ch in r2.items():
                if ch == "2":
                    active_p2.add(ln)

        for pname, pmap, busy_key, held_key in (
            ("P1", p1_map, "other_busy_P1", "held_P1"),
            ("P2", p2_map, "other_busy_P2", "held_P2"),
        ):
            seq_beats = p_beats[pname]
            prev_b: Optional[float] = None
            prev_lanes: Set[int] = set()
            for idx, b in enumerate(seq_beats):
                row = pmap.get(b, {})
                cur_lanes = {ln for ln, ch in row.items() if ch in ("1", "2")}
                if not cur_lanes:
                    continue

                is_single_plain = len(row) == 1 and next(iter(row.values())) == "1" and not beat_info[b][held_key]
                cur_ln = next(iter(cur_lanes))

                need_fix = False
                if is_single_plain and prev_b is not None and prev_lanes:
                    dt_prev = b - prev_b
                    if 0.0 < dt_prev <= 0.25 + 1e-6 and cur_ln in prev_lanes:
                        need_fix = True
                    elif 0.0 < dt_prev <= 0.5 + 1e-6:
                        if min(cls._dist_2d(a, cur_ln) for a in prev_lanes) > cls._MAX_JUMP_DIST:
                            need_fix = True

                if need_fix and prev_b is not None:
                    dt_prev = b - prev_b
                    next_b = seq_beats[idx + 1] if idx + 1 < len(seq_beats) else None
                    next_lanes: Set[int] = set()
                    if next_b is not None:
                        next_lanes = {ln for ln, ch in pmap.get(next_b, {}).items() if ch in ("1", "2")}
                    pad_base = 0 if cur_ln < 5 else 5
                    blocked = beat_info[b][busy_key]
                    best_c = cur_ln
                    best_sc = -1e9
                    for c in range(pad_base, pad_base + 5):
                        if c in blocked:
                            continue
                        if dt_prev <= 0.25 + 1e-6 and c in prev_lanes:
                            continue
                        if any((a < 5 and c >= 5) or (a >= 5 and c < 5) for a in prev_lanes):
                            if not all((min(a, c), max(a, c)) in ((3, 6), (4, 5)) for a in prev_lanes):
                                continue
                        d_prev = min(cls._dist_2d(a, c) for a in prev_lanes)
                        if dt_prev <= 0.5 + 1e-6 and d_prev > cls._MAX_JUMP_DIST:
                            continue
                        sc = 0.0
                        if dt_prev <= 0.25 + 1e-6 and d_prev <= cls._MAX_SIXTEENTH_LEAP:
                            sc += 10.0
                        if next_b is not None and next_lanes:
                            dt_next = next_b - b
                            if dt_next <= 1.0 + 1e-6 and not all(
                                ((c < 5 and n_ln < 5) or (c >= 5 and n_ln >= 5) or (min(c, n_ln), max(c, n_ln)) in ((3, 6), (4, 5)))
                                for n_ln in next_lanes
                            ):
                                continue
                            if dt_next <= 0.25 + 1e-6 and c not in next_lanes:
                                sc += 50.0
                            if dt_next <= 0.5 + 1e-6 and min(cls._dist_2d(c, n_ln) for n_ln in next_lanes) <= cls._MAX_JUMP_DIST:
                                sc += 25.0
                        sc -= 0.1 * cls._dist_2d(c, cur_ln)
                        if sc > best_sc:
                            best_sc = sc
                            best_c = c
                    if best_c != cur_ln and best_sc > -500.0:
                        pmap[b] = {best_c: "1"}
                        cur_lanes = {best_c}
                        other_key = "other_busy_P2" if pname == "P1" else "other_busy_P1"
                        beat_info[b][other_key] = (beat_info[b][other_key] - {cur_ln}) | {best_c}

                prev_b = b
                prev_lanes = cur_lanes

    @classmethod
    def build_from_single(
        cls,
        single_event_map: Dict[float, str],
        total_measures: int,
        measure_roles: List[str],
        is_stamina_song: bool = False,
        music_genre: str = "EXPLOSIVE_EDM",
        drop_measures: Optional[List[int]] = None,
        coop_difficulty_tier: str = "AUTO",
        audio_path: Optional[str] = None,
        timing_map: Optional[Any] = None,
        log_fn: Optional[Any] = None,
    ) -> Tuple[Dict[float, Dict[int, str]], Dict[float, Dict[int, str]]]:
        """Chuyển đổi single_event_map (5-panel) thành (p1_map, p2_map) 10-panel chuẩn Andamiro."""
        p1_map: Dict[float, Dict[int, str]] = {}
        p2_map: Dict[float, Dict[int, str]] = {}

        if not single_event_map:
            return p1_map, p2_map

        genre_u = str(music_genre).upper().strip()
        tier_u = str(coop_difficulty_tier or "AUTO").upper().strip()
        is_chill_coop = (tier_u == "CHILL") or (genre_u == "CHILL_SOFT")
        is_kpop_casual = (tier_u == "CASUAL") or ((genre_u == "KPOP_VOCAL") and (not is_stamina_song) and tier_u not in ("HARD", "BOSS"))
        allow_16th_coop = (tier_u in ("HARD", "BOSS")) or (tier_u == "AUTO" and is_stamina_song)
        allow_climax_burst_16th = (tier_u == "STANDARD") or allow_16th_coop

        # 0. Tối ưu nhịp điệu theo đúng cấp độ Co-op người dùng chọn (Chill -> Vừa -> Khá -> Khó -> Quỷ)
        sorted_raw_beats = sorted(float(b) for b in single_event_map.keys())
        max_raw_beat = sorted_raw_beats[-1] if sorted_raw_beats else 0.0
        eff_measures = max(int(total_measures), int(math.ceil((max_raw_beat + 0.01) / 4.0)))

        filtered_single_map: Dict[float, str] = {}
        for b_raw, row_str in sorted(single_event_map.items()):
            b_val = float(b_raw)
            m_idx = int(b_val // 4.0)
            m_prog = m_idx / max(1, eff_measures)
            m_role = measure_roles[m_idx] if m_idx < len(measure_roles) else "NORMAL"

            is_quarter = abs(round(b_val) - b_val) < 1e-4
            is_eighth = abs(round(b_val * 2.0) - b_val * 2.0) < 1e-4
            has_hold = ("2" in row_str) or ("3" in row_str)

            if is_chill_coop:
                # Cấp 1 (Chill / Nhẹ Nhàng): 1/4 + Hold ngân nghỉ là chủ đạo, chỉ điểm 1/8 cuối câu ở Climax
                if is_quarter or has_hold:
                    filtered_single_map[b_val] = row_str
                elif is_eighth and m_role == "CLIMAX" and (b_val % 4.0 >= 2.0):
                    filtered_single_map[b_val] = row_str
            elif allow_16th_coop:
                if m_role in ("WARMUP", "REST"):
                    if is_quarter or has_hold or (is_eighth and (b_val % 4.0 >= 3.0)):
                        filtered_single_map[b_val] = row_str
                elif m_role in ("BREAKDOWN", "COOLDOWN"):
                    if is_eighth or has_hold:
                        filtered_single_map[b_val] = row_str
                else:
                    filtered_single_map[b_val] = row_str
            elif allow_climax_burst_16th and m_role == "CLIMAX":
                # Cấp 3 (Khá / Chuẩn): giữ 1/8 toàn bài + giữ burst 1/16 ở đoạn Climax
                filtered_single_map[b_val] = row_str
            else:
                # Cấp 2 (Vừa / K-Pop) hoặc các đoạn WARMUP/RAMP: giữ nhịp 1/4 ở đầu và 1/8 groove mượt
                if m_role in ("WARMUP", "REST") or m_prog < 0.22:
                    if is_quarter or has_hold:
                        filtered_single_map[b_val] = row_str
                    elif is_eighth and (b_val % 4.0 >= 3.0):
                        filtered_single_map[b_val] = row_str
                else:
                    if is_eighth or has_hold:
                        filtered_single_map[b_val] = row_str

        # 0b. Làm giàu Hold chiến thuật chuẩn Andamiro (Anchor Hold trên khoảng nghỉ >= 2.0 beat)
        # Khi một nốt đơn đứng trước khoảng trống hoàn toàn >= 2.0 beat ở đoạn đầu/giữa/cuối,
        # ngân thành Hold sạch 1.0-1.5 beat (kết thúc sớm >= 0.5 beat trước nốt kế tiếp) giúp chart có điểm tựa chân.
        pre_beats = sorted(filtered_single_map.keys())
        if len(pre_beats) >= 2:
            enriched_map = dict(filtered_single_map)
            for idx_b in range(len(pre_beats) - 1):
                b_cur = pre_beats[idx_b]
                b_nxt = pre_beats[idx_b + 1]
                gap = b_nxt - b_cur
                if gap < 2.0 - 1e-6:
                    continue
                row_s = str(enriched_map[b_cur])
                if len(row_s) != 5 or "2" in row_s or "3" in row_s:
                    continue
                taps_here = [ln for ln, ch in enumerate(row_s) if ch == "1"]
                if len(taps_here) not in (1, 2):
                    continue
                # Chỉ ngân ở phách mạnh (beat chẵn hoặc đầu khuôn) để giữ cảm giác nhạc tự nhiên
                if abs((b_cur % 2.0)) > 1e-4:
                    continue
                hold_len = 1.5 if gap >= 2.5 - 1e-6 else 1.0
                tail_b = round(b_cur + hold_len, 4)
                if tail_b >= b_nxt - 0.25:
                    continue
                head_chars = list(row_s)
                tail_chars = ["0"] * 5
                for ln in taps_here:
                    head_chars[ln] = "2"
                    tail_chars[ln] = "3"
                enriched_map[b_cur] = "".join(head_chars)
                if tail_b not in enriched_map:
                    enriched_map[tail_b] = "".join(tail_chars)
            filtered_single_map = enriched_map

        single_event_map = filtered_single_map

        sorted_beats = sorted(float(b) for b in single_event_map.keys())
        max_beat = sorted_beats[-1] if sorted_beats else 0.0

        # 1. Pre-scan Hold trong Single
        open_single_holds: Dict[int, float] = {}
        hold_spans: List[Tuple[float, float, int]] = []
        for b in sorted_beats:
            row = str(single_event_map[b])
            if len(row) != 5:
                continue
            for lane, ch in enumerate(row):
                if ch == "2":
                    if lane not in open_single_holds:
                        open_single_holds[lane] = b
                elif ch == "3":
                    if lane in open_single_holds:
                        hold_spans.append((open_single_holds.pop(lane), b, lane))
        for lane, hb in open_single_holds.items():
            hold_spans.append((hb, max_beat + 4.0, lane))

        # Load offline Co-op x2 Transformer (321 official Co-op charts) for phrase & step-level guidance
        coop_adv = None
        coop_c_feats = None
        beat_to_idx: Dict[float, int] = {b: i for i, b in enumerate(sorted_beats)}
        coop_ai_phrase_pref: Dict[int, str] = {}
        coop_ai_cross_score: Dict[int, float] = {}
        coop_ai_hold_lane_l: Dict[int, int] = {}
        coop_ai_hold_lane_r: Dict[int, int] = {}
        if audio_path and timing_map is not None and sorted_beats:
            try:
                from src.step_transformer import PIUCoopAdvisor, build_event_feature_matrix
                _adv = PIUCoopAdvisor(ctx_len=48)
                if _adv.is_ready:
                    coop_adv = _adv
                    coop_c_feats = build_event_feature_matrix(sorted_beats, timing_map, audio_path, 15)
                    hist_p1: List[int] = []
                    hist_p2: List[int] = []
                    phrase_votes: Dict[int, Dict[str, float]] = {}
                    step_stride = max(1, len(sorted_beats) // 160)
                    for idx_c in range(0, len(sorted_beats), step_stride):
                        res_ai = coop_adv.predict_next_pair_logprobs(hist_p1, hist_p2, coop_c_feats, idx_c)
                        if res_ai is None:
                            continue
                        lp1, lp2 = res_ai
                        p1_pr = np.exp(lp1)
                        p2_pr = np.exp(lp2)
                        b_c = sorted_beats[idx_c]
                        m_c = int(b_c // 4.0)
                        p_c = m_c // 4

                        mir_sc = sum(float(p1_pr[1 + ln] * p2_pr[1 + (9 - ln)]) for ln in range(5))
                        uni_sc = sum(float(p1_pr[1 + ln] * p2_pr[1 + (ln + 5)]) for ln in range(5))
                        pm_sc = sum(float(p1_pr[1 + ln] * p2_pr[1 + (9 - (4 - ln))]) for ln in range(5))
                        crs_sc = float(p1_pr[4] + p1_pr[5] + p1_pr[6] + p1_pr[7] + p2_pr[4] + p2_pr[5] + p2_pr[6] + p2_pr[7])

                        pv = phrase_votes.setdefault(p_c, {"X_MIRROR": 0.0, "UNISON": 0.0, "POINT_MIRROR": 0.0, "CROSS": 0.0, "N": 0.0})
                        pv["X_MIRROR"] += mir_sc
                        pv["UNISON"] += uni_sc
                        pv["POINT_MIRROR"] += pm_sc
                        pv["CROSS"] += crs_sc
                        pv["N"] += 1.0

                        h_l = int(np.argmax(lp1[11:16]))
                        h_r = 5 + int(np.argmax(lp2[16:21]))
                        coop_ai_hold_lane_l[m_c] = h_l
                        coop_ai_hold_lane_r[m_c] = h_r

                        hist_p1.append(int(np.argmax(lp1)))
                        hist_p2.append(int(np.argmax(lp2)))

                    for p_k, pv in phrase_votes.items():
                        n_v = max(1.0, pv["N"])
                        coop_ai_cross_score[p_k] = pv["CROSS"] / n_v
                        best_st = max(("X_MIRROR", "POINT_MIRROR", "UNISON"), key=lambda k: pv[k])
                        coop_ai_phrase_pref[p_k] = best_st
                    if log_fn:
                        log_fn(
                            f"[CO-OP AI] Loaded Co-op x2 Transformer (321 official charts) for phrase & 10-panel interlock guidance across {len(phrase_votes)} phrases."
                        )
            except Exception:
                pass

        # 2. Lập lịch bố cục đội hình chuẩn Andamiro theo từng phrase 4 khuôn:
        # Kết hợp hài hòa 3 phong cách đối xứng (UNISON, X_MIRROR đối xứng gương trục dọc, POINT_MIRROR đối xứng tâm)
        # cùng nhịp đổi bên tự nhiên (không spam đổi chỗ liên tục giữa stream 1/16).
        phrase_style: Dict[int, str] = {}   # "UNISON" | "POINT_MIRROR" | "X_MIRROR"
        swap_windows: Dict[int, Tuple[int, float, float, List[float]]] = {}
        prev_style = "UNISON"
        # Giãn tần suất swap window ở bài dài để tổng số lần đổi bên cả bài nằm đúng vùng vàng Andamiro (6-22 lần)
        swap_phrase_stride = 2 if eff_measures <= 64 else 4
        last_swap_p_idx = -99

        for p_idx, p_start in enumerate(range(0, eff_measures, 4)):
            p_end = min(p_start + 4, eff_measures)
            p_start_b = p_start * 4.0
            p_roles = [measure_roles[m] if m < len(measure_roles) else "NORMAL" for m in range(p_start, p_end)]
            all_quiet = all(r in ("REST", "WARMUP", "BREAKDOWN") for r in p_roles)
            has_climax = any(r == "CLIMAX" for r in p_roles)
            crosses_start = any(hb < p_start_b - 1e-6 and tb >= p_start_b - 1e-6 for hb, tb, _ in hold_spans)

            if is_kpop_casual:
                if p_idx == 0 or all_quiet:
                    style = prev_style if crosses_start else "UNISON"
                elif not crosses_start:
                    # Cycle 4 distinct 2-player formations (anti-copy-paste variation)
                    style = ("UNISON", "VERTICAL_FLIP", "X_MIRROR", "POINT_MIRROR")[p_idx % 4]
                else:
                    style = prev_style
            else:
                if p_idx == 0 or all_quiet:
                    style = prev_style if crosses_start else "UNISON"
                elif not crosses_start:
                    ai_pref = coop_ai_phrase_pref.get(p_idx)
                    if ai_pref in ("X_MIRROR", "POINT_MIRROR", "UNISON") and not (ai_pref == prev_style and p_idx >= 2 and phrase_style.get(p_idx - 2) == ai_pref):
                        style = "VERTICAL_FLIP" if (ai_pref == "UNISON" and p_idx % 4 == 3) else ai_pref
                    else:
                        style = ("UNISON", "X_MIRROR", "VERTICAL_FLIP", "POINT_MIRROR")[p_idx % 4]
                else:
                    style = prev_style

            phrase_style[p_idx] = style
            prev_style = style

            ai_wants_swap = coop_ai_cross_score.get(p_idx, 0.0) >= 0.42
            if (
                (style == "UNISON" or ai_wants_swap)
                and (p_end - p_start == 4)
                and (p_end < eff_measures)
                and (p_idx >= 1)
                and not all_quiet
                and (p_idx - last_swap_p_idx >= swap_phrase_stride)
            ):
                win = cls._find_swap_window(
                    p_start, p_end, hold_spans, sorted_beats, single_event_map, measure_roles,
                    is_stamina_song=is_stamina_song,
                )
                if win is not None:
                    swap_windows[win[0]] = win
                    last_swap_p_idx = p_idx

        # Gom beat theo từng measure
        beats_by_measure: Dict[int, List[float]] = {}
        for b in sorted_beats:
            beats_by_measure.setdefault(int(b // 4.0), []).append(b)

        def _emit_row(b_val: float, row_str: str, pad_right: bool, mode_style: str) -> Tuple[Set[int], Set[int]]:
            is_pm = (mode_style == "POINT_MIRROR")
            is_xm = (mode_style == "X_MIRROR")
            is_vf = (mode_style == "VERTICAL_FLIP")
            is_relay_p1 = (mode_style == "RELAY_P1")
            is_relay_p2 = (mode_style == "RELAY_P2")
            is_asym_p1 = (mode_style == "ASYM_DUET_P1")
            is_asym_p2 = (mode_style == "ASYM_DUET_P2")
            is_call_resp = (mode_style == "CALL_RESPONSE")
            p1_r: Dict[int, str] = {}
            p2_r: Dict[int, str] = {}
            for ln, ch in enumerate(row_str):
                if ch != "3":
                    continue
                if ln in active_single_map:
                    p1_ln, p2_ln = active_single_map.pop(ln)
                    if p1_ln is not None:
                        p1_r[p1_ln] = "3"
                        active_p1_lanes.discard(p1_ln)
                    if p2_ln is not None:
                        p2_r[p2_ln] = "3"
                        active_p2_lanes.discard(p2_ln)

            if row_str.count("1") >= 3 and "2" not in row_str and "3" not in row_str:
                arr_c = list(row_str)
                if arr_c[2] == "1":
                    arr_c[2] = "0"
                row_str = "".join(arr_c)

            beat_in_m = b_val % 4.0
            is_strong_quarter = abs(round(beat_in_m) - beat_in_m) < 1e-4
            is_half_beat = abs(beat_in_m - 0.0) < 1e-4 or abs(beat_in_m - 2.0) < 1e-4
            use_pm_map = is_pm or is_relay_p1 or is_relay_p2 or is_asym_p1 or is_asym_p2 or is_call_resp

            for ln, ch in enumerate(row_str):
                if ch not in ("1", "2"):
                    continue
                p1_ln, p2_ln = cls._map_base_lanes(
                    ln, pad_right, is_mirror=is_xm, point_mirror=use_pm_map, vertical_flip=is_vf
                )
                if is_relay_p2:
                    target_p1, target_p2 = None, p2_ln
                elif is_relay_p1:
                    target_p1, target_p2 = p1_ln, None
                elif is_asym_p1:
                    # P1 leads full rhythm; P2 accompanies on strong quarter beats and holds
                    target_p1 = p1_ln
                    target_p2 = p2_ln if (is_strong_quarter or ch == "2") else None
                elif is_asym_p2:
                    # P2 leads full rhythm; P1 accompanies on strong quarter beats and holds
                    target_p1 = p1_ln if (is_strong_quarter or ch == "2") else None
                    target_p2 = p2_ln
                elif is_call_resp:
                    # 2-beat Call-and-Response trade-off with shared downbeat/half-bar accents
                    if beat_in_m < 2.0 - 1e-4:
                        target_p1 = p1_ln
                        target_p2 = p2_ln if (is_half_beat or ch == "2") else None
                    else:
                        target_p1 = p1_ln if (is_half_beat or ch == "2") else None
                        target_p2 = p2_ln
                else:
                    target_p1, target_p2 = p1_ln, p2_ln

                if target_p1 is not None and p1_r.get(target_p1) == "3":
                    target_p1 = None
                if target_p2 is not None and p2_r.get(target_p2) == "3":
                    target_p2 = None

                if ch == "2":
                    if target_p1 is not None and (target_p1 in active_p1_lanes):
                        target_p1 = None
                    if target_p2 is not None and (target_p2 in active_p2_lanes):
                        target_p2 = None
                    if target_p1 is not None:
                        active_p1_lanes.add(target_p1)
                    if target_p2 is not None:
                        active_p2_lanes.add(target_p2)
                    active_single_map[ln] = (target_p1, target_p2)

                if target_p1 is not None:
                    p1_r[target_p1] = ch
                if target_p2 is not None:
                    p2_r[target_p2] = ch

            if p1_r:
                p1_map.setdefault(b_val, {}).update(p1_r)
            if p2_r:
                p2_map.setdefault(b_val, {}).update(p2_r)
            t1 = {ln for ln, c in p1_r.items() if c in ("1", "2")}
            t2 = {ln for ln, c in p2_r.items() if c in ("1", "2")}
            return t1, t2

        def _preview_next_tap(after_beat_incl: float, pad_right: bool, mode_style: str) -> Tuple[Set[int], Set[int], Optional[float]]:
            is_pm = (mode_style == "POINT_MIRROR")
            is_xm = (mode_style == "X_MIRROR")
            is_vf = (mode_style == "VERTICAL_FLIP")
            for b_n in sorted_beats:
                if b_n < after_beat_incl - 1e-6:
                    continue
                r_n = str(single_event_map.get(b_n, ""))
                if len(r_n) != 5:
                    continue
                np1, np2 = set(), set()
                for ln, ch in enumerate(r_n):
                    if ch in ("1", "2"):
                        l1, l2 = cls._map_base_lanes(
                            ln, pad_right, is_mirror=is_xm, point_mirror=is_pm, vertical_flip=is_vf
                        )
                        np1.add(l1)
                        np2.add(l2)
                if np1 or np2:
                    return np1, np2, b_n
            return set(), set(), None

        # Step 3: Sequential measure choreography with active duets, swaps, and AI 10-panel interlocks
        active_single_map: Dict[int, Tuple[int, int]] = {}
        active_p1_lanes: Set[int] = set()
        active_p2_lanes: Set[int] = set()
        cur_p1_right = False
        measures_on_side = 0
        seam_swap_idx = 0
        interlock_turn = 0
        last_interlock_m = -99
        ai_interlock_count = 0
        ai_live_hist_p1: List[int] = []
        ai_live_hist_p2: List[int] = []
        last_p1_state: Tuple[Set[int], Optional[float]] = (set(), None)
        last_p2_state: Tuple[Set[int], Optional[float]] = (set(), None)
        pre_drop_measures: Set[int] = {
            int(dm) - 1 for dm in (drop_measures or []) if 2 <= int(dm) < eff_measures
        }

        def _update_last_states(t1: Set[int], t2: Set[int], b_cur: float) -> None:
            nonlocal last_p1_state, last_p2_state
            if t1:
                last_p1_state = (t1, b_cur)
            if t2:
                last_p2_state = (t2, b_cur)

        def _append_live_ai_hist(b_key: float) -> None:
            if coop_adv is None:
                return
            ai_live_hist_p1.append(cls._row_to_coop_token(p1_map.get(b_key, {})))
            ai_live_hist_p2.append(cls._row_to_coop_token(p2_map.get(b_key, {})))
            if len(ai_live_hist_p1) > 64:
                del ai_live_hist_p1[:-64]
                del ai_live_hist_p2[:-64]

        for m in range(eff_measures):
            p_idx_loc = m // 4
            style_loc = phrase_style.get(p_idx_loc, "POINT_MIRROR")
            m_role = measure_roles[m] if m < len(measure_roles) else "NORMAL"
            m_beats = beats_by_measure.get(m, [])

            if (
                m in pre_drop_measures
                and m not in swap_windows
                and not active_single_map
                and not active_p1_lanes
                and not active_p2_lanes
                and not any(hb < (m + 1) * 4.0 - 1e-6 and tb >= (m + 1) * 4.0 - 1e-6 for hb, tb, _ in hold_spans)
            ):
                prev_tap_b = max(
                    [tb for tb in (last_p1_state[1], last_p2_state[1]) if tb is not None],
                    default=None,
                )
                hold_start = float(m * 4.0)
                if prev_tap_b is not None and (hold_start - prev_tap_b) <= 0.50:
                    hold_start = round(hold_start + 0.5, 4)
                hold_end = round(float(m * 4.0) + 3.0, 4)
                if hold_end - hold_start >= 1.5:
                    p1_hold_ln = 7 if cur_p1_right else 2
                    p2_hold_ln = 2 if cur_p1_right else 7
                    p1_map[hold_start] = {p1_hold_ln: "2"}
                    p1_map[hold_end] = {p1_hold_ln: "3"}
                    p2_map[hold_start] = {p2_hold_ln: "2"}
                    p2_map[hold_end] = {p2_hold_ln: "3"}
                    _append_live_ai_hist(hold_start)
                    _update_last_states({p1_hold_ln}, {p2_hold_ln}, hold_start)
                    measures_on_side += 1
                    continue

            # Keep both players actively dancing across calm/breakdown sections via Asymmetric Duet and Vertical Flip
            if m_role in ("WARMUP", "COOLDOWN"):
                duet_turn = (m // 2) % 2
                eff_style = "ASYM_DUET_P1" if duet_turn == 0 else "ASYM_DUET_P2"
            elif m_role == "BREAKDOWN":
                eff_style = "VERTICAL_FLIP" if (m % 2 == 0) else ("ASYM_DUET_P1" if (m // 2) % 2 == 0 else "ASYM_DUET_P2")
            elif m_role == "REST":
                eff_style = "ASYM_DUET_P1" if (m % 2 == 0) else "ASYM_DUET_P2"
            else:
                eff_style = style_loc if style_loc in ("POINT_MIRROR", "X_MIRROR", "VERTICAL_FLIP", "UNISON") else "POINT_MIRROR"

            if m in swap_windows:
                _, w_s, w_e, bridge_beats = swap_windows[m]
                for b in m_beats:
                    if b < w_s - 1e-6:
                        t1, t2 = _emit_row(b, str(single_event_map[b]), cur_p1_right, eff_style)
                        _append_live_ai_hist(b)
                        _update_last_states(t1, t2, b)

                prev_p1, prev_b1 = last_p1_state
                prev_p2, prev_b2 = last_p2_state
                dt_prev = min(
                    (bridge_beats[0] - prev_b1) if prev_b1 is not None else 99.0,
                    (bridge_beats[0] - prev_b2) if prev_b2 is not None else 99.0,
                )
                next_style_after = phrase_style.get(int(w_e // 4.0) // 4, "UNISON")
                next_p1, next_p2, next_b = _preview_next_tap(w_e, not cur_p1_right, next_style_after)
                dt_next = (next_b - bridge_beats[-1]) if next_b is not None else 99.0

                p1_path, p2_path = cls._pick_swap_paths(
                    len(bridge_beats),
                    cur_p1_right,
                    prev_p1,
                    prev_p2,
                    dt_prev,
                    next_p1,
                    next_p2,
                    dt_next,
                    next_allow_jack=False,
                )
                for step_idx, b_step in enumerate(bridge_beats):
                    p1_map.setdefault(b_step, {})[p1_path[step_idx]] = "1"
                    p2_map.setdefault(b_step, {})[p2_path[step_idx]] = "1"
                    _append_live_ai_hist(b_step)
                _update_last_states({p1_path[-1]}, {p2_path[-1]}, bridge_beats[-1])
                cur_p1_right = not cur_p1_right
                measures_on_side = 0

                for b in m_beats:
                    if b >= w_e - 1e-6:
                        t1, t2 = _emit_row(b, str(single_event_map[b]), cur_p1_right, eff_style)
                        _append_live_ai_hist(b)
                        _update_last_states(t1, t2, b)
                continue

            # Dual-active 10-panel Upper/Lower rail interlocking powered by Co-op Transformer + 2D Viterbi DP
            m_s_b, m_e_b = m * 4.0, (m + 1) * 4.0
            want_interlock = (
                m >= 4
                and m < eff_measures - 2
                and m_role in ("NORMAL", "RAMP", "CLIMAX")
                and style_loc != "UNISON"
                and (m % 4 in (1, 2))
                and (m - last_interlock_m >= (4 if is_kpop_casual else 3))
                and not active_single_map
                and not active_p1_lanes
                and not active_p2_lanes
                and len(m_beats) >= 4
                and len(m_beats) <= 16
                and not any(hb < m_e_b - 1e-6 and tb >= m_s_b - 1e-6 for hb, tb, _ in hold_spans)
            )
            if want_interlock:
                all_single_taps_m = all(
                    len(str(single_event_map[bb])) == 5
                    and str(single_event_map[bb]).count("1") == 1
                    and "2" not in str(single_event_map[bb])
                    and "3" not in str(single_event_map[bb])
                    for bb in m_beats
                )
                if all_single_taps_m:
                    prev_p1_i, prev_b1_i = last_p1_state
                    prev_p2_i, prev_b2_i = last_p2_state
                    next_style_i = phrase_style.get((m + 1) // 4, "POINT_MIRROR")
                    next_p1_i, next_p2_i, next_b_i = _preview_next_tap(m_e_b, cur_p1_right, next_style_i)

                    ai_step_lps: Optional[List[Optional[Tuple[np.ndarray, np.ndarray]]]] = None
                    if coop_adv is not None and coop_c_feats is not None:
                        ai_step_lps = []
                        tmp_h1 = list(ai_live_hist_p1)
                        tmp_h2 = list(ai_live_hist_p2)
                        for bb in m_beats:
                            b_idx = beat_to_idx.get(bb)
                            res_step = (
                                coop_adv.predict_next_pair_logprobs(tmp_h1, tmp_h2, coop_c_feats, b_idx)
                                if b_idx is not None else None
                            )
                            ai_step_lps.append(res_step)
                            if res_step is not None:
                                tmp_h1.append(int(np.argmax(res_step[0])))
                                tmp_h2.append(int(np.argmax(res_step[1])))
                            else:
                                tmp_h1.append(0)
                                tmp_h2.append(0)

                    interlock_res = cls._solve_ai_interlock_segment(
                        seg_beats=m_beats,
                        prev_p1=prev_p1_i,
                        prev_p2=prev_p2_i,
                        prev_beat_p1=prev_b1_i,
                        prev_beat_p2=prev_b2_i,
                        next_p1=next_p1_i,
                        next_p2=next_p2_i,
                        next_beat=next_b_i,
                        p1_start_right=cur_p1_right,
                        p1_upper=(interlock_turn % 2 == 0),
                        ai_step_logprobs=ai_step_lps,
                    )
                    if interlock_res is not None:
                        for bb, (ip1, ip2) in zip(m_beats, interlock_res):
                            p1_map[bb] = {ip1: "1"}
                            p2_map[bb] = {ip2: "1"}
                            _append_live_ai_hist(bb)
                        _update_last_states({interlock_res[-1][0]}, {interlock_res[-1][1]}, m_beats[-1])
                        measures_on_side += 1
                        interlock_turn += 1
                        last_interlock_m = m
                        ai_interlock_count += 1
                        continue

            pre_bridge_states: Dict[float, Tuple[Set[int], Set[int], Optional[float]]] = {}
            for b in m_beats:
                b_ref = max(
                    [tb for tb in (last_p1_state[1], last_p2_state[1]) if tb is not None],
                    default=None,
                )
                pre_bridge_states[b] = (last_p1_state[0], last_p2_state[0], b_ref)
                t1, t2 = _emit_row(b, str(single_event_map[b]), cur_p1_right, eff_style)
                _append_live_ai_hist(b)
                _update_last_states(t1, t2, b)

            measures_on_side += 1

            # Nhịp đổi bên chuẩn Andamiro (6-22 lần/bài, tuyệt đối không đổi chỗ điên cuồng 2 khuôn/lần giữa stream 1/16!):
            # - Bài ngắn/vừa (<= 64 khuôn): mỗi 4 khuôn ở đầu/cuối câu nhạc
            # - Bài dài/Full Song (> 64 khuôn, như Gargoyle 237 khuôn): mỗi 8-12 khuôn tại ranh giới phrase
            if eff_measures > 80:
                cross_min_measures = 10 if is_stamina_song else 8
            elif eff_measures > 56:
                cross_min_measures = 6 if is_stamina_song else 5
            else:
                cross_min_measures = 4 if is_kpop_casual else 3

            next_m = m + 1
            m_end_b = next_m * 4.0
            next_style = phrase_style.get(next_m // 4, "UNISON")
            next_role = measure_roles[next_m] if next_m < len(measure_roles) else "NORMAL"
            is_phrase_boundary = (next_m % 4 == 0) or (eff_measures <= 56)
            if (
                eff_style in ("POINT_MIRROR", "X_MIRROR", "VERTICAL_FLIP")
                and measures_on_side >= cross_min_measures
                and is_phrase_boundary
                and next_m < eff_measures
                and next_style in ("POINT_MIRROR", "X_MIRROR", "VERTICAL_FLIP")
                and next_role not in ("REST", "BREAKDOWN", "WARMUP", "COOLDOWN")
                and not active_single_map
                and not any(hb < m_end_b - 1e-6 and tb >= m_end_b - 1e-6 for hb, tb, _ in hold_spans)
                and len(m_beats) >= 4
            ):
                bridge_beats = m_beats[-4:]
                all_plain_taps = all(
                    len(str(single_event_map[bb])) == 5
                    and str(single_event_map[bb]).count("1") == 1
                    and "2" not in str(single_event_map[bb])
                    and "3" not in str(single_event_map[bb])
                    for bb in bridge_beats
                )
                if all_plain_taps and not any(
                    hb < bridge_beats[0] - 1e-6 and tb >= bridge_beats[0] - 1e-6
                    for hb, tb, _ in hold_spans
                ):
                    b_prev_p1, b_prev_p2, b_prev_t = pre_bridge_states.get(bridge_beats[0], (set(), set(), None))
                    b_next_p1, b_next_p2, b_next_t = _preview_next_tap(m_end_b, not cur_p1_right, next_style)
                    if b_next_t is not None and (b_next_t < (next_m + 1) * 4.0 - 1e-6):
                        bridge_res = cls._solve_seam_bridge(
                            bridge_beats=bridge_beats,
                            prev_p1=b_prev_p1,
                            prev_p2=b_prev_p2,
                            prev_beat=b_prev_t,
                            next_p1=b_next_p1,
                            next_p2=b_next_p2,
                            next_beat=b_next_t,
                            from_right=cur_p1_right,
                            prefer_upper_seam=(seam_swap_idx % 2 == 0),
                        )
                        if bridge_res is not None:
                            for k_idx, b_step in enumerate(bridge_beats):
                                np1_ln, np2_ln = bridge_res[k_idx]
                                p1_map[b_step] = {np1_ln: "1"}
                                p2_map[b_step] = {np2_ln: "1"}
                            _update_last_states({bridge_res[-1][0]}, {bridge_res[-1][1]}, bridge_beats[-1])
                            cur_p1_right = not cur_p1_right
                            measures_on_side = 0
                            seam_swap_idx += 1

        if active_single_map:
            close_beat = max_beat + 1.0
            for lane, (p1_ln, p2_ln) in list(active_single_map.items()):
                if p1_ln is not None:
                    p1_map.setdefault(close_beat, {})[p1_ln] = "3"
                if p2_ln is not None:
                    p2_map.setdefault(close_beat, {})[p2_ln] = "3"

        cls._smooth_stamina_boundaries(p1_map, p2_map)
        overhang_fixes = cls._enforce_shoe_overhang_safety(p1_map, p2_map)
        if log_fn and ai_interlock_count > 0:
            log_fn(f"[CO-OP x2] Generated {ai_interlock_count} dual-active 10-panel interlock measures.")
        if log_fn and overhang_fixes > 0:
            log_fn(f"[CO-OP x2] Shoe-overhang guard relocated {overhang_fixes} adjacent-center step(s).")

        return p1_map, p2_map

    @classmethod
    def _enforce_shoe_overhang_safety(
        cls,
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
    ) -> int:
        """
        Keep adjacent Center panels (P1_C=2, P2_C=7) clear whenever the partner stands sideways
        on the outer wall ({0, 1} = P1_DL+P1_UL or {8, 9} = P2_UR+P2_DR) to prevent shoe collisions.
        """
        all_beats = sorted(set(p1_map.keys()) | set(p2_map.keys()))
        active_p1: Set[int] = set()
        active_p2: Set[int] = set()
        fixes = 0

        def _shift_center_tap(
            partner_row: Dict[int, str],
            partner_active: Set[int],
            wall_lanes: Set[int],
            center_ln: int,
            fallbacks: Tuple[int, ...],
        ) -> bool:
            if partner_row.get(center_ln) != "1":
                return False
            occupied = set(partner_row.keys()) | partner_active | wall_lanes
            for cand in fallbacks:
                if cand not in occupied:
                    del partner_row[center_ln]
                    partner_row[cand] = "1"
                    return True
            return False

        for b in all_beats:
            r1 = p1_map.get(b, {})
            r2 = p2_map.get(b, {})
            for ln, ch in list(r1.items()):
                if ch == "3":
                    active_p1.discard(ln)
            for ln, ch in list(r2.items()):
                if ch == "3":
                    active_p2.discard(ln)

            p1_occ = {ln for ln, ch in r1.items() if ch in ("1", "2")} | active_p1
            p2_occ = {ln for ln, ch in r2.items() if ch in ("1", "2")} | active_p2

            if {0, 1}.issubset(p1_occ) and 2 in r2:
                if _shift_center_tap(r2, active_p2, p1_occ, 2, (3, 4, 5, 6)):
                    fixes += 1
            if {8, 9}.issubset(p1_occ) and 7 in r2:
                if _shift_center_tap(r2, active_p2, p1_occ, 7, (5, 6, 4, 3)):
                    fixes += 1
            if {0, 1}.issubset(p2_occ) and 2 in r1:
                if _shift_center_tap(r1, active_p1, p2_occ, 2, (3, 4, 5, 6)):
                    fixes += 1
            if {8, 9}.issubset(p2_occ) and 7 in r1:
                if _shift_center_tap(r1, active_p1, p2_occ, 7, (5, 6, 4, 3)):
                    fixes += 1

            for ln, ch in r1.items():
                if ch == "2":
                    active_p1.add(ln)
            for ln, ch in r2.items():
                if ch == "2":
                    active_p2.add(ln)

        return fixes

    @classmethod
    def validate_coop(
        cls,
        p1_map: Dict[float, Dict[int, str]],
        p2_map: Dict[float, Dict[int, str]],
    ) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Kiểm định 0 va chạm P1-P2, 0 hở Hold, 0 wide_jump, 0 fast_big_leap & thống kê Co-op x2."""
        errors: List[str] = []
        all_beats = sorted(set(p1_map.keys()) | set(p2_map.keys()))

        collisions = 0
        wide_jumps = 0
        fast_big_leaps = 0
        fast_jacks = 0
        total_notes_p1 = 0
        total_notes_p2 = 0
        active_p1: Dict[int, float] = {}
        active_p2: Dict[int, float] = {}
        prev_tap_state: Dict[str, Optional[Tuple[float, Set[int]]]] = {"P1": None, "P2": None}

        for b in all_beats:
            r1 = p1_map.get(b, {})
            r2 = p2_map.get(b, {})

            p1_stepping = {ln for ln, ch in r1.items() if ch in ("1", "2")} | set(active_p1.keys())
            p2_stepping = {ln for ln, ch in r2.items() if ch in ("1", "2")} | set(active_p2.keys())
            overlap = p1_stepping & p2_stepping
            if overlap:
                collisions += len(overlap)
                errors.append(f"Beat {b}: Va chạm P1 & P2 tại lane {sorted(overlap)}.")

            for player_name, row, active in (("P1", r1, active_p1), ("P2", r2, active_p2)):
                tapped_now: Set[int] = set()
                for lane, ch in sorted(row.items()):
                    if not (0 <= lane <= 9):
                        errors.append(f"Beat {b}: {player_name} lane không hợp lệ ({lane}).")
                        continue
                    if ch not in ("1", "2", "3"):
                        errors.append(f"Beat {b}: {player_name} ký tự nốt không hợp lệ ('{ch}').")
                        continue

                    if ch in ("1", "2"):
                        tapped_now.add(lane)
                        if player_name == "P1":
                            total_notes_p1 += 1
                        else:
                            total_notes_p2 += 1

                    if ch == "2":
                        if lane in active:
                            errors.append(
                                f"Beat {b}: {player_name} hold head trùng tại lane {lane} "
                                f"(đã mở từ beat {active[lane]})."
                            )
                        else:
                            active[lane] = b
                    elif ch == "3":
                        if lane not in active:
                            errors.append(f"Beat {b}: {player_name} orphan hold tail tại lane {lane}.")
                        else:
                            if b <= active[lane]:
                                errors.append(
                                    f"Beat {b}: {player_name} hold tail tại/trước head ({active[lane]})."
                                )
                            del active[lane]

                # Kiểm tra wide_jump (bao gồm cả các lane hold đang giữ đồng thời)
                if tapped_now:
                    simultaneous = tapped_now | set(active.keys())
                    if len(simultaneous) >= 2:
                        sim_list = sorted(simultaneous)
                        max_span = max(
                            cls._dist_2d(sim_list[idx_a], sim_list[idx_b])
                            for idx_a in range(len(sim_list))
                            for idx_b in range(idx_a + 1, len(sim_list))
                        )
                        if max_span > cls._MAX_JUMP_DIST:
                            wide_jumps += 1
                            errors.append(
                                f"Beat {b}: {player_name} wide_jump {sim_list} (span={max_span:.2f} > 2.85)."
                            )

                    prev_st = prev_tap_state[player_name]
                    if prev_st is not None:
                        prev_b, prev_lanes = prev_st
                        dt = b - prev_b
                        if 0.0 < dt <= 0.5 + 1e-6:
                            min_d = min(cls._dist_2d(a, c) for a in prev_lanes for c in tapped_now)
                            if min_d > cls._MAX_JUMP_DIST:
                                fast_big_leaps += 1
                                errors.append(
                                    f"Beat {b}: {player_name} fast_big_leap {sorted(prev_lanes)}->{sorted(tapped_now)} "
                                    f"(dt={dt:.2f}, dist={min_d:.2f} > 2.85)."
                                )
                        if 0.0 < dt <= 0.25 + 1e-6:
                            if prev_lanes & tapped_now:
                                fast_jacks += 1

                        # Kiểm tra chuyển ranh giới pad 1 <-> pad 2 phải đi qua Upper (3 <-> 6) hoặc Lower (4 <-> 5)
                        if 0.0 < dt <= 1.0 + 1e-6:
                            for a in prev_lanes:
                                for c in tapped_now:
                                    if (a < 5 and c >= 5) or (a >= 5 and c < 5):
                                        if (min(a, c), max(a, c)) not in ((3, 6), (4, 5)):
                                            errors.append(
                                                f"Beat {b}: {player_name} đổi pad không hợp lệ ({a} -> {c}). "
                                                f"Chuyển bên chỉ được đi qua Upper (3 <-> 6) hoặc Lower (4 <-> 5)."
                                            )

                    prev_tap_state[player_name] = (b, tapped_now)

        for lane, hb in active_p1.items():
            errors.append(f"P1 lane {lane} có hold head tại beat {hb} chưa đóng.")
        for lane, hb in active_p2.items():
            errors.append(f"P2 lane {lane} có hold head tại beat {hb} chưa đóng.")

        # Thống kê phrase (Unison/Mirror/Side-Switch) & mức độ đi qua lại theo từng khuôn
        swap_count = 0
        unison_phrases = 0
        mirror_phrases = 0
        cross_measures = 0
        same_pad_measures = 0

        if all_beats:
            max_b = all_beats[-1]
            n_measures = int(max_b // 4.0) + 1
            n_phrases = int(max_b // 16.0) + 1

            prev_m_p1_sides: Optional[Set[str]] = None
            for m_idx in range(n_measures):
                m_start_b = m_idx * 4.0
                m_end_b = m_start_b + 4.0
                p1_sides_m: Set[str] = set()
                p2_sides_m: Set[str] = set()
                for b in all_beats:
                    if b < m_start_b - 1e-6 or b >= m_end_b - 1e-6:
                        continue
                    for ln in p1_map.get(b, {}).keys():
                        p1_sides_m.add("L" if ln < 5 else "R")
                    for ln in p2_map.get(b, {}).keys():
                        p2_sides_m.add("L" if ln < 5 else "R")
                if not p1_sides_m and not p2_sides_m:
                    continue

                if len(p1_sides_m) == 2 or len(p2_sides_m) == 2:
                    cross_measures += 1
                elif prev_m_p1_sides and len(prev_m_p1_sides) == 1 and len(p1_sides_m) == 1 and p1_sides_m != prev_m_p1_sides:
                    cross_measures += 1

                if len(p1_sides_m) == 1 and p1_sides_m == p2_sides_m:
                    same_pad_measures += 1
                prev_m_p1_sides = p1_sides_m

            prev_p1_home: Optional[str] = None
            for p_idx in range(n_phrases):
                p_start_b = p_idx * 16.0
                p_first_end_b = p_start_b + 4.0
                p_bridge_b = p_start_b + 12.0
                p_end_b = p_start_b + 16.0

                p1_first_counts = {"L": 0, "R": 0}
                p1_body_counts = {"L": 0, "R": 0}
                bridge_p1_sides: Set[str] = set()
                bridge_p2_sides: Set[str] = set()
                unison_first = 0
                mirror_first = 0
                unison_body = 0
                mirror_body = 0
                has_any_notes = False

                for b in all_beats:
                    if b < p_start_b - 1e-6 or b >= p_end_b - 1e-6:
                        continue
                    r1 = p1_map.get(b, {})
                    r2 = p2_map.get(b, {})
                    if r1 or r2:
                        has_any_notes = True
                    in_first_m = b < p_first_end_b - 1e-6
                    in_last_m = b >= p_bridge_b - 1e-6

                    for ln in r1.keys():
                        side = "L" if ln < 5 else "R"
                        if in_first_m:
                            p1_first_counts[side] += 1
                        if in_last_m:
                            bridge_p1_sides.add(side)
                        else:
                            p1_body_counts[side] += 1
                    for ln in r2.keys():
                        if in_last_m:
                            bridge_p2_sides.add("L" if ln < 5 else "R")

                    if not in_last_m and r1 and r2:
                        l1 = sorted(ln % 5 for ln in r1.keys())
                        l2 = sorted(ln % 5 for ln in r2.keys())
                        if any(x != 2 for x in l1):
                            if l1 == l2:
                                if in_first_m:
                                    unison_first += 1
                                unison_body += 1
                            elif (
                                sorted(4 - x for x in l1) == l2
                                or sorted(cls._POINT_MIRROR_LOCAL[x] for x in l1) == l2
                            ):
                                if in_first_m:
                                    mirror_first += 1
                                mirror_body += 1

                cur_p1_home: Optional[str] = None
                if p1_first_counts["L"] != p1_first_counts["R"]:
                    cur_p1_home = "L" if p1_first_counts["L"] > p1_first_counts["R"] else "R"
                elif p1_body_counts["L"] != p1_body_counts["R"]:
                    cur_p1_home = "L" if p1_body_counts["L"] > p1_body_counts["R"] else "R"

                if prev_p1_home and cur_p1_home and cur_p1_home != prev_p1_home:
                    swap_count += 1
                if cur_p1_home:
                    prev_p1_home = cur_p1_home
                elif len(bridge_p1_sides) == 2 and len(bridge_p2_sides) == 2:
                    swap_count += 1

                u_score = unison_first if (unison_first or mirror_first) else unison_body
                m_score = mirror_first if (unison_first or mirror_first) else mirror_body
                if u_score > 0 or m_score > 0:
                    if m_score > u_score:
                        mirror_phrases += 1
                    else:
                        unison_phrases += 1
                elif has_any_notes:
                    unison_phrases += 1

        stats = {
            "total_notes_p1": total_notes_p1,
            "total_notes_p2": total_notes_p2,
            "collisions": collisions,
            "wide_jumps": wide_jumps,
            "fast_big_leaps": fast_big_leaps,
            "fast_jacks": fast_jacks,
            "swap_count": swap_count,
            "unison_phrases": unison_phrases,
            "mirror_phrases": mirror_phrases,
            "cross_measures": cross_measures,
            "same_pad_measures": same_pad_measures,
        }
        return len(errors) == 0, errors, stats
