import functools
import json
import math
import os
from typing import Tuple, Optional, Set, List, Dict
from src.app_paths import resource_path
from src.foot_state import FootState, BodyOrientation, MovementFamily, FootTraceEvent
from src.timing import PiecewiseTimingMap


_MATRIX_PATH = resource_path("assets", "config", "foot_transition_matrix.json")


@functools.lru_cache(maxsize=1)
def _load_transition_matrix() -> dict:
    """Nạp ma trận chuyển chân thật (cache module-level).

    Trả {} nếu file không tồn tại để các unit test chạy độc lập không bị crash.
    """
    try:
        with open(_MATRIX_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def transition_grid(delta_beats: float) -> str:
    """Bucket lưới nhịp cho một cặp event liên tiếp (đơn vị: beat)."""
    if delta_beats <= 0.26:
        return "1/16"
    if delta_beats <= 0.51:
        return "1/8"
    if delta_beats <= 1.1:
        return "1/4"
    return "other"


def transition_prob(
    prev_foot, prev_lane, next_foot, next_lane, delta_beats
) -> float:
    """Xác suất chuyển chân thực tế từ ma trận thống kê 4.710 chart sạch.

    Ma trận ``prob`` được chuẩn hóa theo chân (prev_foot -> next_foot);
    prev_lane/next_lane được giữ trong API để các caller trace dùng chung chữ ký
    và có thể mở rộng sau này. Trả 0.05 khi thiếu bucket/khóa.
    """
    matrix = _load_transition_matrix()
    grid = transition_grid(delta_beats)
    cell = matrix.get("by_grid", {}).get(grid, {})
    dist = cell.get("prob", {}).get(str(prev_foot), {})
    try:
        value = float(dist.get(str(next_foot), 0.05))
    except (TypeError, ValueError):
        value = 0.05
    if not 0.0 <= value <= 1.0:
        value = 0.05
    return value


# Tọa độ vật lý 2D thực tế (chuẩn thảm Arcade PIU từ piu-analysis / www.piucenter.com)
# Đơn vị: chuẩn hóa theo bán kính thảm 200mm quanh panel trung tâm (0.0, 0.0)
PANEL_COORDINATES: Dict[int, Tuple[float, float]] = {
    0: (-0.915, -0.580),  # DL (p1,1: x=-183mm, y=-116mm)
    1: (-0.925,  0.530),  # UL (p1,7: x=-185mm, y=+106mm)
    2: ( 0.000,  0.000),  # C  (p1,5: x=0mm, y=0mm)
    3: ( 0.920,  0.530),  # UR (p1,9: x=+184mm, y=+106mm)
    4: ( 0.925, -0.580)   # DR (p1,3: x=+185mm, y=-116mm)
}

# 4 hình Bracket 1 chân vật lý thật trên thảm Pump It Up (chạm góc qua nút tâm 2=⏹).
# Cặp dọc (0,1) [↙+↖] và (3,4) [↗+↘] bị ngăn bởi tấm inox ~28cm -> chỉ được dùng làm Jump 2 chân, TUYỆT ĐỐI KHÔNG kẹp 1 chân!
ALLOWED_BRACKETS: Set[Tuple[int, int]] = {
    (0, 2), (1, 2),  # Chân trái kẹp góc-tâm (↙+⏹, ↖+⏹)
    (2, 3), (2, 4),  # Chân phải kẹp tâm-góc (⏹+↗, ⏹+↘)
}


class FootSolver:
    @staticmethod
    def prolonged_twist_penalty(prior_orientation: BodyOrientation,
                                new_orientation: BodyOrientation) -> float:
        """Phạt nhỏ khi người đã vắt chéo mà bước sau vẫn giữ thế xoắn.

        Không từ chối bước đi — chỉ làm thế xoắn kéo dài kém hấp dẫn hơn
        so với việc trả người về thế FORWARD/SIDE.
        """
        crossed = (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS)
        if prior_orientation in crossed and new_orientation in crossed:
            return 1.5
        return 0.0

    @staticmethod
    def get_distance(lane_a: int, lane_b: int) -> float:
        xa, ya = PANEL_COORDINATES[lane_a]
        xb, yb = PANEL_COORDINATES[lane_b]
        return math.hypot(xb - xa, yb - ya)

    @classmethod
    def evaluate_transition_cost(
        cls,
        foot: str,
        from_lanes: Set[int],
        to_lanes: Set[int],
        delta_t: float,
        is_bracket: bool,
        is_hold_locked: bool
    ) -> Tuple[bool, float, str]:
        if delta_t < 0.0:
            return False, float("inf"), f"Delta_t âm không hợp lệ ({delta_t:.4f}s)"

        if is_hold_locked and from_lanes != to_lanes:
            return False, float("inf"), f"Chân {foot} đang giữ hold, không thể di chuyển sang panel khác."

        if not from_lanes:
            return True, 0.0, "Initial foot placement"

        max_dist = 0.0
        for fl in from_lanes:
            for tl in to_lanes:
                d = cls.get_distance(fl, tl)
                if d > max_dist:
                    max_dist = d

        # Giới hạn tốc độ conservative: chỉ chặn cực đoan (1/32 ở BPM cao vẫn hợp lệ)
        if delta_t < 0.035 and max_dist > 2.0:
            return False, float("inf"), f"Bất khả thi di chuyển {max_dist:.2f} đơn vị trong {delta_t:.4f}s"

        base_cost = max_dist * 1.2
        if is_bracket:
            base_cost += 1.8

        if delta_t > 0.0 and delta_t < 0.12:
            base_cost += (0.12 - delta_t) * 8.0

        return True, base_cost, "Valid transition"

    @classmethod
    def resolve_body_orientation(
        cls,
        left_lanes: Set[int],
        right_lanes: Set[int],
        prior_orientation: BodyOrientation
    ) -> Tuple[BodyOrientation, float]:
        if not left_lanes or not right_lanes:
            return prior_orientation, 0.0

        l_x = sum(PANEL_COORDINATES[l][0] for l in left_lanes) / len(left_lanes)
        r_x = sum(PANEL_COORDINATES[r][0] for r in right_lanes) / len(right_lanes)
        l_y = sum(PANEL_COORDINATES[l][1] for l in left_lanes) / len(left_lanes)
        r_y = sum(PANEL_COORDINATES[r][1] for r in right_lanes) / len(right_lanes)

        new_orientation = BodyOrientation.FORWARD
        penalty = 0.0

        if abs(l_x - r_x) < 0.25:
            if l_y > r_y:
                new_orientation = BodyOrientation.RIGHT_SIDE
            else:
                new_orientation = BodyOrientation.LEFT_SIDE
            penalty = 1.2
        elif l_x > r_x:
            if l_y < r_y:
                new_orientation = BodyOrientation.RIGHT_CROSS
            else:
                new_orientation = BodyOrientation.LEFT_CROSS
            penalty = 2.5
        else:
            new_orientation = BodyOrientation.FORWARD
            penalty = 0.0

        if new_orientation != prior_orientation and new_orientation != BodyOrientation.FORWARD:
            penalty += 1.0

        return new_orientation, penalty

    @classmethod
    def classify_movement_from_trace(
        cls,
        trace_history: List[FootTraceEvent],
        window_size: int = 4
    ) -> MovementFamily:
        if len(trace_history) < 2:
            return MovementFamily.UNKNOWN

        recent = trace_history[-window_size:]
        panels_visited = []
        feet_used = []
        is_bracket_present = False
        is_twist_present = False

        for ev in recent:
            active = ev.left_assigned + ev.right_assigned
            panels_visited.extend(active)
            if ev.left_assigned:
                feet_used.append("L")
            if ev.right_assigned:
                feet_used.append("R")
            if len(ev.left_assigned) > 1 or len(ev.right_assigned) > 1:
                is_bracket_present = True
            if ev.orientation_after in ("LEFT_CROSS", "RIGHT_CROSS"):
                is_twist_present = True

        if is_bracket_present:
            return MovementFamily.BRACKET_ACCENT
        if is_twist_present:
            return MovementFamily.TECHNICAL_TWIST

        # Kiểm tra side rocking quanh DL/UL/C hoặc DR/UR/C
        left_side_cluster = {0, 1, 2}
        right_side_cluster = {2, 3, 4}
        unique_panels = set(panels_visited)

        if len(unique_panels) >= 2 and unique_panels.issubset(left_side_cluster) and 2 in unique_panels:
            if len(recent) >= 4:
                return MovementFamily.SIDE_ROCKING
        if len(unique_panels) >= 2 and unique_panels.issubset(right_side_cluster) and 2 in unique_panels:
            if len(recent) >= 4:
                return MovementFamily.SIDE_ROCKING

        # Kiểm tra Forward Run (có luân phiên chân và bao quát pad)
        alternating = 0
        for i in range(1, len(feet_used)):
            if feet_used[i] != feet_used[i - 1]:
                alternating += 1

        if alternating >= max(1, len(feet_used) - 2) and (0 in unique_panels or 1 in unique_panels) and (3 in unique_panels or 4 in unique_panels):
            return MovementFamily.FORWARD_RUN

        # Kiểm tra Stairs
        if len(panels_visited) >= 4:
            diffs = [panels_visited[i] - panels_visited[i-1] for i in range(1, len(panels_visited))]
            if all(d == 1 for d in diffs) or all(d == -1 for d in diffs):
                return MovementFamily.STAIRS

        # Kiểm tra Recovery Step (ít nốt, cost thấp)
        avg_cost = sum(ev.transition_cost for ev in recent) / len(recent)
        if avg_cost < 1.0:
            return MovementFamily.RECOVERY_STEP

        return MovementFamily.UNKNOWN

    @classmethod
    def solve_row_assignment(
        cls,
        state: FootState,
        row: str,
        beat: float,
        timing_map: PiecewiseTimingMap,
        target_meter: int,
        is_bracket_tagged: bool = False
    ) -> Tuple[bool, Optional[FootState], float, str, List[int], List[int]]:
        current_time = timing_map.beat_to_time(beat)
        prev_time = state.previous_event_time if state.previous_event_time >= 0.0 else current_time
        delta_t = current_time - prev_time if state.previous_event_beat >= 0.0 else 0.25
        delta_beats = beat - state.previous_event_beat if state.previous_event_beat >= 0.0 else 1.0

        if delta_t < -1e-6:
            return False, None, float("inf"), f"Thời gian thực bị lùi tại beat {beat}: delta_t = {delta_t:.4f}s", [], []

        delta_t = max(0.0, delta_t)

        test_state = state.clone()
        active_taps = [i for i, ch in enumerate(row) if ch in ('1', '2')]
        tail_lanes = [i for i, ch in enumerate(row) if ch == '3']

        # CHỐT CHẶN VẬT LÝ: 1 người chơi Single tối đa chỉ dậm được 3 panel
        if len(active_taps) >= 4:
            return False, None, float("inf"), f"Hàng có {len(active_taps)} nút cùng lúc, con người không thể dậm nổi!", [], []

        # 1. Giải phóng Tail
        for tl in tail_lanes:
            if tl not in test_state.active_holds:
                return False, None, float("inf"), f"Orphan hold tail ở lane {tl}", [], []
            owner = test_state.active_holds[tl]
            del test_state.active_holds[tl]
            if owner == "L":
                test_state.left_foot.holding_lanes.discard(tl)
            elif owner == "R":
                test_state.right_foot.holding_lanes.discard(tl)
            elif owner == "B":
                test_state.left_foot.holding_lanes.discard(tl)
                test_state.right_foot.holding_lanes.discard(tl)

        if not active_taps:
            test_state.previous_event_beat = beat
            test_state.previous_event_time = current_time
            test_state.load_tracker.update(current_time, 0.0, delta_beats)
            return True, test_state, 0.0, "Tail/Empty row processed", [], []

        # 2. Xử lý Single Tap (Chấm điểm toàn diện gồm cả hướng hông & chống vắt chéo ngược)
        if len(active_taps) == 1:
            lane = active_taps[0]
            candidates = []
            reject_reasons = []

            def _try_single_foot(foot_tag: str, from_set: Set[int], other_set: Set[int], other_holding: bool):
                ok_f, cost_f, rsn = cls.evaluate_transition_cost(
                    foot_tag, from_set, {lane}, delta_t, False, False
                )
                if not ok_f:
                    reject_reasons.append(rsn)
                    return

                cand_l = {lane} if foot_tag == "L" else other_set
                cand_r = other_set if foot_tag == "L" else {lane}
                new_orient, orient_pen = cls.resolve_body_orientation(cand_l, cand_r, test_state.body_facing)
                is_cross = new_orient in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS)
                # Xoắn chéo kéo dài: phạt nhỏ (không reject) để ưu tiên trả thẳng người.
                orient_pen += cls.prolonged_twist_penalty(test_state.body_facing, new_orient)

                prior_crossed = False
                prior_gap = 0.0
                if test_state.left_foot.occupied_lanes and test_state.right_foot.occupied_lanes:
                    plx = sum(PANEL_COORDINATES[l][0] for l in test_state.left_foot.occupied_lanes) / len(test_state.left_foot.occupied_lanes)
                    prx = sum(PANEL_COORDINATES[r][0] for r in test_state.right_foot.occupied_lanes) / len(test_state.right_foot.occupied_lanes)
                    prior_gap = plx - prx
                    prior_crossed = prior_gap > 0.25

                new_lx = sum(PANEL_COORDINATES[l][0] for l in cand_l) / len(cand_l) if cand_l else 0.0
                new_rx = sum(PANEL_COORDINATES[r][0] for r in cand_r) / len(cand_r) if cand_r else 0.0
                new_gap = new_lx - new_rx
                is_unwinding = bool(cand_l and cand_r and prior_crossed and (new_gap < prior_gap - 0.15))

                if target_meter <= 11 and (is_cross or prior_crossed):
                    reject_reasons.append("Crossover không cho phép ở meter <= 11")
                    return

                if is_cross and not is_unwinding:
                    if target_meter < 13 and (other_holding or row[lane] == '2'):
                        reject_reasons.append("Chặn vắt chéo chân khi đang giữ hoặc bắt đầu Hold ở meter < 13")
                        return
                    if ((foot_tag == "L" and lane == 4) or (foot_tag == "R" and lane == 0)) and delta_t < 0.28:
                        reject_reasons.append("Chặn vắt chéo sâu ra sau gót chân (Back-cross)")
                        return
                    if target_meter < 18 and test_state.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS) and delta_t < 0.30:
                        reject_reasons.append("Chặn xoắn chéo liên tiếp nhiều bước không trả thẳng người")
                        return

                # Ưu tiên nửa pad tự nhiên: Chân Trái {0,1,2}, Chân Phải {2,3,4}
                # Tích hợp nguyên tắc cơ học từ piu-analysis (Max Shen):
                # - Inverted feet small (Front crossover: L sang 3 [UR], R sang 1 [UL]):
                #   Chi phí thấp hơn Double-Step (1.2 thay vì 3.2), giúp cơ thể xoay hông 90° mượt mà.
                # - Inverted feet big (Back crossover: L sang 4 [DR], R sang 0 [DL]): phạt cao (3.2).
                side_pen = 0.0
                is_hold_head = (row[lane] == '2')
                if foot_tag == "L":
                    if lane == 3:
                        side_pen = 1.2 if target_meter >= 10 else 3.2
                    elif lane == 4:
                        side_pen = 9.5 if is_hold_head else 3.2
                elif foot_tag == "R":
                    if lane == 1:
                        side_pen = 1.2 if target_meter >= 10 else 3.2
                    elif lane == 0:
                        side_pen = 9.5 if is_hold_head else 3.2

                # Double-step: vẫn giữ jack cùng ô = 2.4, nhưng nhịp nhanh được phạt
                # THEO ĐỘ HIẾM THỐNG KÊ thay vì hard-code 14.0. Chuyển chân phổ biến
                # trong chart thật (p cao) => phạt nhẹ hơn, nhưng luôn >= 6 - 3 = 3.0
                # nên alternating (alt_pen = 0) vẫn rẻ hơn ở nhịp thường.
                alt_pen = 0.0
                trans_note = ""
                if test_state.previous_action == foot_tag and not other_holding:
                    if lane in from_set:
                        alt_pen = 2.4  # Jack cùng 1 ô (giữ nguyên)
                        trans_note = " [jack_pen=2.40]"
                    else:
                        prev_lane = None
                        if foot_tag == "L":
                            prev_lane = test_state.left_foot.primary_lane
                        else:
                            prev_lane = test_state.right_foot.primary_lane
                        if delta_t < 0.26:
                            base = 6.0 + 4.0 * (0.26 - delta_t) / 0.26
                            p_step = transition_prob(
                                test_state.previous_action, prev_lane,
                                foot_tag, lane, delta_beats
                            )
                            alt_pen = base - min(3.0, 3.0 * p_step)
                            trans_note = (
                                f" [DS alt_pen={alt_pen:.2f} base={base:.2f} "
                                f"p={p_step:.3f} grid={transition_grid(delta_beats)}]"
                            )
                        else:
                            alt_pen = 3.5
                            trans_note = f" [DS alt_pen={alt_pen:.2f} slow]"

                total_c = cost_f + orient_pen + side_pen + alt_pen
                candidates.append((foot_tag, total_c, cost_f + orient_pen, new_orient, trans_note))

            if not test_state.left_foot.holding_lanes:
                _try_single_foot(
                    "L",
                    test_state.left_foot.occupied_lanes,
                    test_state.right_foot.occupied_lanes,
                    bool(test_state.right_foot.holding_lanes)
                )

            if not test_state.right_foot.holding_lanes:
                _try_single_foot(
                    "R",
                    test_state.right_foot.occupied_lanes,
                    test_state.left_foot.occupied_lanes,
                    bool(test_state.left_foot.holding_lanes)
                )

            if not candidates:
                msg = reject_reasons[0] if reject_reasons else f"Cả 2 chân bị khóa hoặc không thể với tới lane {lane}"
                return False, None, float("inf"), msg, [], []

            candidates.sort(key=lambda x: x[1])
            best_foot, _, step_mech_cost, new_orient, best_note = candidates[0]

            if best_foot == "L":
                test_state.left_foot.occupied_lanes = {lane}
                test_state.left_foot.primary_lane = lane
                if row[lane] == '2':
                    test_state.left_foot.holding_lanes.add(lane)
                    test_state.active_holds[lane] = "L"
                test_state.previous_action = "L"
                l_assign, r_assign = [lane], []
            else:
                test_state.right_foot.occupied_lanes = {lane}
                test_state.right_foot.primary_lane = lane
                if row[lane] == '2':
                    test_state.right_foot.holding_lanes.add(lane)
                    test_state.active_holds[lane] = "R"
                test_state.previous_action = "R"
                l_assign, r_assign = [], [lane]

            test_state.body_facing = new_orient
            test_state.previous_event_beat = beat
            test_state.previous_event_time = current_time

            test_state.load_tracker.update(current_time, step_mech_cost, delta_beats)

            return True, test_state, step_mech_cost, f"Single tap legal{best_note}", l_assign, r_assign

        # 3. Xử lý Jump / Bracket (2 panel)
        elif len(active_taps) == 2:
            lane1, lane2 = sorted(active_taps)
            pair = (lane1, lane2)

            # Thử Bracket nếu được tag hoặc meter >= 15 (chuẩn bracket_level_threshold từ piu-analysis)
            # Chỉ kẹp 2 panel bằng 1 chân khi cùng loại nốt (cùng tap '1' hoặc cùng Bracket Hold '2', không gộp Hold+Tap trên 1 chân!)
            same_note_kind = (row[lane1] == row[lane2])
            if same_note_kind and (is_bracket_tagged or target_meter >= 15) and pair in ALLOWED_BRACKETS:
                if pair in [(0, 2), (1, 2)] and not test_state.left_foot.holding_lanes:
                    ok_b, cost_b, _ = cls.evaluate_transition_cost(
                        "L", test_state.left_foot.occupied_lanes, set(pair), delta_t, True, False
                    )
                    if ok_b:
                        test_state.left_foot.occupied_lanes = set(pair)
                        test_state.left_foot.primary_lane = lane1
                        if row[lane1] == '2':
                            test_state.left_foot.holding_lanes.add(lane1)
                            test_state.active_holds[lane1] = "L"
                        if row[lane2] == '2':
                            test_state.left_foot.holding_lanes.add(lane2)
                            test_state.active_holds[lane2] = "L"
                        test_state.previous_action = "BRACKET_L"
                        test_state.previous_event_beat = beat
                        test_state.previous_event_time = current_time
                        test_state.load_tracker.update(current_time, cost_b + 2.0, delta_beats)
                        return True, test_state, cost_b + 2.0, "Bracket Left legal", [lane1, lane2], []

                if pair in [(2, 3), (2, 4)] and not test_state.right_foot.holding_lanes:
                    ok_b, cost_b, _ = cls.evaluate_transition_cost(
                        "R", test_state.right_foot.occupied_lanes, set(pair), delta_t, True, False
                    )
                    if ok_b:
                        test_state.right_foot.occupied_lanes = set(pair)
                        test_state.right_foot.primary_lane = lane2
                        if row[lane1] == '2':
                            test_state.right_foot.holding_lanes.add(lane1)
                            test_state.active_holds[lane1] = "R"
                        if row[lane2] == '2':
                            test_state.right_foot.holding_lanes.add(lane2)
                            test_state.active_holds[lane2] = "R"
                        test_state.previous_action = "BRACKET_R"
                        test_state.previous_event_beat = beat
                        test_state.previous_event_time = current_time
                        test_state.load_tracker.update(current_time, cost_b + 2.0, delta_beats)
                        return True, test_state, cost_b + 2.0, "Bracket Right legal", [], [lane1, lane2]

                # Chuẩn hold_bracket_level_threshold = 19 từ piu-analysis:
                # Cho phép chân tự do kẹp bracket tap khi chân kia đang giữ Hold
                if target_meter >= 19 and row[lane1] == '1' and row[lane2] == '1':
                    if pair in [(2, 3), (2, 4)] and not test_state.left_foot.holding_lanes and test_state.right_foot.holding_lanes:
                        ok_b, cost_b, _ = cls.evaluate_transition_cost(
                            "L", test_state.left_foot.occupied_lanes, set(pair), delta_t, True, False
                        )
                        if ok_b:
                            test_state.left_foot.occupied_lanes = set(pair)
                            test_state.left_foot.primary_lane = lane1
                            test_state.previous_action = "BRACKET_L"
                            test_state.previous_event_beat = beat
                            test_state.previous_event_time = current_time
                            test_state.load_tracker.update(current_time, cost_b + 2.5, delta_beats)
                            return True, test_state, cost_b + 2.5, "Bracket Left hold-cross legal", [lane1, lane2], []

                    if pair in [(0, 2), (1, 2)] and not test_state.right_foot.holding_lanes and test_state.left_foot.holding_lanes:
                        ok_b, cost_b, _ = cls.evaluate_transition_cost(
                            "R", test_state.right_foot.occupied_lanes, set(pair), delta_t, True, False
                        )
                        if ok_b:
                            test_state.right_foot.occupied_lanes = set(pair)
                            test_state.right_foot.primary_lane = lane2
                            test_state.previous_action = "BRACKET_R"
                            test_state.previous_event_beat = beat
                            test_state.previous_event_time = current_time
                            test_state.load_tracker.update(current_time, cost_b + 2.5, delta_beats)
                            return True, test_state, cost_b + 2.5, "Bracket Right hold-cross legal", [], [lane1, lane2]

            # Jump 2 chân thông thường
            if not test_state.left_foot.holding_lanes and not test_state.right_foot.holding_lanes:
                ok_l, cost_l, _ = cls.evaluate_transition_cost(
                    "L", test_state.left_foot.occupied_lanes, {lane1}, delta_t, False, False
                )
                ok_r, cost_r, _ = cls.evaluate_transition_cost(
                    "R", test_state.right_foot.occupied_lanes, {lane2}, delta_t, False, False
                )
                if ok_l and ok_r:
                    new_orient, orient_pen = cls.resolve_body_orientation({lane1}, {lane2}, test_state.body_facing)
                    orient_pen += cls.prolonged_twist_penalty(test_state.body_facing, new_orient)
                    test_state.left_foot.occupied_lanes = {lane1}
                    test_state.left_foot.primary_lane = lane1
                    test_state.right_foot.occupied_lanes = {lane2}
                    test_state.right_foot.primary_lane = lane2
                    if row[lane1] == '2':
                        test_state.left_foot.holding_lanes.add(lane1)
                        test_state.active_holds[lane1] = "L"
                    if row[lane2] == '2':
                        test_state.right_foot.holding_lanes.add(lane2)
                        test_state.active_holds[lane2] = "R"
                    test_state.previous_action = "JUMP"
                    test_state.body_facing = new_orient
                    test_state.previous_event_beat = beat
                    test_state.previous_event_time = current_time

                    total_jump_cost = cost_l + cost_r + orient_pen + 1.5
                    test_state.load_tracker.update(current_time, total_jump_cost, delta_beats)
                    return True, test_state, total_jump_cost, "Jump standard legal", [lane1], [lane2]

            return False, None, float("inf"), f"Không thể giải quyết Jump 2 panel cho lanes {active_taps}", [], []

        # 4. Xử lý Triple Tap (1 chân Bracket + 1 chân Tap)
        elif len(active_taps) == 3:
            if target_meter < 16:
                return False, None, float("inf"), "Triple tap yêu cầu meter >= 16", [], []

            taps_set = set(active_taps)
            candidates_3 = []

            # Thử chân Trái Bracket (cùng loại nốt '1' hoặc '2'), chân Phải Tap/Hold
            left_bracket_pairs = [
                p for p in [(0, 2), (1, 2)]
                if p[0] in taps_set and p[1] in taps_set and row[p[0]] == row[p[1]]
            ]
            for bp in left_bracket_pairs:
                r_lane = list(taps_set - set(bp))[0]
                if r_lane in (2, 3, 4):
                    if not test_state.left_foot.holding_lanes and not test_state.right_foot.holding_lanes:
                        ok_l, cost_l, _ = cls.evaluate_transition_cost(
                            "L", test_state.left_foot.occupied_lanes, set(bp), delta_t, True, False
                        )
                        ok_r, cost_r, _ = cls.evaluate_transition_cost(
                            "R", test_state.right_foot.occupied_lanes, {r_lane}, delta_t, False, False
                        )
                        if ok_l and ok_r:
                            candidates_3.append(("L_BRACKET", cost_l + cost_r, set(bp), {r_lane}))

            # Thử chân Phải Bracket (cùng loại nốt '1' hoặc '2'), chân Trái Tap/Hold
            right_bracket_pairs = [
                p for p in [(2, 3), (2, 4)]
                if p[0] in taps_set and p[1] in taps_set and row[p[0]] == row[p[1]]
            ]
            for bp in right_bracket_pairs:
                l_lane = list(taps_set - set(bp))[0]
                if l_lane in (0, 1, 2):
                    if not test_state.left_foot.holding_lanes and not test_state.right_foot.holding_lanes:
                        ok_l, cost_l, _ = cls.evaluate_transition_cost(
                            "L", test_state.left_foot.occupied_lanes, {l_lane}, delta_t, False, False
                        )
                        ok_r, cost_r, _ = cls.evaluate_transition_cost(
                            "R", test_state.right_foot.occupied_lanes, set(bp), delta_t, True, False
                        )
                        if ok_l and ok_r:
                            candidates_3.append(("R_BRACKET", cost_l + cost_r, {l_lane}, set(bp)))

            # Hỗ trợ 3 nút chụm 1 bên (bên Trái 11100 = {0,1,2}: L={0}, R kẹp (1,2); bên Phải 00111 = {2,3,4}: L kẹp (2,3), R={4})
            if not test_state.left_foot.holding_lanes and not test_state.right_foot.holding_lanes:
                if taps_set == {0, 1, 2} and row[1] == row[2]:
                    ok_l, cost_l, _ = cls.evaluate_transition_cost("L", test_state.left_foot.occupied_lanes, {0}, delta_t, False, False)
                    ok_r, cost_r, _ = cls.evaluate_transition_cost("R", test_state.right_foot.occupied_lanes, {1, 2}, delta_t, True, False)
                    if ok_l and ok_r:
                        candidates_3.append(("SIDE_L3", cost_l + cost_r + 0.5, {0}, {1, 2}))
                elif taps_set == {2, 3, 4} and row[2] == row[3]:
                    ok_l, cost_l, _ = cls.evaluate_transition_cost("L", test_state.left_foot.occupied_lanes, {2, 3}, delta_t, True, False)
                    ok_r, cost_r, _ = cls.evaluate_transition_cost("R", test_state.right_foot.occupied_lanes, {4}, delta_t, False, False)
                    if ok_l and ok_r:
                        candidates_3.append(("SIDE_R3", cost_l + cost_r + 0.5, {2, 3}, {4}))

            if candidates_3:
                candidates_3.sort(key=lambda x: x[1])
                mode, cost_total, final_l, final_r = candidates_3[0]
                new_orient, orient_pen = cls.resolve_body_orientation(final_l, final_r, test_state.body_facing)
                orient_pen += cls.prolonged_twist_penalty(test_state.body_facing, new_orient)

                test_state.left_foot.occupied_lanes = final_l
                test_state.left_foot.primary_lane = min(final_l)
                test_state.right_foot.occupied_lanes = final_r
                test_state.right_foot.primary_lane = max(final_r)
                for ln in final_l:
                    if row[ln] == '2':
                        test_state.left_foot.holding_lanes.add(ln)
                        test_state.active_holds[ln] = "L"
                for ln in final_r:
                    if row[ln] == '2':
                        test_state.right_foot.holding_lanes.add(ln)
                        test_state.active_holds[ln] = "R"
                test_state.previous_action = "JUMP_3PANEL"
                test_state.body_facing = new_orient
                test_state.previous_event_beat = beat
                test_state.previous_event_time = current_time

                total_triple_cost = cost_total + orient_pen + 3.0
                test_state.load_tracker.update(current_time, total_triple_cost, delta_beats)
                return True, test_state, total_triple_cost, "Triple tap legal via Bracket", sorted(list(final_l)), sorted(list(final_r))

            return False, None, float("inf"), f"Không có bracket geometry hợp lệ cho 3 nốt {active_taps}", [], []

        return False, None, float("inf"), f"Số lượng tap cùng lúc không được hỗ trợ: {len(active_taps)}", [], []