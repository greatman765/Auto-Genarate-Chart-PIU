"""
Kho tri thức Stepmaking Pump It Up Single (5-panel: 0=DL, 1=UL, 2=C, 3=UR, 4=DR).
Tổng hợp chuẩn Phoenix/XX & lý thuyết thiết kế chart cộng đồng (Flow, Twist, Bracket, Run, Hold)
để dùng chung cho cả AI Director/Judge (Online) và PatternSelector/Planner (Offline).
"""

import os
import json
import functools
from typing import Dict, Any, Tuple, FrozenSet

_KNOWLEDGE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "config", "piu_singles_knowledge.json")
)

# 4 cặp panel chạm góc qua nút tâm (2=⏹) hợp giải phẫu bàn chân chuẩn thảm Pump It Up thật:
# (DL+C, UL+C, C+UR, C+DR). Cặp cùng cột dọc (0,1) và (3,4) có tấm inox ~28cm ở giữa -> KHÔNG phải Bracket 1 chân!
_DEFAULT_ANATOMICAL_BRACKETS: FrozenSet[Tuple[int, int]] = frozenset({
    (0, 2), (1, 2), (2, 3), (2, 4)
})


@functools.lru_cache(maxsize=1)
def load_piu_knowledge() -> Dict[str, Any]:
    """Nạp file JSON tri thức PIU Singles từ assets/config."""
    try:
        with open(_KNOWLEDGE_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@functools.lru_cache(maxsize=1)
def _anatomical_bracket_set() -> FrozenSet[Tuple[int, int]]:
    data = load_piu_knowledge()
    pairs = data.get("anatomical_brackets", [])
    result = set()
    for pair in pairs:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = int(pair[0]), int(pair[1])
            result.add((min(a, b), max(a, b)))
    return frozenset(result) if result else _DEFAULT_ANATOMICAL_BRACKETS


def is_anatomical_bracket(lane_a: int, lane_b: int) -> bool:
    """Kiểm tra 2 panel có kẹp được bằng 1 bàn chân (gót-mũi hoặc cạnh giày) hay không."""
    if lane_a == lane_b:
        return False
    pair = (min(int(lane_a), int(lane_b)), max(int(lane_a), int(lane_b)))
    return pair in _anatomical_bracket_set()


def get_tier_profile(meter: int) -> Dict[str, Any]:
    """Trả về hồ sơ kỹ thuật & giới hạn công thái học chuẩn cho cấp độ S{meter}."""
    m = max(1, int(meter))
    data = load_piu_knowledge()
    for tier in data.get("difficulty_tiers", []):
        if int(tier.get("min_meter", 1)) <= m <= int(tier.get("max_meter", 26)):
            return tier
    return {
        "min_meter": 18,
        "max_meter": 19,
        "tier_name": "Expert (S18-S19)",
        "max_subdivision": "1/16",
        "allow_16th_stream": True,
        "allow_crossovers": True,
        "allow_twists": True,
        "allow_brackets": m >= 13,
        "allow_footswitches": m >= 16,
        "allow_jacks": m >= 10,
        "max_consecutive_stream_measures": 4,
        "guidelines": [],
    }


def build_ai_knowledge_block(meter: int, for_judge: bool = False) -> str:
    """
    Sinh đoạn hướng dẫn chuyên môn PIU Singles chuẩn quốc tế theo đúng cấp độ S{meter}
    để nhúng vào prompt của AI Maker hoặc AI Judge.
    """
    tier = get_tier_profile(meter)
    tier_name = tier.get("tier_name", f"S{meter}")
    tier_rules = "\n   - ".join(tier.get("guidelines", []))
    data = load_piu_knowledge()
    anti = "\n   - ".join(data.get("anti_patterns", []))

    role_header = (
        f"CHUẨN THẨM ĐỊNH STEPMAKER PIU SINGLE CẤP ĐỘ {tier_name}:"
        if for_judge
        else f"KIẾN THỨC STEPMAKER PIU SINGLE CHUẨN QUỐC TẾ CHO CẤP ĐỘ {tier_name}:"
    )

    lines = [
        role_header,
        f"1. Đặc thù kỹ thuật cấp S{meter} (max_subdivision={tier.get('max_subdivision', '1/16')}, "
        f"brackets={'CÓ' if tier.get('allow_brackets') else 'CẤM'}, "
        f"footswitch={'CÓ' if tier.get('allow_footswitches') else 'CẤM'}, "
        f"max_stream_liên_tục={tier.get('max_consecutive_stream_measures', 4)} measures):",
    ]
    if tier_rules:
        lines.append(f"   - {tier_rules}")

    lines.append("2. Kỹ thuật tạo Flow & Choreography chuẩn 5-panel:")
    lines.append("   - M-Run / W-Run & Pendulum: Dẫn dòng chạy zig-zag mượt qua trục Center (panel 2), luân phiên chân L/R tự nhiên.")
    lines.append("   - Neutral Center Bridge: Sau chuỗi Crossover/Half-Twist nghiêng người 1 bên, luôn đi qua panel Center (2) để mở lại hông trước khi đổi hướng.")
    lines.append("   - Tap-Hold & Hold hồi máu: Giữ 1 chân trụ chắc trên panel Hold trong khi chân kia dẫm nhịp thưa ở các panel còn lại; đặt Hold dài trước Drop để hồi Life Gauge.")

    if anti:
        lines.append("3. Các lỗi cấm kỵ (Anti-Patterns) tuyệt đối tránh:")
        lines.append(f"   - {anti}")

    return "\n".join(lines)
