from typing import Optional, Dict, Tuple
from src.pattern_parser import XSanityPattern

class FootFlowValidator:
    def __init__(self):
        self.last_foot: Optional[str] = None

    def clone_state(self) -> Optional[str]:
        return self.last_foot

    def restore_state(self, state: Optional[str]):
        self.last_foot = state

    def evaluate_pattern(
        self,
        pattern: XSanityPattern,
        level: int,
        allow_twists: bool,
        allow_brackets: bool,
        allow_hold_conflicts: bool,
        active_holds: Dict[int, float]
    ) -> Tuple[bool, float, str]:
        is_bracket = "bracket" in pattern.tags or (pattern.feet and 'B' in pattern.feet)
        if is_bracket:
            if not allow_brackets:
                return False, 0.0, "brackets_disabled"
            if not (pattern.feet and 'B' in pattern.feet and "bracket" in pattern.tags):
                return False, 0.0, "bracket_metadata_incomplete"

        is_twist = "twist" in pattern.tags
        if is_twist and not allow_twists:
            return False, 0.0, "twists_disabled"

        is_conflict = "conflict" in pattern.tags
        if is_conflict and not allow_hold_conflicts:
            return False, 0.0, "hold_conflicts_disabled"

        if active_holds:
            for row in pattern.steps:
                for lane_idx, char in enumerate(row):
                    if char in ['1', '2'] and lane_idx in active_holds and not is_conflict:
                        return False, 0.0, "active_hold_collision"

        # 'count' không còn tồn tại trên XSanityPattern: ưu tiên NPS từ .ini,
        # nếu thiếu thì suy ra từ số bước / độ dài (beat).
        raw_nps = getattr(pattern, "nps", None)
        if raw_nps is None:
            raw_nps = len(pattern.steps) / max(pattern.duration_beats, 1e-6)
        score = float(min(12.0, max(0.0, float(raw_nps))))

        if pattern.feet and self.last_foot:
            actionable = [f for f in pattern.feet if f in ['L', 'R']]
            if actionable:
                first_foot = actionable[0]
                if (self.last_foot == 'L' and first_foot == 'R') or (self.last_foot == 'R' and first_foot == 'L'):
                    score *= 1.5
                elif self.last_foot == first_foot and "jack" not in pattern.tags:
                    score *= 0.35

        level_delta = abs(pattern.meter - level)
        score *= max(0.1, 1.0 - (level_delta * 0.12))

        return True, score, "ok"

    def commit_pattern(self, pattern: XSanityPattern):
        if pattern.feet:
            actionable = [f for f in pattern.feet if f in ['L', 'R', 'B']]
            if actionable:
                self.last_foot = actionable[-1]
