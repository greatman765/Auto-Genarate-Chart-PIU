from dataclasses import dataclass, field
from enum import Enum
from typing import Set, Dict, Optional, List, Tuple


class BodyOrientation(Enum):
    FORWARD = "FORWARD"
    LEFT_SIDE = "LEFT_SIDE"
    RIGHT_SIDE = "RIGHT_SIDE"
    LEFT_CROSS = "LEFT_CROSS"
    RIGHT_CROSS = "RIGHT_CROSS"
    UNKNOWN = "UNKNOWN"


class MovementFamily(Enum):
    FORWARD_RUN = "FORWARD_RUN"
    STAIRS = "STAIRS"
    SIDE_ROCKING = "SIDE_ROCKING"
    TECHNICAL_TWIST = "TECHNICAL_TWIST"
    BRACKET_ACCENT = "BRACKET_ACCENT"
    RECOVERY_STEP = "RECOVERY_STEP"
    UNKNOWN = "UNKNOWN"


@dataclass
class FootPosition:
    occupied_lanes: Set[int] = field(default_factory=set)
    primary_lane: Optional[int] = None
    holding_lanes: Set[int] = field(default_factory=set)

    def clone(self) -> "FootPosition":
        return FootPosition(
            occupied_lanes=set(self.occupied_lanes),
            primary_lane=self.primary_lane,
            holding_lanes=set(self.holding_lanes)
        )


@dataclass
class LoadTracker:
    accumulated_load: float = 0.0
    recent_burst_beats: float = 0.0
    last_event_time: float = 0.0
    recovery_rate_per_sec: float = 1.2
    max_load_threshold: float = 10.0

    def clone(self) -> "LoadTracker":
        return LoadTracker(
            accumulated_load=self.accumulated_load,
            recent_burst_beats=self.recent_burst_beats,
            last_event_time=self.last_event_time,
            recovery_rate_per_sec=self.recovery_rate_per_sec,
            max_load_threshold=self.max_load_threshold
        )

    def update(self, current_time: float, added_cost: float, delta_beats: float) -> None:
        if self.last_event_time > 0.0 and current_time > self.last_event_time:
            dt = current_time - self.last_event_time
            self.accumulated_load = max(0.0, self.accumulated_load - self.recovery_rate_per_sec * dt)
        self.accumulated_load += added_cost
        self.last_event_time = current_time
        if added_cost > 1.0:
            self.recent_burst_beats += delta_beats
        else:
            self.recent_burst_beats = max(0.0, self.recent_burst_beats - delta_beats)


@dataclass
class FootTraceEvent:
    beat: float
    time_sec: float
    row: str
    left_assigned: List[int]
    right_assigned: List[int]
    active_holds: Dict[int, str]
    orientation_before: str
    orientation_after: str
    transition_cost: float
    accumulated_load_after: float
    movement_family: str
    pattern_name: str
    notes_or_reasons: str = ""


@dataclass
class FootState:
    left_foot: FootPosition = field(default_factory=FootPosition)
    right_foot: FootPosition = field(default_factory=FootPosition)
    body_facing: BodyOrientation = BodyOrientation.FORWARD
    active_holds: Dict[int, str] = field(default_factory=dict)
    previous_event_beat: float = -1.0
    previous_event_time: float = -1.0
    previous_action: Optional[str] = None
    load_tracker: LoadTracker = field(default_factory=LoadTracker)
    recent_fingerprints: List[str] = field(default_factory=list)
    recent_families: List[str] = field(default_factory=list)
    # Lưu trạng thái chân đơn active gần nhất (foot, lanes, time_sec) xuyên qua hàng trống "00000" — khớp 100% ChartValidator
    last_active_single: Optional[Tuple[str, Tuple[int, ...], float]] = None

    def clone(self) -> "FootState":
        return FootState(
            left_foot=self.left_foot.clone(),
            right_foot=self.right_foot.clone(),
            body_facing=self.body_facing,
            active_holds=dict(self.active_holds),
            previous_event_beat=self.previous_event_beat,
            previous_event_time=self.previous_event_time,
            previous_action=self.previous_action,
            load_tracker=self.load_tracker.clone(),
            recent_fingerprints=list(self.recent_fingerprints),
            recent_families=list(self.recent_families),
            last_active_single=self.last_active_single,
        )

    def reset_initial(self, initial_time: float = 0.0) -> None:
        self.left_foot = FootPosition(occupied_lanes={0}, primary_lane=0)
        self.right_foot = FootPosition(occupied_lanes={4}, primary_lane=4)
        self.body_facing = BodyOrientation.FORWARD
        self.active_holds.clear()
        self.previous_event_beat = -1.0
        self.previous_event_time = initial_time
        self.previous_action = None
        self.last_active_single = None
        self.load_tracker = LoadTracker(last_event_time=initial_time)
        self.recent_fingerprints.clear()
        self.recent_families.clear()