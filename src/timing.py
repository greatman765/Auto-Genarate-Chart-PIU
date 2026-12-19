from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class TimingEvent:
    beat: float
    value: float


@dataclass(frozen=True)
class BPMPoint:
    beat: float
    bpm: float
    time: float  # Audio second tại đúng beat này


class PiecewiseTimingMap:
    def __init__(self, offset: float, bpms: List[Tuple[float, float]], raw_tags: Optional[dict] = None):
        """
        offset: Giá trị #OFFSET từ SSC (Convention SSC: beat 0 xảy ra tại audio second = -offset)
        bpms: List các cặp (beat, bpm), ví dụ [(0.0, 150.0), (64.0, 190.0)]
        """
        if not bpms:
            raise ValueError("Danh sách BPMS không được rỗng.")
        
        self.offset: float = float(offset)
        self.raw_tags: dict = raw_tags or {}
        
        # Sắp xếp và chuẩn hóa danh sách BPM
        sorted_bpms = sorted(bpms, key=lambda x: x[0])
        if sorted_bpms[0][0] != 0.0:
            raise ValueError(f"Mốc BPM đầu tiên bắt buộc phải ở beat 0.0 (Hiện tại: {sorted_bpms[0][0]}).")

        # Xây dựng các mốc đoạn cố định để tính toán chính xác
        self.points: List[BPMPoint] = []
        curr_time = -self.offset
        
        for i, (b, bpm_val) in enumerate(sorted_bpms):
            if bpm_val <= 0:
                raise ValueError(f"BPM tại beat {b} không hợp lệ ({bpm_val} <= 0).")
            if i == 0:
                self.points.append(BPMPoint(beat=b, bpm=bpm_val, time=curr_time))
            else:
                prev = self.points[-1]
                delta_b = b - prev.beat
                span_sec = delta_b * (60.0 / prev.bpm)
                curr_time += span_sec
                self.points.append(BPMPoint(beat=b, bpm=bpm_val, time=curr_time))

    def beat_to_time(self, beat: float) -> float:
        if beat <= self.points[0].beat:
            delta = beat - self.points[0].beat
            return self.points[0].time + delta * (60.0 / self.points[0].bpm)

        for i in range(len(self.points) - 1):
            p_curr = self.points[i]
            p_next = self.points[i + 1]
            if p_curr.beat <= beat < p_next.beat:
                delta = beat - p_curr.beat
                return p_curr.time + delta * (60.0 / p_curr.bpm)

        # Vượt qua mốc BPM cuối cùng
        last = self.points[-1]
        delta = beat - last.beat
        return last.time + delta * (60.0 / last.bpm)

    def time_to_beat(self, time_sec: float) -> float:
        if time_sec <= self.points[0].time:
            delta_t = time_sec - self.points[0].time
            return self.points[0].beat + delta_t * (self.points[0].bpm / 60.0)

        for i in range(len(self.points) - 1):
            p_curr = self.points[i]
            p_next = self.points[i + 1]
            if p_curr.time <= time_sec < p_next.time:
                delta_t = time_sec - p_curr.time
                return p_curr.beat + delta_t * (p_curr.bpm / 60.0)

        last = self.points[-1]
        delta_t = time_sec - last.time
        return last.beat + delta_t * (last.bpm / 60.0)

    def get_bpm_at_beat(self, beat: float) -> float:
        for i in range(len(self.points) - 1):
            if self.points[i].beat <= beat < self.points[i + 1].beat:
                return self.points[i].bpm
        return self.points[-1].bpm

    def get_boundary_beats(self) -> List[float]:
        return [p.beat for p in self.points]

    def get_max_safe_beats_until_boundary(self, current_beat: float) -> float:
        for p in self.points:
            if p.beat > current_beat:
                return p.beat - current_beat
        return float("inf")

    @classmethod
    def from_manual_checkpoints(cls, checkpoints: List[Tuple[float, float]], first_downbeat_time: float) -> "PiecewiseTimingMap":
        if not checkpoints:
            raise ValueError("Checkpoints không được để trống.")
        
        sorted_cp = sorted(checkpoints, key=lambda x: x[0])
        offset = -first_downbeat_time

        bpms = [(0.0, sorted_cp[0][1])]
        curr_b = 0.0

        for i in range(len(sorted_cp) - 1):
            t_curr, bpm_curr = sorted_cp[i]
            t_next, bpm_next = sorted_cp[i + 1]
            delta_sec = t_next - max(t_curr, first_downbeat_time)
            if delta_sec < 0:
                continue
            delta_beat = delta_sec * (bpm_curr / 60.0)
            curr_b += delta_beat
            bpms.append((curr_b, bpm_next))

        return cls(offset=offset, bpms=bpms)