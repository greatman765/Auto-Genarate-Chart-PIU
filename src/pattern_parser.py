import os
import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class XSanityPattern:
    name: str
    style: str
    grid: str
    steps: List[str]
    duration_beats: float
    meter: float
    tags: List[str]
    feet: Optional[str]
    nps: Optional[float] = None


class PatternParser:
    GRID_MULTIPLIERS = {
        "1/4": 1.0,
        "1/8": 0.5,
        "1/12": 1.0 / 3.0,
        "1/16": 0.25,
        "1/24": 1.0 / 6.0,
        "1/32": 0.125
    }

    @classmethod
    def parse_ini_file(cls, file_path: str) -> List[XSanityPattern]:
        patterns = []
        if not os.path.exists(file_path):
            return patterns

        current_header = None
        current_data = {}

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(";"):
                    continue

                if line.startswith("[") and line.endswith("]"):
                    if current_header and "Steps" in current_data:
                        pat = cls._build_pattern(current_header, current_data)
                        if pat:
                            patterns.append(pat)
                    current_header = line[1:-1]
                    current_data = {}
                else:
                    if "=" in line:
                        k, v = line.split("=", 1)
                        current_data[k.strip()] = v.strip()

        if current_header and "Steps" in current_data:
            pat = cls._build_pattern(current_header, current_data)
            if pat:
                patterns.append(pat)

        return patterns

    @classmethod
    def _build_pattern(cls, header: str, data: dict) -> Optional[XSanityPattern]:
        steps_raw = data.get("Steps", "")
        if not steps_raw:
            return None

        # Format steps: "X....,.X...,..X.."
        tokens = [s.strip() for s in steps_raw.split(",") if s.strip()]
        if not tokens:
            return None

        # Convert sang format chuẩn PIU: '1' là tap, '2' là hold head, '3' là tail, '0' là trống
        converted_steps = []
        for t in tokens:
            row_chars = []
            for ch in t:
                if ch in ('X', 'x'):
                    row_chars.append('1')
                elif ch in ('H', 'h', '2'):
                    row_chars.append('2')
                elif ch in ('V', 'v', '3'):
                    row_chars.append('3')
                elif ch in ('1',):
                    row_chars.append('1')
                elif ch in ('0', '.', '|'):
                    row_chars.append('0')
                else:
                    row_chars.append('0')
            # Đảm bảo đủ 5 panel
            row_str = "".join(row_chars)
            if len(row_str) < 5:
                row_str = row_str.ljust(5, '0')
            converted_steps.append(row_str[:5])

        grid = data.get("Grid", "1/16")
        step_duration = cls.GRID_MULTIPLIERS.get(grid, 0.25)
        total_beats = len(converted_steps) * step_duration

        meter_val = 15.0
        try:
            meter_val = float(data.get("Meter", 15))
        except ValueError:
            pass

        tags_raw = data.get("Tags", "")
        tags = [t.strip().lower() for t in tags_raw.split(",") if t.strip()]

        feet = data.get("Feet", None)

        nps_val: Optional[float] = None
        try:
            nps_val = float(data.get("NPS"))
        except (ValueError, TypeError):
            nps_val = None

        return XSanityPattern(
            name=header,
            style=data.get("Style", "pump-single"),
            grid=grid,
            steps=converted_steps,
            duration_beats=total_beats,
            meter=meter_val,
            tags=tags,
            feet=feet,
            nps=nps_val
        )