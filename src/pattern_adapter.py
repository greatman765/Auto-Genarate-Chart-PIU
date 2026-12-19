from dataclasses import dataclass
from typing import List, Optional, Tuple
from src.pattern_parser import XSanityPattern


MIRROR_MAP = {
    0: 4,  # DL <-> DR
    1: 3,  # UL <-> UR
    2: 2,  # C  <-> C
    3: 1,  # UR <-> UL
    4: 0   # DR <-> DL
}


@dataclass
class AdaptedPattern:
    name: str
    category: str
    meter: int
    grid: str
    duration_beats: float
    rows: List[str]
    tags: List[str]
    feet: Optional[str]
    is_closed_hold: bool
    has_holds: bool
    has_jumps: bool
    has_brackets: bool
    fingerprint: str
    mirror_fingerprint: str
    nps: Optional[float] = None
    source_pack: Optional[str] = None
    source_meter: Optional[int] = None

    @staticmethod
    def compute_fingerprints(rows: List[str]) -> Tuple[str, str]:
        norm_rows = []
        mirror_rows = []
        for r in rows:
            norm_rows.append(r)
            m_r = ["0"] * 5
            for idx, ch in enumerate(r):
                if ch != '0':
                    m_r[MIRROR_MAP[idx]] = ch
            mirror_rows.append("".join(m_r))
        return "|".join(norm_rows), "|".join(mirror_rows)

    @classmethod
    def from_xsanity(cls, p: XSanityPattern) -> "AdaptedPattern":
        has_holds = any('2' in r or '3' in r for r in p.steps)
        has_jumps = any(sum(1 for c in r if c in ('1', '2')) >= 2 for r in p.steps)
        has_brackets = "bracket" in p.tags or (p.feet is not None and "B" in p.feet)

        is_closed_hold = True
        if has_holds:
            active = set()
            for r in p.steps:
                for idx, c in enumerate(r):
                    if c == '2':
                        active.add(idx)
                    elif c == '3':
                        active.discard(idx)
            if len(active) > 0:
                is_closed_hold = False

        fp, m_fp = cls.compute_fingerprints(p.steps)

        # Metadata that tu extractor (PatternParser da doc field NPS tu Phase 1).
        tags = list(p.tags)
        source_pack: Optional[str] = None
        source_meter: Optional[int] = None
        for tag in tags:
            if tag.startswith("pack="):
                source_pack = tag.split("=", 1)[1]
            elif tag.startswith("meter="):
                try:
                    source_meter = int(float(tag.split("=", 1)[1]))
                except ValueError:
                    pass
        if source_meter is None:
            source_meter = int(round(p.meter))

        # Phân loại chuẩn xác theo tên nhóm và tags thực tế
        cat = "Runs"
        name_lower = p.name.lower()
        tags_set = set(tags)
        if "bracket" in name_lower or "bracket" in tags_set:
            cat = "Brackets"
        elif "drill" in name_lower or "drill" in tags_set:
            cat = "Drills"
        elif "jack" in name_lower or "jack" in tags_set:
            cat = "Jacks"
        elif "holdstream" in name_lower or "hold_stream" in tags_set or "hold-stream" in name_lower:
            cat = "HoldStreams"
        elif "twist" in name_lower or "twist" in tags_set or "cross" in tags_set:
            cat = "Twists"
        elif "jump" in name_lower or "jump" in tags_set:
            cat = "Jumps"
        elif "hold" in name_lower or "holds" in tags_set or "conflict" in tags_set:
            cat = "Holds"
        elif "stair" in name_lower or "stair" in tags_set:
            cat = "Stairs"

        # Run phan loai theo grid, GIU cat="Runs" de khong pha gui.py:493-500.
        if cat == "Runs":
            if p.grid == "1/16" and "run16" not in tags:
                tags.append("run16")
            elif p.grid == "1/8" and "run8" not in tags:
                tags.append("run8")

        return cls(
            name=p.name,
            category=cat,
            meter=int(round(p.meter)),
            grid=p.grid,
            duration_beats=p.duration_beats,
            rows=p.steps,
            tags=tags,
            feet=p.feet,
            is_closed_hold=is_closed_hold,
            has_holds=has_holds,
            has_jumps=has_jumps,
            has_brackets=has_brackets,
            fingerprint=fp,
            mirror_fingerprint=m_fp,
            nps=p.nps,
            source_pack=source_pack,
            source_meter=source_meter
        )

    def mirrored(self) -> "AdaptedPattern":
        """Tạo bản lật gương Trái <-> Phải (DL<->DR, UL<->UR, C<->C) để khớp thuận chân vào."""
        m_rows = []
        for r in self.rows:
            m_r = ["0"] * 5
            for idx, ch in enumerate(r):
                if ch != '0':
                    m_r[MIRROR_MAP[idx]] = ch
            m_rows.append("".join(m_r))

        m_feet = None
        if self.feet:
            swap_f = {"L": "R", "R": "L"}
            m_feet = "".join(swap_f.get(ch, ch) for ch in self.feet)

        return AdaptedPattern(
            name=f"{self.name}_M",
            category=self.category,
            meter=self.meter,
            grid=self.grid,
            duration_beats=self.duration_beats,
            rows=m_rows,
            tags=list(self.tags),
            feet=m_feet,
            is_closed_hold=self.is_closed_hold,
            has_holds=self.has_holds,
            has_jumps=self.has_jumps,
            has_brackets=self.has_brackets,
            fingerprint=self.mirror_fingerprint,
            mirror_fingerprint=self.fingerprint,
            nps=self.nps,
            source_pack=self.source_pack,
            source_meter=self.source_meter
        )