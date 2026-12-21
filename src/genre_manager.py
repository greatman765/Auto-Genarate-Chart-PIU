import json
import os
import re
from typing import Tuple, Optional, Any, Dict, Iterable
import numpy as np

from src.app_paths import resource_path


class MusicGenre:
    CHILL_SOFT = "CHILL_SOFT"
    KPOP_VOCAL = "KPOP_VOCAL"
    EXPLOSIVE_EDM = "EXPLOSIVE_EDM"
    AUTO = "AUTO"


GENRE_DESCRIPTIONS = {
    MusicGenre.CHILL_SOFT: "☕ Chill / Nhẹ Nhàng (Êm dịu, nhịp 1/4-1/8 thoáng, nhiều Hold ngân nghỉ, cấm sấy 16th)",
    MusicGenre.KPOP_VOCAL: "🌸 K-Pop / Pop / Vocal (Thanh thoát, bám theo lời ca sĩ, vũ đạo đảo chân, không sấy dồn dập)",
    MusicGenre.EXPLOSIVE_EDM: "🔥 Bùng Nổ / EDM / Hardcore (Sấy 16th liên hoàn, stamina cao, đỉnh cao trào bốc lửa)",
}


class MusicGenreDetector:
    """
    Bộ nhận diện Thể Loại Nhạc thông minh:
    Phân biệt nhạc K-Pop / Pop Vocal (cần rải theo lời hát, vũ đạo, mật độ vừa phải)
    và nhạc Bùng Nổ / EDM / Speedcore (cần sấy 16th bốc lửa, stamina, stream liên hoàn).
    """

    CHILL_KEYWORDS = [
        "chill", "lofi", "lo-fi", "ballad", "acoustic", "piano", "ambient",
        "relax", "slow", "mellow", "soft", "rain", "sleep", "lullaby",
        "nhẹ", "êm", "buồn", "lãng mạn", "du dương", "guitar", "cafe",
        "bossa", "jazz", "r&b", "rnb", "soul", "city pop", "citypop"
    ]

    KPOP_KEYWORDS = [
        "kpop", "k-pop", "idol", "twice", "blackpink", "bts", "newjeans", "ive",
        "aespa", "vocal", "iu", "itzy", "le sserafim",
        "red velvet", "stayc", "gidle", "(g)i-dle", "nct", "seventeen", "exo",
        "karaoke", "nịnh", "stone music", "jyp", "sm town", "hybe", "yg",
        "mamamoo", "shinee", "snsd", "girls' generation", "loona", "kep1er",
        "nmixx", "enhypen", "stray kids", "ateez", "txt", "monsta x", "dreamcatcher",
        "chuu", "sunmi", "taeyeon", "dance-pop", "pop"
    ]

    EDM_KEYWORDS = [
        "speedcore", "hardcore", "death metal", "metal", "extratone", "gargoyle",
        "shub sothoth", "hellfire", "1950", "brain power", "megamix", "usao",
        "kobaryo", "t+pazolite", "camellia", "frums", "xi", "blacklolita",
        "dj", "breakcore", "neurofunk", "dubstep", "schranz", "gabber"
    ]

    @classmethod
    def detect_genre(
        cls,
        song_title: str = "",
        artist: str = "",
        audio_features: Optional[Any] = None,
        bpm: float = 140.0,
        manual_override: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        Xác định thể loại bài hát và lý do.
        Trả về: (genre_id, reason)
        genre_id là 'KPOP_VOCAL' hoặc 'EXPLOSIVE_EDM'
        """
        if manual_override and manual_override in (MusicGenre.CHILL_SOFT, MusicGenre.KPOP_VOCAL, MusicGenre.EXPLOSIVE_EDM):
            return manual_override, f"Người dùng chỉ định thủ công: {GENRE_DESCRIPTIONS.get(manual_override, manual_override)}"

        combined_text = f"{song_title} {artist}".lower()

        def _has_kw(kw: str) -> bool:
            return bool(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", combined_text))

        # 0. Nhận diện từ khóa Chill / Ballad / Acoustic (khớp nguyên từ, tránh nhầm 'rain' trong 'Brain Power'!)
        for kw in cls.CHILL_KEYWORDS:
            if _has_kw(kw):
                return MusicGenre.CHILL_SOFT, f"Phát hiện từ khóa nhạc nhẹ / Chill: '{kw}'"

        # 1. Nhận diện chữ tiếng Hàn (Hangul: \uac00-\ud7a3) -> K-Pop 100%
        if re.search(r'[\uac00-\ud7a3]', f"{song_title} {artist}"):
            return MusicGenre.KPOP_VOCAL, "Phát hiện ký tự tiếng Hàn (Hangul) trong tên bài hát / nghệ sĩ -> Chuẩn K-Pop Vocal"

        # 2. Nhận diện từ khóa EDM / Speedcore
        for kw in cls.EDM_KEYWORDS:
            if _has_kw(kw):
                return MusicGenre.EXPLOSIVE_EDM, f"Phát hiện từ khóa nhạc bùng nổ / Boss song: '{kw}'"

        # 3. Nhận diện từ khóa K-Pop / Pop / Vocal
        for kw in cls.KPOP_KEYWORDS:
            if _has_kw(kw):
                return MusicGenre.KPOP_VOCAL, f"Phát hiện từ khóa K-Pop / Vocal: '{kw}'"

        # 4. Phân tích qua Audio Features (HPSS Percussive Ratio + RMS + BPM) nếu không có từ khóa
        if audio_features is not None:
            rms_arr = getattr(audio_features, "rms_profile", None)
            mean_rms = float(np.mean(rms_arr)) if rms_arr is not None and len(rms_arr) > 0 else 0.5
            perc_arr = getattr(audio_features, "perc_rms_profile", None)
            mean_perc = float(np.mean(perc_arr)) if perc_arr is not None and len(perc_arr) > 0 else 0.5
            pr_arr = getattr(audio_features, "percussive_ratio_profile", None)
            mean_perc_ratio = float(np.mean(pr_arr)) if pr_arr is not None and len(pr_arr) > 0 else 0.5

            # Nhạc giàu giai điệu/vocal nhưng trống cực nhẹ (HPSS perc_ratio < 0.33) -> Chill / Ballad / Nhẹ Nhàng
            if mean_perc_ratio < 0.33 and bpm < 148.0:
                return MusicGenre.CHILL_SOFT, f"Phân tích HPSS giàu giai điệu, ít trống (tỷ lệ trống {mean_perc_ratio:.2f}, BPM {bpm:.1f}) -> Chill / Nhẹ Nhàng"
            # Nhạc chậm & nhẹ (BPM < 132, năng lượng trống thấp) -> Chill / Nhẹ Nhàng
            if bpm < 132.0 and (mean_rms < 0.42 or mean_perc < 0.35):
                return MusicGenre.CHILL_SOFT, f"Nhịp chậm & êm (BPM {bpm:.1f}, RMS {mean_rms:.2f}) -> Chill / Nhẹ Nhàng"
            # Nhạc BPM vừa phải (< 155 BPM) thường là Pop / K-Pop
            if bpm < 155.0 and mean_rms < 0.65:
                return MusicGenre.KPOP_VOCAL, f"Tiết tấu Pop/Dance vừa phải (BPM {bpm:.1f} < 155, năng lượng êm) -> K-Pop / Pop Vocal"
            elif bpm >= 170.0:
                return MusicGenre.EXPLOSIVE_EDM, f"Tiết tấu tốc độ cao (BPM {bpm:.1f} >= 170) -> Nhạc Bùng Nổ / EDM"

        return MusicGenre.EXPLOSIVE_EDM, "Mặc định phong cách Bùng Nổ / EDM"

    @classmethod
    def is_stamina_boss_song(
        cls,
        measure_drives,
        measure_rms,
        bpm: float,
        selected_meter: int,
        music_genre: str = MusicGenre.EXPLOSIVE_EDM,
        chart_mode: str = "single",
    ) -> bool:
        """Phân biệt bài Boss Stamina (nhịp trống/synth dồn cao liên tục -> hợp marathon stream)
        với các bài EDM thường / Vocal / Pop (có verse, drop, breakdown rõ rệt).
        Không áp dụng máy móc pipeline marathon cho các bài không phải stamina.
        Ở chế độ Co-op x2 (vô hiệu chọn level Single), vẫn đánh giá độ dồn audio để chạy Co-op stamina nếu là bài Boss."""
        mode = str(chart_mode or "single").lower().strip()
        if music_genre in (MusicGenre.KPOP_VOCAL, MusicGenre.CHILL_SOFT):
            return False
        if mode != "coop_x2" and selected_meter < 21:
            return False
        if not measure_drives:
            return False
        drives = [float(d) for d in measure_drives]
        high_ratio = sum(1 for d in drives if d >= 0.72) / max(1, len(drives))
        sorted_d = sorted(drives)
        median_d = sorted_d[len(sorted_d) // 2]
        return (high_ratio >= 0.52 and median_d >= 0.72) or (bpm >= 175.0 and high_ratio >= 0.40)


class KPopLayoutPolicy:
    """
    Chính sách biên đạo bước nhảy chuyên biệt cho thể loại K-Pop / Pop Vocal (Chuẩn PIU Arcade):
    - Tiết chế mật độ nốt: Giảm ~35-40% so với nhạc bùng nổ để người chơi nghe rõ giọng hát ca sĩ.
    - Cấu trúc:
      + Intro/Verse: 100% nhịp 1/4 và 8th groove + nốt Hold ngân nga, cấm sấy 16th dồn dập.
      + Pre-chorus: Dẫn nhịp Syncopated (giật theo melody).
      + Chorus (Điệp khúc): Nhịp 8th sôi động điểm xuyết burst 16th ngắn (3-7 nốt) tại nhịp trống dồn.
      + Dance Break (nếu có): Đảo chân vũ đạo (Twist), dậm nhịp Drop dứt khoát.
    - Tuyệt đối cấm spam nốt chùm 3 nút.
    """

    # Target NPS chuẩn cho các bài K-Pop / Pop Dance trong PIU (S8 đến S23 — tăng đều liên tục từng cấp)
    KPOP_TARGET_NPS: Dict[str, float] = {
        "S8": 1.7, "S9": 2.1, "S10": 2.6, "S11": 3.1, "S12": 3.6, "S13": 4.1, "S14": 4.6,
        "S15": 5.1,  # Nhịp 8th thanh thoát + khuôn full 1/16 đầu tiên vào Điệp khúc
        "S16": 5.8,  # 8th groove + đảo chân twist + stream 16-24 nốt đúng chuẩn S16!
        "S17": 6.4,  # Syncopated bắt melody + twist vũ đạo + stream 24-32 nốt
        "S18": 7.1,  # Điệp khúc giật nốt + dance break 16th & Bracket dứt khoát
        "S19": 7.8,  # Cao trào K-Pop S19: twist 90-180° + Bracket + drop dồn
        "S20": 8.5,  # Chuyên gia S20: stream 16th dài xuyên RAMP & CLIMAX + Bracket
        "S21": 9.2,  # Boss S21: stamina 16th + Bracket + HoldStream
        "S22": 9.9,  # Boss Nặng S22: marathon 16th dày + Bracket liên hoàn
        "S23": 10.6, # Quỷ / Stamina S23: tốc độ tối đa xuyên suốt bài
    }

    @classmethod
    def get_target_nps(cls, level_str: str, default_nps: float) -> float:
        return cls.KPOP_TARGET_NPS.get(level_str, default_nps * 0.80)

    @classmethod
    def get_max_k16(cls, role: str, meter: int) -> int:
        """
        Giới hạn số nửa khuôn 1/16 trong 1 phrase 4 khuôn (8 nửa khuôn),
        phân cấp tuyến tính rõ ràng từ S8 -> S23 (không gộp bẹp S19-S23!).
        """
        if role in ("BREAKDOWN", "REST", "ENDING"):
            return 0
        if role == "WARMUP":
            if meter >= 23: return 2
            if meter >= 21: return 1
            return 0
        elif role == "RAMP":
            if meter >= 23: return 5
            if meter >= 22: return 4
            if meter >= 21: return 3
            if meter >= 20: return 4
            if meter >= 18: return 3
            if meter >= 16: return 2
            if meter >= 15: return 1
            return 0  # S14 trở xuống: Verse/Pre-chorus đi groove 1/8 + jump nhấn sạch sẽ
        elif role == "CLIMAX":
            if meter >= 22: return 6
            if meter >= 20: return 5
            if meter >= 18: return 5
            if meter >= 16: return 4
            if meter >= 15: return 3
            if meter == 14: return 2
            if meter == 13: return 1
            return 0
        return 0

    @classmethod
    def get_preferred_categories(cls, role: str) -> list:
        """Ưu tiên các skill chuẩn K-Pop (vũ đạo, ngân hold, nhịp chân)"""
        if role == "WARMUP":
            return ["Runs", "Holds", "Twists"]
        elif role == "BREAKDOWN":
            return ["Holds", "Runs"]
        elif role == "CLIMAX":
            return ["Twists", "Runs", "Jumps", "Holds"]
        return ["Runs", "Twists", "Holds"]


class ChillLayoutPolicy:
    """
    Chính sách biên đạo chuyên biệt cho nhạc Chill / Ballad / Acoustic / Nhẹ Nhàng:
    - Cấm tuyệt đối sấy 1/16 và các mẫu Jack/Bracket căng thẳng.
    - Mật độ dịu nhẹ (~50-60% so với EDM), ưu tiên nhịp 1/4 thoáng, 1/8 mềm mại và Hold ngân nghỉ.
    - Cuối mỗi câu 4 khuôn thường ngân 1 cây Hold hồi sức để bám theo cảm xúc giai điệu.
    """

    CHILL_TARGET_NPS: Dict[str, float] = {
        "S8": 1.6, "S9": 2.0, "S10": 2.5, "S11": 3.0, "S12": 3.4,
        "S13": 3.8, "S14": 4.1, "S15": 4.4, "S16": 4.7, "S17": 5.0,
        "S18": 5.3, "S19": 5.6, "S20": 5.9, "S21": 6.2, "S22": 6.6, "S23": 7.0,
    }

    @classmethod
    def get_target_nps(cls, level_str: str, default_nps: float) -> float:
        return cls.CHILL_TARGET_NPS.get(level_str, min(default_nps * 0.55, 4.5))

    @classmethod
    def get_max_k16(cls, role: str, meter: int) -> int:
        return 0  # Nhạc Chill tuyệt đối không sấy 1/16!


class SkillFocus:
    """
    5 Nhóm Chuyên Kỹ Năng chuẩn Pump It Up RISE (SKILL UP):
    Cho phép người dùng chọn hướng biên đạo theo đúng cảm nhận bài nhạc.
    """
    MIX = "MIX"
    RUN_STAIR = "RUN_STAIR"
    DRILL_JACK = "DRILL_JACK"
    BRACKET_JUMP = "BRACKET_JUMP"
    LONGNOTE = "LONGNOTE"
    TWIST = "TWIST"

    ALL = (MIX, RUN_STAIR, DRILL_JACK, BRACKET_JUMP, LONGNOTE, TWIST)
    SELECTABLE = (RUN_STAIR, DRILL_JACK, BRACKET_JUMP, LONGNOTE, TWIST)

    @classmethod
    def _norm_single(cls, token: str) -> str:
        raw = str(token or "").upper().strip()
        if raw in cls.ALL:
            return raw
        if "RUN" in raw or "STAIR" in raw:
            return cls.RUN_STAIR
        if "DRILL" in raw or "JACK" in raw:
            return cls.DRILL_JACK
        if "BRACKET" in raw or "JUMP" in raw:
            return cls.BRACKET_JUMP
        if "LONG" in raw or "HOLD" in raw:
            return cls.LONGNOTE
        if "TWIST" in raw or "CROSS" in raw:
            return cls.TWIST
        return cls.MIX

    @classmethod
    def parse_combo(cls, value: Optional[Any]) -> Tuple[str, ...]:
        """
        Tách chuỗi/danh sách kết hợp nhiều skill (vd: 'RUN_STAIR+BRACKET_JUMP' hoặc ['DRILL_JACK', 'LONGNOTE']).
        Trả về tuple chuẩn hóa theo thứ tự cố định (rỗng = MIX mặc định).
        """
        if value is None:
            return ()
        if isinstance(value, (list, tuple, set)):
            tokens = [str(x) for x in value]
        else:
            raw = str(value).strip()
            if not raw or raw.upper() == cls.MIX:
                return ()
            tokens = [t for t in re.split(r"[+,|/;]+", raw) if t.strip()]
        found = []
        for tok in tokens:
            n = cls._norm_single(tok)
            if n in cls.SELECTABLE and n not in found:
                found.append(n)
        # Giữ thứ tự chuẩn ổn định
        return tuple(k for k in cls.SELECTABLE if k in found)

    @classmethod
    def normalize(cls, value: Optional[Any]) -> str:
        """Chuẩn hóa về chuỗi lưu config: 'MIX' hoặc 'RUN_STAIR+BRACKET_JUMP'."""
        combo = cls.parse_combo(value)
        if not combo:
            return cls.MIX
        return "+".join(combo)

    @classmethod
    def build_combo_profile(cls, value: Optional[Any]) -> Dict[str, Any]:
        """
        Tổng hợp cấu hình kỹ năng kết hợp (1–4 skill, hoặc rỗng = MIX).
        Nguyên tắc biên đạo: Intro/Verse/Breakdown đi chân tự nhiên chuẩn MIX;
        tới đoạn PRE_DROP & CLIMAX (Drop) mới bung hết toàn bộ các skill đã chọn!
        """
        combo = cls.parse_combo(value)
        if not combo:
            base = dict(SKILL_FOCUS_PROFILES[cls.MIX])
            base["skills"] = ()
            base["is_mix"] = True
            base["key"] = cls.MIX
            base["folder_tag"] = ""
            return base

        if len(combo) == 1:
            k = combo[0]
            base = dict(SKILL_FOCUS_PROFILES[k])
            base["skills"] = combo
            base["is_mix"] = False
            base["key"] = k
            short_map = {
                cls.RUN_STAIR: "RUN",
                cls.DRILL_JACK: "DRILL",
                cls.BRACKET_JUMP: "BRACKET",
                cls.LONGNOTE: "LONGNOTE",
                cls.TWIST: "TWIST",
            }
            base["folder_tag"] = "_" + short_map[k]
            return base

        # Kết hợp >= 2 skill: hợp nhất thế mạnh của từng skill cho đoạn Drop!
        short_badge = {
            cls.RUN_STAIR: "RUN",
            cls.DRILL_JACK: "DRILL",
            cls.BRACKET_JUMP: "BRACKET",
            cls.LONGNOTE: "LONG",
            cls.TWIST: "TWIST",
        }
        short_tag = {
            cls.RUN_STAIR: "RUN",
            cls.DRILL_JACK: "DRILL",
            cls.BRACKET_JUMP: "BRK",
            cls.LONGNOTE: "LN",
            cls.TWIST: "TW",
        }
        profs = [SKILL_FOCUS_PROFILES[k] for k in combo]
        p0 = profs[0]
        p1 = profs[1]

        # Phối hợp motif cho các câu 4 khuôn trong Drop (xoay vòng mượt giữa các skill đã chọn!)
        motif_map = {
            cls.RUN_STAIR: ("STAIRCASE", "SMOOTH_TWIST"),
            cls.DRILL_JACK: ("DRILL_FLOW", "DRILL_FLOW"),
            cls.BRACKET_JUMP: ("SMOOTH_TWIST", "CENTER_FLOW"),
            cls.LONGNOTE: ("SMOOTH_TWIST", "STAIRCASE"),
            cls.TWIST: ("DEEP_TWIST", "DEEP_TWIST"),
        }
        drop_motifs = []
        for idx_m in range(4):
            sk = combo[idx_m % len(combo)]
            drop_motifs.append(motif_map[sk][(idx_m // len(combo)) % 2])

        cats_climax = []
        for pr in profs:
            for c in pr["preferred_cats_climax"]:
                if c not in cats_climax:
                    cats_climax.append(c)

        has_brk = cls.BRACKET_JUMP in combo
        has_ln = cls.LONGNOTE in combo
        has_drl = cls.DRILL_JACK in combo
        has_run = cls.RUN_STAIR in combo
        has_tw = cls.TWIST in combo

        return {
            "skills": combo,
            "is_mix": False,
            "key": "+".join(combo),
            "badge": " + ".join(short_badge[k] for k in combo),
            "folder_tag": "_" + "_".join(short_tag[k] for k in combo),
            "accent_rgb": p0["accent_rgb"],
            "secondary_rgb": p1["accent_rgb"],
            "jump_mult": 1.70 if has_brk else (0.60 if ((has_run or has_tw) and not has_drl) else 0.95),
            "bracket_min_meter": 16 if has_brk else 18,
            "in_stream_bracket": bool(has_brk),
            "hold_mult": 2.00 if has_ln else 0.80,
            "longnote_bar_ratio": (0.48 if len(combo) == 2 else 0.36) if has_ln else 0.08,
            "run_cap_mult": 1.20 if (has_run or has_tw) else 1.00,
            "drill_bias": 1.35 if has_drl else 0.0,
            "allow_controlled_jack": bool(has_drl),
            "preferred_cats_climax": cats_climax,
            "preferred_cats_ramp": list(SKILL_FOCUS_PROFILES[cls.MIX]["preferred_cats_ramp"]),
            "motif_climax": tuple(drop_motifs),
            "motif_ramp": SKILL_FOCUS_PROFILES[cls.MIX]["motif_ramp"],
        }


SKILL_FOCUS_PROFILES: Dict[str, Dict[str, Any]] = {
    SkillFocus.MIX: {
        "display_en": "Mix (Balanced)",
        "display_vi": "Mix (Cân bằng chuẩn AM)",
        "badge": "MIX",
        "accent_rgb": (139, 92, 246),      # Neon Violet
        "secondary_rgb": (56, 189, 248),   # Cyan
        "jump_mult": 1.00,
        "bracket_min_meter": 18,
        "in_stream_bracket": True,
        "hold_mult": 1.00,
        "longnote_bar_ratio": 0.12,        # 1 vùng Imagination Hold-Run điểm nhấn
        "run_cap_mult": 1.00,
        "drill_bias": 0.0,
        "allow_controlled_jack": False,
        "preferred_cats_climax": ["Twists", "Stairs", "Drills", "Brackets", "Runs"],
        "preferred_cats_ramp": ["Runs", "Stairs", "Twists", "Holds"],
        "motif_climax": ("STAIRCASE", "SMOOTH_TWIST", "DRILL_FLOW", "SMOOTH_TWIST"),
        "motif_ramp": ("CENTER_FLOW", "STAIRCASE", "CENTER_FLOW", "SMOOTH_TWIST"),
    },
    SkillFocus.RUN_STAIR: {
        "display_en": "Run & Stair",
        "display_vi": "Run & Stair (Chạy chân / Lướt thang)",
        "badge": "RUN & STAIR",
        "accent_rgb": (14, 165, 233),      # Electric Sky Blue
        "secondary_rgb": (34, 211, 238),   # Bright Cyan
        "jump_mult": 0.48,
        "bracket_min_meter": 20,
        "in_stream_bracket": False,
        "hold_mult": 0.65,
        "longnote_bar_ratio": 0.06,
        "run_cap_mult": 1.25,
        "drill_bias": -0.6,
        "allow_controlled_jack": False,
        "preferred_cats_climax": ["Stairs", "Runs", "Twists"],
        "preferred_cats_ramp": ["Stairs", "Runs", "Twists"],
        "motif_climax": ("STAIRCASE", "SMOOTH_TWIST", "STAIRCASE", "SMOOTH_TWIST"),
        "motif_ramp": ("STAIRCASE", "CENTER_FLOW", "STAIRCASE", "SMOOTH_TWIST"),
    },
    SkillFocus.DRILL_JACK: {
        "display_en": "Drill & Jack",
        "display_vi": "Drill & Jack (Đá chân / Dập nhịp)",
        "badge": "DRILL & JACK",
        "accent_rgb": (236, 72, 153),      # Hot Arcade Pink/Magenta (giống tab RISE!)
        "secondary_rgb": (244, 63, 94),    # Crimson
        "jump_mult": 0.85,
        "bracket_min_meter": 19,
        "in_stream_bracket": False,
        "hold_mult": 0.65,
        "longnote_bar_ratio": 0.05,
        "run_cap_mult": 1.05,
        "drill_bias": 1.45,
        "allow_controlled_jack": True,
        "preferred_cats_climax": ["Drills", "Jacks", "Runs", "Twists"],
        "preferred_cats_ramp": ["Drills", "Jacks", "Runs"],
        "motif_climax": ("DRILL_FLOW", "DRILL_FLOW", "SMOOTH_TWIST", "DRILL_FLOW"),
        "motif_ramp": ("DRILL_FLOW", "CENTER_FLOW", "DRILL_FLOW", "STAIRCASE"),
    },
    SkillFocus.BRACKET_JUMP: {
        "display_en": "Bracket & Jump",
        "display_vi": "Bracket & Jump (Kẹp 2 nút / Nhảy)",
        "badge": "BRACKET & JUMP",
        "accent_rgb": (245, 158, 11),      # Arcade Gold / Amber
        "secondary_rgb": (249, 115, 22),   # Blaze Orange
        "jump_mult": 1.85,
        "bracket_min_meter": 16,
        "in_stream_bracket": True,
        "hold_mult": 0.85,
        "longnote_bar_ratio": 0.08,
        "run_cap_mult": 0.85,
        "drill_bias": -0.2,
        "allow_controlled_jack": False,
        "preferred_cats_climax": ["Brackets", "Jumps", "Twists", "Runs"],
        "preferred_cats_ramp": ["Jumps", "Brackets", "Twists", "Runs"],
        "motif_climax": ("SMOOTH_TWIST", "CENTER_FLOW", "STAIRCASE", "SMOOTH_TWIST"),
        "motif_ramp": ("CENTER_FLOW", "SMOOTH_TWIST", "CENTER_FLOW", "STAIRCASE"),
    },
    SkillFocus.LONGNOTE: {
        "display_en": "Longnote",
        "display_vi": "Longnote (Cây Hold nối chân)",
        "badge": "LONGNOTE",
        "accent_rgb": (16, 185, 129),      # Neon Emerald
        "secondary_rgb": (52, 211, 153),   # Mint Glow
        "jump_mult": 0.72,
        "bracket_min_meter": 19,
        "in_stream_bracket": False,
        "hold_mult": 2.20,
        "longnote_bar_ratio": 0.45,        # Nhiều đoạn Hold-Run nối chân kiểu Imagination!
        "run_cap_mult": 0.85,
        "drill_bias": -0.4,
        "allow_controlled_jack": False,
        "preferred_cats_climax": ["HoldStreams", "Holds", "Twists", "Runs"],
        "preferred_cats_ramp": ["Holds", "HoldStreams", "Twists", "Runs"],
        "motif_climax": ("SMOOTH_TWIST", "STAIRCASE", "SMOOTH_TWIST", "CENTER_FLOW"),
        "motif_ramp": ("SMOOTH_TWIST", "CENTER_FLOW", "STAIRCASE", "SMOOTH_TWIST"),
    },
    SkillFocus.TWIST: {
        "display_en": "Twist",
        "display_vi": "Twist (Vắt chéo / Xoay hông)",
        "badge": "TWIST",
        "accent_rgb": (168, 85, 247),      # Electric Purple
        "secondary_rgb": (217, 70, 239),   # Neon Fuchsia
        "jump_mult": 0.52,
        "bracket_min_meter": 19,
        "in_stream_bracket": False,
        "hold_mult": 0.70,
        "longnote_bar_ratio": 0.06,
        "run_cap_mult": 1.20,
        "drill_bias": -0.7,
        "allow_controlled_jack": False,
        "preferred_cats_climax": ["Twists", "Stairs", "Runs"],
        "preferred_cats_ramp": ["Twists", "Stairs", "Runs"],
        "motif_climax": ("DEEP_TWIST", "DEEP_TWIST", "SMOOTH_TWIST", "DEEP_TWIST"),
        "motif_ramp": ("SMOOTH_TWIST", "STAIRCASE", "SMOOTH_TWIST", "CENTER_FLOW"),
    },
}


_RISE_DNA_CACHE: Optional[Dict[str, Any]] = None


def load_rise_skill_dna() -> Dict[str, Any]:
    """Nạp ngân hàng DNA 4 kỹ năng chính hãng Pump It Up RISE (trích từ 48 chart gốc PumpSanity)."""
    global _RISE_DNA_CACHE
    if _RISE_DNA_CACHE is not None:
        return _RISE_DNA_CACHE
    dna_path = resource_path("assets", "config", "piu_rise_skill_dna.json")
    try:
        if os.path.isfile(dna_path):
            with open(dna_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("skills"), dict):
                _RISE_DNA_CACHE = data
                return _RISE_DNA_CACHE
    except Exception:
        pass
    _RISE_DNA_CACHE = {"skills": {}}
    return _RISE_DNA_CACHE


def get_rise_trigram_bonus(active_skills: Iterable[str], prev2: int, prev1: int, cand_lane: int) -> float:
    """
    Trả về điểm thưởng (số âm càng nhỏ càng tốt cho FootSolver cost) từ xác suất Markov 3-bước thật
    của các bài PIU RISE SKILL UP thuộc nhóm kỹ năng đang chọn.
    """
    skills = [s for s in active_skills if s in SkillFocus.SELECTABLE]
    if not skills:
        return 0.0
    bank = load_rise_skill_dna().get("skills", {})
    key = f"{prev2}-{prev1}-{cand_lane}"
    best_p = 0.0
    for sk in skills:
        p = float((bank.get(sk, {}).get("trigram_probs") or {}).get(key, 0.0))
        if p > best_p:
            best_p = p
    if best_p <= 0.22:
        return 0.0
    # Chuẩn hóa điểm thưởng mượt: p=0.35 -> -0.45, p=0.60 -> -1.35, p=0.90 -> -2.40
    return -min(2.4, (best_p - 0.22) * 3.5)


def get_rise_pair_bonus(active_skills: Iterable[str], pair: Tuple[int, int]) -> float:
    """Trả về điểm thưởng cho cặp 2 nút (Bracket/Jump) theo phân bố thật của các bài PIU RISE."""
    skills = [s for s in active_skills if s in SkillFocus.SELECTABLE]
    if not skills:
        return 0.0
    bank = load_rise_skill_dna().get("skills", {})
    a, b = (pair[0], pair[1]) if pair[0] <= pair[1] else (pair[1], pair[0])
    key = f"{a}-{b}"
    best_p = 0.0
    for sk in skills:
        p = float((bank.get(sk, {}).get("pair_probs") or {}).get(key, 0.0))
        if p > best_p:
            best_p = p
    if best_p <= 0.08:
        return 0.0
    return -min(1.8, (best_p - 0.08) * 9.0)


def get_rise_drill_pair_bonus(active_skills: Iterable[str], lane_a: int, lane_b: int) -> float:
    """Điểm thưởng cho cặp đá Drill 2 nút theo đúng thứ hạng cặp Drill thật của PIU RISE DRILL & JACK."""
    if SkillFocus.DRILL_JACK not in active_skills or lane_a == lane_b:
        return 0.0
    bank = load_rise_skill_dna().get("skills", {})
    a, b = (lane_a, lane_b) if lane_a < lane_b else (lane_b, lane_a)
    p = float((bank.get(SkillFocus.DRILL_JACK, {}).get("drill_pair_probs") or {}).get(f"{a}-{b}", 0.0))
    if p <= 0.06:
        return 0.0
    return -min(1.5, (p - 0.06) * 10.0)


# ═══════════════════════════════════════════════════════════════════════════════
#  BỘ ĐIỀU PHỐI KỸ THUẬT THEO 4 DẢI BPM (TRÍCH XUẤT TỪ 4.783 CHART CHÍNH HÃNG ANDAMIRO)
#  - LOW_TECH    (< 146 BPM) : bù tốc độ chậm bằng Twist sâu 1/16, Bracket dày, Mini-Jack 1/8
#  - MID_ARCADE  (146–175.9) : dải chuẩn vàng Arcade, uốn lượn đủ 5 nút, Twist + Staircase + Stream 1/16
#  - HIGH_BOSS   (176–208.9) : khóa thẳng người (FORWARD) khi chạy 1/16, dồn vào Bracket-Stream & Pivot Drill
#  - HYPER_SPEED (>= 209 BPM): chống spam "chart quỷ" — đẩy Twist/Bracket Drill về 1/8, burst 1/16 gọn + Hold hồi sức
# ═══════════════════════════════════════════════════════════════════════════════

_BPM_BAND_DNA_CACHE: Optional[Dict[str, Any]] = None


def load_bpm_band_dna() -> Dict[str, Any]:
    """Nạp thống kê thực nghiệm 4.783 chart pump-single chính hãng Andamiro theo 4 dải BPM (100% offline)."""
    global _BPM_BAND_DNA_CACHE
    if _BPM_BAND_DNA_CACHE is not None:
        return _BPM_BAND_DNA_CACHE
    path = resource_path("assets", "config", "piu_bpm_band_dna.json")
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get("profiles"), dict):
                _BPM_BAND_DNA_CACHE = data
                return _BPM_BAND_DNA_CACHE
    except Exception:
        pass
    _BPM_BAND_DNA_CACHE = {"profiles": {}, "trigrams_top24": {}}
    return _BPM_BAND_DNA_CACHE


class BPMBandPolicy:
    LOW_TECH = "LOW_TECH"
    MID_ARCADE = "MID_ARCADE"
    HIGH_BOSS = "HIGH_BOSS"
    HYPER_SPEED = "HYPER_SPEED"

    @classmethod
    def classify_band(cls, bpm: float) -> str:
        b = float(bpm or 150.0)
        if b < 146.0:
            return cls.LOW_TECH
        if b < 176.0:
            return cls.MID_ARCADE
        if b < 209.0:
            return cls.HIGH_BOSS
        return cls.HYPER_SPEED

    @staticmethod
    def tier_key(selected_meter: int) -> str:
        m = int(selected_meter)
        if m <= 12:
            return "S8_12"
        if m <= 15:
            return "S13_15"
        if m <= 18:
            return "S16_18"
        if m <= 20:
            return "S19_20"
        return "S21_23"

    @classmethod
    def get_policy(cls, bpm: float, selected_meter: int) -> Dict[str, Any]:
        band = cls.classify_band(bpm)
        tier = cls.tier_key(selected_meter)
        m = int(selected_meter)
        dna = load_bpm_band_dna()
        emp = (dna.get("profiles") or {}).get(f"{band}__{tier}", {})

        if band == cls.LOW_TECH:
            # < 146 BPM: 1/16 chậm (>103ms/bước) -> tăng mật độ kỹ thuật, mở Twist sâu trên 1/16 + Bracket dày + Mini-Jack
            nps_scale = 1.07 if m >= 16 else 1.03
            allow_16_verse = (m >= 13)
            allow_16_drop = (m >= 13)
            warmup_delta = 0
            ramp_delta = 1 if m >= 16 else 0
            twist_16_bias = -0.70
            prefer_twist_motif = (m >= 15)
            bracket_dens_mult = 1.24
            allow_mini_jack = True
            hold_sust_scale = 1.02
            badge = f"LOW_TECH (<146 BPM -> Twist sâu 1/16 + Bracket dày)"
        elif band == cls.MID_ARCADE:
            # 146–175 BPM: dải chuẩn vàng Arcade -> cân bằng Twist, Staircase 5 nút, Hold-Walk & Stream 1/16 dài
            nps_scale = 1.00
            allow_16_verse = (m >= 13)
            allow_16_drop = (m >= 13)
            warmup_delta = 0
            ramp_delta = 0
            twist_16_bias = 0.0
            prefer_twist_motif = False
            bracket_dens_mult = 1.02
            allow_mini_jack = True
            hold_sust_scale = 1.00
            badge = f"MID_ARCADE (146-175 BPM -> Chuẩn Arcade 5 nút + Twist & Stream)"
        elif band == cls.HIGH_BOSS:
            # 176–208 BPM: 1/16 gắt (72-85ms) -> khóa người hướng thẳng trên 1/16, giảm 1/16 ở S13-15, dồn Bracket-Stream ở S20+
            nps_scale = 0.94 if m >= 21 else (0.96 if m >= 16 else 0.98)
            allow_16_verse = (m >= 15)   # S13-14 ở 180-205 BPM chỉ mở burst 1/16 ngắn trong Drop (chuẩn 5% 16th Andamiro!)
            allow_16_drop = (m >= 13)
            warmup_delta = -1 if m >= 16 else 0
            ramp_delta = -2 if m >= 15 else -1
            twist_16_bias = 1.35         # Phạt xoắn hông gắt trên các nốt 1/16 liên hoàn (<85ms), giữ dáng FORWARD mượt!
            prefer_twist_motif = False
            bracket_dens_mult = 1.08
            allow_mini_jack = True
            hold_sust_scale = 0.90
            badge = f"HIGH_BOSS (176-208 BPM -> Khóa thẳng 1/16 + Bracket-Stream & Pivot Drill)"
        else:
            # >= 209 BPM (HYPER_SPEED): 1/16 <= 70ms -> cấm 1/16 ở S8-S14 (0% trong 4.783 chart thật!), Verse về 1/8 Groove,
            # cấm Twist trên 1/16, cấm Mini-Jack, hạ Bracket Drill/Stream về 1/8 + tăng Hold hồi sức chống spam quá sức!
            nps_scale = 0.91 if m >= 21 else (0.89 if m >= 16 else 0.93)
            allow_16_verse = (m >= 16)
            allow_16_drop = (m >= 15)    # S8-S14 ở >=209 BPM hoàn toàn không rải 1/16 (1/8 đã đạt ~7.3 NPS!)
            warmup_delta = -1 if m >= 21 else (-2 if m >= 16 else -1)
            ramp_delta = -1 if m >= 21 else (-2 if m >= 15 else -1)
            twist_16_bias = 2.85
            prefer_twist_motif = False
            bracket_dens_mult = 1.12
            allow_mini_jack = False
            hold_sust_scale = 0.82
            badge = f"HYPER_SPEED (>=209 BPM -> Groove 1/8 + Burst 1/16 thẳng gọn + Hold hồi sức)"

        return {
            "band": band,
            "tier": tier,
            "badge": badge,
            "nps_scale": nps_scale,
            "allow_16_verse": allow_16_verse,
            "allow_16_drop": allow_16_drop,
            "warmup_delta": warmup_delta,
            "ramp_delta": ramp_delta,
            "twist_16_bias": twist_16_bias,
            "prefer_twist_motif": prefer_twist_motif,
            "bracket_dens_mult": bracket_dens_mult,
            "allow_mini_jack": allow_mini_jack,
            "hold_sust_scale": hold_sust_scale,
            "empirical": emp,
        }


def get_bpm_band_trigram_bonus(band: str, prev2: int, prev1: int, cand_lane: int) -> float:
    """Điểm thưởng nhẹ từ top 24 chuỗi 3 bước phổ biến nhất của Andamiro ở đúng dải BPM đang chạy."""
    tg_map = (load_bpm_band_dna().get("trigrams_top24") or {}).get(band) or {}
    p = float(tg_map.get(f"{prev2}-{prev1}-{cand_lane}", 0.0))
    if p <= 0.015:
        return 0.0
    return -min(0.85, (p - 0.015) * 18.0)


def get_bpm_band_pair_bonus(band: str, selected_meter: int, pair: Tuple[int, int]) -> float:
    """Điểm thưởng cặp 2 nút (Bracket/Jump) theo thống kê thật của Andamiro ở cặp (BPM Band, Level Tier)."""
    tier = BPMBandPolicy.tier_key(selected_meter)
    prof = ((load_bpm_band_dna().get("profiles") or {}).get(f"{band}__{tier}")) or {}
    top_pairs = prof.get("top_pairs") or {}
    a, b = (pair[0], pair[1]) if pair[0] <= pair[1] else (pair[1], pair[0])
    p = float(top_pairs.get(f"{a}-{b}", 0.0))
    if p <= 0.08:
        return 0.0
    return -min(0.95, (p - 0.08) * 5.5)
