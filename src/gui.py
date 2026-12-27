import os
import re
import shutil
import subprocess
import traceback
import threading
import time
import queue
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from src.app_paths import app_path, resource_path
from src.audio_analysis import AudioAnalyzer
from src.timing import PiecewiseTimingMap
from src.section_planner import SectionPlanner
from src.ml_step_placer import MLStepPlacer
from src.andamiro_brain import AndamiroBrainAdvisor
from src.ddc_engine import DDCBeatSyncGenerator, DDCOnsetPredictor
from src.gemini_director import GeminiChartDirector
from src.ai_director import (
    AI_PROVIDERS, PROVIDER_NAMES, load_all_keys, save_all_keys,
    load_active_provider, direct_chart, refine_directives_with_critique,
)
from src.ai_judge import AIChartJudge, JudgeReviewReport, CritiqueItem
from src.coop_builder import CoopX2Builder
from src.gimmick_planner import GimmickPlanner
from src.ssc_writer import SSCWriter
from src.pattern_selector import PatternSelector, PatternSelectionError
from src.chart_validator import ChartValidator, ChartValidationError
from src.human_dancer_sim import HumanDancerSimulator
from src.foot_solver import FootSolver
from src.foot_state import FootState, FootTraceEvent
from src.report import ReportGenerator
from src.genre_manager import MusicGenreDetector, MusicGenre, SkillFocus, SKILL_FOCUS_PROFILES
import json


@dataclass(frozen=True)
class GenerationJobConfig:
    audio_path: str
    title: str
    artist: str
    step_artist: str
    difficulty: str
    intro_skip_beats: float
    target_bpm: float
    auto_detect_bpm: bool
    manual_offset_str: str
    auto_align_offset: bool
    open_output_folder: bool
    ssc_bpms: Optional[List[tuple]] = None
    use_ai_director: bool = False
    ai_provider: str = "gemini"
    ai_api_key: str = ""
    strict_no_crossover: bool = False
    use_ai_judge: bool = False
    judge_provider: str = "gemini"
    judge_api_key: str = ""
    use_gimmicks: bool = True
    gimmick_level: str = "STANDARD"
    music_genre: str = "AUTO"
    enable_hold_streams: bool = True
    chart_mode: str = "single"
    coop_difficulty_tier: str = "AUTO"
    ddc_beat_snap: bool = True
    beat_sync_mode: str = "DDC"
    skill_focus: str = "MIX"
    detect_multi_bpm: bool = False
    enable_speed_shift: bool = False
    andamiro_marathon: bool = False
    audio_listen_mode: str = "FAST"
    music_follow: bool = False


class PumpChartGenGUI:
    _I18N: Dict[str, Dict[str, Any]] = {
        "en": {
            "lang_label": "Language:",
            "sec_song": " 1. Song ",
            "lbl_audio": "Audio:",
            "btn_browse": "Browse...",
            "lbl_title": "Title:",
            "lbl_artist": "Artist:",
            "lbl_stepartist": "Stepartist:",
            "sec_timing": " 2. Timing ",
            "lbl_bpm": "BPM:",
            "chk_auto_bpm": "Auto BPM",
            "chk_multi_bpm": "Multi-BPM",
            "lbl_offset": "Offset:",
            "chk_auto_offset": "Auto Offset",
            "sec_chart": " 3. Gameplay Settings ",
            "lbl_mode": "Mode:",
            "mode_values": [
                "Pump-Single (S8–S23)",
                "Pump-HalfDouble (HD8–HD24)",
                "Pump-Double (D10–D24)",
                "Co-op x2 (2 Players)",
            ],
            "lbl_genre": "Style:",
            "genre_values": [
                "Auto (From Audio)",
                "Chill / Soft",
                "K-Pop / Pop Dance",
                "EDM / Hardcore",
            ],
            "lbl_skill_focus": "Drop Skills:",
            "skill_chk_labels": ["Run & Stair", "Drill & Jack", "Bracket & Jump", "Longnote", "Twist"],
            "lbl_diff_single": "Difficulty:",
            "lbl_diff_coop": "Co-op Tier:",
            "single_diffs": [
                "S8 (Super Chill)", "S9 (Chill)", "S10 (Easy / Soft)", "S11 (Easy)",
                "S12 (Light Mid)", "S13 (Medium)", "S14 (Medium+)", "S15 (Advanced)",
                "S16 (High)", "S17 (Intense)", "S18 (Hard)", "S19 (Very Hard)",
                "S20 (Expert)", "S21 (Boss)", "S22 (Heavy Boss)", "S23 (Demon / Stamina)",
            ],
            "halfdouble_diffs": [
                "HD8 (Chill)", "HD9 (Easy)", "HD10 (Light Mid)", "HD11 (Mid)",
                "HD12 (Medium)", "HD13 (Medium+)", "HD14 (Advanced)", "HD15 (High)",
                "HD16 (Intense)", "HD17 (Hard)", "HD18 (Very Hard)", "HD19 (Expert)",
                "HD20 (Boss)", "HD21 (Heavy Boss)", "HD22 (Demon)", "HD23 (Super Demon)",
                "HD24 (Overlord)",
            ],
            "double_diffs": [
                "D10 (Easy)", "D11 (Light Mid)", "D12 (Mid)", "D13 (Medium)",
                "D14 (Medium+)", "D15 (Advanced)", "D16 (High)", "D17 (Intense)",
                "D18 (Hard)", "D19 (Very Hard)", "D20 (Expert)", "D21 (Boss)",
                "D22 (Heavy Boss)", "D23 (Demon)", "D24 (Overlord)",
            ],
            "coop_diffs": [
                "Tier 1 - Chill / Easy (~S9)",
                "Tier 2 - Casual / K-Pop (~S12)",
                "Tier 3 - Standard (~S14)",
                "Tier 4 - Hard / EDM (~S16)",
                "Tier 5 - Boss / Stamina (~S18)",
            ],
            "lbl_intro": "Intro Beats:",
            "lbl_gimmick": "Gimmick:",
            "gimmick_values": [
                "Off",
                "Light (Speed / Scroll / Tick)",
                "Standard Andamiro (+ Vanish / Appear)",
                "Heavy (+ Fake / Attack)",
            ],
            "chk_beat_pulse": "Beat Bounce",
            "chk_speed_shift": "Speed Shift",
            "chk_marathon": "Marathon",
            "lbl_beat_sync": "Beat Sync:",
            "beat_sync_values": [
                "Rhythm Beat (Default)",
                "Andamiro Pattern",
                "Hybrid (Rhythm + Andamiro)",
                "Music Flow (Pitch & Melody)",
            ],
            "lbl_listen_mode": "Audio Listen:",
            "listen_mode_values": [
                "Fast",
                "Deep",
            ],
            "btn_gen": "GENERATE CHART",
            "btn_init": "Initializing (0s)...",
            "btn_proc": "Processing ({s}s)...",
            "sec_log": " 4. Log ",
            "btn_preview": "TIMELINE PREVIEW",
            "btn_merge": "MERGE CHARTS (.ssc)",
            "merge_title": "Merge Tested Charts into 1 Song (.ssc)",
            "merge_hint": "Select the tested charts you want to combine into ONE .ssc song (Split Timing auto-preserved):",
            "merge_song_lbl": "Merged Song Name:",
            "merge_btn_add": "Add .ssc...",
            "merge_btn_refresh": "Refresh output/",
            "merge_btn_run": "MERGE SELECTED",
            "merge_err_min": "Please select at least 2 charts (or 1 pack + 1 chart) to merge.",
            "merge_ok_title": "Merge Complete",
            "msg_notice": "Notice",
            "msg_no_preview": "No Preview file yet.",
            "msg_err_title": "Error",
            "msg_err_audio": "Please select a valid audio file.",
            "msg_err_bpm": "Invalid manual BPM value.",
        },
        "vi": {
            "lang_label": "Ngôn ngữ:",
            "sec_song": " 1. Bài Hát ",
            "lbl_audio": "File Nhạc:",
            "btn_browse": "Chọn File...",
            "lbl_title": "Tên Bài:",
            "lbl_artist": "Ca Sĩ:",
            "lbl_stepartist": "Stepartist:",
            "sec_timing": " 2. Timing ",
            "lbl_bpm": "BPM:",
            "chk_auto_bpm": "Tự động BPM",
            "chk_multi_bpm": "Đa BPM",
            "lbl_offset": "Offset:",
            "chk_auto_offset": "Tự động Offset",
            "sec_chart": " 3. Thiết Lập Lối Chơi ",
            "lbl_mode": "Chế Độ:",
            "mode_values": [
                "Pump-Single (S8–S23)",
                "Pump-HalfDouble (HD8–HD24)",
                "Pump-Double (D10–D24)",
                "Co-op x2 (2 Players)",
            ],
            "lbl_genre": "Phong Cách:",
            "genre_values": [
                "Tự Động (Theo Audio)",
                "Chill / Nhẹ Nhàng",
                "K-Pop / Pop Dance",
                "EDM / Hardcore",
            ],
            "lbl_skill_focus": "Skill Drop:",
            "skill_chk_labels": ["Run & Stair", "Drill & Jack", "Bracket & Jump", "Longnote", "Twist"],
            "lbl_diff_single": "Độ Khó:",
            "lbl_diff_coop": "Độ Khó Co-op:",
            "single_diffs": [
                "S8 (Siêu Chill)", "S9 (Chill)", "S10 (Dễ / Êm)", "S11 (Dễ)",
                "S12 (Vừa Nhẹ)", "S13 (Vừa)", "S14 (Khá Nhẹ)", "S15 (Khá)",
                "S16 (Khá Mạnh)", "S17 (Căng)", "S18 (Khó)", "S19 (Rất Khó)",
                "S20 (Chuyên Gia)", "S21 (Boss)", "S22 (Boss Nặng)", "S23 (Quỷ / Stamina)",
            ],
            "halfdouble_diffs": [
                "HD8 (Chill)", "HD9 (Dễ)", "HD10 (Vừa Nhẹ)", "HD11 (Vừa)",
                "HD12 (Khá Nhẹ)", "HD13 (Khá)", "HD14 (Khá Mạnh)", "HD15 (Căng)",
                "HD16 (Khó)", "HD17 (Rất Khó)", "HD18 (Chuyên Gia)", "HD19 (Boss)",
                "HD20 (Boss Nặng)", "HD21 (Siêu Boss)", "HD22 (Quỷ)", "HD23 (Quỷ Vương)",
                "HD24 (Cực Khó)",
            ],
            "double_diffs": [
                "D10 (Dễ)", "D11 (Vừa Nhẹ)", "D12 (Vừa)", "D13 (Khá Nhẹ)",
                "D14 (Khá)", "D15 (Khá Mạnh)", "D16 (Căng)", "D17 (Khó)",
                "D18 (Rất Khó)", "D19 (Chuyên Gia)", "D20 (Boss)", "D21 (Boss Nặng)",
                "D22 (Siêu Boss)", "D23 (Quỷ)", "D24 (Cực Khó)",
            ],
            "coop_diffs": [
                "Cấp 1 - Chill / Dễ (~S9)",
                "Cấp 2 - Vừa / K-Pop (~S12)",
                "Cấp 3 - Khá / Chuẩn (~S14)",
                "Cấp 4 - Khó / EDM (~S16)",
                "Cấp 5 - Quỷ / Boss (~S18)",
            ],
            "lbl_intro": "Intro Beats:",
            "lbl_gimmick": "Gimmick:",
            "gimmick_values": [
                "Tắt",
                "Nhẹ (Speed / Scroll / Tick)",
                "Chuẩn Andamiro (+ Vanish / Appear)",
                "Nặng (+ Fake / Attack)",
            ],
            "chk_beat_pulse": "Nảy theo Beat",
            "chk_speed_shift": "Đổi Tốc Độ",
            "chk_marathon": "Marathon",
            "lbl_beat_sync": "Bắt Beat:",
            "beat_sync_values": [
                "Rhythm Beat (Mặc định)",
                "Mẫu Andamiro",
                "Lai Hybrid (Nhịp + Andamiro)",
                "Music Flow (Bám Giai Điệu)",
            ],
            "lbl_listen_mode": "Nghe Nhạc:",
            "listen_mode_values": [
                "Fast",
                "Deep",
            ],
            "btn_gen": "TẠO CHART",
            "btn_init": "Đang khởi tạo (0s)...",
            "btn_proc": "Đang xử lý ({s}s)...",
            "sec_log": " 4. Nhật Ký ",
            "btn_preview": "TIMELINE PREVIEW",
            "btn_merge": "GỘP CHART (.ssc)",
            "merge_title": "Gộp Nhiều Chart Đã Test Thành 1 Bài (.ssc)",
            "merge_hint": "Tick chọn các chart bạn đã test ưng ý để gộp chung vào 1 file .ssc (tự giữ Split Timing riêng từng chart):",
            "merge_song_lbl": "Tên Bài Sau Khi Gộp:",
            "merge_btn_add": "Thêm file .ssc...",
            "merge_btn_refresh": "Quét lại output/",
            "merge_btn_run": "GỘP CÁC CHART ĐÃ CHỌN",
            "merge_err_min": "Vui lòng chọn ít nhất 2 file .ssc để gộp.",
            "merge_ok_title": "Gộp Thành Công",
            "msg_notice": "Thông báo",
            "msg_no_preview": "Chưa có file Preview.",
            "msg_err_title": "Lỗi",
            "msg_err_audio": "Vui lòng chọn file audio hợp lệ.",
            "msg_err_bpm": "BPM thủ công không hợp lệ.",
        },
    }
    _BTN_GEN_TEXT = "GENERATE CHART"

    def _t(self, key: str) -> Any:
        lang = getattr(self, "lang", "en")
        return self._I18N.get(lang, self._I18N["en"]).get(key, self._I18N["en"].get(key, key))

    @staticmethod
    def map_pattern_category(file_name: str) -> str:
        """Phân loại pattern theo tên file .ini (Pump-Single 5 panel)."""
        name = os.path.basename(str(file_name)).lower()
        rules = (
            ("bracket", "Brackets"),
            ("drill", "Drills"),
            ("jack", "Jacks"),
            ("holdstream", "HoldStreams"),
            ("hold-stream", "HoldStreams"),
            ("twist", "Twists"),
            ("cross", "Twists"),
            ("jump", "Jumps"),
            ("hold", "Holds"),
            ("stair", "Stairs"),
            ("runs", "Runs"),
            ("run", "Runs"),
        )
        for needle, category in rules:
            if needle in name:
                return category
        return "Runs"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Auto Generate Chart PIU")
        self.root.geometry("760x605")
        self.lang = "en"  # Mặc định ưu tiên Tiếng Anh (có thể chuyển EN / VI ngay trên giao diện)
        self.msg_queue: queue.Queue = queue.Queue()
        self.is_generating = False
        self.loaded_ssc_bpms: Optional[List[tuple]] = None
        self.setup_ui()
        self.root.after(100, self.process_queue)

    def setup_ui(self):
        pad = {'padx': 10, 'pady': 3}

        # Top Language Bar (English default / Tiếng Việt toggle)
        r_lang = ttk.Frame(self.root)
        r_lang.pack(fill="x", padx=10, pady=(6, 0))
        self.cmb_lang = ttk.Combobox(
            r_lang,
            values=["English", "Tiếng Việt"],
            state="readonly",
            width=12,
        )
        self.cmb_lang.current(0)  # Default: English
        self.cmb_lang.pack(side="right")
        self.cmb_lang.bind("<<ComboboxSelected>>", self._on_language_changed)
        self.lbl_lang = ttk.Label(r_lang, text=self._t("lang_label"), font=("Segoe UI", 9, "bold"))
        self.lbl_lang.pack(side="right", padx=(0, 5))

        # 1. Media & Metadata
        self.f_song = ttk.LabelFrame(self.root, text=self._t("sec_song"))
        self.f_song.pack(fill="x", **pad)

        r_audio = ttk.Frame(self.f_song)
        r_audio.pack(fill="x", padx=5, pady=3)
        self.lbl_audio = ttk.Label(r_audio, text=self._t("lbl_audio"), width=10, font=("Segoe UI", 9, "bold"))
        self.lbl_audio.pack(side="left")
        self.txt_audio = ttk.Entry(r_audio)
        self.txt_audio.pack(side="left", fill="x", expand=True, padx=5)
        self.btn_browse = ttk.Button(r_audio, text=self._t("btn_browse"), command=self.browse_audio)
        self.btn_browse.pack(side="right")

        r_meta = ttk.Frame(self.f_song)
        r_meta.pack(fill="x", padx=5, pady=2)
        self.lbl_title = ttk.Label(r_meta, text=self._t("lbl_title"))
        self.lbl_title.pack(side="left")
        self.txt_title = ttk.Entry(r_meta)
        self.txt_title.pack(side="left", fill="x", expand=True, padx=(4, 10))
        self.lbl_artist = ttk.Label(r_meta, text=self._t("lbl_artist"))
        self.lbl_artist.pack(side="left")
        self.txt_artist = ttk.Entry(r_meta, width=16)
        self.txt_artist.pack(side="left", padx=(4, 10))
        self.lbl_stepartist = ttk.Label(r_meta, text=self._t("lbl_stepartist"))
        self.lbl_stepartist.pack(side="left")
        self.txt_step_artist = ttk.Entry(r_meta, width=14)
        self.txt_step_artist.insert(0, "Auto PIU")
        self.txt_step_artist.pack(side="left", padx=4)

        # 2. Timing
        self.f_timing = ttk.LabelFrame(self.root, text=self._t("sec_timing"))
        self.f_timing.pack(fill="x", **pad)

        r_t = ttk.Frame(self.f_timing)
        r_t.pack(fill="x", padx=5, pady=3)
        self.lbl_bpm = ttk.Label(r_t, text=self._t("lbl_bpm"))
        self.lbl_bpm.pack(side="left")
        self.txt_bpm = ttk.Entry(r_t, width=7)
        self.txt_bpm.insert(0, "160.0")
        self.txt_bpm.pack(side="left", padx=3)
        self.txt_bpm.bind("<KeyRelease>", self._update_intro_seconds_label)
        self.txt_bpm.bind("<FocusOut>", self._update_intro_seconds_label)

        self.chk_auto_bpm = tk.BooleanVar(value=True)
        self.cb_auto_bpm = ttk.Checkbutton(r_t, text=self._t("chk_auto_bpm"), variable=self.chk_auto_bpm)
        self.cb_auto_bpm.pack(side="left", padx=4)

        self.chk_multi_bpm = tk.BooleanVar(value=False)

        self.lbl_offset = ttk.Label(r_t, text=self._t("lbl_offset"))
        self.lbl_offset.pack(side="left", padx=(8, 0))
        self.txt_offset = ttk.Entry(r_t, width=8)
        self.txt_offset.insert(0, "0.0000")
        self.txt_offset.pack(side="left", padx=3)

        self.chk_auto_offset = tk.BooleanVar(value=True)
        self.cb_auto_offset = ttk.Checkbutton(r_t, text=self._t("chk_auto_offset"), variable=self.chk_auto_offset)
        self.cb_auto_offset.pack(side="left", padx=4)

        self.lbl_intro = ttk.Label(r_t, text=self._t("lbl_intro"))
        self.lbl_intro.pack(side="left", padx=(8, 2))
        self.spn_intro = ttk.Spinbox(r_t, from_=0, to=128, width=4, command=self._update_intro_seconds_label)
        self.spn_intro.set(16)
        self.spn_intro.pack(side="left", padx=(2, 2))
        self.spn_intro.bind("<KeyRelease>", self._update_intro_seconds_label)
        self.spn_intro.bind("<FocusOut>", self._update_intro_seconds_label)
        self.lbl_intro_sec = ttk.Label(r_t, text="(~6.0s)", font=("Segoe UI", 8), foreground="#475569")
        self.lbl_intro_sec.pack(side="left", padx=(2, 2))
        self._update_intro_seconds_label()

        # 3. Gameplay Settings (tinh gọn: ẩn các tùy chọn phụ như mở thư mục / chống chéo chân / hold stream, chỉ giữ Gimmick!)
        self.f_chart = ttk.LabelFrame(self.root, text=self._t("sec_chart"))
        self.f_chart.pack(fill="x", **pad)

        r_cfg_mode = ttk.Frame(self.f_chart)
        r_cfg_mode.pack(fill="x", padx=5, pady=(3, 1))
        self.lbl_mode = ttk.Label(r_cfg_mode, text=self._t("lbl_mode"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_mode.pack(side="left")
        self.cmb_mode = ttk.Combobox(
            r_cfg_mode,
            values=self._t("mode_values"),
            state="readonly",
            width=30,
        )
        self.cmb_mode.current(0)
        self.cmb_mode.pack(side="left", padx=5)
        self.cmb_mode.bind("<<ComboboxSelected>>", self._on_mode_changed)

        self.lbl_genre = ttk.Label(r_cfg_mode, text=self._t("lbl_genre"), width=11)
        self.lbl_genre.pack(side="left", padx=(12, 2))
        self.cmb_genre = ttk.Combobox(
            r_cfg_mode,
            values=self._t("genre_values"),
            state="readonly",
            width=26
        )
        self.cmb_genre.current(0)
        self.cmb_genre.pack(side="left", padx=5)

        r_cfg = ttk.Frame(self.f_chart)
        r_cfg.pack(fill="x", padx=5, pady=3)
        self.lbl_diff = ttk.Label(r_cfg, text=self._t("lbl_diff_single"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_diff.pack(side="left")
        self._saved_single_idx = 8   # S16
        self._saved_coop_idx = 2     # Tier 3 (~S14)
        self.cmb_diff = ttk.Combobox(r_cfg, values=self._t("single_diffs"), state="readonly", width=30)
        self.cmb_diff.current(self._saved_single_idx)
        self.cmb_diff.pack(side="left", padx=5)

        self.lbl_beat_sync = ttk.Label(r_cfg, text=self._t("lbl_beat_sync"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_beat_sync.pack(side="left", padx=(12, 2))
        self.cmb_beat_sync = ttk.Combobox(
            r_cfg,
            values=self._t("beat_sync_values"),
            state="readonly",
            width=26,
        )
        self.cmb_beat_sync.current(0)
        self.cmb_beat_sync.pack(side="left", padx=5)
        self.cmb_beat_sync.bind("<<ComboboxSelected>>", self._on_beat_sync_changed)

        # Các biến ngầm giữ nguyên mặc định tối ưu (ẩn khỏi giao diện cho gọn mắt theo yêu cầu)
        self.chk_open_folder = tk.BooleanVar(value=True)
        self.chk_strict_no_cross = tk.BooleanVar(value=False)
        self.chk_hold_stream = tk.BooleanVar(value=True)

        r_cfg3 = ttk.Frame(self.f_chart)
        r_cfg3.pack(fill="x", padx=5, pady=(1, 2))
        self.lbl_gimmick = ttk.Label(r_cfg3, text=self._t("lbl_gimmick"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_gimmick.pack(side="left")
        self.cmb_gimmick = ttk.Combobox(
            r_cfg3,
            values=self._t("gimmick_values"),
            state="readonly",
            width=30,
        )
        self.cmb_gimmick.current(2)  # Mặc định như cũ: Standard Andamiro
        self.cmb_gimmick.pack(side="left", padx=5)

        self.chk_beat_pulse = tk.BooleanVar(value=False)
        self.cb_beat_pulse = ttk.Checkbutton(
            r_cfg3,
            text=self._t("chk_beat_pulse"),
            variable=self.chk_beat_pulse,
            command=self._on_beat_pulse_toggled,
        )
        self.cb_beat_pulse.pack(side="left", padx=(14, 4))

        self.chk_speed_shift = tk.BooleanVar(value=False)

        self.chk_marathon = tk.BooleanVar(value=False)
        self.cb_marathon = ttk.Checkbutton(
            r_cfg3,
            text=self._t("chk_marathon"),
            variable=self.chk_marathon,
        )
        self.cb_marathon.pack(side="left", padx=(10, 4))

        r_cfg_listen = ttk.Frame(self.f_chart)
        r_cfg_listen.pack(fill="x", padx=5, pady=(1, 2))
        self.lbl_listen_mode = ttk.Label(r_cfg_listen, text=self._t("lbl_listen_mode"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_listen_mode.pack(side="left")
        self.cmb_listen_mode = ttk.Combobox(
            r_cfg_listen,
            values=self._t("listen_mode_values"),
            state="readonly",
            width=18,
        )
        self.cmb_listen_mode.current(0)
        self.cmb_listen_mode.pack(side="left", padx=5)

        # Hàng chọn kết hợp nhiều Skill cho đoạn Drop (tích 0 ô = Mix tự động; tích 1-4 ô = bung skill đã chọn vào Drop!)
        r_cfg_sk = ttk.Frame(self.f_chart)
        r_cfg_sk.pack(fill="x", padx=5, pady=(2, 4))
        self.lbl_skill_focus = ttk.Label(r_cfg_sk, text=self._t("lbl_skill_focus"), width=11, font=("Segoe UI", 9, "bold"))
        self.lbl_skill_focus.pack(side="left")
        self.skill_vars: Dict[str, tk.BooleanVar] = {}
        self.skill_checkbuttons: List[ttk.Checkbutton] = []
        for sk_key, sk_lbl in zip(SkillFocus.SELECTABLE, self._t("skill_chk_labels")):
            v = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(r_cfg_sk, text=sk_lbl, variable=v, command=self._update_skill_badge)
            cb.pack(side="left", padx=(3, 7))
            self.skill_vars[sk_key] = v
            self.skill_checkbuttons.append(cb)
        self.lbl_skill_active = ttk.Label(r_cfg_sk, text="[MIX]", font=("Segoe UI", 8, "bold"), foreground="#2563eb")
        self.lbl_skill_active.pack(side="right", padx=(6, 4))

        self._on_mode_changed()
        self._on_beat_sync_changed()

        # Nút Tạo Chart Chính
        self.btn_gen = tk.Button(
            self.root, text=self._t("btn_gen"),
            bg="#0078D7", activebackground="#005A9E", fg="white", activeforeground="white",
            font=("Segoe UI", 11, "bold"), cursor="hand2",
            command=self.start_generation
        )
        self.btn_gen.pack(fill="x", padx=12, pady=(6, 4), ipady=5)

        # 4. Log & Tiến trình
        self.f_log = ttk.LabelFrame(self.root, text=self._t("sec_log"))
        self.f_log.pack(fill="both", expand=True, **pad)
        self.progress = ttk.Progressbar(self.f_log, mode="determinate")
        self.progress.pack(fill="x", padx=5, pady=3)
        
        f_text = ttk.Frame(self.f_log)
        f_text.pack(fill="both", expand=True, padx=5, pady=3)
        scroll_log = ttk.Scrollbar(f_text, orient="vertical")
        self.txt_log = tk.Text(
            f_text, height=10, bg="#1E1E1E", fg="#00FF66", font=("Consolas", 9),
            yscrollcommand=scroll_log.set
        )
        scroll_log.config(command=self.txt_log.yview)
        scroll_log.pack(side="right", fill="y")
        self.txt_log.pack(side="left", fill="both", expand=True)

        f_bottom = ttk.Frame(self.f_log)
        f_bottom.pack(fill="x", padx=5, pady=4)
        self.btn_preview = tk.Button(
            f_bottom, text=self._t("btn_preview"),
            bg="#28A745", fg="white", font=("Segoe UI", 10, "bold"),
            command=self.open_timeline_preview, state="disabled"
        )
        self.btn_preview.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 4))

        self.btn_merge = tk.Button(
            f_bottom, text=self._t("btn_merge"),
            bg="#6F42C1", activebackground="#59339D", fg="white", activeforeground="white",
            font=("Segoe UI", 10, "bold"), cursor="hand2",
            command=self.open_merge_charts_dialog
        )
        self.btn_merge.pack(side="right", ipady=3, ipadx=10)

    def _on_language_changed(self, event=None):
        """Chuyển đổi tức thì ngôn ngữ giao diện (English / Tiếng Việt), giữ nguyên mọi lựa chọn hiện tại."""
        self.lang = "vi" if self.cmb_lang.current() == 1 else "en"
        self._apply_language()

    def _apply_language(self):
        """Cập nhật toàn bộ nhãn, khung, nút và danh sách dropdown theo ngôn ngữ đang chọn."""
        self.lbl_lang.configure(text=self._t("lang_label"))
        self.f_song.configure(text=self._t("sec_song"))
        self.lbl_audio.configure(text=self._t("lbl_audio"))
        self.btn_browse.configure(text=self._t("btn_browse"))
        self.lbl_title.configure(text=self._t("lbl_title"))
        self.lbl_artist.configure(text=self._t("lbl_artist"))
        self.lbl_stepartist.configure(text=self._t("lbl_stepartist"))

        self.f_timing.configure(text=self._t("sec_timing"))
        self.lbl_bpm.configure(text=self._t("lbl_bpm"))
        self.cb_auto_bpm.configure(text=self._t("chk_auto_bpm"))
        self.lbl_offset.configure(text=self._t("lbl_offset"))
        self.cb_auto_offset.configure(text=self._t("chk_auto_offset"))

        self.f_chart.configure(text=self._t("sec_chart"))
        self.lbl_mode.configure(text=self._t("lbl_mode"))
        mode_idx = max(0, self.cmb_mode.current())
        self.cmb_mode.configure(values=self._t("mode_values"))
        self.cmb_mode.current(min(mode_idx, len(self._t("mode_values")) - 1))

        self.lbl_genre.configure(text=self._t("lbl_genre"))
        genre_idx = max(0, self.cmb_genre.current())
        self.cmb_genre.configure(values=self._t("genre_values"))
        self.cmb_genre.current(min(genre_idx, len(self._t("genre_values")) - 1))

        diff_idx = max(0, self.cmb_diff.current())
        if mode_idx == 3:
            self._saved_coop_idx = diff_idx
            vals = self._t("coop_diffs")
            self.lbl_diff.configure(text=self._t("lbl_diff_coop"))
        elif mode_idx == 2:
            self._saved_double_idx = diff_idx
            vals = self._t("double_diffs")
            self.lbl_diff.configure(text=self._t("lbl_diff_single"))
        elif mode_idx == 1:
            self._saved_hd_idx = diff_idx
            vals = self._t("halfdouble_diffs")
            self.lbl_diff.configure(text=self._t("lbl_diff_single"))
        else:
            self._saved_single_idx = diff_idx
            vals = self._t("single_diffs")
            self.lbl_diff.configure(text=self._t("lbl_diff_single"))
        self.cmb_diff.configure(values=vals)
        self.cmb_diff.current(min(diff_idx, len(vals) - 1))

        self.lbl_intro.configure(text=self._t("lbl_intro"))
        self.lbl_skill_focus.configure(text=self._t("lbl_skill_focus"))
        for cb, lbl in zip(self.skill_checkbuttons, self._t("skill_chk_labels")):
            cb.configure(text=lbl)
        self._update_skill_badge()
        self.lbl_gimmick.configure(text=self._t("lbl_gimmick"))
        gim_idx = max(0, self.cmb_gimmick.current())
        self.cmb_gimmick.configure(values=self._t("gimmick_values"))
        self.cmb_gimmick.current(min(gim_idx, len(self._t("gimmick_values")) - 1))
        self.cb_beat_pulse.configure(text=self._t("chk_beat_pulse"))
        self.cb_marathon.configure(text=self._t("chk_marathon"))
        self._on_beat_pulse_toggled()

        self.lbl_beat_sync.configure(text=self._t("lbl_beat_sync"))
        sync_idx = max(0, self.cmb_beat_sync.current())
        self.cmb_beat_sync.configure(values=self._t("beat_sync_values"))
        self.cmb_beat_sync.current(min(sync_idx, len(self._t("beat_sync_values")) - 1))
        self._on_beat_sync_changed()

        self.lbl_listen_mode.configure(text=self._t("lbl_listen_mode"))
        lm_idx = max(0, self.cmb_listen_mode.current())
        self.cmb_listen_mode.configure(values=self._t("listen_mode_values"))
        self.cmb_listen_mode.current(min(lm_idx, len(self._t("listen_mode_values")) - 1))

        if not self.is_generating:
            self.btn_gen.configure(text=self._t("btn_gen"))
        self.f_log.configure(text=self._t("sec_log"))
        self.btn_preview.configure(text=self._t("btn_preview"))
        self.btn_merge.configure(text=self._t("btn_merge"))

    def open_timeline_preview(self):
        if hasattr(self, "latest_preview_path") and os.path.exists(self.latest_preview_path):
            target = os.path.abspath(self.latest_preview_path)
            # Thử mở trực tiếp bằng Chrome hoặc Edge trước để tránh Windows mở bằng Text Editor / IDE
            opened = False
            for browser in ["chrome", "msedge"]:
                try:
                    subprocess.Popen(f'cmd /c start {browser} "{target}"', shell=True)
                    opened = True
                    break
                except Exception:
                    pass
            if not opened:
                import webbrowser
                webbrowser.open(f"file://{target}")
        else:
            messagebox.showinfo(self._t("msg_notice"), self._t("msg_no_preview"), parent=self.root)

    def open_merge_charts_dialog(self):
        """Open a checklist dialog to merge multiple tested .ssc charts into 1 multi-chart song."""
        dlg = tk.Toplevel(self.root)
        dlg.title(self._t("merge_title"))
        dlg.geometry("640x430")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text=self._t("merge_hint"), font=("Segoe UI", 9, "bold"), wraplength=610).pack(
            anchor="w", padx=12, pady=(10, 6)
        )

        # Song output name row
        f_name = ttk.Frame(dlg)
        f_name.pack(fill="x", padx=12, pady=(0, 6))
        ttk.Label(f_name, text=self._t("merge_song_lbl")).pack(side="left")
        ent_name = ttk.Entry(f_name, width=40)
        cur_t = self.txt_title.get().strip()
        if cur_t:
            ent_name.insert(0, cur_t)
        ent_name.pack(side="left", padx=6, fill="x", expand=True)

        # Scrollable checklist of .ssc charts found in output/ (+ manually added)
        f_list_wrap = ttk.Frame(dlg)
        f_list_wrap.pack(fill="both", expand=True, padx=12, pady=4)
        canvas = tk.Canvas(f_list_wrap, borderwidth=1, relief="sunken", bg="white")
        sb = ttk.Scrollbar(f_list_wrap, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        items_state: List[Tuple[tk.BooleanVar, str, str]] = []  # (var, ssc_path, title)
        extra_paths: List[str] = []

        def _scan_and_render():
            for w in inner.winfo_children():
                w.destroy()
            prev_checked = {p for v, p, _ in items_state if v.get()}
            items_state.clear()

            found_sscs: List[str] = []
            out_dir_root = app_path("output")
            if os.path.isdir(out_dir_root):
                for entry in sorted(os.listdir(out_dir_root)):
                    sub = os.path.join(out_dir_root, entry)
                    if not os.path.isdir(sub):
                        continue
                    for fn in sorted(os.listdir(sub)):
                        if fn.lower().endswith(".ssc"):
                            found_sscs.append(os.path.join(sub, fn))
            for ep in extra_paths:
                if os.path.isfile(ep) and os.path.abspath(ep) not in {os.path.abspath(x) for x in found_sscs}:
                    found_sscs.append(ep)

            for sp in found_sscs:
                try:
                    s_tags, chs = SSCWriter.parse_ssc_charts(sp)
                    s_title = s_tags.get("TITLE", os.path.basename(os.path.dirname(sp)))
                    badges = []
                    for c in chs:
                        st_c = c["stepstype"]
                        pf = "CO-OP" if "double-p" in st_c else ("HD" if "halfdouble" in st_c else ("D" if "double" in st_c else "S"))
                        badges.append(f"{pf}{c['meter']}" if pf != "CO-OP" else "CO-OP x2")
                    badge_str = ", ".join(badges) if badges else "?"
                except Exception:
                    s_title = os.path.basename(os.path.dirname(sp))
                    badge_str = "?"

                folder_lbl = os.path.basename(os.path.dirname(sp))
                v = tk.BooleanVar(value=(sp in prev_checked))
                cb_txt = f"[{badge_str}]  {folder_lbl}   ({s_title})"
                cb = ttk.Checkbutton(inner, text=cb_txt, variable=v)
                cb.pack(anchor="w", padx=6, pady=2)
                items_state.append((v, sp, s_title))

        def _add_external_ssc():
            picked = filedialog.askopenfilenames(
                parent=dlg,
                title=self._t("merge_btn_add"),
                initialdir=app_path("output") if os.path.isdir(app_path("output")) else os.getcwd(),
                filetypes=[("StepMania / PumpSanity SSC", "*.ssc"), ("All Files", "*.*")],
            )
            if picked:
                for p_add in picked:
                    extra_paths.append(p_add)
                _scan_and_render()
                for v, sp, _ in items_state:
                    if os.path.abspath(sp) in {os.path.abspath(x) for x in picked}:
                        v.set(True)

        def _do_merge():
            sel = [(sp, st) for v, sp, st in items_state if v.get()]
            if len(sel) < 2:
                messagebox.showwarning(self._t("msg_notice"), self._t("merge_err_min"), parent=dlg)
                return
            sel_paths = [sp for sp, _ in sel]
            target_title = ent_name.get().strip() or sel[0][1]
            clean_t = SSCWriter.ascii_filename(target_title, fallback="Merged_PIU_Song")
            out_pack_dir = app_path("output", f"{clean_t}_PACK")
            try:
                out_ssc, merged_chs = SSCWriter.merge_ssc_files(sel_paths, out_pack_dir, song_title=target_title)
                summary = ", ".join(
                    ("CO-OP x2" if "double-p" in c["stepstype"] else f"{'HD' if 'halfdouble' in c['stepstype'] else ('D' if 'double' in c['stepstype'] else 'S')}{c['meter']}")
                    for c in merged_chs
                )
                self.msg_queue.put(("log", f"[MERGE PACK] Merged {len(merged_chs)} charts ({summary}) -> {out_pack_dir}"))
                dlg.destroy()
                messagebox.showinfo(
                    self._t("merge_ok_title"),
                    f"{len(merged_chs)} charts: {summary}\n\n{out_ssc}",
                    parent=self.root,
                )
                try:
                    os.startfile(out_pack_dir)
                except Exception:
                    pass
            except Exception as err:
                messagebox.showerror(self._t("msg_err_title"), str(err), parent=dlg)

        _scan_and_render()

        f_btns = ttk.Frame(dlg)
        f_btns.pack(fill="x", padx=12, pady=(6, 10))
        ttk.Button(f_btns, text=self._t("merge_btn_add"), command=_add_external_ssc).pack(side="left", padx=(0, 6))
        ttk.Button(f_btns, text=self._t("merge_btn_refresh"), command=_scan_and_render).pack(side="left")
        tk.Button(
            f_btns, text=self._t("merge_btn_run"),
            bg="#6F42C1", activebackground="#59339D", fg="white", activeforeground="white",
            font=("Segoe UI", 9, "bold"), cursor="hand2", command=_do_merge,
        ).pack(side="right", ipadx=12, ipady=3)

    def _on_beat_pulse_toggled(self) -> None:
        """Khi tích Beat Pulse -> khóa dropdown Gimmick để rõ ràng đang dùng thuần giật nhạc theo Bass; bỏ tích -> dùng lại Gimmick thường."""
        try:
            self.cmb_gimmick.configure(state="disabled" if self.chk_beat_pulse.get() else "readonly")
        except Exception:
            pass

    def _on_beat_sync_changed(self, event=None) -> None:
        """Enable Marathon checkbox for Single, Half-Double, and Double modes (disabled on Co-op x2)."""
        try:
            is_coop = (self.cmb_mode.current() == 3)
            if not is_coop:
                self.cb_marathon.configure(state="normal")
            else:
                self.chk_marathon.set(False)
                self.cb_marathon.configure(state="disabled")
        except Exception:
            pass

    def _get_selected_skill_focus(self) -> str:
        chosen = [k for k in SkillFocus.SELECTABLE if self.skill_vars.get(k) and self.skill_vars[k].get()]
        return SkillFocus.normalize(chosen)

    def _update_skill_badge(self) -> None:
        prof = SkillFocus.build_combo_profile(self._get_selected_skill_focus())
        try:
            self.lbl_skill_active.configure(text=f"[{prof['badge']}]")
        except Exception:
            pass

    def _get_selected_provider(self) -> str:
        """Trả về provider ID (vd: 'gemini', 'openai') từ Combobox."""
        idx = self.cmb_provider.current()
        if 0 <= idx < len(PROVIDER_NAMES):
            return PROVIDER_NAMES[idx]
        return "gemini"

    def _refresh_provider_ui(self):
        """Nạp API key đã lưu cho provider đang chọn."""
        prov = self._get_selected_provider()
        self.txt_ai_key.delete(0, "end")
        saved = self.saved_ai_keys.get(prov, "")
        if saved:
            self.txt_ai_key.insert(0, saved)

    def _on_provider_changed(self, event=None):
        """Khi user đổi provider trong dropdown."""
        # Lưu key hiện tại cho provider cũ trước khi chuyển
        old_prov = self.active_provider
        old_key = self.txt_ai_key.get().strip()
        if old_key:
            self.saved_ai_keys[old_prov] = old_key
        # Chuyển sang provider mới
        self.active_provider = self._get_selected_provider()
        self._refresh_provider_ui()

    def _on_mode_changed(self, event=None):
        """Switch difficulty list between Single (S8-S23), Half-Double (HD8-HD20), Double (D10-D24), and Co-op x2."""
        mode_idx = self.cmb_mode.current()
        cur_idx = self.cmb_diff.current()
        cur_vals = list(self.cmb_diff.cget("values") or [])
        if len(cur_vals) == 16 and 0 <= cur_idx < 16:
            self._saved_single_idx = cur_idx
        elif len(cur_vals) == 17 and 0 <= cur_idx < 17:
            self._saved_hd_idx = cur_idx
        elif len(cur_vals) == 15 and 0 <= cur_idx < 15:
            self._saved_double_idx = cur_idx
        elif len(cur_vals) == 5 and 0 <= cur_idx < 5:
            self._saved_coop_idx = cur_idx

        if mode_idx == 3:
            vals = self._t("coop_diffs")
            saved_i = getattr(self, "_saved_coop_idx", 2)
            self.lbl_diff.configure(text=self._t("lbl_diff_coop"), foreground="")
        elif mode_idx == 2:
            vals = self._t("double_diffs")
            saved_i = getattr(self, "_saved_double_idx", 6)
            self.lbl_diff.configure(text=self._t("lbl_diff_single"), foreground="")
        elif mode_idx == 1:
            vals = self._t("halfdouble_diffs")
            saved_i = getattr(self, "_saved_hd_idx", 6)
            self.lbl_diff.configure(text=self._t("lbl_diff_single"), foreground="")
        else:
            vals = self._t("single_diffs")
            saved_i = getattr(self, "_saved_single_idx", 8)
            self.lbl_diff.configure(text=self._t("lbl_diff_single"), foreground="")
        self.cmb_diff.configure(values=vals, state="readonly")
        self.cmb_diff.current(min(saved_i, len(vals) - 1))
        self._on_beat_sync_changed()

    def _save_ai_key(self):
        """Lưu API Key cho provider đang chọn."""
        prov = self._get_selected_provider()
        k = self.txt_ai_key.get().strip()
        if not k:
            messagebox.showwarning(
                self._t("msg_missing_key_title"),
                self._t("msg_missing_key_body").format(prov=AI_PROVIDERS[prov]["display"], hint=AI_PROVIDERS[prov]["hint"]),
                parent=self.root,
            )
            return
        self.saved_ai_keys[prov] = k
        save_all_keys(self.saved_ai_keys, prov)
        messagebox.showinfo(
            self._t("msg_saved_title"),
            self._t("msg_saved_body").format(prov=AI_PROVIDERS[prov]["display"]),
            parent=self.root,
        )

    def _update_intro_seconds_label(self, _event=None):
        """Hiển thị tự động số giây tương ứng của ô Intro Beats theo BPM hiện tại (vd: (~6.0s))."""
        try:
            beats = float(self.spn_intro.get().strip())
            bpm = float(self.txt_bpm.get().strip())
            if bpm > 10.0 and beats >= 0.0:
                secs = beats * 60.0 / bpm
                self.lbl_intro_sec.configure(text=f"(~{secs:.1f}s)")
            else:
                self.lbl_intro_sec.configure(text="")
        except Exception:
            try:
                self.lbl_intro_sec.configure(text="")
            except Exception:
                pass

    def browse_audio(self):
        f = filedialog.askopenfilename(filetypes=[("Audio Files", "*.mp3 *.ogg *.wav")])
        if not f:
            return
        self.txt_audio.delete(0, "end")
        self.txt_audio.insert(0, f)
        self.loaded_ssc_bpms = None

        base_name = os.path.splitext(os.path.basename(f))[0]
        if " - " in base_name:
            art_part, title_part = base_name.split(" - ", 1)
        else:
            art_part, title_part = "", base_name

        self.txt_title.delete(0, "end")
        self.txt_title.insert(0, title_part.strip())
        self.txt_artist.delete(0, "end")
        if art_part.strip():
            self.txt_artist.insert(0, art_part.strip())

        # Kiểm tra xem cùng thư mục có sẵn file .ssc khớp đúng #MUSIC không
        folder = os.path.dirname(f)
        audio_fn = os.path.basename(f).lower()
        found_ssc = False
        for fn in os.listdir(folder):
            if fn.lower().endswith(".ssc"):
                ssc_p = os.path.join(folder, fn)
                try:
                    with open(ssc_p, "r", encoding="utf-8", errors="ignore") as sf:
                        hdr = sf.read(4096).split("#NOTEDATA:;")[0]
                    m_mus = re.search(r"#MUSIC:([^;]+);", hdr)
                    if m_mus and m_mus.group(1).strip().lower() == audio_fn:
                        m_t = re.search(r"#TITLE:([^;]+);", hdr)
                        m_a = re.search(r"#ARTIST:([^;]+);", hdr)
                        m_o = re.search(r"#OFFSET:([^;]+);", hdr)
                        m_b = re.search(r"#BPMS:([^;]+);", hdr)
                        if m_t:
                            self.txt_title.delete(0, "end")
                            self.txt_title.insert(0, m_t.group(1).strip())
                        if m_a:
                            self.txt_artist.delete(0, "end")
                            self.txt_artist.insert(0, m_a.group(1).strip())
                        if m_o and m_b:
                            off_v = float(m_o.group(1).strip())
                            bpms_list = []
                            for ent in m_b.group(1).replace("\n", "").split(","):
                                if "=" in ent:
                                    b_k, b_v = ent.strip().split("=", 1)
                                    bpms_list.append((float(b_k), float(b_v)))
                            if bpms_list:
                                bpms_list.sort(key=lambda x: x[0])
                                self.loaded_ssc_bpms = bpms_list
                                self.txt_bpm.delete(0, "end")
                                self.txt_bpm.insert(0, f"{bpms_list[0][1]:.2f}")
                                self.txt_offset.delete(0, "end")
                                self.txt_offset.insert(0, f"{off_v:.4f}")
                                self.chk_auto_bpm.set(False)
                                self.chk_auto_offset.set(False)
                                self._update_intro_seconds_label()
                                found_ssc = True
                                self.msg_queue.put(("log", f"[SSC SYNC] Loaded BPM={bpms_list[0][1]} & Offset={off_v:.4f}s from {fn}"))
                                break
                except Exception:
                    continue

        if not found_ssc:
            # File nhạc lẻ mới -> bật tự động dò BPM & Offset chuẩn từ Audio
            self.chk_auto_bpm.set(True)
            self.chk_auto_offset.set(True)
            self.msg_queue.put(("log", f"[AUDIO] Selected '{os.path.basename(f)}' -> Auto-detecting BPM & kick phase offset on generate."))

    def process_queue(self):
        has_logs = False
        try:
            for _ in range(60):
                msg_type, payload = self.msg_queue.get_nowait()
                if msg_type == "log":
                    self.txt_log.insert("end", payload + "\n")
                    has_logs = True
                elif msg_type == "progress":
                    self.progress.configure(value=payload)
                elif msg_type == "set_timing":
                    bpm_val, off_val = payload
                    self.txt_bpm.delete(0, "end")
                    self.txt_bpm.insert(0, f"{bpm_val:.2f}")
                    self.txt_offset.delete(0, "end")
                    self.txt_offset.insert(0, f"{off_val:.4f}")
                    self._update_intro_seconds_label()
                elif msg_type == "finished":
                    self.is_generating = False
                    self.btn_gen.configure(state="normal", text=self._t("btn_gen"))
                elif msg_type == "error":
                    title, msg = payload
                    self.is_generating = False
                    self.btn_gen.configure(state="normal", text=self._t("btn_gen"))
                    self.root.lift()
                    self.root.focus_force()
                    messagebox.showerror(title, msg, parent=self.root)
                elif msg_type == "info":
                    title, msg = payload
                    self.is_generating = False
                    self.btn_gen.configure(state="normal", text=self._t("btn_gen"))
                    self.root.lift()
                    self.root.focus_force()
                    messagebox.showinfo(title, msg, parent=self.root)
                elif msg_type == "preview_ready":
                    self.latest_preview_path = payload
                    self.btn_preview.configure(state="normal")
        except queue.Empty:
            pass
        finally:
            if has_logs:
                try:
                    self.txt_log.see("end")
                except tk.TclError:
                    pass
            if self.is_generating:
                start_t = getattr(self, "_gen_start_time", 0.0)
                if start_t > 0.0:
                    elapsed_s = int(max(0.0, time.time() - start_t))
                    if elapsed_s != getattr(self, "_last_timer_sec", -1):
                        self._last_timer_sec = elapsed_s
                        try:
                            self.btn_gen.configure(text=self._t("btn_proc").format(s=elapsed_s))
                        except tk.TclError:
                            pass
            try:
                if self.root.winfo_exists():
                    self.root.after(80, self.process_queue)
            except tk.TclError:
                pass

    def start_generation(self):
        if self.is_generating:
            return

        audio_path = self.txt_audio.get().strip()
        if not audio_path or not os.path.exists(audio_path):
            messagebox.showerror(self._t("msg_err_title"), self._t("msg_err_audio"), parent=self.root)
            return

        auto_bpm = self.chk_auto_bpm.get()
        bpm = 160.0
        if not auto_bpm:
            try:
                bpm = float(self.txt_bpm.get().strip())
            except ValueError:
                messagebox.showerror(self._t("msg_err_title"), self._t("msg_err_bpm"), parent=self.root)
                return

        try:
            intro_skip = float(self.spn_intro.get())
        except ValueError:
            intro_skip = 16.0

        # Dùng chỉ mục dropdown để hoạt động chính xác 100% ở cả Tiếng Anh lẫn Tiếng Việt!
        genre_idx = self.cmb_genre.current()
        genre_val = ("AUTO", "CHILL_SOFT", "KPOP_VOCAL", "EXPLOSIVE_EDM")[genre_idx if 0 <= genre_idx < 4 else 0]

        mode_idx_sel = self.cmb_mode.current()
        chart_mode = ("single", "halfdouble", "double", "coop_x2")[mode_idx_sel if 0 <= mode_idx_sel < 4 else 0]
        diff_idx = self.cmb_diff.current()
        coop_tier_val = "AUTO"
        if chart_mode == "coop_x2":
            coop_map = (("S9", "CHILL"), ("S12", "CASUAL"), ("S14", "STANDARD"), ("S16", "HARD"), ("S18", "BOSS"))
            diff_val, coop_tier_val = coop_map[diff_idx if 0 <= diff_idx < len(coop_map) else 2]
        elif chart_mode == "halfdouble":
            diff_val = f"HD{8 + (diff_idx if 0 <= diff_idx < 17 else 6)}"
        elif chart_mode == "double":
            diff_val = f"D{10 + (diff_idx if 0 <= diff_idx < 15 else 6)}"
        else:
            diff_val = f"S{8 + (diff_idx if 0 <= diff_idx < 16 else 8)}"

        if self.chk_beat_pulse.get():
            gimmick_level, use_gimmicks_flag = "BEAT_PULSE", True
        else:
            gim_idx = self.cmb_gimmick.current()
            gimmick_map = (("OFF", False), ("LIGHT", True), ("STANDARD", True), ("HEAVY", True))
            gimmick_level, use_gimmicks_flag = gimmick_map[gim_idx if 0 <= gim_idx < len(gimmick_map) else 2]

        sync_idx = self.cmb_beat_sync.current()
        music_follow_sel = (sync_idx == 3)
        beat_sync_mode = ("DDC", "ANDAMIRO", "HYBRID", "DDC")[sync_idx if 0 <= sync_idx < 4 else 0]
        listen_idx = self.cmb_listen_mode.current()
        audio_listen_mode = "DEEP_STEM" if listen_idx == 1 else "FAST"

        skill_focus_val = self._get_selected_skill_focus()

        # Nếu bài nằm cùng folder .ssc gốc nhưng user ĐÃ TỰ SỬA ô BPM bằng tay (vd: nhân đôi 98 -> 196),
        # tuyệt đối tôn trọng BPM user gõ thay vì âm thầm đè lại bằng BPM cũ của file .ssc!
        eff_ssc_bpms = None
        if (not auto_bpm) and self.loaded_ssc_bpms:
            orig_b0 = float(self.loaded_ssc_bpms[0][1])
            if abs(bpm - orig_b0) <= 0.05:
                eff_ssc_bpms = list(self.loaded_ssc_bpms)
            elif len(self.loaded_ssc_bpms) > 1 and orig_b0 > 1.0:
                ratio = bpm / orig_b0
                if abs(ratio - 2.0) <= 0.05 or abs(ratio - 0.5) <= 0.05:
                    eff_ssc_bpms = [(float(k), round(float(v) * ratio, 3)) for k, v in self.loaded_ssc_bpms]
                else:
                    eff_ssc_bpms = None
            else:
                eff_ssc_bpms = None

        config = GenerationJobConfig(
            audio_path=audio_path,
            title=self.txt_title.get().strip() or os.path.splitext(os.path.basename(audio_path))[0],
            artist=self.txt_artist.get().strip() or "Unknown Artist",
            step_artist=self.txt_step_artist.get().strip() or "PumpChartGen",
            difficulty=diff_val,
            intro_skip_beats=intro_skip,
            target_bpm=bpm,
            auto_detect_bpm=auto_bpm,
            manual_offset_str=self.txt_offset.get().strip(),
            auto_align_offset=self.chk_auto_offset.get(),
            open_output_folder=self.chk_open_folder.get(),
            ssc_bpms=eff_ssc_bpms,
            use_ai_director=False,
            ai_provider="gemini",
            ai_api_key="",
            strict_no_crossover=self.chk_strict_no_cross.get(),
            use_ai_judge=False,
            judge_provider="gemini",
            judge_api_key="",
            use_gimmicks=use_gimmicks_flag,
            gimmick_level=gimmick_level,
            music_genre=genre_val,
            enable_hold_streams=self.chk_hold_stream.get(),
            chart_mode=chart_mode,
            coop_difficulty_tier=coop_tier_val,
            beat_sync_mode=beat_sync_mode,
            skill_focus=skill_focus_val,
            detect_multi_bpm=self.chk_multi_bpm.get(),
            enable_speed_shift=self.chk_speed_shift.get(),
            andamiro_marathon=(chart_mode in ("single", "double", "halfdouble") and self.chk_marathon.get()),
            audio_listen_mode=audio_listen_mode,
            music_follow=music_follow_sel,
        )

        self._gen_start_time = time.time()
        self._last_timer_sec = 0
        self.is_generating = True
        self.progress.configure(value=5)
        self.btn_gen.configure(state="disabled", text=self._t("btn_init"))
        threading.Thread(target=self.run_pipeline, args=(config,), daemon=True).start()

    @staticmethod
    def _resolve_judge_credentials(config: GenerationJobConfig) -> tuple:
        """Chọn (provider, api_key) an toàn cho Giám khảo AI, tránh gửi nhầm key chéo hãng."""
        if not config.use_ai_judge:
            return (config.ai_provider, "")
        if config.judge_api_key:
            return (config.judge_provider or config.ai_provider, config.judge_api_key)
        return (config.ai_provider, config.ai_api_key or "")

    @staticmethod
    def _mode_to_slots(suggested_mode: str) -> List[tuple]:
        """Critique suggested_mode -> slots dùng khi sinh lại cả phrase."""
        mode = str(suggested_mode or "").upper().strip()
        mapping = {
            "REST": [("REST", 4.0)],
            "HOLD_LYRICAL": [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)],
            "GROOVE_8TH": [("1/8", 4.0)],
            "SYNCOPATED": [("1/8", 4.0)],
            "BURST_MIX": [("1/8", 2.0), ("1/16", 2.0)],
            "STREAM_16TH": [("1/16", 4.0)],
            "BUILD_AND_STOP": [("1/8", 2.0), ("REST", 2.0)],
        }
        return [tuple(s) for s in mapping.get(mode, [("1/8", 4.0)])]

    @staticmethod
    def _trace_run_metrics(all_trace_events) -> Dict[str, float]:
        """Đếm run/alt đơn giản từ FootTraceEvent (tap đơn, dt 0.25 / 0.5)."""
        def _grid_of(step: float) -> Optional[str]:
            if abs(step - 0.25) < 0.02:
                return "1/16"
            if abs(step - 0.5) < 0.02:
                return "1/8"
            return None

        singles = []
        for ev in all_trace_events:
            row = str(getattr(ev, "row", ""))
            left = list(getattr(ev, "left_assigned", None) or [])
            right = list(getattr(ev, "right_assigned", None) or [])
            if (row.count("1") + row.count("2") == 1 and "2" not in row and "3" not in row
                    and bool(left) != bool(right)):
                singles.append((float(getattr(ev, "beat", 0.0)), "L" if left else "R"))

        runs = {"1/8": [], "1/16": []}
        cur = []
        for item in singles:
            if not cur:
                cur = [item]
                continue
            grid = _grid_of(item[0] - cur[-1][0])
            base = _grid_of(cur[1][0] - cur[0][0]) if len(cur) >= 2 else grid
            if grid is None or base is None or grid != base:
                if len(cur) >= 2 and base:
                    runs[base].append(cur)
                cur = [item]
                continue
            cur.append(item)
        if len(cur) >= 2:
            base = _grid_of(cur[1][0] - cur[0][0])
            if base:
                runs[base].append(cur)

        out: Dict[str, float] = {}
        for grid, groups in runs.items():
            key = grid.replace("/", "_")
            lengths = [len(g) for g in groups]
            taps = sum(lengths)
            alt_sum = 0.0
            for g in groups:
                feet = [f for _, f in g]
                alt_sum += sum(1 for i in range(1, len(feet)) if feet[i] != feet[i - 1]) / max(1, len(feet) - 1)
            out[f"longest_run_{key}"] = float(max(lengths)) if lengths else 0.0
            out[f"alt_{key}"] = round(alt_sum / max(1, len(groups)), 4) if groups else 0.0
        return out

    def run_pipeline(self, config: GenerationJobConfig):
        try:
            self.msg_queue.put(("log", "[1/5] Analyzing audio, detecting BPM & locking kick offset..."))
            self.msg_queue.put(("progress", 10))
            analyzer = AudioAnalyzer()
            features = analyzer.analyze(
                config.audio_path,
                target_bpm=None if config.auto_detect_bpm else config.target_bpm,
                log_fn=lambda s: self.msg_queue.put(("log", s)),
                progress_cb=lambda p: self.msg_queue.put(("progress", p)),
                detect_multi_bpm=bool(getattr(config, "detect_multi_bpm", False) and config.auto_detect_bpm),
            )

            final_bpm = features.detected_bpm if config.auto_detect_bpm else config.target_bpm
            final_offset = features.optimal_offset if config.auto_align_offset else float(config.manual_offset_str or 0.0)

            if config.ssc_bpms:
                bpms_to_use = config.ssc_bpms
                final_bpm = float(bpms_to_use[0][1])
            elif getattr(config, "detect_multi_bpm", False) and features.detected_bpms:
                bpms_to_use = features.detected_bpms
                final_bpm = float(bpms_to_use[0][1])
            else:
                bpms_to_use = [(0.0, final_bpm)]

            self.msg_queue.put(("set_timing", (final_bpm, final_offset)))

            chart_mode = str(getattr(config, "chart_mode", "single") or "single").lower().strip()
            diff_token = str(config.difficulty).split()[0].upper()
            export_meter = int("".join(ch for ch in diff_token if ch.isdigit()) or "15")
            selected_meter = min(23, max(8, export_meter))

            # Tự động nhân đôi BPM lưới cho các bài nền chậm (< 115 BPM ở S20, < 125 BPM ở S21-S23)
            # để lưới 1/16 đạt đủ lực NPS chuẩn Boss (giữ nguyên đồng bộ 0ms & giữ nguyên thời lượng Intro tính bằng giây!).
            base_bpm_for_genre = float(final_bpm)
            effective_intro_cfg = float(config.intro_skip_beats)
            half_bpm_thresh = 125.0 if selected_meter >= 21 else (115.0 if selected_meter >= 20 else 0.0)
            if chart_mode in ("single", "double", "halfdouble") and half_bpm_thresh > 0.0 and 65.0 <= base_bpm_for_genre < half_bpm_thresh:
                bpms_to_use = [(float(b_k) * 2.0, round(float(b_v) * 2.0, 3)) for b_k, b_v in bpms_to_use]
                final_bpm = float(bpms_to_use[0][1])
                effective_intro_cfg = float(config.intro_skip_beats) * 2.0
                self.msg_queue.put((
                    "log",
                    f"[HIGH-LEVEL BPM x2] S{selected_meter} on {base_bpm_for_genre:.2f} BPM base -> "
                    f"doubled grid to {final_bpm:.2f} BPM (exact 0ms sync) for proper S{selected_meter} density."
                ))

            if len(bpms_to_use) > 1:
                bpm_range_str = f"{min(v for _, v in bpms_to_use):.1f}-{max(v for _, v in bpms_to_use):.1f} ({len(bpms_to_use)} points)"
                self.msg_queue.put(("log", f"[TIMING | MULTI-BPM] BPM: {bpm_range_str} | Kick Offset: {final_offset:.4f}s"))
            else:
                self.msg_queue.put(("log", f"[TIMING] Confirmed BPM: {final_bpm:.2f} | Kick Offset: {final_offset:.4f}s"))

            timing_map = PiecewiseTimingMap(offset=final_offset, bpms=bpms_to_use)
            total_beats = timing_map.time_to_beat(features.duration)
            total_measures = int(np.ceil(total_beats / 4.0))

            # Tự động nhận diện đoạn ca sĩ cất lời sớm trong phần Intro:
            # - Nhạc Instrumental / beat dạo đầu -> giữ nguyên Intro Beats mặc định (16 beat như cũ).
            # - Nhạc có lời mà ca sĩ hát sớm hơn mốc Intro -> tự động bắt đầu rải nốt ngay tại khuôn cất lời!
            effective_intro_beats, early_vocal_m = AudioAnalyzer.detect_early_vocal_start_beat(
                config.audio_path, timing_map, effective_intro_cfg
            )
            if early_vocal_m is not None and effective_intro_beats < effective_intro_cfg:
                t_voc = timing_map.beat_to_time(effective_intro_beats)
                self.msg_queue.put((
                    "log",
                    f"[VOCAL INTRO] Detected early vocals at M{early_vocal_m:02d} "
                    f"(Beat {effective_intro_beats:.0f}, {t_voc:.1f}s) -> starting chart right on vocal entry."
                ))

            # Tính Rhythmic Drive + Ngữ cảnh âm nhạc HPSS (Vocal/Harmonic vs Trống, Pitch Contour) cho từng measure
            raw_drives = []
            measure_rms = []
            measure_musical_ctx = []
            vocal_sustained_cnt = 0
            for m in range(total_measures):
                d_val, r_val = AudioAnalyzer.compute_measure_rhythmic_drive(
                    features, timing_map, m * 4.0, (m + 1) * 4.0
                )
                m_ctx = AudioAnalyzer.compute_measure_musical_context(
                    features, timing_map, m * 4.0, (m + 1) * 4.0
                )
                # Đoạn Vocal / Piano ngân lắng (nhiều giai điệu, ít trống): không để âm lượng to đánh lừa thành Drop
                if m_ctx["is_vocal_sustained"] and d_val < 0.72:
                    d_val = min(d_val, 0.46)
                    vocal_sustained_cnt += 1
                raw_drives.append(d_val)
                measure_rms.append(r_val)
                measure_musical_ctx.append(m_ctx)

            # Làm mượt ngữ cảnh câu nhạc: tránh 1 measure nhiễu đơn lẻ vọt lên giữa đoạn breakdown êm
            measure_drives = list(raw_drives)
            for m in range(1, total_measures - 1):
                if raw_drives[m - 1] < 0.58 and raw_drives[m + 1] < 0.58 and raw_drives[m] < 0.82:
                    measure_drives[m] = min(raw_drives[m], 0.55)

            # Music Follow mode: start placing notes as soon as mid-level music rises above quiet background floor
            music_follow_on = bool(getattr(config, "music_follow", False))
            if music_follow_on and total_measures >= 4:
                nz_rms = [r for r in measure_rms if r >= 0.08]
                rms_p75_mf = float(np.percentile(nz_rms, 75)) if nz_rms else 0.50
                bg_floor_mf = float(min(measure_rms[:min(4, total_measures)]))
                mid_thresh_mf = max(0.24, bg_floor_mf + 0.10, 0.36 * rms_p75_mf)
                max_scan_m = min(total_measures - 2, max(2, int(effective_intro_beats // 4.0)))
                for m_mf in range(1, max_scan_m):
                    if measure_rms[m_mf] >= mid_thresh_mf or (measure_drives[m_mf] >= 0.42 and measure_rms[m_mf] >= 0.22):
                        mf_beat = float(m_mf * 4.0)
                        if mf_beat < effective_intro_beats:
                            effective_intro_beats = mf_beat
                            t_mf = timing_map.beat_to_time(effective_intro_beats)
                            self.msg_queue.put((
                                "log",
                                f"[MUSIC FOLLOW] Mid-level music detected at M{m_mf:02d} "
                                f"(Beat {effective_intro_beats:.0f}, {t_mf:.1f}s) -> starting notes right on entry + strict audio & melody follow."
                            ))
                        break

            # Tự động nhận diện cấu trúc Điệp khúc / Câu nhạc lặp giai điệu bằng Self-Similarity Matrix (Chroma 12 bán âm)
            phrase_sim_map = AudioAnalyzer.detect_phrase_similarity_map(
                features, timing_map, total_measures
            )
            # Trích xuất lưới xung bắt beat chuẩn DDC theo từng vạch 1/16 (Onset Peak + Bass/Kick + High/Vocal + Sustain)
            ddc_tick_grid = None
            if getattr(config, "ddc_beat_snap", True):
                ddc_tick_grid = AudioAnalyzer.extract_ddc_tick_grid(
                    features, timing_map, total_measures
                )
                ddc_hits = int(np.sum(ddc_tick_grid[:, 0] >= 0.45)) if len(ddc_tick_grid) > 0 else 0
                self.msg_queue.put((
                    "log",
                    f"[DDC BEAT-SNAP] Locked DDC beat grid ({len(ddc_tick_grid)} 1/16 ticks, {ddc_hits} sharp onset peaks + Bass/Vocal separation)."
                ))
            # Detect consecutive repeated measure pairs (M -> M+1) for 3-panel side-triangle motifs
            repeat_pair_measures = AudioAnalyzer.detect_consecutive_repeat_pairs(
                features, timing_map, total_measures, ddc_tick_grid=ddc_tick_grid
            )
            self.msg_queue.put((
                "log",
                f"[MUSICAL EAR] Offline analysis: {vocal_sustained_cnt} sustained vocal/melody bars, "
                f"{len(phrase_sim_map)} repeated chorus/verse phrases, "
                f"{len(repeat_pair_measures)} consecutive repeat pairs."
            ))

            # Nhận diện thể loại bài hát (Chill / Nhẹ Nhàng vs K-Pop / Pop Vocal vs Bùng Nổ / EDM)
            manual_genre = None
            if config.music_genre == "CHILL_SOFT":
                manual_genre = MusicGenre.CHILL_SOFT
            elif config.music_genre == "KPOP_VOCAL":
                manual_genre = MusicGenre.KPOP_VOCAL
            elif config.music_genre == "EXPLOSIVE_EDM":
                manual_genre = MusicGenre.EXPLOSIVE_EDM

            detected_genre, genre_reason = MusicGenreDetector.detect_genre(
                song_title=config.title,
                artist=config.artist,
                audio_features=features,
                bpm=base_bpm_for_genre,
                manual_override=manual_genre
            )
            coop_tier_cfg = str(getattr(config, "coop_difficulty_tier", "AUTO") or "AUTO").upper().strip()
            if chart_mode == "coop_x2":
                # Tôn trọng tuyệt đối cấp độ Co-op người dùng tự chọn (không ép thành Quỷ/Boss trên bài Chill!)
                if coop_tier_cfg == "CHILL":
                    selected_meter = 9
                    detected_genre = MusicGenre.CHILL_SOFT
                    is_stamina_song = False
                    coop_tier = "Tier 1 - CHILL / EASY (~S9/player, recovery holds)"
                elif coop_tier_cfg == "CASUAL":
                    selected_meter = 12
                    is_stamina_song = False
                    coop_tier = "Tier 2 - CASUAL / K-POP (~S12/player)"
                elif coop_tier_cfg == "STANDARD":
                    selected_meter = 14
                    is_stamina_song = False
                    coop_tier = "Tier 3 - STANDARD (~S14/player)"
                elif coop_tier_cfg == "HARD":
                    selected_meter = 16
                    is_stamina_song = False
                    coop_tier = "Tier 4 - HARD / EDM (~S16/player)"
                elif coop_tier_cfg == "BOSS":
                    selected_meter = 18
                    is_stamina_song = True
                    coop_tier = "Tier 5 - BOSS / STAMINA (~S18/player)"
                else:
                    is_stamina_song = MusicGenreDetector.is_stamina_boss_song(
                        measure_drives=measure_drives,
                        measure_rms=measure_rms,
                        bpm=final_bpm,
                        selected_meter=selected_meter,
                        music_genre=detected_genre,
                        chart_mode=chart_mode,
                    )
                    if detected_genre == MusicGenre.CHILL_SOFT:
                        selected_meter = 9
                        coop_tier_cfg = "CHILL"
                        coop_tier = "CHILL / EASY (~S9/player)"
                    elif is_stamina_song:
                        selected_meter = 17
                        coop_tier_cfg = "BOSS"
                        coop_tier = "BOSS STAMINA CO-OP (~S17/player)"
                    elif detected_genre == MusicGenre.KPOP_VOCAL:
                        selected_meter = 12
                        coop_tier_cfg = "CASUAL"
                        coop_tier = "K-POP DANCE CO-OP (~S12/player)"
                    else:
                        selected_meter = 15
                        coop_tier_cfg = "STANDARD"
                        coop_tier = "EDM GROOVE / DROP CO-OP (~S15/player)"
                self.msg_queue.put((
                    "log",
                    f"[CO-OP PROFILE] Co-op x2 tier: {coop_tier}."
                ))
            else:
                is_stamina_song = MusicGenreDetector.is_stamina_boss_song(
                    measure_drives=measure_drives,
                    measure_rms=measure_rms,
                    bpm=final_bpm,
                    selected_meter=selected_meter,
                    music_genre=detected_genre,
                    chart_mode=chart_mode,
                )
            self.msg_queue.put(("log", f"[GENRE] Detected style: {detected_genre} - {genre_reason}"))
            self.msg_queue.put((
                "log",
                f"[STYLE] Layout architecture: {'BOSS STAMINA MARATHON' if is_stamina_song else 'DYNAMIC GROOVE / DROP / BREAKDOWN'}"
            ))

            # Giai đoạn 4: nhận diện build/drop theo CÂU 4 khuôn (onset flux thật nếu có)
            phrase_flux = None
            onset_arr = getattr(features, "onset_profile", None)
            if onset_arr is not None and len(onset_arr) > 0:
                frame_rate = float(getattr(features, "frame_rate", features.sr / float(features.hop_length)))
                phrase_flux = []
                for p_start in range(0, total_measures, 4):
                    p_end = min(p_start + 4, total_measures)
                    f0 = int(timing_map.beat_to_time(p_start * 4.0) * frame_rate)
                    f1 = int(timing_map.beat_to_time(p_end * 4.0) * frame_rate)
                    f0 = max(0, min(f0, len(onset_arr) - 1))
                    f1 = max(f0 + 1, min(f1, len(onset_arr)))
                    phrase_flux.append(float(np.mean(onset_arr[f0:f1])))

            measure_roles = SectionPlanner.detect_measure_roles(
                measure_drives, measure_rms, total_measures,
                timing_map=timing_map, phrase_flux=phrase_flux,
                is_stamina_song=is_stamina_song
            )
            self.msg_queue.put((
                "log",
                "[PHRASE ROLES] " + ", ".join(
                    f"{role}={count}" for role, count in sorted(Counter(measure_roles).items())
                )
            ))

            # Chạy Andamiro Musical Brain (Cách 3) nếu người dùng đã train và đặt file `assets/models/andamiro_brain.pt`,
            # hoặc dùng Micro-ML Step Placer mặc định.
            andamiro_brain = AndamiroBrainAdvisor()
            brain_pred = None
            ml_placer = MLStepPlacer()
            ml_grid_probs = None
            ml_bundle = None
            ml_stream_hints = {}
            if andamiro_brain.is_ready:
                self.msg_queue.put(("progress", 36))
                self.msg_queue.put(("log", "[ANDAMIRO BRAIN] Loaded Andamiro 2-tier 36D model -> analyzing full track..."))
                brain_pred = andamiro_brain.predict(config.audio_path, timing_map, selected_meter)
                if brain_pred is not None:
                    ml_grid_probs = brain_pred["grid_probs"][:, :3]
                    # Tinh chỉnh measure_roles toàn diện bằng AndamiroBrain v2 + RMS/Drive:
                    # 1) Bảo vệ mở bài chill (Warmup), cấm tung skill khó ở 17% đầu bài
                    # 2) Bắt trúng mọi cú Drop / Điệp khúc thật (kể cả Drop 1 nửa đầu bài!)
                    # 3) Làm mượt block Climax liên tiếp (loại bỏ đỉnh giả 1 khuôn hoặc đứt quãng giữa Drop)
                    role_p = brain_pred["measure_role_probs"]
                    n_rp = min(total_measures, len(role_p), len(ml_grid_probs) // 16)
                    brain_m_notes = [float(np.sum(ml_grid_probs[m * 16:(m + 1) * 16, 0])) for m in range(n_rp)]

                    active_rms = [measure_rms[m] for m in range(total_measures) if measure_rms[m] >= 0.20]
                    rms_med = float(np.median(active_rms)) if active_rms else 0.50
                    rms_q70 = float(np.percentile(active_rms, 70)) if active_rms else 0.60
                    active_bn = [v for v in brain_m_notes if v >= 3.0]
                    bn_q72 = float(np.percentile(active_bn, 72)) if active_bn else 10.5
                    warmup_end_m = 4 if is_stamina_song else max(8, min(18, int(round(total_measures * 0.17))))

                    for m_i in range(n_rp):
                        if measure_roles[m_i] in ("REST", "ENDING") or m_i >= total_measures - 3:
                            continue
                        top_cls = int(role_p[m_i].argmax())
                        # A. Bảo vệ mở bài chill
                        if m_i < warmup_end_m and not is_stamina_song:
                            if top_cls == 1 and m_i < 8 and measure_rms[m_i] < rms_med:
                                measure_roles[m_i] = "BREAKDOWN"
                            elif measure_rms[m_i] < rms_q70 + 0.05:
                                measure_roles[m_i] = "WARMUP"
                            continue

                        # B. Breakdown & Drop (CLIMAX) sau đoạn mở đầu
                        if (float(role_p[m_i, 1]) >= 0.45 or top_cls == 1) and measure_drives[m_i] < 0.55:
                            measure_roles[m_i] = "BREAKDOWN"
                        elif not is_stamina_song and detected_genre != MusicGenre.CHILL_SOFT:
                            is_drop_bar = (
                                measure_drives[m_i] >= 0.64
                                and measure_rms[m_i] >= max(0.58, rms_med)
                                and (
                                    top_cls in (4, 5)
                                    or float(role_p[m_i, 4] + role_p[m_i, 5]) >= 0.44
                                    or brain_m_notes[m_i] >= max(10.3, bn_q72)
                                )
                            )
                            if is_drop_bar:
                                measure_roles[m_i] = "CLIMAX"
                            elif (
                                measure_roles[m_i] == "CLIMAX"
                                and brain_m_notes[m_i] < max(9.6, bn_q72 - 0.8)
                                and top_cls not in (4, 5)
                            ):
                                measure_roles[m_i] = "RAMP"

                    # C. Làm mượt block Drop liên tiếp (bắc cầu 1 khuôn giữa Chorus + xóa gai đơn lẻ 1 khuôn)
                    for m_i in range(1, total_measures - 1):
                        if (
                            measure_roles[m_i - 1] == "CLIMAX"
                            and measure_roles[m_i + 1] == "CLIMAX"
                            and measure_rms[m_i] >= rms_med * 0.95
                            and measure_drives[m_i] >= 0.60
                        ):
                            measure_roles[m_i] = "CLIMAX"
                    for m_i in range(1, total_measures - 1):
                        if (
                            measure_roles[m_i] == "CLIMAX"
                            and measure_roles[m_i - 1] != "CLIMAX"
                            and measure_roles[m_i + 1] != "CLIMAX"
                        ):
                            measure_roles[m_i] = "RAMP"

                    # Tìm các khoảng Drop liên hoàn để ghi log rõ ràng
                    drop_spans = []
                    cur_s = None
                    for m_i, r_name in enumerate(measure_roles):
                        if r_name == "CLIMAX" and cur_s is None:
                            cur_s = m_i
                        elif r_name != "CLIMAX" and cur_s is not None:
                            drop_spans.append(f"M{cur_s:02d}-M{m_i - 1:02d}")
                            cur_s = None
                    if cur_s is not None:
                        drop_spans.append(f"M{cur_s:02d}-M{total_measures - 1:02d}")

                    self.msg_queue.put((
                        "log",
                        f"[ANDAMIRO BRAIN] Completed musicality inference ({len(ml_grid_probs)} 1/16 ticks, {len(role_p)} bars)."
                    ))
                    self.msg_queue.put((
                        "log",
                        "[PHRASE ROLES (BRAIN V2)] "
                        + ", ".join(f"{role}={count}" for role, count in sorted(Counter(measure_roles).items()))
                        + (f" | Drops: {', '.join(drop_spans)}" if drop_spans else "")
                    ))
            elif ml_placer.is_ready:
                self.msg_queue.put(("progress", 36))
                self.msg_queue.put(("log", "[ML] Predicting 1/16 step probabilities via Micro-ML Step Placer..."))
                ml_bundle = ml_placer.predict_step_guidance(
                    config.audio_path, timing_map, selected_meter
                )
                # Grid probs VẪN lấy từ legacy net (bit-identical Giai đoạn 4).
                ml_grid_probs = ml_bundle["grid_probs"] if ml_bundle else None
                ml_stream_hints = (ml_bundle.get("stream_hints") or {}) if ml_bundle else {}
                self.msg_queue.put((
                    "log",
                    f"[ML-STREAM] hints={len(ml_stream_hints)} rows={0 if ml_grid_probs is None else len(ml_grid_probs)}"
                ))

            # Xác định sớm chế độ Beat Sync & Drop Skills để tách sạch pipeline DDC vs Andamiro vs Hybrid
            bs_mode_norm = str(getattr(config, "beat_sync_mode", "ANDAMIRO") or "ANDAMIRO").upper().strip()
            want_ddc = (bs_mode_norm == "DDC")
            want_hybrid = (bs_mode_norm == "HYBRID")
            sf_profile = SkillFocus.build_combo_profile(getattr(config, "skill_focus", "MIX"))
            skill_focus_key = sf_profile["key"]
            active_drop_skills = tuple(sf_profile["skills"])

            # Nhận diện các đoạn nhạc chậm / nghỉ ngân bằng mạng DDC Neural (chỉ áp cho chế độ DDC;
            # chế độ Andamiro dùng thẳng cảm âm SectionPlanner + AndamiroBrain để không biến hàng chục khuôn synth/drop thành Hold!)
            if want_ddc:
                try:
                    ddc_slow_pred = DDCOnsetPredictor()
                    if ddc_slow_pred.is_ready:
                        ddc_slow_mask = ddc_slow_pred.detect_slow_measures(
                            audio_path=config.audio_path,
                            timing_map=timing_map,
                            total_measures=total_measures,
                            intro_skip_beats=effective_intro_beats,
                        )
                        neural_slow_bars = []
                        for m_i in range(max(2, int(effective_intro_beats // 4.0)), max(0, total_measures - 2)):
                            if (
                                ddc_slow_mask[m_i]
                                and measure_roles[m_i] not in ("REST", "ENDING")
                                and not (measure_drives[m_i] >= 0.72 and measure_rms[m_i] >= 0.58)
                            ):
                                measure_roles[m_i] = "BREAKDOWN"
                                neural_slow_bars.append(m_i)
                        if neural_slow_bars:
                            spans_s = []
                            st_s = prev_s = neural_slow_bars[0]
                            for x_m in neural_slow_bars[1:]:
                                if x_m == prev_s + 1:
                                    prev_s = x_m
                                else:
                                    spans_s.append(f"M{st_s:02d}-M{prev_s:02d}" if prev_s > st_s else f"M{st_s:02d}")
                                    st_s = prev_s = x_m
                            spans_s.append(f"M{st_s:02d}-M{prev_s:02d}" if prev_s > st_s else f"M{st_s:02d}")
                            self.msg_queue.put((
                                "log",
                                f"[NEURAL SLOW-REST] Detected {len(neural_slow_bars)} slow bars -> Long Hold / Tap-Hold: {', '.join(spans_s)}"
                            ))
                except Exception as slow_err:
                    self.msg_queue.put(("log", f"[NEURAL SLOW-REST] Skipped: {slow_err}"))

            # Phát hiện khuôn nhạc XUỐNG (dip) rõ rệt: trong DDC giữ nguyên; trong Andamiro chỉ bắt khi nhạc tụt sâu thật sự (< 0.62 * med)
            # để không cắt vụn mạch chạy bằng các khuôn Hold lẻ 1 bar!
            enable_tap_hold_rest = bool(config.enable_hold_streams)
            if selected_meter >= 15 and enable_tap_hold_rest:
                dip_bars = []
                dip_d_ratio = 0.78 if want_ddc else 0.64
                dip_d_ceil = 0.68 if want_ddc else 0.54
                dip_r_ratio = 0.80 if want_ddc else 0.66
                for m_i in range(max(2, int(effective_intro_beats // 4.0)), max(0, total_measures - 3)):
                    if measure_roles[m_i] not in ("CLIMAX", "RAMP", "WARMUP"):
                        continue
                    lo_i, hi_i = max(0, m_i - 4), min(total_measures, m_i + 5)
                    nb_d = [measure_drives[k] for k in range(lo_i, hi_i) if k != m_i and measure_rms[k] >= 0.12]
                    nb_r = [measure_rms[k] for k in range(lo_i, hi_i) if k != m_i and measure_rms[k] >= 0.12]
                    if len(nb_d) < 4:
                        continue
                    med_d, med_r = float(np.median(nb_d)), float(np.median(nb_r))
                    drive_dip = measure_drives[m_i] < dip_d_ratio * med_d and measure_drives[m_i] < dip_d_ceil
                    rms_dip = measure_rms[m_i] < dip_r_ratio * med_r and measure_rms[m_i] >= 0.12 and measure_drives[m_i] < 0.72
                    if drive_dip or rms_dip:
                        dip_bars.append(m_i)
                for m_i in dip_bars:
                    measure_roles[m_i] = "BREAKDOWN"
                if dip_bars:
                    self.msg_queue.put((
                        "log",
                        "[DIP REST] Low-energy dip bars -> Tap-Hold rest: " + ", ".join(f"M{m_i}" for m_i in dip_bars[:14])
                        + (" ..." if len(dip_bars) > 14 else "")
                    ))

            self.msg_queue.put(("log", "[2/5] Loading XSanity pattern library (Sub-measure)..."))
            self.msg_queue.put(("progress", 40))

            patterns_dir = resource_path("assets", "patterns")
            selector = PatternSelector(patterns_dir)
            self.msg_queue.put(("log", f"[LIBRARY] Loaded {len(selector.loaded_patterns)} patterns from library."))

            current_foot_state = FootState()
            current_foot_state.reset_initial(timing_map.beat_to_time(0.0))

            event_map: Dict[float, str] = {}
            existing_beat_keys: set = set()
            all_trace_events: List[FootTraceEvent] = []
            pattern_usage: Dict[str, int] = {}

            self.msg_queue.put(("log", f"[3/5] Running Sub-measure Chaining pipeline across {total_measures} measures..."))
            self.msg_queue.put(("progress", 46))

            # Nạp level profile để lấy category phù hợp từ level_profiles.json
            profiles_path = resource_path("assets", "config", "level_profiles.json")
            level_key = f"S{selected_meter}"
            profile_categories = ["Runs"]
            profiles = {}
            if os.path.exists(profiles_path):
                with open(profiles_path, "r", encoding="utf-8") as pf:
                    profiles = json.load(pf)
                if level_key in profiles:
                    profile_categories = profiles[level_key].get("allowed_patterns", ["Runs"])

            # Map category tên trong profile sang category trong adapter
            category_map = {
                "Runs-4": "Runs", "Runs-6": "Runs", "Runs-8": "Runs",
                "Runs-12": "Runs", "Runs-16": "Runs",
                "Stairs": "Stairs", "Twists": "Twists", "Drills": "Drills",
                "Jacks": "Jacks", "Brackets": "Brackets", "Holds": "Holds",
                "Jumps": "Jumps", "Hold-Conflicts": "Holds"
            }
            mapped_cats = list(set(category_map.get(c, c) for c in profile_categories))
            if not mapped_cats:
                mapped_cats = ["Runs"]

            # Nếu người dùng bật AI Chart Director và đã nhập API Key -> Gọi AI phân tích & biên đạo
            ai_measure_directives = {}
            judge_report: Optional[JudgeReviewReport] = None
            if config.use_ai_director:
                if config.ai_api_key:
                    self.msg_queue.put(("progress", 48))
                    prov_display = AI_PROVIDERS.get(config.ai_provider, {}).get("display", config.ai_provider)
                    self.msg_queue.put(("log", f"[AI MAKER] Đang gọi {prov_display} nghe nhạc & lên kịch bản bản thảo..."))
                    directives = []
                    try:
                        directives = direct_chart(
                            provider=config.ai_provider,
                            api_key=config.ai_api_key,
                            audio_path=config.audio_path,
                            timing_map=timing_map,
                            total_measures=total_measures,
                            selected_meter=selected_meter,
                            measure_drives=measure_drives,
                            measure_rms=measure_rms,
                            log_fn=lambda s: self.msg_queue.put(("log", s)),
                            ml_stream_hints=ml_stream_hints,
                            song_title=config.title,
                            music_genre=detected_genre,
                            measure_musical_ctx=measure_musical_ctx,
                            phrase_sim_map=phrase_sim_map,
                        )
                    except Exception as ai_err:
                        self.msg_queue.put(("log", f"[AI DIRECTOR LỖI] {ai_err}"))
                        self.msg_queue.put(("log", "[AI DIRECTOR] Tự động chuyển sang chế độ Offline Section Planner tối ưu!"))
                        directives = []

                    # ─── ACTOR-CRITIC: VÒNG LẶP 2 AI PHẢN BIỆN & TỰ SỬA (TỐI ĐA 2 LƯỢT) ───
                    if config.use_ai_judge and directives:
                        try:
                            judge_prov, judge_key = self._resolve_judge_credentials(config)
                            if (config.judge_provider or config.ai_provider) != config.ai_provider and not config.judge_api_key:
                                self.msg_queue.put((
                                    "log",
                                    f"[GIÁM KHẢO AI] Chưa có key riêng cho {(config.judge_provider or '').upper()} -> dùng cùng nhà cung cấp {config.ai_provider.upper()}."
                                ))

                            judge_display = AI_PROVIDERS.get(judge_prov, {}).get("display", judge_prov)
                            maker_display = AI_PROVIDERS.get(config.ai_provider, {}).get("display", config.ai_provider)

                            for ai_round in range(1, 3):
                                self.msg_queue.put(("progress", 54 + ai_round * 2))
                                self.msg_queue.put((
                                    "log",
                                    f"[GIÁM KHẢO AI - Vòng {ai_round}/2] Đang soi kịch bản qua {judge_display} và chấm điểm 3 trụ cột..."
                                ))
                                judge_report = AIChartJudge.review_draft(
                                    provider=judge_prov,
                                    api_key=judge_key,
                                    song_title=config.title,
                                    selected_meter=selected_meter,
                                    total_measures=total_measures,
                                    timing_map=timing_map,
                                    measure_drives=measure_drives,
                                    measure_rms=measure_rms,
                                    directives=directives,
                                    log_fn=lambda s: self.msg_queue.put(("log", s)),
                                )

                                if not judge_report or judge_report.overall_score >= 90 or not judge_report.critique_items:
                                    score_val = judge_report.overall_score if judge_report else 90
                                    self.msg_queue.put((
                                        "log",
                                        f"[GIÁM KHẢO AI - Vòng {ai_round}/2] Điểm tổng thể: {score_val}/100 — Chốt kịch bản!"
                                    ))
                                    break

                                self.msg_queue.put((
                                    "log",
                                    f"[GIÁM KHẢO AI - Vòng {ai_round}/2] Điểm: {judge_report.overall_score}/100 "
                                    f"({len(judge_report.critique_items)} góp ý). {maker_display} đang tự sửa theo phê bình..."
                                ))
                                try:
                                    directives = refine_directives_with_critique(
                                        provider=config.ai_provider,
                                        api_key=config.ai_api_key,
                                        song_title=config.title,
                                        selected_meter=selected_meter,
                                        total_measures=total_measures,
                                        timing_map=timing_map,
                                        measure_drives=measure_drives,
                                        measure_rms=measure_rms,
                                        directives=directives,
                                        critique_items=judge_report.critique_items,
                                        general_verdict=judge_report.general_verdict,
                                        log_fn=lambda s: self.msg_queue.put(("log", s)),
                                    )
                                except Exception as ref_err:
                                    self.msg_queue.put((
                                        "log",
                                        f"[AI MAKER REFINE LỖI] {ref_err} -> Fallback sang apply_critique_to_directives."
                                    ))
                                    directives = AIChartJudge.apply_critique_to_directives(
                                        directives,
                                        judge_report.critique_items,
                                        log_fn=lambda s: self.msg_queue.put(("log", s)),
                                    )
                        except Exception as judge_err:
                            self.msg_queue.put(("log", f"[GIÁM KHẢO AI LỖI] {judge_err} -> Tự động dùng bản thảo hiện tại để tạo chart."))

                    for d_item in directives:
                        for m_i in range(d_item.start_measure, d_item.end_measure + 1):
                            ai_measure_directives[m_i] = d_item
                else:
                    self.msg_queue.put((
                        "log",
                        "[AI DIRECTOR] Chưa nhập API Key -> Tự động dùng chế độ Offline Micro-ML + Auto-Mirror đối xứng."
                    ))

            global_cursor = 0.0  # Track global cursor across measures
            last_active_measure = SectionPlanner.find_last_active_measure(measure_drives, measure_rms)
            # Trần độ dài run 1/16 tối đa theo BPM & cấp độ chuẩn Andamiro Arcade (tránh S21-S23 ở 180+ BPM thành tường sấy S26!)
            s_prof = profiles.get(level_key, {}) if isinstance(profiles, dict) else {}
            try:
                max_16th_run_cap = int(s_prof.get("max_stream_length", 64 if selected_meter <= 20 else 96))
            except (TypeError, ValueError):
                max_16th_run_cap = 64 if selected_meter <= 20 else 96
            if selected_meter <= 16:
                try:
                    from src.chart_validator import _load_run_rules
                    p90_v = _load_run_rules().get(level_key, {}).get("1/16", {}).get("len_p90")
                    if p90_v is not None:
                        max_16th_run_cap = min(max_16th_run_cap, int(float(p90_v)))
                except Exception:
                    pass
            elif selected_meter >= 18:
                avg_bpm_cap = float(final_bpm) if (final_bpm and final_bpm > 0) else 160.0
                marathon_any_cfg = (chart_mode in ("single", "double", "halfdouble")) and bool(getattr(config, "andamiro_marathon", False))
                if marathon_any_cfg:
                    if selected_meter >= 21:
                        max_16th_run_cap = 9999 if avg_bpm_cap < 190.0 else 128
                    else:
                        # Extended stamina stream caps for Marathon S18-S20 (Eurobeat S18 / Gargoyle S20 flow)
                        mar_s18_20 = {18: 128, 19: 192, 20: 384} if avg_bpm_cap < 190.0 else {18: 64, 19: 96, 20: 128}
                        max_16th_run_cap = mar_s18_20.get(selected_meter, 128)
                elif selected_meter >= 21:
                    # Smooth 1/16 stream cap by real BPM for non-marathon boss charts
                    if avg_bpm_cap >= 185.0:
                        boss_cap_map = {21: 48, 22: 64, 23: 96}
                    elif avg_bpm_cap >= 165.0:
                        boss_cap_map = {21: 64, 22: 96, 23: 160}
                    else:
                        boss_cap_map = {21: 96, 22: 192, 23: 512}
                    max_16th_run_cap = boss_cap_map.get(selected_meter, 96)
            consec_16th_notes = 0
            critique_items = list(getattr(judge_report, "critique_items", []) or []) if judge_report is not None else []
            critique_applied: List[str] = []

            def _phrase_critiques(p_start: int, p_end: int) -> List[CritiqueItem]:
                """Chỉ áp critique cho measure thuộc phrase hiện tại (không sửa phrase đã commit)."""
                clipped = []
                for c in critique_items:
                    if int(c.end_measure) < p_start or int(c.start_measure) >= p_end:
                        continue
                    s = max(p_start, min(p_end - 1, int(c.start_measure)))
                    e = max(s, min(p_end - 1, int(c.end_measure)))
                    clipped.append(CritiqueItem(
                        start_measure=s, end_measure=e, issue_type=c.issue_type,
                        reason=c.reason, suggested_mode=c.suggested_mode,
                        suggested_meter=c.suggested_meter, suggested_style=c.suggested_style
                    ))
                return clipped

            # Xác định các điểm Đột Phá / Drop chính của bài hát để chèn Hold Nghỉ Lấy Đà (Breakthrough Hold)
            breakthrough_drops = GimmickPlanner.identify_drop_measures(
                total_measures=total_measures,
                measure_drives=measure_drives,
                directives=list(directives) if ('directives' in locals() and directives) else None,
                measure_roles=measure_roles,
            )
            # Chỉ kích hoạt pre_drop_hold_measures ngay trước khi mở màn một cú Drop thật (CLIMAX sau đoạn không phải CLIMAX)
            drop_starts = [
                dm for dm in breakthrough_drops
                if 4 <= dm < total_measures and measure_roles[dm] == "CLIMAX" and measure_roles[dm - 1] != "CLIMAX"
            ]
            if not drop_starts:
                drop_starts = [
                    m_i for m_i in range(4, total_measures - 1)
                    if measure_roles[m_i] == "CLIMAX" and measure_roles[m_i - 1] != "CLIMAX"
                ][:5]
            pre_drop_hold_measures = {dm - 1 for dm in drop_starts if dm >= 4}
            pre_drop_ramp_measures = {
                dm - 2 for dm in drop_starts
                if dm >= 6 and measure_roles[dm - 2] not in ("CLIMAX", "BREAKDOWN", "REST")
            }
            if pre_drop_hold_measures:
                self.msg_queue.put((
                    "log",
                    f"[BREAKTHROUGH DROP] Scheduled escalating 1/4->1/8->1/16 buildup & Drop-Impact Jump/Bracket at: "
                    + ", ".join(f"M{m:02d}->Drop M{m+1:02d}" for m in sorted(pre_drop_hold_measures))
                ))
            drop_ord_map: Dict[int, int] = {
                dm: idx for idx, dm in enumerate(sorted(m_pre + 1 for m_pre in pre_drop_hold_measures))
            }

            # Sinh theo CÂU 4 khuôn (mặc định Andamiro) HOẶC chạy DDC Neural Beat-Sync nếu người dùng chọn
            self.msg_queue.put(("log", f"[SKILL FOCUS] PIU RISE Drop Skills: {sf_profile['badge']}"))

            all_measure_plans: Dict[int, Any] = {}
            ddc_used = False
            ddc_stats: Dict[str, Any] = {}
            ddc_musical_signals: Dict[str, Any] = {}
            eff_listen_mode = str(getattr(config, "audio_listen_mode", "FAST") or "FAST").upper().strip()
            if eff_listen_mode == "DEEP_STEM" and float(features.duration) > 600.0:
                eff_listen_mode = "FAST"
                self.msg_queue.put((
                    "log",
                    f"[LONG TRACK] Audio is {features.duration/60.0:.1f} min (>10 min) -> automatically using Fast HPSS mode for speed and low memory."
                ))
            if want_ddc:
                ddc_gen = DDCBeatSyncGenerator()
                if ddc_gen.is_ready:
                    event_map, all_trace_events, all_measure_plans, pattern_usage, ddc_stats = ddc_gen.generate(
                        audio_path=config.audio_path,
                        timing_map=timing_map,
                        total_measures=total_measures,
                        intro_skip_beats=effective_intro_beats,
                        last_active_measure=last_active_measure,
                        selected_meter=selected_meter,
                        measure_roles=measure_roles,
                        measure_drives=measure_drives,
                        measure_rms=measure_rms,
                        level_profiles=profiles,
                        detected_genre=detected_genre,
                        phrase_sim_map=phrase_sim_map,
                        pre_drop_hold_measures=pre_drop_hold_measures,
                        ddc_tick_grid=ddc_tick_grid,
                        strict_no_crossover=config.strict_no_crossover,
                        is_stamina_song=is_stamina_song,
                        skill_focus=skill_focus_key,
                        repeat_pair_measures=repeat_pair_measures,
                        measure_musical_ctx=measure_musical_ctx,
                        brain_grid_probs=ml_grid_probs,
                        audio_listen_mode=eff_listen_mode,
                        marathon_mode=(chart_mode in ("single", "double", "halfdouble") and bool(getattr(config, "andamiro_marathon", False))),
                        music_follow=music_follow_on,
                        log_fn=lambda s: self.msg_queue.put(("log", s)),
                        progress_cb=lambda p: self.msg_queue.put(("progress", p)),
                    )
                    ddc_used = True
                    ddc_musical_signals = getattr(ddc_gen, "last_musical_signals", {}) or {}
                    if ddc_musical_signals.get("refined_measure_roles"):
                        measure_roles = list(ddc_musical_signals["refined_measure_roles"])
                    s3_steps = int(pattern_usage.get("DDC_Side3Triangle", 0))
                    if s3_steps > 0:
                        self.msg_queue.put((
                            "log",
                            f"[SIDE-3 TRIANGLE] Placed {s3_steps} Left-3 -> Right-3 triangle steps on repeated measure pairs."
                        ))
                else:
                    self.msg_queue.put((
                        "log",
                        "[RHYTHM BEAT] Missing assets/models/ddc_onset_net.pt -> falling back to Andamiro Pattern mode."
                    ))

            # Chế độ lai cho Andamiro Pattern:
            # - Đoạn nghỉ / mở bài / breakdown: bám beat 100Hz bằng mạng DDC (khi tích Marathon: đoạn nghỉ đi Hold chân chéo liên tục!)
            # - Đoạn Drop / Cao trào: dập thẳng khuôn mẫu Andamiro arcade (khi tích Marathon: chạy stream liên hoàn trên toàn bộ đoạn sôi động!)
            andamiro_marathon_on = (
                (not ddc_used)
                and (chart_mode in ("single", "double", "halfdouble"))
                and bool(getattr(config, "andamiro_marathon", False))
            )
            hybrid_spans: Dict[int, Tuple[int, List[Tuple[float, str]]]] = {}
            calm_owner: Dict[int, int] = {}
            hybrid_span_mirror: Dict[int, bool] = {}
            if not ddc_used:
                intro_bar_idx = max(0, int(effective_intro_beats // 4.0))
                calm_measures_set = set()
                for m_c in range(intro_bar_idx, min(total_measures, last_active_measure + 1)):
                    if m_c in ai_measure_directives:
                        continue
                    r_c = measure_roles[m_c]
                    d_c = measure_drives[m_c]
                    if r_c in ("BREAKDOWN", "COOLDOWN", "ENDING"):
                        calm_measures_set.add(m_c)
                    elif want_hybrid and r_c in ("INTRO", "WARMUP", "REST"):
                        calm_measures_set.add(m_c)
                    elif want_hybrid and r_c == "RAMP" and d_c < 0.72:
                        calm_measures_set.add(m_c)
                    elif r_c == "WARMUP" and d_c < (0.60 if andamiro_marathon_on else 0.62):
                        calm_measures_set.add(m_c)
                    elif andamiro_marathon_on and m_c == last_active_measure:
                        calm_measures_set.add(m_c)
                # Ở chế độ Marathon: loại bỏ các khuôn nghỉ lẻ 1 bar lọt thỏm giữa chuỗi chạy dài (chỉ giữ đoạn nghỉ thật >= 2 khuôn & khuôn kết bài!)
                if andamiro_marathon_on and calm_measures_set:
                    calm_measures_set = {
                        mc for mc in calm_measures_set
                        if mc >= last_active_measure - 1
                        or (mc - 1) in calm_measures_set
                        or (mc + 1) in calm_measures_set
                    }
                try:
                    ddc_hybrid = DDCBeatSyncGenerator()
                    if ddc_hybrid.is_ready and calm_measures_set:
                        hybrid_spans = ddc_hybrid.generate_hybrid_calm_spans(
                            audio_path=config.audio_path,
                            timing_map=timing_map,
                            total_measures=total_measures,
                            intro_skip_beats=effective_intro_beats,
                            last_active_measure=last_active_measure,
                            selected_meter=selected_meter,
                            measure_roles=measure_roles,
                            measure_drives=measure_drives,
                            measure_rms=measure_rms,
                            level_profiles=profiles,
                            detected_genre=detected_genre,
                            ddc_tick_grid=ddc_tick_grid,
                            calm_measures=calm_measures_set,
                            marathon_hold_walk=andamiro_marathon_on,
                            strict_no_crossover=config.strict_no_crossover,
                            measure_musical_ctx=measure_musical_ctx,
                        )
                        for s_m, (e_m, _) in hybrid_spans.items():
                            for mm_h in range(s_m, e_m + 1):
                                calm_owner[mm_h] = s_m
                        if andamiro_marathon_on:
                            self.msg_queue.put((
                                "log",
                                f"[ANDAMIRO MARATHON] Marathon enabled (Continuous 1/16 streams | {len(calm_owner)} rest bars with crossover hold-walks)."
                            ))
                        elif calm_owner:
                            self.msg_queue.put((
                                "log",
                                f"[ANDAMIRO HYBRID] {len(calm_owner)} calm/intro bars using DDC beat-sync | Drops using Andamiro patterns."
                            ))
                except Exception as hyb_err:
                    self.msg_queue.put(("log", f"[ANDAMIRO HYBRID] Skipped calm DDC spans: {hyb_err}"))

            phrase_motifs: Dict[int, set] = {}  # Lưu fingerprint vũ đạo từng câu 4 khuôn (Mirror câu 4/8 & Điệp khúc 2)
            phrase_roles_by_idx: Dict[int, str] = {}
            used_hold_stream_once: bool = False
            andamiro_drop_phrases = sorted({
                m_d // 4 for m_d in range(4, max(5, total_measures - 2))
                if measure_roles[m_d] in ("CLIMAX", "PRE_DROP")
            })
            andamiro_drop_ord = {p_d: i_d for i_d, p_d in enumerate(andamiro_drop_phrases)}
            def _close_any_open_holds(at_beat: float) -> None:
                nonlocal current_foot_state, global_cursor
                if not current_foot_state.active_holds:
                    return
                cb = round(max(float(at_beat), float(global_cursor)), 4)
                arr_cl = ["0", "0", "0", "0", "0"]
                for ln_cl in list(current_foot_state.active_holds.keys()):
                    arr_cl[ln_cl] = "3"
                r_cl = "".join(arr_cl)
                ok_cl, nst_cl, c_cl, rsn_cl, l_cl, r_cl_a = FootSolver.solve_row_assignment(
                    current_foot_state, r_cl, cb, timing_map, selected_meter, False
                )
                if not ok_cl or nst_cl is None:
                    return
                cb_key = int(round(cb * 10000.0))
                if cb_key in existing_beat_keys:
                    ex_b = next((eb for eb in event_map if abs(eb - cb) < 1e-4), None)
                    if ex_b is not None:
                        ex_r = list(event_map[ex_b])
                        for ln_cl in list(current_foot_state.active_holds.keys()):
                            if ex_r[ln_cl] == "0":
                                ex_r[ln_cl] = "3"
                        event_map[ex_b] = "".join(ex_r)
                else:
                    event_map[cb] = r_cl
                    existing_beat_keys.add(cb_key)
                all_trace_events.append(FootTraceEvent(
                    beat=cb,
                    time_sec=timing_map.beat_to_time(cb),
                    row=r_cl,
                    left_assigned=l_cl,
                    right_assigned=r_cl_a,
                    active_holds=dict(nst_cl.active_holds),
                    orientation_before=current_foot_state.body_facing.value,
                    orientation_after=nst_cl.body_facing.value,
                    transition_cost=c_cl,
                    accumulated_load_after=nst_cl.load_tracker.accumulated_load,
                    movement_family="RECOVERY_STEP",
                    pattern_name="HoldSafeClose",
                    notes_or_reasons=rsn_cl,
                ))
                current_foot_state = nst_cl
                global_cursor = max(global_cursor, cb + 0.25)

            for p_start in ([] if ddc_used else range(0, total_measures, 4)):
                p_idx_cur = p_start // 4
                p_end = min(p_start + 4, total_measures)
                self.msg_queue.put(("progress", 62 + int(16 * p_end / max(1, total_measures))))
                role_counts = Counter(measure_roles[m] for m in range(p_start, p_end))
                phrase_role = max(role_counts, key=role_counts.get) if role_counts else "RAMP"
                phrase_roles_by_idx[p_idx_cur] = phrase_role
                # Đối xứng câu nhạc 4/8 khuôn (Phrasing): 4 khuôn sau Mirror(Motif A) của 4 khuôn đầu, hoặc khớp Điệp khúc lặp!
                src_motif_p = phrase_sim_map.get(p_idx_cur)
                if src_motif_p is not None and src_motif_p in phrase_motifs:
                    cur_motif_fps = phrase_motifs.get(src_motif_p)
                elif (
                    p_idx_cur % 2 == 1
                    and (p_idx_cur - 1) in phrase_motifs
                    and phrase_role == phrase_roles_by_idx.get(p_idx_cur - 1)
                    and phrase_role not in ("BREAKDOWN", "REST", "ENDING")
                ):
                    cur_motif_fps = phrase_motifs.get(p_idx_cur - 1)
                else:
                    cur_motif_fps = None
                local_crits = _phrase_critiques(p_start, p_end)

                if local_crits:
                    snap_state = current_foot_state.clone()
                    snap_cursor = global_cursor
                    snap_event_map = dict(event_map)
                    snap_beat_keys = set(existing_beat_keys)
                    snap_trace_len = len(all_trace_events)
                    snap_usage = dict(pattern_usage)
                    snap_consec_16th = consec_16th_notes
                    snap_used_hold_stream = used_hold_stream_once
                else:
                    snap_state = None

                phrase_applied: List[str] = []
                phrase_notes = 0
                attempts_seq = (0, 1) if local_crits else (0,)
                for attempt in attempts_seq:
                    if local_crits and attempt > 0 and snap_state is not None:
                        current_foot_state = snap_state.clone()
                        global_cursor = snap_cursor
                        event_map = dict(snap_event_map)
                        existing_beat_keys = set(snap_beat_keys)
                        del all_trace_events[snap_trace_len:]
                        pattern_usage = dict(snap_usage)
                        consec_16th_notes = snap_consec_16th
                        used_hold_stream_once = snap_used_hold_stream
                    phrase_plans: Dict[int, Any] = {}
                    cur_phrase_fps: set = set()
                    phrase_notes = 0

                    for m in range(p_start, p_end):
                        m_start_beat = m * 4.0
                        m_end_beat = (m + 1) * 4.0

                        if global_cursor > m_end_beat - 0.01:
                            continue

                        ml_slice = None
                        if ml_grid_probs is not None and (m + 1) * 16 <= len(ml_grid_probs):
                            ml_slice = ml_grid_probs[m * 16:(m + 1) * 16]

                        if m in ai_measure_directives:
                            if m * 4.0 < effective_intro_beats:
                                continue
                            plan = GeminiChartDirector.directive_to_measure_plan(
                                directive=ai_measure_directives[m],
                                measure_idx=m,
                                selected_meter=selected_meter,
                                timing_map=timing_map,
                                mapped_cats=mapped_cats,
                                level_profiles=profiles,
                                drive=measure_drives[m],
                                rms_val=measure_rms[m],
                                total_measures=total_measures,
                                ml_measure_probs=ml_slice,
                                music_genre=detected_genre
                            )
                            # AI directive giữ nguyên chữ ký; khi là BREAKDOWN, 100% bố trí nốt HOLD dài nghỉ chân
                            if measure_roles[m] == "BREAKDOWN" and plan.role != "REST":
                                plan.role = "BREAKDOWN"
                                plan.slots = [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)]
                                plan.categories = ["Holds"]
                                plan.choreography_style = "ANCHOR_HOLD"
                        else:
                            plan = SectionPlanner.plan_measure_pacing(
                                measure_idx=m,
                                total_measures=total_measures,
                                intro_skip_beats=effective_intro_beats,
                                selected_meter=selected_meter,
                                drive=measure_drives[m],
                                rms_val=measure_rms[m],
                                timing_map=timing_map,
                                mapped_cats=mapped_cats,
                                level_profiles=profiles,
                                ml_measure_probs=ml_slice,
                                section_role=measure_roles[m],
                                music_genre=detected_genre,
                                enable_hold_streams=config.enable_hold_streams,
                                is_stamina_song=is_stamina_song
                            )

                        phrase_plans[m] = plan
                        if m_start_beat < effective_intro_beats:
                            consec_16th_notes = 0
                            continue
                        if m > last_active_measure or not plan.slots:
                            _close_any_open_holds(m_start_beat)
                            consec_16th_notes = 0
                            continue
                        if plan.role == "REST" and m >= max(0, total_measures - 8):
                            _close_any_open_holds(m_start_beat)
                            consec_16th_notes = 0
                            continue

                        # --- NHÁNH A (HYBRID DDC CHO ĐOẠN NGHỈ / MỞ BÀI TRONG ANDAMIRO) ---
                        if m in calm_owner and m not in ai_measure_directives:
                            s_m_hyb = calm_owner[m]
                            _, span_rows_hyb = hybrid_spans[s_m_hyb]
                            if m == s_m_hyb:
                                # Mô phỏng thử 6 hàng đầu của đoạn nghỉ ở cả bản gốc & bản gương (4 - lane)
                                # từ đúng tư thế chân hiện tại để chọn hướng nối 0% Double-Step!
                                best_mir = False
                                best_sc_m = float("inf")
                                probe_rows = span_rows_hyb[:6]
                                for mir_flg in (False, True):
                                    st_sim = current_foot_state.clone()
                                    sim_cost = 0.0
                                    sim_ds = 0
                                    for pb, pr in probe_rows:
                                        r_try = pr[::-1] if mir_flg else pr
                                        prev_f_s = st_sim.previous_action
                                        prev_t_s = st_sim.previous_event_time
                                        ok_m, nst_m, c_m, _, l_m, r_m = FootSolver.solve_row_assignment(
                                            st_sim, r_try, pb, timing_map, selected_meter, False
                                        )
                                        if not ok_m or nst_m is None:
                                            sim_ds += 3
                                            sim_cost += 500.0
                                            continue
                                        cur_f_m = "L" if (l_m and not r_m) else ("R" if (r_m and not l_m) else None)
                                        dt_m = timing_map.beat_to_time(pb) - prev_t_s if prev_t_s >= 0 else 1.0
                                        opp_m = "R" if cur_f_m == "L" else "L"
                                        is_th_m = (opp_m in st_sim.active_holds.values()) and (dt_m >= (0.130 if selected_meter >= 18 else 0.155))
                                        if prev_f_s in ("L", "R") and cur_f_m == prev_f_s and 0.0 <= dt_m < 0.28 and not is_th_m:
                                            sim_ds += 1
                                        sim_cost += c_m
                                        st_sim = nst_m
                                    tot_sc = sim_ds * 1000.0 + sim_cost
                                    if tot_sc < best_sc_m:
                                        best_sc_m = tot_sc
                                        best_mir = mir_flg
                                hybrid_span_mirror[s_m_hyb] = best_mir

                            use_mir_h = hybrid_span_mirror.get(s_m_hyb, False)
                            m_rows_hyb = [
                                (bh, rh[::-1] if use_mir_h else rh)
                                for bh, rh in span_rows_hyb
                                if (m_start_beat - 1e-4) <= bh < (m_end_beat - 1e-4)
                            ]
                            hyb_tag = "Hybrid_MarathonHoldWalk" if andamiro_marathon_on else "Hybrid_DDC_Calm"
                            for bh, rh in m_rows_hyb:
                                bh_key = int(round(bh * 10000.0))
                                if bh_key in existing_beat_keys or (bh_key - 1) in existing_beat_keys or (bh_key + 1) in existing_beat_keys:
                                    continue
                                # Bảo vệ tuyệt đối không sinh Orphan Hold Tail nếu có bất kỳ hàng nào trước đó bị bỏ qua
                                rh_arr = list(rh)
                                for ln_chk, ch_chk in enumerate(rh_arr):
                                    if ch_chk == "3" and ln_chk not in current_foot_state.active_holds:
                                        rh_arr[ln_chk] = "0"
                                rh_clean = "".join(rh_arr)
                                if rh_clean == "00000":
                                    continue

                                def _is_hyb_ds(st_b, l_a, r_a, b_t) -> bool:
                                    cf = "L" if (l_a and not r_a) else ("R" if (r_a and not l_a) else None)
                                    pf = st_b.previous_action
                                    pt = st_b.previous_event_time
                                    if pf in ("L", "R") and cf == pf and pt >= 0:
                                        dt_v = timing_map.beat_to_time(b_t) - pt
                                        opp = "R" if cf == "L" else "L"
                                        th_ok = (opp in st_b.active_holds.values()) and (dt_v >= (0.130 if selected_meter >= 18 else 0.155))
                                        if 0.0 <= dt_v < 0.28 and not th_ok:
                                            return True
                                    return False

                                ok_h, nst_h, cost_h, rsn_h, l_h, r_h = FootSolver.solve_row_assignment(
                                    current_foot_state, rh_clean, bh, timing_map, selected_meter, False
                                )
                                # Nếu hàng chuyển giao đầu đoạn nghỉ bị trùng chân (DS) -> tự động đổi sang nút khác chân sạch 0% DS!
                                if (not ok_h or nst_h is None or _is_hyb_ds(current_foot_state, l_h, r_h, bh)) and sum(1 for c in rh_clean if c in ("1", "2")) == 1:
                                    tap_ch = "2" if "2" in rh_clean else "1"
                                    tails_keep = [i for i, c in enumerate(rh_clean) if c == "3"]
                                    best_alt = None
                                    for alt_ln in range(5):
                                        if alt_ln in tails_keep or alt_ln in current_foot_state.active_holds:
                                            continue
                                        a_arr = ["0", "0", "0", "0", "0"]
                                        for tl in tails_keep:
                                            a_arr[tl] = "3"
                                        a_arr[alt_ln] = tap_ch
                                        a_row = "".join(a_arr)
                                        ok_a, nst_a, c_a, rsn_a, l_a, r_a = FootSolver.solve_row_assignment(
                                            current_foot_state, a_row, bh, timing_map, selected_meter, False
                                        )
                                        if ok_a and nst_a is not None and not _is_hyb_ds(current_foot_state, l_a, r_a, bh):
                                            if best_alt is None or c_a < best_alt[0]:
                                                best_alt = (c_a, a_row, nst_a, rsn_a, l_a, r_a)
                                    if best_alt is not None:
                                        cost_h, rh_clean, nst_h, rsn_h, l_h, r_h = best_alt
                                        ok_h = True
                                    elif tails_keep:
                                        # Vẫn đóng đuôi Hold sạch, bỏ qua nốt dậm gây DS
                                        a_arr = ["0", "0", "0", "0", "0"]
                                        for tl in tails_keep:
                                            a_arr[tl] = "3"
                                        rh_clean = "".join(a_arr)
                                        ok_h, nst_h, cost_h, rsn_h, l_h, r_h = FootSolver.solve_row_assignment(
                                            current_foot_state, rh_clean, bh, timing_map, selected_meter, False
                                        )
                                    else:
                                        ok_h = False

                                if ok_h and nst_h is not None:
                                    event_map[bh] = rh_clean
                                    existing_beat_keys.add(int(round(bh * 10000.0)))
                                    phrase_notes += rh_clean.count("1") + rh_clean.count("2")
                                    all_trace_events.append(FootTraceEvent(
                                        beat=bh,
                                        time_sec=timing_map.beat_to_time(bh),
                                        row=rh_clean,
                                        left_assigned=l_h,
                                        right_assigned=r_h,
                                        active_holds=dict(nst_h.active_holds),
                                        orientation_before=current_foot_state.body_facing.value,
                                        orientation_after=nst_h.body_facing.value,
                                        transition_cost=cost_h,
                                        accumulated_load_after=nst_h.load_tracker.accumulated_load,
                                        movement_family="TECHNICAL_TWIST" if ("2" in rh_clean) else "RECOVERY_STEP",
                                        pattern_name=hyb_tag,
                                        notes_or_reasons=rsn_h,
                                    ))
                                    current_foot_state = nst_h
                                    pattern_usage[hyb_tag] = pattern_usage.get(hyb_tag, 0) + 1
                                    global_cursor = max(global_cursor, bh + 0.25)
                            # Always close open holds at the last measure of a calm span or before any non-calm measure
                            span_end_m_hyb = hybrid_spans[s_m_hyb][0]
                            next_is_calm = ((m + 1) in calm_owner) and ((m + 1) <= last_active_measure)
                            if (m == span_end_m_hyb or not next_is_calm) and current_foot_state.active_holds:
                                close_b = min(max(global_cursor, m_end_beat - 0.5), m_end_beat - 0.25)
                                _close_any_open_holds(close_b)
                            consec_16th_notes = 0
                            continue

                        # Ensure no dangling hold leaks from a skipped measure into Andamiro pattern chaining
                        if current_foot_state.active_holds:
                            _close_any_open_holds(m_start_beat)

                        # --- BRANCH B (ANDAMIRO MARATHON WHEN USER CHECKS MARATHON) ---
                        if andamiro_marathon_on and m not in ai_measure_directives:
                            local_m_bpm = float(timing_map.get_bpm_at_beat(m_start_beat))
                            plan.role = "CLIMAX"
                            plan.effective_meter = selected_meter
                            plan.energy_level = 0.90

                            # Scale marathon grid density smoothly to the selected level (S8-S23)
                            if selected_meter <= 8:
                                m_base_slots = [("1/4", 4.0)]
                                m_tail_slot = ("1/4", 2.0)
                            elif selected_meter == 9:
                                m_base_slots = [("1/4", 2.0), ("1/8", 2.0)] if (m % 4 == 3) else [("1/4", 4.0)]
                                m_tail_slot = ("1/4", 2.0)
                            elif selected_meter == 10:
                                m_base_slots = [("1/4", 2.0), ("1/8", 2.0)]
                                m_tail_slot = ("1/8", 2.0)
                            elif selected_meter == 11:
                                m_base_slots = [("1/8", 2.0), ("1/8", 2.0)] if (m % 2 == 1) else [("1/4", 2.0), ("1/8", 2.0)]
                                m_tail_slot = ("1/8", 2.0)
                            elif selected_meter <= 13:
                                m_base_slots = [("1/8", 2.0), ("1/8", 2.0)]
                                m_tail_slot = ("1/8", 2.0)
                            elif selected_meter == 14:
                                m_base_slots = [("1/8", 2.0), ("1/16", 2.0)] if (m % 4 == 3 and local_m_bpm < 170.0) else [("1/8", 2.0), ("1/8", 2.0)]
                                m_tail_slot = ("1/8", 2.0)
                            elif selected_meter == 15:
                                if m % 4 == 0:
                                    m_base_slots = [("1/8", 2.0), ("1/8", 2.0)]
                                elif m % 4 == 2:
                                    m_base_slots = [("1/16", 2.0), ("1/16", 2.0)]
                                else:
                                    m_base_slots = [("1/8", 2.0), ("1/16", 2.0)]
                                m_tail_slot = ("1/8", 2.0)
                            elif selected_meter == 16:
                                m_base_slots = [("1/16", 2.0), ("1/16", 2.0)] if (m % 4 in (1, 3)) else [("1/8", 2.0), ("1/16", 2.0)]
                                m_tail_slot = ("1/16", 2.0)
                            elif selected_meter == 17:
                                m_base_slots = [("1/8", 2.0), ("1/16", 2.0)] if (m % 4 == 0) else [("1/16", 2.0), ("1/16", 2.0)]
                                m_tail_slot = ("1/16", 2.0)
                            else:
                                m_base_slots = [("1/16", 2.0), ("1/16", 2.0)]
                                m_tail_slot = ("1/16", 2.0)

                            def _set_marathon_bracket_plan() -> None:
                                if selected_meter >= 18:
                                    plan.slots = [("bracket", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Brackets", "MarathonRuns", "Runs"]
                                    plan.choreography_style = "MARATHON_BRACKET"
                                elif selected_meter >= 13:
                                    plan.slots = [("bracket", 2.0), m_tail_slot]
                                    plan.categories = ["Brackets", "MarathonRuns", "Runs"]
                                    plan.choreography_style = "MARATHON_BRACKET"
                                else:
                                    plan.slots = [("cadence_jump", 2.0), m_tail_slot]
                                    plan.categories = ["Jumps", "MarathonRuns", "Runs"]
                                    plan.choreography_style = "MARATHON_BRACKET"

                            # High-BPM safety breather every 8 bars on S16+ so 190+ BPM marathons stay playable
                            if selected_meter >= 16 and local_m_bpm >= 190.0 and (m % 8 == 7):
                                plan.slots = [("HOLD_WALK", 2.0), ("1/8", 2.0)]
                                plan.categories = ["HoldStreams", "MarathonRuns", "Runs"]
                                plan.choreography_style = "HOLD_STREAM"
                            else:
                                # 10-block marathon ratio (2 bars/block):
                                # 60% Pure Forward Run (no stairs) + 10% Stair + 10% Drill + 10% Bracket
                                # + 10% extra Drop Skills blend (or +10% Pure Run -> 70% if none checked)
                                extra_drop_m: List[str] = []
                                if SkillFocus.TWIST in active_drop_skills:
                                    extra_drop_m.append("TWIST")
                                if SkillFocus.LONGNOTE in active_drop_skills:
                                    extra_drop_m.append("LONGNOTE")
                                if SkillFocus.DRILL_JACK in active_drop_skills:
                                    extra_drop_m.append("DRILL")
                                if SkillFocus.BRACKET_JUMP in active_drop_skills:
                                    extra_drop_m.append("BRACKET")

                                block_idx_m = m // 2
                                slot10_m = block_idx_m % 10
                                if slot10_m == 2:
                                    plan.slots = list(m_base_slots)
                                    plan.categories = ["Stairs", "Runs"]
                                    plan.choreography_style = "STAIRS_SWEEP"
                                elif slot10_m == 4:
                                    plan.slots = list(m_base_slots)
                                    plan.categories = ["Drills", "MarathonRuns", "Runs"]
                                    plan.choreography_style = "DRILL_SURGE"
                                elif slot10_m == 7:
                                    _set_marathon_bracket_plan()
                                elif slot10_m == 9 and extra_drop_m:
                                    pick_drop_m = extra_drop_m[(block_idx_m // 10) % len(extra_drop_m)]
                                    if pick_drop_m == "TWIST":
                                        plan.slots = list(m_base_slots)
                                        plan.categories = ["Twists", "MarathonRuns", "Runs"]
                                        plan.choreography_style = "MARATHON_TWIST"
                                    elif pick_drop_m == "LONGNOTE":
                                        plan.slots = [("HOLD_WALK", 2.0), m_tail_slot]
                                        plan.categories = ["HoldStreams", "MarathonRuns", "Runs"]
                                        plan.choreography_style = "HOLD_STREAM"
                                    elif pick_drop_m == "DRILL":
                                        plan.slots = list(m_base_slots)
                                        plan.categories = ["Drills", "MarathonRuns", "Runs"]
                                        plan.choreography_style = "DRILL_SURGE"
                                    else:
                                        _set_marathon_bracket_plan()
                                else:
                                    plan.slots = list(m_base_slots)
                                    plan.categories = ["MarathonRuns", "Runs"]
                                    plan.choreography_style = "MARATHON_RUN"

                        # KỸ THUẬT DROP BUILDUP (1/8 -> 1/16) & HOLD NGHỈ ĐỘT PHÁ + CHOREOGRAPHY DROP LIÊN HOÀN CHUẨN ANDAMIRO:
                        elif m + 1 < total_measures and plan.slots and plan.role not in ("REST", "BREAKDOWN"):
                            ai_handles_buildup = (
                                m in ai_measure_directives
                                and ai_measure_directives[m].rhythm_mode in ("BUILD_8_TO_16", "BUILD_AND_STOP", "HOLD_LYRICAL", "CADENCE_JUMP")
                            )
                            if m in pre_drop_ramp_measures and not ai_handles_buildup and selected_meter >= 13 and detected_genre != MusicGenre.CHILL_SOFT:
                                # Bước đệm leo thang Build-up (dm - 2): 1/4 -> 1/8 (S13-S15) hoặc 1/8 lướt vào tâm (S16+)
                                if selected_meter <= 15:
                                    plan.slots = [("1/4", 2.0), ("1/8", 2.0)]
                                    plan.categories = ["Stairs", "Runs"]
                                else:
                                    plan.slots = [("1/8", 2.0), ("1/8", 2.0)]
                                    plan.categories = ["Stairs", "Twists", "Runs"]
                                plan.choreography_style = "STAIRS_SWEEP"
                            elif m in pre_drop_hold_measures and not ai_handles_buildup:
                                d_ord = drop_ord_map.get(m + 1, 0)
                                if detected_genre == MusicGenre.CHILL_SOFT or selected_meter < 13:
                                    plan.slots = [("HOLD_RECOVERY", 4.0)]
                                    plan.categories = ["Holds"]
                                    plan.choreography_style = "ANCHOR_HOLD"
                                elif selected_meter < 15:
                                    plan.slots = [("HOLD_RECOVERY", 2.0), ("1/8", 2.0)]
                                    plan.categories = ["Holds", "Stairs", "Runs"]
                                    plan.choreography_style = "STAIRS_SWEEP"
                                elif selected_meter >= 20 and measure_drives[m] < 0.62 and enable_tap_hold_rest:
                                    # Nhạc thực sự xuống (riser / lắng trước Drop): nghỉ Tap-Hold thay vì dậm dồn
                                    plan.slots = [("HOLD_STREAM", 4.0)]
                                    plan.categories = ["HoldStreams", "Holds"]
                                    plan.choreography_style = "HOLD_STREAM"
                                    plan.energy_level = 0.30
                                elif selected_meter >= 21:
                                    plan.slots = [("1/8", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Drills", "Stairs", "Runs"]
                                    plan.choreography_style = "DRILL_SURGE"
                                elif d_ord == 0:
                                    # Buildup Drop 1: 1/8 tăng tốc mượt lên 1/16 dồn vào tâm bàn nhảy!
                                    plan.slots = [("1/8", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Stairs", "Runs", "Drills"]
                                    plan.choreography_style = "SMOOTH_SWEEP"
                                elif d_ord == 1:
                                    # Buildup Drop 2: Hold lấy đà 2 beat -> bứt tốc 1/16 Drill vô Drop!
                                    plan.slots = [("HOLD_RECOVERY", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Holds", "Drills", "Runs"]
                                    plan.choreography_style = "DRILL_SURGE"
                                else:
                                    # Buildup Drop 3+: Cây Hold đột phá 4 beat (giữ 3 beat + 1 beat hít hơi -> Nổ Drop!)
                                    plan.slots = [("HOLD_RECOVERY", 4.0)]
                                    plan.categories = ["Holds"]
                                    plan.choreography_style = "ANCHOR_HOLD"
                            elif (
                                measure_roles[m] == "CLIMAX"
                                and m not in ai_measure_directives
                                and selected_meter >= 12
                                and not is_stamina_song
                                and detected_genre != MusicGenre.CHILL_SOFT
                                and measure_drives[m] >= 0.48
                            ):
                                # Tính vị trí khuôn trong block CLIMAX hiện tại để xoay skill hợp lý & giữ nhịp thở <= 4 khuôn
                                climax_offset = 0
                                k_back = m - 1
                                while k_back >= 0 and measure_roles[k_back] == "CLIMAX":
                                    climax_offset += 1
                                    k_back -= 1
                                is_climax_end = (m + 1 >= total_measures or measure_roles[m + 1] != "CLIMAX")

                                if climax_offset == 0:
                                    # Drop Impact phách 0: S18+ nổ Bracket/Triple -> 1/16; S15-S17 nổ Jump 2 chân -> 1/16; S12-S14 nổ Jump 2 chân -> 1/8!
                                    if selected_meter >= 18:
                                        plan.slots = [("bracket", 2.0), ("1/16", 2.0)]
                                        plan.categories = ["Brackets", "Twists", "Runs", "Drills"]
                                        plan.choreography_style = "CRUX_PEAK"
                                    elif selected_meter >= 15:
                                        plan.slots = [("drop_impact", 2.0), ("1/16", 2.0)]
                                        plan.categories = ["Jumps", "Twists", "Drills", "Stairs", "Runs"]
                                        plan.choreography_style = "TECH_TWIST"
                                    else:
                                        plan.slots = [("drop_impact", 2.0), ("1/8", 2.0)]
                                        plan.categories = ["Jumps", "Stairs", "Runs"]
                                        plan.choreography_style = "STAIRS_SWEEP"
                                elif selected_meter < 15:
                                    # S12-S14: giữ kế hoạch SectionPlanner ở các khuôn sau phách 0 Drop (không ép 1/16 dài)
                                    pass
                                elif is_climax_end and climax_offset >= 2:
                                    # Khuôn chốt Drop: Twist -> 1/8 + Jump thoát thế sạch sẽ về Verse/Cooldown
                                    plan.slots = [("1/16", 2.0), ("1/8", 2.0)]
                                    plan.categories = ["Twists", "Jumps", "Runs", "Holds"]
                                    plan.choreography_style = "TECH_TWIST"
                                elif climax_offset == 1:
                                    if selected_meter >= 17:
                                        plan.slots = [("1/16", 2.0), ("1/16", 2.0)]
                                    elif selected_meter == 16:
                                        plan.slots = [("1/16", 2.0), ("1/8", 2.0)]
                                    else:
                                        plan.slots = [("1/8", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Twists", "Stairs", "Runs"]
                                    plan.choreography_style = "TECH_TWIST"
                                elif climax_offset == 2:
                                    plan.slots = [("1/16", 2.0), ("1/16", 2.0)] if selected_meter >= 18 else [("1/8", 2.0), ("1/16", 2.0)]
                                    plan.categories = ["Drills", "Stairs", "Twists", "Runs"]
                                    plan.choreography_style = "DRILL_SURGE" if (m % 2 == 1) else "STAIRS_SWEEP"
                                elif climax_offset == 3:
                                    # Mọi cấp (kể cả S21-S23) đều có nhịp thở kỹ thuật (Bracket / Hold-Stream / Jump) ở khuôn thứ 4 của Drop!
                                    if selected_meter >= 21:
                                        plan.slots = [("bracket", 2.0), ("1/8", 2.0)]
                                        plan.categories = ["Brackets", "Twists", "Runs"]
                                        plan.choreography_style = "CRUX_PEAK"
                                    elif selected_meter >= 20:
                                        plan.slots = [("1/16", 2.0), ("1/8", 2.0)]
                                        plan.categories = ["Twists", "Drills", "Runs"]
                                        plan.choreography_style = "TECH_TWIST"
                                    elif config.enable_hold_streams and (
                                        (10 <= selected_meter <= 16)
                                        or (not used_hold_stream_once and selected_meter >= 17)
                                    ):
                                        plan.slots = [("HOLD_WALK" if selected_meter <= 16 else "HOLD_STREAM", 2.0), ("1/8", 2.0)]
                                        plan.categories = ["HoldStreams", "Runs", "Twists", "Jumps"]
                                        plan.choreography_style = "HOLD_STREAM"
                                        used_hold_stream_once = True
                                    else:
                                        plan.slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
                                        plan.categories = ["Jumps", "Twists", "Runs"]
                                        plan.choreography_style = "CADENCE_JUMP"
                                else:
                                    wave2 = climax_offset % 4
                                    if wave2 == 0:
                                        plan.slots = [("1/16", 2.0), ("1/16", 2.0)] if selected_meter >= 16 else [("1/8", 2.0), ("1/16", 2.0)]
                                        plan.categories = ["Stairs", "Twists", "Runs"]
                                        plan.choreography_style = "STAIRS_SWEEP"
                                    elif wave2 == 1:
                                        if selected_meter >= 18:
                                            plan.slots = [("bracket", 2.0), ("1/16", 2.0)]
                                            plan.categories = ["Brackets", "Twists", "Runs"]
                                            plan.choreography_style = "CRUX_PEAK"
                                        elif selected_meter <= 16 and config.enable_hold_streams and (m % 2 == 1):
                                            plan.slots = [("HOLD_WALK", 2.0), ("1/8", 2.0)]
                                            plan.categories = ["HoldStreams", "Twists", "Runs"]
                                            plan.choreography_style = "HOLD_STREAM"
                                        elif selected_meter >= 16:
                                            plan.slots = [("1/16", 2.0), ("1/8", 2.0)]
                                            plan.categories = ["Twists", "Runs"]
                                            plan.choreography_style = "TECH_TWIST"
                                        else:
                                            plan.slots = [("1/8", 2.0), ("1/8", 2.0)]
                                            plan.categories = ["Twists", "Runs", "Stairs"]
                                            plan.choreography_style = "SMOOTH_SWEEP"
                                    elif wave2 == 2:
                                        plan.slots = [("1/16", 2.0), ("1/16", 2.0)] if selected_meter >= 20 else [("1/16", 2.0), ("1/8", 2.0)]
                                        plan.categories = ["Drills", "Twists", "Runs"]
                                        plan.choreography_style = "DRILL_SURGE"
                                    else:
                                        if selected_meter >= 21 and (m // 4) % 2 == 0:
                                            plan.slots = [("bracket", 2.0), ("1/8", 2.0)]
                                            plan.categories = ["Brackets", "Twists", "Runs"]
                                            plan.choreography_style = "CRUX_PEAK"
                                        else:
                                            plan.slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
                                            plan.categories = ["Jumps", "Twists", "Runs"]
                                            plan.choreography_style = "CADENCE_JUMP"
                            else:
                                next_is_stream = False
                                if (m + 1) in ai_measure_directives:
                                    next_is_stream = ai_measure_directives[m + 1].rhythm_mode in ("STREAM_16TH", "BURST_MIX")
                                elif measure_roles[m + 1] == "CLIMAX" and measure_roles[m] in ("WARMUP", "BREAKDOWN", "COOLDOWN"):
                                    next_is_stream = True

                                curr_is_stream = False
                                if m in ai_measure_directives:
                                    curr_is_stream = ai_measure_directives[m].rhythm_mode in ("STREAM_16TH", "BURST_MIX")
                                elif measure_roles[m] == "CLIMAX":
                                    curr_is_stream = True

                                if next_is_stream and not curr_is_stream and selected_meter < 21:
                                    plan.slots = [("1/8", 2.0), ("HOLD_RECOVERY", 2.0)]
                                    if "Holds" not in plan.categories:
                                        plan.categories.append("Holds")
                                    plan.choreography_style = "ANCHOR_HOLD"

                        # Nguyên tắc vàng: Mở bài / Verse đi chân trung tính đồng nhất;
                        # chỉ khi tới đoạn PRE_DROP & CLIMAX (Drop) mới bung các kỹ năng đã tích (hỗ trợ kết hợp nhiều skill)!
                        if active_drop_skills and not andamiro_marathon_on and (plan.role in ("CLIMAX", "PRE_DROP") or measure_roles[m] == "CLIMAX") and m not in pre_drop_hold_measures:
                            cur_p_ord = andamiro_drop_ord.get(m // 4, m // 4)
                            cur_drop_sk = active_drop_skills[cur_p_ord % len(active_drop_skills)]
                            has_brk_combo = SkillFocus.BRACKET_JUMP in active_drop_skills
                            has_ln_combo = SkillFocus.LONGNOTE in active_drop_skills
                            if cur_drop_sk == SkillFocus.RUN_STAIR:
                                plan.categories = list(SKILL_FOCUS_PROFILES[SkillFocus.RUN_STAIR]["preferred_cats_climax"])
                                if has_ln_combo and (m % 4 == 2) and selected_meter >= 13:
                                    plan.categories = ["HoldStreams", "Holds"] + plan.categories
                                    plan.slots = [("HOLD_WALK", 2.0), ("1/16" if selected_meter >= 18 else "1/8", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                                elif has_brk_combo and (m % 4 == 0) and selected_meter >= 16:
                                    plan.categories = ["Brackets"] + plan.categories
                                    plan.slots = [("bracket", 2.0), ("1/16" if selected_meter >= 16 else "1/8", 2.0)]
                                    plan.choreography_style = "CRUX_PEAK"
                                else:
                                    plan.choreography_style = "STAIRS_SWEEP" if (m % 2 == 0) else "TECH_TWIST"
                                    rep_run_g = "1/16" if selected_meter >= 20 else "1/8"
                                    plan.slots = [
                                        ("1/16" if g == "bracket" else (rep_run_g if g in ("cadence_jump", "HOLD_STREAM", "HOLD_WALK") else g), d)
                                        for g, d in plan.slots
                                    ]
                            elif cur_drop_sk == SkillFocus.DRILL_JACK:
                                plan.categories = list(SKILL_FOCUS_PROFILES[SkillFocus.DRILL_JACK]["preferred_cats_climax"])
                                if has_ln_combo and (m % 4 == 2) and selected_meter >= 13:
                                    plan.categories = ["HoldStreams", "Holds"] + plan.categories
                                    plan.slots = [("HOLD_WALK", 2.0), ("1/16" if selected_meter >= 18 else "1/8", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                                elif has_brk_combo and (m % 4 == 0) and selected_meter >= 16:
                                    plan.categories = ["Brackets"] + plan.categories
                                    plan.slots = [("bracket", 2.0), ("1/16" if selected_meter >= 16 else "1/8", 2.0)]
                                    plan.choreography_style = "CRUX_PEAK"
                                else:
                                    plan.choreography_style = "DRILL_SURGE"
                                    plan.slots = [("1/16" if g == "bracket" else g, d) for g, d in plan.slots]
                            elif cur_drop_sk == SkillFocus.BRACKET_JUMP:
                                plan.categories = list(SKILL_FOCUS_PROFILES[SkillFocus.BRACKET_JUMP]["preferred_cats_climax"])
                                if selected_meter >= 16 and (m % 2 == 0):
                                    plan.slots = [("bracket", 2.0), ("1/16" if selected_meter >= 18 else "1/8", 2.0)]
                                    plan.choreography_style = "CRUX_PEAK"
                                else:
                                    plan.slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
                                    plan.choreography_style = "CADENCE_JUMP"
                            elif cur_drop_sk == SkillFocus.LONGNOTE:
                                plan.categories = list(SKILL_FOCUS_PROFILES[SkillFocus.LONGNOTE]["preferred_cats_climax"])
                                if (m % 4) == 0:
                                    plan.slots = [("HOLD_WALK", 4.0)] if selected_meter >= 13 else [("HOLD_RECOVERY", 2.0), ("1/8", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                                elif (m % 4) == 1:
                                    plan.slots = [("HOLD_STREAM", 4.0)] if selected_meter >= 14 else [("1/8", 2.0), ("HOLD_RECOVERY", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                                elif (m % 4) == 2:
                                    plan.slots = [("HOLD_WALK", 2.0), ("1/16" if selected_meter >= 18 else "1/8", 2.0)] if selected_meter >= 13 else [("HOLD_RECOVERY", 2.0), ("1/8", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                            elif cur_drop_sk == SkillFocus.TWIST:
                                plan.categories = list(SKILL_FOCUS_PROFILES[SkillFocus.TWIST]["preferred_cats_climax"])
                                if has_ln_combo and (m % 4 == 2) and selected_meter >= 13:
                                    plan.categories = ["HoldStreams", "Holds"] + plan.categories
                                    plan.slots = [("HOLD_WALK", 2.0), ("1/16" if selected_meter >= 18 else "1/8", 2.0)]
                                    plan.choreography_style = "HOLD_STREAM"
                                elif has_brk_combo and (m % 4 == 0) and selected_meter >= 16:
                                    plan.categories = ["Brackets"] + plan.categories
                                    plan.slots = [("bracket", 2.0), ("1/16" if selected_meter >= 16 else "1/8", 2.0)]
                                    plan.choreography_style = "CRUX_PEAK"
                                else:
                                    plan.choreography_style = "TECH_TWIST"
                                    rep_tw_g = "1/16" if selected_meter >= 16 else "1/8"
                                    plan.slots = [
                                        ("1/16" if g == "bracket" else (rep_tw_g if g in ("cadence_jump", "HOLD_STREAM", "HOLD_WALK") else g), d)
                                        for g, d in plan.slots
                                    ]

                        cursor = max(m_start_beat, global_cursor)
                        for pref_grid, slot_dur in plan.slots:
                            slot_end = min(m_end_beat, cursor + slot_dur)
                            if pref_grid == "REST":
                                cursor = slot_end
                                consec_16th_notes = 0
                                continue
                            # Chốt chặn trần run 1/16 cho TOÀN BỘ S15-S23 theo BPM (tránh tường sấy >52 nốt liên tục ở 190 BPM!)
                            eff_pref_grid = pref_grid
                            if eff_pref_grid == "1/16":
                                est_slot_notes = max(4, int(round(slot_dur * 4.0)))
                                if consec_16th_notes + est_slot_notes + 2 > max_16th_run_cap:
                                    if selected_meter >= 21 and "Brackets" in plan.categories and (m % 2 == 0):
                                        eff_pref_grid = "bracket"
                                    else:
                                        eff_pref_grid = "1/8"
                            max_attempts = 8
                            while cursor < slot_end - 0.01 and max_attempts > 0:
                                remaining = slot_end - cursor
                                max_attempts -= 1
                                mel_h, mel_slope = AudioAnalyzer.compute_slot_melody_contour(
                                    features, timing_map, cursor, remaining
                                )
                                try:
                                    best_pat, next_state, traces = selector.solve_sub_pattern(
                                        current_foot_state,
                                        start_beat=cursor,
                                        target_duration=remaining,
                                        timing_map=timing_map,
                                        target_meter=plan.effective_meter,
                                        required_categories=plan.categories,
                                        energy_level=plan.energy_level,
                                        preferred_grid=eff_pref_grid,
                                        ml_grid_probs=ml_grid_probs,
                                        choreography_style=plan.choreography_style,
                                        strict_no_crossover=config.strict_no_crossover,
                                        base_meter=selected_meter,
                                        melody_height=mel_h,
                                        melody_slope=mel_slope,
                                        motif_fingerprints=cur_motif_fps,
                                        ddc_tick_grid=ddc_tick_grid,
                                    )
                                except PatternSelectionError:
                                    break
                                cur_phrase_fps.add(best_pat.fingerprint)

                                step_len = best_pat.duration_beats / len(best_pat.rows)
                                for idx, r in enumerate(best_pat.rows):
                                    target_beat = cursor + idx * step_len
                                    tb_key = int(round(target_beat * 10000.0))
                                    if tb_key not in existing_beat_keys and (tb_key - 1) not in existing_beat_keys and (tb_key + 1) not in existing_beat_keys:
                                        event_map[target_beat] = r
                                        existing_beat_keys.add(tb_key)
                                        phrase_notes += r.count("1") + r.count("2")
                                    elif "3" in r:
                                        ex_b = next((eb for eb in event_map if abs(eb - target_beat) < 1e-4), None)
                                        if ex_b is not None:
                                            ex_arr = list(event_map[ex_b])
                                            for ln_m, ch_m in enumerate(r):
                                                if ch_m == "3" and ex_arr[ln_m] == "0":
                                                    ex_arr[ln_m] = "3"
                                            event_map[ex_b] = "".join(ex_arr)
                                    is_st = (r.count("1") + r.count("2") == 1 and "3" not in r)
                                    if is_st and abs(step_len - 0.25) <= 0.02:
                                        consec_16th_notes += 1
                                    else:
                                        consec_16th_notes = 0

                                cursor += best_pat.duration_beats
                                current_foot_state = next_state
                                all_trace_events.extend(traces)
                                pattern_usage[best_pat.name] = pattern_usage.get(best_pat.name, 0) + 1

                        global_cursor = max(global_cursor, cursor)

                    if local_crits:
                        repaired_map, applied, regen_set = AIChartJudge.apply_critique_to_event_map(
                            event_map, local_crits, timing_map, total_measures,
                            measure_roles=measure_roles,
                            log_fn=lambda s: self.msg_queue.put(("log", s))
                        )
                    else:
                        repaired_map, applied, regen_set = event_map, [], set()

                    if attempt == 0 and local_crits and any(mm in regen_set for mm in range(p_start, p_end)):
                        for c in local_crits:
                            for mm in range(max(p_start, c.start_measure), min(p_end - 1, c.end_measure) + 1):
                                plan = phrase_plans.get(mm)
                                if plan is None:
                                    continue
                                plan.effective_meter = int(c.suggested_meter)
                                plan.choreography_style = str(c.suggested_style)
                                plan.slots = self._mode_to_slots(c.suggested_mode)
                                new_cats = list(plan.categories or mapped_cats)
                                if c.suggested_mode in ("HOLD_LYRICAL", "BUILD_AND_STOP") and "Holds" not in new_cats:
                                    new_cats.append("Holds")
                                plan.categories = new_cats
                        self.msg_queue.put((
                            "log",
                            f"[PHRASE] M{p_start}-M{p_end - 1} critique requested regen -> rollback & retry once."
                        ))
                        continue

                    if local_crits:
                        event_map = repaired_map
                        existing_beat_keys = {int(round(b * 10000.0)) for b in event_map}
                    phrase_applied = list(applied)
                    all_measure_plans.update(phrase_plans)
                    if cur_phrase_fps:
                        phrase_motifs[p_idx_cur] = cur_phrase_fps
                    break

                critique_applied.extend(phrase_applied)
                if total_measures <= 240 or (p_idx_cur % 16 == 0) or p_end >= total_measures:
                    self.msg_queue.put((
                        "log",
                        f"[PHRASE] M{p_start}-M{p_end - 1} role={phrase_role} notes={phrase_notes} "
                        f"critique={len(phrase_applied)}"
                    ))

            # ─── POST-GENERATION JUDGE: chỉ audit/báo cáo, KHÔNG sửa chart đã validate ───
            judge_generated_audit = {}
            self.msg_queue.put(("progress", 80))
            self.msg_queue.put(("log", "[4/5] Running post-generation quality audit..."))
            try:
                post_prov, post_key = PumpChartGenGUI._resolve_judge_credentials(config)
                judge_report_post = AIChartJudge.review_generated_chart(
                    provider=post_prov,
                    api_key=post_key,
                    song_title=config.title,
                    selected_meter=selected_meter,
                    total_measures=total_measures,
                    timing_map=timing_map,
                    measure_drives=measure_drives,
                    measure_rms=measure_rms,
                    directives=list(directives) if ('directives' in locals() and directives) else [],
                    foot_trace=all_trace_events,
                    event_map=event_map,
                    ml_stream_hints=ml_stream_hints,
                    log_fn=lambda s: self.msg_queue.put(("log", s)),
                )
                judge_generated_audit = {
                    "score": int(judge_report_post.overall_score),
                    "critiques": [asdict(c) for c in judge_report_post.critique_items],
                    "foot_rows": len(all_trace_events),
                    "event_rows": len(event_map),
                }
                self.msg_queue.put((
                    "log",
                    f"[JUDGE-POST] score={judge_report_post.overall_score} "
                    f"critiques={len(judge_report_post.critique_items)}"
                ))
            except Exception as judge_post_err:
                self.msg_queue.put(("log", f"[JUDGE-POST] audit error: {judge_post_err}"))

            # Cắt sạch mọi nốt tràn quá cuối file nhạc (Outro Safety Clamp) trước khi Người Nhảy Ảo & ChartValidator kiểm định!
            event_map = SSCWriter.clamp_single_events_to_audio(
                event_map=event_map,
                timing_map=timing_map,
                audio_duration_sec=float(features.duration),
                margin_sec=0.35,
            )
            if event_map and all_trace_events:
                max_ev_b = max(event_map.keys())
                all_trace_events = [tr for tr in all_trace_events if float(tr.beat) <= max_ev_b + 1e-4]

            self.msg_queue.put(("log", "[4/5] Running Virtual Pump Dancer stance check & auto-fix..."))
            self.msg_queue.put(("progress", 84))

            dancer_report = None
            try:
                event_map, all_trace_events, dancer_report = HumanDancerSimulator.simulate_and_auto_fix_single(
                    event_map=event_map,
                    timing_map=timing_map,
                    target_meter=selected_meter,
                    foot_trace=all_trace_events,
                    max_passes=3,
                    log_fn=lambda s: self.msg_queue.put(("log", s)),
                )
            except Exception as d_err:
                self.msg_queue.put(("log", f"[HUMAN DANCER] Simulation warning: {d_err}"))

            self.msg_queue.put(("log", "[4/5] Running ChartValidator (15 rules)..."))
            self.msg_queue.put(("progress", 86))

            marathon_any_on = (chart_mode in ("single", "double", "halfdouble")) and bool(getattr(config, "andamiro_marathon", False))
            is_valid, validation_errors, chart_stats = ChartValidator.validate_full_chart(
                event_map, timing_map=timing_map, target_meter=selected_meter,
                strict_smoothness=True, foot_trace=all_trace_events,
                max_run_16_override=(float(max_16th_run_cap) if marathon_any_on else None)
            )

            if not is_valid:
                err_text = "\n".join(validation_errors[:5])
                raise ChartValidationError(f"Chart failed validation:\n{err_text}")

            self.msg_queue.put(("log", f"[STATS] Playable Notes: {chart_stats['playable_notes']} | Max Load: {chart_stats['max_accumulated_load']}"))

            run_metrics = PumpChartGenGUI._trace_run_metrics(all_trace_events)
            pattern_total = sum(pattern_usage.values())
            quality_metrics = {
                "nps": chart_stats.get("nps", 0.0),
                "target_nps": float(profiles.get(level_key, {}).get("target_nps", 0.0)),
                "playable_notes": chart_stats.get("playable_notes", 0),
                "double_steps": chart_stats.get("double_steps", 0),
                "jacks": chart_stats.get("jacks", 0),
                "longest_run_1_8": chart_stats.get("longest_run_1_8", 0.0),
                "longest_run_1_16": chart_stats.get("longest_run_1_16", 0.0),
                "alt_1_8": run_metrics.get("alt_1_8", 0.0),
                "alt_1_16": run_metrics.get("alt_1_16", 0.0),
                "mirror_ratio": round(
                    sum(v for k, v in pattern_usage.items() if k.endswith("_M")) / max(1, pattern_total), 4
                ),
                "pattern_unique": len(pattern_usage),
                "pattern_total": pattern_total,
                "section_roles": {role: measure_roles.count(role) for role in sorted(set(measure_roles))},
                "critique_applied": critique_applied,
                "judge_generated_audit": judge_generated_audit,
                "chart_validator": {"ok": bool(is_valid), "errors": list(validation_errors)},
            }
            self.msg_queue.put((
                "log",
                f"[QUALITY] NPS={quality_metrics['nps']:.2f}/{quality_metrics['target_nps']:.2f} "
                f"DS={int(quality_metrics['double_steps'])} JACK={int(quality_metrics['jacks'])} "
                f"run16={int(quality_metrics['longest_run_1_16'])} alt16={quality_metrics['alt_1_16']:.3f}"
            ))

            self.msg_queue.put(("log", "[5/5] Writing .ssc file and generating Timeline Preview..."))
            self.msg_queue.put(("progress", 92))

            chart_mode = str(getattr(config, "chart_mode", "single") or "single").lower().strip()
            max_beat = max(event_map.keys()) if event_map else 0.0
            num_measures = max(total_measures, int(np.ceil((max_beat + 4.0) / 4.0)))
            clean_title = SSCWriter.ascii_filename(config.title, fallback="PIU_Track")

            coop_stats: Optional[Dict[str, Any]] = None
            double_stats: Optional[Dict[str, Any]] = None
            double_val_stats: Optional[Dict[str, Any]] = None
            if chart_mode in ("double", "halfdouble"):
                from src.double_builder import DoubleChartBuilder, HalfDoubleChartBuilder
                builder_cls = HalfDoubleChartBuilder if chart_mode == "halfdouble" else DoubleChartBuilder
                n_lanes_mp = 6 if chart_mode == "halfdouble" else 10
                mode_log_lbl = "HALF-DOUBLE 6-PANEL" if chart_mode == "halfdouble" else "DOUBLE 10-PANEL"
                self.msg_queue.put(("log", f"[{mode_log_lbl}] Choreographing {n_lanes_mp}-panel 1-player footwork..."))
                mp_event_map, double_stats = builder_cls.build_from_single(
                    single_event_map=event_map,
                    timing_map=timing_map,
                    total_measures=num_measures,
                    selected_meter=export_meter,
                    measure_roles=measure_roles,
                    skill_focus=skill_focus_key,
                    marathon_mode=marathon_any_on,
                    audio_duration_sec=float(features.duration),
                    music_follow=music_follow_on,
                    measure_musical_ctx=measure_musical_ctx,
                    log_fn=lambda s: self.msg_queue.put(("log", s)),
                )
                mp_ok, mp_errors, double_val_stats = builder_cls.validate_chart(
                    event_map=mp_event_map,
                    timing_map=timing_map,
                    target_meter=export_meter,
                )
                self.msg_queue.put((
                    "log",
                    f"[{mode_log_lbl}] Validator: Smoothness={double_val_stats['smoothness']:.1f}/100 | "
                    f"DS={double_val_stats['double_steps']} | Splits={double_val_stats['wide_splits']} | "
                    f"MaxStride={double_val_stats['max_stride']:.2f} | MaxYaw={double_val_stats['max_yaw_deg']:.0f} deg"
                ))
                if not mp_ok:
                    raise ChartValidationError(
                        f"{mode_log_lbl} chart failed validation:\n" + "\n".join(mp_errors[:5])
                    )
                measures = SSCWriter.build_multipanel_measures(mp_event_map, num_measures * 16, n_lanes_mp)
                sf_tag = str(sf_profile.get("folder_tag", ""))
                suffix_tag = ("_DDC" if ddc_used else "") + sf_tag
                prefix_lbl = "HD" if chart_mode == "halfdouble" else "D"
                out_dir = app_path("output", f"{clean_title}_{prefix_lbl}{export_meter}{suffix_tag}")
                chart_name = f"{clean_title}_{prefix_lbl}{export_meter}{suffix_tag}"
                preview_filename = f"{clean_title}_{prefix_lbl}{export_meter}{suffix_tag}_preview.html"
            elif chart_mode == "coop_x2":
                self.msg_queue.put(("log", "[CO-OP x2] Choreographing 10-panel PumpSanity (Unison + Mirror + Side-Switch)..."))
                p1_map, p2_map = CoopX2Builder.build_from_single(
                    single_event_map=event_map,
                    total_measures=num_measures,
                    measure_roles=measure_roles,
                    is_stamina_song=is_stamina_song,
                    music_genre=detected_genre,
                    drop_measures=breakthrough_drops,
                    coop_difficulty_tier=coop_tier_cfg,
                    audio_path=config.audio_path,
                    timing_map=timing_map,
                    log_fn=lambda s: self.msg_queue.put(("log", s)),
                )
                p1_map, p2_map, coop_choreo_stats = GimmickPlanner.apply_coop_interactive_choreography(
                    p1_map=p1_map,
                    p2_map=p2_map,
                    total_measures=num_measures,
                    measure_roles=measure_roles,
                    drop_measures=breakthrough_drops,
                    coop_difficulty_tier=coop_tier_cfg,
                )
                p1_map, p2_map = SSCWriter.clamp_coop_maps_to_audio(
                    p1_map=p1_map,
                    p2_map=p2_map,
                    timing_map=timing_map,
                    audio_duration_sec=float(features.duration),
                    margin_sec=0.35,
                )
                try:
                    p1_map, p2_map, dancer_report = HumanDancerSimulator.simulate_and_auto_fix_coop(
                        p1_map=p1_map,
                        p2_map=p2_map,
                        timing_map=timing_map,
                        target_meter=selected_meter,
                        log_fn=lambda s: self.msg_queue.put(("log", s)),
                    )
                except Exception as d_coop_err:
                    self.msg_queue.put(("log", f"[HUMAN DANCER CO-OP] Simulation warning: {d_coop_err}"))
                coop_ok, coop_errors, coop_stats = CoopX2Builder.validate_coop(p1_map, p2_map)
                if not coop_ok:
                    raise ChartValidationError(
                        "Chart Co-op x2 không vượt qua kiểm định:\n" + "\n".join(coop_errors[:5])
                    )
                self.msg_queue.put((
                    "log",
                    f"[CO-OP x2] swaps={coop_stats['swap_count']} (+{coop_choreo_stats['guided_swaps']} guided) | "
                    f"top_bottom_splits={coop_choreo_stats.get('top_bottom_splits', 0)} | "
                    f"freeze_anchors={coop_choreo_stats.get('freeze_anchors', 0)} | "
                    f"waves10={coop_choreo_stats['waves']} | sync_mirror_chorus={coop_choreo_stats['sync_mirror_choruses']} | "
                    f"cross_measures={coop_stats['cross_measures']} | unison={coop_stats['unison_phrases']} | "
                    f"mirror={coop_stats['mirror_phrases']} | collisions={coop_stats['collisions']} | "
                    f"P1={coop_stats['total_notes_p1']} notes | P2={coop_stats['total_notes_p2']} notes"
                ))
                measures = SSCWriter.build_coop_measures(p1_map, p2_map, num_measures * 16)
                sf_tag = str(sf_profile.get("folder_tag", ""))
                suffix_tag = ("_DDC" if ddc_used else "") + sf_tag
                out_dir = app_path("output", f"{clean_title}_COOP_X2{suffix_tag}")
                chart_name = f"{clean_title}_COOP_X2{suffix_tag}"
                preview_filename = f"{clean_title}_COOP_X2{suffix_tag}_preview.html"
            else:
                measures = SSCWriter.build_single_measures(event_map, num_measures)
                sf_tag = str(sf_profile.get("folder_tag", ""))
                suffix_tag = ("_DDC" if ddc_used else "") + sf_tag
                out_dir = app_path("output", f"{clean_title}_S{selected_meter}{suffix_tag}")
                chart_name = f"{clean_title}_S{selected_meter}{suffix_tag}"
                preview_filename = f"{clean_title}_S{selected_meter}{suffix_tag}_preview.html"

            os.makedirs(out_dir, exist_ok=True)

            # Đổi tên file audio sang 100% ASCII sạch khi copy vào thư mục output để PumpSanity / StepF2 mở được 100%
            # (tránh lỗi không đọc được file khi tên gốc chứa chữ Nhật/Hàn 【太鼓の達人】 hoặc dấu tiếng Việt!)
            audio_ext = os.path.splitext(os.path.basename(config.audio_path))[1].lower() or ".mp3"
            safe_audio_name = f"{clean_title}{audio_ext}"
            dest_audio = os.path.join(out_dir, safe_audio_name)
            if os.path.abspath(config.audio_path) != os.path.abspath(dest_audio):
                shutil.copy2(config.audio_path, dest_audio)

            # Tự động tính mốc nghe thử điệp khúc (#SAMPLESTART); để trống sẵn các thẻ #BANNER / #BACKGROUND / #PREVIEWVID / #BGCHANGES trong .ssc để tự gắn ảnh/video!
            sample_m = drop_starts[0] if drop_starts else max(4, int(total_measures * 0.30))
            sample_start_sec = max(0.0, min(max(0.0, float(features.duration) - 16.0), float(timing_map.beat_to_time(sample_m * 4.0))))

            ssc_path = os.path.join(out_dir, f"{clean_title}.ssc")
            meta = {
                "title": config.title,
                "artist": config.artist,
                "stepmaker": config.step_artist,
                "music_file": os.path.basename(dest_audio),
                "banner_file": "",
                "background_file": "",
                "previewvid_file": "",
                "bgchanges": "",
                "sample_start": sample_start_sec,
                "sample_length": 15.0,
                "meter": export_meter if chart_mode in ("double", "halfdouble") else selected_meter,
                "chart_name": chart_name,
                "labels": SSCWriter.build_section_labels(measure_roles),
            }

            # Lập kế hoạch Gimmick chuẩn Andamiro / PumpSanity 0.95.2 (Speed, Scroll, Freeze, Tickcount, Vanish, Appear, Fake, Attack)
            gimmick_info_str = ""
            eff_gimmick_level = GimmickPlanner.normalize_level(
                getattr(config, "gimmick_level", "STANDARD"),
                enable_flag=bool(getattr(config, "use_gimmicks", True)),
            )
            speed_shift_on = bool(getattr(config, "enable_speed_shift", False))
            if eff_gimmick_level != "OFF" or speed_shift_on:
                directives_list = list(directives) if (config.use_ai_director and 'directives' in locals() and directives) else None
                g_res = GimmickPlanner.plan_andamiro_gimmicks(
                    timing_map=timing_map,
                    total_measures=total_measures,
                    measure_drives=measure_drives,
                    measure_rms=measure_rms,
                    directives=directives_list,
                    measure_roles=measure_roles,
                    measures=measures,
                    gimmick_level=eff_gimmick_level,
                    chart_mode=chart_mode,
                    measure_plans=all_measure_plans,
                    target_meter=selected_meter,
                    ddc_tick_grid=ddc_tick_grid,
                    enable_speed_shift=speed_shift_on,
                    v3_impact_probs=ddc_musical_signals.get("v3_impact_probs"),
                    v3_tri3_probs=ddc_musical_signals.get("v3_tri3_probs"),
                    stem_grid=ddc_musical_signals.get("stem_grid"),
                )
                measures = GimmickPlanner.apply_note_gimmicks_to_measures(
                    measures=measures,
                    gimmick_result=g_res,
                    chart_mode=chart_mode,
                )
                # Cập nhật lại #FAKES chính xác theo các Fake Decoy Wall thực sự được chèn vào dòng trống
                if g_res.fakes_entries:
                    timing_map.raw_tags["FAKES"] = ",\n     ".join(
                        f"{b:.6f}={l:.6f}" for b, l in g_res.fakes_entries
                    )
                else:
                    timing_map.raw_tags["FAKES"] = ""

                g_label = (f"{eff_gimmick_level}+SPEED_SHIFT" if (eff_gimmick_level != "OFF" and speed_shift_on)
                           else ("SPEED_SHIFT" if speed_shift_on else eff_gimmick_level))
                self.msg_queue.put((
                    "log",
                    f"[GIMMICK {g_label}] Speeds={len(g_res.speeds_entries)} | Scrolls={len(g_res.scrolls_entries)} | "
                    f"Ticks={len(g_res.tickcounts_entries)} | Vanish={g_res.vanish_notes_applied} | "
                    f"Appear={g_res.appear_notes_applied} | Fake={g_res.fake_notes_applied} | Attacks={len(g_res.attacks_entries)}"
                ))
                for s_msg in g_res.summary_messages[:5]:
                    self.msg_queue.put(("log", f"[GIMMICK] {s_msg}"))
                gimmick_info_str = (
                    f"\n- Gimmick ({g_label}): {len(g_res.speeds_entries)} Speed, "
                    f"{len(g_res.scrolls_entries)} Scroll/Freeze, {g_res.vanish_notes_applied} Vanish, "
                    f"{g_res.appear_notes_applied} Appear, {g_res.fake_notes_applied} Fake (0ms sync drift)."
                )
            else:
                timing_map.raw_tags["SCROLLS"] = "0.000000=1.000000"
                timing_map.raw_tags["SPEEDS"] = "0.000000=1.000000=0.000000=0"
                off_ticks, _, _ = GimmickPlanner._build_balanced_tickcounts(
                    measures=measures,
                    measure_roles=measure_roles,
                    slow_sections=None,
                    target_meter=export_meter if chart_mode in ("double", "halfdouble") else selected_meter,
                )
                timing_map.raw_tags["TICKCOUNTS"] = ",\n     ".join(
                    f"{b:.6f}={t_val}" for b, t_val in off_ticks
                )
                timing_map.raw_tags["STOPS"] = ""
                timing_map.raw_tags["FAKES"] = ""
                timing_map.raw_tags["ATTACKS"] = ""

            SSCWriter.write_ssc(ssc_path, meta, timing_map, measures, chart_mode=chart_mode)

            # Xuất bảng thẩm định của Giám khảo AI (nếu có thông tin tóm tắt hiển thị popup)
            judge_info_str = ""
            if judge_report is not None:
                judge_info_str = (
                    f"\n- 🏆 Điểm Giám khảo AI: {judge_report.overall_score}/100 "
                    f"(Nhịp: {judge_report.musicality_score} | Thể lực: {judge_report.ergonomics_score} | Bố cục: {judge_report.choreography_score})\n"
                    f"- 💬 Lời phê: \"{judge_report.general_verdict}\""
                )

            self.msg_queue.put(("progress", 100))
            self.msg_queue.put(("log", f"[COMPLETE] Exported chart (.ssc + audio) to: {out_dir}"))

            # Skip heavy HTML timeline preview on very long nonstop tracks (>15 min) so Step 5/5 finishes instantly
            preview_dir = os.path.abspath(os.path.join(out_dir, "..", "preview"))
            preview_path = os.path.join(preview_dir, preview_filename)
            if float(features.duration) > 900.0:
                self.msg_queue.put((
                    "log",
                    f"[PREVIEW] Skipped HTML Timeline Preview for long nonstop track ({features.duration/60.0:.1f} min > 15 min) — .ssc + audio ready!"
                ))
            else:
                try:
                    from src.timeline_viewer import TimelineViewer
                    TimelineViewer.generate_html(
                        metadata=meta,
                        event_map=event_map,
                        timing_map=timing_map,
                        foot_traces=all_trace_events,
                        output_html_path=preview_path,
                        section_plans=[all_measure_plans.get(i) for i in range(total_measures)]
                    )
                    self.msg_queue.put(("preview_ready", preview_path))
                    self.msg_queue.put(("log", f"[PREVIEW] Generated Timeline Preview at: {preview_path}"))
                except Exception as prev_err:
                    self.msg_queue.put(("log", f"[PREVIEW] Could not generate preview: {prev_err}"))

            self.msg_queue.put(("finished", None))

            dancer_info_str = ""
            if dancer_report is not None:
                dancer_info_str = (
                    f"\n- Virtual Pump Dancer: {dancer_report.playability_score:.1f}/100 | "
                    f"Auto-fixed: {dancer_report.fixes_applied} notes | Critical: {dancer_report.critical_count} | "
                    f"Max Twist: {dancer_report.max_hip_twist_deg:.0f} deg."
                )

            ddc_info_str = ""
            if ddc_used and ddc_stats:
                ddc_info_str = (
                    f"\n- Rhythm Beat: {ddc_stats.get('raw_peak_alignment_pct', 0.0):.1f}% peak alignment "
                    f"({ddc_stats.get('selected_ticks', 0)} beat ticks)."
                )

            if chart_mode in ("double", "halfdouble") and double_stats is not None and double_val_stats is not None:
                is_hd_pop = (chart_mode == "halfdouble")
                lbl_pop = "Half-Double (6-Panel)" if is_hd_pop else "Double (10-Panel)"
                tag_pop = f"HD{export_meter}" if is_hd_pop else f"D{export_meter}"
                stype_pop = "pump-halfdouble" if is_hd_pop else "pump-double"
                info_title = f"Success (PIU {lbl_pop})"
                info_body = (
                    f"Generated {tag_pop} {lbl_pop} chart successfully!\n"
                    f"- Output folder (.ssc + audio): {out_dir}\n"
                    f"- PumpSanity {stype_pop} format ({double_stats['playable_notes']} notes).\n"
                    f"- Biomechanics: Smoothness {double_val_stats['smoothness']:.1f}/100 | "
                    f"Splits: {double_val_stats['wide_splits']} | Max Yaw: {double_val_stats['max_yaw_deg']:.0f} deg.\n"
                    f"- Holds: {double_stats['holds']} | Jumps: {double_stats['jumps']} | "
                    f"Brackets: {double_stats['brackets']} | Triples: {double_stats['triples']}."
                    f"{ddc_info_str}"
                    f"{gimmick_info_str}"
                )
            elif chart_mode == "coop_x2" and coop_stats is not None:
                info_title = "Success (PIU Co-op x2 - PumpSanity)"
                info_body = (
                    f"Generated Co-op x2 chart (base S{selected_meter}) successfully!\n"
                    f"- Output folder (.ssc + audio): {out_dir}\n"
                    f"- PumpSanity pump-double-p format (P1 {{110}} / P2 {{120}}).\n"
                    f"- Side-Switches: {coop_stats['swap_count']} | "
                    f"Cross measures: {coop_stats['cross_measures']} | "
                    f"Unison: {coop_stats['unison_phrases']} phrases | Mirror: {coop_stats['mirror_phrases']} phrases.\n"
                    f"- P1-P2 Collisions: {coop_stats['collisions']} | 0 Hold errors."
                    f"{dancer_info_str}"
                    f"{ddc_info_str}"
                    f"{gimmick_info_str}"
                    f"{judge_info_str}"
                )
            else:
                info_title = "Success (PIU Single)"
                info_body = (
                    f"Generated S{selected_meter} chart successfully!\n"
                    f"- Output folder (.ssc + audio): {out_dir}\n"
                    f"- 100% alternating footwork, zero double-steps.\n"
                    f"- Clean forward body orientation & native holds/brackets."
                    f"{dancer_info_str}"
                    f"{ddc_info_str}"
                    f"{gimmick_info_str}"
                    f"{judge_info_str}"
                )

            self.msg_queue.put(("info", (info_title, info_body)))

            if config.open_output_folder and hasattr(os, "startfile"):
                try:
                    os.startfile(out_dir)
                except Exception:
                    pass

        except Exception as e:
            trace = traceback.format_exc()
            self.msg_queue.put(("log", f"[FATAL EXCEPTION]\n{trace}"))
            self.msg_queue.put(("error", ("Processing Error", str(e))))
        finally:
            self.msg_queue.put(("finished", None))


if __name__ == "__main__":
    tk_root = tk.Tk()
    app = PumpChartGenGUI(tk_root)
    tk_root.mainloop()