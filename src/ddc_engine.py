"""
DDC Neural Beat-Sync Engine cho Pump It Up (5-panel Single & Co-op x2).

Chuyển thể trực tiếp mạng Dance Dance Convolution (DDC `model_sp-56000`,
Chris Donahue et al., 2017) sang PyTorch thuần (KHÔNG cần TensorFlow / Essentia):
  1. Trích xuất 3-scale Mel Spectrogram chuẩn DDC:
     - fs = 44100 Hz, nhop = 441 (100 Hz, dt = 0.01s)
     - 3 thang FFT [1024, 2048, 4096], cửa sổ Blackman-Harris-62 chuẩn hóa
     - 80 dải Mel HTK (27.5 Hz -> 16000 Hz, unit_sum), log(mel + 1e-16), chuẩn hóa Z theo `norm.pkl`
  2. Suy luận mạng CNN+MLP `DDCOnsetNet` (context radius = 7 -> 15x80x3) cho xác suất đặt nốt p(t) ∈ [0, 1]
  3. Peak-picking chuẩn DDC (`np.hamming(5)` + `argrelextrema`) + căn chỉnh ngưỡng theo cấp độ PIU (S8–S23)
  4. Biên đạo 5 nút PIU (0=↙, 1=↖, 2=⏹, 3=↗, 4=↘) trực tiếp trên các đỉnh beat DDC qua `FootSolver`:
     - 0% Double-Step, 0% 1/16 Jack, 0 lỗi Hold
     - Ánh xạ Bass/Kick -> hàng dưới/tâm {0,2,4}, Vocal/Lead -> hàng trên {1,3}
     - Motif chuẩn PIU: Staircase, Smooth Twist, Drill, Jump 10 hình đa dạng, 2-panel Bracket (S18+),
       Hold ngân tự nhiên trên khoảng nghỉ DDC, và đối xứng gương (Mirror 4/8 khuôn).
"""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import argrelextrema

from src.app_paths import resource_path
from src.foot_solver import ALLOWED_BRACKETS, FootSolver
from src.foot_state import BodyOrientation, FootState, FootTraceEvent
from src.genre_manager import (
    BPMBandPolicy,
    MusicGenre,
    SkillFocus,
    SKILL_FOCUS_PROFILES,
    get_bpm_band_pair_bonus,
    get_bpm_band_trigram_bonus,
    get_rise_trigram_bonus,
    get_rise_pair_bonus,
    get_rise_drill_pair_bonus,
)
from src.section_planner import MeasurePacingPlan
from src.native_musicality import (
    NativeAudioListener,
    SingleBeamPhrasePlanner,
    ThematicPhraseEvolution,
)
from src.step_transformer import (
    DOUBLE_HOLD_ID_TO_ROW as _AI_DHOLD_ID_TO_ROW,
    DOUBLE_HOLD_TO_ID as _AI_DHOLD_TO_ID,
    FEAT_DIM_V2 as _AI_FEAT_DIM_V2,
    PAIR_TO_ID as _AI_PAIR_TO_ID,
    PIUStepAdvisor,
    TRIPLE_ID_TO_ROW as _AI_TRIPLE_ID_TO_ROW,
    build_event_feature_matrix as _build_ai_step_feats,
    row_to_single_token as _row_to_ai_tok,
)
from src.timing import PiecewiseTimingMap


_DEFAULT_MODEL_PATH = resource_path("assets", "models", "ddc_onset_net.pt")

# Authentic pure forward stamina runs (56 canonical + 56 mirrors = 112 shapes) mined from 8,033 official PIU
# charts plus Eurobeat Is Fantastic Nonstop Mix S18 & Gargoyle Full Song S20.
# Used exclusively when DDC marathon_mode=True (zero impact on standard DDC).
_MARATHON_BASE_RUNS_16: Tuple[Tuple[int, ...], ...] = (
    (4, 1, 2, 0, 4, 2, 3, 0), (4, 2, 3, 0, 4, 1, 2, 0),
    (4, 1, 2, 0, 3, 2, 4, 0), (4, 0, 2, 1, 4, 0, 3, 2),
    (0, 4, 1, 2, 0, 4, 2, 3), (3, 2, 4, 0, 2, 1, 4, 0),
    (2, 3, 0, 4, 1, 2, 0, 4), (4, 0, 2, 0, 4, 2, 3, 0),
    (0, 3, 2, 4, 0, 2, 0, 4), (4, 2, 3, 0, 2, 1, 4, 0),
    (1, 2, 0, 4, 2, 3, 2, 4), (4, 0, 2, 1, 4, 0, 3, 0),
    (0, 2, 1, 4, 0, 3, 0, 4), (2, 0, 3, 2, 4, 0, 2, 1),
    (4, 2, 3, 2, 4, 0, 2, 1), (3, 0, 4, 1, 2, 0, 4, 2),
    (4, 0, 2, 1, 4, 2, 3, 0), (2, 0, 4, 2, 3, 0, 4, 1),
    (0, 2, 1, 4, 0, 4, 2, 3), (3, 2, 4, 0, 2, 1, 4, 2),
    (1, 4, 2, 3, 0, 4, 1, 2), (4, 0, 3, 0, 4, 1, 2, 0),
    (0, 4, 1, 2, 0, 4, 2, 4), (3, 2, 4, 0, 4, 1, 2, 0),
    (0, 3, 0, 4, 1, 2, 0, 4), (3, 2, 4, 0, 2, 0, 4, 2),
    (1, 2, 0, 3, 2, 4, 0, 2), (4, 0, 3, 2, 4, 1, 2, 0),
    (2, 3, 0, 4, 0, 2, 1, 4), (3, 2, 4, 1, 2, 0, 3, 2),
    (2, 0, 3, 2, 4, 1, 2, 0), (1, 2, 0, 2, 1, 3, 2, 4),
    (0, 3, 2, 4, 0, 2, 1, 4), (0, 4, 2, 4, 0, 2, 1, 4),
    (4, 1, 2, 0, 4, 2, 4, 0), (0, 2, 0, 4, 2, 3, 0, 4),
    (0, 2, 1, 4, 0, 3, 2, 4), (0, 4, 1, 4, 0, 3, 2, 4),
    (4, 2, 3, 0, 4, 1, 4, 0), (2, 1, 4, 0, 3, 2, 4, 0),
    (4, 0, 2, 1, 2, 0, 3, 2), (0, 4, 1, 4, 0, 4, 2, 3),
    (0, 3, 0, 2, 1, 4, 1, 2), (1, 2, 1, 4, 2, 3, 1, 2),
    (0, 3, 0, 2, 1, 3, 2, 4), (2, 1, 3, 1, 2, 0, 4, 2),
    (3, 2, 3, 0, 2, 1, 3, 2), (1, 2, 1, 4, 2, 3, 2, 4),
    (2, 1, 4, 2, 3, 2, 4, 1), (4, 0, 4, 2, 3, 1, 3, 2),
    (0, 3, 2, 3, 0, 2, 1, 3), (2, 4, 1, 4, 2, 3, 0, 3),
    (2, 4, 1, 4, 2, 3, 1, 2), (1, 4, 2, 3, 0, 3, 2, 4),
    (3, 2, 4, 2, 3, 1, 2, 0), (3, 2, 3, 0, 2, 1, 2, 0),
)
_MARATHON_EURO_GARG_RUNS_16: Tuple[Tuple[int, ...], ...] = tuple(
    dict.fromkeys(
        seq
        for base in _MARATHON_BASE_RUNS_16
        for seq in (base, tuple(4 - x for x in base))
    )
)

# 8 hình Jump/Bracket tự nhiên chuẩn thảm PIU (loại bỏ cặp dọc (0,1)/(3,4) gây vặn ngang khó chịu trong stream!)
_ALL_JUMP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 3), (0, 3), (1, 4),
    (0, 2), (2, 4), (1, 2), (2, 3),
)

# Jump 2 chân thuần (KHÔNG bị FootSolver hiểu nhầm thành 1-foot Bracket ở S15+)
_PURE_TWO_FOOT_JUMPS: Tuple[Tuple[int, int], ...] = (
    (0, 4), (1, 3), (0, 3), (1, 4),
)

# 4 hình Bracket 1 chân chuẩn giải phẫu thảm Pump It Up thật (chỉ qua nút tâm 2=⏹; cấm kẹp dọc 0+1 / 3+4!)
_LEFT_BRACKETS: Tuple[Tuple[int, int], ...] = ((0, 2), (1, 2))
_RIGHT_BRACKETS: Tuple[Tuple[int, int], ...] = ((2, 3), (2, 4))

# ═══════════════════════════════════════════════════════════════════════════════
#  KHO MOTIF PHOENIX BOSS S20–S23 (HỌC TRỰC TIẾP DNA TỪ GGWANG - THE LAST REBELLION S23)
#  Mỗi template gồm (l_first_steps, r_first_steps), trong đó mỗi phần tử là:
#    (tick_offset, row_5char, hold_duration_ticks_or_0)
#  Tự động chọn vế L-first hoặc R-first khớp chân vừa bước -> 100% L-R luân phiên, 0% Double-Step!
# ═══════════════════════════════════════════════════════════════════════════════

def _make_phoenix_boss_templates() -> Dict[str, Tuple[List[Tuple[int, str, int]], List[Tuple[int, str, int]]]]:
    templates: Dict[str, Tuple[List[Tuple[int, str, int]], List[Tuple[int, str, int]]]] = {}

    # 1a. Rolling Pivot Bracket Drill A (RM72 / RM16 - 16 bước 1/16 trọn khuôn, 1 chân trụ Bracket, chân kia trượt 4->3 / 1->0)
    templates["ROLL_DRILL_A_16"] = (
        [(i, ("01100" if i % 2 == 0 else ("00001" if i < 8 else "00010")), 0) for i in range(16)],
        [(i, ("00101" if i % 2 == 0 else ("01000" if i < 8 else "10000")), 0) for i in range(16)],
    )
    # 1b. Rolling Pivot Bracket Drill B (RM73 / RM17 - 16 bước 1/16 trọn khuôn, 1 chân trụ góc, chân kia cuộn Bracket 2+3->2+4 / 0+2->1+2)
    templates["ROLL_DRILL_B_16"] = (
        [(i, ("10000" if i % 2 == 0 else ("00110" if i < 8 else "00101")), 0) for i in range(16)],
        [(i, ("00010" if i % 2 == 0 else ("10100" if i < 8 else "01100")), 0) for i in range(16)],
    )
    # 1c. Cross-Shift Bracket Drill 10 bước 1/16 (bắt đầu từ phách 1.0 = offset 4: ↙<->[⏹+↘] x5 ==> ↗<->[↙+⏹] x5)
    l_cross = ["10000", "00101", "10000", "00101", "10000", "00010", "10100", "00010", "10100", "00010"]
    r_cross = ["00001", "01100", "00001", "01100", "00001", "01000", "00110", "01000", "00110", "01000"]
    templates["CROSS_DRILL_16"] = (
        [(4 + i, l_cross[i], 0) for i in range(10)],
        [(4 + i, r_cross[i], 0) for i in range(10)],
    )
    # 1d. Rolling / Cross Bracket Drill tốc độ 1/8 (8 bước trọn khuôn cho BPM siêu cao > 208 hoặc S19-S21)
    l_d8 = ["10000", "00101", "10000", "00101", "10000", "00010", "10100", "00010"]
    r_d8 = ["00001", "01100", "00001", "01100", "00001", "01000", "00110", "01000"]
    templates["CROSS_DRILL_8"] = (
        [(i * 2, l_d8[i], 0) for i in range(8)],
        [(i * 2, r_d8[i], 0) for i in range(8)],
    )

    # 2a. Phoenix 4-Step Bracket-Led Stream (RM64->RM81 / RM77: đầu mỗi phách dậm 1-foot Bracket dẫn 3 nốt chạy thẳng mượt!)
    l_bs1 = ["01100", "00010", "10000", "00001"] * 2 + ["10100", "00001", "01000", "00010"] * 2
    r_bs1 = ["00110", "01000", "00001", "10000"] * 2 + ["00101", "10000", "00010", "01000"] * 2
    templates["BRK_STREAM_DOWNBEAT"] = (
        [(i, l_bs1[i], 0) for i in range(16)],
        [(i, r_bs1[i], 0) for i in range(16)],
    )
    # 2b. Phoenix Offbeat Bracket-Led Stream (RM87 / RM85: Bracket rơi vào nốt 1/16 thứ 2 của mỗi phách, nảy cực gắt!)
    l_bs2 = ["10000", "00110", "01000", "00001", "01000", "00101", "10000", "00010"] * 2
    r_bs2 = ["00001", "01100", "00010", "10000", "00010", "10100", "00001", "01000"] * 2
    templates["BRK_STREAM_OFFBEAT"] = (
        [(i, l_bs2[i], 0) for i in range(16)],
        [(i, r_bs2[i], 0) for i in range(16)],
    )

    # 2c. Phoenix Bracket-Led Stream tốc độ 1/8 (8 bước trọn khuôn dành riêng cho HYPER_SPEED >= 209 BPM!)
    l_bs8 = ["01100", "00010", "10000", "00001", "10100", "00001", "01000", "00010"]
    r_bs8 = ["00110", "01000", "00001", "10000", "00101", "10000", "00010", "01000"]
    templates["BRK_STREAM_8"] = (
        [(i * 2, l_bs8[i], 0) for i in range(8)],
        [(i * 2, r_bs8[i], 0) for i in range(8)],
    )

    # 3. Phoenix Dual-Side Bracket-Under-Hold Cameo (RM76 / RM80: 2 phách trái giữ Hold + phải kẹp 2 Bracket -> đổi chân ngay!)
    templates["DUAL_HOLD_BRK"] = (
        [
            (0, "20000", 6), (2, "00110", 0), (4, "00101", 0),
            (8, "00020", 6), (10, "10100", 0), (12, "01100", 0),
        ],
        [
            (0, "00002", 6), (2, "01100", 0), (4, "10100", 0),
            (8, "02000", 6), (10, "00101", 0), (12, "00110", 0),
        ],
    )

    # 3b. Dual-Side Bracket-Under-Hold cho BPM siêu cao >= 202 BPM (1 Bracket mỗi nửa -> giãn 6 tick = 1.5 beat >= 375ms, 0% DS!)
    templates["DUAL_HOLD_BRK_FAST"] = (
        [(0, "20000", 5), (2, "00101", 0), (8, "00020", 5), (10, "10100", 0)],
        [(0, "00002", 5), (2, "10100", 0), (8, "02000", 5), (10, "00101", 0)],
    )

    # 4. Phoenix Diagonal Jump-Gallop Cadence (RM68-71: Jump chéo ↖+↘ -> lấy đà 1/8+1/16 -> Jump chéo ↙+↗ đối xứng!)
    gallop = [
        (0, "01001", 0), (2, "01000", 0), (3, "00100", 0),
        (4, "10010", 0), (6, "00010", 0), (7, "00100", 0),
        (8, "01001", 0), (10, "00001", 0), (11, "00100", 0),
        (12, "10010", 0), (14, "10000", 0), (15, "00100", 0),
    ]
    templates["JUMP_GALLOP"] = (gallop, gallop)

    # 5. Gargoyle 3-Panel Side-Triangle Run (học từ Gargoyle Full Song S20 M046, 2 khuôn liên tiếp:
    #    Khuôn lặp 1 = 3 nút Trái {0=↙, 1=↖, 2=⏹} -> Khuôn lặp 2 = 3 nút Phải {2=⏹, 3=↗, 4=↘}!
    #    Đã kiểm định 100.0/100 điểm HumanDancerSimulator, 0 Double-Step, 0 Over-Twist trên cả 2 vế L-first & R-first!)
    def _row1(p: int) -> str:
        a = ["0", "0", "0", "0", "0"]
        a[p] = "1"
        return "".join(a)

    s3_l_bar_lfirst = [1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1]
    s3_r_bar_lfirst = [3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3]
    s3_l_bar_rfirst = [2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1]
    s3_r_bar_rfirst = [3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3]
    templates["SIDE3_TRI_16"] = (
        [(i, _row1(p), 0) for i, p in enumerate(s3_l_bar_lfirst + s3_r_bar_lfirst)],
        [(i, _row1(p), 0) for i, p in enumerate(s3_l_bar_rfirst + s3_r_bar_rfirst)],
    )
    # Bản 1/8 (2 khuôn = 16 bước: 8 bước 3 nút Trái -> 8 bước 3 nút Phải) cho BPM siêu cao >= 209 hoặc S18-S19 nhanh!
    s3_l8_lfirst = [1, 0, 2, 1, 0, 2, 1, 0]
    s3_r8_lfirst = [3, 4, 2, 3, 4, 2, 3, 4]
    s3_l8_rfirst = [2, 1, 0, 1, 2, 1, 0, 1]
    s3_r8_rfirst = [2, 3, 4, 3, 2, 3, 4, 3]
    templates["SIDE3_TRI_8"] = (
        [(i * 2, _row1(p), 0) for i, p in enumerate(s3_l8_lfirst + s3_r8_lfirst)],
        [(i * 2, _row1(p), 0) for i, p in enumerate(s3_l8_rfirst + s3_r8_rfirst)],
    )

    # 6. Drop Triple-Bracket Slam (3 nút chụm chân 2 bên Trái <-> Phải đúng cú ĐÙNG-ĐÙNG-ĐÙNG-ĐÙNG to nhất bài, S16+):
    #    - 01101 (↖+⏹+↘) <-> 10110 (↙+⏹+↗): chéo 2 bên trái-phải kinh điển PIU!
    #    - 11100 (3 nút bên trái) <-> 00111 (3 nút bên phải): nghiêng 2 bên trái-phải!
    templates["TRIPLE_SLAM_DIAG_4"] = (
        [(0, "01101", 0), (4, "10110", 0), (8, "01101", 0), (12, "10110", 0)],
        [(0, "10110", 0), (4, "01101", 0), (8, "10110", 0), (12, "01101", 0)],
    )
    templates["TRIPLE_SLAM_SIDE_4"] = (
        [(0, "11100", 0), (4, "00111", 0), (8, "01101", 0), (12, "10110", 0)],
        [(0, "00111", 0), (4, "11100", 0), (8, "10110", 0), (12, "01101", 0)],
    )
    templates["TRIPLE_SLAM_DIAG_3"] = (
        [(0, "01101", 0), (4, "10110", 0), (8, "01101", 0)],
        [(0, "10110", 0), (4, "01101", 0), (8, "10110", 0)],
    )

    # 7. Boss Anchor-Hold Fast Jack (S21-S23): 1 foot anchors a brief 1-1.5s hold while the opposite foot fires
    #    a crisp rapid 1/16 boss jack burst on a single panel, then switches sides cleanly (0% double-step).
    templates["ANCHOR_HOLD_JACK_16"] = (
        [
            (0, "20000", 6), (1, "00001", 0), (2, "00001", 0), (3, "00001", 0), (4, "00001", 0), (5, "00001", 0),
            (8, "00002", 6), (9, "10000", 0), (10, "10000", 0), (11, "10000", 0), (12, "10000", 0), (13, "10000", 0),
        ],
        [
            (0, "00002", 6), (1, "10000", 0), (2, "10000", 0), (3, "10000", 0), (4, "10000", 0), (5, "10000", 0),
            (8, "20000", 6), (9, "00001", 0), (10, "00001", 0), (11, "00001", 0), (12, "00001", 0), (13, "00001", 0),
        ],
    )
    templates["ANCHOR_HOLD_JACK_UPPER_16"] = (
        [
            (0, "02000", 6), (1, "00010", 0), (2, "00010", 0), (3, "00010", 0), (4, "00010", 0), (5, "00010", 0),
            (8, "00020", 6), (9, "01000", 0), (10, "01000", 0), (11, "01000", 0), (12, "01000", 0), (13, "01000", 0),
        ],
        [
            (0, "00020", 6), (1, "01000", 0), (2, "01000", 0), (3, "01000", 0), (4, "01000", 0), (5, "01000", 0),
            (8, "02000", 6), (9, "00010", 0), (10, "00010", 0), (11, "00010", 0), (12, "00010", 0), (13, "00010", 0),
        ],
    )
    templates["ANCHOR_HOLD_JACK_8"] = (
        [
            (0, "20000", 7), (1, "00001", 0), (3, "00001", 0), (5, "00001", 0),
            (8, "00002", 7), (9, "10000", 0), (11, "10000", 0), (13, "10000", 0),
        ],
        [
            (0, "00002", 7), (1, "10000", 0), (3, "10000", 0), (5, "10000", 0),
            (8, "20000", 7), (9, "00001", 0), (11, "00001", 0), (13, "00001", 0),
        ],
    )
    return templates


_PHOENIX_BOSS_TEMPLATES = _make_phoenix_boss_templates()

# Cache nhẹ filterbank Mel, model & CNN features theo bài để không tính lặp giữa slow-detector và generator
_MEL_FB_CACHE: Dict[int, np.ndarray] = {}
_WINDOW_CACHE: Dict[int, np.ndarray] = {}
_MODEL_CACHE: Dict[str, Tuple["DDCOnsetNet", np.ndarray, np.ndarray, Dict[str, float]]] = {}
_CNN_FEAT_CACHE: Dict[Tuple[str, float], Tuple[torch.Tensor, float]] = {}
_LONG_PROB_CACHE: Dict[Tuple[str, float, int], Tuple[np.ndarray, np.ndarray, float]] = {}


def _blackmanharris62(n: int) -> np.ndarray:
    if n not in _WINDOW_CACHE:
        k = np.arange(n, dtype=np.float64)
        w = (
            0.42323
            - 0.49755 * np.cos(2.0 * np.pi * k / (n - 1))
            + 0.07922 * np.cos(4.0 * np.pi * k / (n - 1))
        )
        w = (w / np.sum(w)).astype(np.float32)
        _WINDOW_CACHE[n] = w
    return _WINDOW_CACHE[n]


def _essentia_mel_filterbank(
    nfft: int,
    sr: float = 44100.0,
    nbands: int = 80,
    fmin: float = 27.5,
    fmax: float = 16000.0,
) -> np.ndarray:
    if nfft in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[nfft]

    def hz2mel(f: float) -> float:
        return 1127.0 * math.log(1.0 + f / 700.0)

    def mel2hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (np.exp(m / 1127.0) - 1.0)

    m_pts = np.linspace(hz2mel(fmin), hz2mel(fmax), nbands + 2)
    f_pts = mel2hz(m_pts)
    freqs = np.linspace(0.0, sr / 2.0, nfft // 2 + 1)
    fb = np.zeros((nbands, nfft // 2 + 1), dtype=np.float32)
    for b in range(nbands):
        fl, fc, fr = float(f_pts[b]), float(f_pts[b + 1]), float(f_pts[b + 2])
        up = (freqs >= fl) & (freqs <= fc)
        if fc > fl:
            fb[b, up] = (freqs[up] - fl) / (fc - fl)
        dn = (freqs >= fc) & (freqs <= fr)
        if fr > fc:
            fb[b, dn] = (fr - freqs[dn]) / (fr - fc)
        s = float(fb[b].sum())
        if s > 0.0:
            fb[b] /= s
    _MEL_FB_CACHE[nfft] = fb
    return fb


class DDCOnsetNet(nn.Module):
    """Kiến trúc chuẩn 100% của Dance Dance Convolution `model_sp-56000` (CNN + MLP)."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn_0 = nn.Conv2d(3, 10, kernel_size=(7, 3), padding=0)
        self.cnn_1 = nn.Conv2d(10, 20, kernel_size=(3, 3), padding=0)
        self.dnn_0 = nn.Linear(1125, 256)
        self.dnn_1 = nn.Linear(256, 128)
        self.logit = nn.Linear(128, 1)

    @staticmethod
    def _tf_max_pool_1x3_same(x: torch.Tensor) -> torch.Tensor:
        w = x.shape[3]
        out_w = math.ceil(w / 3.0)
        pad_needed = max(0, (out_w - 1) * 3 + 3 - w)
        pad_left = pad_needed // 2
        pad_right = pad_needed - pad_left
        if pad_needed > 0:
            x = F.pad(x, (pad_left, pad_right, 0, 0), value=-1e9)
        return F.max_pool2d(x, kernel_size=(1, 3), stride=(1, 3))

    def encode_cnn(self, audio_ctx: torch.Tensor) -> torch.Tensor:
        """audio_ctx: (B, 15, 80, 3) -> trả đặc trưng CNN phẳng theo đúng thứ tự NHWC (B, 1120)."""
        x = audio_ctx.permute(0, 3, 1, 2)
        x = F.relu(self.cnn_0(x))
        x = self._tf_max_pool_1x3_same(x)
        x = F.relu(self.cnn_1(x))
        x = self._tf_max_pool_1x3_same(x)
        return x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)

    def predict_from_cnn(self, conv_feats: torch.Tensor, diff_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([conv_feats, diff_onehot], dim=1)
        x = F.relu(self.dnn_0(x))
        x = F.relu(self.dnn_1(x))
        return torch.sigmoid(self.logit(x)).squeeze(1)

    def forward(self, audio_ctx: torch.Tensor, diff_onehot: torch.Tensor) -> torch.Tensor:
        conv_feats = self.encode_cnn(audio_ctx)
        return self.predict_from_cnn(conv_feats, diff_onehot)


class DDCOnsetPredictor:
    """Bộ trích xuất đặc trưng 3-scale Mel & suy luận đỉnh Onset 100 Hz chuẩn DDC."""

    FS = 44100
    NHOP = 441  # 100 Hz (dt = 0.01s)
    NFFTS = (1024, 2048, 4096)

    def __init__(self, model_path: str = _DEFAULT_MODEL_PATH) -> None:
        self.model_path = os.path.abspath(model_path)
        self.net: Optional[DDCOnsetNet] = None
        self.norm_mean: Optional[np.ndarray] = None
        self.norm_std: Optional[np.ndarray] = None
        self.thresholds: Dict[str, float] = {}
        self.is_ready: bool = False
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.model_path):
            return
        if self.model_path in _MODEL_CACHE:
            self.net, self.norm_mean, self.norm_std, self.thresholds = _MODEL_CACHE[self.model_path]
            self.is_ready = True
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            net = DDCOnsetNet()
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            norm_mean = ckpt["norm_mean"].numpy().astype(np.float32)
            norm_std = ckpt["norm_std"].numpy().astype(np.float32)
            thresholds = dict(ckpt.get("thresholds") or {})
            _MODEL_CACHE[self.model_path] = (net, norm_mean, norm_std, thresholds)
            self.net, self.norm_mean, self.norm_std, self.thresholds = net, norm_mean, norm_std, thresholds
            self.is_ready = True
        except Exception:
            self.is_ready = False

    @classmethod
    def extract_3scale_mel_from_pcm(cls, y: np.ndarray) -> np.ndarray:
        """Extract 3-scale Mel tensor (T, 80, 3) at 100 Hz (nhop=441, fs=44100) from mono float32 PCM."""
        nframes = len(y) // cls.NHOP + 1
        chans = []
        for nfft in cls.NFFTS:
            w = _blackmanharris62(nfft)
            pad_l = nfft // 2
            pad_r = max(0, (nframes - 1) * cls.NHOP + nfft - pad_l - len(y))
            yp = np.pad(y, (pad_l, pad_r), mode="constant")
            stride = yp.strides[0]
            frames = np.lib.stride_tricks.as_strided(
                yp, shape=(nframes, nfft), strides=(cls.NHOP * stride, stride)
            )
            fb = _essentia_mel_filterbank(nfft, sr=float(cls.FS), nbands=80)
            mel_out = np.empty((nframes, 80), dtype=np.float32)
            for st in range(0, nframes, 4096):
                ed = min(nframes, st + 4096)
                spec = np.abs(np.fft.rfft(frames[st:ed] * w, axis=1)).astype(np.float32)
                spec *= spec
                mel_out[st:ed] = np.log(spec @ fb.T + 1e-16)
            chans.append(mel_out)
        return np.stack(chans, axis=-1).astype(np.float32)

    @classmethod
    def extract_3scale_mel(cls, audio_path: str) -> Tuple[np.ndarray, float]:
        """Extract 3-scale Mel tensor (T, 80, 3) at 100 Hz (nhop=441, fs=44100)."""
        y, _ = librosa.load(audio_path, sr=cls.FS, mono=True)
        duration_sec = float(len(y)) / float(cls.FS)
        return cls.extract_3scale_mel_from_pcm(y), duration_sec

    @staticmethod
    def meter_to_coarse_blend(selected_meter: int) -> Tuple[int, int, float]:
        """Ánh xạ cấp độ PIU (S8–S23) sang pha trộn mượt giữa 5 cấp DDC (0..4)."""
        # Anchor: S8->0.3, S10->1.0, S13->2.0, S16->3.0, S19->3.8, S20+->4.0 (Challenge)
        m = max(8, min(23, int(selected_meter)))
        if m <= 10:
            pos = 0.25 + (m - 8) * 0.375
        elif m <= 13:
            pos = 1.0 + (m - 10) / 3.0
        elif m <= 16:
            pos = 2.0 + (m - 13) / 3.0
        elif m <= 20:
            pos = 3.0 + (m - 16) / 4.0
        else:
            pos = 4.0
        c_lo = int(math.floor(pos))
        c_hi = min(4, c_lo + 1)
        alpha = float(pos - c_lo)
        return c_lo, c_hi, alpha

    def _encode_song_cnn(self, audio_path: str, batch_size: int = 512) -> Tuple[torch.Tensor, float]:
        """Chạy trích xuất 3-scale Mel + CNN 1 lần duy nhất cho mỗi file nhạc (cache tối đa 2 bài)."""
        if not self.is_ready or self.net is None:
            raise RuntimeError(f"Chưa nạp được trọng số DDC tại: {self.model_path}")
        abs_fp = os.path.abspath(audio_path)
        try:
            mtime = float(os.path.getmtime(abs_fp))
        except OSError:
            mtime = 0.0
        cache_key = (abs_fp, mtime)
        if cache_key in _CNN_FEAT_CACHE:
            return _CNN_FEAT_CACHE[cache_key]

        feats, duration_sec = self.extract_3scale_mel(audio_path)
        fz = (feats - self.norm_mean) / self.norm_std
        nframes = fz.shape[0]

        padded = np.pad(fz, ((7, 7), (0, 0), (0, 0)), mode="constant")
        s0, s1, s2 = padded.strides
        ctx_all = np.lib.stride_tricks.as_strided(
            padded, shape=(nframes, 15, 80, 3), strides=(s0, s0, s1, s2)
        )

        conv_chunks = []
        with torch.no_grad():
            for st in range(0, nframes, batch_size):
                ed = min(nframes, st + batch_size)
                xb = torch.from_numpy(np.ascontiguousarray(ctx_all[st:ed]))
                conv_chunks.append(self.net.encode_cnn(xb))
        conv_all = torch.cat(conv_chunks, dim=0)

        if len(_CNN_FEAT_CACHE) >= 2:
            _CNN_FEAT_CACHE.clear()
        _CNN_FEAT_CACHE[cache_key] = (conv_all, duration_sec)
        return conv_all, duration_sec

    def _predict_onset_curve_long(
        self,
        audio_path: str,
        selected_meter: int,
        est_duration: float,
        batch_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Stream 5-minute chunks for long tracks (>7 min) keeping peak RAM under ~250 MB."""
        abs_fp = os.path.abspath(audio_path)
        try:
            mtime = float(os.path.getmtime(abs_fp))
        except OSError:
            mtime = 0.0
        ck = (abs_fp, mtime, int(selected_meter))
        if ck in _LONG_PROB_CACHE:
            return _LONG_PROB_CACHE[ck]

        from src.audio_analysis import AudioAnalyzer

        c_lo, c_hi, alpha = self.meter_to_coarse_blend(selected_meter)
        chunk_sec = 300.0
        n_chunks = max(1, int(math.ceil(est_duration / chunk_sec)))
        prob_parts: List[np.ndarray] = []
        total_samples = 0

        with torch.no_grad():
            for ci in range(n_chunks):
                t0 = ci * chunk_sec
                y_c = AudioAnalyzer._load_pcm_chunk(audio_path, sr=self.FS, start_sec=t0, dur_sec=chunk_sec)
                if len(y_c) < self.NHOP * 4:
                    break
                total_samples += len(y_c)
                feats = self.extract_3scale_mel_from_pcm(y_c)
                fz = (feats - self.norm_mean) / self.norm_std
                nf = fz.shape[0]
                padded = np.pad(fz, ((7, 7), (0, 0), (0, 0)), mode="constant")
                s0, s1, s2 = padded.strides
                ctx_all = np.lib.stride_tricks.as_strided(
                    padded, shape=(nf, 15, 80, 3), strides=(s0, s0, s1, s2)
                )
                p_chunk = np.empty(nf, dtype=np.float32)
                for st in range(0, nf, batch_size):
                    ed = min(nf, st + batch_size)
                    xb = torch.from_numpy(np.ascontiguousarray(ctx_all[st:ed]))
                    conv_b = self.net.encode_cnn(xb)
                    oh_lo = torch.zeros((ed - st, 5), dtype=torch.float32)
                    oh_lo[:, c_lo] = 1.0
                    p_lo = self.net.predict_from_cnn(conv_b, oh_lo).numpy()
                    if c_hi != c_lo and alpha > 1e-4:
                        oh_hi = torch.zeros((ed - st, 5), dtype=torch.float32)
                        oh_hi[:, c_hi] = 1.0
                        p_hi = self.net.predict_from_cnn(conv_b, oh_hi).numpy()
                        p_chunk[st:ed] = (1.0 - alpha) * p_lo + alpha * p_hi
                    else:
                        p_chunk[st:ed] = p_lo
                prob_parts.append(p_chunk)

        duration_sec = float(total_samples) / float(self.FS) if total_samples > 0 else est_duration
        probs = np.concatenate(prob_parts).astype(np.float32) if prob_parts else np.zeros(1, dtype=np.float32)
        smoothed = np.convolve(probs, np.hamming(5), mode="same")
        peak_indices = argrelextrema(smoothed, np.greater_equal, order=1)[0].astype(np.int64)
        if len(_LONG_PROB_CACHE) >= 3:
            _LONG_PROB_CACHE.clear()
        _LONG_PROB_CACHE[ck] = (probs, peak_indices, duration_sec)
        return probs, peak_indices, duration_sec

    def predict_onset_curve(
        self,
        audio_path: str,
        selected_meter: int,
        batch_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Return 100 Hz DDC onset probability curve, local peak indices, and audio duration.
        Automatically uses 5-minute streaming chunks for tracks longer than 7 minutes.
        """
        from src.audio_analysis import AudioAnalyzer
        est_dur = AudioAnalyzer.get_audio_duration_fast(audio_path)
        if est_dur > 420.0:
            return self._predict_onset_curve_long(audio_path, selected_meter, est_dur, batch_size=batch_size)

        conv_all, duration_sec = self._encode_song_cnn(audio_path, batch_size=batch_size)
        nframes = int(conv_all.shape[0])

        c_lo, c_hi, alpha = self.meter_to_coarse_blend(selected_meter)
        with torch.no_grad():
            oh_lo = torch.zeros((nframes, 5), dtype=torch.float32)
            oh_lo[:, c_lo] = 1.0
            p_lo = self.net.predict_from_cnn(conv_all, oh_lo).numpy()
            if c_hi != c_lo and alpha > 1e-4:
                oh_hi = torch.zeros((nframes, 5), dtype=torch.float32)
                oh_hi[:, c_hi] = 1.0
                p_hi = self.net.predict_from_cnn(conv_all, oh_hi).numpy()
                probs = (1.0 - alpha) * p_lo + alpha * p_hi
            else:
                probs = p_lo

        # Peak-picking đúng chuẩn mã nguồn DDC gốc (ddc_server.py dòng 190-191)
        smoothed = np.convolve(probs, np.hamming(5), mode="same")
        peak_indices = argrelextrema(smoothed, np.greater_equal, order=1)[0]
        return probs.astype(np.float32), peak_indices.astype(np.int64), duration_sec

    def detect_slow_measures(
        self,
        audio_path: str,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        intro_skip_beats: float = 0.0,
    ) -> List[bool]:
        """
        Dùng chính đường mật độ đỉnh neural DDC (mức tham chiếu Challenge 100 Hz) để phát hiện
        các đoạn nhạc chậm / nửa nhịp / nghỉ ngân (kể cả trên bài EDM/Boss nén to mà RMS không giảm!).
        Trả về mảng bool độ dài `total_measures`.
        """
        out = [False] * max(0, int(total_measures))
        if not self.is_ready or total_measures < 8:
            return out

        probs_ref, peaks_ref, _ = self.predict_onset_curve(audio_path, selected_meter=23)
        thr_ref = float(self.thresholds.get("Challenge", 0.2888))
        n_frames = len(probs_ref)

        bar_pk = np.zeros(total_measures, dtype=np.float32)
        bar_m = np.zeros(total_measures, dtype=np.float32)
        for m in range(total_measures):
            t0 = timing_map.beat_to_time(m * 4.0)
            t1 = timing_map.beat_to_time((m + 1) * 4.0)
            d0 = max(0, int(round(t0 * 100.0)))
            d1 = min(n_frames, int(round(t1 * 100.0)))
            dt = max(0.2, t1 - t0)
            if d1 > d0:
                cnt = int(np.sum((peaks_ref >= d0) & (peaks_ref < d1) & (probs_ref[peaks_ref] >= thr_ref)))
                bar_pk[m] = cnt / dt
                bar_m[m] = float(np.mean(probs_ref[d0:d1]))

        # Làm mượt 4 khuôn để bắt trọn cả câu nhạc chậm (vd: 4-16 khuôn slow breakdown) mà không nhiễu từng nhịp đơn
        kernel = np.ones(4, dtype=np.float32) / 4.0
        sm_pk = np.convolve(bar_pk, kernel, mode="same")
        sm_m = np.convolve(bar_m, kernel, mode="same")

        start_m = max(0, int(intro_skip_beats // 4.0))
        end_m = max(start_m, total_measures - 2)
        active = np.zeros(total_measures, dtype=bool)
        for m in range(start_m, end_m):
            if bar_m[m] >= 0.030:
                active[m] = True
        if int(np.sum(active)) < 8:
            return out

        q25_pk, q50_pk, q75_pk = [float(x) for x in np.percentile(sm_pk[active], [25, 50, 75])]
        q50_m = float(np.percentile(sm_m[active], 50))

        # Chỉ kích hoạt trên bài thực sự có tương phản đoạn nhanh / đoạn chậm
        if q50_pk < 2.2 or q75_pk < 1.18 * max(0.5, q25_pk):
            return out

        raw_slow = [False] * total_measures
        for m in range(start_m, end_m):
            if not active[m]:
                continue
            sustained_slow = (sm_pk[m] < 0.72 * q50_pk)
            sharp_slow = (bar_pk[m] < 0.56 * q50_pk and sm_m[m] < 0.86 * q50_m)
            if sustained_slow or sharp_slow:
                raw_slow[m] = True

        # Bắc cầu 1 khuôn đơn lẻ nằm lọt giữa 2 khuôn chậm (nếu mật độ đỉnh của nó cũng dưới 0.88 * median)
        smoothed = list(raw_slow)
        for m in range(start_m + 1, end_m - 1):
            if not smoothed[m] and raw_slow[m - 1] and raw_slow[m + 1] and bar_pk[m] < 0.88 * q50_pk:
                smoothed[m] = True

        # Xóa gai đơn lẻ 1 khuôn nằm lọt giữa đoạn nhanh (trừ khi thực sự rất lắng < 0.35 * median)
        for m in range(start_m + 1, end_m - 1):
            if smoothed[m] and not smoothed[m - 1] and not smoothed[m + 1] and bar_pk[m] >= 0.35 * q50_pk:
                smoothed[m] = False

        return smoothed


class DDCBeatSyncGenerator:
    """
    Bộ sinh chart Pump It Up dùng chính DDC Neural Step Placement (`model_sp-56000`)
    để chọn thời điểm đặt nốt bám sát beat/vocal/trống của bài nhạc, sau đó biên đạo
    bước chân 5 nút chuẩn cơ học PIU (0% Double-Step, 0% 1/16 Jack, 0 lỗi Hold).
    """

    def __init__(self, model_path: str = _DEFAULT_MODEL_PATH) -> None:
        self.predictor = DDCOnsetPredictor(model_path)

    @property
    def is_ready(self) -> bool:
        return self.predictor.is_ready

    @staticmethod
    def _effective_16th_cap(selected_meter: int, level_profiles: Dict[str, Any], avg_bpm: float = 160.0) -> int:
        band = BPMBandPolicy.classify_band(avg_bpm)
        if selected_meter >= 21:
            if band == BPMBandPolicy.HYPER_SPEED:
                boss_map = {21: 28, 22: 34, 23: 42}
            elif band == BPMBandPolicy.HIGH_BOSS:
                boss_map = {21: 36, 22: 46, 23: 56}
            elif band == BPMBandPolicy.MID_ARCADE:
                boss_map = {21: 48, 22: 58, 23: 72}
            else:  # LOW_TECH (< 146 BPM)
                boss_map = {21: 58, 22: 72, 23: 88}
            return boss_map.get(selected_meter, 56)
        lvl_key = f"S{selected_meter}"
        prof = level_profiles.get(lvl_key, {}) if isinstance(level_profiles, dict) else {}
        try:
            cap = int(prof.get("max_stream_length", 64 if selected_meter <= 20 else 96))
        except (TypeError, ValueError):
            cap = 64
        if selected_meter <= 16:
            try:
                from src.chart_validator import _load_run_rules
                p90 = _load_run_rules().get(lvl_key, {}).get("1/16", {}).get("len_p90")
                if p90 is not None:
                    cap = min(cap, int(float(p90)))
            except Exception:
                pass
        safe_cap = max(4, cap - 2)
        if band == BPMBandPolicy.HYPER_SPEED:
            bpm_cap = 4 if selected_meter <= 15 else (10 if selected_meter <= 18 else 26)
            return max(4, min(safe_cap, bpm_cap))
        if band == BPMBandPolicy.HIGH_BOSS:
            bpm_cap = 6 if selected_meter <= 14 else (10 if selected_meter == 15 else (20 if selected_meter <= 18 else 44))
            return max(4, min(safe_cap, bpm_cap))
        return safe_cap

    @staticmethod
    def _pick_ddc_ticks(
        probs_100hz: np.ndarray,
        peak_indices: np.ndarray,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        intro_skip_beats: float,
        last_active_measure: int,
        selected_meter: int,
        measure_roles: List[str],
        measure_drives: List[float],
        measure_rms: List[float],
        level_profiles: Dict[str, Any],
        detected_genre: Any,
        ddc_tick_grid: Optional[np.ndarray],
        is_stamina_song: bool,
        slow_mask: Optional[List[bool]] = None,
        skill_focus: str = "MIX",
        audio_duration_sec: Optional[float] = None,
        measure_musical_ctx: Optional[List[Dict[str, Any]]] = None,
        v3_onset_probs: Optional[np.ndarray] = None,
        v3_impact_probs: Optional[np.ndarray] = None,
        v3_event_probs: Optional[np.ndarray] = None,
        v3_bar_role_probs: Optional[np.ndarray] = None,
        stem_grid: Optional[np.ndarray] = None,
        phrase_focus_map: Optional[Dict[int, str]] = None,
    ) -> Tuple[List[int], Dict[int, float], Dict[int, float], Dict[str, Any]]:
        """
        Ánh xạ các đỉnh DDC 100 Hz lên lưới 1/16 của bài hát và chọn tập tick đặt nốt
        khớp mật độ cấp độ (S8–S23) mà vẫn giữ nguyên độ nhạy nhạc & tương phản tĩnh/động!
        """
        total_ticks = max(16, total_measures * 16)
        intro_tick = int(round(intro_skip_beats * 4.0))
        end_tick = min(total_ticks, (last_active_measure + 1) * 16)
        safe_audio_end_tick = total_ticks
        if audio_duration_sec is not None and audio_duration_sec > 2.0:
            max_b_audio = timing_map.time_to_beat(max(1.0, float(audio_duration_sec) - 0.35))
            safe_audio_end_tick = max(intro_tick + 16, min(total_ticks, int(math.floor(max_b_audio * 4.0))))
            end_tick = min(end_tick, safe_audio_end_tick)

        # 1. Tính xác suất DDC tại MỌI vạch 1/16 (lấy cực đại trong cửa sổ ±20ms quanh vạch 1/16)
        # và ghi nhận vạch nào thực sự có ĐỈNH DDC gốc (peak_indices) rơi vào!
        tick_peak_prob = np.zeros(total_ticks, dtype=np.float32)
        tick_is_raw_peak = np.zeros(total_ticks, dtype=bool)
        n_frames = len(probs_100hz)

        # Mở rộng nhẹ end_tick nếu phần cuối bài vẫn còn tiếng nhạc/đỉnh DDC rõ (nhưng tuyệt đối không tràn quá audio!)
        for m_tail in range(last_active_measure + 1, total_measures):
            rms_t = measure_rms[m_tail] if m_tail < len(measure_rms) else 0.0
            if rms_t >= 0.045:
                t0_f = max(0, int(round(timing_map.beat_to_time(m_tail * 4.0) * 100.0)))
                t1_f = min(n_frames, int(round(timing_map.beat_to_time((m_tail + 1) * 4.0) * 100.0)))
                if t1_f > t0_f and float(np.max(probs_100hz[t0_f:t1_f])) >= 0.20:
                    end_tick = min(safe_audio_end_tick, (m_tail + 1) * 16)

        for p_idx in peak_indices:
            t_sec = float(p_idx) * 0.01
            beat = timing_map.time_to_beat(t_sec)
            tick = int(round(beat * 4.0))
            if intro_tick <= tick < end_tick:
                # Kiểm tra khoảng cách lệch thời gian sau khi snap không vượt quá nửa ô 1/16
                snap_t = timing_map.beat_to_time(tick * 0.25)
                if abs(snap_t - t_sec) <= 0.14:
                    p_val = float(probs_100hz[p_idx])
                    if p_val > tick_peak_prob[tick]:
                        tick_peak_prob[tick] = p_val
                    tick_is_raw_peak[tick] = True

        # Xác suất nền 100 Hz trực tiếp tại từng vạch 1/16
        tick_raw_prob = np.zeros(total_ticks, dtype=np.float32)
        for tk in range(intro_tick, end_tick):
            t_sec = timing_map.beat_to_time(tk * 0.25)
            f_c = int(round(t_sec * 100.0))
            if 0 <= f_c < n_frames:
                f0 = max(0, f_c - 2)
                f1 = min(n_frames, f_c + 3)
                tick_raw_prob[tk] = float(np.max(probs_100hz[f0:f1]))

        # Phân biệt IM LẶNG THẬT vs NHẠC NHẸ (Vocal/Piano nhỏ vẫn phải có nốt, tuyệt đối không để khoảng trắng vô lý!)
        end_measure = min(total_measures, (end_tick + 15) // 16)
        start_measure = int(intro_tick // 16)
        audible_measure = [False] * total_measures
        for m in range(start_measure, end_measure):
            rms_m = measure_rms[m] if m < len(measure_rms) else 0.0
            s_tk = max(intro_tick, m * 16)
            e_tk = min(end_tick, (m + 1) * 16)
            bar_max_p = float(np.max(tick_raw_prob[s_tk:e_tk])) if e_tk > s_tk else 0.0
            bar_max_on = (
                float(np.max(ddc_tick_grid[s_tk:e_tk, 0]))
                if (ddc_tick_grid is not None and e_tk > s_tk and s_tk < len(ddc_tick_grid))
                else 0.0
            )
            bar_max_sust = (
                float(np.max(ddc_tick_grid[s_tk:e_tk, 3]))
                if (ddc_tick_grid is not None and e_tk > s_tk and s_tk < len(ddc_tick_grid))
                else 0.0
            )
            # Chỉ coi là im lặng thật khi âm lượng gần như bằng 0 VÀ không có đỉnh DDC/onset/nhạc ngân nào!
            if rms_m >= 0.035 or bar_max_p >= 0.14 or bar_max_on >= 0.32 or (rms_m >= 0.020 and bar_max_sust >= 0.25):
                audible_measure[m] = True

        # BẢO VỆ ĐOẠN MỞ ĐẦU IM LẶNG / AMBIENT KHÔNG NHỊP (vd tiếng gió nền đầu The Last Rebellion):
        # Chỉ cắt khi âm lượng thực sự rất nhỏ VÀ chưa có giai điệu/giọng hát rõ -> KHÔNG bao giờ cắt nhầm đoạn ca sĩ vào hát êm!
        orig_audible_cnt = sum(1 for v in audible_measure if v)
        if orig_audible_cnt >= 16:
            aud_rms_vals = [measure_rms[m] for m in range(start_measure, end_measure) if audible_measure[m] and m < len(measure_rms)]
            med_aud_rms = float(np.median(aud_rms_vals)) if aud_rms_vals else 0.25
            trimmed_leading: List[int] = []
            for m in range(start_measure, min(end_measure, start_measure + 8)):
                role_ld = measure_roles[m] if m < len(measure_roles) else "WARMUP"
                if role_ld in ("CLIMAX", "PRE_DROP"):
                    break
                rms_ld = measure_rms[m] if m < len(measure_rms) else 0.0
                harm_ld = (
                    float(measure_musical_ctx[m].get("harmonic_rms", 0.0))
                    if (measure_musical_ctx and m < len(measure_musical_ctx))
                    else 0.0
                )
                s_tk = max(intro_tick, m * 16)
                e_tk = min(end_tick, (m + 1) * 16)
                max_p_ld = float(np.max(tick_raw_prob[s_tk:e_tk])) if e_tk > s_tk else 0.0
                max_on_ld = (
                    float(np.max(ddc_tick_grid[s_tk:e_tk, 0]))
                    if (ddc_tick_grid is not None and e_tk > s_tk and s_tk < len(ddc_tick_grid))
                    else 0.0
                )
                if (
                    max_p_ld >= 0.20
                    or max_on_ld >= 0.36
                    or harm_ld >= 0.22
                    or rms_ld >= min(0.14, max(0.06, 0.28 * med_aud_rms))
                ):
                    break
                if audible_measure[m]:
                    trimmed_leading.append(m)
            if trimmed_leading and (orig_audible_cnt - len(trimmed_leading)) >= int(orig_audible_cnt * 0.70):
                for m_tr in trimmed_leading:
                    audible_measure[m_tr] = False

        # Xác định thời lượng hoạt động thật (tính theo tất cả các khuôn có nhạc nghe được)
        active_sec = max(
            1.0,
            sum(
                max(0.0, timing_map.beat_to_time((m + 1) * 4.0) - timing_map.beat_to_time(m * 4.0))
                for m in range(start_measure, end_measure)
                if audible_measure[m]
            ),
        )

        lvl_key = f"S{selected_meter}"
        prof = level_profiles.get(lvl_key, {}) if isinstance(level_profiles, dict) else {}
        base_target_nps = float(prof.get("target_nps", 2.0 + (selected_meter - 8) * 0.55))

        # Xác định dải BPM thực tế theo TỪNG KHUÔN (hỗ trợ mượt cả bài 1 BPM lẫn Multi-BPM đổi nhịp giữa bài!)
        def _bar_bpm(m_idx: int) -> float:
            try:
                return float(timing_map.get_bpm_at_beat(m_idx * 4.0))
            except Exception:
                return 160.0

        bar_bpms = [_bar_bpm(m_i) for m_i in range(max(1, total_measures))]
        aud_bpms = [bar_bpms[m_i] for m_i in range(start_measure, end_measure) if audible_measure[m_i]]
        song_avg_bpm = float(np.median(aud_bpms)) if aud_bpms else bar_bpms[0]
        bpm_policy = BPMBandPolicy.get_policy(song_avg_bpm, selected_meter)
        bar_policies = [BPMBandPolicy.get_policy(b_val, selected_meter) for b_val in bar_bpms]

        # Điều chỉnh nhẹ theo thể loại + hệ số vật lý của Dải BPM (chống rỗng ở BPM thấp & chống sấy quỷ ở >=209 BPM!)
        genre_scale = 1.0
        if detected_genre == MusicGenre.CHILL_SOFT:
            genre_scale = 0.82 if selected_meter <= 16 else 0.88
        elif detected_genre == MusicGenre.KPOP_VOCAL:
            genre_scale = 0.95
        elif is_stamina_song and selected_meter >= 18 and bpm_policy["band"] != BPMBandPolicy.HYPER_SPEED:
            genre_scale = 1.03

        # Tính ngân sách nốt tích phân theo từng khuôn (khi Multi-BPM, đoạn chậm/nhanh tự cân đúng hệ số nps_scale!)
        weighted_active_sec = 0.0
        for m_i in range(start_measure, end_measure):
            if not audible_measure[m_i]:
                continue
            dt_m = max(0.0, timing_map.beat_to_time((m_i + 1) * 4.0) - timing_map.beat_to_time(m_i * 4.0))
            weighted_active_sec += dt_m * float(bar_policies[m_i]["nps_scale"])
        if weighted_active_sec <= 0.1:
            weighted_active_sec = active_sec * float(bpm_policy["nps_scale"])

        target_events = int(round(base_target_nps * genre_scale * weighted_active_sec))
        # Dự phòng phần trăm Jump/Bracket làm tăng playable_notes thêm ~6–12%
        jump_bonus_factor = 1.03 if selected_meter <= 13 else (1.07 if selected_meter <= 17 else 1.11)
        target_ticks_count = max(16, int(round(target_events / jump_bonus_factor)))

        # Tính điểm xếp hạng âm nhạc (toàn bài & cục bộ trong từng khuôn) cho mọi tick hợp lệ
        candidates: List[Tuple[float, int, bool]] = []
        bar_local_cands: Dict[int, List[Tuple[float, int, bool]]] = {}
        tick_score_map: Dict[int, float] = {}

        for tk in range(intro_tick, end_tick):
            m = tk // 16
            if not audible_measure[m]:
                continue
            in_bar = tk % 16
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            m_bpm_pol = bar_policies[m] if m < len(bar_policies) else bpm_policy

            # Giới hạn lưới nhịp sạch theo độ khó VÀ Dải BPM cục bộ từng khuôn thật của Andamiro:
            is_quarter = (in_bar % 4 == 0)
            is_eighth = (in_bar % 2 == 0)
            is_sixteenth = not is_eighth
            is_drop_r = role in ("CLIMAX", "PRE_DROP")

            if selected_meter <= 8 and not is_quarter:
                continue
            if selected_meter in (9, 10, 11, 12) and is_sixteenth:
                continue
            if is_sixteenth:
                if is_drop_r and not m_bpm_pol["allow_16_drop"]:
                    continue
                if not is_drop_r and not m_bpm_pol["allow_16_verse"]:
                    continue
                if selected_meter in (13, 14) and role not in ("CLIMAX", "RAMP", "PRE_DROP"):
                    continue

            is_peak = bool(tick_is_raw_peak[tk])
            p_ddc = float(tick_peak_prob[tk]) if is_peak else float(tick_raw_prob[tk]) * 0.78
            if v3_onset_probs is not None and tk < len(v3_onset_probs):
                p_ddc = 0.65 * p_ddc + 0.35 * float(v3_onset_probs[tk])
            if v3_impact_probs is not None and tk < len(v3_impact_probs):
                p_ddc = min(1.0, p_ddc + 0.10 * float(v3_impact_probs[tk]))
            aud_onset = float(ddc_tick_grid[tk, 0]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.0
            aud_bass = float(ddc_tick_grid[tk, 1]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.0
            aud_high = float(ddc_tick_grid[tk, 2]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.0
            if stem_grid is not None and tk < len(stem_grid):
                st_drum = float(stem_grid[tk, 0])
                st_bass = float(stem_grid[tk, 1])
                st_voc_on = float(stem_grid[tk, 3])
                aud_onset = max(aud_onset, 0.75 * st_drum, 0.80 * st_voc_on)
                aud_bass = max(aud_bass, 0.85 * st_bass)
                if st_voc_on >= 0.45 and p_ddc < 0.75:
                    p_ddc = min(1.0, p_ddc + 0.16 * st_voc_on)
            aud_energy = max(aud_onset, 0.55 * aud_bass + 0.45 * aud_high)

            # Skip true micro-silence / drop-cutoff ticks so the chart breathes with sudden music stops
            if (
                ddc_tick_grid is not None
                and ddc_tick_grid.shape[1] >= 6
                and tk < len(ddc_tick_grid)
                and float(ddc_tick_grid[tk, 5]) < 0.12
                and aud_onset < 0.22
                and float(ddc_tick_grid[tk, 3]) < 0.18
                and p_ddc < 0.45
            ):
                continue

            # Khử nhiễu phụ âm giọng hát ở các đoạn giàu Vocal / ít trống (không đụng nhạc Instrumental/Drop!):
            # Giúp đoạn ca sĩ hát êm bám chắc lưới 1/4 - 1/8 + Hold ngân, không bắn gai 1/16 lỡ cỡ theo hơi thở!
            m_ctx = measure_musical_ctx[m] if (measure_musical_ctx and m < len(measure_musical_ctx)) else None
            is_vocal_sust_m = bool(m_ctx.get("is_vocal_sustained", False)) if m_ctx else False
            is_vocal_dom_m = (
                bool(m_ctx)
                and float(m_ctx.get("harmonic_rms", 0.0)) >= 0.25
                and float(m_ctx.get("percussive_ratio", 0.50)) < 0.38
            )
            if is_sixteenth and is_vocal_sust_m and not is_drop_r:
                if aud_bass < 0.48 and p_ddc < 0.62:
                    continue

            vocal_grid_mult = 1.0
            if is_vocal_dom_m and not is_drop_r:
                if is_quarter:
                    vocal_grid_mult = 1.08
                elif is_eighth:
                    vocal_grid_mult = 1.04
                elif aud_bass < 0.42 and p_ddc < 0.56:
                    vocal_grid_mult = 0.74

            # Điểm cục bộ trong khuôn (dùng để luôn bắt đúng nhịp thật ở các đoạn nhạc êm/vocal, không bị đoạn Drop to át mất!)
            local_grid_bonus = 0.07 if is_quarter else (0.03 if is_eighth else 0.0)
            p_focus_tk = phrase_focus_map.get(m // 4, "FULL_DROP") if phrase_focus_map else "FULL_DROP"
            inst_bias_tk = NativeAudioListener.compute_instrument_tick_bias(
                p_focus_tk, tk, ddc_tick_grid, stem_grid
            )
            local_score = (0.65 * p_ddc + 0.30 * aud_energy + (0.09 if is_peak else 0.0) + local_grid_bonus + inst_bias_tk) * vocal_grid_mult
            bar_local_cands.setdefault(m, []).append((float(local_score), tk, is_peak))

            # Bỏ qua ô hoàn toàn không có tín hiệu DDC lẫn onset cho bảng toàn cục (nhưng vẫn giữ trong bar_local_cands)
            if not is_peak and p_ddc < 0.035 and aud_onset < 0.28:
                continue

            # Đường cong độ khó động chuẩn PIU Arcade (Dynamic Level Arc):
            #   - WARMUP (Mở bài): ~Level N - 2 (nhẹ gọn, lấy nhịp)
            #   - RAMP (Verse/Cầu nối): ~Level N - 1 (chắc chân, chưa bung tường 1/16)
            #   - PRE_DROP: leo thang độ khó dẫn thẳng vào Drop
            #   - CLIMAX (Drop chính): bung đúng Level N -> Final Drop chạm đỉnh N + 0.5!
            is_slow_m = bool(slow_mask and m < len(slow_mask) and slow_mask[m])
            is_final_drop_m = (role == "CLIMAX" and m >= int(total_measures * 0.55))
            role_mult = 0.94  # RAMP mặc định ~Level N - 1 (vd S21 cho S22)
            if role in ("BREAKDOWN", "REST") or is_slow_m:
                role_mult = 0.48 if is_slow_m else (0.62 if not is_stamina_song else 0.68)
            elif role == "WARMUP":
                role_mult = 0.72 if not is_stamina_song else 0.78
            elif role == "COOLDOWN":
                role_mult = 0.74
            elif role == "PRE_DROP":
                role_mult = 0.98 if in_bar < 8 else 1.20
            elif role == "CLIMAX":
                if selected_meter >= 15:
                    role_mult = 1.44 if is_final_drop_m else 1.32
                else:
                    role_mult = 1.30 if is_final_drop_m else 1.22
            elif role == "ENDING":
                role_mult = 0.68

            # Trọng số ưu tiên phách mạnh tự nhiên (phách 1/4 > 1/8 > 1/16 ở level trung bình; S18+ cân bằng để bắt sạch 1/16)
            grid_mult = 1.0
            if selected_meter <= 10:
                grid_mult = 1.18 if is_quarter else 0.66
            elif selected_meter <= 12:
                grid_mult = 1.10 if is_quarter else 0.90
            elif selected_meter <= 15:
                grid_mult = 1.07 if is_quarter else (0.98 if is_eighth else 0.78)
            elif selected_meter <= 18:
                grid_mult = 1.04 if is_quarter else (1.00 if is_eighth else 0.91)
            else:
                grid_mult = 1.02 if is_quarter else (1.00 if is_eighth else 0.97)

            peak_bonus = 0.08 if is_peak else 0.0
            score = (0.76 * p_ddc + 0.24 * aud_energy + peak_bonus) * role_mult * grid_mult * vocal_grid_mult

            tick_score_map[tk] = float(score)
            candidates.append((score, tk, is_peak))

        selected_set: Set[int] = set()
        sustain_only_bars: Set[int] = set()

        # --- PASS 1: ĐẢM BẢO ĐỘ PHỦ NHẠC CỤC BỘ TỪNG KHUÔN (TRIỆT TIÊU KHOẢNG LẶNG TRÊN ĐOẠN CÓ NHẠC!) ---
        # Mọi khuôn có âm thanh nghe được đều lấy trước các đỉnh DDC / onset mạnh nhất CỤC BỘ ngay trong khuôn đó,
        # nên đoạn hát/piano nhẹ không bao giờ bị đoạn Drop to cướp hết nốt!
        for m in range(start_measure, end_measure):
            if not audible_measure[m]:
                continue
            m_cands = bar_local_cands.get(m, [])
            if not m_cands:
                continue
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            rms_m = measure_rms[m] if m < len(measure_rms) else 0.5
            is_slow_m = bool(slow_mask and m < len(slow_mask) and slow_mask[m])
            is_soft_bar = (role in ("BREAKDOWN", "REST", "ENDING") or is_slow_m or rms_m < 0.22)

            # Detect sustain-only / no-syllable ringing bars so we hold cleanly instead of scattering phantom taps
            m_t0, m_t1 = m * 16, min(end_tick, (m + 1) * 16)
            m_on_max = (
                float(np.max(ddc_tick_grid[m_t0:m_t1, 0]))
                if (ddc_tick_grid is not None and m_t1 > m_t0 and m_t1 <= len(ddc_tick_grid))
                else 1.0
            )
            m_v3_on_max = (
                float(np.max(v3_onset_probs[m_t0:m_t1]))
                if (v3_onset_probs is not None and m_t1 > m_t0 and m_t1 <= len(v3_onset_probs))
                else 1.0
            )
            v3_br_top = (
                int(np.argmax(v3_bar_role_probs[m]))
                if (v3_bar_role_probs is not None and m < len(v3_bar_role_probs))
                else -1
            )
            is_sustain_only = False
            if is_soft_bar or role == "COOLDOWN":
                if (
                    (role == "ENDING" and m_on_max < 0.44)
                    or (v3_br_top in (0, 1) and m_on_max < 0.42 and m_v3_on_max < 0.52)
                    or (m_on_max < 0.34 and m_v3_on_max < 0.45)
                ):
                    is_sustain_only = True
                    sustain_only_bars.add(m)

            if is_sustain_only:
                # Keep only genuine syllable/attack ticks (typically 1-2 hold anchors) instead of padding 5-7 phantom taps
                real_cands = []
                for lsc, tk_r, is_pk_r in m_cands:
                    r_on = float(ddc_tick_grid[tk_r, 0]) if (ddc_tick_grid is not None and tk_r < len(ddc_tick_grid)) else 0.0
                    r_v3 = float(v3_onset_probs[tk_r]) if (v3_onset_probs is not None and tk_r < len(v3_onset_probs)) else 0.0
                    if r_on >= 0.30 or r_v3 >= 0.44 or (is_pk_r and float(tick_peak_prob[tk_r]) >= 0.36):
                        real_cands.append((lsc, tk_r, is_pk_r))
                if real_cands:
                    m_cands = real_cands
                    min_bar = min(2, len(real_cands))
                else:
                    # Single clean anchor near beat 0 so the ringing tail becomes one native Hold note
                    q_cands = [c for c in m_cands if (c[1] % 4 == 0)]
                    if q_cands:
                        m_cands = q_cands
                    min_bar = 1
            elif is_soft_bar:
                if selected_meter <= 13:
                    min_bar = 2
                elif selected_meter <= 17:
                    min_bar = 3
                elif selected_meter <= 20:
                    min_bar = 5
                else:
                    min_bar = 7
            elif role in ("WARMUP", "COOLDOWN"):
                min_bar = 2 if selected_meter <= 10 else (3 if selected_meter <= 13 else (4 if selected_meter <= 16 else (5 if selected_meter <= 19 else 7)))
            elif role == "CLIMAX":
                min_bar = 4 if selected_meter <= 10 else (6 if selected_meter <= 13 else (8 if selected_meter <= 16 else (11 if selected_meter <= 19 else 13)))
            elif role == "PRE_DROP":
                min_bar = 3 if selected_meter <= 10 else (5 if selected_meter <= 13 else (7 if selected_meter <= 16 else (9 if selected_meter <= 19 else 11)))
            else:  # RAMP (Verse/Bridge ~Level N - 1)
                min_bar = 3 if selected_meter <= 10 else (4 if selected_meter <= 13 else (6 if selected_meter <= 16 else (8 if selected_meter <= 19 else (9 if selected_meter <= 21 else 10))))

            # Trên đoạn nghỉ S18+: ưu tiên lưới 1/8 sạch (tk % 2 == 0) để Tap-Hold 1/8 đi chân mượt không lệch 1/16
            if is_soft_bar and selected_meter >= 18:
                even_cands = [c for c in m_cands if (c[1] % 2 == 0)]
                if len(even_cands) >= min_bar:
                    m_cands = even_cands

            # Ưu tiên lấy tối thiểu 1 đỉnh mạnh nhất ở nửa đầu khuôn (tick 0..7) và 1 đỉnh ở nửa cuối khuôn (tick 8..15)
            # để tránh dồn nốt vào một góc rồi để trống nửa ô nhịp còn lại!
            half_a = sorted([c for c in m_cands if (c[1] % 16) < 8], key=lambda x: x[0], reverse=True)
            half_b = sorted([c for c in m_cands if (c[1] % 16) >= 8], key=lambda x: x[0], reverse=True)
            picked_bar: List[int] = []
            if half_a:
                picked_bar.append(half_a[0][1])
                tick_score_map.setdefault(half_a[0][1], max(0.15, half_a[0][0]))
            if half_b and len(picked_bar) < min_bar:
                picked_bar.append(half_b[0][1])
                tick_score_map.setdefault(half_b[0][1], max(0.15, half_b[0][0]))

            # Bổ sung đủ min_bar từ các đỉnh cục bộ mạnh tiếp theo trong khuôn (phân bổ đều các phách khi là đoạn nhẹ)
            m_sorted = sorted(m_cands, key=lambda x: x[0], reverse=True)
            for lsc, tk, _ in m_sorted:
                if len(picked_bar) >= min_bar:
                    break
                if tk in picked_bar:
                    continue
                if is_soft_bar and any(abs(tk - ptk) < 2 for ptk in picked_bar):
                    continue
                picked_bar.append(tk)
                tick_score_map.setdefault(tk, max(0.12, lsc))

            # Fallback nếu soft_bar còn thiếu do điều kiện giãn cách >= 2
            if len(picked_bar) < min_bar:
                for lsc, tk, _ in m_sorted:
                    if len(picked_bar) >= min_bar:
                        break
                    if tk not in picked_bar:
                        picked_bar.append(tk)
                        tick_score_map.setdefault(tk, max(0.12, lsc))

            selected_set.update(picked_bar)

        # --- PASS 2: LẤY THÊM CÁC ĐỈNH DDC TOÀN CỤC ĐẠT ĐỈNH CAO NHẤT ĐẾN ĐÚNG MẬT ĐỘ CẤP ĐỘ ---
        raw_cands = [
            c for c in candidates
            if c[2] and c[0] >= 0.06 and c[1] not in selected_set and (c[1] // 16) not in sustain_only_bars
        ]
        raw_cands.sort(key=lambda x: x[0], reverse=True)
        rem_budget = max(0, target_ticks_count - len(selected_set))
        for sc, tk, _ in raw_cands[:rem_budget]:
            selected_set.add(tk)

        # Nếu S18–S23 vẫn còn dưới 94% mục tiêu, bổ sung từ các tín hiệu DDC/onset thứ cấp ở các khuôn sôi động
        if len(selected_set) < int(target_ticks_count * 0.94):
            extra_cands = [
                c for c in candidates
                if c[1] not in selected_set
                and (c[1] // 16) not in sustain_only_bars
                and (c[1] // 16 < len(measure_roles) and measure_roles[c[1] // 16] in ("CLIMAX", "RAMP", "PRE_DROP", "WARMUP"))
                and c[0] >= 0.07
            ]
            extra_cands.sort(key=lambda x: x[0], reverse=True)
            need = target_ticks_count - len(selected_set)
            for sc, tk, _ in extra_cands[:need]:
                selected_set.add(tk)

        # Collapse phantom sustain-tail taps into clean Hold anchors whenever syllables/onsets have ended
        sustain_hold_anchors: Dict[int, int] = {}
        if ddc_tick_grid is not None and len(selected_set) >= 8:
            sorted_pre = sorted(selected_set)
            drop_tks_set: Set[int] = set()
            i_p = 0
            while i_p < len(sorted_pre):
                tk_a = sorted_pre[i_p]
                if tk_a in drop_tks_set:
                    i_p += 1
                    continue
                m_a = tk_a // 16
                role_a = measure_roles[m_a] if m_a < len(measure_roles) else "RAMP"
                if role_a == "CLIMAX":
                    i_p += 1
                    continue
                v3_h_a = (
                    float(v3_event_probs[tk_a, 2] + v3_event_probs[tk_a, 3])
                    if (v3_event_probs is not None and tk_a < len(v3_event_probs) and v3_event_probs.shape[1] >= 4)
                    else 0.0
                )
                sust_a = (
                    float(np.mean(ddc_tick_grid[tk_a:min(len(ddc_tick_grid), tk_a + 6), 3]))
                    if tk_a < len(ddc_tick_grid) else 0.0
                )
                # Look ahead for weak phantom taps sitting inside a ringing tail
                swallowed: List[int] = []
                j_p = i_p + 1
                while j_p < len(sorted_pre):
                    tk_b = sorted_pre[j_p]
                    if tk_b - tk_a > 14:
                        break
                    m_b = tk_b // 16
                    role_b = measure_roles[m_b] if m_b < len(measure_roles) else "RAMP"
                    if role_b == "CLIMAX" or (m_b > 0 and role_b == "CLIMAX" and measure_roles[m_b - 1] != "CLIMAX"):
                        break
                    on_b = float(ddc_tick_grid[tk_b, 0]) if tk_b < len(ddc_tick_grid) else 1.0
                    bs_b = float(ddc_tick_grid[tk_b, 1]) if tk_b < len(ddc_tick_grid) else 1.0
                    v3_on_b = float(v3_onset_probs[tk_b]) if (v3_onset_probs is not None and tk_b < len(v3_onset_probs)) else 0.5
                    v3_imp_b = float(v3_impact_probs[tk_b]) if (v3_impact_probs is not None and tk_b < len(v3_impact_probs)) else 0.0
                    is_phantom_tail = (
                        on_b < 0.28
                        and bs_b < 0.44
                        and v3_on_b < 0.36
                        and v3_imp_b < 0.28
                        and (
                            m_b in sustain_only_bars
                            or role_b in ("ENDING", "BREAKDOWN", "COOLDOWN")
                            or v3_h_a >= 0.26
                            or sust_a >= 0.28
                        )
                    )
                    if is_phantom_tail:
                        swallowed.append(tk_b)
                        j_p += 1
                    else:
                        break

                if swallowed:
                    for tk_rm in swallowed:
                        drop_tks_set.add(tk_rm)
                    next_real_tk = sorted_pre[j_p] if j_p < len(sorted_pre) else min(end_tick - 1, tk_a + 12)
                    tail_end = min(next_real_tk - 2, tk_a + 14)
                    if tail_end >= tk_a + 3:
                        sustain_hold_anchors[tk_a] = tail_end
                    i_p = j_p
                else:
                    if m_a in sustain_only_bars:
                        next_real_tk = sorted_pre[i_p + 1] if (i_p + 1) < len(sorted_pre) else min(end_tick - 1, tk_a + 12)
                        tail_end = min(next_real_tk - 2, tk_a + 14)
                        if tail_end >= tk_a + 3:
                            sustain_hold_anchors[tk_a] = tail_end
                    i_p += 1

            if drop_tks_set:
                selected_set.difference_update(drop_tks_set)

        # Force-lock the exact re-entry downbeat after a sudden micro-silence cutoff (musical drop impact)
        if ddc_tick_grid is not None and ddc_tick_grid.shape[1] >= 6:
            n_g_re = min(end_tick, len(ddc_tick_grid))
            for tk_re in range(max(intro_tick + 2, 4), n_g_re):
                if (
                    float(ddc_tick_grid[tk_re, 5]) >= 0.48
                    and float(ddc_tick_grid[tk_re, 0]) >= 0.52
                    and float(ddc_tick_grid[tk_re - 1, 5]) < 0.14
                    and float(ddc_tick_grid[tk_re - 2, 5]) < 0.16
                ):
                    selected_set.add(tk_re)
                    tick_score_map.setdefault(tk_re, max(0.75, float(tick_raw_prob[tk_re])))

        # Ensure first beat of every major drop has an anchor note
        for m in range(max(1, start_measure), end_measure):
            if m < len(measure_roles) and measure_roles[m] == "CLIMAX" and measure_roles[m - 1] != "CLIMAX":
                tk0 = m * 16
                if intro_tick <= tk0 < end_tick:
                    selected_set.add(tk0)
                    tick_score_map.setdefault(tk0, max(0.65, float(tick_raw_prob[tk0])))

        # 3. Đường cong trần nốt từng ô nhịp theo vai trò đoạn nhạc (Dynamic Level Arc):
        #    - WARMUP/COOLDOWN/ENDING: ~Level N - 2 (mở bài gọn gàng, kể cả trên bài tốc độ cao!)
        #    - RAMP (Verse/Cầu nối): ~Level N - 1 (chắc nhịp nhưng tuyệt đối không thành tường 16/16 trước khi vô Drop!)
        #    - PRE_DROP: leo thang sát trần -> CLIMAX (Drop): mở full 100% + dồn budget tiết kiệm từ Verse vào Drop!
        max_per_bar = 4 if selected_meter <= 8 else (
            6 if selected_meter <= 10 else (
                8 if selected_meter <= 12 else (
                    10 if selected_meter <= 14 else (
                        13 if selected_meter <= 16 else 16
                    )
                )
            )
        )
        warmup_cap = 4 if selected_meter <= 10 else (
            5 if selected_meter <= 13 else (
                7 if selected_meter <= 15 else (
                    8 if selected_meter <= 17 else (
                        9 if selected_meter <= 19 else (
                            10 if selected_meter <= 21 else 11
                        )
                    )
                )
            )
        )
        ramp_cap = 4 if selected_meter <= 10 else (
            6 if selected_meter <= 12 else (
                8 if selected_meter <= 14 else (
                    10 if selected_meter <= 16 else (
                        11 if selected_meter <= 18 else (
                            12 if selected_meter <= 20 else 13
                        )
                    )
                )
            )
        )
        base_warmup_cap = warmup_cap
        base_ramp_cap = ramp_cap
        pruned_set: Set[int] = set()
        for m in range(start_measure, end_measure):
            if not audible_measure[m]:
                continue
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            m_pol_cap = bar_policies[m] if m < len(bar_policies) else bpm_policy
            warmup_cap = max(4, min(max_per_bar, base_warmup_cap + int(m_pol_cap["warmup_delta"])))
            ramp_cap = max(4, min(max_per_bar, base_ramp_cap + int(m_pol_cap["ramp_delta"])))
            is_slow_m = bool(slow_mask and m < len(slow_mask) and slow_mask[m])
            bar_cap = max_per_bar
            if role in ("BREAKDOWN", "REST") or is_slow_m:
                # Trần đoạn nghỉ/nhạc chậm phân tầng rõ theo cấp độ (S21-23 vẫn giữ 7-8 nốt/khuôn kiểu Tap-Hold 1/8 Boss!)
                slow_cap = 3 if selected_meter <= 14 else (4 if selected_meter <= 17 else (6 if selected_meter <= 20 else 8))
                bar_cap = min(bar_cap, slow_cap)
            elif role in ("WARMUP", "COOLDOWN", "ENDING"):
                bar_cap = min(bar_cap, warmup_cap)
            elif role == "RAMP":
                bar_cap = min(bar_cap, ramp_cap)
            elif role == "PRE_DROP":
                bar_cap = min(bar_cap, max(10, max_per_bar - 1) if selected_meter >= 17 else max_per_bar)

            bar_ticks = [tk for tk in range(m * 16, min(end_tick, (m + 1) * 16)) if tk in selected_set]
            if len(bar_ticks) > bar_cap:
                if role in ("BREAKDOWN", "REST") or is_slow_m:
                    # Đoạn nhạc chậm: S18+ giãn đều lưới 1/8 (>= 2 ticks), dưới S18 giãn 1/4 (>= 3 ticks)
                    min_sp = 2 if selected_meter >= 18 else 3
                    ranked = sorted(bar_ticks, key=lambda t: (t % 2 == 0, t % 4 == 0, tick_score_map.get(t, 0.0)), reverse=True)
                    spaced: List[int] = []
                    for cand_t in ranked:
                        if len(spaced) >= bar_cap:
                            break
                        if all(abs(cand_t - ex_t) >= min_sp for ex_t in spaced):
                            spaced.append(cand_t)
                    if len(spaced) < bar_cap:
                        for cand_t in ranked:
                            if len(spaced) >= bar_cap:
                                break
                            if cand_t not in spaced:
                                spaced.append(cand_t)
                    bar_ticks = sorted(spaced)
                elif role in ("WARMUP", "COOLDOWN", "ENDING"):
                    # Mở bài/Hạ nhiệt: ưu tiên giữ phách 1/8 sạch + các đỉnh 1/16 nổi bật nhất -> cảm giác N - 2 cực mượt!
                    bar_ticks.sort(
                        key=lambda t: (t % 4 == 0, t % 2 == 0, tick_score_map.get(t, 0.0)),
                        reverse=True,
                    )
                    bar_ticks = sorted(bar_ticks[:bar_cap])
                else:
                    bar_ticks.sort(key=lambda t: (t == m * 16 and role == "CLIMAX", tick_score_map.get(t, 0.0)), reverse=True)
                    bar_ticks = sorted(bar_ticks[:bar_cap])
            pruned_set.update(bar_ticks)

        # --- PASS 2.5: DỒN QUỸ NỐT TIẾT KIỆM TỪ MỞ BÀI / VERSE VÀO ĐÚNG DROP (CLIMAX -> ĐỈNH N..N+0.5!) ---
        # Nhờ giữ Warmup/Ramp gọn hơn 1–2 cấp, phần mật độ tiết kiệm được sẽ đổ thẳng vào Drop (nhất là Final Drop),
        # giúp trung bình cả bài vẫn chuẩn cấp độ đã chọn nhưng độ tương phản Verse -> Drop cực rõ rệt!
        drop_reclaim_budget = max(0, int(round(target_ticks_count * 1.04)) - len(pruned_set))
        if drop_reclaim_budget > 0 and selected_meter >= 13:
            drop_bar_counts: Dict[int, int] = {}
            for tk in pruned_set:
                bm_c = tk // 16
                drop_bar_counts[bm_c] = drop_bar_counts.get(bm_c, 0) + 1
            drop_reclaim_cands: List[Tuple[float, int]] = []
            for m in range(start_measure, end_measure):
                if not audible_measure[m]:
                    continue
                role = measure_roles[m] if m < len(measure_roles) else "RAMP"
                is_slow_m = bool(slow_mask and m < len(slow_mask) and slow_mask[m])
                if role != "CLIMAX" or is_slow_m:
                    continue
                is_final_m = (m >= int(total_measures * 0.55))
                for lsc, tk, is_pk in bar_local_cands.get(m, []):
                    if tk in pruned_set:
                        continue
                    boost_sc = lsc * (1.15 if is_final_m else 1.0) + (0.08 if is_pk else 0.0)
                    drop_reclaim_cands.append((boost_sc, tk))
            drop_reclaim_cands.sort(key=lambda x: x[0], reverse=True)
            added_reclaim = 0
            for sc_r, tk_r in drop_reclaim_cands:
                if added_reclaim >= drop_reclaim_budget:
                    break
                bm_r = tk_r // 16
                if drop_bar_counts.get(bm_r, 0) >= max_per_bar:
                    continue
                pruned_set.add(tk_r)
                tick_score_map.setdefault(tk_r, max(0.20, sc_r))
                drop_bar_counts[bm_r] = drop_bar_counts.get(bm_r, 0) + 1
                added_reclaim += 1

        # --- PASS 3: BẮC CẦU KHOẢNG TRỐNG BẤT THƯỜNG TRÊN ĐOẠN CÓ NHẠC ---
        # Nếu giữa 2 nốt liên tiếp có khoảng trống quá dài trong khi nhạc vẫn đang chạy (không phải đoạn giữ Hold dài),
        # tự động chèn đỉnh DDC/onset cục bộ mạnh nhất vào giữa để người chơi không bao giờ đứng không trên đoạn có nhạc!
        max_active_gap = 10 if selected_meter <= 11 else (8 if selected_meter <= 15 else 6)
        max_soft_gap = 12 if selected_meter <= 13 else 10
        bridged_set = set(pruned_set)
        for _ in range(3):
            ordered = sorted(bridged_set)
            added_any = False
            for i in range(len(ordered) - 1):
                a, b = ordered[i], ordered[i + 1]
                gap = b - a
                if gap <= max_active_gap:
                    continue
                mid_m = ((a + b) // 2) // 16
                if mid_m >= total_measures or not audible_measure[mid_m]:
                    continue
                mid_role = measure_roles[mid_m] if mid_m < len(measure_roles) else "RAMP"
                is_slow_mid = bool(slow_mask and mid_m < len(slow_mask) and slow_mask[mid_m])
                is_soft_mid = (mid_role in ("BREAKDOWN", "REST", "WARMUP", "ENDING") or is_slow_mid)
                limit_gap = max_soft_gap if is_soft_mid else max_active_gap
                # Nếu khoảng 6–12 ticks ở đoạn nhẹ có tiếng ngân dài (sẽ biến thành Hold) thì giữ nguyên để đặt Hold đẹp!
                if is_soft_mid and gap <= 12 and ddc_tick_grid is not None and a < len(ddc_tick_grid):
                    s_end = min(len(ddc_tick_grid), b)
                    if float(np.mean(ddc_tick_grid[a:s_end, 3])) >= 0.28:
                        continue
                if gap <= limit_gap:
                    continue
                # Chọn đỉnh cục bộ tốt nhất nằm trong khoảng [a+2 .. b-2]
                span_cands = []
                for tk_cand in range(a + 2, b - 1):
                    cm = tk_cand // 16
                    if cm >= total_measures or not audible_measure[cm]:
                        continue
                    if (
                        ddc_tick_grid is not None
                        and ddc_tick_grid.shape[1] >= 6
                        and tk_cand < len(ddc_tick_grid)
                        and float(ddc_tick_grid[tk_cand, 5]) < 0.13
                        and float(ddc_tick_grid[tk_cand, 0]) < 0.25
                    ):
                        continue
                    in_b = tk_cand % 16
                    if selected_meter <= 8 and (in_b % 4 != 0):
                        continue
                    if selected_meter <= 12 and (in_b % 2 != 0):
                        continue
                    p_loc = float(tick_peak_prob[tk_cand]) if tick_is_raw_peak[tk_cand] else float(tick_raw_prob[tk_cand]) * 0.8
                    on_loc = float(ddc_tick_grid[tk_cand, 0]) if (ddc_tick_grid is not None and tk_cand < len(ddc_tick_grid)) else 0.0
                    # Ưu tiên nằm gần chính giữa khoảng trống + đúng đỉnh DDC/onset
                    center_bias = 1.0 - abs(tk_cand - 0.5 * (a + b)) / max(1.0, 0.5 * gap)
                    sc_loc = 0.60 * p_loc + 0.25 * on_loc + 0.15 * center_bias + (0.06 if in_b % 4 == 0 else 0.0)
                    span_cands.append((sc_loc, tk_cand))
                if span_cands:
                    span_cands.sort(key=lambda x: x[0], reverse=True)
                    best_mid_tk = span_cands[0][1]
                    bridged_set.add(best_mid_tk)
                    tick_score_map.setdefault(best_mid_tk, max(0.18, span_cands[0][0]))
                    added_any = True
            if not added_any:
                break

        selected_ticks = sorted(bridged_set)

        # 4. Chốt chặn run 1/16 theo từng đoạn & BPM cục bộ từng khuôn (Dynamic Level Arc + Multi-BPM!)
        cap_16_per_bar = [
            DDCBeatSyncGenerator._effective_16th_cap(selected_meter, level_profiles, avg_bpm=b_v)
            for b_v in bar_bpms
        ]
        min_warmup_cap_16 = min(
            min(c_b, 4 if selected_meter <= 16 else (6 if selected_meter <= 19 else 8))
            for c_b in cap_16_per_bar
        )

        def _cap16_for_tick(tk_check: int) -> int:
            bm_k = tk_check // 16
            c_loc = cap_16_per_bar[bm_k] if bm_k < len(cap_16_per_bar) else cap_16_per_bar[0]
            r_k = measure_roles[bm_k] if bm_k < len(measure_roles) else "RAMP"
            if r_k in ("CLIMAX", "PRE_DROP"):
                return c_loc
            if r_k in ("WARMUP", "COOLDOWN", "ENDING", "BREAKDOWN", "REST"):
                return min(c_loc, 4 if selected_meter <= 16 else (6 if selected_meter <= 19 else 8))
            return min(c_loc, max(6, int(round(c_loc * 0.42))))

        if len(selected_ticks) > min_warmup_cap_16:
            cleaned: List[int] = []
            run_buf: List[int] = []
            for tk in selected_ticks:
                if run_buf and tk - run_buf[-1] == 1:
                    run_buf.append(tk)
                    local_cap_16 = _cap16_for_tick(tk)
                    if len(run_buf) > local_cap_16:
                        # Bỏ 1 tick có điểm DDC thấp nhất trong 4 tick gần cuối và giữ phần đuôi sau nó vào run_buf mới để đảm bảo tuyệt đối <= local_cap_16
                        tail_slice = run_buf[-4:]
                        drop_tk = min(tail_slice, key=lambda t: tick_score_map.get(t, 0.0))
                        drop_idx = run_buf.index(drop_tk)
                        cleaned.extend(run_buf[:drop_idx])
                        run_buf = run_buf[drop_idx + 1:]
                else:
                    if run_buf:
                        cleaned.extend(run_buf)
                    run_buf = [tk]
            if run_buf:
                cleaned.extend(run_buf)
            selected_ticks = sorted(set(cleaned))

        # Bảo hiểm không bao giờ trả rỗng (trường hợp file audio siêu nhỏ / tiếng quá bé)
        if len(selected_ticks) < 8:
            fallback_ticks = list(range(intro_tick, min(end_tick, intro_tick + 64), 4))
            selected_ticks = sorted(set(selected_ticks) | set(fallback_ticks))

        raw_aligned = sum(1 for tk in selected_ticks if tick_is_raw_peak[tk])
        peak_probs_sel = {tk: float(max(tick_peak_prob[tk], tick_raw_prob[tk])) for tk in selected_ticks}
        stats = {
            "total_ddc_raw_peaks": int(np.sum(tick_is_raw_peak)),
            "selected_ticks": len(selected_ticks),
            "raw_peak_aligned": raw_aligned,
            "raw_peak_alignment_pct": round(100.0 * raw_aligned / max(1, len(selected_ticks)), 1),
            "target_ticks": target_ticks_count,
            "active_sec": round(active_sec, 2),
            "sustain_hold_anchors": sustain_hold_anchors,
            "sustain_only_bars": sorted(sustain_only_bars),
        }
        return selected_ticks, peak_probs_sel, tick_score_map, stats

    @staticmethod
    def _annotate_events(
        selected_ticks: List[int],
        tick_probs: Dict[int, float],
        selected_meter: int,
        measure_roles: List[str],
        pre_drop_hold_measures: Set[int],
        level_profiles: Dict[str, Any],
        ddc_tick_grid: Optional[np.ndarray],
        is_stamina_song: bool,
        timing_map: Optional[PiecewiseTimingMap] = None,
        measure_rms: Optional[List[float]] = None,
        slow_mask: Optional[List[bool]] = None,
        measure_drives: Optional[List[float]] = None,
        strict_no_crossover: bool = False,
        skill_focus: str = "MIX",
        max_end_tick: Optional[int] = None,
        repeat_pair_measures: Optional[List[Tuple[int, float]]] = None,
        brain_grid_probs: Optional[np.ndarray] = None,
        v3_event_probs: Optional[np.ndarray] = None,
        v3_impact_probs: Optional[np.ndarray] = None,
        stem_grid: Optional[np.ndarray] = None,
        sudden_drop_bars: Optional[Set[int]] = None,
        sustain_hold_anchors: Optional[Dict[int, int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Gắn nhãn vai trò âm nhạc cho từng tick DDC đã chọn (tích hợp 5 nhóm kỹ năng Pump It Up RISE):
          - MIX / RUN_STAIR / DRILL_JACK / BRACKET_JUMP / LONGNOTE
          - TAP-HOLD / LONG-HOLD NGHỈ: khuôn Breakdown / nhạc chậm -> 1 chân giữ Hold dài (2.5–3.5 beat)
          - IMAGINATION_HOLD: dải cây Hold nối chân (1 vùng điểm nhấn ở MIX, phủ rộng ~45% ở LONGNOTE)
          - DROP_IMPACT: phách 0 mở màn cú Drop (Jump hoặc Bracket)
          - BRACKET: 1-foot Bracket (hỗ trợ cả trong stream 1/8–1/16 ở S18+ / S16+ BRACKET_JUMP)
          - JUMP: Jump 2 chân nhấn mạnh đa dạng 10 hình
          - TAP: bước đơn luân phiên chân
        """
        sf_combo = SkillFocus.build_combo_profile(skill_focus)
        active_skills = set(sf_combo["skills"])
        is_mix = bool(sf_combo["is_mix"])
        has_run = SkillFocus.RUN_STAIR in active_skills
        has_drill = SkillFocus.DRILL_JACK in active_skills
        has_brk = SkillFocus.BRACKET_JUMP in active_skills
        has_ln = SkillFocus.LONGNOTE in active_skills
        has_twist = SkillFocus.TWIST in active_skills
        # Lưu snapshot phân bố xác suất gốc trước khi chỉnh tick trong Drop -> đảm bảo phần Mở bài/Verse giống nhau 100% giữa mọi skill!
        orig_n_ticks = len(selected_ticks)
        orig_prob_vals = [tick_probs.get(tk, 0.0) for tk in selected_ticks]
        # ----- TIỀN XỬ LÝ LONG HOLD & TAP-HOLD NGHỈ (1 chân Hold dài 2.5-3.5 beat, 1 chân dậm chậm) -----
        # + Đặc sản PIU RISE LONGNOTE (MilK / Acquire / 8 6 / PUPA): trong đoạn Drop khi bật LONGNOTE,
        #   dùng thứ tự câu Drop thực (`drop_phrase_ord`) để KHÔNG BAO GIỜ bị sót câu do chẵn/lẻ,
        #   luân phiên Tap-Under-Hold (1 chân neo Hold dài, chân kia dậm 1/8) & Chained Hold-Walk nối đuôi!
        drop_phrases_ordered = sorted({
            bm_d // 4
            for bm_d in range(4, max(5, len(measure_roles) - 2))
            if measure_roles[bm_d] in ("CLIMAX", "PRE_DROP")
        })
        drop_phrase_ord: Dict[int, int] = {p: idx for idx, p in enumerate(drop_phrases_ordered)}
        ln_drop_tap_hold_bars: Set[int] = set()
        if has_ln and timing_map is not None and selected_ticks and selected_meter >= 10:
            n_sel_ln = max(1, len(active_skills))
            ln_slot_idx = list(sf_combo["skills"]).index(SkillFocus.LONGNOTE) if SkillFocus.LONGNOTE in sf_combo["skills"] else 0
            for bm_ln in range(4, max(5, len(measure_roles) - 2)):
                if measure_roles[bm_ln] not in ("CLIMAX", "PRE_DROP"):
                    continue
                p_ln = bm_ln // 4
                p_ord = drop_phrase_ord.get(p_ln, p_ln)
                in_slot = (
                    (n_sel_ln == 1)
                    or (len(drop_phrases_ordered) <= 1)
                    or ((p_ord % n_sel_ln) == ln_slot_idx)
                )
                if in_slot and (bm_ln % 4) == (2 if len(drop_phrases_ordered) <= 1 and n_sel_ln > 1 else 1):
                    ln_drop_tap_hold_bars.add(bm_ln)

        chain_heads: Dict[int, int] = {}
        chain_walks: Set[int] = set()
        dropped: Set[int] = set()
        rest_walk_bars: Set[int] = set()
        if timing_map is not None and selected_ticks:
            sorted_all = sorted(selected_ticks)
            by_bar: Dict[int, List[int]] = {}
            for t in sorted_all:
                by_bar.setdefault(t // 16, []).append(t)
            last_tap_hold_bar = -999
            phrase_th_counts: Dict[int, int] = {}
            for bm in sorted(by_bar.keys()):
                role_b = measure_roles[bm] if bm < len(measure_roles) else "RAMP"
                rms_b = measure_rms[bm] if (measure_rms is not None and bm < len(measure_rms)) else 0.5
                is_slow_b = bool(slow_mask and bm < len(slow_mask) and slow_mask[bm])
                is_ln_drop_th = (bm in ln_drop_tap_hold_bars)
                is_rest_bar = (
                    role_b == "BREAKDOWN"
                    or is_slow_b
                    or is_ln_drop_th
                    or (role_b == "REST" and rms_b >= 0.035)
                    or (role_b == "COOLDOWN" and selected_meter >= 18)
                )
                if not is_rest_bar:
                    continue
                # CHỐNG LẶP ĐOẠN LONG HOLD NHÀM CHÁN:
                # Không đóng khuôn Tap-Under-Hold giống hệt nhau nhiều khuôn liền kề!
                # Trong đoạn Breakdown/Slow/Cooldown kéo dài: luân phiên tối đa 1 khuôn Tap-Under-Hold ->
                # 1 khuôn Hold-Walk nối chân 5 nút (hoặc chạy nhịp nhẹ thoáng) -> tối đa 2 khuôn Tap-Under-Hold / câu 4 khuôn!
                if not is_ln_drop_th:
                    p_th = bm // 4
                    if (bm == last_tap_hold_bar + 1) or (phrase_th_counts.get(p_th, 0) >= 2):
                        if (bm % 4) in (1, 2) and selected_meter >= 12 and not strict_no_crossover:
                            rest_walk_bars.add(bm)
                        continue
                bar_ticks = by_bar[bm]
                if not bar_ticks:
                    continue
                head = bar_ticks[0]
                after = [t for t in sorted_all if t > bar_ticks[-1]]
                next_tick = after[0] if after else None

                # Kiểm tra xem khuôn kế tiếp có phải là cú Drop bùng nổ không -> nếu có thì nhả đuôi sớm 2 tick để vào Drop sắc nét
                next_is_fast_drop = (
                    bm + 1 < len(measure_roles)
                    and measure_roles[bm + 1] == "CLIMAX"
                    and not (slow_mask and bm + 1 < len(slow_mask) and slow_mask[bm + 1])
                )

                # Phân tầng Tap-Hold theo đúng cấp độ:
                # - S14–S17: Hold dài 3.0–3.5b + chân kia dậm 1/4 thưa (tối đa 3 bước -> ~4 nốt/khuôn)
                # - S18–S20: Hold dài 2.5–3.5b + chân kia dậm 1/8 vừa (tối đa 5 bước -> ~5–6 nốt/khuôn)
                # - S21–S23 Boss: Hold dài 3.0–3.5b + chân kia dậm 1/8 liên tục (tối đa 6 bước -> ~7 nốt/khuôn!)
                kept: List[int] = []
                drop_local: List[int] = []
                last_t = head
                if selected_meter >= 14 and len(bar_ticks) >= 2:
                    if selected_meter >= 21:
                        min_gap_sec, min_tk_gap, max_kept = 0.135, 2, 6
                    elif selected_meter >= 18:
                        min_gap_sec, min_tk_gap, max_kept = 0.140, 2, 5
                    else:
                        min_gap_sec, min_tk_gap, max_kept = 0.220, 3, 3
                    for t in bar_ticks[1:]:
                        gap_sec = timing_map.beat_to_time(t * 0.25) - timing_map.beat_to_time(last_t * 0.25)
                        if gap_sec >= min_gap_sec and (t - last_t) >= min_tk_gap and len(kept) < max_kept:
                            kept.append(t)
                            last_t = t
                        else:
                            drop_local.append(t)
                elif len(bar_ticks) >= 2:
                    # Dưới S14: đoạn nhạc chậm ưu tiên Hold dài gọn (nhả trước nốt tiếp theo)
                    drop_local.extend(t for t in bar_ticks[1:] if (t - head) < 10)

                if kept:
                    # Hold dài tối thiểu 10 ticks (2.5 beat), tối đa 14 ticks (3.5 beat), kết thúc gọn sau bước dậm cuối
                    tail_pad = 2 if selected_meter >= 18 else 4
                    end_tk = max(head + 10, kept[-1] + tail_pad)
                    end_tk = min(end_tk, head + 14)
                    if next_tick is not None:
                        end_tk = min(end_tk, next_tick - (3 if next_is_fast_drop else 2))
                    # Nếu bước dậm cuối bị sát đuôi hold quá -> bỏ bước cuối đó để giữ cây Hold đẹp
                    while kept and end_tk < kept[-1] + 2:
                        drop_local.append(kept.pop())
                    if (end_tk - head) >= 8:
                        chain_heads[head] = end_tk
                        chain_walks.update(kept)
                        dropped.update(drop_local)
                        if not is_ln_drop_th:
                            last_tap_hold_bar = bm
                            phrase_th_counts[bm // 4] = phrase_th_counts.get(bm // 4, 0) + 1
                else:
                    # Không có bước dậm phụ -> vẫn đặt cây Hold dài nghỉ (2.0 – 3.5 beat) trên phách đầu khuôn!
                    end_tk = head + 12
                    if next_tick is not None:
                        end_tk = min(end_tk, next_tick - (3 if next_is_fast_drop else 2))
                    if (end_tk - head) >= 6:
                        chain_heads[head] = end_tk
                        dropped.update(drop_local)
                        if not is_ln_drop_th:
                            last_tap_hold_bar = bm
                            phrase_th_counts[bm // 4] = phrase_th_counts.get(bm // 4, 0) + 1
            if dropped:
                selected_ticks = [t for t in selected_ticks if t not in dropped]
            # Làm thoáng nhẹ các khuôn Hold-Walk xen kẽ trong đoạn nghỉ để nối cây Hold 5 nút mượt (giãn >= 2 tick)
            if rest_walk_bars:
                thin_rw: Set[int] = set()
                rw_by_bar: Dict[int, List[int]] = {}
                for tk_r in selected_ticks:
                    bm_r = tk_r // 16
                    if bm_r in rest_walk_bars:
                        rw_by_bar.setdefault(bm_r, []).append(tk_r)
                for bm_r, r_tks in rw_by_bar.items():
                    r_tks.sort()
                    min_rw_sp = 3 if selected_meter <= 17 else 2
                    last_rw = -999
                    for tk_r in r_tks:
                        if tk_r - last_rw >= min_rw_sp:
                            last_rw = tk_r
                        else:
                            thin_rw.add(tk_r)
                if thin_rw:
                    selected_ticks = [t for t in selected_ticks if t not in thin_rw]

        # ----- TIỀN XỬ LÝ IMAGINATION WALKING HOLD-RUN + SPAM 1/16 (KHÔNG LẶP CẢ BÀI!) -----
        # Lấy cảm hứng trực tiếp từ Imagination S15 (SHK):
        #   1) Chọn DUY NHẤT 1 vùng điểm nhấn tập trung (~8 khuôn, ưu tiên đoạn chuyển tiếp ngay sau Breakdown chính như 1:30-1:42 SUPERNOVA,
        #      hoặc 1 đoạn RAMP giữa bài nếu bài không có Breakdown) -> tránh lặp đi lặp lại nhàm chán xuyên suốt bài!
        #   2) Bên trong vùng này, GIỮ NGUYÊN nhịp DDC thực của bài hát:
        #      - Khoảng cách tới nốt nhạc kế tiếp >= 2 ticks (0.5–3.5 beat): nối thành DẢI CÂY HOLD NỐI TIẾP (WALK_HOLD) —
        #        nhả đuôi '3' ĐÚNG NGAY LÚC chân đối diện dậm cây Hold '2' hoặc Tap '1' tiếp theo (mỗi lúc chỉ 1 chân giữ Hold!).
        #      - Khoảng cách == 1 tick (1/16): giữ nguyên làm SPAM 1/16 cực cháy xen giữa các cây Hold dài!
        #   3) Kiểu 3 cây Hold chồng (OVERLAP_HW) chỉ điểm xuyết HIẾM HOI tối đa 1–2 lần trong cả bài ở S20+!
        imagination_walk_bars: Set[int] = set(rest_walk_bars)
        hold_walk_meta: Dict[int, Tuple[int, int, int, Tuple[int, int, int]]] = {}
        phoenix_motif_meta: Dict[int, Tuple[int, int, str, str, str]] = {}
        triple_slam_map: Dict[int, str] = {}
        # Keep S8-S10 beginner charts clean and readable (start Imagination walk-hold chains at S11+/S12+)
        is_sub17 = (11 <= selected_meter <= 16)
        min_img_meter = 11 if (has_ln or is_sub17) else 14
        if timing_map is not None and selected_ticks and selected_meter >= min_img_meter and not strict_no_crossover:
            total_m_ann = len(measure_roles)
            rest_bars_set = set()
            for bm in range(total_m_ann):
                rb = measure_roles[bm]
                rm = measure_rms[bm] if (measure_rms is not None and bm < len(measure_rms)) else 0.5
                is_sl = bool(slow_mask and bm < len(slow_mask) and slow_mask[bm])
                if rb == "BREAKDOWN" or is_sl or (rb == "REST" and rm >= 0.035) or (rb == "COOLDOWN" and selected_meter >= 18):
                    rest_bars_set.add(bm)

            # Dưới S17 (S9–S16): Bổ sung dải Hold-Long Stream nối chân mượt trên các câu RAMP/WARMUP giữa bài
            # (giống hệt nhau giữa mọi skill trước Drop -> vẫn giữ chuẩn 100% nguyên tắc mở bài đồng đều!)
            if is_sub17:
                for bm in range(8, max(9, total_m_ann - 2)):
                    if bm in rest_bars_set:
                        continue
                    rb = measure_roles[bm]
                    if rb in ("RAMP", "WARMUP", "COOLDOWN") and ((bm // 4) % 3 == 1) and ((bm % 4) != 3):
                        imagination_walk_bars.add(bm)

            # Nguyên tắc vàng: Mở bài / Verse đi chân trung tính đồng nhất; chỉ đoạn DROP (CLIMAX / PRE_DROP) mới bung skill đã chọn!
            if has_ln:
                # LONGNOTE (đơn lẻ hoặc kết hợp skill khác): Bung dải Hold-Run nối chân kiểu Imagination/MilK NGAY TRONG ĐOẠN DROP!
                drop_bars = [
                    bm for bm in range(4, max(5, total_m_ann - 2))
                    if bm not in rest_bars_set and measure_roles[bm] in ("CLIMAX", "PRE_DROP")
                ]
                if not drop_bars:
                    drop_bars = [
                        bm for bm in range(int(0.45 * total_m_ann), max(5, int(0.85 * total_m_ann)))
                        if bm not in rest_bars_set and measure_roles[bm] == "RAMP"
                    ]
                n_sel = max(1, len(active_skills))
                ln_slot = list(sf_combo["skills"]).index(SkillFocus.LONGNOTE) if SkillFocus.LONGNOTE in sf_combo["skills"] else 0
                ln_drop_walk_bars: Set[int] = set()
                for bm in drop_bars:
                    if bm in ln_drop_tap_hold_bars:
                        continue  # Khuôn Tap-Under-Hold chuẩn MilK/PUPA giữ nguyên!
                    p_drop = bm // 4
                    p_ord = drop_phrase_ord.get(p_drop, p_drop)
                    if n_sel == 1:
                        if (bm % 4) in (0, 2):
                            imagination_walk_bars.add(bm)
                            ln_drop_walk_bars.add(bm)
                    elif len(drop_phrases_ordered) <= 1:
                        if (bm % 4) == 3:
                            imagination_walk_bars.add(bm)
                            ln_drop_walk_bars.add(bm)
                    else:
                        # Câu đúng lượt LONGNOTE: trên S20+ khi ghép nhiều skill chỉ dùng bm%4==2 làm Hold-Walk (và bm%4==1 Tap-Under-Hold)
                        # để KHÔNG làm tụt NPS S21–S23 xuống S19!
                        if (p_ord % n_sel) == ln_slot:
                            if (bm % 4) == 2 or (selected_meter < 20 and (bm % 4) == 0):
                                imagination_walk_bars.add(bm)
                                ln_drop_walk_bars.add(bm)
                        elif selected_meter < 20 and (bm % 4) == 2 and measure_roles[bm] == "CLIMAX":
                            imagination_walk_bars.add(bm)
                            ln_drop_walk_bars.add(bm)

                # CỰC QUAN TRỌNG: Trong khuôn Drop dày 16/16 (như S20–S23 sau Pass 2.5), các tick cách nhau 1 tick (1/16)
                # sẽ làm điều kiện Hold-Walk (2 <= next_gap <= 14) bị tịt!
                # Do đó riêng các khuôn `ln_drop_walk_bars` sẽ gom sạch về lưới Hold-Walk 1/8–1/4 sôi động (giãn >= 2 tick -> 6–8 cây Hold nối chân/khuôn!),
                # còn toàn bộ phần Mở bài/Verse & các khuôn Run & Stair giữ nguyên 100%!
                if ln_drop_walk_bars:
                    thin_drop_ln: Set[int] = set()
                    ticks_by_ln_bar: Dict[int, List[int]] = {}
                    for tk_x in selected_ticks:
                        bm_x = tk_x // 16
                        if bm_x in ln_drop_walk_bars:
                            ticks_by_ln_bar.setdefault(bm_x, []).append(tk_x)
                    for bm_x, b_tks in ticks_by_ln_bar.items():
                        b_tks.sort()
                        # Tạo nhịp Hold-Walk tốc độ cao (S18+: giãn >=2 tick ~0.5b/cây; S14-17: >=3 tick; <S14: >=4 tick)
                        min_hw_sp = 2 if selected_meter >= 18 else (3 if selected_meter >= 14 else 4)
                        last_kept_hw = -999
                        for tk_x in b_tks:
                            if tk_x - last_kept_hw >= min_hw_sp:
                                last_kept_hw = tk_x
                            else:
                                thin_drop_ln.add(tk_x)
                    if thin_drop_ln:
                        selected_ticks = [t for t in selected_ticks if t not in thin_drop_ln]
            elif is_mix:
                if is_sub17:
                    # Dưới S17 chế độ MIX: thêm các câu Hold-Long Stream ngay trong Drop xen kẽ với chạy chân!
                    for bm in range(8, max(9, total_m_ann - 2)):
                        if bm in rest_bars_set:
                            continue
                        if measure_roles[bm] == "CLIMAX" and ((bm // 4) % 2 == 1) and ((bm % 4) != 3):
                            imagination_walk_bars.add(bm)
                else:
                    # S17+ MIX mặc định: 1 vùng điểm nhấn ngắn gọn ngay sau Breakdown giữa bài (LUÔN từ Drop đầu tiên trở đi để bảo toàn 100% bất biến Mở bài/Verse!)
                    first_drop_ann = next((i_r for i_r, r_v in enumerate(measure_roles) if r_v in ("CLIMAX", "PRE_DROP")), total_m_ann)
                    min_mix_m = first_drop_ann if first_drop_ann < total_m_ann else max(8, int(round(total_m_ann * 0.48)))
                    bd_bars = sorted(bm for bm in rest_bars_set if max(min_mix_m, int(0.25 * total_m_ann)) <= bm <= int(0.78 * total_m_ann))
                    focus_start = None
                    if bd_bars:
                        last_mid_bd = bd_bars[-1]
                        for bm in range(max(min_mix_m, last_mid_bd + 1), min(total_m_ann - 2, last_mid_bd + 16)):
                            if bm not in rest_bars_set and measure_roles[bm] in ("RAMP", "CLIMAX"):
                                focus_start = bm
                                break
                    if focus_start is None:
                        cand_mid = max(min_mix_m, int(round(total_m_ann * 0.48)))
                        for bm in range(cand_mid, min(total_m_ann - 2, cand_mid + 14)):
                            if bm not in rest_bars_set and measure_roles[bm] in ("RAMP", "CLIMAX"):
                                focus_start = bm
                                break

                    if focus_start is not None:
                        max_mix_img_bars = 4 if selected_meter >= 21 else 9
                        picked_cnt = 0
                        for bm in range(focus_start, min(total_m_ann - 2, focus_start + 12)):
                            if bm in rest_bars_set or measure_roles[bm] not in ("RAMP", "CLIMAX"):
                                continue
                            drv_b = measure_drives[bm] if (measure_drives is not None and bm < len(measure_drives)) else 0.70
                            if drv_b < 0.45:
                                continue
                            if (bm - focus_start) % 4 != 3:
                                imagination_walk_bars.add(bm)
                                picked_cnt += 1
                            if picked_cnt >= max_mix_img_bars:
                                break

            # Cameo HIẾM HOI (tối đa 1–2 lần ở S20+): chỉ trong Drop khi chọn MIX hoặc LONGNOTE
            if selected_meter >= 20 and (is_mix or has_ln):
                cameo_bars: List[int] = []
                for bm in range(max(12, int(0.28 * total_m_ann)), total_m_ann - 4):
                    if bm in rest_bars_set or bm in imagination_walk_bars:
                        continue
                    if measure_roles[bm] == "CLIMAX" and (bm % 8 == 6):
                        cameo_bars.append(bm)
                        if len(cameo_bars) >= (3 if has_ln else 2):
                            break
                if cameo_bars:
                    hw_seqs = [(0, 2, 3), (4, 2, 1)]
                    tick_set = set(selected_ticks)
                    for c_idx, bm in enumerate(cameo_bars):
                        w0 = bm * 16 + 8
                        if max_end_tick is not None and w0 + 6 >= max_end_tick:
                            continue
                        if any((w0 + off) in chain_heads or (w0 + off) in chain_walks for off in range(8)):
                            continue
                        for off in range(8):
                            tick_set.discard(w0 + off)
                        seq = hw_seqs[c_idx % len(hw_seqs)]
                        gid = c_idx + 1
                        for stk, etk, sidx in ((w0, w0 + 4, 0), (w0 + 2, w0 + 6, 1), (w0 + 4, w0 + 6, 2)):
                            tick_set.add(stk)
                            hold_walk_meta[stk] = (etk, sidx, gid, seq)
                    selected_ticks = sorted(tick_set)

            # ----- HỆ MOTIF PHOENIX BOSS S18–S23 (DNA CHÍNH HÃNG GGWANG & PHÂN TẦNG 4 DẢI BPM CỤC BỘ) -----
            # Chỉ kích hoạt 100% TRONG DROP (CLIMAX) -> Mở bài/Verse giữ nguyên bất biến tuyệt đối!
            def _ann_bpm_at(bm_idx: int) -> float:
                if timing_map is None:
                    return 160.0
                try:
                    return float(timing_map.get_bpm_at_beat(bm_idx * 4.0))
                except Exception:
                    return 160.0

            est_bpm_bd = _ann_bpm_at(max(0, total_m_ann // 2))
            ann_band = BPMBandPolicy.classify_band(est_bpm_bd)

            triple_slam_map: Dict[int, str] = {}
            if selected_meter >= 16 and timing_map is not None and selected_ticks:
                busy_bars: Set[int] = (
                    set(rest_bars_set)
                    | set(imagination_walk_bars)
                    | set(ln_drop_tap_hold_bars)
                    | set(pre_drop_hold_measures)
                    | {tk_c // 16 for tk_c in hold_walk_meta}
                )
                climax_pool = [
                    bm for bm in range(max(8, int(0.16 * total_m_ann)), total_m_ann - 2)
                    if bm not in busy_bars and measure_roles[bm] == "CLIMAX"
                ]

                scheduled_phoenix: List[Tuple[int, str, str, str]] = []  # (bm, tpl_key, pat_tag, mov_fam)

                # Acoustic contrast-driven 3-panel drop slam chains (S16+, peak-to-valley bass+onset separation)
                if ddc_tick_grid is not None and len(ddc_tick_grid) >= total_m_ann * 16 and measure_rms:
                    act_rms_t = [float(measure_rms[k]) for k in range(total_m_ann) if float(measure_rms[k]) >= 0.12]
                    if act_rms_t:
                        p50_rms = float(np.percentile(act_rms_t, 50))
                        max_rms_t = max(act_rms_t)
                        rms_gate_t = max(0.30, min(p50_rms, 0.65 * max_rms_t))
                        min_tk_sl = max(8, int(0.07 * total_m_ann)) * 16
                        max_tk_sl = min(
                            (total_m_ann - 2) * 16,
                            (max_end_tick - 6) if max_end_tick is not None else (total_m_ann - 2) * 16,
                        )
                        heavy_peaks: List[Tuple[int, float, float, float]] = []  # (tk, punch, local_rms, time_sec)
                        for tk_p in range(min_tk_sl, max(min_tk_sl, max_tk_sl), 2):
                            bm_p = tk_p // 16
                            if bm_p >= total_m_ann or measure_roles[bm_p] == "REST":
                                continue
                            b_v = float(ddc_tick_grid[tk_p, 1])
                            o_v = float(ddc_tick_grid[tk_p, 0])
                            h_v = float(ddc_tick_grid[tk_p, 2])
                            st_slam_p = float(stem_grid[tk_p, 1]) if (stem_grid is not None and tk_p < len(stem_grid)) else 0.0
                            st_drum_p = float(stem_grid[tk_p, 0]) if (stem_grid is not None and tk_p < len(stem_grid)) else 0.0
                            if st_slam_p > 0.0:
                                b_v = max(b_v, st_slam_p)
                                o_v = max(o_v, 0.85 * st_drum_p)
                            v3_tri_p = float(v3_event_probs[tk_p, 5]) if (v3_event_probs is not None and tk_p < len(v3_event_probs)) else 0.0
                            v3_imp_p = float(v3_impact_probs[tk_p]) if (v3_impact_probs is not None and tk_p < len(v3_impact_probs)) else 0.0
                            punch_p = 0.55 * b_v + 0.35 * o_v + 0.10 * h_v
                            if v3_tri_p > 0.0 or v3_imp_p > 0.0:
                                punch_p = max(punch_p, 0.50 * punch_p + 0.65 * v3_tri_p + 0.20 * v3_imp_p)
                            loc_rms = max(
                                float(measure_rms[bm_p]),
                                float(measure_rms[bm_p + 1]) if bm_p + 1 < total_m_ann else 0.0,
                            )
                            if loc_rms < rms_gate_t and not (b_v >= 0.80 and o_v >= 0.72) and v3_tri_p < 0.28 and st_slam_p < 0.72:
                                continue
                            is_strong_hit = (
                                (b_v >= 0.48 and o_v >= 0.56 and punch_p >= 0.58)
                                or (b_v >= 0.72 and o_v >= 0.30 and punch_p >= 0.58)
                                or (v3_tri_p >= 0.24 and (b_v >= 0.32 or o_v >= 0.36 or v3_imp_p >= 0.60))
                                or (st_slam_p >= 0.68 and st_drum_p >= 0.48)
                            )
                            if not is_strong_hit:
                                continue
                            p_prev = (
                                0.55 * float(ddc_tick_grid[tk_p - 2, 1]) + 0.35 * float(ddc_tick_grid[tk_p - 2, 0]) + 0.10 * float(ddc_tick_grid[tk_p - 2, 2])
                                if tk_p >= 2 else 0.0
                            )
                            p_next = (
                                0.55 * float(ddc_tick_grid[tk_p + 2, 1]) + 0.35 * float(ddc_tick_grid[tk_p + 2, 0]) + 0.10 * float(ddc_tick_grid[tk_p + 2, 2])
                                if tk_p + 2 < len(ddc_tick_grid) else 0.0
                            )
                            if punch_p >= p_prev - 0.02 and punch_p >= p_next - 0.02:
                                t_sec_p = float(timing_map.beat_to_time(tk_p * 0.25))
                                heavy_peaks.append((tk_p, punch_p, loc_rms, t_sec_p))

                        # Group regular 3-8 hit impact chains using BPM-invariant time spacing and strict peak-to-valley contrast
                        slam_chains: List[Tuple[float, float, List[int]]] = []  # (score, contrast, ticks)
                        n_hp = len(heavy_peaks)
                        for i_hp in range(n_hp):
                            tk0_c, p0_c, r0_c, t0_c = heavy_peaks[i_hp]
                            chain_tks = [tk0_c]
                            chain_p = [p0_c]
                            chain_r = [r0_c]
                            chain_t = [t0_c]
                            target_gap = None
                            cur_j = i_hp + 1
                            while cur_j < n_hp and len(chain_tks) < 8:
                                tk_nxt, p_nxt, r_nxt, t_nxt = heavy_peaks[cur_j]
                                g_cur = tk_nxt - chain_tks[-1]
                                dt_cur = t_nxt - chain_t[-1]
                                if g_cur < 2 or dt_cur < 0.20:
                                    cur_j += 1
                                    continue
                                if g_cur > 16 or dt_cur > 1.38:
                                    break
                                if target_gap is None:
                                    target_gap = g_cur
                                    chain_tks.append(tk_nxt)
                                    chain_p.append(p_nxt)
                                    chain_r.append(r_nxt)
                                    chain_t.append(t_nxt)
                                else:
                                    gap_tol = 1 if target_gap <= 6 else (2 if target_gap <= 10 else max(2, int(round(0.20 * target_gap))))
                                    if abs(g_cur - target_gap) <= gap_tol:
                                        chain_tks.append(tk_nxt)
                                        chain_p.append(p_nxt)
                                        chain_r.append(r_nxt)
                                        chain_t.append(t_nxt)
                                cur_j += 1

                            if len(chain_tks) >= 3:
                                gaps_c = [chain_tks[k + 1] - chain_tks[k] for k in range(len(chain_tks) - 1)]
                                max_tol_c = 1 if min(gaps_c) <= 6 else (2 if min(gaps_c) <= 10 else max(2, int(round(0.20 * min(gaps_c)))))
                                if max(gaps_c) - min(gaps_c) > max_tol_c:
                                    continue
                                mean_p = float(np.mean(chain_p))
                                mean_r = float(np.mean(chain_r)) / max(1e-5, max_rms_t)
                                reg_bonus = 0.16 if (max(gaps_c) == min(gaps_c)) else 0.04
                                bm_s0 = chain_tks[0] // 16
                                prev_quiet = (bm_s0 >= 1 and float(measure_rms[bm_s0 - 1]) < 0.45 * max_rms_t) or (
                                    bm_s0 >= 2 and float(measure_rms[bm_s0 - 2]) < 0.45 * max_rms_t
                                )
                                is_drop_edge = (
                                    (bm_s0 < total_m_ann and measure_roles[bm_s0] == "CLIMAX" and bm_s0 > 0 and measure_roles[bm_s0 - 1] != "CLIMAX")
                                    or prev_quiet
                                )
                                # Measure BOTH bass and onset peak-to-valley separation to isolate true booms from flat kick walls
                                valley_b, valley_o = [], []
                                for k_g in range(len(chain_tks) - 1):
                                    lo_v = chain_tks[k_g] + 1
                                    hi_v = chain_tks[k_g + 1]
                                    if hi_v > lo_v and hi_v <= len(ddc_tick_grid):
                                        valley_b.append(float(np.min(ddc_tick_grid[lo_v:hi_v, 1])))
                                        valley_o.append(float(np.min(ddc_tick_grid[lo_v:hi_v, 0])))
                                mean_peak_b = float(np.mean([float(ddc_tick_grid[t_k, 1]) for t_k in chain_tks]))
                                mean_peak_o = float(np.mean([float(ddc_tick_grid[t_k, 0]) for t_k in chain_tks]))
                                mean_val_b = float(np.mean(valley_b)) if valley_b else mean_peak_b
                                mean_val_o = float(np.mean(valley_o)) if valley_o else mean_peak_o
                                b_contrast = max(0.0, min(1.0, (mean_peak_b - mean_val_b) / max(0.25, mean_peak_b)))
                                o_contrast = max(0.0, min(1.0, (mean_peak_o - mean_val_o) / max(0.25, mean_peak_o)))
                                true_contrast = 0.55 * b_contrast + 0.45 * o_contrast
                                mean_v3_tri = (
                                    float(np.mean([float(v3_event_probs[t_k, 5]) for t_k in chain_tks if t_k < len(v3_event_probs)]))
                                    if v3_event_probs is not None else 0.0
                                )
                                mean_v3_imp = (
                                    float(np.mean([float(v3_impact_probs[t_k]) for t_k in chain_tks if t_k < len(v3_impact_probs)]))
                                    if v3_impact_probs is not None else 0.0
                                )
                                mean_st_slam = (
                                    float(np.mean([float(stem_grid[t_k, 1]) for t_k in chain_tks if t_k < len(stem_grid)]))
                                    if stem_grid is not None else 0.0
                                )
                                # Phrase-level resonance allows regular 3+ hit chains supported by AI or isolated bass stems
                                phrase_res_ok = (mean_v3_tri >= 0.22) or (mean_st_slam >= 0.62) or (mean_v3_imp >= 0.68 and mean_v3_tri >= 0.14)
                                if true_contrast < (0.30 if is_drop_edge else 0.40) and not phrase_res_ok:
                                    continue
                                len_bonus = 0.04 * min(4, len(chain_tks) - 2)
                                sync_bonus = 0.08 if gaps_c[0] in (4, 6, 8) else 0.0
                                sc_ch = (
                                    0.58 * true_contrast
                                    + 0.24 * mean_p
                                    + 0.08 * mean_r
                                    + 0.52 * mean_v3_tri
                                    + 0.18 * mean_v3_imp
                                    + 0.25 * mean_st_slam
                                    + reg_bonus
                                    + sync_bonus
                                    + len_bonus
                                    + (0.10 if is_drop_edge else 0.0)
                                )
                                slam_chains.append((sc_ch, true_contrast, chain_tks))

                        # Pick globally highest-contrast boom chains within a validator-safe total triple budget
                        max_chains = 4 if total_m_ann < 110 else 5
                        max_acoustic_slams = max(12, min(24, int(orig_n_ticks * 0.025)))
                        acoustic_slams_used = 0
                        slam_chains.sort(key=lambda x: x[0], reverse=True)
                        picked_chains: List[Tuple[float, List[int]]] = []
                        for sc_ch, ct_ch, ch_tks in slam_chains:
                            if len(picked_chains) >= max_chains or (max_acoustic_slams - acoustic_slams_used) < 3:
                                break
                            trimmed_tks = ch_tks[:min(6, max_acoustic_slams - acoustic_slams_used)]
                            if len(trimmed_tks) < 3:
                                continue
                            conflict = False
                            for ex_ct, ex_tks in picked_chains:
                                if not (trimmed_tks[-1] + 4 < ex_tks[0] or trimmed_tks[0] > ex_tks[-1] + 4):
                                    conflict = True
                                    break
                                min_gap_req = 32 if (ct_ch >= 0.58 and ex_ct >= 0.58) else 96
                                if min(abs(trimmed_tks[0] - ex_tks[-1]), abs(ex_tks[0] - trimmed_tks[-1])) < min_gap_req:
                                    conflict = True
                                    break
                            if conflict:
                                continue
                            if any(tk_x in hold_walk_meta for tk_x in range(trimmed_tks[0] - 2, trimmed_tks[-1] + 3)):
                                continue
                            picked_chains.append((ct_ch, trimmed_tks))
                            acoustic_slams_used += len(trimmed_tks)

                        picked_chains.sort(key=lambda c: c[1][0])
                        if picked_chains:
                            tick_set_sl = set(selected_ticks)
                            for c_idx, (_, ch_tks) in enumerate(picked_chains):
                                seq_rows = (
                                    ("10101", "01101", "10110", "01110")
                                    if (c_idx % 2 == 0)
                                    else ("11100", "00111", "10101", "01101")
                                )
                                s_clr = ch_tks[0]
                                e_clr = ch_tks[-1] + 2
                                for bm_clr in range(s_clr // 16, (e_clr // 16) + 1):
                                    imagination_walk_bars.discard(bm_clr)
                                    busy_bars.add(bm_clr)
                                for tk_d in list(chain_heads.keys()):
                                    if not (chain_heads[tk_d] < s_clr - 1 or tk_d > e_clr):
                                        del chain_heads[tk_d]
                                for tk_d in list(chain_walks):
                                    if s_clr - 1 <= tk_d <= e_clr:
                                        chain_walks.discard(tk_d)
                                for tk_d in range(s_clr, e_clr):
                                    tick_set_sl.discard(tk_d)
                                for k_s, tk_s in enumerate(ch_tks):
                                    tick_set_sl.add(tk_s)
                                    triple_slam_map[tk_s] = seq_rows[k_s % len(seq_rows)]
                            selected_ticks = sorted(tick_set_sl)
                            climax_pool = [bm for bm in climax_pool if bm not in busy_bars]

                allow_s18_boss_motifs = (selected_meter >= 18 and not (has_ln and len(active_skills) == 1))

                # On sudden high-energy drop explosions right after a breakdown (S20+), inject a crisp Drill/Bracket burst
                if allow_s18_boss_motifs and selected_meter >= 20 and sudden_drop_bars:
                    for sd_bm in sorted(sudden_drop_bars):
                        if sd_bm in busy_bars or sd_bm >= total_m_ann - 2:
                            continue
                        w0_sd = sd_bm * 16
                        if max_end_tick is not None and (w0_sd + 16) >= max_end_tick:
                            continue
                        if any((w0_sd + off) in chain_heads or (w0_sd + off) in chain_walks or (w0_sd + off) in hold_walk_meta for off in range(-2, 18)):
                            continue
                        sd_band = BPMBandPolicy.classify_band(_ann_bpm_at(sd_bm))
                        if sd_band == BPMBandPolicy.HYPER_SPEED:
                            tpl_sd = "CROSS_DRILL_8" if (has_drill or (sd_bm % 2 == 1)) else "BRK_STREAM_8"
                            tag_sd = "DDC_BracketDrill" if tpl_sd == "CROSS_DRILL_8" else "DDC_BracketStream"
                        else:
                            tpl_sd = "ROLL_DRILL_A_16" if has_drill else "BRK_STREAM_DOWNBEAT"
                            tag_sd = "DDC_BracketDrill" if has_drill else "DDC_BracketStream"
                        scheduled_phoenix.append((sd_bm, tpl_sd, tag_sd, "BRACKET_ACCENT"))
                        busy_bars.add(sd_bm)
                    climax_pool = [bm for bm in climax_pool if bm not in busy_bars]

                def _pick_climax_bars(
                    max_cnt: int,
                    min_gap_bars: int,
                    allowed_mods: Tuple[int, ...],
                    min_progress_ratio: float = 0.0,
                ) -> List[int]:
                    out_b: List[int] = []
                    for bm_c in climax_pool:
                        if bm_c in busy_bars:
                            continue
                        if bm_c < int(total_m_ann * min_progress_ratio):
                            continue
                        if allowed_mods and (bm_c % 4) not in allowed_mods:
                            continue
                        if out_b and (bm_c - out_b[-1]) < min_gap_bars:
                            continue
                        w0_c = bm_c * 16
                        if max_end_tick is not None and (w0_c + 16) >= max_end_tick:
                            continue
                        if any((w0_c + off) in chain_heads or (w0_c + off) in chain_walks or (w0_c + off) in hold_walk_meta for off in range(-2, 18)):
                            continue
                        out_b.append(bm_c)
                        busy_bars.add(bm_c)
                        if len(out_b) >= max_cnt:
                            break
                    return out_b

                has_any_low_drop = any(BPMBandPolicy.classify_band(_ann_bpm_at(bm_x)) == BPMBandPolicy.LOW_TECH for bm_x in climax_pool)

                # 0) Gargoyle 3-Panel Side-Triangle Run trên các đoạn nhạc lặp lại 2 lần liên tiếp (M -> M+1):
                #    Khuôn lặp 1 đi 3 nút bên Trái {0=↙, 1=↖, 2=⏹} -> Khuôn lặp 2 chuyển thẳng sang 3 nút bên Phải {2=⏹, 3=↗, 4=↘}!
                #    Chỉ kích hoạt ở S18+ (cần kỹ thuật xoay nửa thảm không bật strict_no_crossover), 100% trong Drop (bảo toàn bất biến Mở bài/Verse)!
                if (
                    allow_s18_boss_motifs
                    and selected_meter >= 18
                    and not strict_no_crossover
                    and (is_mix or has_run or has_drill)
                ):
                    rep_pairs_cand: List[Tuple[int, float]] = list(repeat_pair_measures or [])
                    # Fallback tự động từ lưới DDC (khi CLI/unit test không truyền sẵn repeat_pair_measures)
                    if not rep_pairs_cand and ddc_tick_grid is not None and len(ddc_tick_grid) >= total_m_ann * 16:
                        tmp_rep: List[Tuple[float, int]] = []
                        for bm_r in climax_pool:
                            if bm_r + 1 >= total_m_ann - 2 or measure_roles[bm_r + 1] != "CLIMAX":
                                continue
                            v1 = ddc_tick_grid[bm_r * 16:(bm_r + 1) * 16, :3].reshape(-1).astype(np.float64)
                            v2 = ddc_tick_grid[(bm_r + 1) * 16:(bm_r + 2) * 16, :3].reshape(-1).astype(np.float64)
                            if float(np.std(v1)) < 0.04 or float(np.std(v2)) < 0.04:
                                continue
                            a0, b0 = v1 - float(np.mean(v1)), v2 - float(np.mean(v2))
                            na, nb = float(np.linalg.norm(a0)), float(np.linalg.norm(b0))
                            pr_fb = float(np.dot(a0, b0) / (na * nb)) if (na > 1e-8 and nb > 1e-8) else 0.0
                            if pr_fb >= 0.58:
                                tmp_rep.append((pr_fb + (0.03 if bm_r % 2 == 0 else 0.0), bm_r))
                        tmp_rep.sort(reverse=True)
                        for sc_fb, bm_fb in tmp_rep:
                            if all(abs(bm_fb - ex_m) >= 8 for ex_m, _ in rep_pairs_cand):
                                rep_pairs_cand.append((bm_fb, sc_fb))
                            if len(rep_pairs_cand) >= 6:
                                break

                    max_s3 = 3 if (selected_meter >= 20 or has_run) else 2
                    picked_s3: List[int] = []
                    for bm_r, _sc_r in rep_pairs_cand:
                        if len(picked_s3) >= max_s3:
                            break
                        if bm_r < max(8, int(0.16 * total_m_ann)) or (bm_r + 1) >= total_m_ann - 2:
                            continue
                        if measure_roles[bm_r] != "CLIMAX" or measure_roles[bm_r + 1] != "CLIMAX":
                            continue
                        if bm_r in busy_bars or (bm_r + 1) in busy_bars:
                            continue
                        if any(abs(bm_r - ex_b) < 8 for ex_b in picked_s3):
                            continue
                        w0_r = bm_r * 16
                        if max_end_tick is not None and (w0_r + 32) >= max_end_tick:
                            continue
                        if any(
                            (w0_r + off) in chain_heads or (w0_r + off) in chain_walks or (w0_r + off) in hold_walk_meta
                            for off in range(-2, 34)
                        ):
                            continue
                        loc_bpm_r = max(_ann_bpm_at(bm_r), _ann_bpm_at(bm_r + 1))
                        use_s3_16 = (loc_bpm_r < 209.0) and (selected_meter >= 20 or loc_bpm_r <= 192.0)
                        tpl_s3 = "SIDE3_TRI_16" if use_s3_16 else "SIDE3_TRI_8"
                        scheduled_phoenix.append((bm_r, tpl_s3, "DDC_Side3Triangle", "SIDE3_TRIANGLE"))
                        busy_bars.add(bm_r)
                        busy_bars.add(bm_r + 1)
                        picked_s3.append(bm_r)

                # A) 3-Panel Bracket Drill (chọn tốc độ 1/16 hay 1/8 theo BPM CỤC BỘ của chính khuôn Drop đó!)
                # Khi ghép BRACKET với skill khác (vd BRACKET+TWIST, RUN+BRACKET), chỉ đặt Phoenix Bracket motif
                # ở các câu Drop thuộc lượt BRACKET để KHÔNG lấn át luồng Twist / Run / Longnote!
                n_sel_all = max(1, len(active_skills))
                ordered_sk_ann = list(sf_combo["skills"])
                brk_slot_ann = ordered_sk_ann.index(SkillFocus.BRACKET_JUMP) if SkillFocus.BRACKET_JUMP in ordered_sk_ann else -1

                def _is_brk_phrase_bar(bm_chk: int) -> bool:
                    if not has_brk or n_sel_all <= 1:
                        return True
                    p_o = drop_phrase_ord.get(bm_chk // 4, bm_chk // 4)
                    return (p_o % n_sel_all) == brk_slot_ann

                want_bd = allow_s18_boss_motifs and (
                    selected_meter >= 22
                    or (selected_meter == 21 and (is_mix or has_brk or has_drill))
                    or (selected_meter == 20 and (has_any_low_drop and (is_mix or has_brk or has_drill)))
                    or (selected_meter in (19, 20) and has_brk and has_drill)
                )
                if want_bd:
                    if selected_meter >= 23:
                        n_bd = 4 if (has_brk or has_drill) else (3 if is_mix else 2)
                    elif selected_meter == 22:
                        n_bd = 4 if (has_brk or has_drill) else (2 if is_mix else 2)
                    else:
                        n_bd = 3 if (selected_meter == 21 and (has_brk or has_drill)) else 2
                    bd_bars = [
                        bm_x for bm_x in _pick_climax_bars(
                            n_bd, min_gap_bars=5, allowed_mods=(1, 2, 3),
                            min_progress_ratio=(0.40 if selected_meter <= 20 else 0.0),
                        )
                        if (not has_twist) or _is_brk_phrase_bar(bm_x)
                    ]
                    drill_16_cycle = ("ROLL_DRILL_A_16", "ROLL_DRILL_B_16", "CROSS_DRILL_16")
                    for idx_b, bm_b in enumerate(bd_bars):
                        loc_bpm_b = _ann_bpm_at(bm_b)
                        loc_band_b = BPMBandPolicy.classify_band(loc_bpm_b)
                        is_fin = (bm_b >= int(total_m_ann * 0.55))
                        use_16 = (
                            (selected_meter >= 22 and loc_bpm_b < 209.0)
                            or (selected_meter >= 23 and is_fin and loc_bpm_b <= 220.0 and idx_b == len(bd_bars) - 1)
                            or (selected_meter == 21 and loc_bpm_b <= 188.0 and (is_mix or has_brk or has_drill))
                            or (selected_meter == 20 and loc_band_b == BPMBandPolicy.LOW_TECH)
                        )
                        tpl_k = (
                            ("CROSS_DRILL_16" if loc_band_b == BPMBandPolicy.HYPER_SPEED else drill_16_cycle[idx_b % len(drill_16_cycle)])
                            if use_16 else "CROSS_DRILL_8"
                        )
                        scheduled_phoenix.append((bm_b, tpl_k, "DDC_BracketDrill", "BRACKET_DRILL"))

                # B) Bracket-Led Stream (tự chọn 1/16 hoặc 1/8 theo BPM CỤC BỘ từng khuôn!)
                want_bs = allow_s18_boss_motifs and (
                    (selected_meter >= 22 and (is_mix or has_brk or selected_meter >= 23))
                    or (selected_meter == 21 and (is_mix or has_brk))
                    or (selected_meter == 20 and (has_brk or (has_any_low_drop and is_mix)))
                )
                if want_bs:
                    if selected_meter >= 23:
                        n_bs = 6 if has_brk else (4 if is_mix else 2)
                    elif selected_meter == 22:
                        n_bs = 5 if has_brk else (2 if is_mix else 2)
                    elif selected_meter == 21:
                        n_bs = 3 if has_brk else 2
                    else:
                        n_bs = 2
                    if n_sel_all > 1 and has_brk:
                        n_bs = max(1, min(n_bs, 2))
                    bs_bars = [
                        bm_x for bm_x in _pick_climax_bars(n_bs + 2, min_gap_bars=3, allowed_mods=(0, 1, 2, 3))
                        if _is_brk_phrase_bar(bm_x)
                    ][:n_bs]
                    for idx_s, bm_s in enumerate(bs_bars):
                        loc_band_s = BPMBandPolicy.classify_band(_ann_bpm_at(bm_s))
                        if loc_band_s == BPMBandPolicy.HYPER_SPEED:
                            tpl_s = "BRK_STREAM_8"
                        else:
                            tpl_s = ("BRK_STREAM_DOWNBEAT", "BRK_STREAM_OFFBEAT")[idx_s % 2]
                        scheduled_phoenix.append((bm_s, tpl_s, "DDC_BracketStream", "BRACKET_RUN"))

                # C) Dual-Side Bracket-Under-Hold Cameo (chọn bản chuẩn hay bản FAST theo BPM CỤC BỘ từng khuôn!)
                if allow_s18_boss_motifs and (selected_meter >= 22 or (selected_meter >= 20 and has_any_low_drop)) and (is_mix or has_brk):
                    dh_cnt = 2 if (selected_meter >= 23 and (is_mix or has_brk)) else 1
                    dh_bars = [
                        bm_x for bm_x in _pick_climax_bars(dh_cnt + 1, min_gap_bars=10, allowed_mods=(2, 3), min_progress_ratio=0.30)
                        if _is_brk_phrase_bar(bm_x)
                    ][:dh_cnt]
                    for bm_h in dh_bars:
                        dh_tpl = "DUAL_HOLD_BRK_FAST" if _ann_bpm_at(bm_h) >= 202.0 else "DUAL_HOLD_BRK"
                        scheduled_phoenix.append((bm_h, dh_tpl, "DDC_DualHoldBracket", "BRACKET_ACCENT"))

                # D) Diagonal Jump-Gallop Cadence (chỉ đặt trên khuôn Drop có BPM cục bộ <= 215 BPM)
                if allow_s18_boss_motifs and selected_meter >= 18 and (is_mix or has_brk) and not ((has_run or has_twist) and not has_brk):
                    jg_cnt = 2 if (selected_meter >= 23 or (selected_meter == 22 and has_brk)) else 1
                    jg_bars = [
                        bm_x for bm_x in _pick_climax_bars(jg_cnt + 1, min_gap_bars=12, allowed_mods=(2, 3), min_progress_ratio=0.25)
                        if _is_brk_phrase_bar(bm_x)
                    ][:jg_cnt]
                    for bm_j in jg_bars:
                        if _ann_bpm_at(bm_j) <= 215.0:
                            scheduled_phoenix.append((bm_j, "JUMP_GALLOP", "DDC_JumpGallop", "DDC_JUMP"))

                # E) Boss Anchor-Hold Fast Jack (S21-S23): 1 foot holds 1-1.5s while the free foot fires rapid 1-panel jacks
                if allow_s18_boss_motifs and selected_meter >= 21 and (is_mix or has_drill or has_ln):
                    ahj_cnt = 2 if selected_meter >= 22 else 1
                    ahj_bars = _pick_climax_bars(ahj_cnt, min_gap_bars=10, allowed_mods=(0, 1, 2, 3), min_progress_ratio=0.22)
                    for idx_ahj, bm_ahj in enumerate(ahj_bars):
                        loc_bpm_ahj = _ann_bpm_at(bm_ahj)
                        if loc_bpm_ahj <= 195.0:
                            tpl_ahj = ("ANCHOR_HOLD_JACK_16", "ANCHOR_HOLD_JACK_UPPER_16")[idx_ahj % 2]
                        else:
                            tpl_ahj = "ANCHOR_HOLD_JACK_8"
                        scheduled_phoenix.append((bm_ahj, tpl_ahj, "DDC_AnchorHoldJack", "ANCHOR_HOLD_JACK"))

                if scheduled_phoenix:
                    tick_set = set(selected_ticks)
                    for g_idx, (bm_p, tpl_k, pat_tag, mov_fam) in enumerate(sorted(scheduled_phoenix, key=lambda x: x[0]), start=1):
                        l_steps, _ = _PHOENIX_BOSS_TEMPLATES[tpl_k]
                        w_base = bm_p * 16
                        min_off = min(s[0] for s in l_steps)
                        max_off = max(s[0] + max(1, s[2]) for s in l_steps)
                        span_end = max(16, max_off + 1) if max_off >= 16 else min(16, max_off + 1)
                        for off_d in range(min_off, span_end):
                            tick_set.discard(w_base + off_d)
                        # Với cụm 3-Panel Side-Triangle 2 khuôn (32 bước 1/16) ở S18-S20: mở 1 nhịp thở 1/8 đầu & cuối để
                        # tôn bật cú chuyển 3 nút Trái -> 3 nút Phải và đảm bảo 0 lỗi tràn max_stream_length!
                        if tpl_k == "SIDE3_TRI_16" and selected_meter <= 20:
                            if (w_base - 1) in tick_set and (w_base - 2) in tick_set:
                                tick_set.discard(w_base - 1)
                            if (w_base + 32) in tick_set:
                                tick_set.discard(w_base + 32)
                        for s_idx, (off_tk, _, _) in enumerate(l_steps):
                            abs_tk = w_base + off_tk
                            tick_set.add(abs_tk)
                            phoenix_motif_meta[abs_tk] = (g_idx, s_idx, tpl_k, pat_tag, mov_fam)
                    selected_ticks = sorted(tick_set)

        n = len(selected_ticks)
        if n == 0:
            return []

        lvl_key = f"S{selected_meter}"
        prof = level_profiles.get(lvl_key, {}) if isinstance(level_profiles, dict) else {}
        max_jump_density = float(prof.get("max_jump_density", 0.08))

        # Ngưỡng chuẩn trung tính cho phần mở bài / Verse (GIỐNG HỆT NHAU 100% giữa mọi skill, nhẹ hơn Drop 1–2 cấp!)
        base_allow_brackets = bool(prof.get("allow_brackets", selected_meter >= 18)) and selected_meter >= 18
        drop_allow_brackets = (selected_meter >= (16 if has_brk else 18)) and (base_allow_brackets or has_brk)
        drop_allow_in_stream_brk = drop_allow_brackets and (has_brk or is_mix)

        ann_brk_mult = float(BPMBandPolicy.get_policy(
            240.0 / max(0.25, (timing_map.beat_to_time(min(len(measure_roles), 8) * 4.0) - timing_map.beat_to_time(0.0)) / max(1, min(len(measure_roles), 8)))
            if timing_map is not None else 160.0,
            selected_meter,
        )["bracket_dens_mult"])
        ann_hold_sust_scale = float(BPMBandPolicy.get_policy(
            240.0 / max(0.25, (timing_map.beat_to_time(min(len(measure_roles), 8) * 4.0) - timing_map.beat_to_time(0.0)) / max(1, min(len(measure_roles), 8)))
            if timing_map is not None else 160.0,
            selected_meter,
        )["hold_sust_scale"])
        is_boss_mix_s23 = (selected_meter >= 23 and is_mix)
        is_boss_mix_s21_22 = (21 <= selected_meter <= 22 and is_mix)
        n_sel_sk = max(1, len(active_skills))
        ordered_sk_list = list(sf_combo["skills"])
        # Khi ghép nhiều skill (vd BRACKET + TWIST), tiết chế mật độ Bracket để không nuốt chửng skill còn lại!
        brk_combo_scale = 0.65 if (has_brk and n_sel_sk >= 2) else 1.0
        mix_dens_mult = 1.45 if is_boss_mix_s23 else (1.12 if is_boss_mix_s21_22 else 1.05)
        eff_jump_dens = min(
            0.30 if (selected_meter >= 22 and (has_brk or is_boss_mix_s23)) else (0.16 if is_boss_mix_s21_22 else (0.20 if (has_brk and n_sel_sk >= 2) else 0.25)),
            max_jump_density * (1.85 * brk_combo_scale if has_brk else mix_dens_mult) * ann_brk_mult,
        )
        max_jumps_verse = max(3, int(round(orig_n_ticks * max_jump_density * 0.72)))
        max_jumps_drop = max(3, int(round(orig_n_ticks * eff_jump_dens)))
        p_hi_verse = float(np.percentile(orig_prob_vals, 87)) if orig_prob_vals else 0.55
        drop_pct = (
            (60 if n_sel_sk >= 2 else 54) if has_brk
            else (90 if ((has_run or has_twist) and not has_brk) else (64 if is_boss_mix_s23 else (74 if is_boss_mix_s21_22 else 74)))
        )
        p_hi_drop = float(np.percentile(orig_prob_vals, drop_pct)) if orig_prob_vals else 0.50

        events: List[Dict[str, Any]] = []
        jumps_used = 0
        last_jump_tick = -999
        double_holds_used = 0
        last_dhold_tick = -999
        last_short_hold_tick = -999
        verse_min_jump_gap = 16 if selected_meter <= 13 else (12 if selected_meter <= 17 else 10)
        drop_min_jump_gap = (
            (6 if selected_meter <= 20 else 5) if (has_brk and n_sel_sk >= 2)
            else ((5 if selected_meter <= 20 else 4) if has_brk
                  else (5 if is_boss_mix_s23
                        else (7 if is_boss_mix_s21_22
                              else (16 if ((has_run or has_twist) and not has_brk)
                                    else (10 if selected_meter <= 13 else (7 if selected_meter <= 17 else 5))))))
        )
        total_m_for_arc = max(1, len(measure_roles))

        for idx, tk in enumerate(selected_ticks):
            m = tk // 16
            in_bar = tk % 16
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            prev_gap = (tk - selected_ticks[idx - 1]) if idx > 0 else 16
            next_gap = (selected_ticks[idx + 1] - tk) if idx + 1 < n else 12
            prob = tick_probs.get(tk, 0.0)

            bass_v = float(ddc_tick_grid[tk, 1]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.5
            high_v = float(ddc_tick_grid[tk, 2]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.5
            pitch_v = float(ddc_tick_grid[tk, 4]) if (ddc_tick_grid is not None and ddc_tick_grid.shape[1] >= 5 and tk < len(ddc_tick_grid)) else 0.5
            loc_rms_v = float(ddc_tick_grid[tk, 5]) if (ddc_tick_grid is not None and ddc_tick_grid.shape[1] >= 6 and tk < len(ddc_tick_grid)) else 0.5
            is_reentry_impact = (
                ddc_tick_grid is not None
                and ddc_tick_grid.shape[1] >= 6
                and 2 <= tk < len(ddc_tick_grid)
                and loc_rms_v >= 0.48
                and float(ddc_tick_grid[tk, 0]) >= 0.52
                and float(ddc_tick_grid[tk - 1, 5]) < 0.14
                and float(ddc_tick_grid[tk - 2, 5]) < 0.16
            )
            sust_v = 0.0
            if ddc_tick_grid is not None and tk < len(ddc_tick_grid):
                s_end = min(len(ddc_tick_grid), tk + max(1, min(next_gap, 12)))
                sust_v = float(np.mean(ddc_tick_grid[tk:s_end, 3]))
            brain_hold_v = (
                float(brain_grid_probs[tk, 1])
                if (brain_grid_probs is not None and tk < len(brain_grid_probs) and brain_grid_probs.shape[1] >= 2)
                else 0.0
            )
            brain_jump_v = (
                float(brain_grid_probs[tk, 2])
                if (brain_grid_probs is not None and tk < len(brain_grid_probs) and brain_grid_probs.shape[1] >= 3)
                else 0.0
            )
            v3_dhold_v = 0.0
            if v3_event_probs is not None and tk < len(v3_event_probs) and v3_event_probs.shape[1] >= 6:
                brain_hold_v = max(brain_hold_v, float(v3_event_probs[tk, 2]))
                v3_dhold_v = float(v3_event_probs[tk, 3])
                brain_jump_v = max(brain_jump_v, float(v3_event_probs[tk, 4]))
            if v3_impact_probs is not None and tk < len(v3_impact_probs):
                brain_jump_v = max(brain_jump_v, 0.70 * float(v3_impact_probs[tk]))
            if stem_grid is not None and tk < len(stem_grid):
                st_voc_e = float(stem_grid[tk, 2])
                if st_voc_e >= 0.52 and float(stem_grid[tk, 0]) < 0.38:
                    brain_hold_v = max(brain_hold_v, 0.62 * st_voc_e)

            is_drop_start = (
                in_bar == 0
                and role == "CLIMAX"
                and m > 0
                and (m - 1 < len(measure_roles) and measure_roles[m - 1] != "CLIMAX")
            )

            ev_type = "TAP"
            hold_end_tick: Optional[int] = None
            hw_info = hold_walk_meta.get(tk)
            px_info = phoenix_motif_meta.get(tk)
            triple_row = triple_slam_map.get(tk)

            is_drop_zone = role in ("CLIMAX", "PRE_DROP")
            is_final_drop = (role == "CLIMAX" and m >= int(total_m_for_arc * 0.55))
            # Ngoài Drop (Warmup/Verse): KHÔNG dùng in-stream Bracket 1/16 -> giữ gọn gàng tầm N-2..N-1,
            # để dành toàn bộ kỹ thuật Bracket tốc độ cao & dồn nhịp nổ bung trong Drop (chạm đỉnh N -> N+0.5)!
            cur_allow_brackets = (
                drop_allow_brackets if is_drop_zone
                else (False if role in ("WARMUP", "COOLDOWN", "ENDING") else base_allow_brackets)
            )
            cur_allow_in_stream_brk = drop_allow_in_stream_brk if is_drop_zone else False
            cur_max_jumps = max_jumps_drop if is_drop_zone else max_jumps_verse
            cur_p_hi = (p_hi_drop * (0.90 if is_final_drop else 1.0)) if is_drop_zone else p_hi_verse
            # Khi ghép nhiều skill trong Drop (vd BRACKET + TWIST, RUN + BRACKET, DRILL + BRACKET):
            # Xoay vòng công bằng từng câu 4 khuôn theo đúng thứ tự câu Drop thực (`drop_phrase_ord`)!
            # - Câu thuộc lượt TWIST / RUN / DRILL / LONGNOTE: tạm ngưng Bracket dày để luồng Twist/Run bung trọn vẹn!
            # - Câu thuộc lượt BRACKET: bung Bracket sắc nét 2-3 nhịp/khuôn (không spam cứng nhắc 4 Bracket mỗi khuôn!).
            cur_phrase_owner = None
            if is_drop_zone and n_sel_sk >= 2 and ordered_sk_list:
                p_ord_cur = drop_phrase_ord.get(m // 4, m // 4)
                cur_phrase_owner = ordered_sk_list[p_ord_cur % n_sel_sk]

            if cur_phrase_owner == SkillFocus.TWIST:
                cur_allow_brackets = False
                cur_allow_in_stream_brk = False
                cur_min_jgap = 32  # Giữ câu Twist sạch mượt 100%, không bị Bracket cắt ngang tư thế vắt chéo!
                cur_p_hi = 0.99
            elif cur_phrase_owner in (SkillFocus.RUN_STAIR, SkillFocus.DRILL_JACK, SkillFocus.LONGNOTE) and has_brk:
                cur_min_jgap = max(12, drop_min_jump_gap * 2)
                cur_p_hi = max(cur_p_hi, p_hi_drop * 1.15)
            elif is_final_drop and has_brk and selected_meter >= 21 and n_sel_sk == 1:
                cur_min_jgap = max(4, drop_min_jump_gap - 1)
            else:
                cur_min_jgap = drop_min_jump_gap if is_drop_zone else verse_min_jump_gap

            # 0. CAMEO 3-HOLD CHỒNG HIẾM HOI (tối đa 1-2 lần cả bài ở S20+)
            if triple_row is not None:
                ev_type = "TRIPLE_SLAM"
            elif hw_info is not None:
                ev_type = "HOLD_WALK"
                hold_end_tick = hw_info[0]
            # 00. HỆ MOTIF PHOENIX BOSS S18–S23 (Bracket Drill / Bracket-Led Stream / Dual Hold-Bracket / Jump-Gallop!)
            elif px_info is not None:
                ev_type = "PHOENIX_MOTIF"
            # 0a. DẢI CÂY HOLD ĐI CHÂN NỐI TIẾP KIỂU IMAGINATION (nhả đuôi '3' đúng lúc chân kia dậm bước kế tiếp; 1/16 giữ làm Spam!)
            elif m in imagination_walk_bars and tk not in chain_heads and tk not in chain_walks and 2 <= next_gap <= 14:
                ev_type = "IMAGINATION_HOLD"
                hold_end_tick = selected_ticks[idx + 1] if (idx + 1 < n and next_gap <= 12) else (tk + min(next_gap - 1, 10))
            # 0b. TAP-HOLD NGHỈ: 1 chân giữ Hold dài, chân còn lại dậm thưa (đoạn nghỉ chuẩn PIU)
            elif tk in chain_heads:
                ev_type = "HOLD"
                hold_end_tick = chain_heads[tk]
            elif tk in chain_walks:
                ev_type = "TAP"
            # 0c. Native phrase-end / sustain-tail Hold (replaces phantom taps once syllables end)
            elif sustain_hold_anchors and tk in sustain_hold_anchors:
                end_tk_sa = int(sustain_hold_anchors[tk])
                if idx + 1 < n:
                    end_tk_sa = min(end_tk_sa, selected_ticks[idx + 1] - 2)
                if max_end_tick is not None:
                    end_tk_sa = min(end_tk_sa, max_end_tick - 1)
                if end_tk_sa >= tk + 3:
                    # Use a crisp Double Hold on the final phrase anchor of S15+ songs when ringing out
                    if idx == n - 1 and selected_meter >= 15 and end_tk_sa >= tk + 4 and (role == "ENDING" or v3_dhold_v >= 0.25):
                        ev_type = "DOUBLE_HOLD"
                    else:
                        ev_type = "HOLD"
                    hold_end_tick = end_tk_sa

            # Accent exact drop downbeat or micro-silence re-entry impact
            elif (is_drop_start or is_reentry_impact) and selected_meter >= 11 and (prev_gap >= 2 or cur_allow_in_stream_brk) and (next_gap >= 2 or cur_allow_in_stream_brk):
                ev_type = "BRACKET" if (cur_allow_brackets and (has_brk or prev_gap == 1 or next_gap == 1)) else "JUMP"
                jumps_used += 1
                last_jump_tick = tk

            # 2a. Hold đôi 2 chân mở câu / trước Drop (02020 / 20002 kiểu I DON'T CARE, tối đa 3 lần/bài ở S15+!)
            elif (
                selected_meter >= 15
                and double_holds_used < 3
                and (tk - last_dhold_tick) >= 96
                and next_gap >= 6
                and in_bar in (0, 8)
                and (
                    m in pre_drop_hold_measures
                    or v3_dhold_v >= 0.36
                    or (role in ("BREAKDOWN", "COOLDOWN") and (sust_v >= 0.28 or brain_hold_v >= 0.45))
                )
            ):
                end_tk_dh = tk + min(next_gap - 2, 8)
                if max_end_tick is not None:
                    end_tk_dh = min(end_tk_dh, max_end_tick - 1)
                if end_tk_dh >= tk + 4:
                    ev_type = "DOUBLE_HOLD"
                    hold_end_tick = end_tk_dh
                    double_holds_used += 1
                    last_dhold_tick = tk

            # 2b. Hold ngắn nhấn chữ trong câu nhạc (0.5–0.75 beat kiểu I DON'T CARE: ăn theo tiếng ngân/AndamiroBrain p_hold!)
            elif (
                selected_meter >= 14
                and 3 <= next_gap <= 5
                and (tk - last_short_hold_tick) >= 12
                and in_bar in (0, 4, 8, 12)
                and role not in ("REST", "ENDING")
                and (sust_v >= 0.34 or brain_hold_v >= 0.48)
                and not (is_drop_zone and (has_run or has_twist or has_drill) and not has_ln)
            ):
                end_tk_sh = tk + min(next_gap - 1, 3)
                if max_end_tick is not None:
                    end_tk_sh = min(end_tk_sh, max_end_tick - 1)
                if end_tk_sh >= tk + 2:
                    ev_type = "HOLD"
                    hold_end_tick = end_tk_sh
                    last_short_hold_tick = tk

            # 2c. Long Hold ngân tự nhiên:
            #    - Ngoài Drop (Intro/Verse/Breakdown): giữ hành vi trung tính đồng đều nhau giữa mọi skill!
            #    - Trong Drop khi bật LONGNOTE: mở rộng Hold ngân mạnh (>= 4 ticks, sust >= 0.15)!
            #    - Lưu ý: ở S9–S16 các đoạn Hold-Long Stream đã được bật đẹp qua `imagination_walk_bars` (~30-40% bài),
            #      nên giữ ngưỡng >= 6 ticks ở đây để không biến toàn bộ nốt 1/4 còn lại thành 90% Hold!
            elif (
                (
                    next_gap >= (4 if (is_drop_zone and has_ln) else 6)
                    and (
                        sust_v >= ((0.15 if (is_drop_zone and has_ln) else 0.22) * ann_hold_sust_scale)
                        or brain_hold_v >= 0.45
                        or role in ("BREAKDOWN", "REST", "WARMUP", "COOLDOWN", "ENDING")
                        or m in pre_drop_hold_measures
                    )
                )
                or (
                    not is_drop_zone
                    and next_gap >= 4
                    and in_bar in (0, 8)
                    and (sust_v >= 0.25 or brain_hold_v >= 0.48)
                    and (m % 4 == 3)
                )
            ):
                release_pad = 4 if (next_gap >= 10 and m in pre_drop_hold_measures) else (1 if (is_drop_zone and has_ln and next_gap <= 5) else 2)
                end_tk = tk + min(next_gap - release_pad, 14)
                if max_end_tick is not None:
                    end_tk = min(end_tk, max_end_tick - 1)
                if end_tk >= tk + (3 if (is_drop_zone and has_ln) else 4):
                    ev_type = "HOLD"
                    hold_end_tick = end_tk

            # 3. Accent Jump / 1-Foot In-Stream Bracket:
            #    - Ngoài Drop: đồng đều trung tính chuẩn MIX!
            #    - Trong Drop khi bật BRACKET & JUMP: bung dày Bracket 1 chân (từ S16+) + Jump nhấn!
            elif (
                selected_meter >= 10
                and jumps_used < cur_max_jumps
                and (tk - last_jump_tick) >= cur_min_jgap
                and (in_bar % 4 == 0 or (selected_meter >= 16 and in_bar % 2 == 0))
                and (prob >= cur_p_hi or (brain_jump_v >= 0.48 and in_bar % 4 == 0 and prob >= cur_p_hi * 0.85))
                and (bass_v >= (0.32 if (is_drop_zone and has_brk) else 0.45) or high_v >= 0.52 or brain_jump_v >= 0.48)
                and role not in ("BREAKDOWN", "REST")
                and (
                    (prev_gap >= 2 and next_gap >= 2)
                    or (cur_allow_in_stream_brk and prev_gap >= 1 and next_gap >= 1 and (in_bar % 4 == 0 or (is_drop_zone and has_brk)))
                )
            ):
                must_bracket = (prev_gap < 2 or next_gap < 2)
                prefer_boss_brk = (selected_meter >= 21 and role in ("CLIMAX", "PRE_DROP") and (jumps_used % 3 != 0))
                if must_bracket or (cur_allow_brackets and ((is_drop_zone and has_brk) or prefer_boss_brk or (role in ("CLIMAX", "PRE_DROP") and jumps_used % 2 == 1))):
                    ev_type = "BRACKET"
                else:
                    ev_type = "JUMP"
                jumps_used += 1
                last_jump_tick = tk

            # Cap high-level S22-S23 breather holds to 1-2 seconds max (<= 1.85s) so holds stay brief and crisp
            if hold_end_tick is not None and selected_meter >= 22 and timing_map is not None:
                t_hold_start = timing_map.beat_to_time(tk * 0.25)
                while hold_end_tick > tk + 2 and (timing_map.beat_to_time(hold_end_tick * 0.25) - t_hold_start) > 1.85:
                    hold_end_tick -= 1

            # Kẹp an toàn tuyệt đối đuôi Hold không bao giờ tràn quá cuối bài audio
            if hold_end_tick is not None and max_end_tick is not None:
                hold_end_tick = min(hold_end_tick, max_end_tick - 1)
                if hold_end_tick <= tk + 1:
                    ev_type = "TAP"
                    hold_end_tick = None

            events.append({
                "tick": tk,
                "beat": tk * 0.25,
                "measure": m,
                "in_bar": in_bar,
                "role": role,
                "type": ev_type,
                "hold_end_tick": hold_end_tick,
                "hw_info": hw_info,
                "px_info": px_info,
                "triple_row": triple_row,
                "prob": prob,
                "bass": bass_v,
                "high": high_v,
                "sustain": sust_v,
                "pitch": pitch_v,
                "local_rms": loc_rms_v,
            })

        return events

    @staticmethod
    def _build_single_row(lane: int, char: str = "1") -> str:
        arr = ["0", "0", "0", "0", "0"]
        arr[lane] = char
        return "".join(arr)

    @staticmethod
    def _build_pair_row(lane_a: int, lane_b: int) -> str:
        arr = ["0", "0", "0", "0", "0"]
        arr[lane_a] = "1"
        arr[lane_b] = "1"
        return "".join(arr)

    @staticmethod
    def _panel_hip_yaw(
        l_lanes: Set[int],
        r_lanes: Set[int],
        fallback_yaw: float = 0.0,
    ) -> float:
        """Tính góc xoay hông (-180°..+180°) chuẩn thảm PIU (0° = nhìn thẳng)."""
        if not l_lanes or not r_lanes:
            return fallback_yaw
        # Dùng tọa độ PANEL_COORDINATES chuẩn hóa (tỉ lệ 200mm)
        from src.foot_solver import PANEL_COORDINATES
        lx = sum(PANEL_COORDINATES[ln][0] for ln in l_lanes) / len(l_lanes)
        ly = sum(PANEL_COORDINATES[ln][1] for ln in l_lanes) / len(l_lanes)
        rx = sum(PANEL_COORDINATES[ln][0] for ln in r_lanes) / len(r_lanes)
        ry = sum(PANEL_COORDINATES[ln][1] for ln in r_lanes) / len(r_lanes)
        vx, vy = rx - lx, ry - ly
        if math.hypot(vx, vy) < 0.08:
            return fallback_yaw
        return math.degrees(math.atan2(-vy, vx))

    @classmethod
    def _would_over_twist(
        cls,
        state_before: FootState,
        l_assign: List[int],
        r_assign: List[int],
        cur_time: float,
        target_meter: int,
    ) -> bool:
        """Chặn xoay hông đột ngột >= 150° trong 1/16 hoặc kẹp ngược sau khi vắt chéo."""
        if state_before.previous_event_beat < 0:
            return False
        dt_step = cur_time - state_before.previous_event_time
        if dt_step < 0.0:
            return False
        prev_l = set(state_before.left_foot.occupied_lanes) or {0}
        prev_r = set(state_before.right_foot.occupied_lanes) or {4}
        prev_yaw = cls._panel_hip_yaw(prev_l, prev_r, 0.0)
        cur_l = set(l_assign) if l_assign else prev_l
        cur_r = set(r_assign) if r_assign else prev_r
        new_yaw = cls._panel_hip_yaw(cur_l, cur_r, prev_yaw)
        yaw_delta = abs((new_yaw - prev_yaw + 180.0) % 360.0 - 180.0)
        if yaw_delta >= 145.0 and dt_step < 0.14:
            return True
        if target_meter < 18 and abs(new_yaw) >= 150.0 and dt_step < 0.24:
            return True
        return False

    @staticmethod
    def _is_ds_violation(
        prev_active: Optional[Tuple[str, Set[int], float]],
        l_assign: List[int],
        r_assign: List[int],
        cur_time: float,
        state_before: FootState,
        target_meter: int = 16,
    ) -> Tuple[bool, bool]:
        """Kiểm tra chính xác chuẩn ChartValidator (trả về (is_ds, is_jack))."""
        cur_active = None
        if l_assign and not r_assign:
            cur_active = ("L", set(l_assign), cur_time)
        elif r_assign and not l_assign:
            cur_active = ("R", set(r_assign), cur_time)

        if prev_active is not None and cur_active is not None and prev_active[0] == cur_active[0]:
            dt = cur_active[2] - prev_active[2]
            opp_foot = "R" if cur_active[0] == "L" else "L"
            tap_hold_min_dt = 0.130 if target_meter >= 18 else 0.155
            is_valid_tap_hold = (opp_foot in state_before.active_holds.values()) and (dt >= tap_hold_min_dt)
            if 0.0 <= dt < 0.305 and not is_valid_tap_hold:
                new_lanes = cur_active[1] - prev_active[1]
                if new_lanes:
                    return True, False
                return False, True
        return False, False

    def generate(
        self,
        audio_path: str,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        intro_skip_beats: float,
        last_active_measure: int,
        selected_meter: int,
        measure_roles: List[str],
        measure_drives: List[float],
        measure_rms: List[float],
        level_profiles: Dict[str, Any],
        detected_genre: Any,
        phrase_sim_map: Dict[int, int],
        pre_drop_hold_measures: Set[int],
        ddc_tick_grid: Optional[np.ndarray] = None,
        strict_no_crossover: bool = False,
        is_stamina_song: bool = False,
        skill_focus: str = "MIX",
        repeat_pair_measures: Optional[List[Tuple[int, float]]] = None,
        measure_musical_ctx: Optional[List[Dict[str, Any]]] = None,
        brain_grid_probs: Optional[np.ndarray] = None,
        audio_listen_mode: str = "FAST",
        marathon_mode: bool = False,
        music_follow: bool = False,
        log_fn: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[int], None]] = None,
    ) -> Tuple[Dict[float, str], List[FootTraceEvent], Dict[int, MeasurePacingPlan], Dict[str, int], Dict[str, Any]]:
        """
        Thực thi toàn bộ pipeline DDC Neural Beat-Sync + Biên đạo 5 nút PIU (tích hợp 5 nhóm kỹ năng PIU RISE).
        Trả về `(event_map, all_trace_events, all_measure_plans, pattern_usage, ddc_stats)`
        tương thích 100% với `ChartValidator`, `CoopX2Builder`, `GimmickPlanner`, `SSCWriter` & `TimelineViewer`.
        """
        sf_combo = SkillFocus.build_combo_profile(skill_focus)
        sf_key = sf_combo["key"]
        sf_prof = sf_combo
        is_mix = bool(sf_combo["is_mix"])
        active_skills = set(sf_combo["skills"])
        has_run = SkillFocus.RUN_STAIR in active_skills
        has_drill = SkillFocus.DRILL_JACK in active_skills
        has_brk = SkillFocus.BRACKET_JUMP in active_skills
        has_ln = SkillFocus.LONGNOTE in active_skills
        has_twist = SkillFocus.TWIST in active_skills
        if log_fn:
            log_fn(f"[RHYTHM BEAT] Running musical onset analysis (Drop Skill Focus: {sf_prof['badge']})...")
        if progress_cb:
            progress_cb(42)

        probs_100hz, peak_indices, duration_sec = self.predictor.predict_onset_curve(
            audio_path=audio_path,
            selected_meter=selected_meter,
        )
        slow_mask = self.predictor.detect_slow_measures(
            audio_path=audio_path,
            timing_map=timing_map,
            total_measures=total_measures,
            intro_skip_beats=intro_skip_beats,
        )
        # Chống nhận nhầm đoạn Half-Time Heavy Bass Drop (RMS cực to + Kick/Bass đập >= 0.72) thành đoạn nghỉ chậm!
        if slow_mask and measure_rms:
            act_r_sm = [float(r) for r in measure_rms if float(r) >= 0.12]
            med_r_sm = float(np.median(act_r_sm)) if act_r_sm else 0.45
            for m_sm in range(min(len(slow_mask), len(measure_rms))):
                if not slow_mask[m_sm]:
                    continue
                drv_sm = float(measure_drives[m_sm]) if m_sm < len(measure_drives) else 0.0
                rms_sm = float(measure_rms[m_sm])
                max_b_sm = (
                    float(np.max(ddc_tick_grid[m_sm * 16:min(len(ddc_tick_grid), (m_sm + 1) * 16), 1]))
                    if (ddc_tick_grid is not None and m_sm * 16 < len(ddc_tick_grid))
                    else 0.0
                )
                if rms_sm >= 0.90 * med_r_sm and max_b_sm >= 0.72 and drv_sm >= 0.58:
                    slow_mask[m_sm] = False
        slow_cnt = sum(1 for v in slow_mask if v)
        if log_fn and slow_cnt > 0:
            slow_spans = []
            s_st = None
            for mi, flg in enumerate(slow_mask):
                if flg and s_st is None:
                    s_st = mi
                elif not flg and s_st is not None:
                    slow_spans.append(f"M{s_st:02d}-M{mi-1:02d}")
                    s_st = None
            if s_st is not None:
                slow_spans.append(f"M{s_st:02d}-M{total_measures-1:02d}")
            log_fn(f"[RHYTHM BEAT REST] Detected {slow_cnt} slow/rest measures (Long Hold + Tap-Hold): {', '.join(slow_spans)}")
        if progress_cb:
            progress_cb(56)

        # Load PIUMusicalBrainV3 (auto-detects Endgame 112D or Legacy 48D) + optional Deep Stem front-end
        v3_onset_probs: Optional[np.ndarray] = None
        v3_event_probs: Optional[np.ndarray] = None
        v3_impact_probs: Optional[np.ndarray] = None
        v3_bar_role_probs: Optional[np.ndarray] = None
        stem_grid: Optional[np.ndarray] = None
        listen_key = "DEEP_STEM" if str(audio_listen_mode or "FAST").upper().strip() == "DEEP_STEM" else "FAST"
        try:
            from src.musical_brain_v3 import MusicalBrainV3Advisor
            v3_adv = MusicalBrainV3Advisor()
            if v3_adv.is_ready:
                v3_out = v3_adv.predict(
                    audio_path,
                    timing_map,
                    selected_meter,
                    total_measures=total_measures,
                    listen_mode=listen_key,
                    log_fn=log_fn,
                )
                if v3_out is not None:
                    v3_onset_probs = v3_out["onset_probs"]
                    v3_event_probs = v3_out["event_probs"]
                    v3_impact_probs = v3_out.get("impact_probs")
                    v3_bar_role_probs = v3_out.get("bar_role_probs")
                    stem_grid = v3_out.get("stem_grid")
                    if log_fn:
                        mode_tag = "Deep" if (listen_key == "DEEP_STEM" and stem_grid is not None) else "Fast"
                        log_fn(
                            f"[AUDIO BRAIN] Active ({mode_tag}, {len(v3_event_probs)} ticks)."
                        )
        except Exception:
            pass

        # Refine per-measure roles using Endgame bar_role_probs + RMS surge to fix 4-bar block lag on sudden drops
        eff_measure_roles = list(measure_roles)
        sudden_drop_bars: Set[int] = set()
        if eff_measure_roles and measure_rms:
            act_rms_v3 = [float(r) for r in measure_rms if float(r) >= 0.12]
            if act_rms_v3:
                p75_rms = float(np.percentile(act_rms_v3, 75))
                p90_rms = float(np.percentile(act_rms_v3, 90))
                min_ov_m = max(4, int(intro_skip_beats // 4.0))
                max_ov_m = min(len(eff_measure_roles), total_measures, max(min_ov_m, last_active_measure))
                promoted_bd: List[int] = []
                promoted_rmp: List[int] = []
                for m_ov in range(min_ov_m, max_ov_m):
                    r_cur = eff_measure_roles[m_ov]
                    if r_cur in ("REST", "ENDING", "CLIMAX"):
                        continue
                    rms_m = float(measure_rms[m_ov]) if m_ov < len(measure_rms) else 0.0
                    drv_m = float(measure_drives[m_ov]) if m_ov < len(measure_drives) else 0.0
                    br_top = -1
                    p_high = 0.0
                    if v3_bar_role_probs is not None and m_ov < len(v3_bar_role_probs):
                        br_vec = v3_bar_role_probs[m_ov]
                        br_top = int(np.argmax(br_vec))
                        p_high = float(br_vec[3] + br_vec[4] + br_vec[5])
                    b_max = (
                        float(np.max(ddc_tick_grid[m_ov * 16:min(len(ddc_tick_grid), (m_ov + 1) * 16), 1]))
                        if (ddc_tick_grid is not None and m_ov * 16 < len(ddc_tick_grid)) else 0.0
                    )
                    o_max = (
                        float(np.max(ddc_tick_grid[m_ov * 16:min(len(ddc_tick_grid), (m_ov + 1) * 16), 0]))
                        if (ddc_tick_grid is not None and m_ov * 16 < len(ddc_tick_grid)) else 0.0
                    )

                    if r_cur == "BREAKDOWN":
                        ai_burst = (br_top in (4, 5) and rms_m >= 0.74 * p75_rms and (drv_m >= 0.38 or b_max >= 0.80))
                        rms_surge = (rms_m >= 0.90 * p75_rms and drv_m >= 0.58 and o_max >= 0.85)
                        if ai_burst or rms_surge:
                            eff_measure_roles[m_ov] = "CLIMAX"
                            if slow_mask and m_ov < len(slow_mask):
                                slow_mask[m_ov] = False
                            promoted_bd.append(m_ov)
                            # Mark sudden drop explosion right after quiet breakdown or loud peak jump
                            prev_quiet = (
                                m_ov >= 1
                                and (
                                    measure_roles[m_ov - 1] in ("BREAKDOWN", "REST")
                                    and (
                                        (m_ov - 1) not in promoted_bd
                                        or rms_m >= float(measure_rms[m_ov - 1]) + 0.12
                                    )
                                )
                            )
                            if prev_quiet and rms_m >= 0.82 * p75_rms:
                                sudden_drop_bars.add(m_ov)
                    elif r_cur == "RAMP" and m_ov >= int(0.18 * total_measures):
                        ai_climax = (br_top in (4, 5) and rms_m >= 0.88 * p75_rms and drv_m >= 0.48)
                        peak_wall = (rms_m >= 0.95 * p90_rms and rms_m >= 0.76 and (p_high >= 0.28 or b_max >= 0.82))
                        if ai_climax or peak_wall:
                            eff_measure_roles[m_ov] = "CLIMAX"
                            if slow_mask and m_ov < len(slow_mask):
                                slow_mask[m_ov] = False
                            promoted_rmp.append(m_ov)

                if log_fn and (promoted_bd or promoted_rmp):
                    log_fn(
                        f"[ROLE SYNC] Promoted {len(promoted_bd)} false-breakdown + "
                        f"{len(promoted_rmp)} peak-RMS bars to CLIMAX (sudden drops: "
                        f"{', '.join(f'M{x:02d}' for x in sorted(sudden_drop_bars)) or 'none'})."
                    )

        measure_roles = eff_measure_roles
        self.last_musical_signals = {
            "v3_impact_probs": v3_impact_probs,
            "v3_tri3_probs": (v3_event_probs[:, 5] if (v3_event_probs is not None and v3_event_probs.shape[1] >= 6) else None),
            "stem_grid": stem_grid,
            "refined_measure_roles": eff_measure_roles,
        }

        phrase_focus_map = NativeAudioListener.analyze_phrase_instruments(
            total_measures=total_measures,
            measure_roles=measure_roles,
            measure_drives=measure_drives,
            measure_rms=measure_rms,
            ddc_tick_grid=ddc_tick_grid,
            stem_grid=stem_grid,
            measure_musical_ctx=measure_musical_ctx,
        )
        if log_fn and phrase_focus_map:
            fc_counts: Dict[str, int] = {}
            for _fv in phrase_focus_map.values():
                fc_counts[_fv] = fc_counts.get(_fv, 0) + 1
            log_fn(
                "[NATIVE EAR] Phrase instrument lock: "
                + ", ".join(f"{k}={v}" for k, v in sorted(fc_counts.items()))
            )

        selected_ticks, tick_probs, tick_scores, pick_stats = self._pick_ddc_ticks(
            probs_100hz=probs_100hz,
            peak_indices=peak_indices,
            timing_map=timing_map,
            total_measures=total_measures,
            intro_skip_beats=intro_skip_beats,
            last_active_measure=last_active_measure,
            selected_meter=selected_meter,
            measure_roles=measure_roles,
            measure_drives=measure_drives,
            measure_rms=measure_rms,
            level_profiles=level_profiles,
            detected_genre=detected_genre,
            ddc_tick_grid=ddc_tick_grid,
            is_stamina_song=is_stamina_song,
            slow_mask=slow_mask,
            skill_focus=sf_key,
            audio_duration_sec=duration_sec,
            measure_musical_ctx=measure_musical_ctx,
            v3_onset_probs=v3_onset_probs,
            v3_impact_probs=v3_impact_probs,
            v3_event_probs=v3_event_probs,
            v3_bar_role_probs=v3_bar_role_probs,
            stem_grid=stem_grid,
            phrase_focus_map=phrase_focus_map,
        )

        if log_fn:
            log_fn(
                f"[RHYTHM BEAT] Detected {pick_stats['total_ddc_raw_peaks']} raw beat peaks -> "
                f"selected {pick_stats['selected_ticks']} ticks for S{selected_meter} "
                f"({pick_stats['raw_peak_alignment_pct']:.1f}% aligned with audio beat peaks, active={pick_stats['active_sec']}s)."
            )
        if progress_cb:
            progress_cb(62)

        max_safe_tick = int(math.floor(timing_map.time_to_beat(max(1.0, float(duration_sec) - 0.35)) * 4.0))

        # --- DDC MARATHON MODE (strictly isolated; zero impact when marathon_mode=False) ---
        # Preserves musical rest/breakdown/ending bars from DDC + Endgame 112D, while filling energetic
        # bars at level-appropriate marathon density and scheduling 60-70% Pure Forward Run (Eurobeat/Gargoyle)
        # + 10% Stair + 10% Drill + 10% Bracket (+ 10% extra Drop Skills blend if checked).
        marathon_bar_skill: Dict[int, str] = {}
        if marathon_mode:
            intro_bar_m = max(0, int(intro_skip_beats // 4.0))
            extra_drop_m: List[str] = []
            if has_twist:
                extra_drop_m.append("TWIST")
            if has_ln:
                extra_drop_m.append("LONGNOTE")
            if has_drill:
                extra_drop_m.append("DRILL")
            if has_brk:
                extra_drop_m.append("BRACKET")

            calm_bar_cnt_m = 0
            selected_set_m = set(selected_ticks)
            for m_mar in range(intro_bar_m, min(total_measures, last_active_measure + 1)):
                r_mar = measure_roles[m_mar] if m_mar < len(measure_roles) else "RAMP"
                is_slow_mar = bool(slow_mask and m_mar < len(slow_mask) and slow_mask[m_mar])
                if (
                    r_mar in ("BREAKDOWN", "REST", "ENDING", "COOLDOWN")
                    or is_slow_mar
                    or m_mar in pre_drop_hold_measures
                ):
                    calm_bar_cnt_m += 1
                    continue

                b_idx_m = m_mar // 2
                s10_m = b_idx_m % 10
                if s10_m == 2:
                    sk_m = "STAIR"
                elif s10_m == 4:
                    sk_m = "DRILL"
                elif s10_m == 7:
                    sk_m = "BRACKET"
                elif s10_m == 9 and extra_drop_m:
                    sk_m = extra_drop_m[(b_idx_m // 10) % len(extra_drop_m)]
                else:
                    sk_m = "RUN"
                marathon_bar_skill[m_mar] = sk_m

                loc_bpm_m = float(timing_map.get_bpm_at_beat(m_mar * 4.0))
                if selected_meter <= 8:
                    bar_offsets = (0, 4, 8, 12)
                elif selected_meter == 9:
                    bar_offsets = (0, 4, 8, 10, 12, 14) if (m_mar % 4 == 3) else (0, 4, 8, 12)
                elif selected_meter == 10:
                    bar_offsets = (0, 4, 8, 10, 12, 14)
                elif selected_meter == 11:
                    bar_offsets = (0, 2, 4, 6, 8, 10, 12, 14) if (m_mar % 2 == 1) else (0, 4, 8, 10, 12, 14)
                elif selected_meter <= 13:
                    bar_offsets = (0, 2, 4, 6, 8, 10, 12, 14)
                elif selected_meter == 14:
                    bar_offsets = (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15) if (m_mar % 4 == 3 and loc_bpm_m < 170.0) else (0, 2, 4, 6, 8, 10, 12, 14)
                elif selected_meter == 15:
                    if m_mar % 4 == 0:
                        bar_offsets = (0, 2, 4, 6, 8, 10, 12, 14)
                    elif m_mar % 4 == 2:
                        bar_offsets = tuple(range(16))
                    else:
                        bar_offsets = (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15)
                elif selected_meter == 16:
                    bar_offsets = tuple(range(16)) if (m_mar % 4 in (1, 3)) else (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15)
                elif selected_meter == 17:
                    bar_offsets = (0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15) if (m_mar % 4 == 0) else tuple(range(16))
                else:
                    if loc_bpm_m >= 190.0 and (m_mar % 8 == 7):
                        bar_offsets = (0, 2, 4, 6, 8, 10, 12, 14)
                    else:
                        bar_offsets = tuple(range(16))

                # Keep crisp 1/8 spacing on first half for Longnote hold-walk and <S18 bracket bars
                if sk_m == "LONGNOTE" or (sk_m == "BRACKET" and selected_meter < 18):
                    first_half = (0, 2, 4, 6) if selected_meter >= 10 else (0, 4)
                    second_half = tuple(o for o in bar_offsets if o >= 8)
                    bar_offsets = first_half + second_half

                base_tk_m = m_mar * 16
                # Remove off-grid ticks inside energetic marathon bar so density stays strictly faithful to level
                for off_rm in range(16):
                    if off_rm not in bar_offsets:
                        selected_set_m.discard(base_tk_m + off_rm)
                for off_add in bar_offsets:
                    tk_add = base_tk_m + off_add
                    if 0 <= tk_add <= max_safe_tick:
                        selected_set_m.add(tk_add)
                        if tk_add not in tick_probs or float(tick_probs[tk_add]) < 0.55:
                            tick_probs[tk_add] = max(float(tick_probs.get(tk_add, 0.0)), 0.58)

            selected_ticks = sorted(selected_set_m)
            if log_fn:
                n_r = sum(1 for v in marathon_bar_skill.values() if v == "RUN")
                n_s = sum(1 for v in marathon_bar_skill.values() if v == "STAIR")
                n_d = sum(1 for v in marathon_bar_skill.values() if v == "DRILL")
                n_b = sum(1 for v in marathon_bar_skill.values() if v == "BRACKET")
                n_x = sum(1 for v in marathon_bar_skill.values() if v in ("TWIST", "LONGNOTE"))
                log_fn(
                    f"[RHYTHM BEAT MARATHON] Active: {n_r} Run + {n_s} Stair + {n_d} Drill + {n_b} Bracket"
                    + (f" + {n_x} Extra-Drop" if n_x else "")
                    + f" bars | {calm_bar_cnt_m} musical rest/breakdown bars preserved."
                )

        raw_events = self._annotate_events(
            selected_ticks=selected_ticks,
            tick_probs=tick_probs,
            selected_meter=selected_meter,
            measure_roles=measure_roles,
            pre_drop_hold_measures=pre_drop_hold_measures,
            level_profiles=level_profiles,
            ddc_tick_grid=ddc_tick_grid,
            is_stamina_song=is_stamina_song,
            timing_map=timing_map,
            measure_rms=measure_rms,
            slow_mask=slow_mask,
            measure_drives=measure_drives,
            strict_no_crossover=strict_no_crossover,
            skill_focus=sf_key,
            max_end_tick=max_safe_tick,
            repeat_pair_measures=repeat_pair_measures,
            brain_grid_probs=brain_grid_probs,
            v3_event_probs=v3_event_probs,
            v3_impact_probs=v3_impact_probs,
            stem_grid=stem_grid,
            sudden_drop_bars=sudden_drop_bars,
            sustain_hold_anchors=pick_stats.get("sustain_hold_anchors"),
        )

        # Pillar 2: Auto-detect genuine 1/12 triplet measures (excluding busy hold/motif bars & marathon)
        triplet_measures: Set[int] = set()
        if not marathon_mode and raw_events and probs_100hz is not None:
            busy_tri_bars: Set[int] = set()
            for ev_t in raw_events:
                et_t = str(ev_t.get("type", "TAP"))
                if et_t != "TAP" or ev_t.get("hold_end_tick") is not None:
                    bm_t = int(ev_t["measure"])
                    busy_tri_bars.add(bm_t)
                    if ev_t.get("hold_end_tick") is not None:
                        for bm_span in range(bm_t, int(ev_t["hold_end_tick"]) // 16 + 1):
                            busy_tri_bars.add(bm_span)
            triplet_measures = NativeAudioListener.detect_triplet_measures(
                probs_100hz=probs_100hz,
                timing_map=timing_map,
                total_measures=total_measures,
                intro_skip_beats=intro_skip_beats,
                last_active_measure=last_active_measure,
                measure_roles=measure_roles,
                selected_meter=selected_meter,
                marathon_mode=marathon_mode,
                busy_bars=busy_tri_bars,
            )
            if triplet_measures:
                tri_replaced: List[Dict[str, Any]] = []
                for ev_t in raw_events:
                    if int(ev_t["measure"]) not in triplet_measures:
                        tri_replaced.append(ev_t)
                for m_tri in sorted(triplet_measures):
                    r_tri = measure_roles[m_tri] if m_tri < len(measure_roles) else "RAMP"
                    tri_evs = NativeAudioListener.build_triplet_measure_events(
                        measure_idx=m_tri,
                        probs_100hz=probs_100hz,
                        timing_map=timing_map,
                        ddc_tick_grid=ddc_tick_grid,
                        role=r_tri,
                        selected_meter=selected_meter,
                    )
                    tri_replaced.extend(tri_evs)
                tri_replaced.sort(key=lambda e: float(e["beat"]))
                raw_events = tri_replaced
                if log_fn:
                    log_fn(
                        f"[NATIVE EAR] Detected {len(triplet_measures)} native 1/12 triplet bar(s): "
                        + ", ".join(f"M{m_t:02d}" for m_t in sorted(triplet_measures)[:8])
                    )

        if marathon_mode and raw_events and marathon_bar_skill:
            # Align event types inside energetic marathon bars while keeping calm/rest/triple impacts intact
            for ev_i, ev_m in enumerate(raw_events):
                bm_m = int(ev_m["measure"])
                sk_m = marathon_bar_skill.get(bm_m)
                if sk_m is None:
                    continue
                et_m = str(ev_m.get("type", "TAP"))
                in_b_m = int(ev_m.get("in_bar", 0))
                if et_m == "TRIPLE_SLAM":
                    continue
                if sk_m in ("RUN", "STAIR", "DRILL", "TWIST"):
                    if et_m in ("PHOENIX_MOTIF", "JUMP", "BRACKET", "IMAGINATION_HOLD", "HOLD_WALK", "HOLD", "DOUBLE_HOLD"):
                        ev_m["type"] = "TAP"
                        ev_m["hold_end_tick"] = None
                        ev_m["px_info"] = None
                        ev_m["hw_info"] = None
                elif sk_m == "BRACKET":
                    ev_m["px_info"] = None
                    ev_m["hw_info"] = None
                    ev_m["hold_end_tick"] = None
                    if selected_meter >= 18:
                        brk_beats = (0, 4, 8) if selected_meter >= 21 else (0, 4)
                        ev_m["type"] = "BRACKET" if in_b_m in brk_beats else "TAP"
                    elif selected_meter >= 13:
                        ev_m["type"] = "BRACKET" if in_b_m in (0, 4) else "TAP"
                    else:
                        ev_m["type"] = "JUMP" if in_b_m in (0, 8) else "TAP"
                elif sk_m == "LONGNOTE":
                    ev_m["px_info"] = None
                    ev_m["hw_info"] = None
                    if in_b_m in (0, 2, 4, 6) and ev_i + 1 < len(raw_events):
                        nxt_tk_m = int(raw_events[ev_i + 1]["tick"])
                        gap_m = nxt_tk_m - int(ev_m["tick"])
                        if 2 <= gap_m <= 12:
                            ev_m["type"] = "IMAGINATION_HOLD"
                            ev_m["hold_end_tick"] = nxt_tk_m
                        else:
                            ev_m["type"] = "TAP"
                            ev_m["hold_end_tick"] = None
                    elif et_m in ("PHOENIX_MOTIF", "JUMP", "BRACKET"):
                        ev_m["type"] = "TAP"
                        ev_m["hold_end_tick"] = None

        # Nạp Stepmaker Transformer 5 nút (ưu tiên bản V2 36-token Musical nếu đã train trên Colab, fallback mượt về V1 26-token)
        # Luôn trích xuất đủ 22 đặc trưng (gồm sim_prev1/sim_prev2 sắc âm lặp & sustain_span) để phục vụ cảm nhạc Nấc 1 + Nấc 2!
        step_advisor = PIUStepAdvisor(ctx_len=48)
        ai_feats_mat: Optional[np.ndarray] = None
        ai_tok_hist: List[int] = []
        if raw_events:
            try:
                ai_feats_mat = _build_ai_step_feats(
                    [float(e["beat"]) for e in raw_events], timing_map, audio_path, selected_meter, feat_dim=_AI_FEAT_DIM_V2
                )
                if step_advisor.is_ready and log_fn:
                    ver_lbl = "V2 Musical 36-token (Triple+DoubleHold+Repeat)" if step_advisor.is_v2 else "V1 26-token (Top-3 89.1% Andamiro)"
                    log_fn(f"[STEPMAKER AI] Loaded 5-panel Stepmaker Transformer {ver_lbl} (0% foot errors locked).")
            except Exception:
                ai_feats_mat = None

        # Hợp nhất sự kiện chính (TAP / HOLD / JUMP / BRACKET) và các Hold Tail ('3') theo đúng thứ tự thời gian
        # Lưu ý: giữ lịch giải phóng Hold sạch sẽ 100%, không bao giờ có Hold mở chồng chéo!
        event_map: Dict[float, str] = {}
        all_trace_events: List[FootTraceEvent] = []
        pattern_usage: Dict[str, int] = {}

        state = FootState()
        first_beat = raw_events[0]["beat"] if raw_events else intro_skip_beats
        state.reset_initial(timing_map.beat_to_time(first_beat))

        prev_active: Optional[Tuple[str, Set[int], float]] = None
        last_lane: int = 2
        prev_lane_before: int = 2
        last_hold_lane: int = -1
        recent_hold_lanes: deque = deque(maxlen=3)
        last_hold_foot: Optional[str] = None
        sweep_dir: int = 1
        recent_lanes: deque = deque(maxlen=32)
        recent_jump_pairs: deque = deque(maxlen=6)
        phrase_lane_memory: Dict[int, Dict[int, int]] = {}  # phrase_idx -> {rel_tick_0_63: lane}

        # Theo dõi hold đang mở: lane -> end_tick
        pending_hold_tails: Dict[int, int] = {}
        imagination_hold_lanes: Set[int] = set()  # các lane Hold kiểu Imagination sẽ nhả '3' CHUNG HÀNG với bước chân kế tiếp!
        hold_count_started = 0
        last_under_hold_was_bracket = False
        last_under_hold_bracket_pair: Optional[Tuple[int, int]] = None
        under_hold_brk_bars: Set[int] = set()
        hw_group_active_seq: Dict[int, Tuple[int, int, int]] = {}  # hw_group_id -> thực tế seq đã chọn (tự mirror chống DS biên!)
        hw_group_aborted: Set[int] = set()
        px_group_active_steps: Dict[int, List[Tuple[int, str, int]]] = {}
        px_group_aborted: Set[int] = set()

        # Lập thứ tự câu Drop thực cho bộ xoay vòng motif đa-skill (đồng bộ 100% với _annotate_events!)
        gen_drop_phrases = sorted({
            bm_d // 4
            for bm_d in range(4, max(5, len(measure_roles) - 2))
            if measure_roles[bm_d] in ("CLIMAX", "PRE_DROP")
        })
        gen_drop_phrase_ord: Dict[int, int] = {p: idx for idx, p in enumerate(gen_drop_phrases)}
        gen_ordered_sk = list(sf_combo["skills"])
        # Đếm số sự kiện mỗi khuôn để kích hoạt skill Run/Twist trên cả các khuôn stream dày (>=10 nốt) ở những bài nhịp đều ít CLIMAX!
        gen_bar_ev_counts: Dict[int, int] = {}
        for _ev_c in raw_events:
            _bm_c = int(_ev_c["measure"])
            gen_bar_ev_counts[_bm_c] = gen_bar_ev_counts.get(_bm_c, 0) + 1

        # Theo dõi run 1/16 liên tiếp & chính sách cơ học theo Dải BPM CỤC BỘ từng khuôn (hỗ trợ cả Multi-BPM!)
        gen_bar_bpms = [float(timing_map.get_bpm_at_beat(m_i * 4.0)) for m_i in range(max(1, total_measures))]
        gen_bar_policies = [BPMBandPolicy.get_policy(bv, selected_meter) for bv in gen_bar_bpms]
        gen_bar_caps = [self._effective_16th_cap(selected_meter, level_profiles, avg_bpm=bv) for bv in gen_bar_bpms]
        if marathon_mode and selected_meter >= 18:
            for m_ci, bv_ci in enumerate(gen_bar_bpms):
                if selected_meter >= 21:
                    gen_bar_caps[m_ci] = 9999 if bv_ci < 190.0 else 128
                else:
                    mar_caps_d = {18: 128, 19: 192, 20: 384} if bv_ci < 190.0 else {18: 64, 19: 96, 20: 128}
                    gen_bar_caps[m_ci] = max(gen_bar_caps[m_ci], mar_caps_d.get(selected_meter, 128))
        # State for guided Eurobeat/Gargoyle stamina runs inside DDC marathon mode
        mar_guided_seq: List[int] = []
        mar_guided_pos: int = 0
        mar_guided_half_key: Tuple[int, int] = (-1, -1)
        mar_recent_seqs: deque = deque(maxlen=16)
        mar_seq_cursor: int = 0
        gen_min_bpm, gen_max_bpm = min(gen_bar_bpms), max(gen_bar_bpms)
        gen_bpm_policy = gen_bar_policies[0]
        gen_band = gen_bpm_policy["band"]
        cap_16 = gen_bar_caps[0]
        if log_fn:
            if abs(gen_max_bpm - gen_min_bpm) >= 1.5:
                uniq_bands = list(dict.fromkeys(p["band"] for p in gen_bar_policies))
                log_fn(f"[BPM BAND | MULTI-BPM] {gen_min_bpm:.1f}–{gen_max_bpm:.1f} BPM -> dynamic band switching {' -> '.join(uniq_bands)}")
            else:
                log_fn(f"[BPM BAND] {gen_min_bpm:.1f} BPM -> {gen_bpm_policy['badge']} (cap_16={cap_16})")
        consec_16_singles = 0
        last_single_tick = -999
        last_triple_emitted_tick = -999
        triple_emitted_cnt = 0
        v2_single_triples_used = 0
        max_v2_single_triples = max(2, int(round(len(raw_events) * 0.006)))
        double_hold_rot = 0
        consec_same_lane = 0
        last_repeat_chain_lane = -1
        last_pitch_v = 0.5
        _lane_y_height = {0: 0.0, 4: 0.0, 2: 0.5, 1: 1.0, 3: 1.0}
        last_event_was_open_jump = False
        last_open_jump_time = -99.0
        last_emitted_tick = -999
        pending_hold_heads: Dict[int, int] = {}
        last_hold_tail_tick = -999
        last_hold_dur_ticks = 0
        _UNHEALTHY_WHIP_TRIGRAMS = {
            (1, 4, 3), (3, 0, 1),
            (0, 3, 1), (4, 1, 3),
            (1, 4, 0), (3, 0, 4),
        }
        _WALL_TRAP_TRIGRAMS = {
            (3, 0, 1), (4, 0, 1), (3, 1, 0), (4, 1, 0),
            (0, 3, 4), (1, 3, 4), (0, 4, 3), (1, 4, 3),
        }

        def _flush_tails_up_to(limit_tick: int) -> None:
            nonlocal state, prev_active, consec_16_singles, last_under_hold_was_bracket, last_under_hold_bracket_pair
            nonlocal last_hold_tail_tick, last_hold_dur_ticks
            due = sorted([(etk, ln) for ln, etk in pending_hold_tails.items() if etk <= limit_tick])
            # Nhóm theo end_tick nếu có nhiều tail cùng tick
            grouped: Dict[int, List[int]] = {}
            for etk, ln in due:
                grouped.setdefault(etk, []).append(ln)
            for etk in sorted(grouped.keys()):
                lanes_to_close = grouped[etk]
                arr = ["0", "0", "0", "0", "0"]
                for ln in lanes_to_close:
                    arr[ln] = "3"
                    pending_hold_tails.pop(ln, None)
                    head_tk_h = pending_hold_heads.pop(ln, etk - 4)
                    last_hold_tail_tick = etk
                    last_hold_dur_ticks = max(1, etk - head_tk_h)
                    imagination_hold_lanes.discard(ln)
                row_t = "".join(arr)
                b_t = etk * 0.25
                ok_t, next_st, cost_t, rsn_t, l_t, r_t = FootSolver.solve_row_assignment(
                    state, row_t, b_t, timing_map, selected_meter, False
                )
                if ok_t and next_st is not None:
                    event_map[b_t] = row_t
                    all_trace_events.append(FootTraceEvent(
                        beat=b_t,
                        time_sec=timing_map.beat_to_time(b_t),
                        row=row_t,
                        left_assigned=l_t,
                        right_assigned=r_t,
                        active_holds=dict(next_st.active_holds),
                        orientation_before=state.body_facing.value,
                        orientation_after=next_st.body_facing.value,
                        transition_cost=cost_t,
                        accumulated_load_after=next_st.load_tracker.accumulated_load,
                        movement_family="HOLD_TAIL",
                        pattern_name="DDC_HoldTail",
                        notes_or_reasons=rsn_t,
                    ))
                    state = next_st
                    # KHÔNG xóa prev_active khi chỉ nhả đuôi Hold '3' — giữ nguyên nhớ chân vừa dậm để cấm Double-Step < 305ms ở BPM >= 210!
                    consec_16_singles = 0
                    if not state.active_holds:
                        last_under_hold_was_bracket = False
                        last_under_hold_bracket_pair = None

        allow_twists = bool((level_profiles.get(f"S{selected_meter}", {}) or {}).get("allow_twists", selected_meter >= 14))
        if strict_no_crossover or selected_meter <= 11:
            allow_twists = False

        n_events = len(raw_events)
        for ev_idx, ev in enumerate(raw_events):
            if progress_cb and ev_idx % max(1, n_events // 12) == 0:
                progress_cb(62 + int(16 * ev_idx / max(1, n_events)))

            tk = int(ev["tick"])
            beat = float(ev["beat"])
            m = int(ev["measure"])
            role = str(ev["role"])
            ev_type = str(ev["type"])
            bass_v = float(ev["bass"])
            high_v = float(ev["high"])
            pitch_v = float(ev.get("pitch", 0.5))
            pitch_delta = pitch_v - last_pitch_v
            cur_time = timing_map.beat_to_time(beat)

            # Đóng sạch mọi Hold Tail đã đến hạn TRƯỚC tick hiện tại
            _flush_tails_up_to(tk - 1)

            # Enforce >= 1/16 hold-release transition gap before Jumps/Brackets/new Holds (non-walk-hold)
            if ev_type in ("JUMP", "BRACKET", "HOLD", "DOUBLE_HOLD"):
                for ln_gap, etk_gap in list(pending_hold_tails.items()):
                    if etk_gap == tk and ln_gap not in imagination_hold_lanes:
                        head_gap = pending_hold_heads.get(ln_gap, tk - 4)
                        if (tk - 1) > head_gap and ((tk - 1) * 0.25) not in event_map:
                            pending_hold_tails[ln_gap] = tk - 1
                _flush_tails_up_to(tk - 1)

            # Music Follow strict audio gate: drop phantom taps during near-silent pockets
            if (
                music_follow
                and ev_type == "TAP"
                and not state.active_holds
                and float(ev.get("local_rms", 0.5)) < 0.14
                and float(ev.get("prob", 0.5)) < 0.36
            ):
                consec_16_singles = 0
                continue

            # Đồng bộ lịch sử token đã commit cho Stepmaker Transformer & dự đoán phân bố bước kế tiếp (V1 26 lớp hoặc V2 36 lớp)
            ai_logp: Optional[np.ndarray] = None
            sim_prev1_v = float(ai_feats_mat[ev_idx, 16]) if (ai_feats_mat is not None and ai_feats_mat.shape[1] >= 18) else 0.0
            sim_prev2_v = float(ai_feats_mat[ev_idx, 17]) if (ai_feats_mat is not None and ai_feats_mat.shape[1] >= 18) else 0.0
            if ai_feats_mat is not None and step_advisor.is_ready:
                ai_logp = step_advisor.predict_next_logprobs(
                    ai_tok_hist, ai_feats_mat, ev_idx, active_hold_now=bool(state.active_holds)
                )

            # --- 0. XỬ LÝ ĐI CHÂN CHÉO CHÂN CÂY HOLD NỐI ĐUÔI (CROSSOVER HOLD-WALK, gộp Tail '3' + Head '2' chung hàng!) ---
            if ev_type == "HOLD_WALK" and ev.get("hw_info") is not None:
                hw_end_tk, hw_step_idx, hw_gid, hw_base_seq = ev["hw_info"]
                if hw_gid not in hw_group_aborted and beat not in event_map:
                    closing_lanes = [ln for ln, etk in pending_hold_tails.items() if etk == tk]
                    if hw_step_idx == 0:
                        # Ở bước 0: tự chọn bản gốc hoặc bản gương (4 - lane) sao cho chân mở Hold khác chân vừa bước trước đó -> 0% DS biên!
                        cand_seqs = [hw_base_seq, tuple(4 - x for x in hw_base_seq)]
                    else:
                        act_seq = hw_group_active_seq.get(hw_gid, hw_base_seq)
                        cand_seqs = [act_seq]

                    hw_placed = False
                    for seq_try in cand_seqs:
                        t_lane = int(seq_try[hw_step_idx])
                        if t_lane in closing_lanes:
                            continue
                        if any(ln == t_lane for ln in pending_hold_tails if ln not in closing_lanes):
                            continue
                        arr_hw = ["0", "0", "0", "0", "0"]
                        for cl in closing_lanes:
                            arr_hw[cl] = "3"
                        arr_hw[t_lane] = "2"
                        row_hw = "".join(arr_hw)
                        ok_hw, next_st, cost_hw, rsn_hw, l_hw, r_hw = FootSolver.solve_row_assignment(
                            state, row_hw, beat, timing_map, selected_meter, False
                        )
                        if not ok_hw or next_st is None:
                            continue
                        is_ds, is_jk = self._is_ds_violation(prev_active, l_hw, r_hw, cur_time, state, selected_meter)
                        if is_ds or is_jk:
                            continue
                        # Hợp lệ tuyệt đối: commit hàng Hold-Walk nối đuôi!
                        for cl in closing_lanes:
                            pending_hold_tails.pop(cl, None)
                        pending_hold_tails[t_lane] = int(hw_end_tk)
                        event_map[beat] = row_hw
                        all_trace_events.append(FootTraceEvent(
                            beat=beat,
                            time_sec=cur_time,
                            row=row_hw,
                            left_assigned=l_hw,
                            right_assigned=r_hw,
                            active_holds=dict(next_st.active_holds),
                            orientation_before=state.body_facing.value,
                            orientation_after=next_st.body_facing.value,
                            transition_cost=cost_hw,
                            accumulated_load_after=next_st.load_tracker.accumulated_load,
                            movement_family="TECHNICAL_TWIST",
                            pattern_name="DDC_CrossoverHoldWalk",
                            notes_or_reasons=rsn_hw,
                        ))
                        state = next_st
                        if l_hw and not r_hw:
                            prev_active = ("L", set(l_hw), cur_time)
                        elif r_hw and not l_hw:
                            prev_active = ("R", set(r_hw), cur_time)
                        else:
                            prev_active = None
                        last_lane = t_lane
                        recent_lanes.append(t_lane)
                        consec_16_singles = 0
                        last_single_tick = -999
                        last_event_was_open_jump = False
                        last_emitted_tick = tk
                        hw_group_active_seq[hw_gid] = seq_try
                        pattern_usage["DDC_CrossoverHoldWalk"] = pattern_usage.get("DDC_CrossoverHoldWalk", 0) + 1
                        hw_placed = True
                        break

                    if hw_placed:
                        continue
                    # Nếu không đặt được mượt mà -> hủy cụm Hold-Walk này & rơi về TAP thường (tránh orphan hold!)
                    hw_group_aborted.add(hw_gid)
                ev_type = "TAP"

            # Nếu vẫn còn hold thường đến hạn đúng tick hiện tại (KHÔNG phải Imagination Walk-Hold gộp chung hàng!) -> đóng ngay tại tk
            img_closing_at_tk = [ln for ln, etk in pending_hold_tails.items() if etk == tk and ln in imagination_hold_lanes]
            other_closing_at_tk = [ln for ln, etk in pending_hold_tails.items() if etk == tk and ln not in imagination_hold_lanes]
            if other_closing_at_tk and not img_closing_at_tk:
                _flush_tails_up_to(tk)

            # Nếu beat này vừa bị ghi Hold Tail ở đúng tk -> bỏ qua (không bao giờ ghi đè Tail!)
            if beat in event_map:
                continue

            # --- 0b. XỬ LÝ DẢI CÂY HOLD NỐI TIẾP KIỂU IMAGINATION (nhả '3' CHUNG HÀNG với '2' hoặc '1' của chân đối diện!) ---
            if ev_type == "IMAGINATION_HOLD" or img_closing_at_tk:
                want_img_hold = (ev_type == "IMAGINATION_HOLD" and ev.get("hold_end_tick") is not None)
                char_img = "2" if want_img_hold else "1"
                merge_tails = [ln for ln, etk in pending_hold_tails.items() if etk == tk]
                img_cands = []
                for lane in range(5):
                    if lane in merge_tails:
                        continue
                    if any(ln == lane for ln in pending_hold_tails if ln not in merge_tails):
                        continue
                    arr_im = ["0", "0", "0", "0", "0"]
                    for cl in merge_tails:
                        arr_im[cl] = "3"
                    arr_im[lane] = char_img
                    row_im = "".join(arr_im)
                    ok_im, next_st, cost_im, rsn_im, l_im, r_im = FootSolver.solve_row_assignment(
                        state, row_im, beat, timing_map, selected_meter, False
                    )
                    if not ok_im or next_st is None:
                        continue
                    if strict_no_crossover and next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        continue
                    is_ds, is_jk = self._is_ds_violation(prev_active, l_im, r_im, cur_time, state, selected_meter)
                    if is_ds or is_jk:
                        continue
                    # Never hold back corner with opposite foot (prevents HOLD_LEG_TANGLE on DL/DR)
                    if want_img_hold and ((lane == 0 and r_im and not l_im) or (lane == 4 and l_im and not r_im)):
                        continue
                    # Chấm điểm dáng đi chân kiểu Imagination: luân phiên qua 5 nút, khuyến khích chéo chân mềm (L->3, R->1) và tránh lặp 2 nút!
                    sc = cost_im
                    if lane == last_lane:
                        sc += 3.5
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        if selected_meter <= 12:
                            sc += 1.65  # S9–S12: giữ mặt hướng thẳng dễ chơi, đi Hold-Long cực êm!
                        else:
                            sc -= 0.75  # S13+: khuyến khích đảo hông vắt chéo mềm chuẩn Imagination!
                    if lane == 2 and last_lane != 2:
                        sc -= 0.55
                    lane_freq = sum(1 for ln in recent_lanes if ln == lane)
                    sc += 0.35 * lane_freq
                    if len(recent_lanes) >= 3 and lane == list(recent_lanes)[-2]:
                        sc += 1.4  # Tránh kẹt qua lại mãi 2 nút -> luôn uốn lượn đủ 5 nút!
                    if ai_logp is not None:
                        ai_tid = (20 + lane) if (want_img_hold and merge_tails) else ((5 + lane) if want_img_hold else lane)
                        sc -= 1.85 * float(ai_logp[ai_tid])
                    img_cands.append((sc, lane, row_im, next_st, cost_im, rsn_im, l_im, r_im))

                if img_cands:
                    img_cands.sort(key=lambda x: x[0])
                    _, lane, row_im, next_st, cost_im, rsn_im, l_im, r_im = img_cands[0]
                    for cl in merge_tails:
                        pending_hold_tails.pop(cl, None)
                        imagination_hold_lanes.discard(cl)
                    if want_img_hold:
                        pending_hold_tails[lane] = int(ev["hold_end_tick"])
                        imagination_hold_lanes.add(lane)
                    event_map[beat] = row_im
                    tag_im = "DDC_ImaginationHold" if want_img_hold else "DDC_ImaginationReleaseTap"
                    all_trace_events.append(FootTraceEvent(
                        beat=beat,
                        time_sec=cur_time,
                        row=row_im,
                        left_assigned=l_im,
                        right_assigned=r_im,
                        active_holds=dict(next_st.active_holds),
                        orientation_before=state.body_facing.value,
                        orientation_after=next_st.body_facing.value,
                        transition_cost=cost_im,
                        accumulated_load_after=next_st.load_tracker.accumulated_load,
                        movement_family="TECHNICAL_TWIST" if want_img_hold else "FORWARD_RUN",
                        pattern_name=tag_im,
                        notes_or_reasons=rsn_im,
                    ))
                    state = next_st
                    if l_im and not r_im:
                        prev_active = ("L", set(l_im), cur_time)
                    elif r_im and not l_im:
                        prev_active = ("R", set(r_im), cur_time)
                    else:
                        prev_active = None
                    prev_lane_before = last_lane
                    last_lane = lane
                    recent_lanes.append(lane)
                    consec_16_singles = 0 if want_img_hold else 1
                    last_single_tick = -999 if want_img_hold else tk
                    last_event_was_open_jump = False
                    last_emitted_tick = tk
                    pattern_usage[tag_im] = pattern_usage.get(tag_im, 0) + 1
                    _t_im = _row_to_ai_tok(row_im)
                    if _t_im is not None:
                        ai_tok_hist.append(_t_im)
                    continue
                elif merge_tails:
                    # Fallback an toàn tuyệt đối: nếu không ghép chung hàng được thì nhả đuôi sạch trước khi rơi về TAP!
                    _flush_tails_up_to(tk)
                    if beat in event_map:
                        continue
                if ev_type == "IMAGINATION_HOLD":
                    ev_type = "TAP"

            # Xác định ngữ cảnh đối xứng câu nhạc 4/8 khuôn & phát triển chủ đề (Thematic Phrase Evolution)
            p_idx = m // 4
            rel_tick = tk - p_idx * 64
            cur_phrase_focus = phrase_focus_map.get(p_idx, "FULL_DROP")
            src_orig_lane: Optional[int] = None
            mirror_target_lane: Optional[int] = None
            src_p = phrase_sim_map.get(p_idx)
            if src_p is not None and src_p in phrase_lane_memory and rel_tick in phrase_lane_memory[src_p]:
                src_orig_lane = phrase_lane_memory[src_p][rel_tick]
                mirror_target_lane = 4 - src_orig_lane
            elif p_idx % 2 == 1 and (p_idx - 1) in phrase_lane_memory and rel_tick in phrase_lane_memory[p_idx - 1]:
                src_orig_lane = phrase_lane_memory[p_idx - 1][rel_tick]
                mirror_target_lane = 4 - src_orig_lane

            # Cập nhật chính sách Dải BPM theo BPM CỤC BỘ của khuôn hiện tại (hỗ trợ bài Multi-BPM 80 -> 190 BPM!)
            gen_bpm_policy = gen_bar_policies[m] if m < len(gen_bar_policies) else gen_bar_policies[0]
            gen_band = gen_bpm_policy["band"]
            cap_16 = gen_bar_caps[m] if m < len(gen_bar_caps) else gen_bar_caps[0]

            # Chọn Motif ưu tiên: ngoài Drop (Intro/Verse/Ramp) đi chân đồng nhất chuẩn MIX;
            # chỉ khi vào PRE_DROP / CLIMAX (hoặc khuôn stream dày >= 10 nốt từ 22% bài khi user chọn Run/Twist trên bài ít CLIMAX!) mới bung skill đã chọn!
            is_dense_skill_ramp = (
                role == "RAMP"
                and (has_run or has_twist)
                and m >= max(8, int(total_measures * 0.22))
                and gen_bar_ev_counts.get(m, 0) >= 10
            )
            is_drop_zone = (role in ("CLIMAX", "PRE_DROP")) or is_dense_skill_ramp
            p_drop_ord = gen_drop_phrase_ord.get(p_idx, p_idx)
            motif_cycle = (p_drop_ord if is_drop_zone else p_idx) % 4
            if role == "CLIMAX" or is_dense_skill_ramp:
                if len(gen_ordered_sk) >= 2:
                    owner_sk_g = gen_ordered_sk[p_drop_ord % len(gen_ordered_sk)]
                    if owner_sk_g == SkillFocus.TWIST:
                        raw_m = "DEEP_TWIST"
                    elif owner_sk_g == SkillFocus.RUN_STAIR:
                        raw_m = "STAIRCASE"
                    elif owner_sk_g == SkillFocus.DRILL_JACK:
                        raw_m = "DRILL_FLOW"
                    elif owner_sk_g == SkillFocus.BRACKET_JUMP:
                        raw_m = "SMOOTH_TWIST" if (p_drop_ord % 2 == 0) else "CENTER_FLOW"
                    else:
                        raw_m = "SMOOTH_TWIST"
                else:
                    raw_m = sf_prof["motif_climax"][motif_cycle]
                if gen_bpm_policy["prefer_twist_motif"] and allow_twists and not has_drill and not has_twist and (motif_cycle % 2 == 1):
                    raw_m = "SMOOTH_TWIST"
                elif gen_band == BPMBandPolicy.HYPER_SPEED and raw_m in ("SMOOTH_TWIST", "DEEP_TWIST") and not has_twist:
                    raw_m = "CENTER_FLOW"
                phrase_motif = "STAIRCASE" if (raw_m in ("SMOOTH_TWIST", "DEEP_TWIST") and not allow_twists) else raw_m
            elif role == "PRE_DROP":
                if has_twist and allow_twists and not has_drill:
                    phrase_motif = "SMOOTH_TWIST"
                elif has_drill and not has_run:
                    phrase_motif = "DRILL_FLOW"
                else:
                    phrase_motif = "STAIRCASE"
            else:
                # Verse / Intro / Ramp / Cooldown luôn giữ chuẩn MIX trung tính!
                raw_m = SKILL_FOCUS_PROFILES[SkillFocus.MIX]["motif_ramp"][motif_cycle]
                if gen_bpm_policy["prefer_twist_motif"] and allow_twists and (motif_cycle == 2):
                    raw_m = "SMOOTH_TWIST"
                phrase_motif = "STAIRCASE" if (raw_m == "SMOOTH_TWIST" and not allow_twists) else raw_m

            # Kiểm tra tránh vượt trần 1/16 ở S8–S20 nếu bước này nối tiếp run 1/16 quá dài
            is_consec_16 = (tk - last_single_tick == 1)
            if ev_type == "TAP" and selected_meter <= 20 and is_consec_16 and (consec_16_singles + 1) >= cap_16:
                # Nhảy qua 1 nốt tạo nhịp thở 1/8 sạch sẽ -> đảm bảo 0 lỗi run_length!
                consec_16_singles = 0
                continue

            # Handle 3-panel drop slams with dedicated priority for acoustic chains over V2 single suggestions
            chosen_ok = False
            tr_row = ev.get("triple_row")
            is_acoustic_slam = bool(tr_row)
            if (
                tr_row is None
                and step_advisor.is_v2
                and ai_logp is not None
                and len(ai_logp) >= 32
                and selected_meter >= 16
                and not state.active_holds
                and ev_type in ("TAP", "JUMP", "BRACKET")
                and role in ("CLIMAX", "PRE_DROP", "RAMP")
                and bass_v >= 0.58
                and (tk - last_triple_emitted_tick) >= 6
                and v2_single_triples_used < max_v2_single_triples
            ):
                tr_probs = np.exp(ai_logp[26:32])
                best_tr_off = int(np.argmax(tr_probs))
                if float(tr_probs[best_tr_off]) >= 0.24 or float(np.sum(tr_probs)) >= 0.36:
                    tr_row = _AI_TRIPLE_ID_TO_ROW[26 + best_tr_off]
                    ev_type = "TRIPLE_SLAM"

            min_slam_gap = 2 if is_acoustic_slam else 4
            if ev_type == "TRIPLE_SLAM" and tr_row and (tk - last_triple_emitted_tick) >= min_slam_gap:
                if pending_hold_tails:
                    _flush_tails_up_to(tk)
                if beat not in event_map and not state.active_holds:
                    ok_tr, next_st, cost_tr, rsn_tr, l_tr, r_tr = FootSolver.solve_row_assignment(
                        state, tr_row, beat, timing_map, selected_meter, True
                    )
                    if ok_tr and next_st is not None:
                        event_map[beat] = tr_row
                        all_trace_events.append(FootTraceEvent(
                            beat=beat,
                            time_sec=cur_time,
                            row=tr_row,
                            left_assigned=l_tr,
                            right_assigned=r_tr,
                            active_holds=dict(next_st.active_holds),
                            orientation_before=state.body_facing.value,
                            orientation_after=next_st.body_facing.value,
                            transition_cost=cost_tr,
                            accumulated_load_after=next_st.load_tracker.accumulated_load,
                            movement_family="BRACKET_ACCENT",
                            pattern_name="DDC_TripleDropSlam",
                            notes_or_reasons=rsn_tr,
                        ))
                        state = next_st
                        prev_active = None
                        last_lane = 2
                        consec_same_lane = 0
                        consec_16_singles = 0
                        last_single_tick = -999
                        last_event_was_open_jump = False
                        last_emitted_tick = tk
                        last_triple_emitted_tick = tk
                        triple_emitted_cnt += 1
                        if not is_acoustic_slam:
                            v2_single_triples_used += 1
                        pattern_usage["DDC_TripleDropSlam"] = pattern_usage.get("DDC_TripleDropSlam", 0) + 1
                        _t_tr = _row_to_ai_tok(tr_row, step_advisor.vocab_size)
                        if _t_tr is not None:
                            ai_tok_hist.append(_t_tr)
                        chosen_ok = True

            # --- A00b. XỬ LÝ DOUBLE HOLD 2 CHÂN MỞ CÂU (02020 / 20002 / 20020 / 02002 kiểu I DON'T CARE!) ---
            if not chosen_ok and ev_type == "DOUBLE_HOLD" and ev.get("hold_end_tick") is not None and not state.active_holds:
                dh_end_tk = int(ev["hold_end_tick"])
                if max_safe_tick is not None:
                    dh_end_tk = min(dh_end_tk, max_safe_tick - 1)
                if dh_end_tk >= tk + 3 and beat not in event_map:
                    dh_cands = ["02020", "20002", "20020", "02002"]
                    # Xoay vòng dáng Hold đôi (ưu tiên 02020 2 đỏ & 20002 2 xanh) hoặc theo V2 Transformer nếu sẵn sàng
                    if step_advisor.is_v2 and ai_logp is not None and len(ai_logp) >= 36:
                        dh_cands.sort(key=lambda r_d: float(ai_logp[_AI_DHOLD_TO_ID[tuple(i for i, c in enumerate(r_d) if c == "2")]]), reverse=True)
                    else:
                        rot_s = double_hold_rot % 2
                        dh_cands = dh_cands[rot_s:] + dh_cands[:rot_s]
                    for row_dh in dh_cands:
                        ok_dh, next_st, cost_dh, rsn_dh, l_dh, r_dh = FootSolver.solve_row_assignment(
                            state, row_dh, beat, timing_map, selected_meter, False
                        )
                        if ok_dh and next_st is not None and l_dh and r_dh:
                            event_map[beat] = row_dh
                            for ln_d, ch_d in enumerate(row_dh):
                                if ch_d == "2":
                                    pending_hold_tails[ln_d] = dh_end_tk
                            all_trace_events.append(FootTraceEvent(
                                beat=beat,
                                time_sec=cur_time,
                                row=row_dh,
                                left_assigned=l_dh,
                                right_assigned=r_dh,
                                active_holds=dict(next_st.active_holds),
                                orientation_before=state.body_facing.value,
                                orientation_after=next_st.body_facing.value,
                                transition_cost=cost_dh,
                                accumulated_load_after=next_st.load_tracker.accumulated_load,
                                movement_family="DDC_HOLD",
                                pattern_name="DDC_DoubleHold",
                                notes_or_reasons=rsn_dh,
                            ))
                            state = next_st
                            prev_active = None
                            last_lane = r_dh[0]
                            consec_same_lane = 0
                            consec_16_singles = 0
                            last_single_tick = -999
                            last_event_was_open_jump = False
                            last_emitted_tick = tk
                            double_hold_rot += 1
                            hold_count_started += 1
                            pattern_usage["DDC_DoubleHold"] = pattern_usage.get("DDC_DoubleHold", 0) + 1
                            _t_dh = _row_to_ai_tok(row_dh, step_advisor.vocab_size)
                            if _t_dh is not None:
                                ai_tok_hist.append(_t_dh)
                            chosen_ok = True
                            break
                if not chosen_ok:
                    ev_type = "HOLD"

            # --- A0. XỬ LÝ HỆ MOTIF PHOENIX BOSS S18–S23 (DNA GGWANG - THE LAST REBELLION S23) ---
            px_info = ev.get("px_info")
            if not chosen_ok and ev_type == "PHOENIX_MOTIF" and px_info is not None:
                px_gid, px_sidx, px_tpl, px_tag, px_fam = px_info
                if px_gid not in px_group_aborted:
                    if px_sidx == 0:
                        if pending_hold_tails:
                            _flush_tails_up_to(tk)
                        if beat in event_map or state.active_holds:
                            px_group_aborted.add(px_gid)
                        else:
                            l_steps, r_steps = _PHOENIX_BOSS_TEMPLATES[px_tpl]
                            last_f_px = prev_active[0] if prev_active else None
                            # Nếu chân trước vừa là 'L' -> ưu tiên vế R-first để mở đầu bằng chân 'R' (0% Double-Step!);
                            # kiểm tra đúng chân mở đầu theo thiết kế template (l_steps -> 'L', r_steps -> 'R') để không bị đảo ngược chân!
                            cand_sides = [r_steps, l_steps] if last_f_px == "L" else [l_steps, r_steps]
                            picked_side = None
                            for side_try in cand_sides:
                                _, row0, _ = side_try[0]
                                n_p0 = sum(1 for c in row0 if c in ("1", "2"))
                                is_br0 = (n_p0 >= 2 and px_tpl != "JUMP_GALLOP")
                                ok0, st0, _, _, l0, r0 = FootSolver.solve_row_assignment(
                                    state, row0, beat, timing_map, selected_meter, is_br0
                                )
                                if ok0 and st0 is not None:
                                    ds0, jk0 = self._is_ds_violation(prev_active, l0, r0, cur_time, state, selected_meter)
                                    foot_match = (
                                        (px_tpl == "JUMP_GALLOP")
                                        or px_tpl.startswith("TRIPLE_SLAM_")
                                        or (side_try is l_steps and bool(l0) and not r0)
                                        or (side_try is r_steps and bool(r0) and not l0)
                                    )
                                    if not ds0 and not jk0 and foot_match:
                                        picked_side = side_try
                                        break
                            if picked_side is not None:
                                px_group_active_steps[px_gid] = picked_side
                            else:
                                px_group_aborted.add(px_gid)

                    if px_gid not in px_group_aborted and px_gid in px_group_active_steps:
                        seq_px = px_group_active_steps[px_gid]
                        if px_sidx < len(seq_px):
                            _, row_px, hold_dur_px = seq_px[px_sidx]
                            n_press_px = sum(1 for c in row_px if c in ("1", "2"))
                            is_br_px = (n_press_px >= 2 and px_tpl != "JUMP_GALLOP")
                            # Không mở Hold mới nếu vượt sát cuối bài
                            if hold_dur_px > 0 and max_safe_tick is not None and (tk + hold_dur_px) >= max_safe_tick:
                                row_px = row_px.replace("2", "1")
                                hold_dur_px = 0
                            ok_px, next_st, cost_px, rsn_px, l_px, r_px = FootSolver.solve_row_assignment(
                                state, row_px, beat, timing_map, selected_meter, is_br_px
                            )
                            is_ds_px = True
                            if ok_px and next_st is not None:
                                is_ds_px, is_jk_px = self._is_ds_violation(prev_active, l_px, r_px, cur_time, state, selected_meter)
                                if is_jk_px and not px_tpl.startswith("ANCHOR_HOLD_JACK_"):
                                    is_ds_px = True
                            if ok_px and next_st is not None and not is_ds_px:
                                event_map[beat] = row_px
                                if hold_dur_px > 0:
                                    for ln_h, ch_h in enumerate(row_px):
                                        if ch_h == "2":
                                            pending_hold_tails[ln_h] = tk + hold_dur_px
                                            last_hold_lane = ln_h
                                            recent_hold_lanes.append(ln_h)
                                            hold_count_started += 1
                                all_trace_events.append(FootTraceEvent(
                                    beat=beat,
                                    time_sec=cur_time,
                                    row=row_px,
                                    left_assigned=l_px,
                                    right_assigned=r_px,
                                    active_holds=dict(next_st.active_holds),
                                    orientation_before=state.body_facing.value,
                                    orientation_after=next_st.body_facing.value,
                                    transition_cost=cost_px,
                                    accumulated_load_after=next_st.load_tracker.accumulated_load,
                                    movement_family=px_fam,
                                    pattern_name=px_tag,
                                    notes_or_reasons=rsn_px,
                                ))
                                state = next_st
                                if l_px and not r_px:
                                    prev_active = ("L", set(l_px), cur_time)
                                elif r_px and not l_px:
                                    prev_active = ("R", set(r_px), cur_time)
                                else:
                                    prev_active = None
                                pressed_lns = [i for i, c in enumerate(row_px) if c in ("1", "2")]
                                if pressed_lns:
                                    prev_lane_before = last_lane
                                    last_lane = pressed_lns[-1] if r_px else pressed_lns[0]
                                    recent_lanes.append(last_lane)
                                consec_16_singles = 0
                                last_single_tick = -999
                                last_event_was_open_jump = False
                                last_emitted_tick = tk
                                pattern_usage[px_tag] = pattern_usage.get(px_tag, 0) + 1
                                _t_px = _row_to_ai_tok(row_px)
                                if _t_px is not None:
                                    ai_tok_hist.append(_t_px)
                                chosen_ok = True
                            else:
                                px_group_aborted.add(px_gid)
                if not chosen_ok:
                    ev_type = "TAP"

            # --- A. XỬ LÝ JUMP HOẶC 2-PANEL BRACKET ---
            if not chosen_ok and ev_type in ("JUMP", "BRACKET") and not state.active_holds:
                if ev_type == "BRACKET":
                    # Chọn chân bracket luân phiên so với chân vừa bước để tránh DS!
                    last_f = prev_active[0] if prev_active else None
                    if last_f == "L":
                        pair_pool = list(_RIGHT_BRACKETS) + list(_LEFT_BRACKETS)
                    elif last_f == "R":
                        pair_pool = list(_LEFT_BRACKETS) + list(_RIGHT_BRACKETS)
                    else:
                        pair_pool = list(_LEFT_BRACKETS) + list(_RIGHT_BRACKETS)
                    is_br_tag = True
                else:
                    # Jump 2 chân: ở WARMUP/COOLDOWN/ENDING (hoặc ngoài Drop S15+) chỉ dùng 4 cặp Jump 2 chân thuần
                    # để tuyệt đối KHÔNG phát sinh Bracket 1 chân trước khi vào Drop!
                    if selected_meter >= 15 and not is_drop_zone:
                        pair_pool = list(_PURE_TWO_FOOT_JUMPS)
                    elif selected_meter >= 15:
                        pair_pool = list(_PURE_TWO_FOOT_JUMPS) + [p for p in _ALL_JUMP_PAIRS if p not in _PURE_TWO_FOOT_JUMPS]
                    else:
                        pair_pool = list(_ALL_JUMP_PAIRS)
                    is_br_tag = False

                prev_ev_gap = (tk - last_emitted_tick) if last_emitted_tick >= 0 else 16
                next_ev_gap = (int(raw_events[ev_idx + 1]["tick"]) - tk) if (ev_idx + 1 < n_events) else 16
                in_fast_stream = (prev_ev_gap <= 2 or next_ev_gap <= 2)

                best_pair_choice = None
                for pair in pair_pool:
                    row_p = self._build_pair_row(pair[0], pair[1])
                    ok_p, next_st, cost_p, rsn_p, l_p, r_p = FootSolver.solve_row_assignment(
                        state, row_p, beat, timing_map, selected_meter, is_br_tag
                    )
                    if not ok_p or next_st is None:
                        continue
                    is_ds, is_jk = self._is_ds_violation(prev_active, l_p, r_p, cur_time, state, selected_meter)
                    if is_ds or is_jk:
                        continue
                    # Tránh kẹp 1-foot Bracket đè lên ô chân kia đang đứng (gây xoắn -150° rồi bật ngược 180° ngay bước sau!)
                    if len(l_p) > 1 and (set(l_p) & set(state.right_foot.occupied_lanes)):
                        continue
                    if len(r_p) > 1 and (set(r_p) & set(state.left_foot.occupied_lanes)):
                        continue
                    if self._would_over_twist(state, l_p, r_p, cur_time, selected_meter):
                        continue

                    sc = cost_p
                    # Chống lặp 1 kiểu Jump cố định (như hồi trước bị kẹt cứng 2 nút xanh (0,4))!
                    if pair in recent_jump_pairs:
                        rec_idx = list(recent_jump_pairs).index(pair)
                        sc += 4.5 + 1.2 * rec_idx
                    # Pad-friendly stream layering: prefer center-anchored jumps inside fast streams and avoid open jumpstream spam
                    if ev_type == "JUMP" and in_fast_stream:
                        if 2 in pair:
                            sc -= 1.8
                        elif (cur_time - last_open_jump_time) <= 1.25:
                            sc += 3.5
                    # Ưu tiên đối xứng cao độ: bass mạnh -> có 0/4/2, cao độ sáng -> có 1/3
                    if bass_v > high_v + 0.12 and (0 in pair or 4 in pair):
                        sc -= 0.7
                    elif high_v > bass_v + 0.12 and (1 in pair or 3 in pair):
                        sc -= 0.7
                    # Ưu tiên thuần 2 chân khi ev_type == "JUMP" để reset prev_active sạch sẽ
                    if ev_type == "JUMP" and l_p and r_p:
                        sc -= 1.2
                    # Điểm thưởng phân bố cặp 2 nút thật từ 48 bài PIU RISE + 4.783 chart Andamiro theo dải BPM
                    sc += get_bpm_band_pair_bonus(gen_band, selected_meter, pair)
                    if is_drop_zone and active_skills:
                        sc += get_rise_pair_bonus(active_skills, pair)
                    if ai_logp is not None and pair in _AI_PAIR_TO_ID:
                        sc -= 2.1 * float(ai_logp[_AI_PAIR_TO_ID[pair]])

                    if best_pair_choice is None or sc < best_pair_choice[0]:
                        best_pair_choice = (sc, pair, row_p, next_st, cost_p, rsn_p, l_p, r_p)

                if best_pair_choice is not None:
                    _, pair, row_p, next_st, cost_p, rsn_p, l_p, r_p = best_pair_choice
                    event_map[beat] = row_p
                    is_br_used = (len(l_p) > 1 or len(r_p) > 1)
                    pat_tag = "DDC_Bracket" if is_br_used else "DDC_Jump"
                    all_trace_events.append(FootTraceEvent(
                        beat=beat,
                        time_sec=cur_time,
                        row=row_p,
                        left_assigned=l_p,
                        right_assigned=r_p,
                        active_holds=dict(next_st.active_holds),
                        orientation_before=state.body_facing.value,
                        orientation_after=next_st.body_facing.value,
                        transition_cost=cost_p,
                        accumulated_load_after=next_st.load_tracker.accumulated_load,
                        movement_family="BRACKET_ACCENT" if is_br_used else "DDC_JUMP",
                        pattern_name=pat_tag,
                        notes_or_reasons=rsn_p,
                    ))
                    state = next_st
                    if l_p and not r_p:
                        prev_active = ("L", set(l_p), cur_time)
                    elif r_p and not l_p:
                        prev_active = ("R", set(r_p), cur_time)
                    else:
                        prev_active = None
                    recent_jump_pairs.append(pair)
                    last_lane = pair[1] if len(r_p) >= len(l_p) else pair[0]
                    consec_16_singles = 0
                    last_single_tick = -999
                    last_event_was_open_jump = (ev_type == "JUMP" and not is_br_used and 2 not in pair)
                    if last_event_was_open_jump:
                        last_open_jump_time = cur_time
                    last_emitted_tick = tk
                    pattern_usage[pat_tag] = pattern_usage.get(pat_tag, 0) + 1
                    _t_jp = _row_to_ai_tok(row_p)
                    if _t_jp is not None:
                        ai_tok_hist.append(_t_jp)
                    chosen_ok = True

            # --- A2. ĐẶC SẢN BRACKET TAP DƯỚI CÂY HOLD 1 NÚT (kiểu I DON'T CARE: ↙ hold + ⏹+↘ bracket, tối đa 1 lần/khuôn!) ---
            drop_brk_active = is_drop_zone and has_brk
            under_hold_min_m = 18 if (drop_brk_active or selected_meter >= 20) else 22
            under_hold_mod = (m % 3 == 1 or bass_v >= 0.56) if (drop_brk_active or selected_meter >= 20) else (m % 4 == 1)
            if (
                not chosen_ok
                and role not in ("WARMUP", "ENDING")
                and selected_meter >= under_hold_min_m
                and len(state.active_holds) == 1
                and 2 not in state.active_holds
                and ev_type != "HOLD"
                and not last_under_hold_was_bracket
                and m not in under_hold_brk_bars
                and under_hold_mod
                and (int(ev["in_bar"]) in (4, 8, 12) if (selected_meter >= 23 or drop_brk_active) else int(ev["in_bar"]) in (4, 12))
            ):
                hold_owners = set(state.active_holds.values())
                br_pool: List[Tuple[int, int]] = []
                if "L" in hold_owners and not state.right_foot.holding_lanes:
                    br_pool = [(2, 4), (2, 3)] if last_under_hold_bracket_pair != (2, 4) else [(2, 3), (2, 4)]
                elif "R" in hold_owners and not state.left_foot.holding_lanes:
                    br_pool = [(0, 2), (1, 2)] if last_under_hold_bracket_pair != (0, 2) else [(1, 2), (0, 2)]

                for br_pair in br_pool:
                    row_hb = self._build_pair_row(br_pair[0], br_pair[1])
                    ok_hb, next_st, cost_hb, rsn_hb, l_hb, r_hb = FootSolver.solve_row_assignment(
                        state, row_hb, beat, timing_map, selected_meter, True
                    )
                    if not ok_hb or next_st is None:
                        continue
                    is_ds, is_jk = self._is_ds_violation(prev_active, l_hb, r_hb, cur_time, state, selected_meter)
                    if is_ds or is_jk:
                        continue
                    event_map[beat] = row_hb
                    all_trace_events.append(FootTraceEvent(
                        beat=beat,
                        time_sec=cur_time,
                        row=row_hb,
                        left_assigned=l_hb,
                        right_assigned=r_hb,
                        active_holds=dict(next_st.active_holds),
                        orientation_before=state.body_facing.value,
                        orientation_after=next_st.body_facing.value,
                        transition_cost=cost_hb,
                        accumulated_load_after=next_st.load_tracker.accumulated_load,
                        movement_family="BRACKET_ACCENT",
                        pattern_name="DDC_HoldBracketTap",
                        notes_or_reasons=rsn_hb,
                    ))
                    state = next_st
                    if l_hb and not r_hb:
                        prev_active = ("L", set(l_hb), cur_time)
                    elif r_hb and not l_hb:
                        prev_active = ("R", set(r_hb), cur_time)
                    else:
                        prev_active = None
                    last_lane = br_pair[1] if r_hb else br_pair[0]
                    last_under_hold_was_bracket = True
                    last_under_hold_bracket_pair = br_pair
                    under_hold_brk_bars.add(m)
                    consec_16_singles = 0
                    last_single_tick = -999
                    last_event_was_open_jump = False
                    last_emitted_tick = tk
                    pattern_usage["DDC_HoldBracketTap"] = pattern_usage.get("DDC_HoldBracketTap", 0) + 1
                    chosen_ok = True
                    break

            if chosen_ok:
                if marathon_mode:
                    mar_guided_seq = []
                    mar_guided_pos = 0
                    mar_guided_half_key = (-1, -1)
                continue

            # --- B. XỬ LÝ SINGLE TAP HOẶC HOLD HEAD 1 NÚT ('1' / '2') ---
            is_hold = (ev_type == "HOLD" and ev["hold_end_tick"] is not None and not state.active_holds)
            char_use = "2" if is_hold else "1"
            center_ratio = (sum(1 for ln in recent_lanes if ln == 2) / len(recent_lanes)) if recent_lanes else 0.25

            # Select active single-stream flavor: balance Transformer V2 natural flow (~45-50%) with varied twists and moderate stairs
            stream_flavor = "ARC_FLOW"
            mar_active_skill = marathon_bar_skill.get(m) if marathon_mode else None
            mar_guided_lane: Optional[int] = None
            if mar_active_skill is not None and not is_hold:
                if mar_active_skill in ("RUN", "BRACKET", "LONGNOTE"):
                    phrase_motif = "MARATHON_RUN"
                    stream_flavor = "MARATHON_RUN"
                    mirror_target_lane = None
                    half_key = (m, 0 if int(ev["in_bar"]) < 8 else 1)
                    if half_key != mar_guided_half_key or mar_guided_pos >= len(mar_guided_seq):
                        # Pick next non-repeating Eurobeat/Gargoyle forward run matching exact L/R foot parity & zero seam stairs
                        need_foot = None
                        if prev_active is not None:
                            need_foot = "R" if prev_active[0] == "L" else "L"
                        best_seq = None
                        n_pool = len(_MARATHON_EURO_GARG_RUNS_16)
                        for offset_s in range(n_pool):
                            cand_s = _MARATHON_EURO_GARG_RUNS_16[(mar_seq_cursor + offset_s) % n_pool]
                            if cand_s in mar_recent_seqs:
                                continue
                            if cand_s[0] == last_lane:
                                continue
                            # Enforce exact 2-step foot parity (L in {0,1,2}, R in {2,3,4}) so body stays 0-deg FORWARD
                            if need_foot == "L":
                                if cand_s[0] not in (0, 1, 2) or cand_s[1] not in (2, 3, 4) or (cand_s[0] == 2 and cand_s[1] == 2):
                                    continue
                                if cand_s[0] in state.right_foot.occupied_lanes:
                                    continue
                            elif need_foot == "R":
                                if cand_s[0] not in (2, 3, 4) or cand_s[1] not in (0, 1, 2) or (cand_s[0] == 2 and cand_s[1] == 2):
                                    continue
                                if cand_s[0] in state.left_foot.occupied_lanes:
                                    continue
                            # Guard against 3-panel monotonic seam staircase across half-measure boundaries
                            if len(recent_lanes) >= 2:
                                seam4 = [recent_lanes[-2], recent_lanes[-1], cand_s[0], cand_s[1]]
                                s_mi = s_md = s_mm = 1
                                for s_k in range(1, 4):
                                    if seam4[s_k] > seam4[s_k - 1]:
                                        s_mi += 1
                                        s_md = 1
                                    elif seam4[s_k] < seam4[s_k - 1]:
                                        s_md += 1
                                        s_mi = 1
                                    else:
                                        s_mi = s_md = 1
                                    s_mm = max(s_mm, s_mi, s_md)
                                if s_mm >= 3:
                                    continue
                            best_seq = cand_s
                            mar_seq_cursor = (mar_seq_cursor + offset_s + 1) % n_pool
                            break
                        if best_seq is not None:
                            mar_guided_seq = list(best_seq)
                            mar_guided_pos = 0
                            mar_guided_half_key = half_key
                            mar_recent_seqs.append(best_seq)
                        else:
                            mar_guided_seq = []
                            mar_guided_pos = 0
                            mar_guided_half_key = half_key
                    if mar_guided_pos < len(mar_guided_seq):
                        mar_guided_lane = mar_guided_seq[mar_guided_pos]
                        mar_guided_pos += 1
                elif mar_active_skill == "STAIR":
                    phrase_motif = "STAIRCASE"
                    stream_flavor = "FULL_STAIR"
                elif mar_active_skill == "DRILL":
                    phrase_motif = "DRILL_FLOW"
                    stream_flavor = "ARC_FLOW"
                elif mar_active_skill == "TWIST":
                    phrase_motif = "MARATHON_TWIST"
                    stream_flavor = "MARATHON_TWIST"
                    mirror_target_lane = None
            elif not is_hold and selected_meter >= 14 and not strict_no_crossover and role in ("CLIMAX", "PRE_DROP", "RAMP"):
                flavor_slot = (m // 2) % 6
                if phrase_motif == "DEEP_TWIST" and allow_twists:
                    stream_flavor = ("DEEP_CROSS_TWIST", "CANDLE_TWIST", "BROKEN_STAIR", "DEEP_CROSS_TWIST", "ARC_FLOW", "FULL_STAIR")[flavor_slot]
                elif phrase_motif == "STAIRCASE":
                    if has_run and is_drop_zone:
                        stream_flavor = ("FULL_STAIR", "BROKEN_STAIR", "ARC_FLOW", "FULL_STAIR", "CANDLE_TWIST", "ARC_FLOW")[flavor_slot]
                    elif allow_twists:
                        stream_flavor = ("FULL_STAIR", "ARC_FLOW", "CANDLE_TWIST", "ARC_FLOW", "BROKEN_STAIR", "DEEP_CROSS_TWIST")[flavor_slot]
                    else:
                        stream_flavor = ("FULL_STAIR", "ARC_FLOW", "ARC_FLOW", "FULL_STAIR", "ARC_FLOW", "ARC_FLOW")[flavor_slot]
                elif phrase_motif == "SMOOTH_TWIST" and allow_twists:
                    stream_flavor = ("CANDLE_TWIST", "ARC_FLOW", "DEEP_CROSS_TWIST", "ARC_FLOW", "BROKEN_STAIR", "FULL_STAIR")[flavor_slot]
                elif phrase_motif == "CENTER_FLOW" and allow_twists and selected_meter >= 16:
                    stream_flavor = ("ARC_FLOW", "ARC_FLOW", "CANDLE_TWIST", "ARC_FLOW", "DEEP_CROSS_TWIST", "FULL_STAIR")[flavor_slot]
            elif not is_hold and selected_meter >= 12 and phrase_motif == "STAIRCASE" and (m % 2 == 0):
                stream_flavor = "FULL_STAIR"

            _broken_stair_trigrams = (
                (0, 1, 2), (1, 2, 4), (2, 4, 3), (4, 3, 2), (3, 2, 0), (2, 0, 1),
                (1, 0, 2), (0, 2, 4), (3, 4, 2), (4, 2, 0), (2, 4, 1), (2, 0, 3),
            )
            _candle_twist_trigrams = (
                (0, 1, 3), (1, 3, 2), (3, 2, 4), (4, 3, 1), (3, 1, 2), (1, 2, 0),
                (0, 2, 3), (2, 3, 4), (4, 2, 1), (2, 1, 0),
                (1, 2, 3), (3, 2, 1), (0, 3, 2), (4, 1, 2),
            )
            _deep_cross_trigrams = (
                (1, 2, 4), (2, 4, 3), (4, 3, 2), (3, 2, 0), (2, 0, 1),
                (0, 3, 2), (3, 2, 1), (2, 1, 4), (4, 1, 2), (1, 2, 3), (2, 3, 0),
                (1, 4, 2), (4, 2, 3), (3, 0, 2), (0, 1, 3), (4, 3, 1),
            )
            recent_list = list(recent_lanes)
            recent_3g_counts: Dict[Tuple[int, int, int], int] = {}
            recent_4g_counts: Dict[Tuple[int, int, int, int], int] = {}
            if len(recent_list) >= 3:
                w3 = recent_list[-24:]
                for idx_r in range(len(w3) - 2):
                    k3 = (w3[idx_r], w3[idx_r + 1], w3[idx_r + 2])
                    recent_3g_counts[k3] = recent_3g_counts.get(k3, 0) + 1
            if len(recent_list) >= 4:
                for idx_r in range(len(recent_list) - 3):
                    k4 = (recent_list[idx_r], recent_list[idx_r + 1], recent_list[idx_r + 2], recent_list[idx_r + 3])
                    recent_4g_counts[k4] = recent_4g_counts.get(k4, 0) + 1

            candidates_lane = []
            for lane in range(5):
                if lane in state.active_holds:
                    continue
                row_l = self._build_single_row(lane, char_use)
                ok_l, next_st, cost_l, rsn_l, l_l, r_l = FootSolver.solve_row_assignment(
                    state, row_l, beat, timing_map, selected_meter, False
                )
                if not ok_l or next_st is None:
                    continue

                if strict_no_crossover and next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                    continue

                is_ds, is_jk = self._is_ds_violation(prev_active, l_l, r_l, cur_time, state, selected_meter)
                if is_ds:
                    continue
                drop_drill_active = (is_drop_zone and has_drill) or (mar_active_skill == "DRILL")
                drop_run_active = (is_drop_zone and has_run) or (mar_active_skill == "STAIR")
                low_tech_jack_ok = (gen_band == BPMBandPolicy.LOW_TECH and is_drop_zone and selected_meter >= 18 and (is_mix or has_drill))
                timbre_repeat_ok = (
                    selected_meter >= 16
                    and not is_hold
                    and not state.active_holds
                    and phrase_motif != "DEEP_TWIST"
                    and sim_prev1_v >= 0.88
                    and (tk - last_single_tick) >= 2
                    and (prev_active is None or (cur_time - prev_active[2]) >= 0.285)
                    and consec_same_lane < 2
                )
                allow_safe_mini_jack = (
                    (
                        bool(gen_bpm_policy["allow_mini_jack"])
                        and (drop_drill_active or low_tech_jack_ok)
                        and not is_hold
                        and (tk - last_single_tick) >= 2
                        and (prev_active is None or (cur_time - prev_active[2]) >= 0.285)
                        and not (len(recent_lanes) >= 2 and recent_lanes[-1] == lane and recent_lanes[-2] == lane)
                    )
                    or timbre_repeat_ok
                )
                # Allow deliberate Boss Anchor-Hold 1-panel jacks on S21-S23 when the opposite foot anchors a hold
                boss_anchor_jack_ok = (
                    selected_meter >= 21
                    and not is_hold
                    and bool(state.active_holds)
                    and lane == last_lane
                    and consec_same_lane < 5
                    and (
                        (l_l and not r_l and "R" in state.active_holds.values())
                        or (r_l and not l_l and "L" in state.active_holds.values())
                    )
                )
                if (is_jk and not boss_anchor_jack_ok) or (lane == last_lane and (tk - last_single_tick) <= 2 and not allow_safe_mini_jack and not boss_anchor_jack_ok):
                    continue

                sc = cost_l
                if stream_flavor == "MARATHON_RUN":
                    # Dedicated Eurobeat/Gargoyle pure forward stamina run scorer:
                    # Strictly 0-deg FORWARD hips, zero 3/4/5-panel stairs, zero side-lock 0-1-0-1/3-4-3-4 traps.
                    is_fwd_next = (next_st.body_facing == BodyOrientation.FORWARD)
                    if mar_guided_lane is not None and lane == mar_guided_lane and is_fwd_next:
                        sc -= 16.0
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc += 34.0
                    elif next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE):
                        sc += 20.0
                    elif state.body_facing != BodyOrientation.FORWARD and is_fwd_next:
                        # Immediately snap hips back to 0-deg FORWARD after any Bracket/Stair/Side step
                        sc -= 14.0
                    if (last_lane, lane) in ((0, 1), (1, 0), (3, 4), (4, 3)):
                        sc += 18.0
                    if len(recent_list) >= 2:
                        if (recent_list[-2] < recent_list[-1] < lane) or (recent_list[-2] > recent_list[-1] > lane):
                            sc += 30.0
                    if len(recent_list) >= 3:
                        t3_m = recent_list[-3:]
                        if t3_m[0] == t3_m[2] and t3_m[0] != t3_m[1] and lane == t3_m[1]:
                            sc += 28.0
                    if len(recent_list) >= 4:
                        if len(set(recent_list[-4:] + [lane])) <= 2:
                            sc += 42.0
                    if lane == last_lane:
                        sc += 10.0
                    if lane == 2:
                        if center_ratio < 0.24:
                            sc -= 0.90
                        elif center_ratio > 0.34:
                            sc += 1.60
                    candidates_lane.append((sc, lane, row_l, next_st, cost_l, rsn_l, l_l, r_l))
                    continue
                if marathon_mode and mar_active_skill is None and not has_twist and next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                    sc += 8.0
                if ai_logp is not None:
                    ai_tid = (5 + lane) if is_hold else lane
                    if phrase_motif == "DEEP_TWIST" and not is_hold:
                        ai_w = 0.90
                    elif stream_flavor in ("FULL_STAIR", "BROKEN_STAIR", "CANDLE_TWIST", "DEEP_CROSS_TWIST") and not is_hold:
                        ai_w = 1.45
                    else:
                        ai_w = 2.25
                    sc -= ai_w * float(ai_logp[ai_tid])

                if lane == last_lane:
                    if boss_anchor_jack_ok:
                        sc -= 2.20
                    elif timbre_repeat_ok and (bass_v >= 0.42 or high_v >= 0.48 or sim_prev2_v >= 0.86):
                        sc -= (1.55 if consec_same_lane == 0 else 1.25)
                    elif allow_safe_mini_jack and bass_v >= 0.48 and int(ev["in_bar"]) % 4 == 0:
                        sc -= 1.35
                    else:
                        sc += 2.8
                elif last_repeat_chain_lane >= 0 and lane == (4 - last_repeat_chain_lane) and sim_prev1_v >= 0.82:
                    sc -= 1.85

                # Pitch-contour & frequency-band mapping: feet climb on rising melodies and descend on falling melodies
                if bass_v > high_v + 0.14:
                    if lane in (0, 2, 4):
                        sc -= 0.80
                    else:
                        sc += 0.35
                elif high_v > bass_v + 0.14:
                    if lane in (1, 3):
                        sc -= 0.80
                    else:
                        sc += 0.25

                if not is_hold:
                    y_cur = _lane_y_height[lane]
                    y_prev = _lane_y_height.get(last_lane, 0.5)
                    melodic_focus = cur_phrase_focus in ("VOCAL", "MELODY")
                    pitch_step_w = 1.95 if music_follow else (1.35 if melodic_focus else 0.95)
                    pitch_end_w = 1.15 if music_follow else (0.80 if melodic_focus else 0.55)
                    if pitch_delta >= (0.07 if (music_follow or melodic_focus) else 0.09):
                        if y_cur > y_prev:
                            sc -= pitch_step_w
                        elif y_cur < y_prev:
                            sc += (0.85 if music_follow else 0.45)
                    elif pitch_delta <= (-0.07 if (music_follow or melodic_focus) else -0.09):
                        if y_cur < y_prev:
                            sc -= pitch_step_w
                        elif y_cur > y_prev:
                            sc += (0.85 if music_follow else 0.45)
                    if pitch_v >= (0.68 if (music_follow or melodic_focus) else 0.72) and lane in (1, 3):
                        sc -= pitch_end_w
                    elif pitch_v <= (0.32 if (music_follow or melodic_focus) else 0.28) and (music_follow or bass_v >= 0.50) and lane in (0, 2, 4):
                        sc -= pitch_end_w

                # Prevent short-hold stance reset traps: avoid immediate forced crossover right after a brief hold
                if (
                    not is_hold
                    and 0 <= (tk - last_hold_tail_tick) <= 2
                    and 0 < last_hold_dur_ticks <= 4
                    and next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS)
                ):
                    sc += 5.5

                # Natural opening foot placement on first note or after long rest (>= 1 bar or >= 1.8s)
                is_fresh_entry = (
                    (not all_trace_events)
                    or (last_emitted_tick >= 0 and (tk - last_emitted_tick) >= 16)
                    or (state.previous_event_beat >= 0 and (cur_time - state.previous_event_time) >= 1.80)
                )
                if is_fresh_entry:
                    if lane in (0, 1) and r_l and not l_l:
                        sc += 18.0
                    elif lane in (3, 4) and l_l and not r_l:
                        sc += 18.0
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc += 14.0
                    elif ((lane in (0, 1) and l_l) or (lane in (3, 4) and r_l)) and next_st.body_facing == BodyOrientation.FORWARD:
                        sc -= 2.0

                # Post-open-jump anti-ambiguity: avoid ambiguous center tap or immediate crossover after open jumps
                if last_event_was_open_jump:
                    if lane == 2:
                        sc += 3.4
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc += 4.2
                    elif lane in (0, 1, 3, 4) and next_st.body_facing == BodyOrientation.FORWARD:
                        sc -= 2.2

                # Pillar 4: Thematic Phrase Evolution (echo motif first 62.5%, evolve turnaround final 37.5%)
                sc += ThematicPhraseEvolution.lane_evolution_bonus(
                    rel_tick=rel_tick,
                    lane=lane,
                    src_lane=src_orig_lane,
                    phrase_motif=phrase_motif,
                    stream_flavor=stream_flavor,
                    is_drop_zone=is_drop_zone,
                )

                drop_twist_active = is_drop_zone and has_twist
                if is_consec_16 and next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                    if drop_twist_active or stream_flavor in ("CANDLE_TWIST", "DEEP_CROSS_TWIST"):
                        sc += (-0.60 if gen_band in (BPMBandPolicy.LOW_TECH, BPMBandPolicy.MID_ARCADE) else (-0.40 if gen_band == BPMBandPolicy.HIGH_BOSS else 0.55))
                    else:
                        sc += float(gen_bpm_policy["twist_16_bias"])
                sc += get_bpm_band_trigram_bonus(gen_band, prev_lane_before, last_lane, lane)
                if is_drop_zone and active_skills:
                    sc += get_rise_trigram_bonus(active_skills, prev_lane_before, last_lane, lane)
                    if drop_drill_active and (is_consec_16 or (tk - last_single_tick) == 2) and lane == prev_lane_before:
                        sc += get_rise_drill_pair_bonus(active_skills, last_lane, lane)

                step_delta = lane - last_lane
                cand_3g = (prev_lane_before, last_lane, lane)

                # Motif family scoring: balanced stairs, broken stairs, candle twists, and deep crossovers
                just_did_stair = (
                    len(recent_list) >= 4
                    and (
                        tuple(recent_list[-4:]) in ((0, 1, 2, 3), (1, 2, 3, 4), (4, 3, 2, 1), (3, 2, 1, 0))
                    )
                )
                if stream_flavor == "FULL_STAIR":
                    stair_w = 4.15 if drop_run_active else (3.70 if selected_meter >= 18 else 3.35)
                    if just_did_stair and abs(step_delta) == 1:
                        # Avoid back-to-back stair ping-pong (0-1-2-3-4-3-2-1-0); transition into a twist or center break
                        sc += 2.20
                    elif step_delta == sweep_dir:
                        sc -= stair_w
                    elif (last_lane == 0 and lane == 1) or (last_lane == 4 and lane == 3):
                        sc -= (stair_w - 0.65)
                    elif abs(step_delta) == 1:
                        sc -= 1.45
                    if not just_did_stair and next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE) and abs(step_delta) == 1:
                        sc -= 1.15
                    if len(recent_list) >= 3 and lane not in recent_list[-3:]:
                        sc -= 0.90
                elif stream_flavor == "BROKEN_STAIR":
                    if cand_3g in _broken_stair_trigrams:
                        sc -= 3.85
                    if (prev_lane_before, last_lane) in ((0, 1), (1, 0), (3, 4), (4, 3)) and lane == 2:
                        sc -= 2.10
                    elif (prev_lane_before, last_lane) in ((1, 2), (0, 2)) and lane == 4:
                        sc -= 3.70
                    elif (prev_lane_before, last_lane) in ((3, 2), (4, 2)) and lane == 0:
                        sc -= 3.70
                    elif (prev_lane_before, last_lane) == (2, 4) and lane == 3:
                        sc -= 3.70
                    elif (prev_lane_before, last_lane) == (2, 0) and lane == 1:
                        sc -= 3.70
                    if next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE, BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc -= 1.85
                elif stream_flavor == "CANDLE_TWIST":
                    if cand_3g in _candle_twist_trigrams:
                        sc -= 4.65
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc -= 3.90
                    elif next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE):
                        sc -= 2.60
                    if lane == prev_lane_before:
                        sc += 3.20
                elif stream_flavor == "MARATHON_TWIST":
                    # Compact body twist for marathon: reward twists while banning 4-5 panel staircase sweeps
                    if len(recent_list) >= 3:
                        t_m = (recent_list[-3], recent_list[-2], recent_list[-1], lane)
                        if (t_m[0] < t_m[1] < t_m[2] < t_m[3]) or (t_m[0] > t_m[1] > t_m[2] > t_m[3]):
                            sc += 28.0
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc -= 5.20
                    elif next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE):
                        sc -= 2.80
                    if lane == prev_lane_before:
                        sc += 3.20
                elif stream_flavor == "DEEP_CROSS_TWIST" or phrase_motif == "DEEP_TWIST":
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        if state.body_facing in (BodyOrientation.FORWARD, BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE):
                            sc -= 6.10
                        else:
                            sc -= 4.00
                    elif next_st.body_facing in (BodyOrientation.LEFT_SIDE, BodyOrientation.RIGHT_SIDE):
                        sc -= (4.00 if state.body_facing == BodyOrientation.FORWARD else 3.10)
                    elif state.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        if lane == 2:
                            sc -= 2.60
                        elif lane in (0, 1, 3, 4) and lane != prev_lane_before:
                            sc -= 2.20
                    if cand_3g in _deep_cross_trigrams:
                        sc -= 2.80
                    if lane == prev_lane_before:
                        sc += 3.80
                elif phrase_motif == "DRILL_FLOW":
                    drill_lim = 8 if drop_drill_active else 5
                    drill_w = 2.05 if drop_drill_active else 1.05
                    if (is_consec_16 or (drop_drill_active and (tk - last_single_tick) == 2)) and lane == prev_lane_before and lane != last_lane:
                        recent_pair_cnt = sum(1 for ln in recent_list[-9:] if ln in (lane, last_lane))
                        if recent_pair_cnt < drill_lim:
                            sc -= drill_w
                        else:
                            sc += 1.90
                elif phrase_motif == "SMOOTH_TWIST":
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc -= 2.50
                    elif lane == 2 and last_lane in (0, 1, 3, 4):
                        sc -= 0.45
                else:
                    if lane == 2 and last_lane != 2:
                        sc -= 0.35
                    elif last_lane == 2 and lane in (0, 1, 3, 4):
                        sc -= 0.35

                # Center panel balance (~24-34%) and uniform pad usage
                if lane == 2:
                    if center_ratio < 0.22:
                        sc -= 0.80
                    elif center_ratio > 0.36:
                        sc += 1.45
                lane_freq = sum(1 for ln in recent_list[-16:] if ln == lane)
                sc += 0.22 * lane_freq

                # N-gram anti-repeat filter: break repetitive 3-note side3 clusters and 4-note zigzag loops
                if not drop_drill_active and not is_hold:
                    cnt_3g = recent_3g_counts.get(cand_3g, 0)
                    if cnt_3g >= 2:
                        sc += 2.85 * min(cnt_3g - 1, 3)
                    if len(recent_list) >= 3:
                        cand_4g = (recent_list[-3], prev_lane_before, last_lane, lane)
                        cnt_4g = recent_4g_counts.get(cand_4g, 0)
                        if cnt_4g >= 1:
                            sc += 4.30 * min(cnt_4g, 3)
                    # Break side-3 loops ({0,1,2} or {2,3,4}) early so streams flow across all 5 panels into stairs/twists
                    if len(recent_list) >= 3:
                        tail3 = recent_list[-3:]
                        if all(x in (0, 1, 2) for x in tail3) and lane in (0, 1, 2):
                            sc += (5.40 if (last_lane == 2 or len(set(tail3)) == 3) else 3.20)
                        elif all(x in (2, 3, 4) for x in tail3) and lane in (2, 3, 4):
                            sc += (5.40 if (last_lane == 2 or len(set(tail3)) == 3) else 3.20)

                if state.active_holds and not is_hold and lane == prev_lane_before:
                    sc += 3.5
                if not drop_drill_active:
                    if len(recent_list) >= 3:
                        t3 = recent_list[-3:]
                        if t3[0] == t3[2] and t3[0] != t3[1] and lane == t3[1]:
                            sc += (8.5 if phrase_motif in ("STAIRCASE", "DEEP_TWIST") else 5.2)
                    if len(recent_list) >= 4:
                        t4 = recent_list[-4:]
                        if lane == t4[-2] and len(set(t4)) <= 2:
                            sc += 12.0
                else:
                    if len(recent_list) >= 7:
                        tail_osc = recent_list[-7:]
                        if lane == tail_osc[-2] and len(set(tail_osc)) <= 2:
                            sc += 4.2

                # 7. Khi Hold Head: ưu tiên Red-Hold (UL/UR) hơn Blue-Hold (DL/DR) cho Center access + xoay đều 4 góc!
                if is_hold:
                    if (lane == 0 and r_l and not l_l) or (lane == 4 and l_l and not r_l):
                        continue
                    has_under_taps = (
                        ev.get("hold_end_tick") is not None
                        and (ev_idx + 1 < n_events)
                        and int(raw_events[ev_idx + 1]["tick"]) < int(ev["hold_end_tick"])
                    )
                    if has_under_taps or selected_meter >= 14:
                        if lane in (1, 3):
                            sc -= 1.45
                        elif lane in (0, 4):
                            sc += 1.65
                    if next_st.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                        sc += 2.2
                    if lane == last_hold_lane:
                        sc += 4.5
                    elif lane in recent_hold_lanes:
                        sc += 2.4
                    # Trên S22–S23 ưu tiên giữ Hold ở 4 góc (0,1,3,4) để chừa nút tâm (2) cho chân kia kẹp Bracket 2 nút!
                    if selected_meter >= 22 and lane == 2:
                        sc += 2.8
                    h_foot = "L" if (l_l and not r_l) else ("R" if (r_l and not l_l) else None)
                    if last_hold_foot is not None and h_foot == last_hold_foot:
                        sc += 2.8
                    elif last_hold_foot is not None and h_foot is not None and h_foot != last_hold_foot:
                        sc -= 1.1
                # 7b. Khi 1 chân đang giữ Bracket Hold 2 nút -> giữ chân tự do ở đúng 2 góc đối diện (không vắt chéo qua bàn chân đang kẹp Hold!)
                elif selected_meter >= 22 and len(state.left_foot.holding_lanes) >= 2 and lane in (0, 1):
                    sc += 8.0
                elif selected_meter >= 22 and len(state.right_foot.holding_lanes) >= 2 and lane in (3, 4):
                    sc += 8.0
                # 7c. Trên S22–S23 ngay sau cú Bracket 2 nút dưới Hold: ưu tiên dậm góc đối diện (2+4 -> 3, 2+3 -> 4, 0+2 -> 1, 1+2 -> 0) để đảo gót-mũi cực êm!
                elif selected_meter >= 22 and state.active_holds and last_under_hold_was_bracket and last_under_hold_bracket_pair is not None:
                    comp_map = {(2, 4): 3, (2, 3): 4, (0, 2): 1, (1, 2): 0}
                    if lane == comp_map.get(last_under_hold_bracket_pair):
                        sc -= 2.4
                    elif lane in last_under_hold_bracket_pair:
                        sc += 2.6

                # 8. Chống xoay hông đột ngột >= 145° trong 1/16 (OVER_TWIST), Wall Traps & quất hông chéo gắt ở BPM cao
                if self._would_over_twist(state, l_l, r_l, cur_time, selected_meter):
                    sc += 35.0
                if not drop_drill_active and not is_hold and cand_3g in _WALL_TRAP_TRIGRAMS:
                    sc += 14.0
                dt_step_cur = (cur_time - state.previous_event_time) if state.previous_event_beat >= 0 else 1.0
                if is_consec_16 and not drop_twist_active and dt_step_cur < 0.110:
                    if cand_3g in _UNHEALTHY_WHIP_TRIGRAMS:
                        sc += (18.0 if dt_step_cur < 0.090 else 12.0)
                    if (
                        dt_step_cur < 0.095
                        and (
                            (state.body_facing == BodyOrientation.LEFT_CROSS and next_st.body_facing == BodyOrientation.RIGHT_CROSS)
                            or (state.body_facing == BodyOrientation.RIGHT_CROSS and next_st.body_facing == BodyOrientation.LEFT_CROSS)
                        )
                    ):
                        sc += 10.0

                candidates_lane.append((sc, lane, row_l, next_st, cost_l, rsn_l, l_l, r_l))

            # Fallback mềm: nếu không tìm được Hold sạch, thử lại bằng TAP thường
            if not candidates_lane and is_hold:
                is_hold = False
                char_use = "1"
                for lane in range(5):
                    if lane in state.active_holds:
                        continue
                    row_l = self._build_single_row(lane, "1")
                    ok_l, next_st, cost_l, rsn_l, l_l, r_l = FootSolver.solve_row_assignment(
                        state, row_l, beat, timing_map, selected_meter, False
                    )
                    if not ok_l or next_st is None:
                        continue
                    is_ds, is_jk = self._is_ds_violation(prev_active, l_l, r_l, cur_time, state, selected_meter)
                    if not is_ds and not is_jk:
                        candidates_lane.append((cost_l, lane, row_l, next_st, cost_l, rsn_l, l_l, r_l))

            if not candidates_lane:
                # Bỏ qua tick xung đột cơ học cực đoan (giữ 0% DS tuyệt đối!)
                consec_16_singles = 0
                continue

            # Pillar 3: Receding-horizon Beam Search lookahead (4 steps) for contiguous tap runs
            chosen_tuple = None
            if (
                not is_hold
                and not marathon_mode
                and not state.active_holds
                and len(candidates_lane) >= 2
                and (ev_idx + 2) < n_events
            ):
                fut_taps: List[Dict[str, Any]] = []
                prev_b_lk = beat
                for lk_i in range(ev_idx + 1, min(n_events, ev_idx + 5)):
                    fev_c = raw_events[lk_i]
                    if str(fev_c.get("type", "TAP")) != "TAP" or fev_c.get("hold_end_tick") is not None:
                        break
                    fb_c = float(fev_c["beat"])
                    if (fb_c - prev_b_lk) > 1.05 or (fb_c - prev_b_lk) <= 0.0:
                        break
                    fut_taps.append(fev_c)
                    prev_b_lk = fb_c
                if len(fut_taps) >= 2:
                    chosen_tuple = SingleBeamPhrasePlanner.choose_best_lane_with_lookahead(
                        base_candidates=candidates_lane,
                        future_events=fut_taps,
                        timing_map=timing_map,
                        selected_meter=selected_meter,
                        strict_no_crossover=strict_no_crossover,
                        allow_twists=allow_twists,
                        drop_twist_active=(is_drop_zone and has_twist),
                        phrase_focus=cur_phrase_focus,
                        music_follow=music_follow,
                        is_ds_fn=self._is_ds_violation,
                        over_twist_fn=self._would_over_twist,
                        prev_lane_before=prev_lane_before,
                        last_lane=last_lane,
                        cur_time=cur_time,
                        beam_width=8,
                    )

            if chosen_tuple is None:
                candidates_lane.sort(key=lambda x: x[0])
                chosen_tuple = candidates_lane[0]
            _, lane, row_l, next_st, cost_l, rsn_l, l_l, r_l = chosen_tuple
            if marathon_mode and stream_flavor == "MARATHON_RUN" and mar_guided_lane is not None and lane != mar_guided_lane:
                mar_guided_seq = []
                mar_guided_pos = 0
                mar_guided_half_key = (-1, -1)

            event_map[beat] = row_l
            _t_sl = _row_to_ai_tok(row_l, step_advisor.vocab_size)
            if _t_sl is not None:
                ai_tok_hist.append(_t_sl)
            fam = "DDC_HOLD" if is_hold else f"DDC_{phrase_motif}"
            all_trace_events.append(FootTraceEvent(
                beat=beat,
                time_sec=cur_time,
                row=row_l,
                left_assigned=l_l,
                right_assigned=r_l,
                active_holds=dict(next_st.active_holds),
                orientation_before=state.body_facing.value,
                orientation_after=next_st.body_facing.value,
                transition_cost=cost_l,
                accumulated_load_after=next_st.load_tracker.accumulated_load,
                movement_family=fam,
                pattern_name=fam,
                notes_or_reasons=rsn_l,
            ))

            if is_hold and ev["hold_end_tick"] is not None:
                pending_hold_tails[lane] = int(ev["hold_end_tick"])
                pending_hold_heads[lane] = tk

            # Cập nhật trạng thái bước chân & đối xứng câu nhạc
            state = next_st
            if l_l and not r_l:
                prev_active = ("L", set(l_l), cur_time)
            elif r_l and not l_l:
                prev_active = ("R", set(r_l), cur_time)
            else:
                prev_active = None

            if lane != last_lane:
                if consec_same_lane >= 1:
                    last_repeat_chain_lane = last_lane
                else:
                    last_repeat_chain_lane = -1
                consec_same_lane = 0
                if lane == 4:
                    sweep_dir = -1
                elif lane == 0:
                    sweep_dir = 1
                else:
                    sweep_dir = 1 if lane > last_lane else -1
            else:
                consec_same_lane += 1

            prev_lane_before = last_lane
            last_lane = lane
            last_pitch_v = pitch_v
            recent_lanes.append(lane)
            last_event_was_open_jump = False
            last_emitted_tick = tk
            phrase_lane_memory.setdefault(p_idx, {})[rel_tick] = lane

            if is_hold:
                consec_16_singles = 0
                last_single_tick = -999
                last_hold_lane = lane
                recent_hold_lanes.append(lane)
                last_hold_foot = "L" if (l_l and not r_l) else ("R" if (r_l and not l_l) else last_hold_foot)
                hold_count_started += 1
                last_under_hold_was_bracket = False
                last_under_hold_bracket_pair = None
                pattern_usage["DDC_Hold"] = pattern_usage.get("DDC_Hold", 0) + 1
            else:
                last_under_hold_was_bracket = False
                if tk - last_single_tick == 1:
                    consec_16_singles += 1
                else:
                    consec_16_singles = 1
                last_single_tick = tk
                tag = f"DDC_{phrase_motif}" + ("_M" if (mirror_target_lane is not None and lane == mirror_target_lane) else "")
                pattern_usage[tag] = pattern_usage.get(tag, 0) + 1

        # Đóng toàn bộ Hold còn lại ở cuối bài!
        _flush_tails_up_to(10**9)

        # Tạo `all_measure_plans` đầy đủ để GimmickPlanner & TimelineViewer hoạt động trơn tru 100%
        all_measure_plans: Dict[int, MeasurePacingPlan] = {}
        for m in range(total_measures):
            role = measure_roles[m] if m < len(measure_roles) else "RAMP"
            drv = measure_drives[m] if m < len(measure_drives) else 0.5
            m_notes = sum(
                str(r).count("1") + str(r).count("2")
                for b, r in event_map.items()
                if m * 4.0 <= b < (m + 1) * 4.0
            )
            if m_notes == 0:
                slots = [("REST", 4.0)]
                style = "REST"
            elif m_notes <= 4:
                slots = [("1/4", 4.0)]
                style = "DDC_LYRICAL"
            elif m_notes <= 9:
                slots = [("1/8", 4.0)]
                style = "DDC_GROOVE"
            else:
                slots = [("1/16", 4.0)]
                style = "DDC_CLIMAX"
            all_measure_plans[m] = MeasurePacingPlan(
                role=role,
                effective_meter=selected_meter,
                energy_level=float(drv),
                slots=slots,
                categories=["DDC_Neural"],
                choreography_style=style,
            )

        ddc_stats = dict(pick_stats)
        ddc_stats["bpm_band"] = gen_band
        ddc_stats["skill_focus"] = sf_key
        ddc_stats["final_events"] = len(event_map)
        ddc_stats["jumps_and_brackets"] = (
            pattern_usage.get("DDC_Jump", 0)
            + pattern_usage.get("DDC_Bracket", 0)
            + pattern_usage.get("DDC_HoldBracketTap", 0)
            + pattern_usage.get("DDC_DualHoldBracket", 0)
            + pattern_usage.get("DDC_JumpGallop", 0)
            + pattern_usage.get("DDC_TripleDropSlam", 0)
        )
        ddc_stats["triple_drop_slams"] = pattern_usage.get("DDC_TripleDropSlam", 0)
        ddc_stats["bracket_drill_steps"] = pattern_usage.get("DDC_BracketDrill", 0)
        ddc_stats["bracket_stream_steps"] = pattern_usage.get("DDC_BracketStream", 0)
        ddc_stats["holds"] = (
            pattern_usage.get("DDC_Hold", 0)
            + pattern_usage.get("DDC_DoubleHold", 0)
            + pattern_usage.get("DDC_ImaginationHold", 0)
            + pattern_usage.get("DDC_CrossoverHoldWalk", 0)
            + (pattern_usage.get("DDC_DualHoldBracket", 0) // 3)
        )

        if log_fn:
            bd_txt = f" | BrkDrill={ddc_stats['bracket_drill_steps']}" if ddc_stats["bracket_drill_steps"] else ""
            bs_txt = f" | BrkStream={ddc_stats['bracket_stream_steps']}" if ddc_stats["bracket_stream_steps"] else ""
            ts_txt = f" | Triple3={ddc_stats['triple_drop_slams']}" if ddc_stats["triple_drop_slams"] else ""
            log_fn(
                f"[RHYTHM BEAT | {sf_prof['badge']}] Completed 5-panel choreography: {len(event_map)} event rows | "
                f"Jump/Bracket={ddc_stats['jumps_and_brackets']}{ts_txt}{bd_txt}{bs_txt} | Hold={ddc_stats['holds']}."
            )
        if progress_cb:
            progress_cb(79)

        return event_map, all_trace_events, all_measure_plans, pattern_usage, ddc_stats

    def generate_hybrid_calm_spans(
        self,
        audio_path: str,
        timing_map: PiecewiseTimingMap,
        total_measures: int,
        intro_skip_beats: float,
        last_active_measure: int,
        selected_meter: int,
        measure_roles: List[str],
        measure_drives: List[float],
        measure_rms: List[float],
        level_profiles: Dict[str, Any],
        detected_genre: Any,
        ddc_tick_grid: Optional[np.ndarray],
        calm_measures: Set[int],
        marathon_hold_walk: bool = False,
        strict_no_crossover: bool = False,
        measure_musical_ctx: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[int, Tuple[int, List[Tuple[float, str]]]]:
        """
        Sinh các đoạn nghỉ / mở bài / breakdown bám sát beat nhạc 100Hz bằng mạng DDC
        để ghép mượt vào chế độ Andamiro Pattern (đoạn nghỉ theo beat DDC, đoạn Drop dập khuôn Andamiro!).
        - `marathon_hold_walk=False`: Rải Tap + Hold ngân theo đúng đỉnh beat DDC của đoạn lắng.
        - `marathon_hold_walk=True`: Chuyển các đoạn nghỉ dài (>= 2 khuôn) thành chuỗi Hold đi chân chéo
          liên tục (`2 -> 3+2 -> 3+2 -> ... -> 3`) bám đúng nhịp DDC!
        Mọi cây Hold đều được đóng sạch tối thiểu 0.5 beat trước khi kết thúc đoạn nghỉ (0 Orphan Hold!).
        Trả về dict `{span_start_m: (span_end_m, [(beat, row), ...])}`.
        """
        if not self.is_ready or not calm_measures:
            return {}

        probs_100hz, peak_indices, duration_sec = self.predictor.predict_onset_curve(
            audio_path=audio_path,
            selected_meter=selected_meter,
        )
        slow_mask = self.predictor.detect_slow_measures(
            audio_path=audio_path,
            timing_map=timing_map,
            total_measures=total_measures,
            intro_skip_beats=intro_skip_beats,
        )
        # Chống nhận nhầm đoạn Half-Time Heavy Bass Drop (RMS cực to + Kick/Bass đập >= 0.72) thành đoạn nghỉ chậm!
        if slow_mask and measure_rms:
            act_r_sm = [float(r) for r in measure_rms if float(r) >= 0.12]
            med_r_sm = float(np.median(act_r_sm)) if act_r_sm else 0.45
            for m_sm in range(min(len(slow_mask), len(measure_rms))):
                if not slow_mask[m_sm]:
                    continue
                drv_sm = float(measure_drives[m_sm]) if m_sm < len(measure_drives) else 0.0
                rms_sm = float(measure_rms[m_sm])
                max_b_sm = (
                    float(np.max(ddc_tick_grid[m_sm * 16:min(len(ddc_tick_grid), (m_sm + 1) * 16), 1]))
                    if (ddc_tick_grid is not None and m_sm * 16 < len(ddc_tick_grid))
                    else 0.0
                )
                if rms_sm >= 0.90 * med_r_sm and max_b_sm >= 0.72 and drv_sm >= 0.58:
                    slow_mask[m_sm] = False
        selected_ticks, tick_probs, _, _ = self._pick_ddc_ticks(
            probs_100hz=probs_100hz,
            peak_indices=peak_indices,
            timing_map=timing_map,
            total_measures=total_measures,
            intro_skip_beats=intro_skip_beats,
            last_active_measure=last_active_measure,
            selected_meter=selected_meter,
            measure_roles=measure_roles,
            measure_drives=measure_drives,
            measure_rms=measure_rms,
            level_profiles=level_profiles,
            detected_genre=detected_genre,
            ddc_tick_grid=ddc_tick_grid,
            is_stamina_song=False,
            slow_mask=slow_mask,
            skill_focus="MIX",
            audio_duration_sec=duration_sec,
            measure_musical_ctx=measure_musical_ctx,
        )
        if not selected_ticks:
            return {}

        max_safe_tick = int(math.floor(timing_map.time_to_beat(max(1.0, float(duration_sec) - 0.35)) * 4.0))

        # Gom các khuôn nghỉ liên tiếp thành từng đoạn (span_start_m, span_end_m)
        sorted_calm = sorted(m for m in calm_measures if 0 <= m <= last_active_measure)
        spans: List[Tuple[int, int]] = []
        for m in sorted_calm:
            if spans and m == spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], m)
            else:
                spans.append((m, m))

        result: Dict[int, Tuple[int, List[Tuple[float, str]]]] = {}

        for s_m, e_m in spans:
            span_lo = s_m * 16
            span_hi = min((e_m + 1) * 16, max_safe_tick)
            if span_hi <= span_lo:
                continue
            raw_tks = [tk for tk in selected_ticks if span_lo <= tk < span_hi]
            if not raw_tks:
                continue

            span_len_bars = e_m - s_m + 1
            max_tail_tk = min(span_hi - 2, max_safe_tick - 1)
            is_ending_span = (e_m >= last_active_measure and span_len_bars <= 2)

            # Chế độ Marathon Hold-Walk (đi chân chéo Hold liên tục theo beat DDC!) cho các đoạn nghỉ >= 2 khuôn
            use_walk_chain = (
                marathon_hold_walk
                and not is_ending_span
                and span_len_bars >= 2
                and selected_meter >= 12
            )

            if use_walk_chain:
                min_sp = 2 if selected_meter >= 18 else (3 if selected_meter >= 14 else 4)
                walk_tks: List[int] = []
                last_k = -999
                for tk in raw_tks:
                    if tk - last_k >= min_sp:
                        walk_tks.append(tk)
                        last_k = tk
                # Đảm bảo tick cuối còn chỗ đóng đuôi '3' trước khi vào Drop
                walk_tks = [tk for tk in walk_tks if tk <= max_tail_tk - 2]
                if len(walk_tks) < 2:
                    use_walk_chain = False

            st = FootState()
            st.reset_initial(timing_map.beat_to_time(raw_tks[0] * 0.25))
            prev_act: Optional[Tuple[str, Set[int], float]] = None
            last_lane = 2
            recent_lns: deque = deque(maxlen=12)
            pending_tails: Dict[int, int] = {}
            span_map: Dict[float, str] = {}

            def _flush_span_tails(limit_tk: int) -> None:
                nonlocal st
                due = sorted([(etk, ln) for ln, etk in pending_tails.items() if etk <= limit_tk])
                grp: Dict[int, List[int]] = {}
                for etk, ln in due:
                    grp.setdefault(etk, []).append(ln)
                for etk in sorted(grp.keys()):
                    arr = ["0", "0", "0", "0", "0"]
                    for ln in grp[etk]:
                        arr[ln] = "3"
                        pending_tails.pop(ln, None)
                    rt = "".join(arr)
                    bt = etk * 0.25
                    ok_t, nst, _, _, _, _ = FootSolver.solve_row_assignment(
                        st, rt, bt, timing_map, selected_meter, False
                    )
                    if ok_t and nst is not None:
                        span_map[bt] = rt
                        st = nst

            if use_walk_chain:
                for i_w, tk in enumerate(walk_tks):
                    beat = tk * 0.25
                    cur_t = timing_map.beat_to_time(beat)
                    _flush_span_tails(tk - 1)
                    merge_t = [ln for ln, etk in pending_tails.items() if etk == tk]
                    next_tk = walk_tks[i_w + 1] if (i_w + 1 < len(walk_tks)) else min(tk + max(4, min_sp * 2), max_tail_tk)
                    end_tk = min(next_tk, tk + 12, max_tail_tk)
                    want_h = (end_tk >= tk + 2)
                    ch_use = "2" if want_h else "1"

                    cands = []
                    for ln in range(5):
                        if ln in merge_t:
                            continue
                        if any(ex_ln == ln for ex_ln in pending_tails if ex_ln not in merge_t):
                            continue
                        arr = ["0", "0", "0", "0", "0"]
                        for cl in merge_t:
                            arr[cl] = "3"
                        arr[ln] = ch_use
                        row_c = "".join(arr)
                        ok_c, nst, cost_c, _, l_c, r_c = FootSolver.solve_row_assignment(
                            st, row_c, beat, timing_map, selected_meter, False
                        )
                        if not ok_c or nst is None:
                            continue
                        if strict_no_crossover and nst.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                            continue
                        ds_c, jk_c = self._is_ds_violation(prev_act, l_c, r_c, cur_t, st, selected_meter)
                        if ds_c or jk_c:
                            continue
                        if self._would_over_twist(st, l_c, r_c, cur_t, selected_meter):
                            continue
                        sc = cost_c
                        if ln == last_lane:
                            sc += 4.0
                        # Khuyến khích vắt chéo chân mềm liên tục (Crossover Hold-Walk) trên cả 5 nút!
                        if not strict_no_crossover and nst.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                            sc -= 1.05
                        if ln == 2 and last_lane != 2:
                            sc -= 0.55
                        sc += 0.38 * sum(1 for x in recent_lns if x == ln)
                        if len(recent_lns) >= 3 and ln == list(recent_lns)[-2]:
                            sc += 1.6
                        cands.append((sc, ln, row_c, nst, l_c, r_c))

                    if cands:
                        cands.sort(key=lambda x: x[0])
                        _, ln, row_c, nst, l_c, r_c = cands[0]
                        for cl in merge_t:
                            pending_tails.pop(cl, None)
                        if want_h:
                            pending_tails[ln] = end_tk
                        span_map[beat] = row_c
                        st = nst
                        prev_act = ("L", set(l_c), cur_t) if (l_c and not r_c) else (("R", set(r_c), cur_t) if (r_c and not l_c) else None)
                        last_lane = ln
                        recent_lns.append(ln)
                    elif merge_t:
                        _flush_span_tails(tk)
                _flush_span_tails(10**9)
            else:
                # Bám beat DDC tự nhiên cho đoạn nghỉ / mở bài / kết bài của Andamiro thường
                for i_t, tk in enumerate(raw_tks):
                    beat = tk * 0.25
                    cur_t = timing_map.beat_to_time(beat)
                    _flush_span_tails(tk)
                    if beat in span_map:
                        continue
                    next_gap = (raw_tks[i_t + 1] - tk) if (i_t + 1 < len(raw_tks)) else max(4, max_tail_tk - tk + 1)
                    sust_v = 0.0
                    if ddc_tick_grid is not None and tk < len(ddc_tick_grid):
                        se = min(len(ddc_tick_grid), tk + max(1, min(next_gap, 12)))
                        sust_v = float(np.mean(ddc_tick_grid[tk:se, 3]))
                    bass_v = float(ddc_tick_grid[tk, 1]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.5
                    high_v = float(ddc_tick_grid[tk, 2]) if (ddc_tick_grid is not None and tk < len(ddc_tick_grid)) else 0.5

                    # Giữ Hold dài ngân đúng tiếng nhạc khi khoảng trống >= 5 tick (~1.25 beat) hoặc cuối bài
                    want_h = False
                    end_tk = tk
                    if not st.active_holds and (next_gap >= 5 or is_ending_span) and (sust_v >= 0.18 or next_gap >= 6 or is_ending_span):
                        cand_end = min(tk + min(next_gap - 2, 12), max_tail_tk)
                        if is_ending_span and i_t == len(raw_tks) - 1:
                            cand_end = min(tk + 8, max_tail_tk)
                        if cand_end >= tk + 3:
                            want_h = True
                            end_tk = cand_end

                    ch_use = "2" if want_h else "1"
                    cands = []
                    for ln in range(5):
                        if ln in st.active_holds:
                            continue
                        row_c = self._build_single_row(ln, ch_use)
                        ok_c, nst, cost_c, _, l_c, r_c = FootSolver.solve_row_assignment(
                            st, row_c, beat, timing_map, selected_meter, False
                        )
                        if not ok_c or nst is None:
                            continue
                        if strict_no_crossover and nst.body_facing in (BodyOrientation.LEFT_CROSS, BodyOrientation.RIGHT_CROSS):
                            continue
                        ds_c, jk_c = self._is_ds_violation(prev_act, l_c, r_c, cur_t, st, selected_meter)
                        if ds_c or jk_c:
                            continue
                        if self._would_over_twist(st, l_c, r_c, cur_t, selected_meter):
                            continue
                        sc = cost_c
                        if ln == last_lane:
                            sc += 3.0
                        if bass_v > high_v + 0.14 and ln in (0, 2, 4):
                            sc -= 0.85
                        elif high_v > bass_v + 0.14 and ln in (1, 3):
                            sc -= 0.85
                        sc += 0.28 * sum(1 for x in recent_lns if x == ln)
                        cands.append((sc, ln, row_c, nst, l_c, r_c))

                    if not cands and want_h:
                        want_h = False
                        for ln in range(5):
                            if ln in st.active_holds:
                                continue
                            row_c = self._build_single_row(ln, "1")
                            ok_c, nst, cost_c, _, l_c, r_c = FootSolver.solve_row_assignment(
                                st, row_c, beat, timing_map, selected_meter, False
                            )
                            if ok_c and nst is not None:
                                ds_c, jk_c = self._is_ds_violation(prev_act, l_c, r_c, cur_t, st, selected_meter)
                                if not ds_c and not jk_c:
                                    cands.append((cost_c, ln, row_c, nst, l_c, r_c))

                    if cands:
                        cands.sort(key=lambda x: x[0])
                        _, ln, row_c, nst, l_c, r_c = cands[0]
                        if want_h:
                            pending_tails[ln] = end_tk
                        span_map[beat] = row_c
                        st = nst
                        prev_act = ("L", set(l_c), cur_t) if (l_c and not r_c) else (("R", set(r_c), cur_t) if (r_c and not l_c) else None)
                        last_lane = ln
                        recent_lns.append(ln)
                _flush_span_tails(10**9)

            if span_map:
                result[s_m] = (e_m, sorted(span_map.items(), key=lambda x: x[0]))

        return result
