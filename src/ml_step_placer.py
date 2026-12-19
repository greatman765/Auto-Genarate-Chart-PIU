import os
from typing import Any, Dict, Optional, Tuple
import numpy as np
import librosa

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
import torch.nn as nn

torch.set_num_threads(4)


class MicroStepPlacerNet(nn.Module):
    """
    Mạng cảm nhạc siêu nhẹ (Conv1D + BiGRU, ~32K tham số) tối ưu riêng cho CPU laptop.
    Dự đoán xác suất tại từng vạch nhịp 1/16:
      - kênh 0: p_note (có nốt Tap / Hold head tại vạch 1/16 này)
      - kênh 1: p_hold (đang giữ hoặc bắt đầu nốt Hold ngân)
      - kênh 2: p_jump (cú nhấn mạnh Jump / Bracket >= 2 nút)
    """
    def __init__(self, in_features: int = 19, hidden_dim: int = 48):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = x.transpose(1, 2)          # (B, F, T)
        h = self.conv(h).transpose(1, 2)  # (B, T, H)
        h, _ = self.gru(h)             # (B, T, 2H)
        return self.head(h)            # (B, T, 3) logits


class MultiStepPlacerNet(nn.Module):
    """Phiên bản đa đầu ra của MicroStepPlacerNet (Giai đoạn 5).

    Giữ NGUYÊN tên module ``conv`` / ``gru`` / ``head`` và kiến trúc 19 -> 48 ->
    BiGRU(48) -> 96 -> 48 -> 3 để checkpoint legacy nạp được bằng strict=False.

    Ba aux head dùng chung representation 96 chiều sau GRU:
      - panel_head: 5 panel Single (7, 9, 5, 1, 3 = lane 0..4), multi-label.
      - foot_head : 2 chân L/R, multi-label (bracket có thể bật cả 2).
      - dir_head  : 3 class hướng Run (0=MIXED, 1=FORWARD, 2=REVERSE).
    """
    def __init__(self, in_features: int = 19, hidden_dim: int = 48):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, 3)
        )
        self.panel_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, 5)
        )
        self.foot_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, 2)
        )
        self.dir_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 48),
            nn.GELU(),
            nn.Linear(48, 3)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = x.transpose(1, 2)              # (B, F, T)
        h = self.conv(h).transpose(1, 2)    # (B, T, H)
        h, _ = self.gru(h)                  # (B, T, 2H)
        return {
            "grid": self.head(h),           # (B, T, 3)  logits
            "panel": self.panel_head(h),    # (B, T, 5)  logits
            "foot": self.foot_head(h),      # (B, T, 2)  logits
            "dir": self.dir_head(h),        # (B, T, 3)  logits
        }


def extract_song_acoustic_grid(
    audio_path: str,
    timing_map,
    sr: int = 16000,
    hop_length: int = 256
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Trích xuất 11 đặc trưng âm thanh đa dải tần (Kick / Bass / Mid-Snare / Hi-hat + Flux + Contrast)
    khóa cứng vào từng vạch lưới 1/16 theo thời gian thực qua timing_map.beat_to_time().
    Trả về: (acoustic_feats [N_16th, 11], sec_per_16th [N_16th], duration_sec)
    """
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    duration = float(len(y)) / float(sr)
    total_beats = max(4.0, timing_map.time_to_beat(duration))
    n_16th = int(np.ceil(total_beats * 4.0))

    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=hop_length,
        n_mels=32, fmin=30.0, fmax=8000.0
    )
    log_S = np.log1p(10.0 * S)
    scale = float(np.percentile(log_S, 99)) if log_S.size > 0 else 1.0
    log_S = log_S / max(scale, 1e-6)

    pos_diff = np.maximum(0.0, np.diff(log_S, axis=1, prepend=log_S[:, :1]))
    flux_scale = float(np.percentile(pos_diff, 99.5)) if pos_diff.size > 0 else 1.0
    pos_diff = np.clip(pos_diff / max(flux_scale, 1e-6), 0.0, 2.0)

    # 4 dải tần: Kick (0:6), Bass (6:14), Mid/Snare/Lead (14:24), High/Hat (24:32)
    bands = [(0, 6), (6, 14), (14, 24), (24, 32)]
    band_energy = np.stack([np.mean(log_S[a:b, :], axis=0) for a, b in bands], axis=0)  # (4, F)
    band_flux = np.stack([np.mean(pos_diff[a:b, :], axis=0) for a, b in bands], axis=0)  # (4, F)
    total_flux = np.mean(band_flux, axis=0)
    total_rms = np.mean(band_energy, axis=0)

    frame_rate = float(sr) / float(hop_length)
    n_frames = log_S.shape[1]

    beats = np.arange(n_16th + 1, dtype=np.float64) * 0.25
    times = np.array([timing_map.beat_to_time(float(b)) for b in beats], dtype=np.float64)
    sec_per_16th = np.clip(np.diff(times), 0.02, 1.0).astype(np.float32)

    acoustic = np.zeros((n_16th, 11), dtype=np.float32)
    for i in range(n_16th):
        fc = int(round(times[i] * frame_rate))
        if fc < 0 or fc >= n_frames:
            continue
        f0 = max(0, fc - 1)
        f1 = min(n_frames, fc + 2)
        # 0..3: Peak transient flux ngay tại vạch 1/16 ở 4 dải tần
        acoustic[i, 0:4] = np.max(band_flux[:, f0:f1], axis=1)
        # 4..7: Năng lượng duy trì ở 4 dải tần
        acoustic[i, 4:8] = np.mean(band_energy[:, f0:f1], axis=1)
        # 8: Tổng flux cục bộ tại vạch
        acoustic[i, 8] = float(np.max(total_flux[f0:f1]))

    # 9..10: Bối cảnh khuôn nhạc (Measure RMS & Contrast của vạch 1/16 so với trung bình khuôn)
    n_measures = int(np.ceil(n_16th / 16.0))
    for m in range(n_measures):
        s_i = m * 16
        e_i = min(n_16th, (m + 1) * 16)
        m_rms = float(np.mean(acoustic[s_i:e_i, 4:8]))
        m_flux_mean = float(np.mean(acoustic[s_i:e_i, 8]))
        acoustic[s_i:e_i, 9] = m_rms
        acoustic[s_i:e_i, 10] = acoustic[s_i:e_i, 8] - m_flux_mean

    return acoustic, sec_per_16th, duration


def build_conditioned_tensor(
    acoustic: np.ndarray,
    sec_per_16th: np.ndarray,
    target_meter: int
) -> np.ndarray:
    """
    Ghép 11 đặc trưng âm thanh với 8 đặc trưng nhịp/độ khó/tiến trình bài nhạc -> [N_16th, 19].
    """
    n_16th = acoustic.shape[0]
    cond = np.zeros((n_16th, 8), dtype=np.float32)
    idx = np.arange(n_16th)

    # Pha phách trong khuôn 16 vạch
    cond[:, 0] = (idx % 16 == 0).astype(np.float32)  # Đầu khuôn (Downbeat)
    cond[:, 1] = (idx % 4 == 0).astype(np.float32)   # Phách chính 1/4
    cond[:, 2] = (idx % 2 == 0).astype(np.float32)   # Phách 1/8
    cond[:, 3] = (idx % 2 == 1).astype(np.float32)   # Phách lẻ 1/16

    # Cấp độ S10..S23 chuẩn hóa
    cond[:, 4] = float(np.clip((target_meter - 10.0) / 13.0, 0.0, 1.0))

    # Tốc độ thực tế của vạch 1/16 (chuẩn hóa quanh 0.075s = 200 BPM)
    cond[:, 5] = np.clip(sec_per_16th / 0.10, 0.2, 3.0)

    # Vị trí tiến trình bài nhạc (0.0 -> 1.0) & đường cong cao trào gần cuối (~0.75)
    prog = idx.astype(np.float32) / float(max(1, n_16th - 1))
    cond[:, 6] = prog
    cond[:, 7] = np.exp(-0.5 * ((prog - 0.76) / 0.14) ** 2).astype(np.float32)

    return np.concatenate([acoustic, cond], axis=1)


class MLStepPlacer:
    """Wrapper dùng chung cho legacy grid-prob net và multi-head guidance net.

    QUAN TRỌNG (regression Giai đoạn 4): ``predict_grid_probabilities`` vẫn dùng
    CHÍNH XÁC ``self.net = MicroStepPlacerNet`` nạp từ ``step_placer_micro.pt``.
    ``MultiStepPlacerNet`` chỉ bổ sung panel/foot/dir, KHÔNG thay thế grid probs
    mà pattern_selector.py / section_planner.py đang tiêu thụ.
    """
    DEFAULT_MODEL_PATH = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "assets", "models", "step_placer_micro.pt")
    )
    MULTI_MODEL_PATH = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "assets", "models", "step_placer_multi.pt")
    )

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        # --- legacy path: giữ nguyên hành vi Giai đoạn 4 (strict load) ---
        self.net: Optional[MicroStepPlacerNet] = None
        self.model: Optional[MicroStepPlacerNet] = None  # alias, tương thích mã cũ
        if os.path.exists(self.model_path):
            net = MicroStepPlacerNet(in_features=19, hidden_dim=48)
            state = torch.load(self.model_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model_state"])
            net.eval()
            self.net = net
            self.model = net

        # --- multi path: chỉ phục vụ aux heads, không đụng grid probs ---
        self.multi_net: Optional[MultiStepPlacerNet] = None
        self.is_multi: bool = False
        if os.path.exists(self.MULTI_MODEL_PATH):
            try:
                state = torch.load(
                    self.MULTI_MODEL_PATH, map_location="cpu", weights_only=True
                )
                sd = state.get("model_state", state) if isinstance(state, dict) else state
                multi = MultiStepPlacerNet(in_features=19, hidden_dim=48)
                multi.load_state_dict(sd, strict=False)
                multi.eval()
                has_aux = any(k.startswith(("panel_head.", "foot_head.", "dir_head.")) for k in sd)
                declared_multi = isinstance(state, dict) and state.get("head") == "multi_v1"
                if has_aux or declared_multi:
                    self.multi_net = multi
                    self.is_multi = True
            except Exception:
                self.multi_net = None
                self.is_multi = False

        self._feature_cache: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def _features(
        self,
        audio_path: str,
        timing_map,
        target_meter: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Trích đặc trưng 1/16 và cache theo timing-map nội dung (không dùng id())."""
        key = (
            os.path.abspath(audio_path),
            float(getattr(timing_map, "offset", 0.0)),
            tuple(
                (float(p.beat), float(p.bpm))
                for p in getattr(timing_map, "points", ())
            ),
            int(target_meter),
        )
        cached = self._feature_cache.get(key)
        if cached is not None:
            return cached

        acoustic, sec_per_16th, _ = extract_song_acoustic_grid(audio_path, timing_map)
        x_np = build_conditioned_tensor(acoustic, sec_per_16th, target_meter)
        result = (acoustic, x_np)
        self._feature_cache[key] = result
        return result

    def predict_grid_probabilities(
        self,
        audio_path: str,
        timing_map,
        target_meter: int
    ) -> Optional[np.ndarray]:
        """
        Dự đoán ma trận xác suất [N_16th, 3] = (p_note, p_hold, p_jump) cho toàn bộ bài nhạc.
        GIỮ NGUYÊNLOGIC Giai đoạn 4: chỉ khác chỗ lấy features từ cache (tensor y hệt).
        """
        if self.model is None:
            return None

        _, x_np = self._features(audio_path, timing_map, target_meter)
        with torch.no_grad():
            x_t = torch.from_numpy(x_np).unsqueeze(0)  # (1, T, 19)
            logits = self.model(x_t).squeeze(0)        # (T, 3)
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    def predict_step_guidance(
        self,
        audio_path: str,
        timing_map,
        target_meter: int
    ) -> Optional[Dict[str, Any]]:
        """Trả grid probs legacy + xác suất panel/foot/dir và gợi ý hướng Run.

        - ``grid_probs``  : (N, 3)  = ``predict_grid_probabilities`` (legacy, bit-identical).
        - ``panel_probs`` : (N, 5)  sigmoid, hoặc None nếu chưa có model multi.
        - ``foot_probs``  : (N, 2)  sigmoid, hoặc None.
        - ``dir_probs``   : (N, 3)  softmax, hoặc None.
        - ``stream_hints``: {measure_idx: {"dir": 0|1|2, "confidence": 0..1,
          "label": "MIXED"|"FORWARD"|"REVERSE"}}.

        ``confidence`` là **độ lệch tương đối giữa 2 class hướng**
        ``max(p1,p2)/(p1+p2+1e-6)`` (0.5..1.0), KHÔNG phải xác suất tuyệt đối:
        model smoke có p1,p2 ~0.28 nên xác suất tuyệt đối bao giờ cũng < 0.55.
        Hướng được chọn khi class này lớn hơn class kia tối thiểu 5% (ratio 1.05),
        ngược lại MIXED.
        """
        grid_probs = self.predict_grid_probabilities(audio_path, timing_map, target_meter)
        if grid_probs is None:
            return None

        result: Dict[str, Any] = {
            "grid_probs": grid_probs,
            "panel_probs": None,
            "foot_probs": None,
            "dir_probs": None,
            "stream_hints": {},
        }
        if not self.is_multi or self.multi_net is None:
            return result

        _, x_np = self._features(audio_path, timing_map, target_meter)
        with torch.no_grad():
            x_t = torch.from_numpy(x_np).unsqueeze(0)  # (1, T, 19)
            out = self.multi_net(x_t)
            result["panel_probs"] = torch.sigmoid(out["panel"]).squeeze(0).cpu().numpy()
            result["foot_probs"] = torch.sigmoid(out["foot"]).squeeze(0).cpu().numpy()
            result["dir_probs"] = torch.softmax(out["dir"], dim=-1).squeeze(0).cpu().numpy()

        dir_probs = result["dir_probs"]
        hints: Dict[int, Dict[str, Any]] = {}
        for m in range(dir_probs.shape[0] // 16):
            seg = dir_probs[m * 16:(m + 1) * 16]       # đúng 16 tick của measure
            p1 = float(seg[:, 1].mean())               # FORWARD
            p2 = float(seg[:, 2].mean())               # REVERSE
            confidence = max(p1, p2) / (p1 + p2 + 1e-6)  # độ lệch tương đối, 0.5..1.0
            if p1 > p2 * 1.05:
                cls = 1
            elif p2 > p1 * 1.05:
                cls = 2
            else:
                cls = 0
            label = {0: "MIXED", 1: "FORWARD", 2: "REVERSE"}[cls]
            hints[m] = {"dir": cls, "confidence": confidence, "label": label}
        result["stream_hints"] = hints
        return result
