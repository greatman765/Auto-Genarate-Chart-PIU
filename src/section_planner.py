from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from src.genre_manager import MusicGenre, KPopLayoutPolicy, ChillLayoutPolicy


@dataclass
class MeasurePacingPlan:
    role: str
    effective_meter: int
    energy_level: float
    slots: List[Tuple[str, float]]  # List of (preferred_grid, duration_beats)
    categories: List[str]
    choreography_style: str = "CALL_AND_RESPONSE_MIRROR"

@dataclass
class SectionBlock:
    index: int
    start_beat: float
    end_beat: float
    duration_beats: float
    role: str
    energy: float
    onset_density: float

class SectionPlanner:
    def __init__(self, block_size_beats: float = 16.0):
        self.block_size = block_size_beats

    def plan_sections(self, total_beats: float, intro_skip_beats: float, timing_map, audio_features) -> List[SectionBlock]:
        blocks = []
        num_blocks = int(np.ceil(total_beats / self.block_size))

        for i in range(num_blocks):
            s_beat = i * self.block_size
            e_beat = min((i + 1) * self.block_size, total_beats)

            t_start = timing_map.beat_to_time(s_beat)
            t_end = timing_map.beat_to_time(e_beat)

            f_start = int(t_start * (audio_features.sr / audio_features.hop_length))
            f_end = int(t_end * (audio_features.sr / audio_features.hop_length))

            f_start = max(0, min(f_start, len(audio_features.rms_profile) - 1))
            f_end = max(f_start + 1, min(f_end, len(audio_features.rms_profile)))

            mean_rms = float(np.mean(audio_features.rms_profile[f_start:f_end]))
            onset_arr = getattr(audio_features, "onset_profile", None)
            if onset_arr is None:
                onset_arr = getattr(audio_features, "onset_activation", None)
            if onset_arr is None:
                onset_arr = np.zeros_like(audio_features.rms_profile)
            mean_onset = float(np.mean(onset_arr[f_start:f_end]))

            if s_beat < intro_skip_beats:
                role = "intro"
            elif i == num_blocks - 1 and mean_rms < 0.15:
                role = "outro"
            elif mean_rms < 0.12:
                role = "break"
            elif mean_rms < 0.25:
                role = "recovery"
            elif mean_rms > 0.65:
                role = "chorus"
            elif mean_onset > 0.40 and mean_rms > 0.40:
                role = "build"
            else:
                role = "verse"

            blocks.append(SectionBlock(
                index=i,
                start_beat=s_beat,
                end_beat=e_beat,
                duration_beats=e_beat - s_beat,
                role=role,
                energy=mean_rms,
                onset_density=mean_onset
            ))

        return blocks

    @staticmethod
    def find_last_active_measure(
        measure_drives: List[float],
        measure_rms: List[float],
    ) -> int:
        """Tìm chỉ số measure cuối cùng còn nhịp nhạc thực sự (loại bỏ đuôi fade-out/im lặng cuối bài)."""
        n = min(len(measure_drives), len(measure_rms))
        if n == 0:
            return 0
        for m in range(n - 1, -1, -1):
            if float(measure_drives[m]) >= 0.22 and float(measure_rms[m]) >= 0.22:
                return m
        return max(0, n - 1)

    @staticmethod
    def detect_measure_roles(
        measure_drives: List[float],
        measure_rms: List[float],
        total_measures: int,
        timing_map=None,
        phrase_flux: Optional[List[float]] = None,
        is_stamina_song: Optional[bool] = None
    ) -> List[str]:
        """Nhận diện build/drop theo câu 4 khuôn thay vì mốc progress cứng.

        ``phrase_flux[p]`` là onset/flux trung bình của câu p (GUI truyền từ
        ``audio_features.onset_profile``). Khi không có flux thật, dùng drive
        làm proxy nên hàm vẫn chạy độc lập.
        """
        total_measures = max(0, int(total_measures))
        if total_measures == 0:
            return []

        drives = [float(measure_drives[i]) if i < len(measure_drives) else 0.0
                  for i in range(total_measures)]
        rms_vals = [float(measure_rms[i]) if i < len(measure_rms) else 0.0
                    for i in range(total_measures)]
        n_phrases = (total_measures + 3) // 4

        p_drive: List[float] = []
        p_rms: List[float] = []
        p_flux: List[float] = []
        for p in range(n_phrases):
            idxs = list(range(4 * p, min(4 * p + 4, total_measures)))
            d = float(np.mean([drives[m] for m in idxs])) if idxs else 0.0
            r = float(np.mean([rms_vals[m] for m in idxs])) if idxs else 0.0
            if phrase_flux is not None and p < len(phrase_flux):
                f = float(phrase_flux[p])
            else:
                f = d  # proxy khi không có onset flux thật
            p_drive.append(d)
            p_rms.append(r)
            p_flux.append(f)

        active_p_rms = [r for r in p_rms if r >= 0.15]
        rms_p30 = float(np.percentile(active_p_rms, 30)) if active_p_rms else 0.30
        rms_p50 = float(np.percentile(active_p_rms, 50)) if active_p_rms else 0.40
        rms_p75 = float(np.percentile(active_p_rms, 75)) if active_p_rms else 0.55
        rms_spread = rms_p75 - rms_p50
        active_p_drv = [d for d in p_drive if d >= 0.15]
        drv_p30 = float(np.percentile(active_p_drv, 30)) if active_p_drv else 0.45
        drv_p55 = float(np.percentile(active_p_drv, 55)) if active_p_drv else 0.68

        phrase_roles: List[str] = []
        last_drop_drive: Optional[float] = None
        for p in range(n_phrases):
            drive = p_drive[p]
            flux = p_flux[p]
            prev_flux = p_flux[p - 1] if p > 0 else flux
            flux_slope = flux - prev_flux
            progress = p / max(1, n_phrases)

            # 4 phrase lân cận (2 trước + 2 sau) để nhận breakdown tương đối
            neighbors = p_drive[max(0, p - 2):p] + p_drive[p + 1:p + 3]
            nb_avg = float(np.mean(neighbors)) if neighbors else drive
            consec_climax_prev = (
                len(phrase_roles) >= 3
                and phrase_roles[-1] == "CLIMAX"
                and phrase_roles[-2] == "CLIMAX"
                and phrase_roles[-3] == "CLIMAX"
            )

            # ĐƯỜNG CONG TIẾN TRÌNH: Lúc đầu khởi động êm (WARMUP), giữa bài tăng tốc (RAMP), đúng điệp khúc/drop bùng nổ (CLIMAX)
            if p == 0:
                role = "REST" if (drive < 0.14 and p_rms[0] < 0.15) else "WARMUP"
            elif (n_phrases - p) <= 1 or (p == n_phrases - 1 and p_rms[p] < 0.20):
                role = "ENDING"
            elif progress < (0.16 if is_stamina_song else 0.22):
                if drive < 0.20:
                    role = "REST"
                elif not is_stamina_song and rms_spread >= 0.04 and p_rms[p] >= rms_p75 + 0.04 and drive >= 0.72 and p >= 2:
                    role = "RAMP"
                else:
                    role = "WARMUP"
            elif neighbors and drive < 0.72 * nb_avg and drive < (0.54 if is_stamina_song else 0.56):
                # Đoạn lắng / dàn dây nghỉ dưỡng sức trước cao trào (nhận chuẩn cả trên bài Boss/S23!)
                role = "BREAKDOWN"
            elif is_stamina_song and (drive < 0.46 or (p_rms[p] <= rms_p30 and drive <= drv_p30 and drive < 0.58)):
                role = "BREAKDOWN"
            elif is_stamina_song and p >= 2 and (n_phrases - p) > 1 and (
                (progress >= 0.22 and drive >= max(0.74, drv_p55))
                or (progress >= 0.52 and drive >= max(0.70, drv_p55 - 0.04))
            ):
                # Theo đúng độ dày âm thanh từng đoạn: nếu nhạc vẫn giữ lực mạnh liên tục (>= 0.78) thì giữ mạch CLIMAX,
                # chỉ hạ xuống RAMP khi lực nhạc thực sự chùng nhẹ sau 3 câu CLIMAX!
                role = "RAMP" if (consec_climax_prev and drive < 0.78) else "CLIMAX"
            elif (
                0.22 <= progress < 0.50
                and rms_spread >= 0.03
                and p_rms[p] >= max(0.62, rms_p75)
                and drive >= 0.68
                and (
                    (p > 0 and p_rms[p] - p_rms[p - 1] >= 0.05)
                    or (phrase_roles and phrase_roles[-1] == "CLIMAX" and p_rms[p] >= rms_p75 - 0.02)
                )
            ):
                # Bắt chính xác Điệp khúc / Drop 1 ở nửa đầu bài hát (không chờ tới progress >= 0.50!)
                role = "CLIMAX"
            elif progress >= 0.50 and (
                (flux_slope >= 0.10 and drive >= 0.58)
                or (p > 0 and prev_flux > 1e-9 and flux >= 1.25 * prev_flux and drive >= 0.58)
                or (drive >= 0.64 and progress >= 0.60)
            ):
                # Nửa sau bài hát: Cao trào bùng nổ đúng drop / climax
                role = "CLIMAX"
            elif (p >= 2 and p_flux[p - 2] < p_flux[p - 1] < flux and drive < 0.60):
                role = "RAMP"
            elif last_drop_drive is not None and drive <= last_drop_drive - 0.20:
                role = "COOLDOWN"
            elif drive >= 0.50 or (p_rms[p] >= 0.25 and drive >= 0.22):
                role = "RAMP"
            else:
                role = "WARMUP"

            if role == "CLIMAX":
                last_drop_drive = drive
            phrase_roles.append(role)

        # Đảm bảo bài Stamina/Boss dài (S21–S23, >= 10 phrase) luôn có tối thiểu 1 phrase nghỉ hồi sức
        # ngay tại vùng năng lượng thấp nhất ở giữa bài (25%–75%) để đặt Tap-Hold (1 chân Hold, 1 chân dậm nốt)!
        if is_stamina_song and n_phrases >= 10 and "BREAKDOWN" not in phrase_roles and "COOLDOWN" not in phrase_roles:
            mid_lo = max(2, int(round(n_phrases * 0.25)))
            mid_hi = min(n_phrases - 2, int(round(n_phrases * 0.75)))
            if mid_hi > mid_lo:
                calmest_p = min(range(mid_lo, mid_hi), key=lambda idx: 0.55 * p_drive[idx] + 0.45 * p_rms[idx])
                if p_rms[calmest_p] >= 0.12:
                    phrase_roles[calmest_p] = "BREAKDOWN"

        last_active_m = SectionPlanner.find_last_active_measure(drives, rms_vals)
        roles: List[str] = []
        for p, role in enumerate(phrase_roles):
            phrase_len = min(4, total_measures - 4 * p)
            for k in range(phrase_len):
                m_i = 4 * p + k
                if m_i > last_active_m:
                    roles.append("REST")
                elif role == "BREAKDOWN" and drives[m_i] >= 0.68 and rms_vals[m_i] >= 0.54:
                    # Khuôn bùng nổ trở lại ngay sau 1 khuôn ngắt tiếng (vd M76 im -> M78-M79 đập bass mạnh):
                    # KHÔNG để khuôn im trước kéo tụt khuôn dập mạnh xuống BREAKDOWN!
                    roles.append("CLIMAX" if (m_i >= int(total_measures * 0.42)) else "RAMP")
                else:
                    # Câu drop đầu tiên sau Verse/Warmup có 1 khuôn RAMP dẫn vào;
                    # nhưng giữa 2 câu CLIMAX nối tiếp nhau hoặc trên bài Boss Stamina thì KHÔNG cắt gãy mạch về RAMP!
                    is_climax_entry = (role == "CLIMAX" and k == 0 and (p == 0 or phrase_roles[p - 1] != "CLIMAX") and not is_stamina_song)
                    roles.append("RAMP" if is_climax_entry else role)
        return roles[:total_measures]

    @staticmethod
    def plan_measure_pacing(
        measure_idx: int,
        total_measures: int,
        intro_skip_beats: float,
        selected_meter: int,
        drive: float,
        rms_val: float,
        timing_map,
        mapped_cats: List[str],
        level_profiles: Dict[str, Any],
        ml_measure_probs: Any = None,
        section_role: Optional[str] = None,
        music_genre: str = MusicGenre.EXPLOSIVE_EDM,
        enable_hold_streams: bool = True,
        is_stamina_song: Optional[bool] = None
    ) -> MeasurePacingPlan:
        """
        Quy hoạch đường cong độ khó (Pacing Arc) cho từng measure theo đúng cấu trúc bài PIU thực tế:
        - Đoạn đầu (0% - 28%): Mở đầu nhẹ nhàng (~selected_meter - 4, ví dụ S15 cho S19)
        - Đoạn giữa (28% - 66%): Tăng dần kỹ thuật (~selected_meter - 2, ví dụ S17 cho S19)
        - Cao trào gần cuối (66% - 88%): Đạt đỉnh đúng selected_meter (S19), kiểm soát trần NPS theo thời gian thực
        - Đoạn hạ nhiệt cuối bài (88% - 100%): Giảm dần về ~selected_meter - 4 rồi kết êm
        - Xen kẽ các đoạn Breakdown / Bridge êm (drive thấp): Hồi sức bằng Hold / bước thưa
        """
        m_start_beat = measure_idx * 4.0
        m_end_beat = (measure_idx + 1) * 4.0

        if m_start_beat < intro_skip_beats:
            return MeasurePacingPlan(
                role="REST",
                effective_meter=selected_meter,
                energy_level=0.0,
                slots=[],
                categories=[]
            )

        # Đoạn nghỉ ngơi trong bài hát (sau intro_skip_beats):
        # Đuôi bài hát đã hết nhạc hoặc rất êm -> TRẢ RỖNG (slots=[]), tuyệt đối không rải nốt/hold khi hết nhạc!
        playable_beats_tmp = max(4.0, total_measures * 4.0 - intro_skip_beats)
        prog_tmp = min(1.0, max(0.0, (m_start_beat - intro_skip_beats) / playable_beats_tmp))
        if (prog_tmp >= 0.85 or section_role == "REST") and (drive < 0.18 or rms_val < 0.22):
            return MeasurePacingPlan(
                role="REST",
                effective_meter=selected_meter,
                energy_level=0.0,
                slots=[],
                categories=[],
                choreography_style="AUTO"
            )

        if selected_meter >= 21:
            is_silent = (rms_val < 0.14 and drive < 0.20)
        else:
            is_silent = (rms_val < 0.14 or (drive < 0.22 and rms_val < 0.22))

        if is_silent:
            if prog_tmp >= 0.85 or prog_tmp < 0.05:
                return MeasurePacingPlan(
                    role="REST",
                    effective_meter=selected_meter,
                    energy_level=0.0,
                    slots=[],
                    categories=[],
                    choreography_style="AUTO"
                )
            return MeasurePacingPlan(
                role="REST",
                effective_meter=max(10, selected_meter - 4),
                energy_level=0.15,
                slots=[("HOLD_RECOVERY", 4.0)],
                categories=["Holds"],
                choreography_style="ANCHOR_HOLD"
            )

        if ml_measure_probs is not None and len(ml_measure_probs) >= 16:
            # Chỉ cho phép ML hạ khuôn xuống HOLD_RECOVERY khi âm thanh thực sự lắng (không bao giờ xóa sổ đoạn RAMP/CLIMAX đang dồn nhạc!)
            if (
                float(np.sum(ml_measure_probs[:16, 0])) < 2.6
                and selected_meter < 21
                and drive < 0.50
                and rms_val < 0.42
                and section_role not in ("CLIMAX", "RAMP")
            ):
                return MeasurePacingPlan(
                    role="REST",
                    effective_meter=max(10, selected_meter - 4),
                    energy_level=0.15,
                    slots=[("HOLD_RECOVERY", 4.0)],
                    categories=["Holds"],
                    choreography_style="ANCHOR_HOLD"
                )

        is_chill_global = (music_genre == MusicGenre.CHILL_SOFT) or (selected_meter <= 10)
        is_kpop_global = (music_genre == MusicGenre.KPOP_VOCAL)
        is_stamina_eff = (not is_kpop_global and not is_chill_global and selected_meter >= 21 and (True if is_stamina_song is None else bool(is_stamina_song)))

        def _refine_slots(raw_slots: List[Tuple[str, float]], role_name: str, eff_m: int, allow_promote_16th: bool = True) -> List[Tuple[str, float]]:
            if ml_measure_probs is None or len(ml_measure_probs) < 16:
                return raw_slots
            half_slots: List[Tuple[str, float]] = []
            for g, dur in raw_slots:
                if abs(dur - 4.0) < 0.05:
                    half_slots.extend([(g, 2.0), (g, 2.0)])
                else:
                    half_slots.append((g, dur))

            p4_local = measure_idx % 4
            m_sec_local = max(0.25, timing_map.beat_to_time(m_end_beat) - timing_map.beat_to_time(m_start_beat))
            nps_16_local = 16.0 / m_sec_local
            # Không bao giờ promote khuôn thở cuối câu (p4_local == 3) thành 1/16, và trên BPM cao (>=180 BPM) nâng ngưỡng promote để tránh tường sấy!
            can_promote = (
                allow_promote_16th
                and not is_kpop_global
                and not is_chill_global
                and role_name in ("RAMP", "CLIMAX")
                and eff_m >= 18
                and p4_local < 3
                and (
                    (role_name == "CLIMAX" and selected_meter >= 21 and nps_16_local < 12.0)
                    or (p4_local < 2 and nps_16_local < 12.0)
                    or (selected_meter >= 19 and p4_local == 2 and nps_16_local < 11.4)
                )
            )
            prom_thr = 4.2 if nps_16_local >= 11.5 else 3.4

            refined: List[Tuple[str, float]] = []
            beat_off = 0.0
            for g, dur in half_slots:
                t0 = int(round(beat_off * 4.0))
                t1 = min(16, int(round((beat_off + dur) * 4.0)))
                beat_off += dur
                if t1 <= t0:
                    continue
                seg_p = ml_measure_probs[t0:t1, 0]
                exp_n = float(np.sum(seg_p))
                off_max = float(np.max(seg_p[1::2])) if len(seg_p) >= 2 else 0.0

                if exp_n < 1.25 * ((t1 - t0) / 8.0):
                    if role_name in ("RAMP", "CLIMAX") or drive >= 0.48:
                        refined.append((g, dur))
                    else:
                        refined.append(("REST", dur))
                elif g == "1/8" and can_promote and exp_n >= prom_thr:
                    refined.append(("1/16", dur))
                elif g == "1/8" and selected_meter >= 14 and eff_m >= 14 and not is_chill_global and off_max >= 0.56 and (not is_kpop_global or p4_local % 2 == 0):
                    refined.append(("syncopated", dur))
                else:
                    refined.append((g, dur))
            return refined

        def _phrase_slots_for_nps(desired_nps: float, p4_idx: int, max_k16: int) -> List[Tuple[str, float]]:
            """Quy đổi desired_nps thực tế sang số nửa khuôn 1/4, 1/8, 1/16 trên câu 4 khuôn (8 nửa khuôn) mượt không gãy bậc."""
            phrase_sec = 4.0 * measure_sec
            desired_phrase_notes = desired_nps * phrase_sec

            if desired_phrase_notes < 30.0:
                # 8 nửa khuôn: mỗi nửa khuôn 1/4 = 2 nốt, 1/8 = 4 nốt -> 16 + 2*k_8 (mượt từ 16 đến 32 nốt!)
                k_8 = int(round((desired_phrase_notes - 16.0) / 2.0))
                k_8 = max(0, min(8, k_8))
                if k_8 == 0:
                    return [("1/4", 4.0)]
                if k_8 == 8:
                    return [("1/8", 4.0)]
                order_8 = [1, 3, 5, 0, 2, 4, 6, 7]
                active_8 = set(order_8[:k_8])
                g0 = "1/8" if (p4_idx * 2) in active_8 else "1/4"
                g1 = "1/8" if (p4_idx * 2 + 1) in active_8 else "1/4"
                if g0 == g1:
                    return [(g0, 4.0)]
                return [(g0, 2.0), (g1, 2.0)]

            k_16 = int(round((desired_phrase_notes - 32.0) / 4.0))
            k_16 = max(0, min(max_k16, k_16))
            # k=1 -> 1 burst 8 nốt; k=2 -> 2 burst 8 nốt; k=3 -> bar 0 full 16 nốt + burst; k=4 -> bar 0-1 liền mạch 32 nốt!
            priority_order = [1, 3, 0, 2, 5, 4, 6, 7]
            active_16 = set(priority_order[:k_16])
            g0 = "1/16" if (p4_idx * 2) in active_16 else "1/8"
            g1 = "1/16" if (p4_idx * 2 + 1) in active_16 else "1/8"
            if g0 == "1/8" and g1 == "1/8":
                return [("1/8", 4.0)]
            return [(g0, 2.0), (g1, 2.0)]

        playable_beats = max(4.0, total_measures * 4.0 - intro_skip_beats)
        progress = min(1.0, max(0.0, (m_start_beat - intro_skip_beats) / playable_beats))

        valid_roles = ("WARMUP", "RAMP", "CLIMAX", "BREAKDOWN", "COOLDOWN", "ENDING", "REST")
        role_override = section_role if section_role in valid_roles else None

        def _breakdown_plan() -> MeasurePacingPlan:
            eff_meter = max(10, selected_meter - 5)
            # Phân tầng cách nghỉ theo đúng cấp độ PIU:
            # - S21–S23 Boss: 1 chân Hold dài 3.5b + chân kia dậm 1/8 liên tục (7-8 nốt/khuôn — nghỉ kiểu Boss, không rơi về S15!)
            # - S18–S20: 1 chân Hold dài 3.5b + chân kia dậm 1/8 thưa (5-6 nốt/khuôn)
            # - S15–S17: 1 chân Hold dài 3.5b + chân kia dậm 1/4 (4 nốt/khuôn)
            # - S8–S14: Hold dài thu hơi thuần
            p4_bd = measure_idx % 4
            if selected_meter >= 21 and enable_hold_streams:
                # Chống lặp 8 khuôn Hold liên tiếp giống hệt nhau trên đoạn nghỉ dài: xen kẽ Tap-Hold (p4 chẵn) & nhịp 1/8 thoáng (p4 lẻ)!
                if p4_bd in (0, 2):
                    return MeasurePacingPlan(
                        role="BREAKDOWN",
                        effective_meter=min(23, selected_meter - 1),
                        energy_level=0.35,
                        slots=[("HOLD_STREAM", 4.0)],
                        categories=["HoldStreams", "Holds"],
                        choreography_style="HOLD_STREAM"
                    )
                return MeasurePacingPlan(
                    role="BREAKDOWN",
                    effective_meter=max(16, selected_meter - 3),
                    energy_level=0.40,
                    slots=[("1/8", 2.0), ("1/8", 2.0)],
                    categories=["Runs", "Stairs", "Twists"],
                    choreography_style="SMOOTH_SWEEP"
                )
            if selected_meter >= 15 and enable_hold_streams and p4_bd < 3:
                return MeasurePacingPlan(
                    role="BREAKDOWN",
                    effective_meter=max(11, selected_meter - 3),
                    energy_level=0.30,
                    slots=[("HOLD_STREAM", 4.0)],
                    categories=["HoldStreams", "Holds"],
                    choreography_style="HOLD_STREAM"
                )
            # Khuôn chốt câu (S15–S20) hoặc cấp thấp (S8–S14): cây HOLD dài 4 beat mượt mà nghỉ chân
            cats = ["Holds"]
            bd_slots = [("HOLD_RECOVERY", 4.0)]
            return MeasurePacingPlan(
                role="BREAKDOWN",
                effective_meter=eff_meter,
                energy_level=0.20,
                slots=bd_slots,
                categories=cats,
                choreography_style="ANCHOR_HOLD"
            )

        # 1. Chốt chặn mở bài: 2 khuôn đầu tiên nếu chưa có trống chính (drive < 0.65) -> Nốt HOLD mở bài
        if measure_idx < 2 and drive < 0.65:
            return MeasurePacingPlan(
                role="REST",
                effective_meter=max(10, selected_meter - 4),
                energy_level=0.15,
                slots=[("HOLD_RECOVERY", 4.0)],
                categories=["Holds"],
                choreography_style="ANCHOR_HOLD"
            )

        # 2. Chốt chặn kết bài: hết nhạc -> để trống hoàn toàn; nếu còn nhạc ngân -> kết bằng 1 cây HOLD ngắn
        if (total_measures - measure_idx) <= 2 and drive < 0.65:
            if drive < 0.18 or rms_val < 0.22:
                return MeasurePacingPlan(
                    role="REST",
                    effective_meter=selected_meter,
                    energy_level=0.0,
                    slots=[],
                    categories=[],
                    choreography_style="AUTO"
                )
            return MeasurePacingPlan(
                role="ENDING",
                effective_meter=max(10, selected_meter - 6),
                energy_level=0.20,
                slots=[("HOLD_RECOVERY", 2.0)],
                categories=["Holds"],
                choreography_style="ANCHOR_HOLD"
            )

        if role_override == "REST":
            if progress >= 0.85 or rms_val < 0.22 or drive < 0.18:
                return MeasurePacingPlan(
                    role="REST",
                    effective_meter=selected_meter,
                    energy_level=0.0,
                    slots=[],
                    categories=[],
                    choreography_style="AUTO"
                )
            return MeasurePacingPlan(
                role="REST",
                effective_meter=max(10, selected_meter - 4),
                energy_level=0.15,
                slots=[("HOLD_RECOVERY", 4.0)],
                categories=["Holds"],
                choreography_style="ANCHOR_HOLD"
            )

        # 3. Chốt chặn khoảng lặng âm học (Breakdown / Bridge):
        # Đối với Boss Stamina (is_stamina_eff): chỉ chuyển sang Breakdown khi nhạc thật sự lặng (drive < 0.42).
        # Khi người dùng hoặc detect_measure_roles đã chỉ định rõ role_override (như CLIMAX/RAMP), chỉ ép BREAKDOWN khi thật sự êm.
        if is_stamina_eff:
            is_acoustic_breakdown = (drive < 0.42 or rms_val < 0.18 or role_override == "BREAKDOWN")
        else:
            strict_quiet = (drive < 0.42 or rms_val < 0.20)
            is_acoustic_breakdown = (
                role_override == "BREAKDOWN"
                or strict_quiet
                or (role_override is None and drive < 0.64)
            )
        if is_acoustic_breakdown:
            return _breakdown_plan()

        measure_sec = max(0.25, timing_map.beat_to_time(m_end_beat) - timing_map.beat_to_time(m_start_beat))
        p4 = measure_idx % 4
        is_chill = is_chill_global
        is_kpop = (music_genre == MusicGenre.KPOP_VOCAL)
        norm_cats = list(mapped_cats)
        if any(str(c).startswith("Runs") for c in norm_cats) and "Runs" not in norm_cats:
            norm_cats.append("Runs")

        # CHẾ ĐỘ CHILL / NHẸ NHÀNG (hoặc S8-S10 — phân tầng rõ S8 < S9 < S10, tuyệt đối không 1/16!):
        if is_chill:
            chill_eff = max(8, selected_meter - (1 if role_override in ("WARMUP", "COOLDOWN") and selected_meter >= 10 else 0))
            chill_nps = ChillLayoutPolicy.get_target_nps(f"S{selected_meter}", 2.4)
            chill_cats = [c for c in norm_cats if c in ("Runs", "Holds", "Stairs")] or ["Runs", "Holds"]
            if "Holds" not in chill_cats:
                chill_cats.append("Holds")
            if role_override in ("WARMUP", "COOLDOWN", "ENDING") or p4 == 3:
                # Cuối câu 4 khuôn hoặc đoạn dạo/hạ nhiệt: S8 nhiều Hold êm, S9-S10 thoáng dần lên 1/4
                if role_override == "ENDING":
                    c_slots = [("HOLD_RECOVERY", 4.0)]
                elif p4 == 3:
                    c_slots = [("HOLD_RECOVERY", 4.0)] if selected_meter <= 8 else [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)]
                else:
                    c_slots = [("HOLD_RECOVERY", 4.0)] if (p4 % 2 == 0 and selected_meter <= 8) else [("1/4", 4.0)]
                return MeasurePacingPlan(
                    role=role_override or "WARMUP",
                    effective_meter=chill_eff,
                    energy_level=0.30,
                    slots=c_slots,
                    categories=["Holds", "Runs"],
                    choreography_style="ANCHOR_HOLD"
                )
            elif role_override == "CLIMAX":
                if selected_meter <= 8:
                    c_slots = [("1/4", 4.0)]
                elif selected_meter == 9:
                    c_slots = [("1/4", 2.0), ("1/8", 2.0)] if p4 in (0, 2) else [("1/4", 4.0)]
                else:
                    c_slots = _phrase_slots_for_nps(chill_nps * 1.18, p4, max_k16=0)
                return MeasurePacingPlan(
                    role="CLIMAX",
                    effective_meter=chill_eff,
                    energy_level=0.50,
                    slots=c_slots,
                    categories=chill_cats,
                    choreography_style="CALL_AND_RESPONSE_MIRROR"
                )
            else:
                if selected_meter <= 8:
                    c_slots = [("1/4", 4.0)]
                elif selected_meter == 9:
                    c_slots = [("1/4", 2.0), ("1/8", 2.0)] if p4 == 2 else [("1/4", 4.0)]
                else:
                    c_slots = _phrase_slots_for_nps(chill_nps, p4, max_k16=0)
                return MeasurePacingPlan(
                    role=role_override or "RAMP",
                    effective_meter=chill_eff,
                    energy_level=0.40,
                    slots=c_slots,
                    categories=chill_cats,
                    choreography_style="SMOOTH_SWEEP"
                )

        # 1. ĐOẠN MỞ ĐẦU / KHỞI ĐỘNG (0% - 22%): giữ mở bài mượt chân, S21-S23 mở bài gọn gàng bằng 1/8 + burst 1/16 ngắn (không sấy tường từ bar 4!)
        nps_16th = 16.0 / measure_sec
        high_bpm_boss = (nps_16th >= 12.0)  # >= 180 BPM: 1/16 đã >= 12.0 NPS, cần phân bổ stream khoa học chuẩn Arcade!
        if role_override == "WARMUP" or (role_override is None and progress < 0.28):
            if selected_meter >= 21:
                eff_meter = max(16, selected_meter - 4)
                if is_kpop:
                    max_k = KPopLayoutPolicy.get_max_k16("WARMUP", selected_meter)
                else:
                    max_k = (2 if selected_meter >= 22 else 1) if high_bpm_boss else (3 if selected_meter >= 23 else 2)
                cats = [c for c in norm_cats if c in ("Runs", "Stairs", "Holds", "Twists", "Jumps")] or norm_cats
            elif selected_meter <= 13:
                eff_meter = max(8, selected_meter - 3)
                max_k = 0
                cats = [c for c in norm_cats if c in ("Runs", "Holds", "Stairs")] or ["Runs", "Holds"]
            else:
                eff_meter = max(10, selected_meter - 4)
                max_k = 0  # Mở bài chill: tuyệt đối không sấy 1/16, giữ groove 1/4-1/8 & Jump phách đẹp!
                cats = [c for c in norm_cats if c in ("Runs", "Holds", "Jumps", "Stairs")] or ["Runs", "Holds"]
            target_nps = float(level_profiles.get(f"S{eff_meter}", {}).get("target_nps", 6.3))
            if is_kpop:
                target_nps = KPopLayoutPolicy.get_target_nps(f"S{eff_meter}", target_nps)
            if p4 == 3:
                if selected_meter >= 21:
                    slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
                    cats = ["Jumps", "Twists", "Runs"]
                else:
                    slots = [("1/4" if selected_meter <= 12 else "1/8", 2.0), ("HOLD_RECOVERY", 2.0)]
                    cats = ["Holds", "Runs"]
            else:
                slots = _phrase_slots_for_nps(target_nps, p4, max_k16=max_k)
            return MeasurePacingPlan(
                role="WARMUP",
                effective_meter=eff_meter,
                energy_level=0.45,
                slots=_refine_slots(slots, "WARMUP", eff_meter, allow_promote_16th=False),
                categories=cats,
                choreography_style="CALL_AND_RESPONSE_MIRROR"
            )

        # 2. ĐOẠN TĂNG TỐC GIỮA BÀI / VERSE (RAMP): phân tầng mượt S11 -> S23, tạo độ tương phản rõ với CLIMAX!
        if role_override == "RAMP" or (role_override is None and progress < 0.66):
            if selected_meter >= 23:
                eff_meter = 21 if high_bpm_boss else 22
                max_k = 4 if high_bpm_boss else 5
            elif selected_meter >= 22:
                eff_meter = 20 if high_bpm_boss else 21
                max_k = 3 if high_bpm_boss else 4
            elif selected_meter >= 21:
                eff_meter = 19 if high_bpm_boss else 20
                max_k = 2 if high_bpm_boss else 3
            elif selected_meter >= 20:
                eff_meter = 19
                max_k = 3 if high_bpm_boss else 4
            elif selected_meter >= 18:
                eff_meter = selected_meter - 1
                max_k = 3 if high_bpm_boss else 4
            elif selected_meter >= 16:
                eff_meter = selected_meter - 1
                max_k = 3 if selected_meter >= 17 else 2
            elif selected_meter == 15:
                eff_meter = 14
                max_k = 1
            else:
                # S11-S14 RAMP: tuyệt đối 0 1/16 ở Verse, giữ tiến trình 1/4+1/8 -> 1/8 thuần mượt mà!
                eff_meter = max(9, selected_meter - 1)
                max_k = 0
            target_nps = float(level_profiles.get(f"S{eff_meter}", {}).get("target_nps", 7.9))
            if is_kpop:
                target_nps = KPopLayoutPolicy.get_target_nps(f"S{eff_meter}", target_nps)
                max_k = KPopLayoutPolicy.get_max_k16("RAMP", selected_meter)
            cats = [c for c in norm_cats if c in ("Runs", "Stairs", "Twists", "Holds", "Jumps", "Drills", "Brackets")] or ["Runs", "Holds"]

            # Nếu là khuôn cuối cùng ngay trước khi nổ Climax (progress sắp chạm 0.66) -> NỐT HOLD HỒI MÁU!
            is_pre_climax_bar = (role_override is None) and ((measure_idx + 1) / max(1, total_measures)) >= 0.66 and selected_meter < 21
            if is_pre_climax_bar:
                slots = [("1/8", 2.0), ("HOLD_RECOVERY", 2.0)]
                return MeasurePacingPlan(
                    role="BUILD_RECOVERY",
                    effective_meter=eff_meter,
                    energy_level=0.65,
                    slots=slots,
                    categories=[c for c in mapped_cats if c in ("Holds", "Runs")] or ["Holds", "Runs"],
                    choreography_style="ANCHOR_HOLD"
                )

            phrase_idx = measure_idx // 4
            # Dưới S17 (S10–S16): mở rộng nhiều phân đoạn đi Hold-Long Stream / Walking Hold-Run mượt mà (2 vùng đầu-giữa & giữa-cuối bài);
            # Từ S17+ trở lên giữ 1 phân đoạn điểm nhấn gọn gàng ở vùng chuyển tiếp (50%-72%)!
            is_low_mid_holdlong = (
                enable_hold_streams
                and 10 <= selected_meter <= 16
                and not is_chill
                and ((0.20 <= progress <= 0.44) or (0.52 <= progress <= 0.80))
                and drive >= 0.42
                and (phrase_idx % 2 == 1)
                and p4 in (1, 2)
            )
            is_ramp_hold_walk = (
                is_low_mid_holdlong
                or (
                    enable_hold_streams
                    and selected_meter >= 17
                    and not is_chill
                    and not (is_stamina_eff and selected_meter >= 22)
                    and 0.50 <= progress <= 0.72
                    and drive >= 0.60
                    and (phrase_idx % 2 == 1)
                    and p4 in (1, 2)
                )
            )
            if is_ramp_hold_walk:
                # Đa dạng luân phiên: p4==1 chạy trọn khuôn 4 beat Walking Hold-Long Stream;
                # p4==2 ghép 2 beat nhịp chạy <-> 2 beat dải Hold nối tiếp!
                if p4 == 1:
                    slots = [("HOLD_WALK", 4.0)]
                else:
                    slots = [("1/16", 2.0), ("HOLD_WALK", 2.0)] if selected_meter >= 17 else [("1/8", 2.0), ("HOLD_WALK", 2.0)]
            elif is_stamina_eff and drive < 0.62:
                slots = [("1/8", 2.0), ("syncopated", 2.0)] if (p4 % 2 == 0) else [("1/8", 2.0), ("1/8", 2.0)]
            elif selected_meter >= 21 and p4 == 3:
                # Cuối câu RAMP Boss S21-S23: Cadence Jump 2 chân sạch lấy đà chuẩn bị vô Drop (để dành Bracket bung trong Drop!)
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
            else:
                ramp_mult = 0.98 if selected_meter >= 21 else (1.02 if selected_meter == 20 else (0.98 if selected_meter >= 15 else 0.94))
                slots = _phrase_slots_for_nps(target_nps * ramp_mult, p4, max_k16=max_k)

            # Ở RAMP trung cấp S15-S19: giữ nhịp thở cuối câu p4==3
            if not is_stamina_eff and not is_kpop and 15 <= selected_meter <= 19 and p4 == 3:
                slots = [("1/8", 2.0), ("syncopated", 2.0)]

            if is_ramp_hold_walk:
                cats = ["HoldStreams", "Twists", "Runs", "Stairs"]
                ramp_style = "HOLD_STREAM"
            else:
                if is_stamina_eff or selected_meter >= 20:
                    # Giữ Verse/RAMP ở tầm N-1 gọn chân (chưa xả Bracket trước Drop -> tăng độ tương phản khi vào Drop!)
                    ramp_allowed = ("Runs", "Twists", "Stairs", "Drills", "Jumps")
                elif selected_meter <= 12:
                    ramp_allowed = ("Runs", "Stairs", "Jumps")
                else:
                    # RAMP chạy 1/8 mượt + đảo chân + Jump nhấn phách (không cho Holds thường lọt vào làm gãy mạch ev=3)
                    ramp_allowed = ("Runs", "Twists", "Stairs", "Jumps")
                cats = [c for c in cats if c in ramp_allowed] or ["Runs", "Stairs"]

                if selected_meter >= 21 and p4 == 3:
                    ramp_style = "CADENCE_JUMP"
                elif (is_stamina_eff or selected_meter >= 21) and drive >= 0.68:
                    ramp_style = "DRILL_SURGE" if (phrase_idx % 3 == 0 and p4 in (0, 1)) else (
                        "TECH_TWIST" if (phrase_idx % 3 == 1) else "STAIRS_SWEEP"
                    )
                elif p4 == 2 and eff_meter >= 15:
                    ramp_style = "SMOOTH_SWEEP" if (phrase_idx % 2 == 0) else "TECH_TWIST"
                else:
                    ramp_style = "CALL_AND_RESPONSE_MIRROR"

            # RAMP tuyệt đối không cho ML tự nâng 1/8 lên 1/16 bừa bãi (giữ biên độ tương phản sạch với CLIMAX!)
            return MeasurePacingPlan(
                role="RAMP",
                effective_meter=eff_meter,
                energy_level=0.78 if ((is_stamina_eff or selected_meter >= 21) and drive >= 0.68) else 0.62,
                slots=_refine_slots(slots, "RAMP", eff_meter, allow_promote_16th=False),
                categories=cats,
                choreography_style=ramp_style
            )

        # 3. CAO TRÀO GẦN CUỐI (66% - 88%): Đỉnh kỹ thuật đúng selected_meter (S11..S23 phân hóa mượt chuẩn PIUCenter)
        if role_override == "CLIMAX" or (role_override is None and progress < 0.88):
            eff_meter = selected_meter
            target_nps = float(level_profiles.get(f"S{selected_meter}", {}).get("target_nps", 9.5))
            max_nps = float(level_profiles.get(f"S{selected_meter}", {}).get("max_nps", 13.0))
            if is_kpop:
                target_nps = KPopLayoutPolicy.get_target_nps(f"S{selected_meter}", target_nps)
                climax_mult = 1.12 if selected_meter >= 21 else (1.24 if selected_meter >= 20 else 1.22)
                climax_nps = min(max_nps * 0.92, target_nps * climax_mult)
                max_k = KPopLayoutPolicy.get_max_k16("CLIMAX", selected_meter)
                if selected_meter >= 16:
                    climax_allowed = ("Runs", "Twists", "Stairs", "Drills", "Jumps") + (("Brackets",) if selected_meter >= 18 else ())
                    cats = [c for c in norm_cats if c in climax_allowed] or ["Runs", "Twists", "Drills", "Stairs"]
                elif selected_meter >= 13:
                    cats = [c for c in norm_cats if c in ("Twists", "Runs", "Stairs", "Jumps")] or ["Runs", "Stairs"]
                else:
                    cats = [c for c in norm_cats if c in ("Runs", "Stairs", "Jumps")] or ["Runs", "Stairs"]
            else:
                is_final_clx = (progress >= 0.55)
                climax_mult = (1.12 if is_final_clx else 1.07) if selected_meter >= 21 else (1.20 if is_final_clx else 1.15)
                climax_nps = min(max_nps * (0.96 if is_final_clx else 0.92), target_nps * climax_mult)
                climax_allowed = ("Runs", "Twists", "Stairs", "Drills", "Jumps") + (("Brackets",) if selected_meter >= 18 else ())
                if selected_meter <= 12:
                    climax_allowed = ("Runs", "Stairs", "Jumps")
                cats = [c for c in norm_cats if c in climax_allowed] or ["Runs", "Stairs"]
                # Giới hạn chuỗi sấy 16th (max_k16 trên câu 4 khuôn = 8 nửa khuôn) chuẩn PIU Arcade (chơi được bằng chân người!):
                if selected_meter <= 12:
                    max_k = 0  # S11-S12: Tuyệt đối 100% 1/8 mượt, chưa sấy 1/16!
                elif selected_meter == 13:
                    max_k = 1  # S13: Giới thiệu burst 1/16 đầu tiên (4-8 nốt trong Drop!)
                elif selected_meter == 14:
                    max_k = 2  # S14: 2 burst 1/16 ngắn trong Drop + Twist nhẹ!
                elif selected_meter == 15:
                    max_k = 3  # S15: 1 khuôn full 16 nốt + burst ngắn
                elif selected_meter == 16:
                    max_k = 4  # S16: Stream 16th 16-24 nốt mượt + counter-burst Twist/Drill
                elif selected_meter == 17:
                    max_k = 5  # S17: Stream 16th 24-32 nốt + Twist/Stairs
                elif selected_meter <= 19:
                    max_k = 5  # S18-S19: Stream 16th 24-40 nốt kết hợp Bracket và Twist 90-180°
                elif selected_meter == 20:
                    max_k = 5 if high_bpm_boss else 6  # S20: Stream 32-40 nốt + Crux Bracket/Drill
                elif selected_meter == 21:
                    max_k = 4 if high_bpm_boss else 6  # S21: Stream 24-48 nốt + Twist/Bracket giàu kỹ thuật
                elif selected_meter == 22:
                    max_k = 6 if high_bpm_boss else (8 if drive >= 0.74 else 6)  # S22: đoạn nhạc dày <180 BPM chạy liền mạch, nhạc lắng tự giảm!
                else:
                    max_k = 7 if high_bpm_boss else (8 if drive >= 0.70 else 6)  # S23: chạy liền mạch đúng theo độ dày thực của đoạn nhạc!

            # GIỚI HẠN THỂ LỰC KHOA HỌC THEO BPM: Ở BPM cao (> 177 BPM), bảo vệ S13-S20 không sấy 1/16 quá sức
            if nps_16th > 11.8 and selected_meter <= 19:
                max_k = min(3, max_k)
            elif nps_16th > 11.8 and selected_meter == 20:
                max_k = min(4, max_k)

            # CẢM NHẬN ÂM THANH THỰC TẾ:
            if selected_meter >= 21:
                if drive < 0.35 and rms_val < 0.15:
                    max_k = 0
                elif drive < 0.58:
                    max_k = min(2, max_k)
                elif drive < 0.68:
                    max_k = min(4, max_k)
            elif selected_meter >= 13:
                # Nếu drive thấp, nhạc chưa dồn -> Cấm sấy 16th bừa bãi
                if drive < 0.52:
                    max_k = 0  # Không có trống dồn: 100% đi phách 1/8 theo melody
                elif drive < 0.62:
                    max_k = min(4, max_k)  # Nhạc dồn vừa: vẫn giữ được 1 khuôn Drop 16 nốt + burst gọn!

            # Nhận diện Crux Section & Luân phiên kỹ năng đặc sản PIU giữa các câu (Drill <-> Bracket <-> Twist <-> Stairs):
            phrase_idx = measure_idx // 4
            is_crux = (drive >= 0.72 and 0.62 <= progress <= 0.90 and p4 in (0, 1, 2))
            clx_rot = phrase_idx % 4
            if is_stamina_eff and p4 in (0, 1) and (phrase_idx % 4 in (0, 2)):
                style = "DRILL_SURGE"
            elif selected_meter >= 16:
                if clx_rot == 0:
                    style = "DRILL_SURGE" if p4 in (0, 1) else "TECH_TWIST"
                elif clx_rot == 1:
                    style = "CRUX_PEAK" if selected_meter >= 18 else "TECH_TWIST"
                elif clx_rot == 2:
                    style = "TECH_TWIST"
                else:
                    style = "STAIRS_SWEEP" if p4 in (0, 1) else "DRILL_SURGE"
            elif is_crux:
                style = "TECH_TWIST" if selected_meter >= 16 else "SMOOTH_SWEEP"
            else:
                style = "SMOOTH_SWEEP"

            # Kỹ năng 'Cây Hold Đi Chân' (Hold-Long Stream) chuẩn Andamiro:
            # - Dưới S17 (S10–S16): xuất hiện nhiều hơn trong các câu Điệp khúc/Drop để tăng độ mượt & cảm nhạc!
            # - S17–S21: giữ nhịp điểm nhấn tinh tế chuẩn Boss/Expert.
            # - S22–S23: KHÔNG ép Hold cắt giữa đoạn Drop đang dồn lực mạnh (drive >= 0.72); chỉ giữ khi nhạc vừa/chùng (hoặc user chọn LONGNOTE)!
            is_hold_stream_signature = (
                enable_hold_streams
                and (
                    (10 <= selected_meter <= 16 and eff_meter >= 10 and (phrase_idx % 2 == 1) and p4 in (1, 2))
                    or (selected_meter >= 17 and eff_meter >= 16 and not is_stamina_eff and selected_meter < 21 and (phrase_idx % 4 == 2) and p4 == 2)
                    or (selected_meter == 21 and eff_meter >= 16 and (phrase_idx % 3 == 2) and p4 == 3)
                    or (selected_meter >= 22 and drive < 0.72 and (phrase_idx % 4 == 2) and p4 == 3)
                )
            )
            # Nhịp thở kỹ thuật S21–S23 theo đúng độ dày âm thanh & BPM cục bộ (không cắt cứng mỗi 4 khuôn bất chấp nhạc!):
            # - BPM cao (>=180) ở S22–S23: thở kỹ thuật mỗi 2 câu (8 khuôn -> ~112 nốt liên tục) thay vì cắt cụt mỗi 4 khuôn!
            # - BPM vừa/thấp (<180) ở S22–S23 khi drive >= 0.72: cho chạy xuyên mạch CLIMAX (chỉ thở khi nhạc chùng xuống drive < 0.72)!
            is_boss_climax_accent = (
                selected_meter >= 21
                and not is_hold_stream_signature
                and p4 == 3
                and (
                    selected_meter == 21
                    or (drive < 0.72)
                    or (high_bpm_boss and (phrase_idx % 2 == 1))
                )
            )
            if is_hold_stream_signature:
                style = "HOLD_STREAM"
                cats = ["HoldStreams", "Twists", "Runs"]
                if selected_meter <= 16:
                    hs_kind = "HOLD_WALK" if (p4 == 1) else "HOLD_STREAM"
                    slots = [(hs_kind, 4.0)] if (p4 == 1 and selected_meter <= 14) else [(hs_kind, 2.0), ("1/8", 2.0)]
                else:
                    hs_kind = "HOLD_WALK" if ((phrase_idx // 3) % 2 == 0) else "HOLD_STREAM"
                    slots = [(hs_kind, 2.0), ("1/8", 2.0)] if selected_meter >= 21 else [(hs_kind, 2.0), ("1/16", 2.0)]
            elif is_boss_climax_accent:
                if phrase_idx % 3 == 0 and "Brackets" in norm_cats:
                    style = "CRUX_PEAK"
                    cats = ["Brackets", "Twists", "Runs"]
                    slots = [("bracket", 2.0), ("1/8", 2.0)]
                else:
                    style = "CADENCE_JUMP"
                    cats = ["Jumps", "Twists", "Runs"]
                    slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
            else:
                cats = [c for c in cats if c != "HoldStreams"]
                slots = _phrase_slots_for_nps(climax_nps, p4, max_k16=max_k)
                # Chèn Bracket Run đặc sản S18+ ngay đầu câu Climax Crux (p4 == 0, clx_rot == 1)
                if selected_meter >= 18 and "Brackets" in norm_cats and clx_rot == 1 and p4 == 0:
                    slots = [("bracket", 2.0), ("1/16", 2.0)]
                    if "Brackets" not in cats:
                        cats.append("Brackets")
                elif selected_meter >= 21 and "Brackets" in norm_cats and clx_rot == 3 and p4 == 1:
                    # Xen kẽ 1 cú Bracket giữa Drop trên các câu chẵn lẻ của S21-S23 để chart giàu kỹ thuật thay vì chạy thẳng 1 kiểu!
                    slots = [("bracket", 2.0), ("1/16", 2.0)]
                    if "Brackets" not in cats:
                        cats.append("Brackets")
                elif not is_stamina_eff and not is_kpop and 15 <= selected_meter <= 19 and p4 == 3:
                    slots = [("1/8", 2.0), ("1/8", 2.0)]

            allow_prom = (
                not is_hold_stream_signature
                and not is_boss_climax_accent
                and p4 < 3
                and not high_bpm_boss
                and (selected_meter >= 20 or (not is_kpop and selected_meter <= 19 and p4 < 2))
            )
            return MeasurePacingPlan(
                role="CLIMAX",
                effective_meter=eff_meter,
                energy_level=0.90,
                slots=_refine_slots(slots, "CLIMAX", eff_meter, allow_promote_16th=allow_prom),
                categories=cats,
                choreography_style=style
            )

        # 4. ĐOẠN HẠ NHIỆT CUỐI BÀI (88% - 100%): Giảm dễ lại dần trước khi kết thúc
        if role_override == "COOLDOWN" or (role_override is None and progress < 0.95):
            eff_meter = max(10, selected_meter - 4)
            target_nps = float(level_profiles.get(f"S{eff_meter}", {}).get("target_nps", 6.3))
            if is_kpop:
                target_nps = KPopLayoutPolicy.get_target_nps(f"S{eff_meter}", target_nps)
                max_k = 0
            else:
                max_k = 2
            cats = [c for c in mapped_cats if c in ("Runs", "Stairs", "Holds", "Twists")] or mapped_cats
            slots = _phrase_slots_for_nps(target_nps, p4, max_k16=max_k)
            return MeasurePacingPlan(
                role="COOLDOWN",
                effective_meter=eff_meter,
                energy_level=0.48,
                slots=_refine_slots(slots, "COOLDOWN", eff_meter, allow_promote_16th=False),
                categories=cats,
                choreography_style="CALL_AND_RESPONSE_MIRROR"
            )

        eff_meter = max(10, selected_meter - 6)
        cats = [c for c in mapped_cats if c in ("Holds", "Runs", "Stairs")] or mapped_cats
        return MeasurePacingPlan(
            role="ENDING",
            effective_meter=eff_meter,
            energy_level=0.30,
            slots=_refine_slots([("1/4", 4.0)], "ENDING", eff_meter, allow_promote_16th=False),
            categories=cats,
            choreography_style="ANCHOR_HOLD"
        )
