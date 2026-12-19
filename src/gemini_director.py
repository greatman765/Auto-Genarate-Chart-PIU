import os
import json
import time
import base64
import shutil
import tempfile
import subprocess
import mimetypes
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Callable, Tuple
import requests

from src.section_planner import MeasurePacingPlan
from src.genre_manager import MusicGenre, KPopLayoutPolicy, ChillLayoutPolicy
from src.piu_knowledge import build_ai_knowledge_block


@dataclass
class GeminiPhraseDirective:
    start_measure: int
    end_measure: int
    section_label: str
    effective_meter: int
    rhythm_mode: str
    choreography_style: str
    accent_jumps: List[int] = field(default_factory=list)  # Danh sách measure có câu nhấn Jump theo lời hát/trống ("la ta ta tá tà")
    drop_skill: str = ""                                   # Skill chủ đạo nghe từ nhạc (CADENCE_JUMP / BUILD_8_TO_16 / BRACKET_RUN / DRILL_SURGE / TECH_TWIST / STAIRS_SWEEP / HOLD_STREAM)


class GeminiChartDirector:
    """
    Biên đạo trưởng AI (Gemini Multimodal Audio):
    Gửi trực tiếp file nhạc + bản đồ khuôn nhịp (Measure Timeline) lên Gemini để AI nghe cảm xúc,
    nhạc cụ, vocal, báo trống (build-up/drop) và lên kịch bản biên đạo từng câu nhạc như stepartist người thật.
    """
    KEY_CONFIG_PATH = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "assets", "config", "gemini_key.json")
    )
    MODELS_PRIORITY = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-flash-lite-latest",
    ]
    INLINE_AUDIO_LIMIT_BYTES = 6 * 1024 * 1024  # <= 6 MB: gửi trực tiếp inline_data trong 1 request duy nhất!
    MAX_TOTAL_AUDIO_AI_SEC = 55.0               # Trần thời gian cứng chống treo 100%

    @staticmethod
    def _find_ffmpeg() -> Optional[str]:
        """Tự động tìm ffmpeg (PATH, thư mục dự án, Desktop, C:\\ffmpeg) để nén audio siêu nhẹ."""
        found = shutil.which("ffmpeg")
        if found:
            return found
        proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        desktop_dir = os.path.join(os.path.expanduser("~"), "Desktop")
        candidates = [
            os.path.join(proj_dir, "ffmpeg.exe"),
            os.path.join(proj_dir, "bin", "ffmpeg.exe"),
            r"C:\ffmpeg\bin\ffmpeg.exe",
            os.path.join(desktop_dir, "ffmpeg", "bin", "ffmpeg.exe"),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        ff_desk = os.path.join(desktop_dir, "ffmpeg")
        if os.path.isdir(ff_desk):
            for root, dirs, files in os.walk(ff_desk):
                if "ffmpeg.exe" in files:
                    return os.path.join(root, "ffmpeg.exe")
                if root.count(os.sep) - ff_desk.count(os.sep) >= 3:
                    dirs.clear()
        return None

    @classmethod
    def _prepare_compact_audio(
        cls,
        audio_path: str,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bytes, str]:
        """
        Nén file audio xuống bản siêu nhẹ (16kHz mono 32kbps MP3 ~0.5-1.2MB) để gửi inline 1-shot lên Gemini.
        Triệt tiêu hoàn toàn lỗi upload chậm / treo Google Files API.
        """
        orig_size = os.path.getsize(audio_path)
        orig_mb = orig_size / (1024 * 1024)
        orig_mime = cls._guess_mime(audio_path)

        # Nếu file gốc vốn đã rất nhẹ (< 1.5 MB) và là MP3/OGG thì dùng thẳng
        if orig_size <= int(1.5 * 1024 * 1024) and orig_mime in ("audio/mpeg", "audio/ogg"):
            with open(audio_path, "rb") as f:
                return f.read(), orig_mime

        ffmpeg_bin = cls._find_ffmpeg()
        if ffmpeg_bin:
            tmp_mp3 = None
            try:
                fd, tmp_mp3 = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
                if log_fn:
                    log_fn(f"[GEMINI AI] Đang nén nhẹ audio ({orig_mb:.1f} MB -> 16kHz mono 32kbps) để AI nghe siêu tốc...")
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", audio_path, "-t", "420", "-ac", "1", "-ar", "16000", "-b:a", "32k",
                        tmp_mp3,
                    ],
                    capture_output=True,
                    timeout=18,
                    creationflags=creation_flags,
                )
                if proc.returncode == 0 and os.path.exists(tmp_mp3) and os.path.getsize(tmp_mp3) > 1024:
                    with open(tmp_mp3, "rb") as f:
                        comp_bytes = f.read()
                    if log_fn:
                        log_fn(f"[GEMINI AI] Nén xong còn {len(comp_bytes)/1024:.0f} KB (giảm {orig_size/max(1,len(comp_bytes)):.1f}x) -> gửi trực tiếp!")
                    return comp_bytes, "audio/mpeg"
            except Exception as comp_err:
                if log_fn:
                    log_fn(f"  [WARN] Nén ffmpeg không thành công ({comp_err}), chuyển sang fallback...")
            finally:
                if tmp_mp3 and os.path.exists(tmp_mp3):
                    try:
                        os.remove(tmp_mp3)
                    except OSError:
                        pass

        # Fallback thuần Python không cần ffmpeg (nếu file > 4.5MB): WAV 8kHz mono 8-bit PCM (~8KB/s)
        if orig_size > int(4.5 * 1024 * 1024):
            try:
                import io
                import wave
                import numpy as np
                import librosa
                if log_fn:
                    log_fn(f"[GEMINI AI] Đang hạ mẫu audio bằng Python ({orig_mb:.1f} MB -> WAV 8kHz mono)...")
                y_low, _ = librosa.load(audio_path, sr=8000, mono=True, duration=360.0)
                pcm8 = np.clip((y_low * 127.0) + 128.0, 0, 255).astype(np.uint8)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(1)
                    wf.setframerate(8000)
                    wf.writeframes(pcm8.tobytes())
                wav_bytes = buf.getvalue()
                if log_fn:
                    log_fn(f"[GEMINI AI] Hạ mẫu xong còn {len(wav_bytes)/1024:.0f} KB!")
                return wav_bytes, "audio/wav"
            except Exception:
                pass

        with open(audio_path, "rb") as f:
            return f.read(), orig_mime

    @staticmethod
    def _is_fatal_auth_error(status_code: int, body_text: str) -> bool:
        if status_code in (401, 403):
            return True
        low = (body_text or "").lower()
        return status_code == 400 and any(k in low for k in ("api_key_invalid", "api key not valid", "invalid api key"))

    @classmethod
    def load_saved_api_key(cls) -> str:
        env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if env_key.strip():
            return env_key.strip()
        if os.path.exists(cls.KEY_CONFIG_PATH):
            try:
                with open(cls.KEY_CONFIG_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return str(data.get("api_key", "")).strip()
            except Exception:
                return ""
        return ""

    @classmethod
    def save_api_key(cls, api_key: str) -> None:
        os.makedirs(os.path.dirname(cls.KEY_CONFIG_PATH), exist_ok=True)
        with open(cls.KEY_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"api_key": api_key.strip()}, f, indent=2)

    @staticmethod
    def _guess_mime(audio_path: str) -> str:
        ext = os.path.splitext(audio_path)[1].lower()
        if ext == ".mp3":
            return "audio/mpeg"
        if ext == ".ogg":
            return "audio/ogg"
        if ext == ".wav":
            return "audio/wav"
        guessed, _ = mimetypes.guess_type(audio_path)
        return guessed or "audio/mpeg"

    @classmethod
    def _upload_audio_file(cls, audio_path: str, api_key: str, log_fn: Optional[Callable[[str], None]] = None) -> Dict[str, str]:
        mime_type = cls._guess_mime(audio_path)
        file_size = os.path.getsize(audio_path)
        file_size_mb = file_size / (1024 * 1024)
        display_name = os.path.basename(audio_path)

        if log_fn:
            log_fn(f"[GEMINI AI] Đang upload audio '{display_name}' ({file_size_mb:.1f} MB) lên Google AI... (vui lòng đợi khoảng 10-25s)")

        # Khởi tạo resumable upload chuẩn của Gemini File API
        start_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={api_key}"
        headers = {
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(file_size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        r_init = requests.post(
            start_url,
            headers=headers,
            json={"file": {"display_name": display_name}},
            timeout=(6, 15),
        )
        if r_init.status_code >= 400:
            raise RuntimeError(f"Gemini Upload Init lỗi ({r_init.status_code}): {r_init.text[:240]}")

        upload_url = r_init.headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise RuntimeError("Không nhận được X-Goog-Upload-URL từ Gemini API.")

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        up_headers = {
            "Content-Length": str(file_size),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        r_up = requests.post(upload_url, headers=up_headers, data=audio_bytes, timeout=(8, 30))
        if r_up.status_code >= 400:
            raise RuntimeError(f"Gemini Audio Upload lỗi ({r_up.status_code}): {r_up.text[:240]}")

        file_info = r_up.json().get("file", {})
        file_uri = file_info.get("uri", "")
        file_name = file_info.get("name", "")

        if log_fn:
            log_fn(f"[GEMINI AI] Upload hoàn tất ({file_size_mb:.1f} MB)! AI đang sẵn sàng biên đạo...")

        # Đợi trạng thái ACTIVE nếu server đang xử lý
        for _ in range(10):
            state = file_info.get("state", "ACTIVE")
            if state == "ACTIVE":
                break
            time.sleep(1.0)
            r_chk = requests.get(f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={api_key}", timeout=(5, 10))
            if r_chk.status_code == 200:
                file_info = r_chk.json()
        if file_info.get("state", "ACTIVE") != "ACTIVE":
            raise RuntimeError("Gemini File API xử lý audio quá hạn, chuyển sang Text Timeline.")

        return {"uri": file_uri, "name": file_name, "mime_type": mime_type}

    @classmethod
    def _delete_remote_file(cls, file_name: str, api_key: str) -> None:
        if not file_name:
            return
        try:
            requests.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={api_key}",
                timeout=(4, 8),
            )
        except Exception:
            pass

    @classmethod
    def direct_chart_from_audio(
        cls,
        audio_path: str,
        api_key: str,
        timing_map,
        total_measures: int,
        selected_meter: int,
        measure_drives: List[float],
        measure_rms: List[float],
        log_fn: Optional[Callable[[str], None]] = None,
        ml_stream_hints: Optional[Dict[int, dict]] = None,
        song_title: str = "",
        music_genre: str = MusicGenre.EXPLOSIVE_EDM,
        measure_musical_ctx: Optional[List[dict]] = None,
        phrase_sim_map: Optional[Dict[int, int]] = None,
    ) -> List[GeminiPhraseDirective]:
        if not api_key or not api_key.strip():
            raise ValueError("Chưa nhập Gemini API Key.")
        api_key = api_key.strip()
        deadline = time.time() + cls.MAX_TOTAL_AUDIO_AI_SEC

        # Nén audio siêu nhẹ và ưu tiên gửi inline_data trong 1 request duy nhất (triệt tiêu lỗi treo upload/poll!)
        audio_bytes, audio_mime = cls._prepare_compact_audio(audio_path, log_fn=log_fn)
        uploaded = None
        if len(audio_bytes) <= cls.INLINE_AUDIO_LIMIT_BYTES:
            audio_part = {
                "inline_data": {
                    "mime_type": audio_mime,
                    "data": base64.b64encode(audio_bytes).decode("ascii"),
                }
            }
        else:
            uploaded = cls._upload_audio_file(audio_path, api_key, log_fn=log_fn)
            audio_part = {
                "file_data": {
                    "mime_type": uploaded["mime_type"],
                    "file_uri": uploaded["uri"],
                }
            }

        try:
            # Lập tóm tắt mốc thời gian từng nhóm 2 measure kèm tín hiệu Đôi Tai Offline (Vocal/Harmonic vs Trống, Pitch, Câu lặp)
            timeline_lines = []
            for m in range(0, total_measures, 2):
                m_end = min(total_measures - 1, m + 1)
                t0 = timing_map.beat_to_time(m * 4.0)
                t1 = timing_map.beat_to_time((m_end + 1) * 4.0)
                avg_d = sum(measure_drives[m:m_end + 1]) / max(1, m_end - m + 1)
                avg_r = sum(measure_rms[m:m_end + 1]) / max(1, m_end - m + 1)
                extra_tag = ""
                if measure_musical_ctx and m < len(measure_musical_ctx):
                    pr = measure_musical_ctx[m].get("percussive_ratio", 0.5)
                    mh = measure_musical_ctx[m].get("melody_height", 0.5)
                    voc = ", VOCAL_SUSTAINED" if measure_musical_ctx[m].get("is_vocal_sustained") else ""
                    extra_tag += f", drum={pr:.2f}, pitch={mh:.2f}{voc}"
                if phrase_sim_map and (m // 4) in phrase_sim_map and (m % 4 == 0):
                    extra_tag += f", REPEAT_OF_P{phrase_sim_map[m // 4]}"
                timeline_lines.append(
                    f"M{m:02d}-M{m_end:02d} [{t0:5.1f}s-{t1:5.1f}s]: drive={avg_d:.2f}, rms={avg_r:.2f}{extra_tag}"
                )
            timeline_str = "\n".join(timeline_lines)

            warm_lv = max(8, selected_meter - 4)
            mid_lv = max(9, selected_meter - 2)

            # Hướng dẫn theo thể loại (Chill / K-Pop / Bùng nổ EDM)
            if music_genre == MusicGenre.CHILL_SOFT or selected_meter <= 11:
                genre_guide = f"""
☕ ĐẶC THÙ THỂ LOẠI: CHILL / NHẸ NHÀNG / BALLAD (BÀI HÁT: {song_title or 'Chill Song'})
- Người dùng muốn một bản chart ÊM DỊU, THƯ GIÃN, bám chặt giai điệu và giọng hát.
- TUYỆT ĐỐI CẤM dùng STREAM_16TH và BURST_MIX!
- Chỉ dùng REST, HOLD_LYRICAL (rất nhiều Hold ngân nghỉ ở câu lắng và trước điệp khúc), GROOVE_8TH nhẹ nhàng và bước 1/4 thoáng chân.
"""
            elif music_genre == MusicGenre.KPOP_VOCAL:
                genre_guide = f"""
🌟 ĐẶC THÙ THỂ LOẠI: K-POP / POP VOCAL (BÀI HÁT: {song_title or 'K-Pop Song'})
- Đây là bài hát có ca sĩ hát, giai điệu bắt tai, phong cách vũ đạo Pump It Up chuẩn Andamiro.
- Ở Intro / Verse / Pre-chorus: NGHE KỸ TỪNG ÂM TIẾT LỜI HÁT! Dùng GROOVE_8TH, SYNCOPATED và ĐẶC BIỆT LÀ CADENCE_JUMP (đi 2-3 nốt đơn theo lời "la ta ta" rồi dậm Jump 2 chân đúng tiếng nhấn "tá tà"!) + HOLD_LYRICAL khi ca sĩ ngân giọng. TUYỆT ĐỐI KHÔNG tung Bracket/Drill/16th ở đoạn mở đầu đang chill!
- Trước cú Drop / Điệp khúc: dùng BUILD_8_TO_16 (1/8 gấp lên 1/16 vô Drop) hoặc BUILD_AND_STOP (Hold lấy đà đột phá).
- Đúng Điệp khúc / Drop nổ (kể cả Drop 1 ở ~25%-40% bài!): Ở cấp S{selected_meter}, nếu S{selected_meter} >= 16 thì MỚI bung kỹ năng cao cấp (STREAM_16TH / BURST_MIX kèm CRUX_PEAK/BRACKET_RUN ở S18+, DRILL_SURGE, TECH_TWIST, STAIRS_SWEEP), sau tối đa 3 khuôn 1/16 chèn 1 khuôn nghỉ thở (CADENCE_JUMP / HOLD_STREAM tối đa 1 lần cả bài)!
- Tuyệt đối cấm spam nốt chùm 3 nút!
"""
            else:
                genre_guide = f"""
⚡ ĐẶC THÙ THỂ LOẠI: BÙNG NỔ / EDM / SPEEDCORE (BÀI HÁT: {song_title or 'EDM Song'})
- Đoạn đầu đang chill / dạo nhạc: giữ GROOVE_8TH / CADENCE_JUMP / HOLD_LYRICAL êm chân, CHƯA tung skill khó quá sớm!
- Trước mỗi cú Drop: dùng BUILD_8_TO_16 (nửa khuôn 1/8 tăng tốc lên 1/16 vô Drop) hoặc BUILD_AND_STOP (Hold nghỉ lấy đà đột phá).
- Đúng đoạn Drop / Climax nổ (kể cả Drop 1 lẫn Drop 2, Final Drop): bung hết kỹ năng S{selected_meter} theo đúng âm thanh nghe thấy (CRUX_PEAK/BRACKET_RUN khi bass nảy mạnh ở S18+, DRILL_SURGE khi snare/synth dồn 2 nốt lặp nhanh, TECH_TWIST khi giai điệu đảo nhanh, STAIRS_SWEEP khi chạy thang âm).
- Tuyệt đối cấm spam nốt chùm 3 nút (tối đa 2 panel cùng lúc: jump hoặc 2-panel bracket)!
"""

            # Gợi ý hướng Run từ model ML (optional, cache directives không đổi).
            hint_lines = []
            for m, hint in sorted((ml_stream_hints or {}).items()):
                label = str(hint.get("label", "MIXED"))
                if label not in ("FORWARD", "REVERSE"):
                    continue
                hint_lines.append(f"M{int(m):02d}={label}({float(hint.get('confidence', 0.0)):.2f})")
            ml_hint_block = ""
            if hint_lines:
                ml_hint_block = (
                    "GỢI Ý HƯỚNG STREAM TỪ MODEL ML: " + ", ".join(hint_lines) + "\n"
                    "Ưu tiên các hướng này khi drive cho phép nhưng KHÔNG được vi phạm quy tắc Run ở trên."
                )

            prompt = f"""[VAI TRÒ: AI 1 - STEPASTIST SÁNG TÁC (MAKER)]
Bạn là Stepartist chuyên nghiệp hàng đầu của game nhảy Pump It Up (Andamiro).
Hãy NGHE KỸ file nhạc đính kèm và thiết kế kịch bản biên đạo bước nhảy Single cấp độ S{selected_meter} giàu nhạc tính và bay bổng nhất cho toàn bộ {total_measures} khuôn nhạc (từ measure 0 đến measure {total_measures - 1}).
Bản thảo của bạn sau khi hoàn thành sẽ được chuyển trực tiếp sang AI 2 (Trưởng Ban Giám Khảo Quốc Tế) để thẩm định và chấm điểm 3 trụ cột (Cảm âm, Thể lực, Bố cục).

Dưới đây là bảng mốc thời gian thực (giây) chính xác của từng khuôn nhạc (Measure):
{timeline_str}

QUY TẮC TƯ DUY NHƯ STEPMAKER NGƯỜI THẬT KHI NGHE FILE MP3 NÀY:
{genre_guide}
{build_ai_knowledge_block(selected_meter, for_judge=False)}
1. QUY TRÌNH 4 GIAI ĐOẠN CHUẨN STEPMAKER ANDAMIRO:
   - GIAI ĐOẠN A (Intro & Mở bài chill ~15-20% đầu, trừ Boss Stamina S21+ đã nổ mạnh từ đầu):
     + Khởi động êm chân ở tầm S{warm_lv}, dùng REST / HOLD_LYRICAL / GROOVE_8TH / CADENCE_JUMP (CALL_AND_RESPONSE_MIRROR).
     + TUYỆT ĐỐI CẤM tung STREAM_16TH, BRACKET_RUN, DRILL_SURGE hay HOLD_STREAM khi nhạc đầu bài đang chill!
   - GIAI ĐOẠN B (Verse / Pre-chorus — CẢM NHẠC THEO CA TỪ & PHÁCH NHẤN):
     + Lắng nghe thật kỹ giai điệu hát và trống nhấn: những chỗ có tiết tấu kiểu "la ta ta tá tà" (2-3 âm tiết đi lên rồi đập mạnh 1 tiếng) -> DÙNG rhythm_mode="CADENCE_JUMP" (hoặc ghi cụ thể các số khuôn đó vào mảng "accent_jumps": [m1, m2]) với choreography_style="CADENCE_JUMP" để tool rải 2-3 nốt đơn rồi dậm Jump 2 chân đúng tiếng nhấn!
     + Đoạn nhạc lắng / vocal ngân / breakdown -> BẮT BUỘC dùng HOLD_LYRICAL (cây Hold nghỉ hồi sức).
   - GIAI ĐOẠN C (1-2 khuôn ngay trước cú Drop — TẠO ĐÀ ĐỘT PHÁ):
     + Nếu nghe tiếng trống dồn gấp dần vào Drop -> dùng rhythm_mode="BUILD_8_TO_16", drop_skill="BUILD_8_TO_16" (1/8 gấp nhịp lên 1/16 vô thẳng Drop!).
     + Nếu nghe nhạc lắng đột ngột / riser trước Drop lớn -> dùng rhythm_mode="BUILD_AND_STOP" (Hold lấy đà đột phá!).
   - GIAI ĐOẠN D (ĐÚNG ĐOẠN DROP / ĐIỆP KHÚC NỔ — KỂ CẢ DROP 1 Ở NỬA ĐẦU BÀI!):
     + CHỈ KHI NHẠC BÙNG NỔ DROP / CHORUS mới tung skill khó của S{selected_meter}! Hãy chia nhỏ câu Drop mỗi 2-4 khuôn để xoay vòng kỹ năng khớp với tiếng nhạc bạn nghe được:
       * Tiếng bass/kick nảy mạnh đầu Drop (chỉ khi S{selected_meter} >= 18) -> choreography_style="CRUX_PEAK", drop_skill="BRACKET_RUN" (Bracket Run -> 1/16!).
       * Tiếng snare/synth dồn lặp 2 nốt tốc độ cao -> choreography_style="DRILL_SURGE", drop_skill="DRILL_SURGE" (Drill 2-panel 1/16!).
       * Giai điệu chạy cuộn / đổi hướng gắt -> choreography_style="TECH_TWIST", drop_skill="TECH_TWIST" (Crossover Twist 1/16!).
       * Giai điệu chạy thang âm lên/xuống mượt -> choreography_style="STAIRS_SWEEP", drop_skill="STAIRS_SWEEP" (Cầu thang 5 panel!).
       * Kỹ năng HOLD_STREAM (cây Hold đi chân): CHỈ ĐƯỢC DÙNG TỐI ĐA 1 LẦN DUY NHẤT (1-2 khuôn) trong cả bài ở giữa Drop, không lạm dụng!
     + ĐỐI VỚI CẤP S15–S20: cấm 16th stream dài quá 4 measure liên tiếp — cứ sau 2-3 khuôn STREAM_16TH hãy chèn 1 khuôn CADENCE_JUMP hoặc BURST_MIX để người chơi thở!
     + ĐẶC QUYỀN BOSS STAMINA (S21–S23): Cho phép STREAM_16TH dài xuyên suốt các đoạn Drop/Climax cao trào miễn luân phiên chân TRÁI/PHẢI 100%!
     + QUY TẮC RUN BẮT BUỘC: mọi Run/STREAM_16TH luân phiên chân TRÁI/PHẢI liên tục theo 7→9→5→1→3 (panel 0→1→2→3→4) hoặc chiều ngược 3→1→5→9→7; cấm cùng chân dẫm 2 lane mới liên tiếp (double-step), cấm ghép slot gượng; đối với S15-S20: cấm 16th stream dài quá 4 measure liên tiếp; đối với S21+: cho phép marathon stream.
2. Đoạn Hạ Nhiệt Cuối Bài & Outro: giảm dần về S{warm_lv} (GROOVE_8TH -> HOLD_LYRICAL -> REST).
3. Phủ kín liên tục từ start_measure=0 đến end_measure={total_measures - 1} không bỏ sót khuôn nào (mỗi phân đoạn dài từ 1 đến 8 measures để bám sát nhạc nhất).

{ml_hint_block}

Trả về ĐÚNG JSON object theo cấu trúc sau (không kèm markdown):
{{
  "phrases": [
    {{
      "start_measure": 0,
      "end_measure": 7,
      "section_label": "Mô tả ngắn tiếng nhạc/lời hát bạn nghe được bằng tiếng Việt",
      "effective_meter": {warm_lv},
      "rhythm_mode": "REST | HOLD_LYRICAL | HOLD_STREAM | GROOVE_8TH | CADENCE_JUMP | SYNCOPATED | BUILD_8_TO_16 | BUILD_AND_STOP | BURST_MIX | STREAM_16TH",
      "choreography_style": "CALL_AND_RESPONSE_MIRROR | CADENCE_JUMP | SMOOTH_SWEEP | STAIRS_SWEEP | TECH_TWIST | DRILL_SURGE | CRUX_PEAK | ANCHOR_HOLD | HOLD_STREAM",
      "accent_jumps": [3, 7],
      "drop_skill": "NONE | CADENCE_JUMP | BUILD_8_TO_16 | BRACKET_RUN | DRILL_SURGE | TECH_TWIST | STAIRS_SWEEP | HOLD_STREAM"
    }}
  ]
}}"""

            last_err = ""
            raw_json = None
            for model_name in cls.MODELS_PRIORITY:
                remaining_budget = deadline - time.time()
                if remaining_budget < 8.0:
                    last_err = f"Hết quỹ thời gian chờ AI ({cls.MAX_TOTAL_AUDIO_AI_SEC:.0f}s) -> tự động chuyển Offline."
                    break
                if log_fn:
                    log_fn(f"[GEMINI AI] Đang nghe trực tiếp audio & biên đạo qua {model_name} (tối đa {min(42, int(remaining_budget))}s)...")
                gen_cfg: Dict[str, Any] = {
                    "temperature": 0.25,
                    "responseMimeType": "application/json",
                }
                # Tắt thinking dài trên Gemini 2.5 để trả JSON siêu nhanh (~6-15s), không bao giờ đứng im!
                if "2.5" in model_name:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                payload = {
                    "contents": [
                        {
                            "parts": [
                                audio_part,
                                {"text": prompt},
                            ]
                        }
                    ],
                    "generationConfig": gen_cfg,
                }
                gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
                read_to = max(10.0, min(42.0, remaining_budget))
                try:
                    resp = requests.post(gen_url, json=payload, timeout=(8, read_to))
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = (
                            data.get("candidates", [{}])[0]
                            .get("content", {})
                            .get("parts", [])
                        )
                        text_out = "".join(p.get("text", "") for p in parts if "text" in p)
                        if text_out:
                            cleaned = text_out.strip()
                            if "```" in cleaned:
                                start = cleaned.find("{")
                                end = cleaned.rfind("}")
                                if start != -1 and end != -1 and end > start:
                                    cleaned = cleaned[start:end + 1]
                            try:
                                raw_json = json.loads(cleaned)
                                break
                            except Exception as parse_e:
                                last_err = f"JSON parse error from {model_name}: {parse_e}"
                                if log_fn:
                                    log_fn(f"  ⚠️ {model_name} trả JSON chưa chuẩn, thử model tiếp theo...")
                    else:
                        if cls._is_fatal_auth_error(resp.status_code, resp.text):
                            raise PermissionError(
                                f"API Key Gemini không hợp lệ hoặc bị từ chối (HTTP {resp.status_code}). Kiểm tra lại Key!"
                            )
                        last_err = f"{model_name} ({resp.status_code}): {resp.text[:200]}"
                        if log_fn:
                            log_fn(f"  ⚠️ {model_name} trả mã {resp.status_code}, chuyển model tiếp theo...")
                except PermissionError:
                    raise
                except Exception as net_e:
                    last_err = f"{model_name} timeout/kết nối lỗi: {net_e}"
                    if log_fn:
                        log_fn(f"  ⚠️ {model_name} quá hạn ({int(read_to)}s), chuyển model tiếp theo...")
                    continue

            if not raw_json or "phrases" not in raw_json:
                raise RuntimeError(f"Gemini không trả về kịch bản hợp lệ. Chi tiết: {last_err}")

            directives: List[GeminiPhraseDirective] = []
            for item in raw_json["phrases"]:
                s_m = max(0, min(total_measures - 1, int(item.get("start_measure", 0))))
                e_m = max(s_m, min(total_measures - 1, int(item.get("end_measure", s_m))))
                eff_m = int(item.get("effective_meter", selected_meter))
                if eff_m > 0:
                    eff_m = max(8, min(selected_meter, eff_m))
                raw_aj = item.get("accent_jumps", [])
                accent_jumps: List[int] = []
                if isinstance(raw_aj, list):
                    for jm in raw_aj:
                        try:
                            jmi = int(jm)
                            if s_m <= jmi <= e_m:
                                accent_jumps.append(jmi)
                        except (TypeError, ValueError):
                            pass
                d_skill = str(item.get("drop_skill", "") or "").upper().strip()
                if d_skill == "NONE":
                    d_skill = ""
                directives.append(
                    GeminiPhraseDirective(
                        start_measure=s_m,
                        end_measure=e_m,
                        section_label=str(item.get("section_label", "Phrase")),
                        effective_meter=eff_m,
                        rhythm_mode=str(item.get("rhythm_mode", "GROOVE_8TH")).upper().strip(),
                        choreography_style=str(item.get("choreography_style", "CALL_AND_RESPONSE_MIRROR")).upper().strip(),
                        accent_jumps=sorted(set(accent_jumps)),
                        drop_skill=d_skill,
                    )
                )

            if log_fn:
                for d in directives:
                    t0 = timing_map.beat_to_time(d.start_measure * 4.0)
                    t1 = timing_map.beat_to_time((d.end_measure + 1) * 4.0)
                    extra = ""
                    if d.drop_skill:
                        extra += f" skill={d.drop_skill}"
                    if d.accent_jumps:
                        extra += f" jumps={d.accent_jumps}"
                    log_fn(
                        f"  • M{d.start_measure:02d}-M{d.end_measure:02d} ({t0:4.1f}s-{t1:4.1f}s) | "
                        f"S{d.effective_meter} {d.rhythm_mode} [{d.choreography_style}]{extra} -> {d.section_label}"
                    )
            return directives
        finally:
            if uploaded:
                cls._delete_remote_file(uploaded.get("name", ""), api_key)

    @staticmethod
    def directive_to_measure_plan(
        directive: GeminiPhraseDirective,
        measure_idx: int,
        selected_meter: int,
        timing_map,
        mapped_cats: List[str],
        level_profiles: Dict[str, Any],
        drive: float = 0.8,
        rms_val: float = 0.6,
        total_measures: int = 100,
        ml_measure_probs: Any = None,
        music_genre: str = MusicGenre.EXPLOSIVE_EDM
    ) -> MeasurePacingPlan:
        """
        Chuyển kịch bản câu nhạc của Gemini thành kế hoạch lưới nhịp thực tế cho từng measure,
        đồng thời áp dụng CHỐT CHẶN CẢM ÂM THỰC TẾ:
        - Nhạc êm / vắng trống (drive < 0.60): TUYỆT ĐỐI CẤM SẤY, dùng HOLD hoặc REST.
        - Nhạc tiết tấu 8th thông thường (0.60 <= drive < 0.75): Tự động ép hạ STREAM_16TH về GROOVE_8TH hoặc BURST_MIX.
        - Cao trào thực sự (drive >= 0.75): Mới cho phép sấy STREAM_16TH, và tuân thủ chu kỳ thở 4 khuôn.
        """
        mode = str(directive.rhythm_mode or "GROOVE_8TH").upper().strip()
        style = str(directive.choreography_style or "CALL_AND_RESPONSE_MIRROR").upper().strip()
        drop_skill = str(getattr(directive, "drop_skill", "") or "").upper().strip()
        accent_jumps = set(getattr(directive, "accent_jumps", None) or [])
        if mode == "REST" or directive.effective_meter <= 0:
            return MeasurePacingPlan(
                role="REST",
                effective_meter=selected_meter,
                energy_level=0.0,
                slots=[],
                categories=[],
                choreography_style="AUTO",
            )

        # 1. CHỐT CHẶN ÂM HỌC: Nghỉ hoàn toàn khi bài hát im lặng hoặc đã hết nhạc ở đoạn outro
        if rms_val < 0.12 or (measure_idx >= max(0, total_measures - 8) and (drive < 0.18 or rms_val < 0.22)):
            return MeasurePacingPlan(
                role="REST",
                effective_meter=selected_meter,
                energy_level=0.0,
                slots=[],
                categories=[]
            )

        eff_m = max(8, min(selected_meter, directive.effective_meter))
        m_sec = max(0.25, timing_map.beat_to_time((measure_idx + 1) * 4.0) - timing_map.beat_to_time(measure_idx * 4.0))
        nps_16th = 16.0 / m_sec
        max_nps = float(level_profiles.get(f"S{eff_m}", {}).get("max_nps", 13.0))
        p_rel = measure_idx - directive.start_measure
        p4 = measure_idx % 4  # Khóa chu kỳ thở 4 khuôn vào lưới nhạc toàn bài tránh tràn stream qua ranh directive

        is_chill = (music_genre == MusicGenre.CHILL_SOFT) or (selected_meter <= 10)
        is_kpop = (music_genre == MusicGenre.KPOP_VOCAL)

        # Đồng bộ drop_skill sang style tương ứng nếu style đang chung chung
        if drop_skill == "BRACKET_RUN" and selected_meter >= 18:
            style = "CRUX_PEAK"
        elif drop_skill in ("DRILL_SURGE", "TECH_TWIST", "STAIRS_SWEEP", "CADENCE_JUMP", "HOLD_STREAM"):
            style = drop_skill

        # 2. CẢM NHẬN ÂM THANH THỰC TẾ (Acoustic Stream Gate — tôn trọng đôi tai nghe MP3 của Gemini):
        if is_chill:
            # Nhạc Chill / S8-S10: cấm tuyệt đối sấy 16th/burst, phân tầng rõ S8 < S9 < S10!
            if mode in ("STREAM_16TH", "BURST_MIX", "SYNCOPATED", "BUILD_8_TO_16"):
                mode = "HOLD_LYRICAL" if (p4 == 3 or drive < 0.50) else "GROOVE_8TH"
            if mode == "GROOVE_8TH":
                if selected_meter <= 8:
                    c_slots = [("HOLD_RECOVERY", 4.0)] if p4 == 3 else [("1/4", 4.0)]
                elif selected_meter == 9:
                    c_slots = [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)] if p4 == 3 else (
                        [("1/4", 2.0), ("1/8", 2.0)] if (drive >= 0.62 and p4 in (0, 2)) else [("1/4", 4.0)]
                    )
                else:
                    c_slots = [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)] if p4 == 3 else (
                        [("1/8", 4.0)] if drive >= 0.64 else [("1/4", 2.0), ("1/8", 2.0)]
                    )
                return MeasurePacingPlan(
                    role="WARMUP" if p4 == 0 else "RAMP",
                    effective_meter=eff_m,
                    energy_level=0.35 if selected_meter <= 9 else 0.45,
                    slots=c_slots,
                    categories=["Holds", "Runs", "Stairs"],
                    choreography_style="ANCHOR_HOLD" if p4 == 3 else "SMOOTH_SWEEP",
                )
        elif selected_meter <= 12:
            # S11-S12: tuyệt đối không 1/16 — S11 pha 1/4+1/8 êm, S12 chạy 1/8 mượt + cadence Jump!
            if mode in ("STREAM_16TH", "BURST_MIX", "SYNCOPATED", "BUILD_8_TO_16"):
                mode = "CADENCE_JUMP" if (p4 == 3 and selected_meter == 12) else "GROOVE_8TH"
        elif selected_meter >= 21:
            # S21-S23 Boss Stamina (cả EDM lẫn Pop khi user chọn thẳng Boss S21-S23!): giữ lực marathon mạnh
            if (drive < 0.35 or rms_val < 0.12) and mode in ("STREAM_16TH", "BURST_MIX", "BUILD_AND_STOP", "BUILD_8_TO_16"):
                mode = "HOLD_LYRICAL"
            elif drive < 0.48 and mode == "STREAM_16TH":
                mode = "BURST_MIX"
            elif drive >= (0.64 if selected_meter >= 22 else 0.72) and rms_val >= 0.48 and mode in ("GROOVE_8TH", "SYNCOPATED", "BURST_MIX"):
                mode = "STREAM_16TH" if measure_idx >= 4 else mode
                eff_m = max(eff_m, selected_meter - 1)
        else:
            # Chỉ can thiệp khi nhạc thực sự quá lắng (tránh bóp nghẹt cú Drop mà Gemini đã nghe trực tiếp trong MP3!)
            if (drive < 0.54 or rms_val < 0.18) and mode in ("STREAM_16TH", "BURST_MIX", "BUILD_AND_STOP", "BUILD_8_TO_16"):
                mode = "HOLD_LYRICAL"
            elif drive < 0.70 and mode == "STREAM_16TH":
                mode = "BURST_MIX" if (drive >= 0.62 and eff_m >= 15) else "GROOVE_8TH"

        # Bảo vệ mở bài chill: 15% đầu bài (khi nhạc thực sự đang êm drive < 0.76 & rms < 0.68) cấm tung Bracket/Stream 16th sớm
        if measure_idx < max(6, int(total_measures * 0.15)) and selected_meter < 21 and drive < 0.76 and rms_val < 0.68:
            if mode in ("STREAM_16TH", "BURST_MIX"):
                mode = "CADENCE_JUMP" if (measure_idx in accent_jumps or p4 == 3) else "GROOVE_8TH"
            if drop_skill == "BRACKET_RUN":
                drop_skill = ""
            if style == "CRUX_PEAK":
                style = "CALL_AND_RESPONSE_MIRROR"

        if mode == "HOLD_LYRICAL":
            cats = ["Holds"]
            return MeasurePacingPlan(
                role="BREAKDOWN",
                effective_meter=max(10, eff_m - 4),
                energy_level=0.18,
                slots=[("HOLD_RECOVERY", 2.0), ("HOLD_RECOVERY", 2.0)] if (p_rel % 2 == 0) else [("1/4", 2.0), ("HOLD_RECOVERY", 2.0)],
                categories=cats,
                choreography_style="ANCHOR_HOLD",
            )

        if mode == "HOLD_STREAM":
            cats = ["HoldStreams", "Twists", "Runs", "Jumps"]
            return MeasurePacingPlan(
                role="RAMP" if p_rel < 1 else "CLIMAX",
                effective_meter=eff_m,
                energy_level=0.78,
                slots=[("HOLD_STREAM", 2.0), ("1/8" if eff_m < 18 else "1/16", 2.0)],
                categories=cats,
                choreography_style="HOLD_STREAM",
            )

        if mode == "BUILD_8_TO_16" or drop_skill == "BUILD_8_TO_16":
            # Khuôn báo trống vô Drop kinh điển: nửa đầu 1/8 (hoặc Hold 2b) gấp tốc lên 1/16 thẳng vào Beat 0 Drop!
            cats = [c for c in mapped_cats if c in ("Drills", "Stairs", "Runs", "Twists")] or ["Drills", "Stairs", "Runs"]
            slots = [("1/8", 2.0), ("1/16", 2.0)] if eff_m >= 15 else [("1/8", 2.0), ("1/8", 2.0)]
            return MeasurePacingPlan(
                role="BUILD",
                effective_meter=eff_m,
                energy_level=0.78,
                slots=slots,
                categories=cats,
                choreography_style="DRILL_SURGE" if (eff_m >= 16 and style not in ("STAIRS_SWEEP", "SMOOTH_SWEEP")) else style,
            )

        if mode == "BUILD_AND_STOP":
            is_last_bar = measure_idx == directive.end_measure
            cats = [c for c in mapped_cats if c in ("Runs", "Stairs", "Drills", "Holds")] or mapped_cats
            if is_last_bar:
                # Bar cuối của Build-up: Hold 2 beat lấy đà -> 1/16 roll (hoặc Hold 4 beat nếu nhạc lắng)
                if eff_m >= 16 and drive >= 0.65:
                    slots = [("HOLD_RECOVERY", 2.0), ("1/16", 2.0)]
                    cats = ["Holds", "Drills", "Runs"]
                    b_style = "DRILL_SURGE"
                else:
                    slots = [("HOLD_RECOVERY", 4.0)]
                    cats = ["Holds"]
                    b_style = "ANCHOR_HOLD"
                return MeasurePacingPlan(
                    role="BUILD_RECOVERY",
                    effective_meter=eff_m,
                    energy_level=0.68,
                    slots=slots,
                    categories=cats,
                    choreography_style=b_style,
                )
            else:
                slots = [("1/8", 2.0), ("1/16" if (eff_m >= 16 and drive >= 0.66) else "1/8", 2.0)]
                return MeasurePacingPlan(
                    role="BUILD",
                    effective_meter=eff_m,
                    energy_level=0.74,
                    slots=slots,
                    categories=cats,
                    choreography_style="DRILL_SURGE" if eff_m >= 16 else style,
                )

        if mode == "CADENCE_JUMP" or (mode in ("GROOVE_8TH", "SYNCOPATED") and (style == "CADENCE_JUMP" or measure_idx in accent_jumps)):
            # Cảm nhạc theo ca từ/phách nhấn ("la ta ta tá tà -> 2-3 nốt đơn rồi Jump 2 chân nhấn phách!")
            cats = [c for c in mapped_cats if c in ("Jumps", "Runs", "Stairs", "Twists")] or ["Jumps", "Runs", "Stairs"]
            if "Jumps" not in cats:
                cats.append("Jumps")
            slots = [("1/8", 2.0), ("cadence_jump", 2.0)] if (p_rel % 2 == 0) else [("cadence_jump", 2.0), ("1/8", 2.0)]
            return MeasurePacingPlan(
                role="GROOVE",
                effective_meter=eff_m,
                energy_level=0.58,
                slots=slots,
                categories=cats,
                choreography_style="CADENCE_JUMP",
            )

        if mode == "GROOVE_8TH":
            cats = [c for c in mapped_cats if c in ("Runs", "Stairs", "Twists", "Jumps", "Drills")] or ["Runs", "Stairs", "Twists"]
            past_opening = measure_idx >= max(16, int(total_measures * 0.16))
            if selected_meter == 11:
                g_slots = [("1/4", 2.0), ("1/8", 2.0)] if (p4 in (0, 3) or drive < 0.56) else [("1/8", 2.0), ("1/8", 2.0)]
            elif selected_meter >= 16 and past_opening and drive >= 0.60 and p4 == 2 and nps_16th <= 11.8:
                g_slots = [("1/8", 2.0), ("1/16", 2.0)]
            else:
                g_slots = [("1/8", 2.0), ("1/8", 2.0)]
            return MeasurePacingPlan(
                role="GROOVE",
                effective_meter=eff_m,
                energy_level=0.50 if selected_meter <= 12 else 0.58,
                slots=g_slots,
                categories=cats,
                choreography_style=style,
            )

        if mode == "SYNCOPATED":
            cats = [c for c in mapped_cats if c in ("Runs", "Stairs", "Twists", "Jumps", "Drills")] or ["Runs", "Stairs", "Twists", "Jumps"]
            past_opening = measure_idx >= max(16, int(total_measures * 0.16))
            if selected_meter >= 16 and past_opening and drive >= 0.56 and p4 in (0, 2) and nps_16th <= 11.8:
                slots = [("syncopated", 2.0), ("1/16", 2.0)]
            else:
                slots = [("syncopated", 2.0), ("1/8", 2.0)] if (p_rel % 2 == 0) else [("1/8", 2.0), ("syncopated", 2.0)]
            return MeasurePacingPlan(
                role="SYNCOPATED",
                effective_meter=eff_m,
                energy_level=0.66,
                slots=slots,
                categories=cats,
                choreography_style=style,
            )

        if mode == "BURST_MIX":
            burst_allowed = ("Runs", "Stairs", "Twists", "Drills", "Jumps") + (("Brackets",) if selected_meter >= 18 else ())
            cats = [c for c in mapped_cats if c in burst_allowed] or ["Runs", "Twists", "Drills", "Stairs"]
            want_bracket = (selected_meter >= 18 and (drop_skill == "BRACKET_RUN" or style == "CRUX_PEAK") and p_rel % 2 == 0)
            want_skill_burst_bar = (
                selected_meter >= 16
                and (drop_skill in ("DRILL_SURGE", "TECH_TWIST", "STAIRS_SWEEP") or drive >= 0.70)
                and drive >= 0.70
                and p4 == 0
                and nps_16th <= 11.8
            )
            if want_bracket:
                if "Brackets" not in cats:
                    cats.append("Brackets")
                slots = [("bracket", 2.0), ("1/16", 2.0)]
            elif want_skill_burst_bar:
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif nps_16th > 11.8 and eff_m <= 19:
                slots = [("1/8", 2.0), ("1/16", 2.0)] if p4 == 0 else [("1/8", 2.0), ("1/8", 2.0)]
            elif p4 == 3:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
            else:
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            return MeasurePacingPlan(
                role="RAMP",
                effective_meter=eff_m,
                energy_level=0.78,
                slots=slots,
                categories=cats,
                choreography_style=style,
            )

        # STREAM_16TH (Đỉnh cao trào Drop mà Gemini đã nghe trực tiếp từ MP3!)
        drop_allowed = ("Runs", "Twists", "Stairs", "Drills", "Jumps") + (("Brackets",) if selected_meter >= 18 else ())
        drop_cats = [c for c in mapped_cats if c in drop_allowed] or ["Runs", "Twists", "Drills", "Stairs"]
        want_drop_bracket = (
            selected_meter >= 18
            and (drop_skill == "BRACKET_RUN" or style == "CRUX_PEAK")
            and (p_rel % 2 == 0)
        )
        if want_drop_bracket:
            if "Brackets" not in drop_cats:
                drop_cats.append("Brackets")
            slots = [("bracket", 2.0), ("1/16", 2.0)]
            return MeasurePacingPlan(
                role="CLIMAX",
                effective_meter=eff_m,
                energy_level=0.92,
                slots=slots,
                categories=drop_cats,
                choreography_style="CRUX_PEAK",
            )

        # GIỚI HẠN THỂ LỰC KHOA HỌC THEO BPM & LEVEL (phân tầng tuyến tính S13..S23 khi đã vào Drop thật):
        if nps_16th > 11.8 and eff_m <= 19:
            slots = [("1/8", 2.0), ("1/16", 2.0)] if p4 in (0, 2) else [("1/8", 2.0), ("1/8", 2.0)]
        elif selected_meter <= 13:
            # S13: Giới thiệu burst 1/16 đầu tiên (chỉ 1 nửa khuôn ở bar 0 của câu Drop)
            if p4 == 0:
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            elif p4 == 3:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
            else:
                slots = [("1/8", 2.0), ("1/8", 2.0)]
        elif selected_meter == 14:
            # S14: 2 burst 1/16 ngắn trong Drop + Twist nhẹ
            if p4 in (0, 2):
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            elif p4 == 1:
                slots = [("1/8", 2.0), ("1/8", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        elif selected_meter == 15:
            # S15 Drop: 1 khuôn full 1/16 (16 nốt) bung lực -> 2 khuôn burst 8 nốt -> khuôn 4 thở Jump
            if p4 == 0:
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif p4 in (1, 2):
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        elif selected_meter == 16:
            # S16 Drop chuẩn Arcade: 24 nốt stream 1/16 liền mạch (khuôn 0 full + nửa đầu khuôn 1) -> burst Twist/Drill -> Jump chốt
            if p4 == 0:
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif p4 == 1:
                slots = [("1/16", 2.0), ("1/8", 2.0)]
            elif p4 == 2:
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        elif selected_meter == 17:
            # S17 Drop chuẩn Arcade: 32 nốt stream 1/16 (2 khuôn full) -> burst Twist/Drill -> Jump chốt
            if p4 in (0, 1):
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif p4 == 2:
                slots = [("1/8", 2.0), ("1/16", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        elif selected_meter == 18:
            # S18 Drop: 2 khuôn full 1/16 (hoặc Bracket Run), khuôn 3 kéo thêm 1/16->1/8 (40 nốt), khuôn 4 thở bằng 1/8 + Cadence Jump
            if p4 in (0, 1):
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif p4 == 2:
                slots = [("1/16", 2.0), ("1/8", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        elif selected_meter == 19:
            slots = [("1/8", 2.0), ("cadence_jump", 2.0)] if p4 == 3 else [("1/16", 2.0), ("1/16", 2.0)]
        elif selected_meter == 20:
            # S20 Chuyên gia: 3 khuôn full 1/16 + khuôn 4 kéo 1/16->1/8 (rõ ràng mạnh hơn S19!)
            slots = [("1/16", 2.0), ("1/8", 2.0)] if p4 == 3 else [("1/16", 2.0), ("1/16", 2.0)]
        elif nps_16th > max_nps * 0.94 and selected_meter < 21:
            if p4 in (0, 1):
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            elif p4 == 2:
                slots = [("1/16", 2.0), ("1/8", 2.0)]
            else:
                slots = [("1/8", 2.0), ("cadence_jump", 2.0)]
        else:
            if selected_meter >= 21:
                slots = [("1/16", 2.0), ("1/16", 2.0)]
            else:
                slots = [("1/16", 2.0), ("1/8", 2.0)] if p4 == 3 else [("1/16", 2.0), ("1/16", 2.0)]

        # Đảm bảo nếu p4 == 3 là nhịp thở cadence_jump thì thêm Jumps vào categories
        if any(g == "cadence_jump" for g, _ in slots) and "Jumps" not in drop_cats:
            drop_cats.append("Jumps")

        return MeasurePacingPlan(
            role="CLIMAX",
            effective_meter=eff_m,
            energy_level=0.92,
            slots=slots,
            categories=drop_cats,
            choreography_style=style,
        )
