"""
AI Director đa nhà cung cấp — Bộ điều phối AI biên đạo chart Pump It Up.
Hỗ trợ: Gemini (Google), OpenAI (GPT), Anthropic (Claude), DeepSeek, Groq.

- Gemini: gửi audio trực tiếp (multimodal) → AI nghe nhạc thật.
- Các provider khác: gửi bản phân tích âm thanh dạng text (drive/rms per measure)
  → AI vẫn thiết kế biên đạo tốt dựa trên đường cong năng lượng.
- Tất cả đều trả về cùng định dạng JSON (GeminiPhraseDirective).
"""

import os
import json
import requests
from typing import List, Optional, Callable, Dict, Any

from src.gemini_director import GeminiChartDirector, GeminiPhraseDirective
from src.genre_manager import MusicGenre
from src.piu_knowledge import build_ai_knowledge_block

# ═══════════════════════════════════════════════════════════════
#  DANH SÁCH PROVIDER VÀ MODEL MẶC ĐỊNH
# ═══════════════════════════════════════════════════════════════

AI_PROVIDERS = {
    "gemini": {
        "display": "Gemini (Google)",
        "hint": "Lấy key tại aistudio.google.com/apikey — Hỗ trợ nghe audio trực tiếp (đã nén siêu nhẹ)!",
        "supports_audio": True,
        "models": [
            "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-lite-latest"
        ],
    },
    "openai": {
        "display": "OpenAI (GPT)",
        "hint": "Lấy key tại platform.openai.com/api-keys",
        "supports_audio": False,
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1-nano"],
        "endpoint": "https://api.openai.com/v1/chat/completions",
    },
    "anthropic": {
        "display": "Anthropic (Claude)",
        "hint": "Lấy key tại console.anthropic.com/settings/keys",
        "supports_audio": False,
        "models": ["claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022"],
        "endpoint": "https://api.anthropic.com/v1/messages",
    },
    "deepseek": {
        "display": "DeepSeek",
        "hint": "Lấy key tại platform.deepseek.com/api_keys — Rẻ nhất!",
        "supports_audio": False,
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "endpoint": "https://api.deepseek.com/v1/chat/completions",
    },
    "groq": {
        "display": "Groq (Llama / Mixtral)",
        "hint": "Lấy key tại console.groq.com/keys — Nhanh nhất!",
        "supports_audio": False,
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
    },
}

PROVIDER_NAMES = list(AI_PROVIDERS.keys())

# ═══════════════════════════════════════════════════════════════
#  LƯU / NẠP API KEY ĐA PROVIDER
# ═══════════════════════════════════════════════════════════════

_KEYS_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "config", "ai_keys.json")
)


def load_all_keys() -> Dict[str, str]:
    """Nạp toàn bộ API key đã lưu."""
    if os.path.exists(_KEYS_PATH):
        try:
            with open(_KEYS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {k: str(v).strip() for k, v in data.get("keys", {}).items()}
        except Exception:
            pass
    # Fallback: đọc key Gemini cũ nếu có
    old_key = GeminiChartDirector.load_saved_api_key()
    if old_key:
        return {"gemini": old_key}
    return {}


def save_all_keys(keys: Dict[str, str], active_provider: str = "gemini") -> None:
    """Lưu toàn bộ API key."""
    os.makedirs(os.path.dirname(_KEYS_PATH), exist_ok=True)
    with open(_KEYS_PATH, "w", encoding="utf-8") as f:
        json.dump({"provider": active_provider, "keys": keys}, f, indent=2)
    # Giữ tương thích ngược: cũng lưu key Gemini vào file cũ
    if keys.get("gemini"):
        GeminiChartDirector.save_api_key(keys["gemini"])


def load_active_provider() -> str:
    """Nạp provider đang chọn."""
    if os.path.exists(_KEYS_PATH):
        try:
            with open(_KEYS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            p = data.get("provider", "gemini")
            if p in PROVIDER_NAMES:
                return p
        except Exception:
            pass
    return "gemini"


# ═══════════════════════════════════════════════════════════════
#  PROMPT BUILDER
# ═══════════════════════════════════════════════════════════════

def _build_choreography_prompt(
    total_measures: int,
    selected_meter: int,
    timing_map,
    measure_drives: List[float],
    measure_rms: List[float],
    include_audio_instruction: bool = True,
    ml_stream_hints: Optional[Dict[int, dict]] = None,
    song_title: str = "",
    music_genre: str = MusicGenre.EXPLOSIVE_EDM,
) -> str:
    """Tạo prompt biên đạo chung cho mọi provider (hint ML là tùy chọn)."""
    timeline_lines = []
    for m in range(0, total_measures, 2):
        m_end = min(total_measures - 1, m + 1)
        t0 = timing_map.beat_to_time(m * 4.0)
        t1 = timing_map.beat_to_time((m_end + 1) * 4.0)
        avg_d = sum(measure_drives[m:m_end + 1]) / max(1, m_end - m + 1)
        avg_r = sum(measure_rms[m:m_end + 1]) / max(1, m_end - m + 1)
        # Thêm mô tả cảm xúc dựa trên drive & rms cho text-only providers
        if avg_d >= 0.78:
            feel = "🔥 năng lượng rất cao, trống dồn mạnh"
        elif avg_d >= 0.55:
            feel = "⚡ năng lượng trung bình-cao"
        elif avg_d >= 0.35:
            feel = "🎵 nhịp nhẹ nhàng"
        elif avg_r >= 0.3:
            feel = "🎹 âm thanh nhưng ít nhịp trống (synth/vocal/piano)"
        else:
            feel = "🔇 rất êm hoặc tĩnh lặng"
        timeline_lines.append(
            f"M{m:02d}-M{m_end:02d} [{t0:5.1f}s-{t1:5.1f}s]: drive={avg_d:.2f}, rms={avg_r:.2f} — {feel}"
        )
    timeline_str = "\n".join(timeline_lines)

    # Gợi ý hướng Run từ model ML (chỉ các measure có hướng rõ); optional, không đổi cache.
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

    warm_lv = max(8, selected_meter - 4)
    mid_lv = max(9, selected_meter - 2)

    audio_line = (
        "Hãy NGHE KỸ file nhạc đính kèm và " if include_audio_instruction
        else "Dựa trên phân tích âm thanh chi tiết bên dưới, hãy "
    )

    if music_genre == MusicGenre.CHILL_SOFT or selected_meter <= 11:
        genre_guide = f"""
☕ ĐẶC BIỆT CHÚ Ý - BÀI HÁT THUỘC THỂ LOẠI CHILL / NHẸ NHÀNG (BÀI: {song_title or 'Chill Song'}):
- Người dùng muốn bản chart êm ái, nhẹ nhàng, nhiều Hold ngân nghỉ theo giai điệu.
- TUYỆT ĐỐI CẤM dùng STREAM_16TH và BURST_MIX! Chỉ dùng REST, HOLD_LYRICAL và GROOVE_8TH nhẹ.
"""
    elif music_genre == MusicGenre.KPOP_VOCAL:
        genre_guide = f"""
🌟 ĐẶC BIỆT CHÚ Ý - BÀI HÁT THUỘC THỂ LOẠI K-POP / POP VOCAL (BÀI: {song_title or 'K-Pop Song'}):
- Đây là bài hát có ca sĩ hát, giai điệu bắt tai, phong cách vũ đạo K-Pop.
- TUYỆT ĐỐI KHÔNG sấy 16th (STREAM_16TH) dồn dập toàn bài như nhạc EDM! Người chơi cần nghe lời hát để nhảy.
- Ưu tiên cao nhất: GROOVE_8TH (nhịp 8th thanh thoát theo nhịp trống pop), SYNCOPATED (nhịp giật bắt chuẩn từng âm tiết ca từ), và HOLD_LYRICAL (giữ nốt ngân dài khi ca sĩ ngân giọng).
- Điệp khúc (Chorus): Dùng BURST_MIX (sấy burst ngắn 3-7 nốt ở cuối câu) kết hợp TECH_TWIST (đảo chân theo vũ đạo), KHÔNG dùng STREAM_16TH liên miên!
- Tuyệt đối cấm spam nốt chùm 3 nút!
"""
    else:
        genre_guide = f"""
⚡ BÀI HÁT THUỘC THỂ LOẠI BÙNG NỔ / EDM / SPEEDCORE (BÀI: {song_title or 'EDM Song'}):
- Cần thể hiện sức mạnh và tốc độ ở các đoạn Drop và Climax (STREAM_16TH theo synth/drum roll).
- Tuyệt đối cấm spam nốt chùm 3 nút (tối đa 2 panel cùng lúc: jump hoặc 2-panel bracket)!
"""

    prompt = f"""[VAI TRÒ: AI 1 - STEPASTIST SÁNG TÁC (MAKER)]
Bạn là Stepartist chuyên nghiệp hàng đầu của game nhảy Pump It Up (Andamiro).
{audio_line}thiết kế kịch bản biên đạo bước nhảy Single cấp độ S{selected_meter} giàu nhạc tính và bay bổng nhất cho toàn bộ {total_measures} khuôn nhạc (từ measure 0 đến measure {total_measures - 1}).
Bản thảo của bạn sau khi hoàn thành sẽ được chuyển trực tiếp sang AI 2 (Trưởng Ban Giám Khảo Quốc Tế) để thẩm định và chấm điểm 3 trụ cột (Cảm âm, Thể lực, Bố cục).

Dưới đây là bảng mốc thời gian thực (giây) chính xác và phân tích năng lượng âm thanh của từng khuôn nhạc:
{timeline_str}

QUY TẮC TƯ DUY NHƯ CON NGƯỜI BẮT BUỘC TUÂN THỦ:
{genre_guide}
{build_ai_knowledge_block(selected_meter, for_judge=False)}
1. NGUYÊN TẮC CẢM NHẠC & KỸ NĂNG THEO 4 GIAI ĐOẠN STEPMAKER:
   - Đoạn đầu đang chill (~15-20% đầu, trừ Boss S21+): giữ êm ở tầm S{warm_lv} (REST / HOLD_LYRICAL / GROOVE_8TH / CADENCE_JUMP), KHÔNG tung skill khó (Bracket / Drill 1/16 / Stream 1/16) sớm!
   - Đoạn Verse / Pre-chorus có giai điệu hát hoặc phách nhấn ("la ta ta tá tà"): dùng CADENCE_JUMP (hoặc ghi danh sách khuôn nhấn vào "accent_jumps") để đặt 2-3 nốt đơn rồi Jump 2 chân nhấn phách!
   - Trước cú Drop: dùng BUILD_8_TO_16 (1/8 gấp lên 1/16 vô Drop) hoặc BUILD_AND_STOP (Hold lấy đà đột phá).
   - Đúng đoạn Drop / Climax nổ (kể cả Drop 1 lẫn Drop 2): lúc này MỚI bung STREAM_16TH / BURST_MIX kết hợp kỹ năng S{selected_meter} (CRUX_PEAK/BRACKET_RUN cho S18+, DRILL_SURGE, TECH_TWIST, STAIRS_SWEEP; HOLD_STREAM tối đa 1 lần ngắn 1-2 khuôn cả bài).
   - ĐỐI VỚI CẤP S15–S20: Không stream liên tục quá 4 measures mà không có ít nhất 1 measure CADENCE_JUMP / BURST_MIX hoặc nhịp nghỉ để người chơi lấy hơi.
   - ĐẶC QUYỀN BOSS STAMINA (S21–S23): Cho phép STREAM_16TH kéo dài xuyên suốt các đoạn Drop/Climax cao trào miễn luân phiên chân TRÁI/PHẢI 100%!
   - QUY TẮC RUN BẮT BUỘC: mọi Run/STREAM_16TH luân phiên chân TRÁI/PHẢI liên tục theo 7→9→5→1→3 (panel 0→1→2→3→4) hoặc chiều ngược 3→1→5→9→7; cấm cùng chân dẫm 2 lane mới liên tiếp (double-step), cấm ghép slot gượng; đối với S15-S20: cấm 16th stream dài quá 4 measure liên tiếp; đối với S21+: cho phép marathon stream.

2. Bất kỳ đoạn Breakdown / Vocal / Piano ngân êm nào -> BẮT BUỘC dùng HOLD_LYRICAL. Đoạn Hạ Nhiệt Cuối Bài & Outro -> giảm dần về S{warm_lv} (GROOVE_8TH -> HOLD_LYRICAL -> REST).
3. Phủ kín liên tục từ start_measure=0 đến end_measure={total_measures - 1} không bỏ sót khuôn nào (mỗi phân đoạn dài từ 1 đến 8 measures).

{ml_hint_block}

Trả về ĐÚNG JSON object theo cấu trúc sau (không kèm markdown):
{{
  "phrases": [
    {{
      "start_measure": 0,
      "end_measure": 7,
      "section_label": "Mô tả ngắn tiếng nhạc bạn nghe được bằng tiếng Việt",
      "effective_meter": {warm_lv},
      "rhythm_mode": "REST | HOLD_LYRICAL | HOLD_STREAM | GROOVE_8TH | CADENCE_JUMP | SYNCOPATED | BUILD_8_TO_16 | BUILD_AND_STOP | BURST_MIX | STREAM_16TH",
      "choreography_style": "CALL_AND_RESPONSE_MIRROR | CADENCE_JUMP | SMOOTH_SWEEP | STAIRS_SWEEP | TECH_TWIST | DRILL_SURGE | CRUX_PEAK | ANCHOR_HOLD | HOLD_STREAM",
      "accent_jumps": [3, 7],
      "drop_skill": "NONE | CADENCE_JUMP | BUILD_8_TO_16 | BRACKET_RUN | DRILL_SURGE | TECH_TWIST | STAIRS_SWEEP | HOLD_STREAM"
    }}
  ]
}}"""
    return prompt


# ═══════════════════════════════════════════════════════════════
#  GỌI API TỪNG PROVIDER (TEXT-ONLY: OpenAI / Anthropic / DeepSeek / Groq)
# ═══════════════════════════════════════════════════════════════

def _parse_json_response(text: str) -> dict:
    """Parse JSON từ response text, tự động strip markdown fence hoặc văn bản bao ngoài."""
    cleaned = text.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)


def _call_openai_compatible(
    endpoint: str,
    api_key: str,
    models: List[str],
    prompt: str,
    log_fn: Optional[Callable[[str], None]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    provider_name: str = "OpenAI",
) -> dict:
    """Gọi API tương thích OpenAI (OpenAI, DeepSeek, Groq)."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)

    last_err = ""
    for model in models:
        if log_fn:
            log_fn(f"[{provider_name}] Đang phân tích cảm xúc & biên đạo qua {model}...")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Bạn là AI chuyên thiết kế stepchart cho game Pump It Up. Luôn trả về JSON hợp lệ."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.25,
            "max_tokens": 4096,
        }
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=(8, 40))
            if resp.status_code == 200:
                data = resp.json()
                text_out = data["choices"][0]["message"]["content"]
                if text_out:
                    return _parse_json_response(text_out)
            else:
                last_err = f"{model} ({resp.status_code}): {resp.text[:200]}"
                if log_fn:
                    log_fn(f"  [WARN] {model}: HTTP {resp.status_code}")
        except Exception as e:
            last_err = f"{model}: {e}"
            if log_fn:
                log_fn(f"  [WARN] {model}: {e}")

    raise RuntimeError(f"[{provider_name}] Không nhận được kịch bản hợp lệ. Chi tiết: {last_err}")


def _call_anthropic(
    api_key: str,
    models: List[str],
    prompt: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> dict:
    """Gọi Anthropic Messages API (Claude)."""
    endpoint = "https://api.anthropic.com/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }

    last_err = ""
    for model in models:
        if log_fn:
            log_fn(f"[Claude] Đang phân tích cảm xúc & biên đạo qua {model}...")
        payload = {
            "model": model,
            "max_tokens": 4096,
            "temperature": 0.25,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "system": "Bạn là AI chuyên thiết kế stepchart cho game Pump It Up. Luôn trả về JSON hợp lệ, không kèm markdown.",
        }
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=(8, 40))
            if resp.status_code == 200:
                data = resp.json()
                text_out = ""
                for block in data.get("content", []):
                    if block.get("type") == "text":
                        text_out += block.get("text", "")
                if text_out:
                    return _parse_json_response(text_out)
            else:
                last_err = f"{model} ({resp.status_code}): {resp.text[:200]}"
                if log_fn:
                    log_fn(f"  [WARN] {model}: HTTP {resp.status_code}")
        except Exception as e:
            last_err = f"{model}: {e}"
            if log_fn:
                log_fn(f"  [WARN] {model}: {e}")

    raise RuntimeError(f"[Claude] Không nhận được kịch bản hợp lệ. Chi tiết: {last_err}")


def _call_gemini_text(
    api_key: str,
    models: List[str],
    prompt: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> dict:
    """Gọi Gemini generateContent với text prompt (nhanh, timeout cứng, fail-fast khi sai API key)."""
    last_err = ""
    for model in models:
        if log_fn:
            log_fn(f"[Gemini Text] Đang phân tích năng lượng qua {model}...")
        gen_cfg: Dict[str, Any] = {"temperature": 0.25, "responseMimeType": "application/json"}
        if "2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            resp = requests.post(url, json=payload, timeout=(6, 22))
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text_out = "".join(p.get("text", "") for p in parts if "text" in p)
                if text_out:
                    return _parse_json_response(text_out)
            else:
                if GeminiChartDirector._is_fatal_auth_error(resp.status_code, resp.text):
                    raise PermissionError(f"API Key Gemini không hợp lệ hoặc bị từ chối (HTTP {resp.status_code}).")
                last_err = f"{model} ({resp.status_code}): {resp.text[:200]}"
                if log_fn:
                    log_fn(f"  [WARN] {model}: HTTP {resp.status_code}")
        except PermissionError:
            raise
        except Exception as e:
            last_err = f"{model}: {e}"
            if log_fn:
                log_fn(f"  [WARN] {model}: {e}")
            continue

    raise RuntimeError(f"[Gemini Text] Không nhận được kịch bản hợp lệ. Chi tiết: {last_err}")


# ═══════════════════════════════════════════════════════════════
#  UNIFIED ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def direct_chart(
    provider: str,
    api_key: str,
    audio_path: str,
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
    """
    Điểm vào thống nhất: gọi AI biên đạo chart bất kể provider nào.
    - Gemini: nén audio siêu nhẹ + gửi inline multimodal (nghe nhạc thật không bị treo).
    - Các provider khác: text-only với bản phân tích năng lượng chi tiết.
    """
    if not api_key or not api_key.strip():
        raise ValueError("Chưa nhập API Key.")
    api_key = api_key.strip()
    provider = provider.lower().strip()

    prov_info = AI_PROVIDERS.get(provider)
    if not prov_info:
        raise ValueError(f"Provider '{provider}' không được hỗ trợ. Chọn: {', '.join(PROVIDER_NAMES)}")

    if log_fn:
        log_fn(f"[AI DIRECTOR] Đang dùng {prov_info['display']} để biên đạo chart ({music_genre})...")

    # ─── GEMINI: gửi audio nén trực tiếp (multimodal inline) ───
    if provider == "gemini":
        try:
            return GeminiChartDirector.direct_chart_from_audio(
                audio_path=audio_path,
                api_key=api_key,
                timing_map=timing_map,
                total_measures=total_measures,
                selected_meter=selected_meter,
                measure_drives=measure_drives,
                measure_rms=measure_rms,
                log_fn=log_fn,
                ml_stream_hints=ml_stream_hints,
                song_title=song_title,
                music_genre=music_genre,
                measure_musical_ctx=measure_musical_ctx,
                phrase_sim_map=phrase_sim_map,
            )
        except PermissionError:
            # Sai API key -> báo ngay lập tức, KHÔNG mất công thử Text Fallback!
            raise
        except Exception as audio_err:
            if log_fn:
                log_fn(f"[GEMINI FALLBACK] Server audio Google quá tải hoặc timeout ({audio_err}).")
                log_fn("[GEMINI FALLBACK] Đang tự động chuyển sang phân tích qua Text Timeline siêu tốc...")

    # ─── TEXT-ONLY PROVIDERS / FALLBACK ───
    prompt = _build_choreography_prompt(
        total_measures=total_measures,
        selected_meter=selected_meter,
        timing_map=timing_map,
        measure_drives=measure_drives,
        measure_rms=measure_rms,
        include_audio_instruction=False,
        ml_stream_hints=ml_stream_hints,
        song_title=song_title,
        music_genre=music_genre,
    )

    models = prov_info["models"]

    raw_json = _call_text_provider(provider, api_key, prompt, log_fn)
    directives = _parse_directives_json(raw_json, total_measures, selected_meter)

    if log_fn:
        for d in directives:
            t0 = timing_map.beat_to_time(d.start_measure * 4.0)
            t1 = timing_map.beat_to_time((d.end_measure + 1) * 4.0)
            log_fn(
                f"  • M{d.start_measure:02d}-M{d.end_measure:02d} ({t0:4.1f}s-{t1:4.1f}s) | "
                f"S{d.effective_meter} {d.rhythm_mode} [{d.choreography_style}] -> {d.section_label}"
            )

    return directives


def _call_text_provider(
    provider: str,
    api_key: str,
    prompt: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> dict:
    """Gọi API text tương ứng với provider đã chọn."""
    prov_key = str(provider or "gemini").lower().strip()
    prov_info = AI_PROVIDERS.get(prov_key)
    if not prov_info:
        raise ValueError(f"Provider '{provider}' không được hỗ trợ. Chọn: {', '.join(PROVIDER_NAMES)}")

    models = prov_info["models"]
    if prov_key == "gemini":
        return _call_gemini_text(api_key, models, prompt, log_fn)
    if prov_key == "anthropic":
        return _call_anthropic(api_key, models, prompt, log_fn)
    return _call_openai_compatible(
        prov_info["endpoint"], api_key, models, prompt, log_fn, provider_name=prov_info["display"]
    )


def _parse_directives_json(
    raw_json: dict,
    total_measures: int,
    selected_meter: int,
) -> List[GeminiPhraseDirective]:
    """Chuyển JSON phrases từ AI thành danh sách GeminiPhraseDirective hợp lệ."""
    if not raw_json or not isinstance(raw_json.get("phrases"), list) or not raw_json["phrases"]:
        raise RuntimeError("AI không trả về kịch bản hợp lệ (thiếu hoặc rỗng trường 'phrases').")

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
    directives.sort(key=lambda d: (d.start_measure, d.end_measure))
    return directives


def refine_directives_with_critique(
    provider: str,
    api_key: str,
    song_title: str,
    selected_meter: int,
    total_measures: int,
    timing_map,
    measure_drives: List[float],
    measure_rms: List[float],
    directives: List[GeminiPhraseDirective],
    critique_items: List[Any],
    general_verdict: str = "",
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[GeminiPhraseDirective]:
    """AI Maker tự tiếp thu lời phê bình từ AI Judge và viết lại kịch bản phrases mượt mà.

    Nếu không có API key hoặc gọi API lỗi, fallback sạch sang AIChartJudge.apply_critique_to_directives.
    """
    if not critique_items or not directives:
        return list(directives)

    from src.ai_judge import AIChartJudge

    clean_key = (api_key or "").strip()
    if not clean_key:
        if log_fn:
            log_fn("[AI MAKER REFINE] Không có API Key -> Fallback sang apply_critique_to_directives.")
        return AIChartJudge.apply_critique_to_directives(directives, critique_items, log_fn=log_fn)

    draft_lines = []
    for d in directives:
        t0 = timing_map.beat_to_time(d.start_measure * 4.0)
        t1 = timing_map.beat_to_time((d.end_measure + 1) * 4.0)
        avg_d = sum(measure_drives[d.start_measure:d.end_measure + 1]) / max(1, d.end_measure - d.start_measure + 1)
        avg_r = sum(measure_rms[d.start_measure:d.end_measure + 1]) / max(1, d.end_measure - d.start_measure + 1)
        draft_lines.append(
            f"- M{d.start_measure:02d}-M{d.end_measure:02d} [{t0:4.1f}s-{t1:4.1f}s] (drive={avg_d:.2f}, rms={avg_r:.2f}): "
            f"effective_meter={d.effective_meter}, rhythm_mode={d.rhythm_mode}, "
            f"choreography_style={d.choreography_style}, drop_skill={getattr(d, 'drop_skill', '') or 'NONE'}, "
            f"accent_jumps={getattr(d, 'accent_jumps', [])}, section_label=\"{d.section_label}\""
        )

    critique_lines = []
    for idx, c in enumerate(critique_items, 1):
        critique_lines.append(
            f"{idx}. M{int(getattr(c, 'start_measure', 0)):02d}-M{int(getattr(c, 'end_measure', 0)):02d} "
            f"[{getattr(c, 'issue_type', 'PACING')}]: {getattr(c, 'reason', '')} "
            f"-> Đề xuất: mode={getattr(c, 'suggested_mode', 'GROOVE_8TH')}, "
            f"meter=S{getattr(c, 'suggested_meter', selected_meter)}, "
            f"style={getattr(c, 'suggested_style', 'CALL_AND_RESPONSE_MIRROR')}"
        )

    prompt = f"""[VAI TRÒ: AI 1 - STEPARTIST CHỈNH SỬA BẢN THẢO THEO PHÊ BÌNH GIÁM KHẢO]
Bạn đang hoàn thiện kịch bản Pump-Single cấp độ S{selected_meter} cho bài "{song_title}" ({total_measures} khuôn, từ 0 đến {total_measures - 1}).

KỊCH BẢN HIỆN TẠI CỦA BẠN:
{chr(10).join(draft_lines)}

NHẬN XÉT TỔNG QUAN TỪ GIÁM KHẢO AI:
"{general_verdict or 'Cần tinh chỉnh một số phân đoạn để tối ưu cảm âm và thể lực.'}"

CHI TIẾT CÁC PHÂN ĐOẠN BỊ PHÊ BÌNH:
{chr(10).join(critique_lines)}

YÊU CẦU CHỈNH SỬA:
{build_ai_knowledge_block(selected_meter, for_judge=False)}
- Điều chỉnh mượt mà các phân đoạn bị phê bình theo góp ý của Giám khảo và chỉ số drive/rms thực tế, đồng thời giữ nguyên hoặc nối tiếp tự nhiên với các phân đoạn đang tốt.
- Đối với S15-S20: cấm STREAM_16TH dài quá 4 khuôn; đối với S21+: cho phép marathon stream khi drive >= 0.78; đoạn lắng dùng HOLD_LYRICAL hoặc REST; trước Drop dùng BUILD_AND_STOP.
- Phủ kín liên tục từ start_measure=0 đến end_measure={total_measures - 1}, không bỏ sót hoặc chồng chéo khuôn.

Trả về ĐÚNG JSON object (không kèm markdown):
{{
  "phrases": [
    {{
      "start_measure": 0,
      "end_measure": 7,
      "section_label": "Mô tả ngắn bằng tiếng Việt",
      "effective_meter": {max(10, selected_meter - 2)},
      "rhythm_mode": "REST | HOLD_LYRICAL | HOLD_STREAM | GROOVE_8TH | CADENCE_JUMP | SYNCOPATED | BUILD_8_TO_16 | BUILD_AND_STOP | BURST_MIX | STREAM_16TH",
      "choreography_style": "CALL_AND_RESPONSE_MIRROR | CADENCE_JUMP | SMOOTH_SWEEP | STAIRS_SWEEP | TECH_TWIST | DRILL_SURGE | CRUX_PEAK | ANCHOR_HOLD | HOLD_STREAM",
      "accent_jumps": [3, 7],
      "drop_skill": "NONE | CADENCE_JUMP | BUILD_8_TO_16 | BRACKET_RUN | DRILL_SURGE | TECH_TWIST | STAIRS_SWEEP | HOLD_STREAM"
    }}
  ]
}}"""

    try:
        if log_fn:
            log_fn(f"[AI MAKER REFINE] Đang gửi lời phê bình lên {provider.upper()} để tự chỉnh kịch bản...")
        raw_json = _call_text_provider(provider, clean_key, prompt, log_fn)
        refined = _parse_directives_json(raw_json, total_measures, selected_meter)
        if log_fn:
            log_fn(f"[AI MAKER REFINE] Đã tinh chỉnh thành công {len(refined)} phân đoạn mới.")
        return refined
    except Exception as exc:
        if log_fn:
            log_fn(f"[AI MAKER REFINE WARN] Lỗi gọi API ({exc}) -> Fallback sang apply_critique_to_directives.")
        return AIChartJudge.apply_critique_to_directives(directives, critique_items, log_fn=log_fn)
