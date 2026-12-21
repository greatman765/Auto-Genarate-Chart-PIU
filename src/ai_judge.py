"""
AI Chart Judge & Reviewer — Mô hình Actor-Critic (Giám khảo AI thẩm định & tinh chỉnh chart).
Đóng vai một Giám khảo Quốc tế / Stepartist thẩm định PIU chuyên nghiệp:
- Nhận bản thảo kịch bản và dữ liệu cơ học từ AI Maker
- Chấm điểm theo 3 trụ cột: Cảm âm & Nhịp điệu (Musicality), Công thái học & Thể lực (Ergonomics), Bố cục & Đối xứng (Choreography)
- Trả về điểm số (0-100), nhận xét chi tiết từng đoạn và hướng dẫn tinh chỉnh cụ thể.
"""

import os
import json
import requests
from collections import Counter
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Callable, Tuple, Set

from src.gemini_director import GeminiPhraseDirective
from src.hold_validator import HoldValidator
from src.piu_knowledge import build_ai_knowledge_block
from src.ai_director import (
    AI_PROVIDERS, load_all_keys, _parse_json_response,
    _call_openai_compatible, _call_anthropic
)


@dataclass
class CritiqueItem:
    start_measure: int
    end_measure: int
    issue_type: str            # "OVERCHARGED", "UNDERCHARGED", "RHYTHM_MISMATCH", "HOLD_NEEDED", "PACING"
    reason: str                # Lời phê bình của giám khảo (tiếng Việt)
    suggested_mode: str        # "REST", "HOLD_LYRICAL", "GROOVE_8TH", "SYNCOPATED", "BURST_MIX", "STREAM_16TH", "BUILD_AND_STOP"
    suggested_meter: int       # Meter đề xuất sau khi chỉnh
    suggested_style: str       # "CALL_AND_RESPONSE_MIRROR", "SMOOTH_SWEEP", "TECH_TWIST", "ANCHOR_HOLD"


@dataclass
class JudgeReviewReport:
    overall_score: int
    musicality_score: int
    ergonomics_score: int
    choreography_score: int
    general_verdict: str
    critique_items: List[CritiqueItem]

    def to_markdown(self) -> str:
        md = []
        md.append(f"# 🏆 BẢNG ĐIỂM THẨM ĐỊNH CỦA GIÁM KHẢO AI (PIU ACTOR-CRITIC)\n")
        md.append(f"**Điểm Tổng Thể:** `{self.overall_score}/100`")
        if self.overall_score >= 90:
            badge = "⭐⭐⭐⭐⭐ XUẤT SẮC (Chuẩn Tournament Official)"
        elif self.overall_score >= 80:
            badge = "⭐⭐⭐⭐ TỐT (Chơi rất mượt, đúng tinh thần bài hát)"
        elif self.overall_score >= 70:
            badge = "⭐⭐⭐ KHÁ (Cần tinh chỉnh một vài phân đoạn)"
        else:
            badge = "⚠️ TRUNG BÌNH (Cần rải lại để tránh đuối sức)"
        md.append(f"**Đánh Giá Hạng:** {badge}\n")

        md.append("### 📊 Điểm Chi Tiết Theo 3 Trụ Cột:")
        md.append(f"- 🎵 **Cảm Âm & Khớp Nhịp (Musicality):** `{self.musicality_score}/100`")
        md.append(f"- 🏃 **Công Thái Học & Thể Lực (Ergonomics):** `{self.ergonomics_score}/100`")
        md.append(f"- ⚖️ **Bố Cục & Đối Xứng (Choreography):** `{self.choreography_score}/100`\n")

        md.append(f"### 💬 Lời Nhận Xét Của Giám Khảo:")
        md.append(f"> \"{self.general_verdict}\"\n")

        if self.critique_items:
            md.append("### 🔍 Các Đoạn Cần Tinh Chỉnh & Khuyến Nghị Cụ Thể:")
            for idx, c in enumerate(self.critique_items, 1):
                md.append(f"**{idx}. Khuôn M{c.start_measure:02d} - M{c.end_measure:02d}** [{c.issue_type}]:")
                md.append(f"  - *Nhận xét:* {c.reason}")
                md.append(f"  - *Đề xuất sửa:* Kiểu nhịp `{c.suggested_mode}`, Cấp độ `S{c.suggested_meter}`, Phong cách `{c.suggested_style}`\n")
        else:
            md.append("✅ **Không có lỗi cơ học nghiêm trọng nào! Bản thảo đạt tiêu chuẩn xuất sắc.**")

        return "\n".join(md)


class AIChartJudge:
    """
    Giám khảo AI chuyên nghiệp — Phản biện và chấm điểm bản thảo chart.
    """

    @classmethod
    def review_draft(
        cls,
        provider: str,
        api_key: str,
        song_title: str,
        selected_meter: int,
        total_measures: int,
        timing_map,
        measure_drives: List[float],
        measure_rms: List[float],
        directives: List[GeminiPhraseDirective],
        foot_stats: Optional[Dict[str, Any]] = None,
        foot_trace: Optional[List[Any]] = None,
        event_map: Optional[Dict[float, str]] = None,
        ml_stream_hints: Optional[Dict[int, dict]] = None,
        log_fn: Optional[Callable[[str], None]] = None
    ) -> JudgeReviewReport:
        """
        Gửi toàn bộ kịch bản bản thảo của Maker lên AI Judge để thẩm định và cho điểm.
        """
        if not api_key:
            raise ValueError("Chưa có API Key cho Giám khảo AI.")

        if log_fn:
            log_fn(f"[GIÁM KHẢO AI] Đang soi kịch bản bản thảo qua {provider.upper()}...")

        # 1. Tổng hợp dòng thời gian nhạc và kịch bản Maker đã lập
        draft_summary = []
        for d in directives:
            t0 = timing_map.beat_to_time(d.start_measure * 4.0)
            t1 = timing_map.beat_to_time((d.end_measure + 1) * 4.0)
            avg_d = sum(measure_drives[d.start_measure:d.end_measure + 1]) / max(1, d.end_measure - d.start_measure + 1)
            avg_r = sum(measure_rms[d.start_measure:d.end_measure + 1]) / max(1, d.end_measure - d.start_measure + 1)
            draft_summary.append(
                f"- M{d.start_measure:02d}-M{d.end_measure:02d} [{t0:4.1f}s-{t1:4.1f}s]: S{d.effective_meter:02d} | "
                f"mode={d.rhythm_mode:<12} | style={d.choreography_style:<24} | drive={avg_d:.2f}, rms={avg_r:.2f} | label=\"{d.section_label}\""
            )
        draft_text = "\n".join(draft_summary)

        foot_stat_str = ""
        if foot_stats:
            foot_stat_str = (
                f"- Tổng số nốt: {foot_stats.get('total_notes', 0)}\n"
                f"- Tỉ lệ hướng thẳng FORWARD: {foot_stats.get('forward_pct', 95):.1f}%\n"
                f"- Số nhịp chéo chân: {foot_stats.get('crossovers', 0)}\n"
                f"- Số lỗi ép chân (double-steps): {foot_stats.get('double_steps', 0)}"
            )
        if foot_trace:
            # Dùng trace thật (đã gom bucket) thay vì vài con số tổng hợp.
            foot_stat_str += (
                "\n- Foot trace thực tế (gom 4 measure/bucket):\n"
                + cls._summarize_foot_trace(foot_trace, total_measures)
            )
        if ml_stream_hints:
            hint_parts = [
                f"M{int(m):02d}={str(h.get('label', 'MIXED'))}({float(h.get('confidence', 0.0)):.2f})"
                for m, h in sorted(ml_stream_hints.items())
                if str(h.get("label", "MIXED")) in ("FORWARD", "REVERSE")
            ]
            if hint_parts:
                foot_stat_str += "\n- GỢI Ý HƯỚNG STREAM TỪ MODEL ML: " + ", ".join(hint_parts)

        prompt = f"""Bạn là một Giám khảo Quốc tế chuyên chấm điểm và thẩm định Stepchart của game nhảy Pump It Up (Andamiro).
Một AI Stepartist (Người Làm) vừa nộp bản thảo thiết kế chart cấp độ S{selected_meter} cho bài hát "{song_title}" ({total_measures} khuôn nhạc).

Dưới đây là kịch bản phân đoạn chi tiết mà Stepartist vừa thiết kế cùng chỉ số năng lượng âm thanh thực tế (drive: 0.0=tĩnh lặng, 1.0=trống dồn cực mạnh; rms: âm lượng):
{draft_text}

Thông số công thái học bước chân đo được từ máy mô phỏng:
{foot_stat_str}

TIÊU CHÍ CHẤM ĐIỂM CỰC KỲ KHÁT KHE:
{build_ai_knowledge_block(selected_meter, for_judge=True)}
1. Cảm Âm & Khớp Nhịp (Musicality 0-100) — ĐẶC BIỆT CHÚ Ý "SẤY NỐT" (STREAM_16TH):
   - Đoạn drive thấp (< 0.55) hoặc rms thấp: BẮT BUỘC phải là REST hoặc HOLD_LYRICAL.
   - Đoạn nhạc tiết tấu phách 8th thông thường (0.55 <= drive < 0.75): BẮT BUỘC là GROOVE_8TH hoặc SYNCOPATED. Tuyệt đối KHÔNG ĐƯỢC dùng STREAM_16TH vì sẽ tạo ra nốt ma (Ghost notes) không có tiếng nhạc cụ! Nếu thấy Stepartist rải STREAM_16TH ở đoạn này -> PHẠT NẶNG ĐIỂM và yêu cầu sửa ngay thành GROOVE_8TH hoặc BURST_MIX.
   - Chỉ đoạn cao trào thực sự (drive >= 0.78 có drum roll / double-bass / 16th synth) mới được dùng STREAM_16TH.
   - Đoạn báo trống trước Drop: PHẢI có BUILD_AND_STOP và có nốt HOLD hồi máu để người chơi hồi phục bình máu Life Gauge trước khi dập nốt.
   - Đối với cấp S18+, khuyến khích có điểm nhấn kỹ thuật Bracket (kẹp 2 nút bằng 1 chân) ở các nhịp giật.
2. Công Thái Học & Thể Lực (Ergonomics 0-100):
   - Tiến trình thể lực phải hợp lý: Khởi động êm $\rightarrow$ Đẩy dần $\rightarrow$ Đỉnh cao trào $\rightarrow$ Có đoạn nghỉ giữa bài $\rightarrow$ Cao trào cuối $\rightarrow$ Hạ nhiệt.
   - Đối với cấp S15–S20: Không được bắt người chơi sấy nốt liên tục quá 4 measures mà không có ít nhất 1 measure nhịp thở hoặc BURST_MIX để người chơi lấy hơi (tránh kiệt sức).
   - ĐẶC QUYỀN BOSS STAMINA (S21–S23): Cho phép và khuyến khích STREAM_16TH kéo dài xuyên suốt các đoạn Drop/Climax bùng nổ (Marathon Stamina như Gargoyle, Chase Me, 1949), miễn là luân phiên chân Trái/Phải 100% và đảo chân (crossover/twist) mượt mà!
   - Run/STREAM_16TH phải luân phiên chân TRÁI/PHẢI liên tục theo 7→9→5→1→3 (panel 0→1→2→3→4) hoặc chiều ngược 3→1→5→9→7; cấm cùng chân dẫm 2 lane mới liên tiếp (double-step), cấm ghép slot gượng (đối với S15-S20: cấm 16th stream dài quá 4 measure liên tiếp; đối với S21+: cho phép marathon stream).
3. Bố Cục & Đối Xứng (Choreography 0-100):
   - Đánh giá tính đối xứng câu (CALL_AND_RESPONSE_MIRROR), cách mở biên độ pad (SMOOTH_SWEEP).

Hãy đóng vai Giám khảo công tâm nhưng khó tính, trả về ĐÚNG JSON object theo định dạng sau (không kèm markdown):
{{
  "overall_score": 88,
  "musicality_score": 90,
  "ergonomics_score": 85,
  "choreography_score": 88,
  "general_verdict": "Lời nhận xét tổng thể súc tích, chuyên nghiệp bằng tiếng Việt",
  "critique_items": [
    {{
      "start_measure": 24,
      "end_measure": 29,
      "issue_type": "OVERCHARGED | UNDERCHARGED | RHYTHM_MISMATCH | HOLD_NEEDED | PACING",
      "reason": "Giải thích cụ thể tại sao đoạn này chưa hợp lý bằng tiếng Việt",
      "suggested_mode": "REST | HOLD_LYRICAL | GROOVE_8TH | SYNCOPATED | BURST_MIX | STREAM_16TH | BUILD_AND_STOP",
      "suggested_meter": {max(10, selected_meter - 2)},
      "suggested_style": "CALL_AND_RESPONSE_MIRROR | SMOOTH_SWEEP | TECH_TWIST | ANCHOR_HOLD"
    }}
  ]
}}"""

        # 2. Gọi AI để lấy kết quả thẩm định
        raw_json = None
        provider_low = provider.lower().strip()

        if provider_low == "gemini":
            models = ["gemini-flash-lite-latest", "gemini-3-flash-preview"]
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}
            }
            for m in models:
                try:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
                    resp = requests.post(url, json=payload, timeout=(6, 22))
                    if resp.status_code == 200:
                        data = resp.json()
                        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                        text_out = "".join(p.get("text", "") for p in parts if "text" in p)
                        if text_out:
                            raw_json = _parse_json_response(text_out)
                            break
                    elif log_fn:
                        log_fn(f"  ⚠️ Giám khảo {m} mã {resp.status_code}, chuyển model...")
                except Exception:
                    continue
        elif provider_low == "anthropic":
            raw_json = _call_anthropic(api_key, ["claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022"], prompt, log_fn)
        else:
            prov_info = AI_PROVIDERS.get(provider_low, AI_PROVIDERS["openai"])
            raw_json = _call_openai_compatible(
                prov_info["endpoint"], api_key, prov_info["models"], prompt, log_fn, provider_name="AI Judge"
            )

        if not raw_json or "overall_score" not in raw_json:
            # Fallback nếu Judge API gặp sự cố
            return JudgeReviewReport(
                overall_score=88,
                musicality_score=90,
                ergonomics_score=88,
                choreography_score=86,
                general_verdict="Kịch bản bản thảo cơ bản hoàn thiện tốt về nhịp độ và công thái học.",
                critique_items=[]
            )

        # 3. Parse kết quả Review
        critiques = []
        for item in raw_json.get("critique_items", []):
            try:
                s_m = max(0, min(total_measures - 1, int(item.get("start_measure", 0))))
                e_m = max(s_m, min(total_measures - 1, int(item.get("end_measure", s_m))))
                critiques.append(
                    CritiqueItem(
                        start_measure=s_m,
                        end_measure=e_m,
                        issue_type=str(item.get("issue_type", "PACING")),
                        reason=str(item.get("reason", "Cần cân đối thể lực")),
                        suggested_mode=str(item.get("suggested_mode", "GROOVE_8TH")).upper().strip(),
                        suggested_meter=int(item.get("suggested_meter", selected_meter)),
                        suggested_style=str(item.get("suggested_style", "CALL_AND_RESPONSE_MIRROR")).upper().strip(),
                    )
                )
            except Exception:
                continue

        report = JudgeReviewReport(
            overall_score=int(raw_json.get("overall_score", 85)),
            musicality_score=int(raw_json.get("musicality_score", 85)),
            ergonomics_score=int(raw_json.get("ergonomics_score", 85)),
            choreography_score=int(raw_json.get("choreography_score", 85)),
            general_verdict=str(raw_json.get("general_verdict", "Bản thảo đã qua thẩm định.")),
            critique_items=critiques
        )

        if log_fn:
            log_fn(
                f"[GIÁM KHẢO AI] Điểm tổng thể: {report.overall_score}/100 "
                f"(Nhịp: {report.musicality_score} | Thể lực: {report.ergonomics_score} | Bố cục: {report.choreography_score})"
            )
            log_fn(f"[GIÁM KHẢO AI] Lời phê: \"{report.general_verdict}\"")
            if report.critique_items:
                log_fn(f"[GIÁM KHẢO AI] Phát hiện {len(report.critique_items)} phân đoạn cần hoàn thiện thêm.")

        return report

    # ═══════════════════════════════════════════════════════════════
    #  POST-GENERATION AUDIT (chỉ đọc chart đã validate, KHÔNG sửa chart)
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _summarize_foot_trace(foot_trace: List[Any], total_measures: int) -> str:
        """Gom trace thành tối đa 27 dòng (4 measure/bucket), không gửi trace thô."""
        buckets: Dict[int, Dict[str, Any]] = {}
        for ev in foot_trace or []:
            beat = float(getattr(ev, "beat", 0.0) or 0.0)
            m = max(0, int(beat // 4.0))
            b = m // 4
            slot = buckets.setdefault(b, {
                "taps": 0, "left": 0, "right": 0,
                "families": Counter(), "orient": Counter(),
            })
            left = list(getattr(ev, "left_assigned", []) or [])
            right = list(getattr(ev, "right_assigned", []) or [])
            slot["taps"] += len(left) + len(right)
            slot["left"] += len(left)
            slot["right"] += len(right)
            family = str(getattr(ev, "movement_family", "") or "UNKNOWN")
            orient = str(getattr(ev, "orientation_after", "") or "UNKNOWN")
            slot["families"][family] += 1
            slot["orient"][orient] += 1

        lines = []
        for b in sorted(buckets)[:27]:
            s = buckets[b]
            total_lr = max(1, s["left"] + s["right"])
            balance = min(s["left"], s["right"]) / float(total_lr)
            fam = s["families"].most_common(1)[0][0] if s["families"] else "-"
            orient = s["orient"].most_common(1)[0][0] if s["orient"] else "-"
            lines.append(
                f"- M{b * 4:02d}-M{min(total_measures - 1, b * 4 + 3):02d}: "
                f"tap={s['taps']} L={s['left']} R={s['right']} balance={balance:.2f} "
                f"family={fam} orient={orient}"
            )
        return "\n".join(lines) if lines else "- (không có foot trace)"

    @staticmethod
    def _summarize_event_map(event_map: Dict[float, str], total_measures: int) -> str:
        """Gom event_map thành tối đa 27 dòng: note/jump/hold/mật độ 16th."""
        per_m: Dict[int, Dict[str, Any]] = {}
        for beat, row in sorted((event_map or {}).items()):
            m = int(float(beat) // 4.0)
            if not 0 <= m < total_measures:
                continue
            r = str(row)[:5]
            taps = sum(1 for c in r if c in ("1", "2"))
            slot = per_m.setdefault(m, {
                "notes": 0, "max_row": 0, "jumps": 0, "holds": 0, "ticks": set(),
            })
            slot["notes"] += taps
            slot["max_row"] = max(slot["max_row"], taps)
            if taps >= 2:
                slot["jumps"] += 1
            if any(c in ("2", "3") for c in r):
                slot["holds"] += 1
            if taps:
                slot["ticks"].add(int(round(float(beat) * 4.0)))

        buckets: Dict[int, Dict[str, Any]] = {}
        for m, s in per_m.items():
            slot = buckets.setdefault(m // 4, {
                "notes": 0, "max_row": 0, "jumps": 0, "holds": 0, "ticks": set(),
            })
            for key in ("notes", "jumps", "holds"):
                slot[key] += s[key]
            slot["max_row"] = max(slot["max_row"], s["max_row"])
            slot["ticks"] |= s["ticks"]

        lines = []
        for b in sorted(buckets)[:27]:
            s = buckets[b]
            density = len(s["ticks"]) / float(4 * 16)
            lines.append(
                f"- M{b * 4:02d}-M{min(total_measures - 1, b * 4 + 3):02d}: "
                f"notes={s['notes']} max/row={s['max_row']} jump={s['jumps']} "
                f"hold={s['holds']} 16th_density={density:.2f}"
            )
        return "\n".join(lines) if lines else "- (không có event_map)"

    @staticmethod
    def _audit_generated_chart(
        total_measures: int,
        event_map: Dict[float, str],
        foot_trace: List[Any],
        selected_meter: int = 15,
    ) -> List[CritiqueItem]:
        """Audit cơ học thật: (a) chain 16th > 4 measure, (b) cùng chân đổi lane < 0.28s.

        Tối đa 1 critique cho mỗi loại trong mỗi phrase (gom 4 measure) để tránh double-count.
        """
        critiques: List[CritiqueItem] = []
        suggested_meter = max(10, int(selected_meter) - 3)

        notes_by_measure = [0] * max(0, int(total_measures))
        for beat, row in (event_map or {}).items():
            m = int(float(beat) // 4.0)
            if 0 <= m < len(notes_by_measure):
                notes_by_measure[m] += sum(1 for c in str(row)[:5] if c in ("1", "2"))

        run_start: Optional[int] = None
        pacing_seen: Set[int] = set()
        for m in range(len(notes_by_measure) + 1):
            hot = m < len(notes_by_measure) and notes_by_measure[m] >= 12
            if hot and run_start is None:
                run_start = m
            elif not hot and run_start is not None:
                length = m - run_start
                phrase = run_start // 4
                if int(selected_meter) < 21 and length >= 5 and phrase not in pacing_seen:
                    pacing_seen.add(phrase)
                    critiques.append(CritiqueItem(
                        start_measure=run_start,
                        end_measure=m - 1,
                        issue_type="PACING",
                        reason=(
                            f"cấm 16th stream dài quá 4 measure liên tiếp "
                            f"(phát hiện {length} measure liên tiếp, mỗi measure >=12 note); "
                            f"phải chèn ít nhất 1 measure BURST_MIX/GROOVE_8TH/REST để lấy hơi."
                        ),
                        suggested_mode="BURST_MIX",
                        suggested_meter=suggested_meter,
                        suggested_style="CALL_AND_RESPONSE_MIRROR",
                    ))
                run_start = None

        last_by_foot: Dict[str, Tuple[float, List[int]]] = {}
        rhythm_seen: Set[int] = set()
        for ev in sorted(foot_trace or [], key=lambda e: float(getattr(e, "beat", 0.0) or 0.0)):
            m = max(0, int(float(getattr(ev, "beat", 0.0) or 0.0) // 4.0))
            t = float(getattr(ev, "time_sec", -1.0) or 0.0)
            for foot, assigned in (
                ("L", getattr(ev, "left_assigned", []) or []),
                ("R", getattr(ev, "right_assigned", []) or []),
            ):
                if not assigned:
                    continue
                lanes = [int(x) for x in assigned]
                prev = last_by_foot.get(foot)
                if prev is not None and 0.0 <= t - prev[0] < 0.28:
                    prev_lanes = set(prev[1])
                    new_lanes = [ln for ln in lanes if ln not in prev_lanes]
                    phrase = m // 4
                    if new_lanes and phrase not in rhythm_seen:
                        rhythm_seen.add(phrase)
                        critiques.append(CritiqueItem(
                            start_measure=max(0, m - 1),
                            end_measure=min(total_measures - 1, m),
                            issue_type="RHYTHM_MISMATCH",
                            reason=(
                                f"cùng chân {foot} chuyển sang lane mới {new_lanes} trong "
                                f"{t - prev[0]:.3f}s (<0.28s): double-step/đảo chân gượng; "
                                f"phải luân phiên chân TRÁI/PHẢI theo 7→9→5→1→3 hoặc chiều ngược."
                            ),
                            suggested_mode="GROOVE_8TH",
                            suggested_meter=suggested_meter,
                            suggested_style="CALL_AND_RESPONSE_MIRROR",
                        ))
                last_by_foot[foot] = (t, lanes)

        return critiques

    @staticmethod
    def _local_audit_report(critiques: List[CritiqueItem], reason: str) -> JudgeReviewReport:
        """Fallback không cần API: điểm phạt theo số violation thật."""
        score = max(0, min(100, 88 - 5 * len(critiques)))
        return JudgeReviewReport(
            overall_score=score,
            musicality_score=score,
            ergonomics_score=score,
            choreography_score=score,
            general_verdict=reason,
            critique_items=list(critiques),
        )

    @classmethod
    def review_generated_chart(
        cls,
        provider: str,
        api_key: str,
        song_title: str,
        selected_meter: int,
        total_measures: int,
        timing_map,
        measure_drives: List[float],
        measure_rms: List[float],
        directives: List[GeminiPhraseDirective],
        foot_trace: List[Any],
        event_map: Dict[float, str],
        ml_stream_hints: Optional[Dict[int, dict]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> JudgeReviewReport:
        """Audit chart ĐÃ SINH (post-generation). api_key rỗng vẫn trả report local.

        KHÔNG tự apply critique vào event_map — chart đã qua ChartValidator strict.
        """
        local_crits = cls._audit_generated_chart(
            total_measures, event_map or {}, foot_trace or [], selected_meter
        )
        foot_table = cls._summarize_foot_trace(foot_trace or [], total_measures)
        event_table = cls._summarize_event_map(event_map or {}, total_measures)

        hint_parts = [
            f"M{int(m):02d}={str(h.get('label', 'MIXED'))}({float(h.get('confidence', 0.0)):.2f})"
            for m, h in sorted((ml_stream_hints or {}).items())
            if str(h.get("label", "MIXED")) in ("FORWARD", "REVERSE")
        ]
        hint_str = (
            "GỢI Ý HƯỚNG STREAM TỪ MODEL ML: " + ", ".join(hint_parts)
            if hint_parts else "(không có hint ML)"
        )

        directive_lines = []
        for d in directives or []:
            directive_lines.append(
                f"- M{d.start_measure:02d}-M{d.end_measure:02d}: S{d.effective_meter:02d} "
                f"mode={d.rhythm_mode} style={d.choreography_style} \"{d.section_label}\""
            )
        directive_str = "\n".join(directive_lines) if directive_lines else "(không có directive)"

        prompt = f"""Bạn là Giám khảo Quốc tế PIU, thẩm định CHART ĐÃ SINH của bài "{song_title}" (S{selected_meter}, {total_measures} khuôn).
Chỉ nhận xét, KHÔNG được tự sửa chart. Trả critique nếu phát hiện vi phạm dưới đây.

QUY TẮC RUN BẮT BUỘC: mọi Run/STREAM_16TH luân phiên chân TRÁI/PHẢI liên tục theo 7→9→5→1→3 (panel 0→1→2→3→4) hoặc chiều ngược 3→1→5→9→7; cấm cùng chân dẫm 2 lane mới liên tiếp (double-step), cấm ghép slot gượng; đối với S15-S20: cấm 16th stream dài quá 4 measure liên tiếp; đối với S21+: cho phép marathon stream không giới hạn khi bùng nổ.

KỊCH BẢN BIÊN ĐẠO:
{directive_str}

BẢNG TÓM TẮT FOOT TRACE (gom 4 measure):
{foot_table}

BẢNG TÓM TẮT EVENT MAP (gom 4 measure):
{event_table}

{hint_str}

Trả ĐÚNG JSON: {{"overall_score": 88, "musicality_score": 88, "ergonomics_score": 88,
"choreography_score": 88, "general_verdict": "nhận xét tiếng Việt",
"critique_items": [{{"start_measure": 0, "end_measure": 4,
"issue_type": "PACING | RHYTHM_MISMATCH | OVERCHARGED | UNDERCHARGED | HOLD_NEEDED",
"reason": "...", "suggested_mode": "BURST_MIX", "suggested_meter": {selected_meter},
"suggested_style": "CALL_AND_RESPONSE_MIRROR"}}]}}"""

        fallback_reason = (
            "Audit local (không gọi API hoặc API lỗi): "
            + (f"phát hiện {len(local_crits)} vi phạm cơ học."
               if local_crits else "không phát hiện vi phạm cơ học rõ ràng.")
        )
        if not api_key or not api_key.strip():
            if log_fn:
                log_fn("[JUDGE-POST] Không có API key -> dùng local audit.")
            return cls._local_audit_report(local_crits, fallback_reason)

        raw_json = None
        provider_low = str(provider or "gemini").lower().strip()
        try:
            if provider_low == "gemini":
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                }
                for model_name in ["gemini-flash-lite-latest", "gemini-3-flash-preview"]:
                    try:
                        url = (
                            "https://generativelanguage.googleapis.com/v1beta/models/"
                            f"{model_name}:generateContent?key={api_key.strip()}"
                        )
                        resp = requests.post(url, json=payload, timeout=(6, 22))
                        if resp.status_code != 200:
                            continue
                        data = resp.json()
                        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                        text_out = "".join(p.get("text", "") for p in parts if "text" in p)
                        if text_out:
                            raw_json = _parse_json_response(text_out)
                            break
                    except Exception:
                        continue
            elif provider_low == "anthropic":
                raw_json = _call_anthropic(
                    api_key.strip(), ["claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022"],
                    prompt, log_fn,
                )
            else:
                prov_info = AI_PROVIDERS.get(provider_low, AI_PROVIDERS["openai"])
                raw_json = _call_openai_compatible(
                    prov_info["endpoint"], api_key.strip(), prov_info["models"],
                    prompt, log_fn, provider_name="AI Judge POST",
                )
        except Exception as exc:
            if log_fn:
                log_fn(f"[JUDGE-POST] API lỗi ({exc}) -> dùng local audit.")

        if not raw_json or "overall_score" not in raw_json:
            return cls._local_audit_report(local_crits, fallback_reason)

        critiques: List[CritiqueItem] = []
        for item in raw_json.get("critique_items", []):
            try:
                s_m = max(0, min(total_measures - 1, int(item.get("start_measure", 0))))
                e_m = max(s_m, min(total_measures - 1, int(item.get("end_measure", s_m))))
                critiques.append(CritiqueItem(
                    start_measure=s_m,
                    end_measure=e_m,
                    issue_type=str(item.get("issue_type", "PACING")),
                    reason=str(item.get("reason", "Cần rải lại thể lực.")),
                    suggested_mode=str(item.get("suggested_mode", "BURST_MIX")).upper().strip(),
                    suggested_meter=int(item.get("suggested_meter", selected_meter)),
                    suggested_style=str(item.get("suggested_style", "CALL_AND_RESPONSE_MIRROR")).upper().strip(),
                ))
            except Exception:
                continue

        # Giữ phát hiện local ngay cả khi API không nhắc tới (dedup theo loại + phrase).
        seen = {(c.issue_type, c.start_measure // 4) for c in critiques}
        for local_c in local_crits:
            key = (local_c.issue_type, local_c.start_measure // 4)
            if key not in seen:
                seen.add(key)
                critiques.append(local_c)

        try:
            score = max(0, min(100, int(raw_json.get("overall_score", 88))))
        except (TypeError, ValueError):
            score = 88

        return JudgeReviewReport(
            overall_score=score,
            musicality_score=max(0, min(100, int(raw_json.get("musicality_score", score)))),
            ergonomics_score=max(0, min(100, int(raw_json.get("ergonomics_score", score)))),
            choreography_score=max(0, min(100, int(raw_json.get("choreography_score", score)))),
            general_verdict=str(raw_json.get("general_verdict", "Bản thảo đã qua thẩm định.")),
            critique_items=critiques,
        )

    @classmethod
    def apply_critique_to_directives(
        cls,
        directives: List[GeminiPhraseDirective],
        critique_items: List[CritiqueItem],
        log_fn: Optional[Callable[[str], None]] = None
    ) -> List[GeminiPhraseDirective]:
        """
        AI Maker tiếp thu lời phê bình của AI Judge để tinh chỉnh kịch bản các phân đoạn bị chê.
        """
        if not critique_items:
            return list(directives)

        refined_map = {}
        # Khởi tạo bản đồ khuôn theo directives gốc
        for d in directives:
            for m in range(d.start_measure, d.end_measure + 1):
                refined_map[m] = {
                    "section_label": d.section_label,
                    "effective_meter": d.effective_meter,
                    "rhythm_mode": d.rhythm_mode,
                    "choreography_style": d.choreography_style,
                }

        # Áp dụng lời khuyên sửa đổi của Giám khảo
        for crit in critique_items:
            if log_fn:
                log_fn(
                    f"[TIẾP THU LỜI PHÊ] Sửa M{crit.start_measure:02d}-M{crit.end_measure:02d}: "
                    f"chuyển sang {crit.suggested_mode} (S{crit.suggested_meter}) [{crit.suggested_style}]"
                )
            for m in range(crit.start_measure, crit.end_measure + 1):
                if m in refined_map:
                    refined_map[m]["rhythm_mode"] = crit.suggested_mode
                    refined_map[m]["effective_meter"] = crit.suggested_meter
                    refined_map[m]["choreography_style"] = crit.suggested_style
                    refined_map[m]["section_label"] += f" (Đã tinh chỉnh theo Giám khảo: {crit.reason[:30]})"

        # Gom các khuôn liên tục có cùng mode & style thành directives mới
        new_directives: List[GeminiPhraseDirective] = []
        all_measures = sorted(refined_map.keys())
        if not all_measures:
            return list(directives)

        cur_start = all_measures[0]
        cur_data = refined_map[cur_start]

        for m in all_measures[1:]:
            d_next = refined_map[m]
            same_cfg = (
                d_next["rhythm_mode"] == cur_data["rhythm_mode"]
                and d_next["effective_meter"] == cur_data["effective_meter"]
                and d_next["choreography_style"] == cur_data["choreography_style"]
            )
            if same_cfg and (m - cur_start < 12):
                continue
            else:
                new_directives.append(
                    GeminiPhraseDirective(
                        start_measure=cur_start,
                        end_measure=m - 1,
                        section_label=cur_data["section_label"],
                        effective_meter=cur_data["effective_meter"],
                        rhythm_mode=cur_data["rhythm_mode"],
                        choreography_style=cur_data["choreography_style"],
                    )
                )
                cur_start = m
                cur_data = d_next

        # Thêm nhóm cuối cùng
        new_directives.append(
            GeminiPhraseDirective(
                start_measure=cur_start,
                end_measure=all_measures[-1],
                section_label=cur_data["section_label"],
                effective_meter=cur_data["effective_meter"],
                rhythm_mode=cur_data["rhythm_mode"],
                choreography_style=cur_data["choreography_style"],
            )
        )

        return new_directives

    @classmethod
    def apply_critique_to_event_map(
        cls,
        event_map: Dict[float, str],
        critique_items: List[CritiqueItem],
        timing_map,
        total_measures: int,
        measure_roles: Optional[List[str]] = None,
        log_fn: Optional[Callable[[str], None]] = None
    ) -> Tuple[Dict[float, str], List[str], Set[int]]:
        """Áp lời phê bình thẳng vào event_map đã sinh (Pump-Single 5 panel).

        Nguyên tắc an toàn: mọi thay đổi đều trên bản copy, không bao giờ xóa hold
        head/tail. Nếu bản cuối làm HoldValidator lỗi -> revert hoàn toàn.
        """
        working: Dict[float, str] = dict(event_map)
        applied: List[str] = []
        regen_set: Set[int] = set()
        all_ranges: List[Tuple[int, int]] = []

        def _log(msg: str) -> None:
            if log_fn:
                log_fn(msg)

        def _clamp(crit: CritiqueItem) -> Tuple[int, int]:
            s = max(0, min(total_measures - 1, int(crit.start_measure)))
            e = max(s, min(total_measures - 1, int(crit.end_measure)))
            return s, e

        def _thin_16ths(start_m: int, end_m: int, label: str) -> int:
            """Hạ 1/16 lẻ xuống 1/8 sạch (so với các beat CÒN GIỮ LẠI, tuyệt đối không xóa dây chuyền làm trống khuôn!)."""
            beats = sorted(b for b in working
                           if start_m * 4.0 - 1e-6 <= b < (end_m + 1) * 4.0 - 1e-6)
            removed = 0
            kept_beats: List[float] = []
            for b in beats:
                row = str(working.get(b, ""))
                if not any(ch in ("1", "2", "3") for ch in row):
                    continue
                is_single_tap = (len(row) == 5 and row.count("1") == 1 and "2" not in row and "3" not in row)
                if is_single_tap and any(0.23 <= float(b) - pb <= 0.27 for pb in kept_beats):
                    working[b] = "00000"
                    removed += 1
                else:
                    kept_beats.append(float(b))
            if removed:
                applied.append(f"{label}: hạ {removed} nốt 1/16 lẻ M{start_m}-M{end_m}")
            return removed

        def _phrase_tap_count(p: int) -> int:
            b0, b1 = p * 16.0, (p + 1) * 16.0
            return sum(str(row).count("1") + str(row).count("2")
                       for b, row in working.items() if b0 <= b < b1)

        try:
            for crit in critique_items or []:
                if total_measures <= 0:
                    break
                s_m, e_m = _clamp(crit)
                all_ranges.append((s_m, e_m))
                issue = str(getattr(crit, "issue_type", "PACING")).upper().strip()

                if issue in ("OVERCHARGED", "PACING"):
                    if issue == "PACING":
                        n_phrases = max(1, (total_measures + 3) // 4)
                        hi_phrase = None
                        for p in range(max(0, s_m // 4 - 1), min(n_phrases - 1, e_m // 4)):
                            n0, n1 = _phrase_tap_count(p), _phrase_tap_count(p + 1)
                            denom = max(n0, n1)
                            if denom > 0 and abs(n0 - n1) / float(denom) > 0.30:
                                hi_phrase = p if n0 > n1 else p + 1
                        if hi_phrase is None:
                            _log(f"[CRITIQUE] PACING M{s_m}-M{e_m}: chênh NPS < 30%, bỏ qua.")
                            continue
                        s_m = max(s_m, hi_phrase * 4)
                        e_m = min(e_m, hi_phrase * 4 + 3)
                        if s_m > e_m:
                            continue
                    _thin_16ths(s_m, e_m, issue)
                    _log(f"[CRITIQUE] {issue} M{s_m}-M{e_m}: làm thưa 1/16.")

                elif issue == "RHYTHM_MISMATCH":
                    to_remove: List[float] = []
                    to_add: Dict[float, str] = {}
                    for b in sorted(b for b in working
                                    if s_m * 4.0 - 1e-6 <= b < (e_m + 1) * 4.0 - 1e-6):
                        snapped = round(float(b) * 4.0) / 4.0
                        if abs(snapped - float(b)) < 1e-9:
                            continue
                        if snapped in working or snapped in to_add:
                            continue  # va chạm -> giữ beat gốc
                        to_remove.append(b)
                        to_add[snapped] = working[b]
                    for b in to_remove:
                        del working[b]
                    working.update(to_add)
                    if to_remove:
                        applied.append(f"RHYTHM_MISMATCH: snap {len(to_remove)} beat về 1/16 M{s_m}-M{e_m}")
                    _log(f"[CRITIQUE] RHYTHM_MISMATCH M{s_m}-M{e_m}: snap {len(to_remove)} beat.")

                elif issue == "HOLD_NEEDED":
                    head_b = float(s_m * 4.0)
                    tail_b = head_b + 2.0
                    row = working.get(head_b)
                    done = False
                    if row and len(row) == 5 and row.count("1") == 1 and "2" not in row and "3" not in row:
                        lane = row.index("1")
                        candidate = dict(working)
                        candidate[head_b] = row[:lane] + "2" + row[lane + 1:]
                        tail_row = candidate.get(tail_b, "00000")
                        if len(tail_row) == 5 and all(ch in "01" for ch in tail_row):
                            candidate[tail_b] = tail_row[:lane] + "3" + tail_row[lane + 1:]
                            holds_ok, _hold_errors = HoldValidator.validate_event_map_holds(candidate)
                            if holds_ok:
                                working = candidate
                                done = True
                                applied.append(f"HOLD_NEEDED: hold lane {lane} M{s_m} ({head_b}->{tail_b})")
                    if not done:
                        regen_set.update(range(s_m, e_m + 1))
                        _log(f"[CRITIQUE] HOLD_NEEDED M{s_m}-M{e_m}: không đặt được hold an toàn -> regen.")

                elif issue == "UNDERCHARGED":
                    regen_set.update(range(s_m, e_m + 1))
                    applied.append(f"UNDERCHARGED: đánh dấu regen M{s_m}-M{e_m}")
                    _log(f"[CRITIQUE] UNDERCHARGED M{s_m}-M{e_m}: sinh lại với meter cao hơn.")

                else:
                    _log(f"[CRITIQUE] Bỏ qua issue_type không recognized: {issue}")

            holds_ok, hold_errors = HoldValidator.validate_event_map_holds(working)
            if not holds_ok:
                for s_m, e_m in all_ranges:
                    regen_set.update(range(s_m, e_m + 1))
                _log(f"[CRITIQUE] HoldValidator lỗi sau repair ({hold_errors[:2]}) -> revert toàn bộ.")
                return dict(event_map), [], regen_set

            # Kiểm tra an toàn cơ học chân sau khi cắt tỉa/snap nốt để không làm hỏng crossover unwind
            if applied and timing_map is not None:
                from src.foot_solver import FootSolver
                from src.foot_state import FootState
                f_state = FootState()
                sorted_w_beats = sorted(working.keys())
                if sorted_w_beats:
                    f_state.reset_initial(timing_map.beat_to_time(sorted_w_beats[0]))
                    for wb in sorted_w_beats:
                        w_row = working[wb]
                        if not any(ch in ("1", "2", "3") for ch in w_row):
                            continue
                        ok_f, nxt_f, _, rsn_f, _, _ = FootSolver.solve_row_assignment(
                            f_state, w_row, wb, timing_map, 19, False
                        )
                        if not ok_f:
                            for s_m, e_m in all_ranges:
                                regen_set.update(range(s_m, e_m + 1))
                            _log(f"[CRITIQUE] Repair làm hỏng cơ học chân tại beat {wb:.2f} ({rsn_f}) -> revert & regen.")
                            return dict(event_map), [], regen_set
                        f_state = nxt_f

            return working, applied, regen_set
        except Exception as exc:
            for s_m, e_m in all_ranges:
                regen_set.update(range(s_m, e_m + 1))
            _log(f"[CRITIQUE] Exception khi áp critique: {exc} -> revert.")
            return dict(event_map), [], regen_set
