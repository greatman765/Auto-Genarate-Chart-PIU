import json
from typing import List, Dict, Any, Optional
from src.foot_state import FootTraceEvent


class ReportGenerator:
    @staticmethod
    def export_reports(
        output_dir: str,
        base_title: str,
        generation_metadata: Dict[str, Any],
        foot_trace: List[FootTraceEvent],
        rejected_candidates: List[dict],
        pattern_usage: Dict[str, int],
        quality_metrics: Optional[dict] = None
    ) -> None:
        # 1. generation_report.json
        with open(f"{output_dir}/{base_title}_generation_report.json", "w", encoding="utf-8") as f:
            json.dump(generation_metadata, f, indent=2, ensure_ascii=False)

        # 2. foot_trace.json (xuất trace thực tế do engine giải)
        trace_data = []
        for ev in foot_trace:
            trace_data.append({
                "beat": round(ev.beat, 4),
                "time_sec": round(ev.time_sec, 4),
                "row": ev.row,
                "left_assigned": ev.left_assigned,
                "right_assigned": ev.right_assigned,
                "active_holds": ev.active_holds,
                "orientation_before": ev.orientation_before,
                "orientation_after": ev.orientation_after,
                "transition_cost": round(ev.transition_cost, 3),
                "accumulated_load": round(ev.accumulated_load_after, 3),
                "movement_family": ev.movement_family,
                "pattern": ev.pattern_name,
                "notes": ev.notes_or_reasons
            })

        with open(f"{output_dir}/{base_title}_foot_trace.json", "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False)

        # 3. rejected_candidates.json
        with open(f"{output_dir}/{base_title}_rejected_candidates.json", "w", encoding="utf-8") as f:
            json.dump(rejected_candidates, f, indent=2, ensure_ascii=False)

        # 4. pattern_usage.json
        with open(f"{output_dir}/{base_title}_pattern_usage.json", "w", encoding="utf-8") as f:
            json.dump(pattern_usage, f, indent=2, ensure_ascii=False)

        # 5. quality_metrics.json (Giai đoạn 4)
        if quality_metrics is not None:
            with open(f"{output_dir}/{base_title}_quality_metrics.json", "w", encoding="utf-8") as f:
                json.dump(quality_metrics, f, indent=2, ensure_ascii=False)