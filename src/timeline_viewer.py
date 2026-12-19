"""
Timeline Viewer chuẩn phong cách PIUCenter (Pump It Up).
Tự động sinh file HTML tương tác độc lập (100% Offline, không phụ thuộc mạng):
- Bố cục 3 cột chuẩn PIUCenter: Phân đoạn Section -> Canvas 5 Panel nốt có nhãn chân L/R -> Minimap & Scrubber.
- Hỗ trợ cuộn mượt, kéo scrubber nhảy nhanh đến đoạn cao trào (Crux Section).
"""

import os
import json
from typing import Dict, List, Any, Optional
from src.timing import PiecewiseTimingMap
from src.foot_state import FootTraceEvent


class TimelineViewer:
    @staticmethod
    def generate_html(
        metadata: Dict[str, Any],
        event_map: Dict[float, str],
        timing_map: PiecewiseTimingMap,
        foot_traces: List[FootTraceEvent],
        output_html_path: str,
        section_plans: Optional[List[Any]] = None
    ) -> str:
        """
        Sinh file HTML tự chứa toàn bộ dữ liệu chart và giao diện tương tác chuẩn PIUCenter.
        """
        total_beats = max(event_map.keys()) + 4.0 if event_map else 16.0
        total_time = timing_map.beat_to_time(total_beats)
        total_measures = int(total_beats / 4.0) + 1

        # Trích xuất danh sách nốt và holds
        taps_data = []
        holds_data = []
        active_hold_starts: Dict[int, Dict[str, Any]] = {}

        # Sắp xếp các beat có nốt
        trace_lookup = {round(ev.beat, 4): ev for ev in foot_traces}

        sorted_beats = sorted(event_map.keys())
        for b in sorted_beats:
            row = event_map[b]
            t_sec = timing_map.beat_to_time(b)
            tr = trace_lookup.get(round(b, 4))
            l_assigned = tr.left_assigned if tr else []
            r_assigned = tr.right_assigned if tr else []

            for lane_i, ch in enumerate(row):
                foot_tag = None
                if lane_i in l_assigned:
                    foot_tag = "L"
                elif lane_i in r_assigned:
                    foot_tag = "R"

                if ch == '1':
                    taps_data.append({
                        "beat": round(b, 4),
                        "time": round(t_sec, 3),
                        "lane": lane_i,
                        "foot": foot_tag,
                        "measure": int(b // 4.0)
                    })
                elif ch == '2':
                    active_hold_starts[lane_i] = {
                        "beat_start": round(b, 4),
                        "time_start": round(t_sec, 3),
                        "lane": lane_i,
                        "foot": foot_tag,
                        "measure_start": int(b // 4.0)
                    }
                elif ch == '3':
                    if lane_i in active_hold_starts:
                        h_info = active_hold_starts.pop(lane_i)
                        holds_data.append({
                            "beat_start": h_info["beat_start"],
                            "beat_end": round(b, 4),
                            "time_start": h_info["time_start"],
                            "time_end": round(t_sec, 3),
                            "lane": lane_i,
                            "foot": h_info["foot"],
                            "measure_start": h_info["measure_start"],
                            "measure_end": int(b // 4.0)
                        })

        # Xử lý các hold chưa đóng đuôi
        for lane_i, h_info in active_hold_starts.items():
            holds_data.append({
                "beat_start": h_info["beat_start"],
                "beat_end": round(h_info["beat_start"] + 2.0, 4),
                "time_start": h_info["time_start"],
                "time_end": round(h_info["time_start"] + 1.0, 3),
                "lane": lane_i,
                "foot": h_info["foot"],
                "measure_start": h_info["measure_start"],
                "measure_end": h_info["measure_start"] + 1
            })

        # Phân đoạn sections
        sections_summary = []
        if section_plans:
            for m_idx, sp in enumerate(section_plans):
                role = getattr(sp, "role", "NORMAL")
                style = getattr(sp, "choreography_style", "AUTO")
                eff_m = getattr(sp, "effective_meter", metadata.get("meter", 15))
                is_crux = style == "CRUX_PEAK" or (role == "CLIMAX" and eff_m >= 18)
                sections_summary.append({
                    "measure": m_idx,
                    "beat_start": m_idx * 4.0,
                    "time_start": round(timing_map.beat_to_time(m_idx * 4.0), 2),
                    "role": role,
                    "style": style,
                    "effective_meter": eff_m,
                    "is_crux": is_crux
                })

        # Tính toán NPS theo từng cửa sổ 1 giây cho minimap
        nps_timeline = []
        window_size = 1.0
        cur_t = 0.0
        while cur_t <= total_time + 1.0:
            count = sum(1 for tp in taps_data if cur_t <= tp["time"] < cur_t + window_size)
            count += sum(1 for hd in holds_data if cur_t <= hd["time_start"] < cur_t + window_size)
            nps_timeline.append({"time": round(cur_t, 1), "nps": count})
            cur_t += window_size

        payload_json = json.dumps({
            "meta": metadata,
            "total_beats": round(total_beats, 2),
            "total_time": round(total_time, 2),
            "total_measures": total_measures,
            "taps": taps_data,
            "holds": holds_data,
            "sections": sections_summary,
            "nps_timeline": nps_timeline
        }, ensure_ascii=False)

        html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PumpChartGen Timeline — {metadata.get('title', 'Chart Preview')}</title>
  <style>
    :root {{
      --bg-dark: #0f172a;
      --panel-dark: #1e293b;
      --border-dark: #334155;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --accent-dl: #00d2ff;
      --accent-ul: #ff3366;
      --accent-c:  #ffcc00;
      --accent-ur: #ff3366;
      --accent-dr: #00d2ff;
      --foot-l: #ff2a55;
      --foot-r: #00b4d8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg-dark);
      color: var(--text-main);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }}
    header {{
      background: var(--panel-dark);
      border-bottom: 1px solid var(--border-dark);
      padding: 10px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      box-shadow: 0 4px 12px rgba(0,0,0,0.3);
      z-index: 10;
    }}
    .badge {{
      background: linear-gradient(135deg, #f59e0b, #d97706);
      color: #000;
      font-weight: 900;
      font-size: 1.1rem;
      padding: 4px 12px;
      border-radius: 6px;
      letter-spacing: 0.5px;
    }}
    .meta-title {{ font-size: 1.25rem; font-weight: 700; display: flex; align-items: center; gap: 12px; }}
    .meta-sub {{ font-size: 0.85rem; color: var(--text-muted); margin-top: 2px; }}
    .stats-bar {{ display: flex; gap: 16px; font-size: 0.85rem; }}
    .stat-box {{ background: rgba(0,0,0,0.3); padding: 4px 10px; border-radius: 4px; border: 1px solid var(--border-dark); }}
    .stat-val {{ font-weight: 700; color: #38bdf8; }}

    /* Layout 3 cột */
    .container {{
      display: flex;
      flex: 1;
      height: calc(100vh - 60px);
      overflow: hidden;
    }}
    /* Cột 1: Section Accordion */
    .col-sections {{
      width: 280px;
      background: var(--panel-dark);
      border-right: 1px solid var(--border-dark);
      overflow-y: auto;
      padding: 12px;
    }}
    .section-card {{
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border-dark);
      border-radius: 6px;
      padding: 10px;
      margin-bottom: 8px;
      cursor: pointer;
      transition: all 0.2s;
    }}
    .section-card:hover {{ background: rgba(56, 189, 248, 0.15); border-color: #38bdf8; }}
    .section-card.crux {{
      border-color: #f59e0b;
      background: rgba(245, 158, 11, 0.15);
      box-shadow: 0 0 10px rgba(245, 158, 11, 0.2);
    }}
    .sec-header {{ display: flex; justify-content: space-between; font-weight: 700; font-size: 0.85rem; }}
    .sec-sub {{ font-size: 0.75rem; color: var(--text-muted); margin-top: 4px; display: flex; gap: 8px; }}

    /* Cột 2: Canvas Timeline */
    .col-timeline {{
      flex: 1;
      position: relative;
      background: #090d16;
      overflow-y: auto;
      display: flex;
      justify-content: center;
    }}
    #timelineCanvas {{
      background: #020617;
      box-shadow: 0 0 24px rgba(0,0,0,0.8);
    }}

    /* Cột 3: Minimap & Scrubber */
    .col-minimap {{
      width: 140px;
      background: var(--panel-dark);
      border-left: 1px solid var(--border-dark);
      position: relative;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 8px 0;
    }}
    #minimapCanvas {{
      background: #020617;
      border: 1px solid var(--border-dark);
      border-radius: 4px;
      cursor: pointer;
    }}
    .minimap-scrubber {{
      position: absolute;
      left: 10px;
      width: 120px;
      background: rgba(56, 189, 248, 0.2);
      border: 2px solid #38bdf8;
      border-radius: 4px;
      pointer-events: none;
      transition: top 0.05s ease-out;
    }}
  </style>
</head>
<body>
  <header>
    <div class="meta-title">
      <span class="badge" id="lblMeter">S15</span>
      <div>
        <span id="lblTitle">Song Title</span>
        <div class="meta-sub" id="lblArtist">Artist • StepArtist • 140 BPM</div>
      </div>
    </div>
    <div class="stats-bar">
      <div class="stat-box">Nốt: <span class="stat-val" id="lblNotes">0</span></div>
      <div class="stat-box">Double-Steps: <span class="stat-val" style="color:#22c55e;">0.0</span></div>
      <div class="stat-box">Đỉnh NPS: <span class="stat-val" id="lblPeakNps">0.0</span></div>
      <div class="stat-box">Thời lượng: <span class="stat-val" id="lblDuration">0s</span></div>
    </div>
  </header>

  <div class="container">
    <!-- Cột 1: Section Navigator -->
    <div class="col-sections" id="sectionList">
      <h4 style="font-size:0.8rem; text-transform:uppercase; color:var(--text-muted); margin-bottom:8px;">Bố Cục Cấu Trúc (PIU Center)</h4>
      <!-- Danh sách section chèn tự động -->
    </div>

    <!-- Cột 2: Canvas Timeline -->
    <div class="col-timeline" id="timelineScrollArea">
      <canvas id="timelineCanvas" width="360"></canvas>
    </div>

    <!-- Cột 3: Minimap & Scrubber -->
    <div class="col-minimap">
      <div style="font-size:0.7rem; color:var(--text-muted); margin-bottom:4px;">MINIMAP & CRUX</div>
      <canvas id="minimapCanvas" width="120" height="600"></canvas>
    </div>
  </div>

  <script>
    const data = {payload_json};

    document.getElementById('lblMeter').innerText = 'S' + (data.meta.meter || 15);
    document.getElementById('lblTitle').innerText = data.meta.title || 'Untitled';
    document.getElementById('lblArtist').innerText = (data.meta.artist || 'Unknown') + ' • ' + (data.meta.bpm || 140) + ' BPM';
    document.getElementById('lblNotes').innerText = (data.taps.length + data.holds.length) + ' nốt';
    document.getElementById('lblDuration').innerText = data.total_time + 's';

    const maxNps = Math.max(...data.nps_timeline.map(p => p.nps), 1.0);
    document.getElementById('lblPeakNps').innerText = maxNps.toFixed(1);

    // 1. Dựng Section List
    const secList = document.getElementById('sectionList');
    data.sections.forEach(s => {{
      const div = document.createElement('div');
      div.className = 'section-card' + (s.is_crux ? ' crux' : '');
      div.innerHTML = `
        <div class="sec-header">
          <span>Measure ${{s.measure.toString().padStart(2, '0')}}</span>
          <span style="color:${{s.is_crux ? '#f59e0b' : '#38bdf8'}}">${{s.role}}</span>
        </div>
        <div class="sec-sub">
          <span>⏱️ ${{s.time_start}}s</span>
          <span>⚡ ${{s.style}}</span>
          ${{s.is_crux ? '<span style="color:#f59e0b; font-weight:bold;">⚠️ CRUX</span>' : ''}}
        </div>
      `;
      div.onclick = () => scrollToBeat(s.beat_start);
      secList.appendChild(div);
    }});

    // 2. Vẽ Canvas Timeline
    const canvas = document.getElementById('timelineCanvas');
    const ctx = canvas.getContext('2d');
    const pixelsPerBeat = 75; // Độ cao mỗi beat
    const totalHeight = Math.max(800, data.total_beats * pixelsPerBeat + 200);
    canvas.height = totalHeight;

    const laneWidth = 56;
    const laneColors = ['#00d2ff', '#ff3366', '#ffcc00', '#ff3366', '#00d2ff'];
    const laneLabels = ['↙', '↖', '⬜', '↗', '↘'];

    function drawTimeline() {{
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Kẻ 5 cột dọc
      for (let i = 0; i < 5; i++) {{
        const x = 40 + i * laneWidth;
        ctx.fillStyle = (i % 2 === 0) ? '#0a0f1d' : '#0e1626';
        ctx.fillRect(x, 0, laneWidth, canvas.height);
        ctx.strokeStyle = '#1e293b';
        ctx.strokeRect(x, 0, laneWidth, canvas.height);

        // Header icon
        ctx.fillStyle = laneColors[i];
        ctx.font = 'bold 16px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(laneLabels[i], x + laneWidth / 2, 24);
      }}

      // Vạch phân chia Measure và Beat
      for (let b = 0; b <= data.total_beats; b++) {{
        const y = 40 + b * pixelsPerBeat;
        const isMeasure = (b % 4 === 0);
        ctx.beginPath();
        ctx.moveTo(10, y);
        ctx.lineTo(40 + 5 * laneWidth, y);
        ctx.strokeStyle = isMeasure ? '#e2e8f0' : (b % 2 === 0 ? '#475569' : '#334155');
        ctx.lineWidth = isMeasure ? 2 : 1;
        ctx.stroke();

        if (isMeasure) {{
          ctx.fillStyle = '#94a3b8';
          ctx.font = '10px Consolas, monospace';
          ctx.textAlign = 'right';
          const mIdx = Math.floor(b / 4);
          ctx.fillText(`M${{mIdx}}`, 36, y + 4);
        }}
      }}

      // Vẽ Holds (Dải ruy băng phát sáng)
      data.holds.forEach(h => {{
        const x = 40 + h.lane * laneWidth;
        const yStart = 40 + h.beat_start * pixelsPerBeat;
        const yEnd = 40 + h.beat_end * pixelsPerBeat;
        const hHeight = Math.max(12, yEnd - yStart);

        // Thân hold
        ctx.fillStyle = laneColors[h.lane] + '55'; // Translucent
        ctx.fillRect(x + 10, yStart, laneWidth - 20, hHeight);
        ctx.strokeStyle = laneColors[h.lane];
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 10, yStart, laneWidth - 20, hHeight);

        // Đầu Hold
        drawNoteHead(x + laneWidth / 2, yStart, h.lane, h.foot);
      }});

      // Vẽ Taps
      data.taps.forEach(tp => {{
        const x = 40 + tp.lane * laneWidth;
        const y = 40 + tp.beat * pixelsPerBeat;
        drawNoteHead(x + laneWidth / 2, y, tp.lane, tp.foot);
      }});
    }}

    function drawNoteHead(cx, cy, lane, foot) {{
      const size = 16;
      ctx.save();
      ctx.translate(cx, cy);

      // Nốt mũi tên PIU
      ctx.fillStyle = laneColors[lane];
      ctx.beginPath();
      if (lane === 2) {{
        // Center vuông bo góc
        ctx.rect(-size + 2, -size + 2, size * 2 - 4, size * 2 - 4);
      }} else {{
        // Mũi tên góc
        ctx.arc(0, 0, size, 0, Math.PI * 2);
      }}
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Nhãn chân L / R (Chuẩn PIU Center)
      if (foot === 'L' || foot === 'R') {{
        const isL = (foot === 'L');
        ctx.fillStyle = isL ? '#ff2a55' : '#00b4d8';
        ctx.beginPath();
        ctx.arc(0, 0, 9, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(foot, 0, 1);
      }}

      ctx.restore();
    }}

    drawTimeline();

    // 3. Cuộn timeline
    const scrollArea = document.getElementById('timelineScrollArea');
    function scrollToBeat(b) {{
      const y = b * pixelsPerBeat;
      scrollArea.scrollTo({{ top: y, behavior: 'smooth' }});
    }}

    // 4. Vẽ Minimap & Tương tác Scrubber
    const mCanvas = document.getElementById('minimapCanvas');
    const mCtx = mCanvas.getContext('2d');
    mCanvas.height = Math.min(window.innerHeight - 100, 650);

    function drawMinimap() {{
      mCtx.clearRect(0, 0, mCanvas.width, mCanvas.height);
      const totalSec = Math.max(1, data.total_time);

      data.nps_timeline.forEach(p => {{
        const y = (p.time / totalSec) * mCanvas.height;
        const barW = (p.nps / maxNps) * (mCanvas.width - 30);
        
        // Màu sắc chuyển đổi theo mật độ nốt
        let col = '#22c55e';
        if (p.nps > 10) col = '#a855f7';
        else if (p.nps > 7) col = '#ef4444';
        else if (p.nps > 4) col = '#f59e0b';

        mCtx.fillStyle = col;
        mCtx.fillRect(25, y, barW, Math.max(2, mCanvas.height / data.nps_timeline.length));
      }});

      // Vạch Crux Section
      data.sections.filter(s => s.is_crux).forEach(s => {{
        const y = (s.time_start / totalSec) * mCanvas.height;
        mCtx.fillStyle = '#f59e0b';
        mCtx.font = 'bold 10px sans-serif';
        mCtx.fillText('⚠️', 4, y + 8);
      }});
    }}

    drawMinimap();

    mCanvas.onclick = (e) => {{
      const rect = mCanvas.getBoundingClientRect();
      const clickY = e.clientY - rect.top;
      const progress = clickY / mCanvas.height;
      const targetBeat = progress * data.total_beats;
      scrollToBeat(targetBeat);
    }};
  </script>
</body>
</html>
"""
        os.makedirs(os.path.dirname(os.path.abspath(output_html_path)), exist_ok=True)
        with open(output_html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return output_html_path
