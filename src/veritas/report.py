from __future__ import annotations

import html
from typing import Iterable

from veritas.config import FEATURE_LABELS, MODALITY_KEYS, MODALITY_LABELS
from veritas.models import AnalysisReport, TranscriptSegment

_MODALITY_COLORS: dict[str, str] = {
    "overall": "#201c30",
    "micro_expression": "#e0483e",
    "ocular_head": "#c97a00",
    "rppg": "#138a5e",
    "audio_prosody": "#1a73b8",
    "linguistic": "#7c4dff",
}

_MODALITY_TONES: dict[str, str] = {
    "micro_expression": "#ffe4d6",
    "ocular_head": "#fff0c2",
    "rppg": "#d8f3e5",
    "audio_prosody": "#dcefff",
    "linguistic": "#ece5ff",
}

_KIND_LABELS: dict[str, tuple[str, str]] = {
    "neutral": ("中性问题", "#1d7a4a"),
    "critical": ("关键问题", "#d23a1c"),
    "control": ("对照问题", "#b4690e"),
}

_CUE_COLORS: dict[str, str] = {
    "filler": "#eab308",
    "hedging": "#1a73b8",
    "honesty_emphasis": "#d23a1c",
    "negation": "#e67700",
    "first_person_singular": "#1d7a4a",
}


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _fmt_time(sec: float) -> str:
    total = max(0.0, float(sec))
    mins = int(total // 60)
    rem = total - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _risk_color(level: str) -> str:
    if level == "elevated":
        return "#d23a1c"
    if level == "moderate":
        return "#b4690e"
    return "#1d7a4a"


def _render_timeline_svg(report: AnalysisReport) -> str:
    width = 960
    height = 324
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    dur = max(1.0, float(report.duration_sec))
    pts = report.timeline

    def _x(t: float) -> float:
        return pad_l + (max(0.0, min(dur, t)) / dur) * plot_w

    def _y(score: float) -> float:
        return pad_t + plot_h - (max(0.0, min(100.0, score)) / 100.0) * plot_h

    parts: list[str] = [
        f'<svg class="timeline-svg" viewBox="0 0 {width} {height}" role="img" aria-label="多模态风险时间轴曲线">',
        '<defs>',
    ]
    for idx, m in enumerate(report.qa_markers):
        mx0 = _x(m.start_sec)
        mx1 = _x(m.end_sec)
        if mx1 > mx0:
            parts.append(
                f'<clipPath id="qa-clip-{idx}"><rect x="{mx0:.1f}" y="6" width="{mx1 - mx0:.1f}" height="20" rx="4"/></clipPath>'
            )
    parts.append('</defs>')
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="12" fill="#fffcf7" stroke="#eee3d3"/>'
    )

    # Grid lines at 0, 20, 40, 65, 80, 100
    for val, dash, col in (
        (20, "3,4", "#e3d7c5"),
        (40, "5,4", "#b4690e"),
        (65, "5,4", "#d23a1c"),
        (80, "3,4", "#e3d7c5"),
    ):
        yy = _y(val)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="1" stroke-dasharray="{dash}" opacity="0.68"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#6c6579" font-size="11">{val}</text>'
        )

    parts.append(f'<text x="{pad_l - 8}" y="{_y(0) + 4:.1f}" text-anchor="end" fill="#6c6579" font-size="11">0</text>')
    parts.append(f'<text x="{pad_l - 8}" y="{_y(100) + 4:.1f}" text-anchor="end" fill="#6c6579" font-size="11">100</text>')

    # Baseline highlight band (label stays inside plot area below top Q&A track)
    if report.baseline.start_sec is not None and report.baseline.end_sec is not None:
        bx0 = _x(report.baseline.start_sec)
        bx1 = _x(report.baseline.end_sec)
        if bx1 > bx0:
            parts.append(
                f'<rect x="{bx0:.1f}" y="{pad_t}" width="{bx1 - bx0:.1f}" height="{plot_h}" '
                f'fill="#1d7a4a" opacity="0.11"/>'
            )
            parts.append(
                f'<text x="{bx0 + 6:.1f}" y="{pad_t + 16}" fill="#1d7a4a" font-size="11" font-weight="600">基线区间</text>'
            )

    # Q&A marker top ribbons in dedicated track above plot area (y = 6..26) with clipPath
    for idx, m in enumerate(report.qa_markers):
        mx0 = _x(m.start_sec)
        mx1 = _x(m.end_sec)
        if mx1 > mx0:
            _, color = _KIND_LABELS.get(m.kind, ("问答", "#1a73b8"))
            parts.append(
                f'<rect x="{mx0:.1f}" y="6" width="{max(4.0, mx1 - mx0):.1f}" height="20" rx="6" '
                f'fill="{color}" opacity="0.18" stroke="{color}" stroke-width="1"/>'
            )
            parts.append(
                f'<g clip-path="url(#qa-clip-{idx})">'
                f'<text x="{mx0 + 6:.1f}" y="20" fill="#201c30" font-size="10.5" font-weight="600">{_esc(m.label[:18])}</text>'
                f'</g>'
            )

    # Anomaly highlight bands
    for ev in report.anomalies:
        ax0 = _x(ev.start_sec)
        ax1 = _x(ev.end_sec)
        if ax1 > ax0:
            parts.append(
                f'<rect x="{ax0:.1f}" y="{pad_t}" width="{ax1 - ax0:.1f}" height="{plot_h}" '
                f'fill="#d23a1c" opacity="0.10"/>'
            )

    def _polyline(series: Iterable[tuple[float, float]], stroke: str, width_px: float, opacity: float) -> str:
        coords = " ".join(f"{_x(t):.1f},{_y(v):.1f}" for t, v in series)
        if not coords:
            return ""
        return (
            f'<polyline fill="none" stroke="{stroke}" stroke-width="{width_px}" '
            f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}" points="{coords}"/>'
        )

    if pts:
        for mod in MODALITY_KEYS:
            if not report.modalities.get(mod) or not report.modalities[mod].available:
                continue
            parts.append(
                _polyline(
                    ((p.t, getattr(p, mod)) for p in pts),
                    stroke=_MODALITY_COLORS[mod],
                    width_px=1.5,
                    opacity=0.72,
                )
            )
        parts.append(
            _polyline(
                ((p.t, p.overall) for p in pts),
                stroke=_MODALITY_COLORS["overall"],
                width_px=2.8,
                opacity=0.98,
            )
        )

    # X-axis ticks
    tick_count = min(10, max(2, int(round(dur / 2.0))))
    for k in range(tick_count + 1):
        t_val = dur * k / float(tick_count)
        xx = _x(t_val)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t + plot_h}" x2="{xx:.1f}" y2="{pad_t + plot_h + 5}" stroke="#dfd1bd"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" fill="#6c6579" font-size="11">{t_val:.0f}s</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_highlighted_transcript_segment(seg: TranscriptSegment) -> str:
    text = seg.text
    if not seg.cues:
        return _esc(text)
    out: list[str] = []
    cursor = 0
    for cue in sorted(seg.cues, key=lambda c: (c.start_char, c.end_char)):
        s0 = max(cursor, min(len(text), cue.start_char))
        s1 = max(s0, min(len(text), cue.end_char))
        if s0 > cursor:
            out.append(_esc(text[cursor:s0]))
        color = _CUE_COLORS.get(cue.category, "#38bdf8")
        out.append(
            f'<mark class="cue" style="border-color:{color};background:{color}22" '
            f'title="{_esc(cue.category_label)}">{_esc(text[s0:s1])}</mark>'
        )
        cursor = s1
    if cursor < len(text):
        out.append(_esc(text[cursor:]))
    return "".join(out)


def render_html_report(report: AnalysisReport) -> str:
    """Generate a fully self-contained offline warm-cream HTML report with embedded SVG timeline."""
    r_color = _risk_color(report.risk_level)
    svg_chart = _render_timeline_svg(report)

    warnings_html = ""
    if report.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in report.warnings)
        warnings_html = f'<section class="card warn-card"><h3>质量与环境提醒</h3><ul>{items}</ul></section>'

    modality_cards: list[str] = []
    for mod in MODALITY_KEYS:
        m = report.modalities.get(mod)
        if m is None:
            continue
        col = _MODALITY_COLORS[mod]
        tone = _MODALITY_TONES.get(mod, "#f7efe3")
        status_badge = (
            f'<span class="pill" style="background:rgba(255,255,255,0.82);color:{col}">权重 {m.weight * 100:.0f}%</span>'
            if m.available
            else '<span class="pill pill-muted">已自动降级</span>'
        )
        metric_items: list[str] = []
        for k, v in m.key_metrics.items():
            if k in ("hrv_rmssd", "f0_mean", "f0_std", "jitter_pct", "shimmer_pct") and v <= 0.0:
                continue
            label_zh, unit = FEATURE_LABELS.get(k, (k, ""))
            val_str = f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"
            unit_html = f" {unit}" if unit else ""
            metric_items.append(
                f'<div class="kv"><span>{_esc(label_zh)}</span><strong class="num">{val_str}{_esc(unit_html)}</strong></div>'
            )
            if len(metric_items) >= 4:
                break
        metrics_rows = "".join(metric_items)
        note_html = f'<p class="muted small">{_esc(m.note)}</p>' if m.note else ""
        modality_cards.append(
            f"""
            <div class="mod-card" style="background:linear-gradient(135deg,rgba(255,255,255,0.62),transparent 48%),{tone}">
              <div class="mod-head">
                <span class="dot" style="background:{col}"></span>
                <h4>{_esc(m.name)}</h4>
                {status_badge}
              </div>
              <div class="mod-score-row">
                <span class="mod-score">{m.score:.1f}</span>
                <span class="muted">峰值 {m.peak_score:.1f} / 置信度 {m.confidence * 100:.0f}%</span>
              </div>
              <div class="bar"><div class="bar-fill" style="width:{min(100.0, m.score):.1f}%;background:{col}"></div></div>
              <div class="kv-grid">{metrics_rows}</div>
              {note_html}
            </div>
            """
        )

    qa_section = ""
    if report.qa_comparison:
        rows_html: list[str] = []
        for row in report.qa_comparison:
            kind_lbl, kind_col = _KIND_LABELS.get(row.kind, ("问答", "#38bdf8"))
            rc = _risk_color(row.risk_level)
            mods = "、".join(row.triggered_modalities) if row.triggered_modalities else "无显著触发"
            delta_cls = "delta-up" if row.delta_vs_baseline >= 10.0 else "delta-flat"
            rows_html.append(
                f"""
                <tr>
                  <td><strong>{_esc(row.label)}</strong></td>
                  <td><span class="pill" style="background:{kind_col}22;color:{kind_col}">{_esc(kind_lbl)}</span></td>
                  <td>{_fmt_time(row.start_sec)} - {_fmt_time(row.end_sec)}</td>
                  <td><strong>{row.avg_score:.1f}</strong></td>
                  <td>{row.peak_score:.1f}</td>
                  <td class="{delta_cls}">{row.delta_vs_baseline:+.1f}</td>
                  <td><span class="pill" style="background:{rc}22;color:{rc}">{_esc(row.risk_label)}</span></td>
                  <td>{_esc(mods)}</td>
                  <td class="excerpt">{_esc(row.transcript_excerpt or "—")}</td>
                </tr>
                """
            )
        qa_section = f"""
        <section class="card">
          <h2>问答分段逐题风险对比表</h2>
          <p class="muted small">基准均分参考：{report.baseline.baseline_avg_score:.1f} 分（{_esc(report.baseline.description)}）</p>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>问题标签</th><th>类型</th><th>时间区间</th><th>均分</th><th>峰值</th>
                  <th>基线增量</th><th>风险等级</th><th>主要触发模态</th><th>对应转写摘录</th>
                </tr>
              </thead>
              <tbody>{"".join(rows_html)}</tbody>
            </table>
          </div>
        </section>
        """
    else:
        qa_section = """
        <section class="card">
          <h2>问答分段逐题风险对比表</h2>
          <p class="muted">当前报告未标注问答时间区间。可在 Web 工作台添加中性问题与关键问题标记后重新导出。</p>
        </section>
        """

    anomalies_html: list[str] = []
    if report.anomalies:
        for ev in report.anomalies:
            rc = _risk_color(ev.risk_level)
            ev_list = "".join(f"<li>{_esc(item)}</li>" for item in ev.evidence)
            excerpt_line = (
                f'<p class="quote">对应语段：{_esc(ev.transcript_excerpt)}</p>'
                if ev.transcript_excerpt
                else ""
            )
            anomalies_html.append(
                f"""
                <div class="event-card" style="border-left-color:{rc}">
                  <div class="event-head">
                    <strong>{_fmt_time(ev.start_sec)} - {_fmt_time(ev.end_sec)}</strong>
                    <span class="pill" style="background:{rc}22;color:{rc}">峰值 {ev.peak_score:.1f} 分 / 均值 {ev.avg_score:.1f} 分</span>
                  </div>
                  <p>{_esc(ev.summary)}</p>
                  <ul>{ev_list}</ul>
                  {excerpt_line}
                </div>
                """
            )
    else:
        anomalies_html.append('<p class="muted">全片未检出综合偏离分数持续超过 58 分的高风险片段。</p>')

    transcript_html: list[str] = []
    if report.transcript:
        for seg in report.transcript:
            tags = ""
            if seg.response_latency_sec > 1.0:
                tags += f'<span class="pill pill-warn">应答延迟 {seg.response_latency_sec:.1f}s</span>'
            if seg.intra_pause_count > 0:
                tags += f'<span class="pill pill-warn">句内迟疑 {seg.intra_pause_count} 次</span>'
            transcript_html.append(
                f"""
                <div class="seg-row">
                  <div class="seg-meta">
                    <span class="mono">{_fmt_time(seg.start_sec)} - {_fmt_time(seg.end_sec)}</span>
                    {tags}
                  </div>
                  <div class="seg-text">{_render_highlighted_transcript_segment(seg)}</div>
                </div>
                """
            )
    else:
        transcript_html.append('<p class="muted">未包含语音转写文本或当前任务未开启 ASR 转写。</p>')

    legend_items = "".join(
        f'<span class="legend-item"><i style="background:{_MODALITY_COLORS[k]}"></i>{_esc(lbl)}</span>'
        for k, lbl in [("overall", "综合偏离分"), *[(m, MODALITY_LABELS[m]) for m in MODALITY_KEYS]]
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Veritas Cam 多模态分析报告 - {_esc(report.title)}</title>
<style>
  :root {{
    --bg: #fff9f1; --panel: #ffffff; --panel2: #f7efe3; --border: #eee3d3;
    --fg: #201c30; --muted: #6c6579; --accent: #d23a1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px 60px; background-color: var(--bg);
    color: var(--fg);
    font-family: "Geist Variable", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif; line-height: 1.6;
  }}
  h1, h2 {{ text-wrap: balance; }}
  .num {{ font-variant-numeric: tabular-nums; }}
  .container {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  header.hero {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-top: 4px solid var(--accent);
    border-radius: 22px; padding: 22px 26px; display: flex; justify-content: space-between;
    align-items: center; flex-wrap: wrap; gap: 16px;
    box-shadow: 0 18px 40px -28px rgba(32, 28, 48, 0.24);
  }}
  h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 850; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px; font-size: 17px; font-weight: 800; color: var(--fg); }}
  h3, h4 {{ margin: 0; font-size: 15px; font-weight: 700; }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; color: var(--muted); }}
  .score-box {{ text-align: right; min-width: 210px; }}
  .big-score {{ font-size: 46px; font-weight: 900; line-height: 1.05; color: {r_color}; font-variant-numeric: tabular-nums; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 22px; padding: 18px 22px;
    box-shadow: 0 18px 40px -28px rgba(32, 28, 48, 0.2);
  }}
  .disclaimer {{
    background: #edf7f1; border: 1px solid #bfe5ce; font-size: 13px; color: #3c364f; font-weight: 600;
  }}
  .warn-card {{ border-color: #efd39e; background: #fbf4e8; }}
  .warn-card ul {{ margin: 8px 0 0; padding-left: 20px; color: #966018; font-size: 13px; }}
  .pill {{
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}
  .pill-muted {{ background: #f7efe3; color: #6c6579; }}
  .pill-warn {{ background: #fbf4e8; color: #b4690e; margin-left: 6px; }}
  .mod-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }}
  .mod-card {{
    background: var(--panel2); border: 1px solid rgba(255, 255, 255, 0.7); border-radius: 18px; padding: 14px;
    box-shadow: 0 14px 28px -24px rgba(32, 28, 48, 0.35);
  }}
  .mod-head {{ display: flex; align-items: center; gap: 8px; justify-content: space-between; margin-bottom: 8px; }}
  .mod-head h4 {{ flex: 1; font-size: 14px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }}
  .mod-score-row {{ display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 6px; }}
  .mod-score {{ font-size: 26px; font-weight: 800; font-variant-numeric: tabular-nums; }}
  .bar {{ height: 6px; background: rgba(255, 255, 255, 0.72); border-radius: 999px; overflow: hidden; margin-bottom: 10px; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .kv-grid {{ display: grid; grid-template-columns: 1fr; gap: 4px; font-size: 12px; }}
  .kv {{ display: flex; justify-content: space-between; color: #4a435d; }}
  .kv strong {{ color: var(--fg); }}
  .timeline-svg {{ width: 100%; height: auto; display: block; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; font-size: 12px; color: var(--muted); }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }}
  .legend-item i {{ width: 12px; height: 3.5px; display: inline-block; border-radius: 2px; }}
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 700; background: #f7efe3; }}
  .delta-up {{ color: #d23a1c; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .delta-flat {{ color: #1d7a4a; font-weight: 700; font-variant-numeric: tabular-nums; }}
  .excerpt {{ max-width: 240px; color: #3c364f; }}
  .event-card {{
    background: #fcf6ed; border: 1px solid var(--border); border-left-width: 4px;
    border-radius: 14px; padding: 12px 14px; margin-bottom: 10px;
  }}
  .event-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px; }}
  .event-card ul {{ margin: 6px 0; padding-left: 18px; font-size: 13px; color: #3c364f; }}
  .quote {{ margin: 6px 0 0; font-size: 13px; color: #d23a1c; font-weight: 600; }}
  .seg-row {{ padding: 10px 0; border-bottom: 1px solid var(--border); }}
  .seg-meta {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
  .mono {{ font-family: Consolas, monospace; }}
  mark.cue {{
    color: #201c30; padding: 1px 5px; border-radius: 4px; border-bottom: 2px solid;
  }}
  .muted {{ color: var(--muted); }}
  .small {{ font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div>
      <h1>Veritas Cam 多模态生理与认知负荷分析报告</h1>
      <div class="meta-row">
        <span>样本：<strong>{_esc(report.title)}</strong></span>
        <span>时长：{report.duration_sec:.1f}s ({report.fps:.1f} fps)</span>
        <span>场景预设：{_esc(report.scene_preset_label)}</span>
        <span>生成时间：{_esc(report.created_at[:19].replace("T", " "))} UTC</span>
      </div>
      <div class="meta-row" style="margin-top:6px;">
        <span>基线校准：{_esc(report.baseline.description)}</span>
      </div>
    </div>
    <div class="score-box">
      <div class="big-score">{report.overall_score:.1f}</div>
      <div><span class="pill" style="background:{r_color}22;color:{r_color}">{_esc(report.risk_label)}</span></div>
      <div class="muted small" style="margin-top:6px;">峰值 {report.peak_score:.1f} / 综合置信度 {report.overall_confidence * 100:.0f}%</div>
    </div>
  </header>

  <section class="card disclaimer">{_esc(report.disclaimer)}</section>
  {warnings_html}

  <section class="card">
    <h2>五模态客观信号摘要</h2>
    <div class="mod-grid">{"".join(modality_cards)}</div>
  </section>

  <section class="card">
    <h2>多模态时间轴偏离曲线</h2>
    <div class="legend">{legend_items}</div>
    {svg_chart}
  </section>

  {qa_section}

  <section class="card">
    <h2>高风险异常事件证据链</h2>
    {"".join(anomalies_html)}
  </section>

  <section class="card">
    <h2>带欺骗语言学标签高亮的完整转写</h2>
    <div class="legend">
      <span class="legend-item"><i style="background:#d23a1c"></i>刻意强调诚实</span>
      <span class="legend-item"><i style="background:#1a73b8"></i>模糊回避疏离</span>
      <span class="legend-item"><i style="background:#eab308"></i>认知填充迟疑</span>
      <span class="legend-item"><i style="background:#e67700"></i>否定防御</span>
      <span class="legend-item"><i style="background:#1d7a4a"></i>第一人称单数</span>
    </div>
    {"".join(transcript_html)}
  </section>

  <section class="card small muted">
    <h3>科学方法说明</h3>
    <p>本报告基于个体稳健中位数与 1.4826×MAD 尺度执行相对基线校准，融合面部 ARKit 52 维 Blendshapes 微表情动作单元、EAR 眨眼抑制反弹与头部角速度、Wang 2016 POS 非接触皮肤正交投影心率与 100Hz 样条插值 HRV RMSSD、YIN 累积均值归一化基频与同音节微扰以及 Newman 2003 双语非重叠词类分析。多模态协同升高叠加最高 10 分加成，单一模态孤立异常自动乘以 0.85 抑制误报。</p>
  </section>
</div>
</body>
</html>
"""
