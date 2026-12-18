"""Generate a standalone interactive HTML diagnostics report for any PrismClean run."""

from __future__ import annotations

import html
import json
import os
import tempfile
from collections import Counter

from prismclean.core.pipeline import PipelineSummary
from prismclean.core.review import _fs_key, assert_non_destructive_output_file


def write_html_report(summary: PipelineSummary, output_path: str) -> str:
    abs_out = os.path.abspath(output_path)
    source_keys = set()
    source_inodes = set()
    for d in summary.decisions:
        src = d.record.metadata.get("source_path")
        if isinstance(src, str) and src:
            src_real = os.path.realpath(src)
            source_keys.add(_fs_key(src_real))
            if os.path.exists(src_real):
                st = os.stat(src_real)
                source_inodes.add((st.st_dev, st.st_ino))
    assert_non_destructive_output_file(abs_out, source_keys, source_inodes)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)

    source_stats = {}
    reason_counter = Counter()
    for d in summary.decisions:
        s = source_stats.setdefault(
            d.record.source,
            {"total": 0, "clean": 0, "quarantine": 0, "scores": []},
        )
        s["total"] += 1
        s["scores"].append(d.quality_score)
        if d.status == "quarantine":
            s["quarantine"] += 1
            for r in d.reasons:
                reason_counter[r.split("(")[0].strip()] += 1
        else:
            s["clean"] += 1

    rows_html = []
    for d in summary.decisions:
        badge_cls = (
            "bg-rose-500/15"
            if d.status == "quarantine"
            else "bg-emerald-500/15"
        )
        status_label = "Quarantined" if d.status == "quarantine" else "Kept"
        notes = " · ".join(d.reasons if d.status == "quarantine" else d.repair_notes) or "Clean"
        meta = d.record.metadata
        dur_txt = f"{meta['duration_sec']:.2f}s" if "duration_sec" in meta else "-"
        spk_txt = (
            f"{meta['speaker_similarity']:.3f}"
            if meta.get("speaker_similarity") is not None
            else "-"
        )
        span_txt = (
            f"{meta['trimmed_start_sec']:.2f}–{meta['trimmed_end_sec']:.2f}s"
            if "trimmed_start_sec" in meta and "trimmed_end_sec" in meta
            else "-"
        )
        rows_html.append(
            f"""<tr>
              <td class="mono">{html.escape(d.record.record_id)}</td>
              <td class="muted">{html.escape(d.record.source)}</td>
              <td class="mono">{span_txt}</td>
              <td class="mono">{dur_txt}</td>
              <td class="mono"><strong>{d.quality_score:.1f}</strong></td>
              <td class="mono">{spk_txt}</td>
              <td><span class="pill {badge_cls}">{status_label}</span></td>
              <td>{html.escape(notes)}</td>
            </tr>"""
        )

    source_cards = []
    for src, st in source_stats.items():
        avg_q = sum(st["scores"]) / max(1, len(st["scores"]))
        keep_pct = st["clean"] / max(1, st["total"]) * 100.0
        source_cards.append(
            f"""<div class="subcard">
              <div class="mono" style="font-size:12px;overflow:hidden;text-overflow:ellipsis;" title="{html.escape(src)}">{html.escape(src)}</div>
              <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:baseline;">
                <span style="font-size:18px;font-weight:700;">{st['clean']}/{st['total']}</span>
                <span class="muted">Kept {keep_pct:.0f}% · Avg {avg_q:.1f}</span>
              </div>
              <div style="margin-top:8px;height:6px;border-radius:999px;background:#1e293b;overflow:hidden;">
                <div style="height:100%;background:#6366f1;width:{keep_pct:.1f}%;"></div>
              </div>
            </div>"""
        )

    top_reasons_html = "".join(
        f'<span class="tag">{html.escape(k)} <strong style="color:#fb7185;margin-left:4px;">{v}</strong></span>'
        for k, v in reason_counter.most_common(6)
    ) or '<span class="muted">No quarantined slices</span>'

    extra_info = html.escape(json.dumps(summary.extra, ensure_ascii=False, indent=2))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PrismClean Diagnostics Report · {html.escape(summary.domain)}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #020617; color: #e2e8f0; }}
    .wrap {{ max-width: 1160px; margin: 0 auto; padding: 24px 16px; }}
    .grid {{ display: grid; gap: 12px; }}
    .g4 {{ grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }}
    .g3 {{ grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }}
    .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 16px; margin-bottom: 16px; }}
    .subcard {{ background: #0b1224; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; }}
    .muted {{ color: #94a3b8; font-size: 12px; }}
    .val {{ font-size: 26px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th {{ text-align: left; padding: 10px 12px; color: #94a3b8; font-size: 12px; border-bottom: 1px solid #1e293b; }}
    td {{ padding: 9px 12px; border-bottom: 1px solid #1e293b; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
    .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; }}
    .tag {{ display: inline-block; padding: 4px 10px; border-radius: 8px; background: #0b1224; border: 1px solid #1e293b; font-size: 12px; }}
    .bg-emerald-500\\/15 {{ background: rgba(16,185,129,.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,.35); }}
    .bg-rose-500\\/15 {{ background: rgba(244,63,94,.16); color: #fda4af; border: 1px solid rgba(244,63,94,.35); }}
    pre {{ background: #0b1224; border: 1px solid #1e293b; padding: 12px; border-radius: 10px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div style="display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px;">
      <div>
        <div class="muted mono">PRISMCLEAN · VOICE TRAINING DATA QUALITY GATE</div>
        <h1 style="margin:4px 0 0; font-size:22px;">Diagnostics Report · {html.escape(summary.domain)}</h1>
      </div>
      <div class="muted mono">PrismCleanNet Loss: {summary.model_loss_start:.4f} → {summary.model_loss_end:.4f}</div>
    </div>

    <div class="grid g4" style="margin-bottom:16px;">
      <div class="card"><div class="muted">Total Slices</div><div class="val">{summary.total_records}</div></div>
      <div class="card"><div class="muted">Kept &amp; Cleaned</div><div class="val" style="color:#34d399;">{summary.clean_count}</div></div>
      <div class="card"><div class="muted">Quarantined</div><div class="val" style="color:#fb7185;">{summary.quarantine_count}</div></div>
      <div class="card"><div class="muted">Kept Mean Quality</div><div class="val" style="color:#818cf8;">{summary.kept_mean_quality:.1f} / 100</div></div>
    </div>

    <div class="card">
      <div style="font-size:13px; font-weight:600; margin-bottom:10px;">Top Quarantine Reasons</div>
      <div style="display:flex; flex-wrap:wrap; gap:8px;">{top_reasons_html}</div>
    </div>

    <div class="card">
      <div style="font-size:13px; font-weight:600; margin-bottom:10px;">Per-Source Retention</div>
      <div class="grid g3">{"".join(source_cards)}</div>
    </div>

    <div class="card" style="overflow-x:auto;">
      <div style="font-size:13px; font-weight:600; margin-bottom:10px;">Slice-Level Audit Trail (Non-Destructive Boundaries)</div>
      <table>
        <thead>
          <tr>
            <th>Slice ID</th>
            <th>Source</th>
            <th>Source Span</th>
            <th>Duration</th>
            <th>Score</th>
            <th>Speaker Sim</th>
            <th>Status</th>
            <th>Notes / Attribution</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>

    <div class="card">
      <div style="font-size:13px; font-weight:600; margin-bottom:8px;">Run Summary &amp; Artifact Paths</div>
      <pre class="mono">{extra_info}</pre>
    </div>
  </div>
</body>
</html>
"""
    parent = os.path.dirname(abs_out)
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=".prismclean_report_", suffix=".html")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(doc)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_out)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return abs_out
