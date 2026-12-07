"""One-page printable report (HTML) for a coach or physio: open it and print to PDF."""
from __future__ import annotations

import html
from datetime import datetime

from agents.base import MOVEMENT_LABELS
from agents.router import EXPERT_LABELS


def build_report(user: str, report: dict, explanation: dict | None, plan: dict | None) -> str:
    e = html.escape
    flags = "".join(
        f"<tr><td>{e(f['label'])}</td><td>{e(f['value'])}</td><td>{', '.join(map(str, f['reps']))}</td>"
        f"<td>{f['severity']:.2f}</td><td>{e(EXPERT_LABELS.get(f['expert'], f['expert']))}</td></tr>"
        for f in report["flags"]) or "<tr><td colspan=5>No consistent risky pattern found.</td></tr>"
    expl = ""
    if explanation:
        expl = f"<p>{e(explanation['summary'])}</p>" + "".join(
            f"<p><b>{e(i['title'])}.</b> {e(i['text'])}</p>" for i in explanation["items"])
        if explanation.get("pain_note"):
            expl = f"<p class=warn>{e(explanation['pain_note'])}</p>" + expl
    exs = ""
    if plan:
        exs = "".join(f"<li><b>{e(x['name'])}</b> — {x['sets']} × {e(str(x['reps']))}. <i>{e(x['cue'])}</i></li>"
                      for x in plan["exercises"])
        exs = f"<ol>{exs}</ol><p><b>Week 1.</b> {e(plan['week1'])}</p><p><b>Week 2.</b> {e(plan['week2'])}</p>"
    skipped = "".join(f"<li>{e(s['label'])}: {e(s['reason'])}</li>" for s in report["skipped"] if s.get("hint"))
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>MoveSafe report - {e(user)}</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:780px;margin:24px auto;color:#1b1f24;line-height:1.45}}
h1{{margin:0 0 4px}} .muted{{color:#555}} table{{border-collapse:collapse;width:100%;margin:8px 0}}
td,th{{border:1px solid #ccd;padding:6px 8px;text-align:left;font-size:14px}} th{{background:#eef2f5}}
.badge{{display:inline-block;padding:4px 10px;border-radius:6px;font-weight:700;border:2px solid #333}}
.warn{{border-left:4px solid #b00;padding-left:8px}} @media print{{button{{display:none}}}}
</style></head><body>
<button onclick="window.print()">Print / save as PDF</button>
<h1>MoveSafe screening report</h1>
<p class=muted>{e(user)} · {datetime.now():%d %b %Y %H:%M} · {e(MOVEMENT_LABELS.get(report['movement'], report['movement']))}
 · {e(report['view'])} view · {report['n_reps']} reps</p>
<p><span class=badge>{e(report['risk_level'])} risk</span> &nbsp; score {report['score']:.2f} · confidence {report['confidence']:.0%}</p>
<h2>Findings</h2>
<table><tr><th>Pattern</th><th>Measured</th><th>Reps</th><th>Severity</th><th>Expert</th></tr>{flags}</table>
{"<h3>Not checked in this clip</h3><ul>" + skipped + "</ul>" if skipped else ""}
<h2>Explanation</h2>{expl}
<h2>Corrective plan</h2>{exs}
<p class=muted><small>MoveSafe is a screening and coaching aid, not a diagnosis. Thresholds follow published 2D screening
criteria (LESS, frontal plane projection angle) and need clinical validation. Anyone with pain or an existing injury
should consult a qualified physiotherapist or doctor. No video was stored.</small></p>
</body></html>"""
