"""A small PDF writer (no extra libraries) and the FloodGuard risk report.

Uses the 14 standard PDF fonts (Helvetica), so reports are English-only: Hindi and
Tamil text would need an embedded Unicode font.
"""

from __future__ import annotations

import time
import zlib
from datetime import datetime

PAGE_W, PAGE_H = 595.28, 841.89          # A4 in points
MARGIN = 48

# Helvetica advance widths (1/1000 em) for ASCII 32..126, from the standard AFM file.
_HELVETICA = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
]


def hex_rgb(colour: str) -> tuple[float, float, float]:
    colour = colour.lstrip("#")
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (0, 2, 4))


def text_width(text: str, size: float, bold: bool = False) -> float:
    total = 0
    for ch in text:
        code = ord(ch)
        total += _HELVETICA[code - 32] if 32 <= code <= 126 else 556
    return total * size / 1000 * (1.05 if bold else 1.0)


def wrap(text: str, size: float, width: float, bold: bool = False) -> list[str]:
    lines, line = [], ""
    for word in str(text).split():
        candidate = f"{line} {word}".strip()
        if text_width(candidate, size, bold) <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines or [""]


def _escape(text: str) -> bytes:
    replacements = {"–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...", "≈": "~",
                    "▲": "+", "▼": "-", "•": "-", "→": "->"}
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    raw = text.encode("cp1252", "replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


class PDF:
    def __init__(self, title: str = "FloodGuard AI report"):
        self.title = title
        self.pages: list[list[bytes]] = []
        self.current = 0
        self.new_page()

    def new_page(self) -> None:
        self.pages.append([])
        self.current = len(self.pages) - 1

    @property
    def ops(self) -> list[bytes]:
        return self.pages[self.current]

    # ---- drawing (origin at top-left, y grows downward) -------------------------
    def text(self, x, y, text, size=10, bold=False, colour="#191919", align="left") -> None:
        if align != "left":
            w = text_width(text, size, bold)
            x = x - w if align == "right" else x - w / 2
        r, g, b = hex_rgb(colour)
        self.ops.append(b"BT /%s %.1f Tf %.3f %.3f %.3f rg %.2f %.2f Td (" % (
            b"F2" if bold else b"F1", size, r, g, b, x, PAGE_H - y) + _escape(text) + b") Tj ET")

    def rect(self, x, y, w, h, fill="#000000", stroke=None, line_width=0.8) -> None:
        r, g, b = hex_rgb(fill) if fill else (0, 0, 0)
        cmd = b"%.3f %.3f %.3f rg " % (r, g, b) if fill else b""
        if stroke:
            sr, sg, sb = hex_rgb(stroke)
            cmd += b"%.3f %.3f %.3f RG %.2f w " % (sr, sg, sb, line_width)
        op = b"B" if fill and stroke else (b"f" if fill else b"S")
        self.ops.append(cmd + b"%.2f %.2f %.2f %.2f re %s" % (x, PAGE_H - y - h, w, h, op))

    def line(self, x1, y1, x2, y2, colour="#cccccc", width=0.8, dash=None) -> None:
        r, g, b = hex_rgb(colour)
        dash_cmd = (b"[%d %d] 0 d " % dash) if dash else b"[] 0 d "
        self.ops.append(b"%.3f %.3f %.3f RG %.2f w %s%.2f %.2f m %.2f %.2f l S" % (
            r, g, b, width, dash_cmd, x1, PAGE_H - y1, x2, PAGE_H - y2))

    def paragraph(self, x, y, text, width, size=10, bold=False, colour="#191919", leading=1.35) -> float:
        """Draw wrapped text; returns the y below the last line."""
        for line in wrap(text, size, width, bold):
            self.text(x, y + size, line, size, bold, colour)
            y += size * leading
        return y

    # ---- output -------------------------------------------------------------------
    def build(self) -> bytes:
        objects: list[bytes] = []

        def add(obj: bytes) -> int:
            objects.append(obj)
            return len(objects)

        catalog = add(b"")   # filled in below
        pages = add(b"")
        font1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        font2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        page_ids = []
        for ops in self.pages:
            stream = zlib.compress(b"\n".join(ops))
            content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream) + stream + b"\nendstream")
            page_ids.append(add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R "
                b"/Resources << /Font << /F1 %d 0 R /F2 %d 0 R >> >> >>" % (
                    pages, PAGE_W, PAGE_H, content, font1, font2)))
        objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages
        objects[pages - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
            b" ".join(b"%d 0 R" % p for p in page_ids), len(page_ids))
        info = add(b"<< /Title (" + _escape(self.title) + b") /Producer (FloodGuard AI) /CreationDate (D:"
                   + time.strftime("%Y%m%d%H%M%S").encode() + b") >>")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for number, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
        for offset in offsets:
            out += b"%010d 00000 n \n" % offset
        out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
            len(objects) + 1, catalog, info, xref)
        return bytes(out)


# =====================================================================================
# The FloodGuard report
# =====================================================================================
GREY, MUTED, INK, LINE = "#f2f4f7", "#5d6573", "#191919", "#e1e5eb"
ACCENT = "#257de0"
LEVEL_COLOURS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#f18a59", "severe": "#dc3c3d"}


class _Cursor:
    def __init__(self, pdf: PDF):
        self.pdf = pdf
        self.y = MARGIN

    def need(self, height: float) -> None:
        if self.y + height > PAGE_H - MARGIN - 20:
            self.pdf.new_page()
            self.y = MARGIN

    def heading(self, text: str) -> None:
        self.need(40)
        self.y += 10
        self.pdf.text(MARGIN, self.y + 12, text, 13, bold=True, colour=INK)
        self.y += 20
        self.pdf.line(MARGIN, self.y, PAGE_W - MARGIN, self.y, LINE)
        self.y += 10


def _day(d: str) -> str:
    try:
        return datetime.strptime(d, "%Y-%m-%d").strftime("%a %d %b")
    except ValueError:
        return d


def build_report(location: dict, analysis: dict, shelters: list | None = None,
                 generated_by: str | None = None, ml_forecast: dict | None = None) -> bytes:
    a, m = analysis, analysis["metrics"]
    pdf = PDF(f"FloodGuard AI report - {location['name']}")
    c = _Cursor(pdf)
    content_w = PAGE_W - 2 * MARGIN

    # ---- header band ----
    pdf.rect(0, 0, PAGE_W, 86, fill="#0e1015")
    pdf.text(MARGIN, 36, "FloodGuard AI", 18, bold=True, colour="#ffffff")
    pdf.text(MARGIN, 56, "Flood risk report", 11, colour="#9aa3b2")
    place = ", ".join(p for p in (location.get("name"), location.get("admin1"), location.get("country")) if p)
    pdf.text(PAGE_W - MARGIN, 36, place, 12, bold=True, colour="#ffffff", align="right")
    stamp = datetime.now().strftime("%d %b %Y, %H:%M")
    pdf.text(PAGE_W - MARGIN, 56, f"Generated {stamp}" + (f" by {generated_by}" if generated_by else ""),
             9, colour="#9aa3b2", align="right")
    c.y = 108

    # ---- risk summary ----
    colour = LEVEL_COLOURS.get(a["level"], ACCENT)
    pdf.rect(MARGIN, c.y, 120, 96, fill=GREY)
    pdf.text(MARGIN + 60, c.y + 50, str(a["score"]), 40, bold=True, colour=INK, align="center")
    pdf.text(MARGIN + 60, c.y + 68, "risk score / 100", 8, colour=MUTED, align="center")
    pdf.rect(MARGIN + 22, c.y + 76, 76, 14, fill=colour)
    pdf.text(MARGIN + 60, c.y + 86.5, f"{a['level_label'].upper()} RISK", 8, bold=True, colour="#10131a", align="center")
    x = MARGIN + 138
    y = pdf.paragraph(x, c.y + 4, a["headline"], content_w - 138, 12, bold=True)
    y = pdf.paragraph(x, y + 4, f"Confidence: {a['confidence']}. Coordinates {location['lat']:.4f}, "
                      f"{location['lon']:.4f}" + (f", elevation {m['elevation']:.0f} m." if m.get("elevation") is not None else "."),
                      content_w - 138, 9, colour=MUTED)
    if a.get("zones"):
        names = ", ".join(f"{z['name']} ({z['kind_label']})" for z in a["zones"])
        pdf.paragraph(x, y + 2, f"Inside mapped zone(s): {names}.", content_w - 138, 9, colour=MUTED)
    c.y += 110

    # ---- key numbers ----
    c.heading("Key numbers")
    rp = m.get("return_period")
    tiles = [
        ("Rain next 24 h", f"{m['rain_24h']:.1f} mm"),
        ("Rain next 72 h", f"{m['rain_72h']:.1f} mm"),
        ("Rain past 7 days", f"{m['rain_past_7d']:.1f} mm"),
        ("Soil moisture", "n/a" if m.get("soil_moisture") is None else f"{m['soil_moisture'] * 100:.0f}%"),
        ("River peak (7 d)", "no major river" if not m.get("river_significant") else f"{m['river_peak']:,.0f} m3/s"),
        ("Return period", "n/a" if rp is None else ("<2 years" if rp < 2 else f"~{rp:.0f} years")),
    ]
    tile_w = (content_w - 5 * 8) / 6
    for i, (label, value) in enumerate(tiles):
        tx = MARGIN + i * (tile_w + 8)
        pdf.rect(tx, c.y, tile_w, 44, fill=GREY)
        pdf.text(tx + 8, c.y + 15, label, 7.5, colour=MUTED)
        pdf.text(tx + 8, c.y + 33, value, 11 if len(value) < 12 else 8.5, bold=True)
    c.y += 56

    # ---- drivers ----
    c.heading("Why this score")
    for f in a["factors"]:
        c.need(26)
        pdf.text(MARGIN, c.y + 10, f["label"], 9.5, bold=True)
        pdf.text(MARGIN + 170, c.y + 10, f["value_text"], 9, colour=MUTED)
        pdf.text(PAGE_W - MARGIN, c.y + 10,
                 "n/a" if not f["available"] else f"{f['contribution']:+.1f} pts", 9.5, bold=True, align="right")
        bar_x, bar_w = MARGIN + 250, content_w - 250 - 60
        pdf.rect(bar_x, c.y + 3, bar_w, 6, fill="#e8ebf0")
        if f["available"] and f.get("sub"):
            pdf.rect(bar_x, c.y + 3, max(1.5, bar_w * min(1.0, f["sub"])), 6, fill=ACCENT)
        c.y += 15
        c.y = pdf.paragraph(MARGIN, c.y - 2, f["detail"], content_w, 8, colour=MUTED, leading=1.25) + 4

    # ---- outlook table + rain chart ----
    c.heading("7-day outlook")
    cols = [("Day", 0), ("Risk", 90), ("Level", 130), ("Rain (mm)", 210), ("Chance", 280), ("River (m3/s)", 340),
            ("Temp (C)", 430)]
    c.need(20 + 16 * len(a["timeline"]))
    for label, dx in cols:
        pdf.text(MARGIN + dx, c.y + 10, label, 8.5, bold=True, colour=MUTED)
    c.y += 16
    for d in a["timeline"]:
        pdf.line(MARGIN, c.y, PAGE_W - MARGIN, c.y, LINE, 0.5)
        values = [_day(d["date"]), str(d["score"]), d["level_label"], f"{d['rain']:.1f}",
                  "-" if d.get("prob") is None else f"{d['prob']}%",
                  "-" if d.get("discharge") is None else f"{d['discharge']:,.0f}",
                  "-" if d.get("tmax") is None else f"{d['tmax']:.0f} / {d['tmin']:.0f}"]
        for (label, dx), value in zip(cols, values):
            if label == "Level":
                pdf.rect(MARGIN + dx, c.y + 4, 7, 7, fill=LEVEL_COLOURS.get(d["level"], ACCENT))
                pdf.text(MARGIN + dx + 11, c.y + 11, value, 9)
            else:
                pdf.text(MARGIN + dx, c.y + 11, value, 9)
        c.y += 16
    c.y += 8

    daily = a["series"]["daily"]
    rains = daily["rain"]
    if rains:
        c.need(150)
        pdf.text(MARGIN, c.y + 10, "Daily rainfall (mm): grey = measured, blue = forecast", 9, bold=True)
        c.y += 18
        chart_h, chart_w = 100, content_w
        top = max(max(rains), 10)
        pdf.line(MARGIN, c.y + chart_h, MARGIN + chart_w, c.y + chart_h, "#9aa3b2")
        for frac in (0.5, 1.0):
            gy = c.y + chart_h - chart_h * frac
            pdf.line(MARGIN, gy, MARGIN + chart_w, gy, LINE, 0.5, dash=(2, 2))
            pdf.text(MARGIN + chart_w, gy - 2, f"{top * frac:.0f}", 7, colour=MUTED, align="right")
        slot = chart_w / len(rains)
        for i, value in enumerate(rains):
            h = chart_h * value / top
            fill = "#b9c1cc" if i < daily["today_index"] else ACCENT
            if h > 0:
                pdf.rect(MARGIN + i * slot + slot * 0.15, c.y + chart_h - h, slot * 0.7, h, fill=fill)
            if i % 2 == 0:
                pdf.text(MARGIN + i * slot + slot / 2, c.y + chart_h + 11, _day(daily["dates"][i])[:6], 6.5,
                         colour=MUTED, align="center")
        c.y += chart_h + 24

    # ---- ML forecast ----
    if ml_forecast:
        c.heading("FloodGuard river model (machine learning)")
        values = ", ".join(f"{_day(d)[:6]}: {q:,.0f}" for d, q in zip(ml_forecast["dates"], ml_forecast["q"]))
        c.y = pdf.paragraph(MARGIN, c.y, f"Forecast river flow (m3/s): {values}.", content_w, 9)
        skill = ml_forecast.get("skill_3d")
        if skill is not None:
            c.y = pdf.paragraph(MARGIN, c.y + 2, f"In backtesting on the last two years, the 3-day forecast was "
                                f"{skill * 100:.0f}% more accurate than assuming the river stays the same.",
                                content_w, 8.5, colour=MUTED)
        c.y += 6

    # ---- actions ----
    c.heading("What to do now")
    for i, action in enumerate(a["actions"], start=1):
        c.need(30)
        pdf.rect(MARGIN, c.y + 1, 14, 14, fill="#e3eefc")
        pdf.text(MARGIN + 7, c.y + 11, str(i), 8, bold=True, colour=ACCENT, align="center")
        c.y = pdf.paragraph(MARGIN + 22, c.y, action, content_w - 22, 9.5) + 4

    # ---- shelters ----
    if shelters:
        c.heading("Nearest evacuation shelters")
        for s in shelters:
            c.need(34)
            pdf.text(MARGIN, c.y + 11, s["name"], 10, bold=True)
            pdf.text(PAGE_W - MARGIN, c.y + 11, f"{s['distance_km']:.1f} km {s['compass']}  (~{s['walk_minutes']} min walk)",
                     9, align="right")
            extra = " | ".join(p for p in (s.get("address"), f"capacity {s['capacity']}" if s.get("capacity") else "",
                                           s.get("contact")) if p)
            if extra:
                pdf.text(MARGIN, c.y + 24, extra, 8.5, colour=MUTED)
            c.y += 32

    # ---- footer on every page ----
    total = len(pdf.pages)
    for n in range(total):
        pdf.current = n
        pdf.line(MARGIN, PAGE_H - 34, PAGE_W - MARGIN, PAGE_H - 34, LINE, 0.5)
        pdf.text(MARGIN, PAGE_H - 22, "Data: Open-Meteo, GloFAS (Copernicus), ERA5. FloodGuard AI is a decision-support "
                 "tool, not an official warning. Follow IMD / NDMA advisories.", 7, colour=MUTED)
        pdf.text(PAGE_W - MARGIN, PAGE_H - 22, f"Page {n + 1} of {total}", 7, colour=MUTED, align="right")
    return pdf.build()
