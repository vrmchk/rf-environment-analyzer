"""PDF report of a session (FR-14): session details, summary, event map and event table.

Built with ReportLab: platypus for the pages and tables, reportlab.graphics for the map.
"""

import io
from collections import Counter
from datetime import datetime

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    LongTable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from rfea_backend.db.models import EVENT_COLUMNS
from rfea_backend.sources.virtual import SceneInfo

IDENTIFIED = colors.HexColor("#1b9e77")
UNKNOWN = colors.HexColor("#d95f02")
GRID = colors.HexColor("#c8c8c8")
MAIN_PARAMS = ("gamma_db", "tau", "k_max")
PAGE = landscape(A4)
MARGIN = 15 * mm


def session_report(session: dict, events: list[dict], scene: SceneInfo | None = None) -> bytes:
    """`scene` sets the map's frequency band and time span; without it they follow the events."""
    styles = getSampleStyleSheet()
    body, small = styles["BodyText"], styles["BodyText"].clone("small", fontSize=7, leading=9)
    width = PAGE[0] - 2 * MARGIN
    story = [
        Paragraph("RF environment analyzer: session report", styles["Title"]),
        Paragraph("Session", styles["Heading2"]),
        _grid(_details(session, small), [45 * mm, width - 45 * mm]),
        Paragraph("Summary", styles["Heading2"]),
        *_summary(events, body),
        KeepTogether(
            [
                Paragraph("Event map", styles["Heading2"]),
                Paragraph(
                    "Each event spans its band, from detection to decision (scene time).", body
                ),
                event_map(events, scene, width, 95 * mm),
            ]
        ),
        Paragraph("Events", styles["Heading2"]),
    ]
    if events:
        story.append(_event_table(events))
    else:
        story.append(Paragraph("The session has no events.", body))
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=PAGE, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN,
                            title=f"Session {session['id']}")  # fmt: skip
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out.getvalue()


def _details(s: dict, small) -> list[list]:
    model, params = s["model"] or {}, s["params"] or {}
    main = ", ".join(f"{k} = {params[k]}" for k in MAIN_PARAMS if k in params)
    other = ", ".join(f"{k} = {v}" for k, v in params.items() if k not in MAIN_PARAMS)
    end = s["end_reason"] or "running"
    if s.get("error"):
        end += f": {s['error']}"
    return [
        ["Session", s["id"]],
        ["Scene", s["scene"]],
        ["Scene SHA-256", s["scene_sha256"]],
        ["Started (UTC)", _when(s["started_at"])],
        ["Ended (UTC)", _when(s["ended_at"])],
        ["End reason", end],
        ["Parameters", main],
        ["Other parameters", Paragraph(other, small)],
        ["Model classes", Paragraph(", ".join(model.get("classes", [])), small)],
        ["Model T*", _num(model.get("temperature"))],
        ["Model commit", model.get("commit") or "—"],
        ["Model SHA-256", model.get("sha256") or "—"],
    ]


def _summary(events: list[dict], body) -> list:
    n = len(events)
    ident = sum(e["status"] == "identified" for e in events)
    text = f"Events: {n}. Identified: {ident}. Unknown: {n - ident}."
    if not n:
        return [Paragraph(text, body)]
    by_class = Counter(e["label"] if e["status"] == "identified" else "unknown" for e in events)
    counts = sorted(by_class.items(), key=lambda x: (-x[1], x[0]))
    rows = [["Class", "Events", "Share, %"]] + [[c, k, f"{100 * k / n:.1f}"] for c, k in counts]
    return [Paragraph(text, body), Spacer(1, 2 * mm),
            _grid(rows, [40 * mm, 25 * mm, 25 * mm], header=True)]  # fmt: skip


def event_map(events: list[dict], scene: SceneInfo | None, w: float, h: float) -> Drawing:
    """Frequency on x, scene time on y (top = 0 s, as the waterfall reads from top to bottom)."""
    if scene is not None:
        f_lo = scene.center_freq - scene.sample_rate / 2
        f_hi = scene.center_freq + scene.sample_rate / 2
        t_hi = scene.duration_s
    elif events:
        f_lo = min(e["center_freq_hz"] - e["bandwidth_hz"] / 2 for e in events)
        f_hi = max(e["center_freq_hz"] + e["bandwidth_hz"] / 2 for e in events)
        t_hi = max(e["decided_at_s"] for e in events)
    else:
        f_lo, f_hi, t_hi = 0.0, 1.0, 1.0
    f_hi, t_hi = max(f_hi, f_lo + 1.0), max(t_hi, 0.1)
    left, bottom, right, top = 40, 28, 90, 16
    pw, ph = w - left - right, h - bottom - top
    x = lambda f: left + (f - f_lo) / (f_hi - f_lo) * pw  # noqa: E731
    y = lambda t: bottom + ph - t / t_hi * ph  # noqa: E731
    d = Drawing(w, h)
    d.add(Rect(left, bottom, pw, ph, fillColor=None, strokeColor=colors.black, strokeWidth=0.5))
    for i in range(6):
        f, t = f_lo + i * (f_hi - f_lo) / 5, i * t_hi / 5
        d.add(Line(x(f), bottom, x(f), bottom + ph, strokeColor=GRID, strokeWidth=0.3))
        d.add(Line(left, y(t), left + pw, y(t), strokeColor=GRID, strokeWidth=0.3))
        d.add(String(x(f), bottom - 10, f"{f / 1e6:.3f}", fontSize=7, textAnchor="middle"))
        d.add(String(left - 3, y(t) - 2.5, f"{t:.1f}", fontSize=7, textAnchor="end"))
    d.add(String(left + pw / 2, 2, "Frequency, MHz", fontSize=8, textAnchor="middle"))
    d.add(String(left, bottom + ph + 6, "Time, s", fontSize=8, textAnchor="middle"))
    for e in events:
        c = IDENTIFIED if e["status"] == "identified" else UNKNOWN
        x0 = x(e["center_freq_hz"] - e["bandwidth_hz"] / 2)
        x1 = x(e["center_freq_hz"] + e["bandwidth_hz"] / 2)
        y0, y1 = y(e["detected_at_s"]), y(e["decided_at_s"])
        hh = max(y0 - y1, 1.5)  # a decision in the first frame would be invisible
        d.add(Rect(x0, y0 - hh, max(x1 - x0, 1.0), hh, fillColor=c, strokeColor=c, strokeWidth=0.3))
    for i, (name, c) in enumerate((("identified", IDENTIFIED), ("unknown", UNKNOWN))):
        ly = bottom + ph - 12 - i * 14
        d.add(Rect(left + pw + 10, ly, 10, 8, fillColor=c, strokeColor=c))
        d.add(String(left + pw + 24, ly + 1, name, fontSize=8))
    return d


def _event_table(events: list[dict]) -> LongTable:
    rows = [EVENT_COLUMNS] + [[_cell(k, e[k]) for k in EVENT_COLUMNS] for e in events]
    t = LongTable(rows, repeatRows=1)  # repeats the header on every page
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 6.5),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 6.5),
        ("ALIGN", (0, 0), (-1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))  # fmt: skip
    return t


def _cell(key: str, v) -> str:
    if v is None:
        return ""
    if key in ("detected_at", "decided_at"):
        return datetime.fromisoformat(v).strftime("%H:%M:%S.%f")[:-3]
    if key in ("center_freq_hz", "bandwidth_hz"):
        return f"{v:.0f}"
    if key in ("detected_at_s", "decided_at_s", "observation_s"):
        return f"{v:.2f}"
    if key in ("confidence",):
        return f"{v:.3f}"
    if key == "snr_db":
        return f"{v:.1f}"
    return str(v)


def _grid(rows: list[list], widths: list[float], header: bool = False) -> Table:
    """Key-value rows (bold keys) or, with `header`, a table with a bold header row."""
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (0, -1), "Helvetica-Bold", 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, GRID),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]  # fmt: skip
    if header:
        style += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
                  ("FONT", (0, 1), (0, -1), "Helvetica", 8),
                  ("ALIGN", (1, 0), (-1, -1), "RIGHT")]  # fmt: skip
    t.setStyle(TableStyle(style))
    return t


def _num(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def _when(v: str | None) -> str:
    return "—" if v is None else datetime.fromisoformat(v).strftime("%Y-%m-%d %H:%M:%S")


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.drawRightString(PAGE[0] - MARGIN, MARGIN / 2, f"Page {doc.page}")
    canvas.restoreState()
