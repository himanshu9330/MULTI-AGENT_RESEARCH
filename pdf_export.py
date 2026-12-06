"""Generate a formatted PDF from a Markdown research report using ReportLab and mermaid.ink."""

import base64
from datetime import datetime
import io
import re
from xml.sax.saxutils import escape

import requests
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _format_inline(text: str) -> str:
    """Convert inline Markdown (**bold**, `code`, [label](url)) to ReportLab XML."""
    escaped = escape(text)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2" color="#c2590a"><u>\1</u></a>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', escaped)
    return escaped


_MERMAID_PNG_CACHE: dict[str, bytes] = {}


def render_mermaid_png(diagram_code: str) -> tuple[bytes | None, str]:
    """Render Mermaid diagram via mermaid.ink with caching. Returns (png_bytes, status) where status is 'valid', 'invalid', or 'unknown'."""
    key = (diagram_code or "").strip()
    if not key:
        return None, "invalid"
    if key in _MERMAID_PNG_CACHE:
        return _MERMAID_PNG_CACHE[key], "valid"
    try:
        encoded = base64.urlsafe_b64encode(key.encode("utf-8")).decode("ascii")
        resp = requests.get(f"https://mermaid.ink/img/{encoded}?type=png&bgColor=FFFFFF", timeout=10)
        if resp.status_code == 200 and resp.content:
            _MERMAID_PNG_CACHE[key] = resp.content
            return resp.content, "valid"
        if resp.status_code == 400:
            return None, "invalid"
        return None, "unknown"
    except Exception:
        return None, "unknown"


def _fetch_mermaid_png(diagram_code: str) -> bytes | None:
    """Render Mermaid diagram to PNG bytes via mermaid.ink, returning None if offline/failed."""
    png_bytes, _ = render_mermaid_png(diagram_code)
    return png_bytes


def _safe_paragraph(raw_text: str, style, xml_text: str | None = None) -> Paragraph:
    """Create a ReportLab Paragraph, falling back to plain escaped text if markup parsing fails."""
    candidate = xml_text if xml_text is not None else _format_inline(raw_text)
    try:
        return Paragraph(candidate, style)
    except Exception:
        return Paragraph(escape(raw_text or ""), style)


def _build_plain_fallback_pdf(report_md: str, title: str, score) -> bytes:
    """Last-resort plain-text PDF builder so a valid PDF is always returned."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title or "Research Report"), styles["Title"]), Spacer(1, 10)]
    if score is not None:
        story.append(Paragraph(escape(f"Score: {score}/10"), styles["Normal"]))
        story.append(Spacer(1, 8))
    for line in (report_md or "").splitlines():
        if line.strip():
            story.append(Paragraph(escape(line), styles["Normal"]))
        else:
            story.append(Spacer(1, 4))
    doc.build(story)
    return buffer.getvalue()


def build_pdf(report_md: str, title: str = "Research Report", score=None) -> bytes:
    """Build a formatted PDF document from Markdown and return its bytes."""
    try:
        return _build_formatted_pdf(report_md, title, score)
    except Exception:
        return _build_plain_fallback_pdf(report_md, title, score)


def _build_formatted_pdf(report_md: str, title: str = "Research Report", score=None) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#182238"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#182238"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=10,
        spaceAfter=4,
    )
    h3_style = ParagraphStyle(
        "H3",
        parent=styles["Heading3"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#c2590a"),
        spaceBefore=8,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1f2937"),
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=16,
        firstLineIndent=-10,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["Code"],
        fontSize=8.5,
        leading=11,
        backColor=colors.HexColor("#f3f4f6"),
        textColor=colors.HexColor("#111827"),
        leftIndent=8,
        rightIndent=8,
        spaceBefore=4,
        spaceAfter=8,
    )

    story = []
    story.append(_safe_paragraph(title or "Research Report", title_style, escape(title or "Research Report")))
    score_text = f"  |  Score: {score}/10" if score is not None else ""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(_safe_paragraph(f"Generated by ResearchMind  |  {timestamp}{score_text}", meta_style, f"Generated by ResearchMind  |  {timestamp}{score_text}"))

    lines = (report_md or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        # Mermaid block
        if stripped.lower().startswith("```mermaid"):
            i += 1
            mermaid_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                mermaid_lines.append(lines[i])
                i += 1
            diagram_code = "\n".join(mermaid_lines).strip()
            png_bytes = _fetch_mermaid_png(diagram_code) if diagram_code else None
            if png_bytes:
                img = Image(io.BytesIO(png_bytes))
                max_w = doc.width
                if img.drawWidth > max_w:
                    scale = max_w / img.drawWidth
                    img.drawWidth *= scale
                    img.drawHeight *= scale
                story.append(Spacer(1, 6))
                story.append(img)
                story.append(Spacer(1, 8))
            i += 1
            continue

        # Generic code block
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(code_lines), code_style))
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and "|" in stripped[1:]:
            raw_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_str = lines[i].strip().strip("|")
                cells = [c.strip() for c in row_str.split("|")]
                if cells and not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    raw_rows.append(cells)
                i += 1
            if raw_rows:
                max_cols = max(len(r) for r in raw_rows)
                if max_cols > 0:
                    table_rows = [
                        [_safe_paragraph(c, body_style) for c in (r + [""] * (max_cols - len(r)))]
                        for r in raw_rows
                    ]
                    tbl = Table(table_rows, repeatRows=1)
                    tbl.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]))
                    story.append(Spacer(1, 4))
                    story.append(tbl)
                    story.append(Spacer(1, 8))
            continue

        if not stripped:
            story.append(Spacer(1, 4))
            i += 1
            continue

        # Headings
        h_match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            raw_heading = h_match.group(2).strip()
            style = {1: h1_style, 2: h2_style}.get(level, h3_style)
            story.append(_safe_paragraph(raw_heading, style))
            i += 1
            continue

        # Bullets / numbered lists
        b_match = re.match(r"^[-*]\s+(.*)$", stripped)
        n_match = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if b_match:
            raw_bullet = b_match.group(1)
            story.append(_safe_paragraph(f"- {raw_bullet}", bullet_style, f"&bull; {_format_inline(raw_bullet)}"))
            i += 1
            continue
        if n_match:
            raw_num_text = n_match.group(2)
            story.append(
                _safe_paragraph(
                    f"{n_match.group(1)} {raw_num_text}",
                    bullet_style,
                    f"{escape(n_match.group(1))} {_format_inline(raw_num_text)}",
                )
            )
            i += 1
            continue

        story.append(_safe_paragraph(stripped, body_style))
        i += 1

    doc.build(story)
    return buffer.getvalue()
