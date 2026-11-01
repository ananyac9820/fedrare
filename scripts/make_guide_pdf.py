"""
Turn docs/PROJECT_GUIDE.md into a typeset PDF for the team.

A small Markdown renderer rather than a general one: it handles exactly the subset the guide
uses - headings, paragraphs, bullets, numbered lists, block quotes, fenced code, pipe tables,
bold, italic, inline code, and an explicit `<!-- pagebreak -->` marker. Keeping it small means
the output is predictable; if you add Markdown the guide does not already use, teach it here.

    python scripts/make_guide_pdf.py

Writes docs/PROJECT_GUIDE.pdf.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, HRFlowable, KeepTogether, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "PROJECT_GUIDE.md"
OUTPUT = ROOT / "docs" / "PROJECT_GUIDE.pdf"

INK = colors.HexColor("#16191c")
BODY = colors.HexColor("#33393d")
FAINT = colors.HexColor("#7e858a")
RULE = colors.HexColor("#d9d3c7")
ACCENT = colors.HexColor("#18407a")
WASH = colors.HexColor("#f3efe6")
PAPER = colors.HexColor("#faf7f1")


def register_fonts() -> None:
    d = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
    for name, file in [
        ("Body", "DejaVuSerif.ttf"), ("Body-Bold", "DejaVuSerif-Bold.ttf"),
        ("Body-Italic", "DejaVuSerif-Italic.ttf"), ("Body-BoldItalic", "DejaVuSerif-BoldItalic.ttf"),
        ("Head", "DejaVuSans.ttf"), ("Head-Bold", "DejaVuSans-Bold.ttf"),
        ("Mono", "DejaVuSansMono.ttf"), ("Mono-Bold", "DejaVuSansMono-Bold.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(d / file)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                                  italic="Body-Italic", boldItalic="Body-BoldItalic")
    pdfmetrics.registerFontFamily("Head", normal="Head", bold="Head-Bold",
                                  italic="Head", boldItalic="Head-Bold")


def styles() -> dict:
    base = getSampleStyleSheet()
    s = {
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Head-Bold", fontSize=22,
                             leading=26, spaceBefore=0, spaceAfter=14, textColor=INK),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Head-Bold", fontSize=14,
                             leading=18, spaceBefore=18, spaceAfter=7, textColor=INK),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontName="Head-Bold", fontSize=11.5,
                             leading=15, spaceBefore=13, spaceAfter=5, textColor=ACCENT),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontName="Body", fontSize=9.6,
                               leading=14.6, spaceAfter=8, textColor=BODY, alignment=TA_JUSTIFY),
        "bullet": ParagraphStyle("bullet", parent=base["BodyText"], fontName="Body", fontSize=9.6,
                                 leading=14.4, spaceAfter=4, textColor=BODY,
                                 leftIndent=13, bulletIndent=2),
        "quote": ParagraphStyle("quote", parent=base["BodyText"], fontName="Body-Italic",
                                fontSize=10.2, leading=15.5, spaceBefore=6, spaceAfter=10,
                                textColor=INK, leftIndent=12, rightIndent=10,
                                borderPadding=(8, 8, 8, 10), backColor=WASH),
        "code": ParagraphStyle("code", parent=base["BodyText"], fontName="Mono", fontSize=8,
                               leading=11.4, textColor=INK, spaceAfter=0, spaceBefore=0),
        "cell": ParagraphStyle("cell", parent=base["BodyText"], fontName="Body", fontSize=8.4,
                               leading=11.6, spaceAfter=0, textColor=BODY),
        "cellhead": ParagraphStyle("cellhead", parent=base["BodyText"], fontName="Head-Bold",
                                   fontSize=8.1, leading=11, spaceAfter=0, textColor=INK),
        "title": ParagraphStyle("title", fontName="Head-Bold", fontSize=34, leading=37,
                                textColor=INK, spaceAfter=0),
        "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=19,
                                   textColor=BODY, spaceAfter=0),
        "meta": ParagraphStyle("meta", fontName="Mono", fontSize=8.4, leading=14, textColor=FAINT),
        "toc1": ParagraphStyle("toc1", fontName="Head-Bold", fontSize=10.5, leading=20,
                               textColor=INK),
        "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=9.4, leading=15,
                               textColor=BODY, leftIndent=16),
    }
    return s


# ---------------------------------------------------------------- inline markup

def inline(text: str) -> str:
    """Markdown inline -> reportlab's mini-HTML, escaping everything else."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text.startswith("**", i):
            j = text.find("**", i + 2)
            if j != -1:
                out.append(f"<b>{html.escape(text[i + 2:j])}</b>")
                i = j + 2
                continue
        if text[i] == "`":
            j = text.find("`", i + 1)
            if j != -1:
                out.append('<font face="Mono" size="8.4">'
                           f"{html.escape(text[i + 1:j])}</font>")
                i = j + 1
                continue
        if text[i] == "*" and not text.startswith("**", i):
            j = text.find("*", i + 1)
            if j != -1 and j > i + 1:
                out.append(f"<i>{html.escape(text[i + 1:j])}</i>")
                i = j + 1
                continue
        out.append(html.escape(text[i]))
        i += 1
    return "".join(out)


# ---------------------------------------------------------------- blocks

def is_rule(line: str) -> bool:
    """True for a table's `| --- | --- |` separator, and only that."""
    body = line.replace("|", "").strip()
    return "-" in body and set(body) <= set("-: ")


def code_block(lines: list[str], st: dict) -> Table:
    body = "<br/>".join(
        html.escape(l).replace(" ", "&nbsp;") or "&nbsp;" for l in lines)
    inner = Paragraph(body, st["code"])
    t = Table([[inner]], colWidths=[166 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WASH),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def pipe_table(rows: list[list[str]], st: dict) -> Table:
    header, body = rows[0], rows[1:]
    ncols, avail, pad = len(header), 166 * mm, 13.0

    # Every column must at least fit its longest single word, or reportlab breaks words
    # mid-letter ("G0a" became three lines). Whatever is left over goes by content length.
    mins, weights = [], []
    for c in range(ncols):
        cells = [header[c]] + [r[c] for r in body if c < len(r)]
        plain = [re.sub(r"[*`]", "", x) for x in cells]
        widest_word = max(
            [pdfmetrics.stringWidth(w, "Body-Bold", 8.4) for x in plain for w in x.split()]
            or [0.0])
        mins.append(min(widest_word + pad, avail * 0.45))
        weights.append(max(sum(len(x) for x in plain) / max(1, len(plain)), 4))

    if sum(mins) > avail:                      # too many columns to honour every minimum
        widths = [avail * m / sum(mins) for m in mins]
    else:
        spare = avail - sum(mins)
        total = sum(weights)
        widths = [m + spare * w / total for m, w in zip(mins, weights)]

    data = [[Paragraph(inline(c), st["cellhead"]) for c in header]]
    data += [[Paragraph(inline(c), st["cell"]) for c in r] for r in body]

    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), WASH),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, RULE),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


class Heading(Paragraph):
    """A paragraph that reports itself to the table of contents."""

    def __init__(self, text, style, level, key):
        super().__init__(text, style)
        self._level, self._key, self._raw = level, key, text

    @property
    def plain(self) -> str:
        return re.sub("<[^>]+>", "", self._raw)

    def draw(self):
        super().draw()
        self.canv.bookmarkPage(self._key)
        self.canv.addOutlineEntry(self.plain, self._key, self._level, 0)


class GuideDoc(BaseDocTemplate):
    """Feeds every Heading it lays out to the table of contents."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Heading):
            self.notify("TOCEntry",
                        (flowable._level, flowable.plain, self.page, flowable._key))


def parse(md: str, st: dict) -> list:
    flow, lines, i = [], md.splitlines(), 0
    key = 0
    while i < len(lines):
        line = lines[i]

        if line.strip() == "<!-- pagebreak -->":
            flow.append(PageBreak())
            i += 1
            continue

        if line.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            flow.append(Spacer(1, 3))
            flow.append(code_block(lines[i + 1:j], st))
            flow.append(Spacer(1, 11))
            i = j + 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and is_rule(lines[i + 1]):
            rows, j = [], i
            while j < len(lines) and lines[j].startswith("|"):
                if not is_rule(lines[j]):
                    rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            width = max(len(r) for r in rows)
            rows = [r + [""] * (width - len(r)) for r in rows]
            flow.append(Spacer(1, 3))
            flow.append(pipe_table(rows, st))
            flow.append(Spacer(1, 12))
            i = j
            continue

        if line.startswith("# ") or line.startswith("## ") or line.startswith("### "):
            level = line.count("#", 0, 4) - 1
            text = inline(line.lstrip("#").strip())
            key = key + 1
            style = st[f"h{level + 1}"]
            if level == 0:
                flow.append(Heading(text, style, 0, f"h{key}"))
                flow.append(HRFlowable(width="100%", thickness=1.1, color=INK,
                                       spaceBefore=1, spaceAfter=15))
            else:
                flow.append(CondPageBreak(34 * mm))
                flow.append(Heading(text, style, level, f"h{key}"))
            i += 1
            continue

        if line.startswith("> "):
            buf = []
            while i < len(lines) and lines[i].startswith("> "):
                buf.append(lines[i][2:].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(buf)), st["quote"]))
            continue

        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            items = []
            while i < len(lines):
                m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                if not m:
                    if lines[i].startswith("  ") and lines[i].strip() and items:
                        items[-1] = (items[-1][0], items[-1][1] + " " + lines[i].strip())
                        i += 1
                        continue
                    break
                marker = "•" if m.group(2) in "-*" else m.group(2)
                items.append((marker, m.group(3)))
                i += 1
            for marker, text in items:
                flow.append(Paragraph(inline(text), st["bullet"], bulletText=marker))
            flow.append(Spacer(1, 6))
            continue

        if not line.strip():
            i += 1
            continue

        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#|\||>|```|\s*([-*]|\d+\.)\s|<!--)", lines[i]):
            buf.append(lines[i].strip())
            i += 1
        flow.append(Paragraph(inline(" ".join(buf)), st["body"]))
    return flow


# ---------------------------------------------------------------- page furniture

def make_decorator(st: dict):
    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(PAPER)
        canvas.rect(0, 0, *A4, stroke=0, fill=1)
        page = canvas.getPageNumber()
        if page > 1:
            canvas.setFont("Mono", 7.6)
            canvas.setFillColor(FAINT)
            canvas.drawString(22 * mm, 13 * mm, "EARN - the whole project, explained")
            canvas.drawRightString(A4[0] - 22 * mm, 13 * mm, str(page))
            canvas.setStrokeColor(RULE)
            canvas.setLineWidth(0.4)
            canvas.line(22 * mm, 17 * mm, A4[0] - 22 * mm, 17 * mm)
        canvas.restoreState()
    return decorate


def cover(st: dict) -> list:
    return [
        Spacer(1, 52 * mm),
        Paragraph("EARN", st["title"]),
        Spacer(1, 5 * mm),
        Paragraph("Who gets a say on rare diseases?", st["subtitle"]),
        Spacer(1, 3 * mm),
        Paragraph("An attack study of rare-class-aware federated aggregation on a real "
                  "hospital split.", st["subtitle"]),
        Spacer(1, 10 * mm),
        HRFlowable(width="38%", thickness=1.2, color=ACCENT, hAlign="LEFT"),
        Spacer(1, 10 * mm),
        Paragraph("A guide for the team - what we built, why, how to run it, and what we "
                  "found. Written in plain language. Where a result is negative, it says so.",
                  st["body"]),
        Spacer(1, 48 * mm),
        Paragraph("github.com/ananyac9820/fedrare<br/>fedrare.vercel.app<br/><br/>"
                  "Generated from docs/PROJECT_GUIDE.md", st["meta"]),
        PageBreak(),
    ]


def main() -> int:
    register_fonts()
    st = styles()

    doc = GuideDoc(
        str(OUTPUT), pagesize=A4,
        leftMargin=22 * mm, rightMargin=22 * mm, topMargin=20 * mm, bottomMargin=22 * mm,
        title="EARN - the whole project, explained",
        author="EARN project", subject="Project guide for the team",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame],
                                       onPage=make_decorator(st))])

    toc = TableOfContents()
    toc.levelStyles = [st["toc1"], st["toc2"]]

    story = cover(st)
    story += [
        Paragraph("Contents", st["h1"]),
        HRFlowable(width="100%", thickness=1.1, color=INK, spaceBefore=1, spaceAfter=15),
        toc,
        PageBreak(),
    ]
    story += parse(SOURCE.read_text(encoding="utf-8"), st)

    doc.multiBuild(story)
    kb = OUTPUT.stat().st_size // 1024
    print(f"wrote {OUTPUT.relative_to(ROOT)}  ({kb} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
