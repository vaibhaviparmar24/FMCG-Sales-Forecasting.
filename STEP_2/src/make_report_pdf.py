"""Phase 17 - thesis-ready report and viva guide (PDF, reportlab). All numbers are read from executed outputs.
Run: python -m src.make_report_pdf  -> deliverables/FMCG_Sales_Forecasting_Thesis_and_Viva_Guide.pdf
Text source: reports/thesis_text.md (headings '#', '##', '###', bullets '- ', tables '[[table:path|cols|title]]',
figures '[[fig:path|caption]]', page break '[[pagebreak]]', values '{{key}}' filled from compute_values()).
"""
from __future__ import annotations

import json
import re

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm as CM
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from src.utils.config import ROOT

from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FD = ROOT / "docs" / "fonts"                                   # DejaVu (free licence): full Unicode coverage
for n, f in (("Serif", "DejaVuSerif"), ("Serif-Bold", "DejaVuSerif-Bold"), ("Serif-Italic", "DejaVuSerif-Italic"),
             ("Serif-BoldItalic", "DejaVuSerif-BoldItalic"), ("Sans", "DejaVuSans"), ("Sans-Bold", "DejaVuSans-Bold"),
             ("Mono", "DejaVuSansMono")):
    pdfmetrics.registerFont(TTFont(n, str(FD / f"{f}.ttf")))
addMapping("Serif", 0, 0, "Serif"); addMapping("Serif", 1, 0, "Serif-Bold")
addMapping("Serif", 0, 1, "Serif-Italic"); addMapping("Serif", 1, 1, "Serif-BoldItalic")
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-Bold"); addMapping("Sans", 0, 1, "Sans"); addMapping("Sans", 1, 1, "Sans-Bold")
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Serif", fontSize=9.8, leading=14, alignment=TA_JUSTIFY,
                      spaceAfter=5)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=2)
H = {1: ParagraphStyle("h1", parent=ss["Heading1"], fontName="Serif-Bold", fontSize=15, spaceBefore=6, spaceAfter=8),
     2: ParagraphStyle("h2", parent=ss["Heading2"], fontName="Serif-Bold", fontSize=12.5, spaceBefore=8, spaceAfter=5),
     3: ParagraphStyle("h3", parent=ss["Heading3"], fontName="Serif-BoldItalic", fontSize=10.5, spaceBefore=6, spaceAfter=3)}
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.5, leading=10, textColor=colors.HexColor("#444444"), alignment=1)
CELL = ParagraphStyle("cell", parent=BODY, fontName="Sans", fontSize=6.8, leading=8.6, alignment=0, spaceAfter=0)


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            self.notify("TOCEntry", (0 if f.style.name == "h1" else 1, f.getPlainText(), self.page))


def esc(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<font face='Mono'>\1</font>", t)
    return t


def table_flow(path, cols, title, fmt=4):
    df = pd.read_csv(ROOT / path) if str(path).endswith(".csv") else pd.read_parquet(ROOT / path)
    if cols:
        q = None
        if "?" in cols:
            cols, q = cols.split("?")
        if q:
            df = df.query(q)
        cols = [c.strip() for c in cols.split(",")]
        df = df[[c for c in cols if c in df.columns]]
    df = df.round(fmt)
    data = [[Paragraph(f"<b>{esc(str(c))}</b>", CELL) for c in df.columns]] + \
           [[Paragraph(esc(str(v)), CELL) for v in r] for r in df.astype(str).values.tolist()]
    w = (A4[0] - 3.6 * CM) / max(1, len(df.columns))
    t = Table(data, colWidths=[w] * len(df.columns), repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b0b0")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [Paragraph(f"<b>{esc(title)}</b>", CAP), t, Spacer(1, 6)]


def fig_flow(path, caption, width=16):
    from PIL import Image as PI
    p = ROOT / path
    if not p.exists():
        return [Paragraph(f"[figure not available: {esc(path)}]", CAP)]
    w, h = PI.open(p).size
    W = width * CM
    return [KeepTogether([Image(str(p), W, W * h / w), Paragraph(esc(caption), CAP)]), Spacer(1, 6)]


def build(values: dict, src="reports/thesis_text.md", out="deliverables/FMCG_Sales_Forecasting_Thesis_and_Viva_Guide.pdf"):
    text = (ROOT / src).read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    miss = re.findall(r"\{\{(\w+)\}\}", text)
    assert not miss, f"unfilled values: {miss}"
    story = []
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t1", fontName="Serif-Bold", fontSize=10, leftIndent=10, leading=13),
                       ParagraphStyle("t2", fontName="Serif", fontSize=9, leftIndent=24, leading=11)]
    para = []

    def flush():
        if para:
            story.append(Paragraph(esc(" ".join(para)), BODY)); para.clear()

    pipe = []

    def flush_pipe():
        if pipe:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in pipe if not set(r.replace("|", "").strip()) <= set("-: ")]
            data = [[Paragraph(("<b>%s</b>" if i == 0 else "%s") % esc(c), CELL) for c in r] for i, r in enumerate(rows)]
            w = (A4[0] - 3.6 * CM) / max(1, len(rows[0]))
            t = Table(data, colWidths=[w] * len(rows[0]), repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                                   ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b0b0")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.extend([t, Spacer(1, 6)]); pipe.clear()

    for line in text.splitlines():
        s = line.rstrip()
        if s.startswith("|"):
            flush(); pipe.append(s); continue
        flush_pipe()
        if s == "[[toc]]":
            flush(); story += [Paragraph("Contents", H[1]), toc, PageBreak()]
        elif s == "[[pagebreak]]":
            flush(); story.append(PageBreak())
        elif s.startswith("[[table:"):
            flush(); a = s[8:-2].split("|"); story += table_flow(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 4)
        elif s.startswith("[[fig:"):
            flush(); a = s[6:-2].split("|"); story += fig_flow(a[0], a[1])
        elif s.startswith("#"):
            flush(); n = len(s) - len(s.lstrip("#")); story.append(Paragraph(esc(s[n:].strip()), H[min(n, 3)]))
        elif s.startswith("- "):
            flush(); story.append(Paragraph(esc(s[2:]), BUL, bulletText="•"))
        elif not s.strip():
            flush()
        else:
            para.append(s.strip())
    flush(); flush_pipe()
    doc = Doc(str(ROOT / out), pagesize=A4, leftMargin=1.8 * CM, rightMargin=1.8 * CM, topMargin=1.8 * CM, bottomMargin=1.8 * CM,
              title="FMCG Sales Forecasting - Thesis and Viva Guide", author="M.Tech project")

    def footer(c, d):
        c.saveState(); c.setFont("Serif", 7.5)
        c.drawRightString(A4[0] - 1.8 * CM, 1.0 * CM, f"Page {d.page}")
        c.drawString(1.8 * CM, 1.0 * CM, "FMCG Sales Forecasting - Hybrid Decomposition, Deep Learning and ML")
        c.restoreState()
    doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
    return ROOT / out


def compute_values() -> dict:
    v = {}
    S = pd.read_csv(ROOT / "outputs/metrics/e1_summary.csv")
    B = S[S.view == "B"].set_index("model")
    for m in B.index:
        v[f"wape_{m}"] = f"{B.loc[m, 'WAPE_mean']:.4f}"
        v[f"wapesd_{m}"] = "-" if pd.isna(B.loc[m, "WAPE_sd"]) else f"{B.loc[m, 'WAPE_sd']:.4f}"
        v[f"bias_{m}"] = f"{B.loc[m, 'Bias_mean']:+.4f}"
    R = pd.read_csv(ROOT / "outputs/statistics/inference_e1.csv")
    v["proposed"] = R.proposed.iloc[0]
    for _, r in R.drop_duplicates("B").iterrows():
        v[f"grade_{r.B}"] = r.grade_final_all_seeds
    ctx = json.load(open(ROOT / "outputs/metrics/context.json"))
    for k, x in ctx["item_coverage_means"].items():
        v[f"cov_{k}"] = f"{x:.3f}"
    return v


if __name__ == "__main__":
    print(build(compute_values()))
