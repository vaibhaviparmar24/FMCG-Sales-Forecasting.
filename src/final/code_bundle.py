"""Bundles every project source file into ONE readable document (TXT + PDF) for submission.
The bundle is for reading/printing; to RUN the project use the original files (see HOW_TO_RUN_THE_PROJECT.pdf)."""
import datetime as dt
import hashlib

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm as CM
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer

from src.models import common as cm

R = cm.ROOT
ORDER = [("Environment and configuration", ["requirements.txt", "setup_environment.bat", "setup_environment.sh", "configs"]),
         ("Phases 2-8: audit, preprocessing, features, zero-sales analyses", ["src/utils", "src/audit_", "src/data", "src/features", "src/analysis",
          "src/run_phase5.py", "src/run_phase6.py", "src/run_phase7.py", "src/run_phase8.py", "src/setup_project_structure.py", "src/verify_environment.py"]),
         ("Phases 9-14: models M1-M7", ["src/benchmark_costs.py", "src/models/common.py", "src/models/lssg.py", "src/models/seasonality.py", "src/models/tasks.py",
          "src/models/deep.py", "src/models/runner.py", "src/models/m1_", "src/models/m2_", "src/models/plain_deep.py", "src/models/decomp_deep.py", "src/models/m7_"]),
         ("Phase 15: evaluation and inference", ["src/evaluation", "src/run_phase15_evaluation.py"]),
         ("Phases 16-18: dashboard, reports, notebooks, packaging", ["dashboard", "src/make_", "src/package_project.py"]),
         ("Phases 19-23: optimisation experiments", ["src/models/p19_", "src/p19_", "src/models/p21_", "src/p21_", "src/p22", "src/p23"]),
         ("Final integration", ["src/final"]),
         ("Training queues actually executed", ["scripts"]),
         ("Unit tests", ["tests"])]


def files():
    allf = sorted(p for d in ("src", "dashboard", "tests", "scripts", "configs") for p in (R / d).rglob("*")
                  if p.is_file() and p.suffix in (".py", ".sh", ".yaml") and "__pycache__" not in p.parts)
    allf = [p.relative_to(R).as_posix() for p in allf] + ["requirements.txt", "setup_environment.bat", "setup_environment.sh"]
    used, out = set(), []
    for title, pats in ORDER:
        sec = [f for pat in pats for f in allf if (f == pat or f.startswith(pat)) and f not in used]
        sec = list(dict.fromkeys(sec))
        used.update(sec)
        out.append((title, sec))
    rest = [f for f in allf if f not in used]
    if rest:
        out.append(("Other", rest))
    return out


def main():
    secs = files()
    n = sum(len(s) for _, s in secs)
    head = [f"FMCG SALES FORECASTING - COMPLETE PROJECT SOURCE CODE (Phases 1-23)",
            f"M.Tech AI & Data Science - Manthan Kewlani. Generated {dt.date.today()} from the project folder; {n} files.",
            "This single file is for reading, printing and submission. To RUN the project, use the original files in the",
            "project folder (imports between modules need the folder structure) - see HOW_TO_RUN_THE_PROJECT.pdf.", "",
            "CONTENTS"]
    k = 0
    for t, s in secs:
        head.append(f"  {t}")
        for f in s:
            k += 1
            head.append(f"    {k:3d}. {f}")
    body, k = [], 0
    for t, s in secs:
        body.append("\n" + "#" * 100 + f"\n# SECTION: {t}\n" + "#" * 100)
        for f in s:
            k += 1
            txt = (R / f).read_text(encoding="utf-8", errors="replace")
            body.append("\n" + "=" * 100 + f"\n# FILE {k}: {f}   ({len(txt.splitlines())} lines, sha256 {hashlib.sha256(txt.encode()).hexdigest()[:12]})\n" + "=" * 100 + "\n" + txt)
    out = R / "integration_final/FMCG_Complete_Project_Source_Code.txt"
    out.write_text("\n".join(head) + "\n" + "\n".join(body), encoding="utf-8")
    # PDF
    F = R / "docs/fonts"
    pdfmetrics.registerFont(TTFont("S", str(F / "DejaVuSans.ttf"))); pdfmetrics.registerFont(TTFont("SB", str(F / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("M", str(F / "DejaVuSansMono.ttf")))
    H1 = ParagraphStyle("h1", fontName="SB", fontSize=14, leading=18, spaceAfter=6)
    H2 = ParagraphStyle("h2", fontName="SB", fontSize=9.5, leading=12, spaceBefore=6, spaceAfter=3, backColor="#e8eef7")
    B = ParagraphStyle("b", fontName="S", fontSize=8.5, leading=11)
    CODE = ParagraphStyle("c", fontName="M", fontSize=6.3, leading=7.6)
    st = [Paragraph("FMCG Sales Forecasting — Complete Project Source Code (Phases 1–23)", H1), Paragraph("\n".join(head[1:4]).replace("\n", "<br/>"), B),
          Spacer(1, 6), Preformatted("\n".join(head[5:]), CODE), PageBreak()]
    k = 0
    for t, s in secs:
        st.append(Paragraph(f"Section: {t}", H1))
        for f in s:
            k += 1
            txt = (R / f).read_text(encoding="utf-8", errors="replace").expandtabs(4)
            lines = []
            for ln in txt.splitlines():
                while len(ln) > 150:
                    lines.append(ln[:150]); ln = "    ↪ " + ln[150:]
                lines.append(ln)
            st.append(Paragraph(f"File {k}: {f} ({len(txt.splitlines())} lines)", H2))
            for i in range(0, len(lines), 90):
                st.append(Preformatted("\n".join(lines[i:i + 90]), CODE))
        st.append(PageBreak())

    def foot(c, d):
        c.setFont("S", 7); c.drawString(1.5 * CM, 1 * CM, "FMCG Sales Forecasting - complete source code"); c.drawRightString(A4[0] - 1.5 * CM, 1 * CM, f"Page {d.page}")
    pdf = R / "integration_final/FMCG_Complete_Project_Source_Code.pdf"
    SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=1.3 * CM, rightMargin=1.3 * CM, topMargin=1.3 * CM, bottomMargin=1.5 * CM,
                      title="FMCG Sales Forecasting - Complete Source Code").build(st, onFirstPage=foot, onLaterPages=foot)
    print(out, n, pdf)


if __name__ == "__main__":
    main()
