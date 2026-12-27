"""Creates FMCG_Sales_Forecasting_Final_Project.zip (outside the project folder). Run: python -m src.final.make_zip <out.zip>"""
import os
import sys
import zipfile
from pathlib import Path

from src.models import common as cm

R = cm.ROOT
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", "_pdfsrc", "_excel_check"}
SKIP_FILES = {R / "deliverables/FMCG_Sales_Forecasting_Complete_Project.zip"}


def main(out):
    out = Path(out)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as z:
        for d, dirs, files in os.walk(R):
            dp = Path(d)
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not (dp == R / "models" and x == "smoke"))
            for f in sorted(files):
                p = dp / f
                if p in SKIP_FILES or f == "ckpt.pt" or f.endswith(".pyc"):
                    continue
                z.write(p, "FMCG_Sales_Forecasting/" + str(p.relative_to(R)))
                n += 1
    print(out, n, out.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
