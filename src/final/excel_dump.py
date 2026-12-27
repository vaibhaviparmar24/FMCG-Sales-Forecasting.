"""Reads the final Excel workbooks with openpyxl (run with a Python that has openpyxl, e.g. `python3`) and dumps
sheet counts and the sheets needed by verify.py to integration_final/_excel_check/."""
import json
from pathlib import Path

import pandas as pd

I = Path(__file__).resolve().parents[2] / "integration_final"
O = I / "_excel_check"
O.mkdir(exist_ok=True)
info = {}
for f in ("Final_Model_Results.xlsx", "Individual_Model_Results.xlsx", "Confusion_Matrix_Results.xlsx"):
    x = pd.read_excel(I / f, sheet_name=None)
    info[f] = len(x)
    if f == "Final_Model_Results.xlsx":
        for s in ("6 Phase 21", "8 Phase 23", "9 Store x Category Results"):
            x[s].to_csv(O / (s.replace(" ", "_") + ".csv"), index=False)
json.dump(info, open(O / "sheet_counts.json", "w"))
print(info)
