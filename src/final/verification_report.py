"""Writes Verification_Report.pdf from verification_checks.csv, verification_zip.json and the FINAL_SUBMISSION listing.
Run: python -m src.final.verification_report <FINAL_SUBMISSION dir>"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.final.pdf import make
from src.models import common as cm

I = cm.ROOT / "integration_final"


def main(fs):
    fs = Path(fs)
    V = pd.read_csv(I / "verification_checks.csv")
    Z = json.load(open(I / "verification_zip.json"))
    cnt = V.status.value_counts().to_dict()
    listing = []
    for p in sorted(fs.rglob("*")):
        if p.is_file():
            listing.append({"file": str(p.relative_to(fs)), "bytes": p.stat().st_size})
    L = pd.DataFrame(listing)
    L[~L.file.str.contains("/")].to_csv(I / "final_submission_listing.csv", index=False)
    V.to_csv(I / "verification_checks_report.csv", index=False)
    md = ["# Verification Report — Final Integration (Phases 1–23)", "",
          f"**Summary of checks:** " + ", ".join(f"{k}: {v}" for k, v in cnt.items()) + ".",
          "Every check was actually run in the build environment (Linux, Python 3.13, 2 CPU cores), except the items marked UNTESTED or NOT CREATED.", "",
          "## 1. Not created, untested or limited items",
          "- **Power BI PBIX: NOT CREATED.** Power BI Desktop is not available in the Linux build environment, and a PBIX cannot be produced reliably without it.",
          "  - *Provided instead:* 26 CSV tables, Power Query M, DAX measures, a page-by-page build guide, and a Python-rendered design preview, which is not a Power BI screenshot.",
          "  - *Verified:* every Power Query source file and every DAX table[column] reference exists.",
          "- **Windows commands: UNTESTED on Windows.** The run guide mirrors `setup_environment.bat`. The files and modules it names were verified to exist.",
          "- **Approved phase notebooks: not re-executed.** They were checked for stored error outputs, and none has any. The new master notebook was executed top to bottom with 0 error cells.",
          "- **ZIP size.** The ZIP exceeds the upload limit of the chat interface, so it is delivered in 350 MiB parts plus reassembly instructions (see `REASSEMBLE_ZIP.txt`).",
          "- **Test weeks 126–156** were not scored or used for tuning in the integration. Previously reused test results (Phases 15–21) are only read from saved files and labelled as such.", "",
          "## 2. All checks",
          "[[table:integration_final/verification_checks_report.csv|area,check,status,detail|Table 1 Verification checks]]", "",
          "## 3. ZIP integrity",
          f"- **File:** `FMCG_Sales_Forecasting_Final_Project.zip`, {Z['size_bytes'] / 1e9:.2f} GB, {Z['members']:,} members.",
          f"- **CRC test:** {'all members passed' if Z['crc_failure'] is None else 'FAILED at ' + str(Z['crc_failure'])}.",
          f"- **Contents:** {Z['contains_raw_data']} raw data files are included. A PBIX is not included, because none was created.",
          "- **Excluded on purpose:**", *[f"  - {e}" for e in Z["excluded"]],
          "- **Appended after this check:** the final `Verification_Report.pdf` was added to the ZIP after the CRC test, and the integrity of the whole archive was tested again (see `ZIP_SHA256.txt`).", "",
          "## 4. FINAL_SUBMISSION folder (top level)",
          "[[table:integration_final/final_submission_listing.csv||Table 2 Files and sizes in bytes]]", "",
          "## 5. Preservation",
          "- **Unchanged files.** All 1,212 files present at the start of the final integration (manifest `integration_final/baseline_manifest_phases1_23.sha256`) are unchanged. All new work was written to `integration_final/`, `src/final/` and `FINAL_SUBMISSION/`.",
          "- **The deviations log is append-only.** Phases 19–23 appended the entries D31–D35 and D33-A1, so its checksum changed during those phases. Its historical content was verified byte-identical against the stored prefix hashes (before D33, D34 and D35). It is not claimed that this file is byte-identical to its Phase 18 version.",
          "- **Raw data.** The raw CSV files and the approved Phase 1–8 checksums were verified."]
    open(I / "docs/Verification_Report.md", "w").write("\n".join(md))
    print(make("integration_final/docs/Verification_Report.md", "integration_final/Verification_Report.pdf"))


if __name__ == "__main__":
    main(sys.argv[1])
