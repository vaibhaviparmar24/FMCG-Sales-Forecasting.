"""Phase 8 - Product-wise zero-sales analysis and root-cause investigation (descriptive; no model is trained).

Run from the project root (inside the virtual environment):
    python -m src.run_phase8
Steps:
  0. Verify the approved Phase 5-7 / methodology / raw checksums and that D16-D22 are in reports/deviations_log.md
  1. src.analysis.product_patterns         -> pair profile, exact zero-run test, Hamed-Rao MK (pairs + products), flags
  2. src.analysis.product_calibration      -> permutation calibration of the pair flags (1,000 pairs x 20, seed 42)
  3. src.analysis.root_cause               -> home-store mapping, evidence checks, root-cause table (frozen 7.3)
  4. src.analysis.validate_product_analysis -> independent checks P1-P16
  5. src.analysis.phase8_outputs           -> summaries, figures, findings text, output-completion checks
  6. Verify the approved checksums again
Stops with an error if any check fails. Writes only to outputs/product_analysis/.
"""
import sys
import time

from src.analysis import phase8_outputs, product_calibration, product_patterns, root_cause, validate_product_analysis as vpa
from src.utils.config import load_config


def main() -> None:
    t0 = time.time()
    cfg = load_config()
    print("=== Step 0/6: approved checksums and deviation entries ===")
    ok, det = vpa.checksums_ok()
    print(det)
    if not ok:
        sys.exit("Approved checksums do not verify - Phase 8 not run.")
    if not vpa.deviations_logged():
        sys.exit("D16-D22 are not in reports/deviations_log.md - Phase 8 not run.")
    print("\n=== Step 1/6: pair profile, zero-run test, trend tests, heuristic flags ===")
    P = product_patterns.run(cfg)
    print("\n=== Step 2/6: permutation calibration of the pair flags ===")
    cal = product_calibration.run(cfg, d=P["dense"])["calibration"]
    print("\n=== Step 3/6: evidence checks and root-cause table ===")
    root_cause.run(cfg, P=P, cal=cal)
    print("\n=== Step 4/6: independent validation P1-P16 ===")
    v = vpa.run(cfg, t_start=t0, verbose=True)
    if (v.status == "FAIL").any():
        sys.exit("Phase 8 validation failed - see outputs/product_analysis/validation_checks.csv")
    print("\n=== Step 5/6: summaries, figures, findings text, output completion ===")
    oc = phase8_outputs.build(cfg, verbose=False)["checks"]
    print("Output completion:", oc.status.value_counts().to_dict())
    if (oc.status == "FAIL").any():
        sys.exit("Phase 8 output completion failed - see outputs/product_analysis/phase8_output_completion_checks.csv")
    print("\n=== Step 6/6: approved checksums after the run ===")
    ok, det = vpa.checksums_ok()
    print(det)
    if not ok:
        sys.exit("Approved checksums changed during Phase 8.")
    print(f"\nPhase 8 finished in {time.time() - t0:.0f} s. No model was trained.")


if __name__ == "__main__":
    main()
