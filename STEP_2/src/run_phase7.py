"""Phase 7 - Store-wise zero-sales monitoring (descriptive; no model is trained).

Run from the project root (inside the virtual environment):
    python -m src.run_phase7
Steps:
  1. src.analysis.store_monitoring           -> metrics, alerts, permutation calibration (outputs/store_analysis/)
  2. src.analysis.validate_store_monitoring  -> 10 independent checks + 5 charts
  3. src.analysis.phase7_outputs             -> summary CSVs, figures/, validation report, findings text
                                                (packaging only: reads step 1-2 outputs, recomputes nothing)
Stops with an error if any check fails.
"""
import sys
import time

from src.analysis import phase7_outputs, store_monitoring, validate_store_monitoring


def main() -> None:
    t0 = time.time()
    print("=== Step 1/3: store-week metrics, alerts and permutation calibration ===")
    store_monitoring.run()
    print("\n=== Step 2/3: independent validation and charts ===")
    v = validate_store_monitoring.run()
    if (v.status == "FAIL").any():
        sys.exit("Phase 7 validation failed - see outputs/store_analysis/validation_checks.csv")
    print("\n=== Step 3/3: output completion (summaries, figures, validation report, findings) ===")
    oc = phase7_outputs.build()["checks"]
    if (oc.status == "FAIL").any():
        sys.exit("Phase 7 output completion failed - see outputs/store_analysis/phase7_output_completion_checks.csv")
    print(f"\nPhase 7 finished in {time.time() - t0:.0f} s. No model was trained.")


if __name__ == "__main__":
    main()
