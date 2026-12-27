"""Phase 5 - run the whole data-cleaning and preprocessing pipeline in order.

Run from the project root (inside the virtual environment):
    python -m src.run_phase5

Steps:
  1. src.data.load_validate   -> validates the 14 raw CSVs (66 checks)
  2. src.data.build_panels    -> cleaned tables (data/interim) + weekly panels (data/processed)
  3. src.data.validate_panels -> 16 panel checks, class counts, sensitivity, coverage (outputs/preprocessing)
The script stops with an error if any check fails. No model is trained.
"""
import sys
import time

from src.data.build_panels import build_panels
from src.data.load_validate import validate_all
from src.data import validate_panels
from src.utils.config import load_config


def main() -> None:
    cfg = load_config()
    t0 = time.time()
    print("=== Step 1/3: validate raw files ===")
    _, checks, _ = validate_all(cfg, verbose=False)
    print(f"raw checks: {(checks.status == 'PASS').sum()} passed, {(checks.status == 'FAIL').sum()} failed")
    if (checks.status == "FAIL").any():
        sys.exit("Raw validation failed - see outputs/preprocessing/raw_validation_checks.csv")
    print("\n=== Step 2/3: build cleaned tables and weekly panels ===")
    build_panels(cfg)
    print("\n=== Step 3/3: validate panels, counts, sensitivity, coverage ===")
    pc = validate_panels.main()
    if (pc.status == "FAIL").any():
        sys.exit("Panel validation failed - see outputs/preprocessing/panel_validation_checks.csv")
    print(f"\nPhase 5 pipeline finished in {time.time() - t0:.0f} s. No model was trained.")


if __name__ == "__main__":
    main()
