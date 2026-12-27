"""Phase 6 - run feature engineering, feature validation and the three-origin leakage test.

Run from the project root (inside the virtual environment):
    python -m src.run_phase6
Steps:
  1. src.features.build_features    -> data/features/*.parquet + feature_dictionary.csv
  2. src.features.validate_features -> 7 independent checks, missingness, availability chart, direct sample
  3. src.features.leakage_test      -> 30 checks (3 origins x truncation/poisoning) + 3 negative controls
Stops with an error if any check fails. No model is trained.
"""
import sys
import time

from src.features import build_features, leakage_test, validate_features


def main() -> None:
    t0 = time.time()
    print("=== Step 1/3: build feature tables ===")
    build_features.build_all()
    print("\n=== Step 2/3: validate features ===")
    v = validate_features.run()
    print("\n=== Step 3/3: three-origin leakage test ===")
    lt, _ = leakage_test.run()
    failed = (v.status == "FAIL").any() or (lt.status == "FAIL").any() or (lt.status == "NOT DETECTED (test too weak)").any()
    if failed:
        sys.exit("Phase 6 checks failed - see outputs/features/")
    print(f"\nPhase 6 finished in {time.time() - t0:.0f} s. No model was trained.")


if __name__ == "__main__":
    main()
