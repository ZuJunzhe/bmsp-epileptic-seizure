"""Run the full pipeline: EDA -> feature extraction -> training & evaluation."""
from __future__ import annotations

import time

from config import FEATURE_CSV, ensure_dirs
from eda import run_eda
from features import extract_feature_table, load_raw
import train


def main():
    ensure_dirs()
    t0 = time.time()
    print("=== Step 1/3: EDA ===")
    run_eda()

    print("\n=== Step 2/3: Feature extraction ===")
    X, y, groups, _ = load_raw()
    feat_df = extract_feature_table(X, y)
    feat_df.to_csv(FEATURE_CSV, index=False)
    print(f"Feature table: {feat_df.shape} (labels + {feat_df.shape[1] - 1} features) saved to {FEATURE_CSV}")

    print("\n=== Step 3/3: Model training & evaluation ===")
    train.main()
    print(f"\nPipeline finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()