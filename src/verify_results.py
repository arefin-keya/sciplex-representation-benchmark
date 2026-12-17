"""Compare freshly generated run outputs with the published numerical reference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SUMMARY_FILES = (
    "revised_coverage.csv", "02_03_geometry.csv", "04_exposure.csv", "04_low_dose.csv",
    "05_drug.csv", "06_dose.csv", "07_joint.csv", "07_errors.csv", "integrated_summary.csv",
)


def verify(candidate, reference, atol=1e-6, check_embeddings=False):
    exact = [f"{name}_{fold}{suffix}" for fold in (0, 1)
             for name, suffix in (("split", ".csv.gz"), ("hvg", ".csv"))]
    for name in exact:
        pd.testing.assert_frame_equal(pd.read_csv(candidate / name), pd.read_csv(reference / name))
    for name in SUMMARY_FILES:
        pd.testing.assert_frame_equal(pd.read_csv(candidate / name), pd.read_csv(reference / name),
                                      check_exact=False, atol=atol, rtol=0)
    if check_embeddings:
        for fold in (0, 1):
            for method in ("PCA", "AE", "scVI"):
                name = f"embedding_{method}_{fold}.npz"
                with np.load(candidate / name) as actual, np.load(reference / name) as expected:
                    for key in ("train_cells", "test_cells"):
                        np.testing.assert_array_equal(actual[key], expected[key])
                    for key in ("train", "test"):
                        np.testing.assert_allclose(actual[key], expected[key], atol=atol, rtol=0)
    print("Verified exact split and gene order plus numerical parity of all primary score tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", default=Path("results"), type=Path)
    parser.add_argument("--atol", default=1e-6, type=float)
    parser.add_argument("--check-embeddings", action="store_true")
    args = parser.parse_args()
    verify(args.candidate, args.reference, args.atol, args.check_embeddings)
