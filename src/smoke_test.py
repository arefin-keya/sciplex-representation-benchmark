"""Fast package, data, split, feature alignment and probe checks."""
import argparse
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from audit_metadata import audit_metadata
from benchmark import fit_ae, preprocess
from benchmark_revised import DRUGS, evaluate_exposure_detection, split_wells
from download_data import acquire


def smoke_test(check_data):
    # Exercise the same scientific stack as the real runner.
    import scvi  # noqa: F401

    rng = np.random.default_rng(42)
    rows = [
        (drug, dose, f"{drug}_{dose}_{rep}")
        for drug in DRUGS for dose in (0.0, 1.0)
        for rep in range(4) for _ in range(10)
    ]
    obs = pd.DataFrame(rows, columns=["drug_raw", "dose", "group"])
    obs.index = [f"cell_{i}" for i in range(len(obs))]
    obs["drug"] = obs.drug_raw.where(obs.dose.gt(0), "zero_dose")
    raw = rng.poisson(10, (len(obs), 65))
    raw[obs.dose.gt(0), :4] += 15
    counts = ad.AnnData(sparse.csr_matrix(raw), obs=obs)
    folds = list(split_wells(obs))
    np.testing.assert_array_equal(folds[0][1], folds[1][2])
    np.testing.assert_array_equal(folds[0][2], folds[1][1])
    for fold, train, test in folds:
        assert set(obs.iloc[train].group).isdisjoint(obs.iloc[test].group)
        x_train, x_test, train_counts, test_counts, genes = preprocess(counts, train, test, 30)
        np.testing.assert_array_equal(train_counts.obs_names, obs.index[train])
        np.testing.assert_array_equal(test_counts.obs_names, obs.index[test])
        np.testing.assert_array_equal(train_counts.var_names, genes)
        np.testing.assert_array_equal(test_counts.var_names, genes)
        # Alter test expression and confirm selected genes are fixed by training cells.
        changed = counts.copy()
        modified = raw.copy()
        modified[test, 50:] += 100
        changed.X = sparse.csr_matrix(modified)
        np.testing.assert_array_equal(preprocess(changed, train, test, 30)[-1], genes)
        z_train, z_test, _, _ = fit_ae(x_train, x_test, 20, 1, 42)
        assert z_train.shape == (len(train), 20) and z_test.shape == (len(test), 20)
        result = pd.DataFrame(evaluate_exposure_detection(
            (x_train, x_test), obs.iloc[train], obs.iloc[test], "Genes", fold))
        assert result.query("strategy == 'matched'").control_wells.eq(2).all()
        assert result.query("strategy == 'pooled'").control_wells.eq(8).all()
        assert result.auc.between(0.5, 1).all()

    if check_data:
        acquire(check_data, check_only=True)
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            matrix = ad.read_h5ad(check_data / "sciplex2.h5ad", backed="r")
            assert matrix.shape == (24262, 58347)
            metadata_path = store / "metadata.csv.gz"
            matrix.obs.to_csv(metadata_path)
            matrix.file.close()
            wells = audit_metadata(metadata_path, check_data, store)
            assert wells.dose_value.eq(0).sum() == 24
    print("PASS: required imports, complementary wells, training-only HVGs, feature order, AE dimensions, control selection and exposure metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also verify the downloaded H5AD and GEO files")
    smoke_test(parser.parse_args().data)
