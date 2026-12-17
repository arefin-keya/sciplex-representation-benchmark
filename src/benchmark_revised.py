"""Run the seven-experiment sci-Plex 2 benchmark."""
import argparse
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score,
)

from audit_metadata import audit_metadata
from benchmark import classifier, download, fit_ae, fit_scvi, geometry, load, preprocess, weights
from revised_figures import plot_confusion_matrix, plot_results, visualize

METHODS = ("PCA", "AE", "scVI", "Genes")
DRUGS = ("BMS", "Dex", "Nutlin", "SAHA")
CONTROL = "zero_dose"
VEHICLES = {"Dex": "Ethanol", "BMS": "DMSO", "Nutlin": "DMSO", "SAHA": "DMSO"}


def split_wells(obs, seed=42):
    """Assign each source series and dose to complementary whole-well folds."""
    rng = np.random.default_rng(seed)
    assignment = {}
    wells = obs[["drug_raw", "dose", "group"]].drop_duplicates()
    assert wells.group.is_unique
    for _, condition in wells.groupby(["drug_raw", "dose"], observed=True, sort=True):
        groups = np.array(sorted(condition.group))
        if len(groups) >= 2:
            rng.shuffle(groups)
            assignment.update(zip(groups, np.arange(len(groups)) % 2))
    groups = obs.group.map(assignment).fillna(-1).to_numpy()
    for fold in (0, 1):
        train = np.flatnonzero(groups == 1 - fold)
        test = np.flatnonzero(groups == fold)
        assert set(obs.group.iloc[train]).isdisjoint(obs.group.iloc[test])
        assert obs.index.is_unique
        yield fold, train, test


def coverage_table(obs, source, folds):
    """Include source conditions that have no eligible wells after QC."""
    def counts(frame, suffix):
        return frame.groupby(["drug_raw", "dose"], observed=True).agg(
            **{f"wells_{suffix}": ("group", "nunique"), f"cells_{suffix}": ("group", "size")}
        )
    coverage = source.rename(columns={"perturbation": "drug_raw", "dose_value": "dose"})
    coverage = coverage.groupby(["drug_raw", "dose"]).agg(
        wells_source=("well", "nunique"), cells_source=("cells_before_qc", "sum")
    )
    columns = [coverage, counts(obs, "eligible")]
    for fold, train, test in folds:
        columns.extend([counts(obs.iloc[train], f"train_{fold}"),
                        counts(obs.iloc[test], f"test_{fold}")])
    result = pd.concat(columns, axis=1).fillna(0).astype(int).reset_index()
    result["exclusion"] = np.select(
        [result.wells_eligible.eq(0), result.wells_eligible.eq(1)],
        ["No wells after QC", "One eligible well"], default="",
    )
    result["vehicle"] = result.drug_raw.map(VEHICLES).where(result.dose.eq(0), "")
    return result


def evaluate_exposure_detection(features, train, test, method, fold):
    """Train one probe per drug and compare each held-out dose against controls."""
    rows = []
    for drug in DRUGS:
        for strategy in ("matched", "pooled"):
            train_control = train.dose.eq(0)
            test_control = test.dose.eq(0)
            if strategy == "matched":
                train_control &= train.drug_raw.eq(drug)
                test_control &= test.drug_raw.eq(drug)
            treated_train = train.drug_raw.eq(drug) & train.dose.gt(0)
            mask = (treated_train | train_control).to_numpy()
            probe = classifier(features[0][mask], treated_train.to_numpy()[mask],
                               train.group.to_numpy()[mask])
            scores = probe.predict_proba(features[1])[:, 1]
            treated_test = test.drug_raw.eq(drug) & test.dose.gt(0)
            for dose in sorted(test.loc[treated_test, "dose"].unique()):
                positive = treated_test & test.dose.eq(dose)
                subset = (positive | test_control).to_numpy()
                truth = positive.to_numpy()[subset]
                group = test.group.to_numpy()[subset]
                score = scores[subset]
                well_weight = weights(group)
                well_scores = pd.DataFrame({"well": group, "truth": truth, "score": score})
                wells = well_scores.groupby("well").agg(truth=("truth", "first"), score=("score", "mean"))
                rows.append(dict(method=method, fold=fold, drug=drug, dose=dose, strategy=strategy,
                                 auc=roc_auc_score(truth, score, sample_weight=well_weight),
                                 ap=average_precision_score(truth, score, sample_weight=well_weight),
                                 well_auc=roc_auc_score(wells.truth, wells.score),
                                 treated_wells=int(wells.truth.sum()),
                                 control_wells=int((~wells.truth).sum()), cells=len(truth)))
    return rows


def multiclass(features, train, test, train_labels, test_labels, labels, output, name):
    """Fit the fixed training-only probe and save weighted test confusion and support."""
    assert set(train_labels) == set(test_labels) == set(labels)
    probe = classifier(features[0], train_labels, train.group.to_numpy())
    predicted = probe.predict(features[1])
    test_weight = weights(test.group.to_numpy())
    matrix = confusion_matrix(test_labels, predicted, labels=labels,
                              sample_weight=test_weight, normalize="true")
    plot_confusion_matrix(matrix, labels, output, name)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_labels, predicted, labels=labels, sample_weight=test_weight, zero_division=0
    )
    support = pd.DataFrame({"label": test_labels, "well": test.group.to_numpy()}).groupby("label")
    detail = pd.DataFrame(dict(label=labels, precision=precision, recall=recall, f1=f1,
                               cells=support.size().reindex(labels).to_numpy(),
                               wells=support.well.nunique().reindex(labels).to_numpy()))
    detail.to_csv(output / f"{name}_classes.csv", index=False)
    metrics = dict(macro_f1=f1_score(test_labels, predicted, average="macro",
                                    sample_weight=test_weight),
                   balanced_accuracy=balanced_accuracy_score(test_labels, predicted,
                                                              sample_weight=test_weight),
                   accuracy=accuracy_score(test_labels, predicted, sample_weight=test_weight))
    return metrics, predicted, test_weight


def evaluate_drug_classification(features, train, test, output, name):
    metrics, _, _ = multiclass(features, train, test, train.drug.to_numpy(),
                                test.drug.to_numpy(), [*DRUGS, CONTROL], output, name)
    return metrics


def evaluate_within_drug_dose(features, train, test, output, name):
    rows = []
    for drug in DRUGS:
        a = train.drug_raw.eq(drug).to_numpy()
        b = test.drug_raw.eq(drug).to_numpy()
        truth = test.dose.to_numpy()[b]
        doses = sorted(set(truth))
        metrics, predicted, test_weight = multiclass(
            (features[0][a], features[1][b]), train.iloc[a], test.iloc[b],
            train.dose.to_numpy()[a].astype(str), truth.astype(str),
            [str(dose) for dose in doses], output, f"{name}_{drug}",
        )
        rank = {dose: index for index, dose in enumerate(doses)}
        predicted_dose = predicted.astype(float)
        error = np.array([abs(rank[t] - rank[p]) for t, p in zip(truth, predicted_dose)])
        errors = error > 0
        rows.append(dict(metrics, drug=drug, categories=len(doses),
                         chance_balanced_accuracy=1 / len(doses),
                         rank_mae=np.average(error, weights=test_weight),
                         adjacent_error_share=np.average(error[errors] == 1,
                             weights=test_weight[errors]) if errors.any() else np.nan,
                         dose_spearman=spearmanr(truth, predicted_dose).statistic))
    return rows


def evaluate_joint_drug_dose(features, train, test, output, name):
    def joint(frame):
        return np.array([CONTROL if dose == 0 else f"{drug}_{dose:g}"
                         for drug, dose in zip(frame.drug_raw, frame.dose)])
    truth = joint(test)
    positive = sorted(set(truth) - {CONTROL}, key=lambda x: (x.split("_")[0], float(x.split("_")[1])))
    metrics, predicted, test_weight = multiclass(
        features, train, test, joint(train), truth, [CONTROL, *positive], output, name
    )
    collapsed = np.array([value.split("_")[0] if value != CONTROL else CONTROL for value in predicted])
    actual_drug = test.drug.to_numpy()
    active = actual_drug != CONTROL
    active_prediction = collapsed != CONTROL
    correct_drug = collapsed == actual_drug
    correct_joint = predicted == truth
    eligible = active & correct_drug
    labels = [*DRUGS, CONTROL]
    plot_confusion_matrix(confusion_matrix(actual_drug, collapsed, labels=labels,
                                           sample_weight=test_weight, normalize="true"),
                          labels, output, f"{name}_collapsed")
    decomposition = {
        "Correct active drug and dose": active & correct_joint,
        "Correct active drug, wrong dose": eligible & ~correct_joint,
        "Wrong active drug": active & active_prediction & ~correct_drug,
        "Treated predicted as control": active & ~active_prediction,
        "Control predicted as treated": ~active & active_prediction,
        "Correct control": ~active & ~active_prediction,
    }
    metrics["collapsed_drug_f1"] = f1_score(actual_drug, collapsed, average="macro",
                                            sample_weight=test_weight)
    metrics["conditional_dose_accuracy"] = np.average(correct_joint[eligible],
                                                       weights=test_weight[eligible]) if eligible.any() else np.nan
    metrics["conditional_cells"] = int(eligible.sum())
    metrics["conditional_wells"] = int(test.group.iloc[eligible].nunique())
    metrics["conditional_weight"] = float(test_weight[eligible].sum())
    return metrics, {category: float(np.average(mask, weights=test_weight))
                     for category, mask in decomposition.items()}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_representations(x_train, x_test, counts_train, counts_test, settings, output, fold):
    """Fit one representation per fold and return aligned frozen features."""
    features = {}
    for method in settings["methods"]:
        print(f"Fold {fold}: {method}", flush=True)
        if method == "PCA":
            model = PCA(n_components=20, random_state=42).fit(x_train)
            features[method] = model.transform(x_train), model.transform(x_test)
        elif method == "AE":
            train, test, losses, _ = fit_ae(x_train, x_test, 20, settings["epochs"], 42)
            features[method] = train, test
            pd.Series(losses, name="training_mse").to_csv(output / f"ae_loss_{fold}.csv")
        elif method == "scVI":
            train, test, model = fit_scvi(counts_train, counts_test, 20, settings["epochs"], 42, "cpu")
            features[method] = train, test
            model.history["elbo_train"].to_csv(output / f"scvi_elbo_{fold}.csv")
        else:
            features[method] = x_train, x_test
    return features


def summarize_benchmark_results(output, rows):
    tables = {key: pd.DataFrame(value) for key, value in rows.items()}
    exposure = tables["04_exposure"]
    ranks = exposure.groupby(["method", "fold", "drug", "strategy"]).dose.rank()
    low = exposure.loc[ranks.le(2)].groupby(["method", "fold", "drug", "strategy"],
                                             as_index=False).auc.mean()
    tables["04_low_dose"] = low
    summary = pd.concat([
        tables["02_03_geometry"].groupby("method")[["knn_10", "knn_20", "knn_50", "distance_spearman"]].mean(),
        low.loc[low.strategy.eq("matched")].groupby("method").auc.mean().rename("matched_low_dose_auc"),
        tables["05_drug"].groupby("method").macro_f1.mean().rename("drug_macro_f1"),
        tables["06_dose"].groupby("method")[["macro_f1", "rank_mae"]].mean().rename(
            columns={"macro_f1": "within_drug_dose_f1", "rank_mae": "within_drug_rank_mae"}),
        tables["07_joint"].groupby("method")[["macro_f1", "collapsed_drug_f1"]].mean().rename(
            columns={"macro_f1": "joint_macro_f1"}),
    ], axis=1).T.reindex(columns=METHODS)
    summary.to_csv(output / "integrated_summary.csv")
    for key, table in tables.items():
        table.to_csv(output / f"{key}.csv", index=False)
    plot_results(output, tables)


def run(output, data, pilot=False, cached=False):
    """Build and validate fold artifacts, then evaluate all seven experiments."""
    output, data = Path(output), Path(data)
    output.mkdir(exist_ok=True, parents=True)
    path = download(data)
    settings = dict(version="series-dose-v1", data_sha256=digest(path), seed=42, dimensions=20,
                    hvg=2000, min_counts=500, min_genes=200, min_cells=20,
                    probe_c=1, epochs=2 if pilot else 30, folds=[0] if pilot else [0, 1],
                    methods=["PCA", "AE", "Genes"] if pilot else list(METHODS),
                    implementation={name: digest(Path(__file__).with_name(name))
                                    for name in ("benchmark.py", "benchmark_revised.py")},
                    environment={name: metadata.version(name) for name in (
                        "numpy", "pandas", "scipy", "scikit-learn", "scanpy", "anndata",
                        "torch", "scvi-tools", "lightning", "matplotlib", "umap-learn", "igraph")},
                    python=platform.python_version())
    config = output / "revised_config.json"
    if cached and json.loads(config.read_text()) != settings:
        raise ValueError("Cached configuration does not match this benchmark.")
    if not cached:
        config.write_text(json.dumps(settings, indent=2))
    adata = load(path, output, settings["min_counts"], settings["min_genes"], settings["min_cells"])
    source = audit_metadata(output / "metadata_original.csv.gz", path.parent, output)
    folds = list(split_wells(adata.obs))
    coverage_table(adata.obs, source, folds).to_csv(output / "revised_coverage.csv", index=False)
    rows = {key: [] for key in ("02_03_geometry", "04_exposure", "05_drug",
                               "06_dose", "07_joint", "07_errors")}
    for fold, train_index, test_index in folds:
        if fold not in settings["folds"]:
            continue
        train, test = adata.obs.iloc[train_index], adata.obs.iloc[test_index]
        partition = np.full(adata.n_obs, "excluded", dtype="U8")
        partition[train_index], partition[test_index] = "train", "test"
        manifest = pd.DataFrame(dict(cell=adata.obs_names, well=adata.obs.group.to_numpy(),
                                     partition=partition))
        split_path = output / f"split_{fold}.csv.gz"
        selected_path = output / f"hvg_{fold}.csv"
        xt, xv, at, av, genes = preprocess(adata, train_index, test_index, 2000)
        cache_path = output / f"cache_{fold}.json"
        if cached:
            pd.testing.assert_frame_equal(manifest, pd.read_csv(split_path))
            np.testing.assert_array_equal(genes, pd.read_csv(selected_path).gene)
            checksums = json.loads(cache_path.read_text())
            features = {"Genes": (xt, xv)}
            for method in settings["methods"]:
                if method == "Genes":
                    continue
                file = output / f"embedding_{method}_{fold}.npz"
                if digest(file) != checksums[method]:
                    raise ValueError(f"Cached embedding checksum mismatch: {file}")
                with np.load(file) as stored:
                    np.testing.assert_array_equal(stored["train_cells"], train.index)
                    np.testing.assert_array_equal(stored["test_cells"], test.index)
                    features[method] = stored["train"], stored["test"]
        else:
            manifest.to_csv(split_path, index=False)
            pd.Series(genes, name="gene").to_csv(selected_path, index=False)
            features = train_representations(xt, xv, at, av, settings, output, fold)
            checksums = {}
            for method, (train_features, test_features) in features.items():
                if method == "Genes":
                    continue
                file = output / f"embedding_{method}_{fold}.npz"
                np.savez_compressed(file, train=train_features, test=test_features,
                                    train_cells=train.index.to_numpy(dtype=str),
                                    test_cells=test.index.to_numpy(dtype=str))
                checksums[method] = digest(file)
            cache_path.write_text(json.dumps(checksums, indent=2))
        for method in settings["methods"]:
            matrices = features[method]
            base = dict(method=method, fold=fold)
            if method != "Genes":
                assert matrices[0].shape == (len(train), 20) and matrices[1].shape == (len(test), 20)
                rows["02_03_geometry"].append(dict(base, **geometry(xv, matrices[1])))
                visualize(matrices[1], test, output, method, fold)
            rows["04_exposure"].extend(evaluate_exposure_detection(matrices, train, test, method, fold))
            rows["05_drug"].append(dict(base, **evaluate_drug_classification(
                matrices, train, test, output, f"05_confusion_{method}_{fold}")))
            rows["06_dose"].extend(dict(base, **row) for row in evaluate_within_drug_dose(
                matrices, train, test, output, f"06_confusion_{method}_{fold}"))
            joint, errors = evaluate_joint_drug_dose(matrices, train, test, output,
                                                      f"07_confusion_{method}_{fold}")
            rows["07_joint"].append(dict(base, **joint))
            rows["07_errors"].append(dict(base, **errors))
    summarize_benchmark_results(output, rows)
    print(f"Completed revised benchmark in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/cli")
    parser.add_argument("--data", default="data/sciplex2.h5ad")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cached", action="store_true", help="Verify embeddings and rerun evaluations")
    args = parser.parse_args()
    run(args.out, args.data, args.pilot, args.cached)
