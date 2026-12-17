"""Plots for the seven-experiment benchmark."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

COLORS = dict(BMS="#0072b2", Dex="#e69f00", Nutlin="#009e73", SAHA="#d55e00",
              zero_dose="#777777")
METHOD_COLORS = dict(PCA="#0072b2", AE="#d55e00", scVI="#009e73", Genes="#777777")


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(matrix, labels, output, name):
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(output / f"{name}.csv")
    size = max(4.6, len(labels) * .28)
    fig, ax = plt.subplots(figsize=(size + 1.3, size))
    sns.heatmap(matrix, cmap="Blues", vmin=0, vmax=1, xticklabels=labels,
                yticklabels=labels, annot=len(labels) <= 9, fmt=".2f", ax=ax)
    ax.set(xlabel="Predicted", ylabel="Observed", title=name.replace("_", " "))
    ax.tick_params(axis="x", labelrotation=65 if len(labels) > 9 else 30)
    save(fig, output, name)


def visualize(embedding, obs, output, method, fold):
    import anndata as ad
    import scanpy as sc

    cells = ad.AnnData(embedding, obs=obs.copy())
    sc.pp.neighbors(cells, n_neighbors=20, use_rep="X", random_state=42)
    sc.tl.leiden(cells, random_state=42, key_added="cluster", flavor="igraph",
                 n_iterations=2, directed=False)
    sc.tl.umap(cells, random_state=42)
    name = f"01_{method}_{fold}"
    xy = cells.obsm["X_umap"]
    table = pd.DataFrame(dict(cell=cells.obs_names, drug=obs.drug.to_numpy(),
                              series=obs.drug_raw.to_numpy(), dose=obs.dose.to_numpy(),
                              cluster=cells.obs.cluster.astype(str).to_numpy(),
                              UMAP1=xy[:, 0], UMAP2=xy[:, 1]))
    table.to_csv(output / f"{name}_clusters.csv", index=False)
    table.groupby("cluster").size().rename("cells").to_csv(output / f"{name}_cluster_sizes.csv")
    compositions = []
    for key, category in [("drug", table.drug), ("drug_dose", table.drug + " " + table.dose.map("{:g}".format))]:
        counts = pd.crosstab(table.cluster, category)
        counts.to_csv(output / f"{name}_{key}_counts.csv")
        fraction = counts.div(counts.sum(axis=1), axis=0)
        fraction.to_csv(output / f"{name}_{key}_fractions.csv")
        compositions.append(fraction)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, fraction in zip(axes, compositions):
        sns.heatmap(fraction, cmap="Blues", vmin=0, vmax=1, ax=ax)
        ax.set(ylabel="Leiden cluster", xlabel="")
    axes[0].set_title(f"{method}, fold {fold} · fraction of cells within each cluster")
    save(fig, output, f"{name}_composition")

    dose_levels = sorted(table.dose.unique())
    table["dose_rank"] = table.dose.map({dose: i for i, dose in enumerate(dose_levels)})
    cmap = plt.get_cmap("viridis", len(dose_levels))
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    categories = [(table.drug, COLORS, "Drug"), (table.cluster, None, "Leiden cluster")]
    for ax, (fields, palette, title) in zip(axes[0], categories):
        for label, subset in table.groupby(fields, sort=True):
            ax.scatter(subset.UMAP1, subset.UMAP2, s=2, alpha=.65, label=label,
                       color=palette[label] if palette else None)
        ax.set_title(title)
        ax.legend(fontsize=6, markerscale=3, ncol=2)
    axes[0, 2].scatter(table.UMAP1, table.UMAP2, c=table.dose_rank, s=2,
                       cmap=cmap, vmin=-.5, vmax=len(dose_levels)-.5)
    axes[0, 2].set_title("Source dose label")
    axes[0, 3].axis("off")
    for ax, (drug, subset) in zip(axes[1], table.groupby("series", sort=True)):
        points = ax.scatter(subset.UMAP1, subset.UMAP2, c=subset.dose_rank, s=3,
                            cmap=cmap, vmin=-.5, vmax=len(dose_levels)-.5)
        ax.set_title(f"{drug} series")
    colorbar = fig.colorbar(points, cax=axes[0, 3].inset_axes([.2, .1, .08, .8]),
                            ticks=np.arange(len(dose_levels)))
    colorbar.ax.set_yticklabels([f"{dose:g}" for dose in dose_levels])
    for ax in list(axes.flat)[:3] + list(axes[1]):
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    fig.suptitle(f"{method} · held-out fold {fold}")
    save(fig, output, f"{name}_umap")


def plot_compact_summary(table, metric, ylabel, output, name):
    """Show method means and the two held-out scores on a common scale."""
    methods = [method for method in METHOD_COLORS if method in set(table.method)]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for position, method in enumerate(methods):
        scores = table.loc[table.method.eq(method)].sort_values("fold")
        mean = scores[metric].mean()
        ax.bar(position, mean, width=.56, color=METHOD_COLORS[method], alpha=.82)
        for row in scores.itertuples():
            ax.scatter(position + (-.11 if row.fold == 0 else .11), getattr(row, metric),
                       marker="o" if row.fold == 0 else "D", s=25, facecolor="white",
                       edgecolor="#263238", linewidth=.8, zorder=3,
                       label=f"Fold {row.fold}" if position == 0 else None)
        ax.text(position, scores[metric].max() + .035, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set(xticks=range(len(methods)), xticklabels=methods, ylabel=ylabel, ylim=(0, 1))
    ax.grid(axis="y", color="#e2e8eb", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2,
              handletextpad=.25, columnspacing=.7)
    sns.despine(ax=ax)
    save(fig, output, name)


def plot_confusion_comparisons(output, drug_scores, dose_scores):
    """Arrange saved row-normalized matrices by method and fold."""
    comparisons = [("05", None, drug_scores)]
    comparisons.extend(("06", drug, group) for drug, group in dose_scores.groupby("drug"))
    for experiment, drug, scores in comparisons:
        methods = [method for method in METHOD_COLORS if method in set(scores.method)]
        folds = sorted(scores.fold.unique())
        fig, axes = plt.subplots(len(folds), len(methods), squeeze=False,
                                 figsize=(2.65 * len(methods), 2.45 * len(folds) + .35))
        suffix = f"_{drug}" if drug else ""
        for row, fold in enumerate(folds):
            for column, method in enumerate(methods):
                matrix = pd.read_csv(output / f"{experiment}_confusion_{method}_{fold}{suffix}.csv",
                                     index_col=0)
                if drug:
                    labels = [f"{float(label):g}" for label in matrix.columns]
                    matrix.index = matrix.columns = labels
                else:
                    matrix = matrix.rename(index={"zero_dose": "Control"},
                                           columns={"zero_dose": "Control"})
                ax = axes[row, column]
                sns.heatmap(matrix, cmap="Blues", vmin=0, vmax=1, cbar=False, square=True,
                            annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
                ax.set(title=f"{method} · fold {fold}", xlabel="Predicted", ylabel="Observed")
                ax.tick_params(axis="both", labelsize=7, length=0)
                ax.tick_params(axis="x", labelrotation=40 if not drug else 0)
                ax.tick_params(axis="y", labelrotation=0)
        fig.suptitle(f"{drug} dose confusion" if drug else "Drug identity confusion")
        save(fig, output, f"{experiment}_confusion_comparison{suffix}")


def plot_results(output, tables):
    geo = tables["02_03_geometry"]
    local = geo.melt(id_vars=["method", "fold"], value_vars=["knn_10", "knn_20", "knn_50"],
                     var_name="neighbors", value_name="overlap")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.lineplot(local, x="neighbors", y="overlap", hue="method", marker="o",
                 palette=METHOD_COLORS, errorbar=None, ax=ax)
    sns.stripplot(local, x="neighbors", y="overlap", hue="method", palette=METHOD_COLORS,
                  alpha=.5, legend=False, ax=ax)
    ax.set(xlabel="Neighbors (K)", ylabel="Fraction of neighbors retained")
    save(fig, output, "02_local")
    plot_compact_summary(geo, "distance_spearman", "Distance Spearman ρ", output, "03_global")

    exposure = tables["04_exposure"]
    for strategy, frame in exposure.groupby("strategy"):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
        for ax, (drug, subset) in zip(axes.flat, frame.groupby("drug")):
            sns.lineplot(subset, x="dose", y="auc", hue="method", palette=METHOD_COLORS,
                         marker="o", errorbar=None, ax=ax, legend=ax is axes.flat[0])
            sns.scatterplot(subset, x="dose", y="auc", hue="method", palette=METHOD_COLORS,
                            alpha=.35, s=22, legend=False, ax=ax)
            ax.axhline(.5, linestyle=":", color="grey")
            ax.set(title=drug, xscale="log", xlabel="Source dose label", ylabel="ROC AUC", ylim=(.35, 1.02))
        save(fig, output, f"04_exposure_{strategy}")

    plot_compact_summary(tables["05_drug"], "macro_f1", "Drug identity macro F1",
                         output, "05_drug_summary")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(tables["07_joint"], x="method", y="macro_f1", errorbar=None, ax=ax)
    sns.stripplot(tables["07_joint"], x="method", y="macro_f1", hue="fold", ax=ax)
    ax.set(ylabel="Macro F1")
    save(fig, output, "07_joint_summary")
    plot_confusion_comparisons(output, tables["05_drug"], tables["06_dose"])

    dose = tables["06_dose"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in zip(axes, ["macro_f1", "rank_mae"], ["Macro F1", "Mean absolute rank error"]):
        sns.barplot(dose, x="drug", y=metric, hue="method", palette=METHOD_COLORS,
                    errorbar=None, ax=ax)
        ax.set(ylabel=label)
    save(fig, output, "06_dose_summary")

    detailed = []
    for row in dose.itertuples():
        name = f"06_confusion_{row.method}_{row.fold}_{row.drug}"
        detail = pd.read_csv(output / f"{name}_classes.csv")
        detail["drug"], detail["fold"], detail["method"] = row.drug, row.fold, row.method
        detailed.append(detail)
    detail = pd.concat(detailed, ignore_index=True)
    detail.to_csv(output / "06_per_dose.csv", index=False)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
    for column, (drug, subset) in enumerate(detail.groupby("drug")):
        for row, metric in enumerate(("recall", "f1")):
            ax = axes[row, column]
            sns.lineplot(subset, x="label", y=metric, hue="method", palette=METHOD_COLORS,
                         marker="o", errorbar=None, legend=column == 0 and row == 0, ax=ax)
            ax.set(title=drug, xlabel="Source dose label", ylabel=metric.upper(), ylim=(0, 1))
    save(fig, output, "06_per_dose")

    errors = tables["07_errors"].groupby("method").mean(numeric_only=True).drop(columns="fold")
    fig, ax = plt.subplots(figsize=(9, 5))
    errors.plot.bar(stacked=True, ax=ax, rot=0, colormap="tab20c")
    ax.set(ylabel="Well-weighted fraction of test cells", xlabel="")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, output, "07_error_decomposition")

    joint_details = []
    for row in tables["07_joint"].itertuples():
        frame = pd.read_csv(output / f"07_confusion_{row.method}_{row.fold}_classes.csv")
        frame[["drug", "dose"]] = frame.label.str.rsplit("_", n=1, expand=True)
        frame.loc[frame.label.eq("zero_dose"), ["drug", "dose"]] = ["zero_dose", "0"]
        frame["dose"] = frame.dose.astype(float)
        frame["method"], frame["fold"] = row.method, row.fold
        joint_details.append(frame)
    joint_classes = pd.concat(joint_details, ignore_index=True)
    joint_classes.to_csv(output / "07_joint_classes.csv", index=False)
    joint_classes.groupby(["method", "fold", "drug"])[["f1", "recall"]].mean().to_csv(
        output / "07_by_drug.csv")
    joint_classes.groupby(["method", "fold", "dose"])[["f1", "recall"]].mean().to_csv(
        output / "07_by_dose.csv")
    compare = tables["05_drug"].merge(tables["07_joint"], on=["method", "fold"], suffixes=("_drug", "_joint"))
    low = tables["04_low_dose"].query("strategy == 'matched'").merge(dose, on=["method", "fold", "drug"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.scatterplot(geo.merge(compare, on=["method", "fold"]), x="distance_spearman",
                    y="macro_f1_drug", hue="method", palette=METHOD_COLORS, ax=axes[0, 0])
    axes[0, 0].set(xlabel="Distance Spearman", ylabel="Standalone drug macro F1")
    sns.scatterplot(low, x="auc", y="macro_f1", hue="method", style="drug",
                    palette=METHOD_COLORS, ax=axes[0, 1])
    axes[0, 1].set(xlabel="Matched low-dose ROC AUC", ylabel="Within-series dose macro F1")
    metric_pairs = compare.set_index(["method", "fold"])[["macro_f1_drug", "collapsed_drug_f1"]]
    metric_pairs.columns = ["Standalone", "Collapsed from joint"]
    metric_pairs.groupby("method").mean().plot.bar(ax=axes[1, 0], rot=0)
    axes[1, 0].set(ylabel="Drug macro F1", xlabel="")
    conditional = dose.groupby("method").accuracy.mean().rename("Known series")
    joint_dose = compare.groupby("method").conditional_dose_accuracy.mean().rename("Correct active drug subset")
    pd.concat([conditional, joint_dose], axis=1).plot.bar(ax=axes[1, 1], rot=0)
    axes[1, 1].set(ylabel="Dose accuracy (different denominators)", xlabel="")
    save(fig, output, "08_integrated")

    drug_task = low.groupby(["drug", "method"])[["auc", "macro_f1"]].mean().unstack("method")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ["auc", "macro_f1"], ["Low-dose exposure AUC", "Within-series dose F1"]):
        sns.heatmap(drug_task[key], annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues", ax=ax)
        ax.set(title=title, xlabel="", ylabel="")
    save(fig, output, "08_drug_tasks")

    coverage = pd.read_csv(output / "revised_coverage.csv")
    qc = pd.read_csv(output / "cell_qc.csv.gz")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    sizes = qc.loc[qc.eligible].groupby("group").size()
    axes[0, 0].hist(sizes, bins=24)
    axes[0, 0].set(xlabel="Eligible cells per well", ylabel="Wells")
    qc.loc[qc.eligible].drug.value_counts().plot.bar(ax=axes[0, 1], rot=30)
    axes[0, 1].set(ylabel="Eligible cells", xlabel="Modeling class")
    controls = coverage.loc[coverage.dose.eq(0)]
    axes[1, 0].bar(controls.drug_raw + "\n" + controls.vehicle, controls.wells_eligible)
    axes[1, 0].set(ylabel="Zero-dose wells")
    partitions = coverage.groupby("drug_raw")[["wells_train_0", "wells_test_0"]].sum()
    partitions.columns = ["Train", "Test"]
    partitions.plot.bar(ax=axes[1, 1], rot=0)
    axes[1, 1].set(ylabel="Fold 0 wells", xlabel="Source series")
    save(fig, output, "00_wells")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, column, title in zip(axes, ["cells_eligible", "wells_eligible"], ["Cells after QC", "Wells after QC"]):
        sns.heatmap(coverage.pivot(index="drug_raw", columns="dose", values=column),
                    annot=True, fmt=".0f", cmap="Blues", ax=ax)
        ax.set(title=title, xlabel="Source dose label", ylabel="Drug series")
    save(fig, output, "00_condition_coverage")
