# What survives compression? Benchmarking representation learning for single-cell drug response

**Applied Machine Learning final project · UCSF AICD3**

**Arefin Rahman Keya · December 16, 2026**


PCA, a conventional autoencoder (AE), and single-cell variational inference (scVI) are compared using seven complementary experiments on the sci-Plex 2 chemical perturbation screen. The benchmark asks whether a compact, 20-dimensional cell representation retains the information needed to characterize drug exposure, identity and dose.

**Key finding:** scVI preserves less of the original expression geometry than PCA or AE, yet achieves the highest drug-identity F1. After matching vehicle controls, its low-dose exposure advantage over PCA is almost zero. AE slightly leads exact-dose and joint drug–dose classification. The results favor task-specific evaluation rather than a universally superior representation.


**Contents:** [Motivation](#1-gap-in-drug-discovery-and-development) · [Approach and data](#2-high-level-technical-approach) · [Methods](#3-technical-implementation) · [Results](#4-results-and-interpretation) · [Discussion](#5-discussion-why-can-scvi-predict-well-while-preserving-less-geometry) · [Reproducibility](#6-reproduce-the-benchmark)

## 1. Gap in drug discovery and development

High-content drug screening can reveal molecular responses that conventional viability or single-endpoint assays cannot resolve. Single-cell transcriptomics extends this capability by measuring heterogeneous responses to the same compound, potentially identifying responsive and resistant cell states and subtle perturbation signatures [1]. However, each cell is described by thousands of correlated, sparse gene measurements. Direct comparison across many compounds, concentrations and experimental replicates is computationally and statistically challenging.

Dimensionality reduction is routinely used to make these data tractable. Yet a representation that produces visually distinct clusters or faithfully reconstructs overall expression variation may not retain the subtle transcriptional differences that distinguish low-dose exposure, drug identity or neighboring concentrations. Conversely, a representation that changes the geometry of the original data may still make pharmacologically relevant signals more accessible to prediction.

This creates a practical methodological gap: **how should a representation be selected for a specific drug-screening objective rather than simply for visual separation or reconstruction quality?** An embedding that discards relevant variation could obscure weak perturbation signatures; an embedding that retains every dominant source of variation could devote capacity to changes unrelated to the treatment of interest.

This project addresses the gap by systematically comparing linear, nonlinear deterministic and probabilistic count-based representation learning under a common held-out-well evaluation design. The intended application is to inform representation selection for transcriptomic phenotypic screening, not to predict clinical efficacy or establish causal mechanisms.

## 2. High-level technical approach

**Research question:** Do nonlinear representation learning methods preserve cellular geometry and drug-associated transcriptional information more effectively than conventional PCA, particularly for weak exposure signals and individual dose categories?

**Hypothesis:** Nonlinear approaches may capture expression patterns inaccessible to a linear projection. However, their benefit may depend on the training objective and the downstream task.

```mermaid
flowchart TD
    A["sci-Plex 2: RNA counts + experimental metadata"] --> B["Annotation audit and quality control"]
    B --> C["Two complementary well-level folds, stratified by drug series and dose"]
    C --> D["Training-only selection of 2,000 genes"]
    D --> E["PCA · AE · scVI: fit once per fold"]
    E --> F["Frozen 20D train and test embeddings"]
    D --> G["Selected-gene baseline: 2,000D"]
    F --> H["Aim 1: geometry<br/>1. Organization<br/>2. Local neighbors<br/>3. Global distances"]
    F --> I["Aim 2: prediction<br/>4. Exposure<br/>5. Drug identity<br/>6. Conditional dose<br/>7. Joint drug–dose"]
    G --> I
    H --> J["Compare geometry and predictive information"]
    I --> J
```

**Figure 1.** Shared representation learning followed by independent evaluations. Drug and dose labels are not inputs to PCA, AE or scVI. In predictive experiments, logistic regression reads frozen features; labels define the supervised targets. All models use the same wells within a fold.

### 2.1 Dataset and metadata structure

The benchmark uses the sci-Plex 2 small chemical screen [1], distributed as an AnnData H5AD file through scPerturb [2]. Human A549 lung cancer cells were exposed to four compounds for 24 hours, and RNA was measured in individual nuclei. A well receives a single treatment condition; many nuclei are measured from that well. Throughout this project, these observations are referred to as cells.

| Data component | Structure / meaning |
|---|---|
| Raw expression matrix (`X`) | 24,262 cells × 58,347 gene columns; nonnegative RNA molecule counts |
| Cell metadata (`obs`) | Cell barcode, treatment hash, experimental series, dose label and full well identifier |
| Gene metadata (`var`) | Gene identifiers and associated feature annotations |
| Filtered expression matrix | 23,576 cells × 58,347 gene columns, from 181 wells |
| Training-selected features | 2,000 highly variable genes per fold |
| Compressed representation | 20 numerical features per cell, independently learned for PCA, AE and scVI |

| Drug series | Compound | Broad pharmacological context | Zero-dose vehicle (control/solvent)|
|---|---|---|---|
| BMS | BMS-345541 | IKK inhibitor | DMSO |
| Dex | Dexamethasone | Glucocorticoid receptor agonist | Ethanol |
| Nutlin | Nutlin-3a | MDM2–p53 interaction inhibitor | DMSO |
| SAHA | Vorinostat | Histone deacetylase inhibitor | DMSO |

These compounds provide a useful comparison of transcriptional responses to distinct pharmacological perturbations. Source dose categories are 0, 0.1, 0.5, 1, 5, 10, 50 and 100. The source labels are retained without asserting physical concentration units because the source annotation and published figure scales differ.

#### Understanding the experimental conditions and control groups

Each drug was screened across multiple dose levels, including a
zero-dose condition in which cells received only the corresponding
vehicle (solvent), without the active compound.

| Drug series | Zero-dose vehicle | Positive dose labels retained |
|---|---|---|
| BMS | DMSO | 0.1, 0.5, 1, 5, 10, 50, 100 |
| Dex | Ethanol | 0.1, 0.5, 1, 5, 10, 50, 100 |
| Nutlin | DMSO | 0.1, 0.5, 1, 5, 10, 50 |
| SAHA | DMSO | 0.1, 0.5, 1, 5, 10, 50, 100 |

Each drug series contains six verified zero-dose wells, giving a
total of **24 control wells and 3,901 control cells**. Nutlin at
dose label 100 was excluded because its wells did not meet the
minimum cell-count requirement. Dose values represent the original
experimental labels rather than confirmed physical concentration units.

#### Drug-matched versus pooled controls

Two control strategies are used depending on the research question:

| Control strategy | Example | Rationale |
|---|---|---|
| Drug-matched | Compare positive-dose Dex cells against Dex zero-dose cells only | Distinguish treatment-associated responses from the corresponding vehicle and experimental series |
| Pooled | Combine zero-dose cells from BMS, Dex, Nutlin and SAHA into one control group | Establish a common control class representing the absence of active drug exposure |

**Drug-matched controls** are used for exposure detection and
within-drug dose classification (Experiments 4 and 6).

**Pooled controls** are used for drug identity and joint drug–dose
classification (Experiments 5 and 7), where the objective is to
identify the active treatment or recognize its absence. Pooled
controls are also evaluated in Experiment 4 as a sensitivity analysis.

Pooling increases the number of available control observations but
introduces heterogeneity across vehicles and experimental series.
This distinction is particularly important because Dex uses ethanol,
whereas the other three drugs use DMSO.

Cells with missing or unverified treatment annotations are excluded
rather than assumed to be controls.

### 2.2 Why these models?

| Method | Input | Learning objective | Why include it? |
|---|---|---|---|
| PCA | Log-normalized selected genes | Maximize retained variance through orthogonal linear components | Standard linear reference; fast and interpretable |
| AE | Same normalized genes | Minimize mean squared reconstruction error through a nonlinear bottleneck | Tests whether nonlinear reconstruction improves upon PCA |
| scVI | Raw counts of the same selected genes | Variational inference with a negative-binomial count likelihood and latent regularization | Tests a probabilistic method specifically designed for single-cell count data [3] |
| Genes | Log-normalized selected genes | No compression; directly fit the same logistic probe | Determines whether the compressed features improve predictive readout under the chosen classifier |

All three representations contain 20 features. This controls dimensionality while allowing the models to retain different aspects of the input. The gene baseline is not a fourth dimensionality-reduction model.

**Why not t-SNE?** Standard t-SNE is primarily a visualization method emphasizing neighborhood relationships in a low-dimensional map [4]. It does not ordinarily learn a reusable encoder that transforms held-out cells into a fixed feature space, unlike PCA and the trained neural encoders. Including standard t-SNE as a 20D predictive representation would therefore require a different out-of-sample protocol. UMAP is used here for visualization of already learned embeddings, not as an additional predictive model. Neither t-SNE nor UMAP visual separation alone establishes predictive utility.

## 3. Technical implementation

### 3.1 Exploratory data audit and quality control

The downloaded H5AD is checked against its expected checksum, and cell barcodes and source treatment hashes are independently cross-checked against the original GEO metadata. QC thresholds are at least 500 RNA counts, 200 detected genes per cell and 20 qualifying cells per well.

| Step | Cells | Explanation |
|---|---:|---|
| Downloaded dataset | 24,262 | Raw count and metadata file |
| Remove ambiguous treatment annotations | −529 | Missing verified hash, dose or well |
| Remove undersampled wells | −157 | Eleven wells below the minimum cell count |
| Final analysis dataset | **23,576** | 181 wells |

![QC distributions](results/00_qc.png)

*Figure 2. Cell-level QC.* Median RNA counts were 4,207 and median detected genes were 2,280. The right-skewed distributions illustrate variability in measured expression. No additional cell-level exclusions were needed at the stated count/gene thresholds.

![Condition coverage](results/00_condition_coverage.png)

*Figure 3. Replication across conditions.* All Nutlin 100 wells were excluded; BMS retained three wells at label 50 and four at 100. Missing conditions are not treated as failed predictions. Small retained groups have less stable performance estimates. [Additional well, class, control and fold overview](results/00_wells.png).

### 3.2 Train/test splitting and control handling

A random cell split would allow cells from the same treated well to occur in training and testing, potentially rewarding well-specific signatures. Instead, whole wells are assigned to two complementary folds, stratified by original drug series (`drug_raw`) and dose, with seed 42. For a six-well condition, three wells train the models and three test them; assignments are swapped in fold 1. Conditions with three or four wells have fewer independent test replicates. Fold 0 trains on 90 wells (11,674 cells) and tests on 91 wells (11,902 cells); fold 1 reverses those assignments.

| Control series | Fold 0 train / test wells | Fold 1 train / test wells |
|---|---|---|
| BMS 0 | 3 / 3 | 3 / 3 |
| Dex 0 | 3 / 3 | 3 / 3 |
| Nutlin 0 | 3 / 3 | 3 / 3 |
| SAHA 0 | 3 / 3 | 3 / 3 |
| Total | 12 / 12 | 12 / 12 |

The split manifest verifies unique cell IDs, no well appearing in both partitions, and complementary fold assignments. The models, selected genes and classifiers are refit in each training fold. The two folds are not independent screens. Hyperparameters are fixed for this comparison; there is no separate inner validation set or systematic hyperparameter search. The outer held-out wells evaluate generalization to new replicates of observed conditions, not unseen drugs or concentrations.

| Stage | Control strategy |
|---|---|
| Representation learning and experiments 1–3 | All verified controls included as individual cells; no control target needed for learning |
| Experiment 4 | Same-series vehicle controls, with pooled controls as a sensitivity analysis |
| Experiment 5 | One pooled zero-dose class |
| Experiment 6 | Same-series controls as dose category 0 |
| Experiment 7 | One pooled zero-dose class; positive doses retain joint labels |

Matching controls reduces the opportunity to distinguish solvents instead of treatment. Pooling is appropriate when the target is active-drug identity, because no active drug was administered to any zero-dose well. Pooled controls remain heterogeneous, which is a limitation.

### 3.3 Feature preparation, representation learning and linear probing

Within each fold, normalize each cell to 10,000 total counts across genes, apply `log1p`, and select 2,000 highly variable genes using training wells only. Both partitions use the same fold-specific genes. PCA and AE receive normalized values; scVI receives raw counts of these genes. The gene baseline uses the normalized features directly.

| Component | Configuration |
|---|---|
| PCA | 20 components, training-only fit |
| AE | 256-unit hidden layer, 20D bottleneck, MSE reconstruction loss |
| scVI | 20D posterior-mean latent representation, one hidden layer with 128 units, negative-binomial likelihood |
| Neural training | 30 epochs, seed 42 |
| Logistic probe | Logistic regression, C = 1, training-only StandardScaler |
| Predictive weighting | Inverse well-size weights in logistic regression and predictive evaluation |
| Geometry evaluation | Same seeded sample of up to 1,500 held-out cells per fold |

The scaler and representation objectives use unweighted cells; inverse well-size weights ensure each well contributes equal total weight to probe fitting and the primary predictive metrics. The neural training curves below track each model’s own optimization objective. Their loss scales are not comparable across AE and scVI, and decreasing training loss is not evidence of held-out generalization.

![AE reconstruction and scVI ELBO training curves](results/00_training.png)

A linear probe is a deliberately simple downstream classifier. Holding the classifier family fixed tests how accessible treatment information is in each representation, rather than optimizing a separate complex predictive architecture for each model. A poor probe score does not demonstrate that all corresponding biological information is absent.

### 3.4 Comprehensive experimental design

#### A. Training, model type and input

| Exp. | Method | Learning type | Training / computation | Input | Classification |
|---|---|---|---|---|---|
| 1 | KNN, Leiden, UMAP | Unsupervised | Build held-out graph; cluster and visualize it | Frozen 20D test features | None |
| 2 | KNN overlap | Label-free evaluation | Compare matched neighbor lists independently in both spaces | 2,000D vs 20D | None |
| 3 | Pairwise distances, Spearman | Label-free evaluation | Compare distance ranks for the same cell pairs | 2,000D vs 20D | None |
| 4 | Logistic regression | Supervised | One probe per drug; all positive doses vs matched controls | Frozen 20D / Genes | Binary |
| 5 | Logistic regression | Supervised | One probe across four active drugs and pooled control | Frozen 20D / Genes | 5-class |
| 6 | Logistic regression | Supervised | One probe per known drug series; individual doses including zero | Frozen 20D / Genes | 7–8 classes |
| 7 | Logistic regression | Supervised | One probe across all eligible positive drug–dose pairs and pooled control | Frozen 20D / Genes | 28 classes |

#### B. Research questions, outcomes and outputs

| Exp. | Question | Outcome / target | Primary metric | Output |
|---|---|---|---|---|
| 1 | How do cells organize after compression? | Clusters and treatment composition | Descriptive | UMAP, Leiden composition |
| 2 | Are nearby cells still neighbors? | Shared neighbor fraction | KNN overlap at K=10,20,50 | Overlap curves |
| 3 | Are relative distances retained? | Agreement of pairwise distance ranks | Spearman correlation | Comparison plot |
| 4 | Is exposure detectable even at low doses? | Treated vs control | ROC AUC | Per-drug dose curves |
| 5 | Which drug was administered? | Active drug or control | Macro F1 | Confusion matrices |
| 6 | Which dose within a known series? | Exact dose category | Macro F1; rank MAE | Ordered confusion matrices |
| 7 | Which drug and dose simultaneously? | Joint drug–dose label or control | Joint macro F1 | Joint and collapsed confusion; error decomposition |

Experiments 4–7 are independent supervised probes, not a sequential prediction pipeline. All reuse the same representations trained across eligible conditions within each fold, without using held-out cells to fit the encoders. With four inputs (three embeddings plus Genes), the primary design requires 40 probe fits per fold, plus 16 per fold for pooled-control exposure sensitivity analysis. Six representation fits total are needed across two folds.

## 4. Results and interpretation

The figures embedded here are the original full-resolution PNG outputs of the executed seven-experiment benchmark, stored in the repository’s `results/` directory.

All numerical results below come from the **revised, executed seven-experiment notebook**, not the legacy pooled-control benchmark. Values are means across two complementary folds unless specified.

### 4.1 Integrated results

| Metric | Genes | PCA | AE | scVI |
|---|---:|---:|---:|---:|
| Local KNN overlap (K=20) ↑ | Reference | 0.223 | **0.229** | 0.127 |
| Global distance Spearman ↑ | Reference | 0.674 | **0.703** | 0.400 |
| Matched low-dose ROC AUC ↑ | 0.699 | 0.734 | 0.725 | **0.735** |
| Drug identity macro F1 ↑ | 0.548 | 0.627 | 0.626 | **0.633** |
| Within-drug dose macro F1 ↑ | 0.330 | 0.392 | **0.397** | 0.387 |
| Within-drug dose rank MAE ↓ | 1.597 | **1.372** | 1.379 | 1.404 |
| Joint drug–dose macro F1 ↑ | 0.236 | 0.293 | **0.296** | 0.295 |
| Drug F1 collapsed from joint predictions ↑ | 0.541 | **0.617** | 0.612 | 0.616 |

Bold indicates the largest observed mean (smallest for error), not statistical superiority. The gene expression space is the geometry reference, so no independent geometry score is assigned to Genes. Macro F1 averages class-level harmonic means of precision and recall; balanced accuracy averages recall. These metrics give rare categories more visibility than raw accuracy. Within-drug metrics average each drug equally after computing drug/fold-specific scores.

![Integrated benchmarking results](results/08_integrated.png)

*Figure 4. Geometry and predictive outcomes.* The rankings differ across tasks. AE best preserves the original expression geometry, whereas all three compressed representations retain useful treatment-associated information.

The integrated results reveal three important patterns. First, **geometric fidelity and predictive utility are distinct**: scVI retains only 12.7% of the original 20-neighbor lists, compared with 22.3% for PCA and 22.9% for AE, and has a substantially lower global distance correlation. Nevertheless, its drug identity F1 (0.633) is comparable to PCA (0.627) and AE (0.626). A representation can therefore reorganize cellular relationships without losing the expression features that a classifier needs to distinguish treatments.

Second, **compression improves predictive accessibility under the fixed linear probe**. All three 20D embeddings outperform the 2,000-gene baseline on average across the four predictive tasks. A compact representation may reduce redundant variation and make coherent treatment signatures easier to learn from limited independent wells. This is an advantage of the representation–classifier combination, not evidence that compression creates biological information.

Third, **drug identity is more readily recoverable than exact dose**. Drug identity macro F1 is approximately 0.63 across embeddings, whereas within-drug dose F1 is approximately 0.39 and joint F1 approximately 0.30. Although these tasks have different numbers of classes and cannot be compared as equivalent measures of difficulty, their error patterns indicate that identifying treatment-associated signatures is more tractable than resolving individual dose categories. Together, these findings support task-specific representation selection, rather than a universally superior model. The small predictive differences between embeddings do not establish statistical superiority.

### Experiment 1 — Cellular organization

![scVI UMAP](results/01_scVI_0_umap.png)

*Figure 5. scVI held-out cells, fold 0.* Each point is one cell. Leiden uses the 20D neighbor graph; UMAP provides a two-dimensional view of that graph. Drug, dose and cluster labels are overlays, not training inputs. Compare [PCA](results/01_PCA_0_umap.png) and [AE](results/01_AE_0_umap.png).

![scVI cluster composition](results/01_scVI_0_composition.png)

*Figure 6. Cluster composition, fold 0.* Rows show the fraction of cells in a cluster belonging to each treatment category. A cluster can be drug-enriched without being specific to one dose.

| Method | Leiden clusters, fold 0 | Fold 1 |
|---|---:|---:|
| PCA | 8 | 9 |
| AE | 11 | 11 |
| scVI | 8 | 10 |

Each drug has a drug-dominated cluster in the displayed fold-0 views, yet controls overlap treated cells: no cluster across the analyses contains more than 43% zero-dose cells. For example, scVI fold 0 cluster 2 is 87% Nutlin but only 44% Nutlin at label 10. Another scVI cluster is 86% BMS 1. These observations suggest that some perturbation signatures are more accessible at the drug level than at the exact-dose level. Cluster number is not a measure of model quality; cluster IDs are local to each graph. In a single cell line, clusters may represent treatment-associated or other cellular states rather than distinct cell types.

### Experiment 2 — Local neighborhood preservation

![Local neighborhood overlap](results/02_local.png)

*Figure 7. KNN overlap at three neighborhood sizes.* For each sampled held-out cell, compare its nearest neighbors in selected-gene space and 20D space. Five retained neighbors out of 20 gives an overlap of 0.25.

| K | PCA | AE | scVI |
|---:|---:|---:|---:|
| 10 | 0.173 | 0.179 | 0.094 |
| 20 | 0.223 | 0.229 | 0.127 |
| 50 | 0.306 | 0.312 | 0.192 |

AE and PCA retain about four to five of the original 20 neighbors on average, versus two to three for scVI. AE slightly leads at every K. The increasing overlap with K partly reflects the longer neighbor lists, not an inherently improved representation. The low absolute overlap illustrates the substantial rearrangement that can accompany 100-fold dimensional compression.

This matters because neighborhood relationships underpin single-cell clustering and the identification of candidate cellular states. A method that changes a cell's nearest neighbors may change which population it is assigned to, even when its treatment identity remains recoverable. AE and PCA are therefore more faithful to the original definition of expression similarity in this benchmark. However, scVI's lower overlap does not necessarily imply poorer biological organization: original normalized expression is the reference, not a validated biological ground truth.

### Experiment 3 — Global distance preservation

![Global pairwise distance preservation](results/03_global.png)

*Figure 8. Spearman correlation of pairwise Euclidean distances.* The same held-out cells are compared directly in gene space and each embedding, independently of the KNN graph. Higher correlation means that relatively near and far cell pairs retain their ordering.

AE (0.703) and PCA (0.674) retain the relative geometry of the normalized input more strongly than scVI (0.400). This means that cell pairs that are relatively similar or dissimilar in gene space tend to retain that ordering more consistently in AE and PCA. Together with Experiment 2, the finding indicates that scVI reorganizes both local neighborhoods and broader cellular relationships, rather than merely exchanging a few nearest neighbors.

This is consistent with PCA and AE learning from the same normalized expression space used as the geometric reference, whereas scVI optimizes a probabilistic objective on raw counts. Importantly, global distances summarize many sources of expression variation, not just drug-associated differences. A representation can alter these distances while maintaining treatment-discriminating features; Experiments 4–7 test that possibility directly.

### Experiment 4 — Dose-specific exposure detection

![Matched-control exposure curves](results/04_exposure_matched.png)

*Figure 9. Exposure detection using matched vehicle controls.* The horizontal axis is the known source dose label, not a predicted concentration. Each frozen binary classifier is trained with all positive doses of one drug, then evaluated separately on each held-out dose against the matched zero-dose wells. ROC AUC of 0.5 represents chance ranking; 1.0 represents perfect ranking. The points show individual folds.

| Drug | Genes | PCA | AE | scVI |
|---|---:|---:|---:|---:|
| BMS | **0.639** | 0.583 | 0.569 | 0.617 |
| Dex | 0.760 | **0.874** | 0.866 | 0.868 |
| Nutlin | 0.545 | **0.581** | 0.571 | 0.557 |
| SAHA | 0.854 | 0.898 | 0.896 | **0.899** |
| Overall | 0.699 | 0.734 | 0.725 | 0.735 |

*Mean AUC across the two lowest positive source dose labels per drug.* SAHA and Dex are more readily separable from their own controls at low doses than BMS and Nutlin. scVI improves over PCA for BMS at label 0.5 (0.697 vs 0.643), although Genes leads the two-dose BMS average. The contrast suggests that some drug-associated expression signatures remain accessible after compression, whereas others may depend on features that are less accessible in a 20D embedding. For screening, this matters because weak perturbation signatures could be missed if a representation is selected only on its average performance across drugs. The stronger separability of SAHA and Dex does not establish that they are more potent than BMS or Nutlin. The same binary probe is fitted once per drug, representation, fold and control strategy; the dose-specific points come from stratifying its held-out scores by known dose, not fitting a different classifier at each dose.

![Pooled-control exposure curves](results/04_exposure_pooled.png)

*Figure 10. Sensitivity analysis on the same folds, with pooled controls.*

| Method | Pooled low-dose AUC | Matched low-dose AUC |
|---|---:|---:|
| Genes | 0.729 | 0.699 |
| PCA | 0.776 | 0.734 |
| AE | 0.774 | 0.725 |
| scVI | 0.786 | 0.735 |

Matching controls weakens the apparent scVI advantage from 0.010 to 0.001 AUC over PCA. For Dex, scVI falls from 0.936 to 0.868. The matched comparison is more specific to treatment-associated variation, although changes in control composition and sample size cannot be disentangled from vehicle effects. The scVI–PCA matched difference reverses between folds; this is a near tie rather than strong evidence of improvement. AUC curves measure ranking against controls, not dose prediction or pharmacological potency. The primary low-dose endpoint gives each drug equal weight after averaging its two lowest eligible positive source labels and then averages the two folds.

The sensitivity analysis is scientifically important because a screening model should distinguish responses to the active compound from variation associated with its experimental background. Pooling the controls provides more independent control wells but changes the contrast the classifier learns. A higher pooled AUC may therefore reflect easier discrimination against a broader control population, not necessarily better recovery of a subtle drug response. The near tie under matching is stronger evidence for comparable low-dose predictive utility of PCA and scVI in this particular screen than the pooled ranking alone.

### Experiment 5 — Drug identity classification

![Drug identity performance](results/05_drug_summary.png)

![Drug identity confusion matrices](results/05_confusion_comparison.png)

*Figure 11. Five-class prediction on held-out wells.* Confusion matrix rows are actual treatments and columns are predictions; diagonal entries represent recall. The four positive-drug classes combine all eligible doses. Each representation and fold uses one five-class classifier, with no drug or dose metadata supplied as input features.

All three compressed inputs outperform the 2,000-gene baseline under the fixed logistic probe. scVI leads macro F1 by 0.006 over PCA. This is noteworthy because the unsupervised models were not trained to distinguish drugs, yet their 20-dimensional features retain expression patterns that are useful for recognizing treatment identity in held-out wells. Compression may make coordinated expression changes easier for a regularized linear classifier to exploit, without necessarily retaining every gene-level difference.

scVI's mean recall is approximately 85% for Dex, 78% for SAHA and only 38% for controls. Many controls are classified as Nutlin or BMS, consistent with the overlap observed in Experiment 1 and the weaker low-dose exposure discrimination for these drugs in Experiment 4. The pattern suggests that some perturbations produce more readily distinguishable expression profiles under this evaluation, while the heterogeneous pooled control class remains challenging to separate.

For transcriptomic drug profiling, the result supports using compact features to recognize treatment-associated signatures across multiple doses. It does not establish a shared mechanism of action for confused drugs, nor does scVI's small numerical lead demonstrate superiority. Because every positive dose of a drug receives the same target label, successful drug identification also does not establish that the individual doses remain distinguishable.

### Experiment 6 — Within-drug dose prediction

![Within-drug dose performance](results/06_dose_summary.png)

*Figure 12. Exact dose classification and rank error within known experimental series.* Separate multiclass probes are trained for each drug, including its own zero-dose controls. A rank error of one means the predicted category is adjacent to the actual one, not a one-unit concentration error.

![BMS dose confusion matrices](results/06_confusion_comparison_BMS.png)

*Figure 13. BMS confusion matrices.* Rows and columns are ordered by source dose. For scVI fold 0, about 40% of actual 0.1 cells are predicted exactly, 26% as zero and 20% as 0.5. [Dex](results/06_confusion_comparison_Dex.png) · [Nutlin](results/06_confusion_comparison_Nutlin.png) · [SAHA](results/06_confusion_comparison_SAHA.png) · [Per-dose performance](results/06_per_dose.png).

Exact-dose prediction is substantially more difficult than exposure or drug identity classification. Mean macro F1 ranges from 0.330 for Genes to 0.397 for AE. scVI achieves 0.435 for BMS but only 0.200 for Dex, despite 0.868 matched low-dose Dex exposure AUC. This illustrates a central finding: the transcriptional signature of exposure can remain detectable without a unique signature for every positive concentration. SAHA has the highest average dose F1 across methods. Approximately 47% of scVI dose errors are one category away, and its mean true/predicted dose Spearman correlation is 0.525 (unweighted cell-level correlation). The embeddings retain partial dose ordering, but exact categories overlap. The Dex example separates two biological questions: whether exposure induces a distinguishable expression state and whether different exposure levels can be distinguished within that state. Overlapping dose-associated expression programs, heterogeneous cellular responses or response saturation could contribute to this pattern, but the benchmark does not establish which explanation applies. The lower rank errors of compressed features suggest that they can retain useful ordinal information even when exact classification fails.

For screening, a detectable treatment signature is therefore not equivalent to a quantitatively resolvable concentration response. Dose responses need not be monotonic, and sparse high-dose replication further limits interpretation. Establishing a quantitative concentration–response relationship would require verified concentration units and a dedicated dose-response analysis.

### Experiment 7 — Joint drug–dose prediction

![Joint classification summary](results/07_joint_summary.png)

![Joint confusion matrix](results/07_confusion_scVI_0.png)

*Figure 14. Joint prediction without knowing either drug or dose (confusion matrix for scVI, fold 0).* There are 27 eligible positive drug–dose categories plus pooled control. Within-block errors indicate a correct drug but incorrect dose; across-block errors indicate incorrect drug identity. [Collapsed drug confusion matrix (scVI, fold 0)](results/07_confusion_scVI_0_collapsed.png).

![Joint error decomposition](results/07_error_decomposition.png)

*Figure 15. Joint error types.* Each bar partitions the entire well-weighted test population into correct and incorrect predictions.

Joint macro F1 is nearly identical among the three compressed representations (0.293–0.296), all above Genes (0.236). For AE, 27% of all weighted examples have the right active drug but wrong dose, 13% are assigned the wrong active drug, and 23% of all examples are treated cells predicted as control. These errors identify concentration resolution and treatment detection as important bottlenecks: recognizing the active compound is often possible without correctly identifying its dose, while other treated cells have expression profiles that the probe cannot reliably distinguish from controls. Reporting joint F1 alone would conceal these different failure modes. Collapsing joint predictions to drug labels gives AE drug F1 of 0.612, close to but below its standalone drug F1 of 0.626. The conditional dose accuracy among correctly identified active-drug predictions (0.483 for AE) cannot be directly compared with its standalone within-series dose accuracy (0.411), because the former selects a subset of predictions and retains the original test weights. An identical-population comparison would be needed to estimate the effect of supplying drug identity.

For a screening application, the error decomposition is more informative than a single aggregate score because it indicates which decisions remain unreliable. These representations may be useful for broad treatment recognition, but the joint results caution against using them to infer precise exposure conditions without additional validation.

[Per-drug predictive task comparison](results/08_drug_tasks.png) complements the integrated results above.

## 5. Discussion: why can scVI predict well while preserving less geometry?

The most informative result is that scVI's substantial loss of geometric fidelity does not translate into a comparable loss of predictive performance. Its local overlap (0.127) and global distance correlation (0.400) are much lower than AE's (0.229 and 0.703), yet its drug identity F1 is slightly higher (0.633 versus 0.626). This apparent contradiction arises because geometry and prediction measure different properties of the same representation.

Geometry measures how faithfully relationships between cells in the selected-gene expression space are retained. Prediction measures whether a particular set of expression patterns can be used to distinguish treatment labels. For example, two cells exposed to the same drug may differ substantially in their baseline transcriptional state while sharing a coordinated drug-associated response. A representation could bring those cells closer together by emphasizing their shared response, changing their original neighbor lists and pairwise distances while making the drug label easier to recover. This is a conceptual illustration of how the two outcomes can coexist, not a demonstrated account of how scVI rearranged these particular cells.

| Method | Relationship to reference geometry | Potential consequence for drug prediction |
|---|---|---|
| PCA | Retains major variance directions in log-normalized data | Strong baseline, but subtle treatment effects may not align with dominant variance |
| AE | Reconstructs normalized expression nonlinearly | Can retain nonlinear input structure; best observed local and global geometry here |
| scVI | Models raw counts using a probabilistic generative objective and latent regularization | May reorganize expression variability into features more accessible to some treatment predictions |

The reference geometry includes variation associated with treatment, cell state, sequencing depth and other factors. Euclidean distances in this space do not explicitly prioritize pharmacological relevance. PCA retains directions of maximum variance, while AE learns to reconstruct normalized expression. Both objectives reward aspects of the input structure that the geometry experiments subsequently measure. Neither objective explicitly distinguishes treatment-associated variation from other expression variation.

scVI instead learns a latent distribution from raw RNA counts using a negative-binomial likelihood and KL regularization. The count likelihood accounts for the statistical properties of RNA measurements, while regularization constrains the latent distribution. Together, these objectives may change which patterns are emphasized in the 20-dimensional features. A change in expression geometry can therefore coexist with preservation of directions that a linear probe uses to distinguish drugs.

This is a plausible explanation, **not a demonstrated denoising mechanism**. No experiment here measures how much treatment-related, technical or cell-state variation each latent space retains separately. The methods also differ in input transformation, objective and architecture, so the benchmark cannot isolate the effect of nonlinearity or establish that scVI's altered geometry is biologically more accurate.

Importantly, these findings only partially support the original hypothesis that nonlinear representation learning improves upon PCA. AE provides the best observed geometric fidelity, and scVI shows that strong predictive utility can coexist with substantially altered geometry. However, scVI's matched low-dose AUC is virtually tied with PCA (0.735 versus 0.734), its drug identity advantage is small, and AE only slightly leads exact-dose and joint prediction. PCA remains a competitive linear reference. All compressed methods beat Genes on average in the four predictive tasks, suggesting that compact features can be beneficial under the chosen regularization and linear classifier. This does not prove that the original expression contains less information; alternative probes and regularization could change the ranking.

For drug discovery, the practical implication is that the representation should be selected according to the screening decision. If the goal is to preserve neighborhoods for exploratory cellular-state analysis, geometric fidelity is relevant, although independent biological validation is still required. If the goal is to detect weak drug-associated responses, matched-control exposure performance is more relevant; if the goal is to identify a compound from its transcriptional signature, drug classification provides a more direct evaluation. For concentration-specific decisions, the dose and joint error patterns show that reliable treatment recognition alone is insufficient.

The central conclusion is that **retaining expression structure, retaining treatment-discriminating information and retaining dose resolution are distinct objectives**. Evaluating them separately provides a more informative basis for representation selection than choosing the model with the clearest UMAP or the lowest reconstruction loss. These conclusions apply to held-out wells from the observed screen, not to unseen drugs or clinical responses.

### Limitations and future directions

| Limitation | Next step |
|---|---|
| One A549 screen; folds hold out wells within recorded plates | Validate on independent plates, screens and cell lines |
| Only two complementary folds; some classes have one test well | Increase experimental replication; assess three-fold grouped CV where coverage permits and fixed-test learning curves |
| Vehicle and series effects may persist even after matching | Analyze same-vehicle controls and plate effects explicitly |
| Fixed model and probe settings | Compare grouped inner-validation tuning and alternative probes |
| Exact dose categories can have overlapping transcriptional states | Evaluate ordinal models, positive-dose-only analysis and matched-population dose comparisons |
| Source concentration units not resolved | Verify physical concentrations before dose regression or potency inference |
| Geometry is referenced to normalized expression | Evaluate independent pathway, target or phenotype annotations |

The results are expression-based associations, not evidence of clinical efficacy, target engagement, causal mechanisms or generalization to unseen drugs/doses. No claim of statistical superiority is made from two folds.

## 6. Reproduce the benchmark


Clone after publication by setting `OWNER` to the GitHub account or organization hosting the project.

```bash
OWNER=your-github-account
git clone "https://github.com/$OWNER/sciplex-representation-benchmark.git"
cd sciplex-representation-benchmark

conda env create -f environment.yml
conda activate sciplex_benchmark
mkdir -p runs
export NUMBA_CACHE_DIR="$PWD/runs/numba" MPLCONFIGDIR="$PWD/runs/matplotlib"
python src/download_data.py
python src/smoke_test.py --data data

python -m ipykernel install --user --name sciplex_benchmark --display-name "Python (sciplex_benchmark)"
jupyter lab analysis_end_to_end.ipynb
```

Use **Restart Kernel and Run All Cells** in Jupyter, or execute headlessly from the repository root. For an existing Python 3.11.11 environment, `python -m pip install -r requirements.txt` uses the same direct pins.

```bash
mkdir -p runs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 LOKY_MAX_CPU_COUNT=4
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1500 \
  --output analysis_end_to_end.executed.ipynb --output-dir runs analysis_end_to_end.ipynb
```

| Task | Where and how |
|---|---|
| Inspect the benchmark | [Executed end-to-end notebook](analysis_end_to_end.ipynb), [integrated scores](results/integrated_summary.csv), and [full-resolution figures and fold tables](results/) |
| Acquire or verify public inputs | `python src/download_data.py`, or add `--check-only` if files already exist. [Exact sources, checksums, and rights notes](data/README.md) |
| Run the notebook from scratch | Leave `USE_EMBEDDING_CACHE = False`. It fits both folds and saves to `runs/notebook/`. |
| Reuse notebook embeddings | After a successful full run, set `USE_EMBEDDING_CACHE = True`. The notebook verifies source and settings hashes, fold assignments, ordered genes, cells and embeddings before reuse. |
| Run a one-fold CLI pilot | `python src/benchmark_revised.py --pilot --out runs/pilot` |
| Run the full CLI benchmark | `python src/benchmark_revised.py --out runs/cli` |
| Reuse CLI embeddings | `python src/benchmark_revised.py --cached --out runs/cli` after a full CLI run. |
| Verify numerical results | `python src/verify_results.py runs/notebook` or replace the candidate with `runs/cli`. Add `--reference runs/cli --check-embeddings` to compare an independent notebook and CLI run, including the arrays. |
| Run a quick test without downloaded data | `python src/smoke_test.py` runs a small synthetic benchmark check. |

The reference environment was **Python 3.11.11 on macOS Apple Silicon CPU**, with PyTorch 2.2.2, scvi-tools 1.4.2, Lightning 2.6.6, Scanpy 1.11.5 and AnnData 0.12.11. The same commands are intended for Linux systems with wheels for the pinned packages. On Windows, use WSL2. CPU is the verified execution mode. A GPU is optional for separate experiments and results may differ across devices or BLAS libraries. The public benchmark is pinned to CPU.

The development environment included optional Transformers, which emitted a PyTorch-version warning. The benchmark uses no Transformers models or text metrics, and Transformers is absent from the install specification. The benchmark uses base torchmetrics, rather than its optional text or multimodal extras. The environment lists direct and numerical dependencies used by the project. For exact fold and score comparisons use the reference stack, since CPU libraries and package versions can change numerical results. The notebook checks the bundled tables at an absolute tolerance of 1e-6. Set `VERIFY_PUBLISHED = False` for exploratory runs on a different stack, then report and investigate any differences explicitly.

### Repository structure

```text
sciplex-representation-benchmark/
├── README.md
├── analysis_end_to_end.ipynb     # Executed notebook with the full implementation
├── environment.yml
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                  # Public data, checksums and usage notes
├── src/
│   ├── download_data.py          # Acquire and validate exact input files
│   ├── audit_metadata.py          # Cross-check source annotations
│   ├── benchmark.py              # Shared QC, features, representation and probe code
│   ├── benchmark_revised.py      # Seven-experiment CLI
│   ├── revised_figures.py        # Generate experiment figures
│   ├── smoke_test.py             # Lightweight component and optional real-input checks
│   └── verify_results.py        # Compare numerical results with the bundled reference
├── docs/
│   └── reproducibility.md              # reproducibility
├── figures/                      # Supplied notebook previews (README uses results/)
└── results/                     # Verified outputs, full-resolution figures and manifests
```

The published `results/` directory is a read-only reference in normal use. Raw downloads, locally generated embeddings, third-party training logs and model checkpoints stay outside the tracked project.

## 7. References

1. Srivatsan SR, et al. Massively multiplex chemical transcriptomics at single-cell resolution. *Science*. 2020;367:45–51. [doi:10.1126/science.aax6234](https://doi.org/10.1126/science.aax6234). [Original data and code](https://github.com/cole-trapnell-lab/sci-plex).
2. Peidli S, et al. scPerturb: harmonized single-cell perturbation data. *Nature Methods*. 2024;21:531–540. [scPerturb project](https://scperturb.org/) · [Dataset record](https://zenodo.org/records/10044268).
3. Lopez R, Regier J, Cole MB, Jordan MI, Yosef N. Deep generative modeling for single-cell transcriptomics. *Nature Methods*. 2018;15:1053–1058. [doi:10.1038/s41592-018-0229-2](https://doi.org/10.1038/s41592-018-0229-2).
4. van der Maaten L, Hinton G. Visualizing data using t-SNE. *JMLR*. 2008;9:2579–2605. [Article](https://jmlr.org/papers/v9/vandermaaten08a.html).
5. Hinton GE, Salakhutdinov RR. Reducing the dimensionality of data with neural networks. *Science*. 2006;313:504–507. [doi:10.1126/science.1127647](https://doi.org/10.1126/science.1127647).
6. McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. 2018. [arXiv:1802.03426](https://arxiv.org/abs/1802.03426).
7. Traag VA, Waltman L, van Eck NJ. From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports*. 2019;9:5233. [doi:10.1038/s41598-019-41695-z](https://doi.org/10.1038/s41598-019-41695-z).
8. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *JMLR*. 2011;12:2825–2830. [Article](https://jmlr.org/papers/v12/pedregosa11a.html).

**Data provenance:** [GEO sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150377) · [Original authors' vehicle annotations](https://github.com/cole-trapnell-lab/sci-plex/blob/master/small_screen/Notebook_1_small_screen_analysis.R) · [Zenodo distribution](https://zenodo.org/records/10044268).
