"""Corrected exploratory GSE102066 analysis. Run from project root."""

# %% 1. Load and validate
# Separate study metadata from gene counts; AnnData requires cells × genes.
from pathlib import Path
from importlib.metadata import version
import sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import anndata as ad
import scanpy as sc
import matplotlib
# Use a noninteractive backend when running as a script.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score
from itertools import combinations

data_path = Path("data/GSE102066_raw_counts.DataMatrix.txt.gz")
if not data_path.is_file():
    raise FileNotFoundError("Place the GEO count file in data/ and run from the project root.")
for folder in ["data", "figures", "results", "docs"]:
    Path(folder).mkdir(exist_ok=True)

raw_data = pd.read_csv(data_path, sep="\t", dtype=str)
expected_metadata = ["BioSample", "Experiment", "Day", "Number of Alignments",
                     "Cell Quality Control", "Outlier", "Subpopulations"]
assert raw_data.iloc[:7, 0].tolist() == expected_metadata
cell_metadata = raw_data.iloc[:7].set_index("Sample ID").T
expression_data = raw_data.iloc[7:].set_index("Sample ID").T
counts_numeric = expression_data.apply(pd.to_numeric, errors="raise")
assert cell_metadata.index.equals(counts_numeric.index)
assert counts_numeric.index.is_unique and counts_numeric.columns.is_unique
count_values = counts_numeric.to_numpy()
assert np.isfinite(count_values).all() and (count_values >= 0).all()
assert (count_values == np.floor(count_values)).all()
assert count_values.max() <= np.iinfo(np.int32).max
adata = ad.AnnData(X=csr_matrix(count_values, dtype=np.int32),
                   obs=cell_metadata.copy(),
                   var=pd.DataFrame(index=counts_numeric.columns.copy()))
adata.obs_names.name = "cell_id"
adata.var_names.name = "gene_id"
print("Full dataset:", adata.shape)
print("Zero percentage:", round(100*np.mean(count_values == 0), 2))
print(pd.crosstab(adata.obs["Experiment"], adata.obs["Day"]))
print(pd.crosstab(adata.obs["Experiment"], adata.obs["Outlier"]))
del raw_data, expression_data, counts_numeric, count_values

# %% 2. Shared time points and QC
# Use only day 0 and day 7, both represented in both experiments. Flag unusually high mitochondrial fractions within each experiment/day group; retain all cells in the primary and remove flagged cells only for sensitivity.
shared_days = ["d0", "d7"]

adata_shared = adata[
    adata.obs["Day"].isin(shared_days)
].copy()

print(adata_shared)

print(pd.crosstab(
    adata_shared.obs["Experiment"],
    adata_shared.obs["Day"]
))

gene_parts = adata_shared.var_names.str.split(">", n=1)

adata_shared.var["gene_symbol"] = gene_parts.str[1]

print(adata_shared.var.head())

adata_shared.var["mt"] = (
    adata_shared.var["gene_symbol"]
    .str.startswith("MT-", na=False)
)

print(adata_shared.var["mt"].value_counts())

sc.pp.calculate_qc_metrics(
    adata_shared,
    qc_vars=["mt"],
    percent_top=None,
    log1p=False,
    inplace=True
)

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.boxplot(
    data=adata_shared.obs,
    x="Day",
    y="total_counts",
    hue="Experiment",
    ax=axes[0]
)

sns.boxplot(
    data=adata_shared.obs,
    x="Day",
    y="n_genes_by_counts",
    hue="Experiment",
    ax=axes[1]
)

plt.tight_layout()

fig.savefig(
    "figures/01_cell_QC_by_group.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.boxplot(
    data=adata_shared.obs,
    x="Day",
    y="pct_counts_mt",
    hue="Experiment",
    ax=axes[0]
)

sns.scatterplot(
    data=adata_shared.obs,
    x="n_genes_by_counts",
    y="pct_counts_mt",
    hue="Experiment",
    style="Day",
    ax=axes[1]
)

plt.tight_layout()

fig.savefig(
    "figures/02_mitochondrial_QC.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

mt_groups = adata_shared.obs.groupby(
    ["Experiment", "Day"]
)["pct_counts_mt"]

q1 = mt_groups.transform("quantile", q=0.25)

q3 = mt_groups.transform("quantile", q=0.75)

iqr = q3 - q1

adata_shared.obs["mt_upper_fence"] = q3 + 1.5 * iqr

adata_shared.obs["high_mt_flag"] = (
    adata_shared.obs["pct_counts_mt"] >
    adata_shared.obs["mt_upper_fence"]
)

print(pd.crosstab(
    [
        adata_shared.obs["Experiment"],
        adata_shared.obs["Day"]
    ],
    adata_shared.obs["high_mt_flag"]
))

adata_primary = adata_shared.copy()

adata_qc_sensitivity = adata_shared[
    ~adata_shared.obs["high_mt_flag"]
].copy()

print(adata_primary.shape)

print(adata_qc_sensitivity.shape)

adata_shared.obs.to_csv(
    "results/01_cell_QC_metrics.csv"
)

# %% 3. Gene filtering and normalization
# Keep genes detected in at least three primary cells; use the same feature set in both arms. Preserve counts, normalize each cell to 10,000 counts, verify totals, then log(1+x).
gene_detection = adata_primary.var["n_cells_by_counts"]

print(gene_detection.describe())

for min_cells in [1, 3, 5, 10, 20]:
    print(
        "Minimum cells:", min_cells,
        "| Genes retained:", (gene_detection >= min_cells).sum()
    )

gene_keep = gene_detection >= 3

genes_to_keep = gene_detection.index[gene_keep]

print(len(genes_to_keep))

adata_primary = adata_primary[:, genes_to_keep].copy()

adata_qc_sensitivity = adata_qc_sensitivity[
    :, genes_to_keep
].copy()

print(adata_primary.shape)

print(adata_qc_sensitivity.shape)

# Critical correction: normalization must precede log transformation.
for label, obj in [("Primary", adata_primary), ("QC sensitivity", adata_qc_sensitivity)]:
    obj.layers["counts"] = obj.X.copy()
    raw_totals = np.asarray(obj.layers["counts"].sum(axis=1)).ravel()
    assert (raw_totals > 0).all(), "A cell has no counts after gene filtering"
    sc.pp.normalize_total(obj, target_sum=1e4)
    normalized_totals = np.asarray(obj.X.sum(axis=1)).ravel()
    assert np.allclose(normalized_totals, 1e4, rtol=1e-5, atol=0.01)
    print(label, "verified normalized totals:", normalized_totals.min(), normalized_totals.max())
    sc.pp.log1p(obj)
    assert np.isfinite(obj.X.data).all()
    assert np.array_equal(np.asarray(obj.layers["counts"].sum(axis=1)).ravel(), raw_totals)
    # Invert log1p on stored nonzero entries to independently check the totals.
    check = obj.X.copy()
    check.data = np.expm1(check.data)
    assert np.allclose(np.asarray(check.sum(axis=1)).ravel(), 1e4, rtol=1e-5, atol=0.01)

# %% 4. HVGs, PCA, neighbors and UMAP
# Select 2,000 highly variable genes with experiment-aware selection (not batch correction). Use 50 PCs for diagnosis and 10 PCs for the graph, with 15 neighbors. Retain the original settings for comparability, check alternatives later.
sc.pp.highly_variable_genes(
    adata_primary,
    flavor="seurat",
    n_top_genes=2000,
    batch_key="Experiment",
    subset=False
)

print(
    adata_primary.var["highly_variable"].value_counts()
)

sc.pp.pca(
    adata_primary,
    n_comps=50,
    mask_var="highly_variable",
    svd_solver="arpack",
    random_state=42
)

pca_variance = (
    adata_primary.uns["pca"]["variance_ratio"] * 100
)

print(np.round(pca_variance[:10], 2))

sc.pl.pca(
    adata_primary,
    color=["Day", "Experiment"],
    show=False
)

plt.savefig(
    "figures/03_PCA_day_experiment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

pca_variance = (
    adata_primary.uns["pca"]["variance_ratio"] * 100
)

plt.figure(figsize=(8, 4))

plt.plot(
    np.arange(1, len(pca_variance) + 1),
    pca_variance,
    marker="o",
    markersize=4
)

plt.xlabel("Principal component")
plt.ylabel("Variance explained (%)")
plt.title("PCA scree plot")

plt.tight_layout()

plt.savefig(
    "figures/04_PCA_scree_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

for n in [2, 10, 20, 30, 50]:
    print(
        "First", n, "PCs:",
        round(pca_variance[:n].sum(), 2), "%"
    )

sc.pp.neighbors(
    adata_primary,
    n_neighbors=15,
    n_pcs=10,
    use_rep="X_pca",
    random_state=42
)

sc.tl.umap(
    adata_primary,
    min_dist=0.5,
    random_state=42
)

sc.pl.umap(
    adata_primary,
    color=[
        "Day",
        "Experiment",
        "pct_counts_mt",
        "n_genes_by_counts"
    ],
    ncols=2,
    show=False
)

plt.savefig(
    "figures/05_UMAP_overview.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

# %% 5. Clustering and composition
# Leiden finds graph communities. Cluster numbers are arbitrary; use composition and markers rather than assigning identities solely by labels.
sc.tl.leiden(
    adata_primary,
    resolution=0.5,
    flavor="igraph",
    n_iterations=2,
    directed=False,
    random_state=42,
    key_added="leiden_r05"
)

print(
    adata_primary.obs["leiden_r05"].value_counts()
)

sc.pl.umap(
    adata_primary,
    color="leiden_r05",
    legend_loc="on data",
    show=False
)

plt.savefig(
    "figures/06_Leiden_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

print(pd.crosstab(
    adata_primary.obs["leiden_r05"],
    [
        adata_primary.obs["Day"],
        adata_primary.obs["Experiment"]
    ]
))

cluster_qc = (
    adata_primary.obs
    .groupby("leiden_r05", observed=True)
    .agg(
        n_cells=("Day", "size"),
        median_counts=("total_counts", "median"),
        median_genes=("n_genes_by_counts", "median"),
        median_mt=("pct_counts_mt", "median"),
        flagged_cells=("high_mt_flag", "sum")
    )
)

print(cluster_qc)

cluster_qc.to_csv("results/02_cluster_QC.csv")

cluster_composition = pd.crosstab(
    adata_primary.obs["leiden_r05"],
    [
        adata_primary.obs["Day"],
        adata_primary.obs["Experiment"]
    ]
)

cluster_composition.to_csv(
    "results/03_cluster_composition.csv"
)

# %% 6. Marker analysis
# Inspect known neural precursor, proliferation and neuronal differentiation markers using log-normalized expression. Compare means separately by experiment. Differences are descriptive, not a formal differential-expression test.
marker_panels = {
    "Neural precursor": [
        "SOX2", "PAX6", "NES"
    ],
    "Proliferation": [
        "MKI67", "TOP2A", "CENPF", "HMGA1"
    ],
    "Neuronal differentiation": [
        "DCX", "STMN2", "TUBB3", "MAP2"
    ]
}
marker_genes = [gene for panel in marker_panels.values() for gene in panel]
for gene in marker_genes:
    assert (adata_primary.var["gene_symbol"] == gene).sum() == 1, f"Nonunique or missing marker: {gene}"
dotplot = sc.pl.dotplot(
    adata_primary,
    marker_panels,
    groupby="leiden_r05",
    gene_symbols="gene_symbol",
    use_raw=False,
    return_fig=True
)

dotplot.savefig(
    "figures/07_marker_dotplot_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

adata_primary.obs["day_experiment"] = (
    adata_primary.obs["Day"].astype(str)
    + "_Exp"
    + adata_primary.obs["Experiment"].astype(str)
)

print(
    adata_primary.obs["day_experiment"].value_counts()
)

dotplot_group = sc.pl.dotplot(
    adata_primary,
    marker_panels,
    groupby="day_experiment",
    gene_symbols="gene_symbol",
    use_raw=False,
    return_fig=True
)

dotplot_group.savefig(
    "figures/08_marker_dotplot_day_experiment.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

marker_expression = sc.get.obs_df(
    adata_primary,
    keys=marker_genes,
    gene_symbols="gene_symbol",
    use_raw=False
)

print(marker_expression.head())

marker_expression = marker_expression.join(
    adata_primary.obs[
        ["Experiment", "Day", "leiden_r05", "high_mt_flag"]
    ]
)

print(marker_expression.head())

marker_means = (
    marker_expression
    .groupby(["Experiment", "Day"], observed=True)[marker_genes]
    .mean()
)

print(marker_means.round(3))

marker_changes = (
    marker_means.xs("d7", level="Day")
    -
    marker_means.xs("d0", level="Day")
)

print(marker_changes.T.round(3))

marker_expression.to_csv(
    "results/04_cell_marker_expression.csv"
)

marker_means.to_csv(
    "results/05_marker_group_means.csv"
)

marker_changes.to_csv(
    "results/06_marker_changes.csv"
)

# %% 7. Day 7 heterogeneity and marker sensitivity
# Explore every sufficiently represented pair within each experiment. Do not assume the earlier cluster IDs persist after normalization. For marker sensitivity hold primary labels fixed, exclude flagged cells and repeat group means.
day7_markers = marker_expression.loc[marker_expression["Day"] == "d7"].copy()
day7_groups = day7_markers.groupby(["Experiment", "leiden_r05"], observed=True)
day7_cluster_means = day7_groups[marker_genes].mean()
day7_sizes = day7_groups.size().rename("n_cells")
day7_cluster_means.join(day7_sizes).to_csv("results/07_day7_cluster_marker_means.csv")
print(day7_cluster_means.join(day7_sizes).round(3))

marker_sensitivity = marker_expression.loc[~marker_expression["high_mt_flag"]].copy()
sensitivity_means = marker_sensitivity.groupby(["Experiment", "Day"], observed=True)[marker_genes].mean()
sensitivity_changes = sensitivity_means.xs("d7", level="Day") - sensitivity_means.xs("d0", level="Day")
marker_qc_comparison = pd.concat({"Primary": marker_changes.T,
                                "QC_sensitivity": sensitivity_changes.T}, axis=1)
marker_qc_comparison.to_csv("results/09_marker_QC_sensitivity.csv")
print(marker_qc_comparison.round(3))

s_day7 = marker_sensitivity.loc[marker_sensitivity["Day"] == "d7"]
s_groups = s_day7.groupby(["Experiment", "leiden_r05"], observed=True)
s_means = s_groups[marker_genes].mean()
s_sizes = s_groups.size()
# Exploratory minimum 10 cells per group in BOTH arms; cells are not independent biological replicates.
rows = []
for exp in sorted(day7_markers["Experiment"].unique()):
    eligible = sorted(c for e, c in day7_sizes.index
                      if e == exp and day7_sizes.loc[(e,c)] >= 10
                      and s_sizes.get((e,c), 0) >= 10)
    for a, b in combinations(eligible, 2):
        for gene in marker_genes:
            rows.append({"Experiment": exp, "cluster_a": a, "cluster_b": b,
                         "gene": gene,
                         "n_a": int(day7_sizes.loc[(exp,a)]),
                         "n_b": int(day7_sizes.loc[(exp,b)]),
                         "n_a_sensitivity": int(s_sizes.loc[(exp,a)]),
                         "n_b_sensitivity": int(s_sizes.loc[(exp,b)]),
                         "primary_a_minus_b": day7_cluster_means.loc[(exp,a),gene] - day7_cluster_means.loc[(exp,b),gene],
                         "sensitivity_a_minus_b": s_means.loc[(exp,a),gene] - s_means.loc[(exp,b),gene]})
contrasts = pd.DataFrame(rows, columns=["Experiment","cluster_a","cluster_b","gene","n_a","n_b",
    "n_a_sensitivity","n_b_sensitivity","primary_a_minus_b","sensitivity_a_minus_b"])
contrasts.to_csv("results/08_day7_cluster_contrasts.csv",index=False)
if not contrasts.empty:
    contrasts["comparison"] = ("Exp" + contrasts["Experiment"].astype(str) + ": C"
                               + contrasts["cluster_a"].astype(str) + " – C" + contrasts["cluster_b"].astype(str))
    plot_df = contrasts.melt(id_vars=["comparison","gene"],
                 value_vars=["primary_a_minus_b","sensitivity_a_minus_b"],
                 var_name="analysis",value_name="difference")
    fig, ax = plt.subplots(figsize=(12, max(4, 0.45*plot_df["comparison"].nunique()+3)))
    sns.scatterplot(data=plot_df, x="difference",y="gene",hue="comparison",style="analysis",ax=ax)
    ax.axvline(0,color="grey",linewidth=1)
    ax.set_xlabel("Difference in mean log-normalized expression (A minus B)")
    fig.savefig("figures/09_day7_cluster_contrasts.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

# %% 8. Reclustering after QC removal
# Recompute PCA, neighbors and Leiden on unflagged cells using primary HVGs, then compare partition agreement with ARI on the same cells.
adata_qc_sensitivity.var["highly_variable"] = (
    adata_primary.var["highly_variable"]
    .reindex(adata_qc_sensitivity.var_names)
    .to_numpy()
)

sc.pp.pca(
    adata_qc_sensitivity,
    n_comps=50,
    mask_var="highly_variable",
    svd_solver="arpack",
    random_state=42
)

sc.pp.neighbors(
    adata_qc_sensitivity,
    n_neighbors=15,
    n_pcs=10,
    use_rep="X_pca",
    random_state=42
)

sc.tl.leiden(
    adata_qc_sensitivity,
    resolution=0.5,
    flavor="igraph",
    n_iterations=2,
    directed=False,
    random_state=42,
    key_added="leiden_r05"
)

original_labels = adata_primary.obs.loc[
    adata_qc_sensitivity.obs_names,
    "leiden_r05"
]

new_labels = adata_qc_sensitivity.obs["leiden_r05"]

clustering_agreement = pd.crosstab(
    original_labels,
    new_labels,
    rownames=["Primary"],
    colnames=["Sensitivity"]
)

print(clustering_agreement)

from sklearn.metrics import adjusted_rand_score

ari = adjusted_rand_score(
    original_labels,
    new_labels
)

print("Adjusted Rand Index:", round(ari, 3))

clustering_agreement.to_csv(
    "results/11_clustering_QC_agreement.csv"
)

pd.DataFrame({
    "Cells_compared": [len(original_labels)],
    "ARI": [ari]
}).to_csv(
    "results/12_clustering_QC_ARI.csv",
    index=False
)

# %% 9. Author comparison and parameter sensitivity
# Compare published labels only for annotated Experiment 1 cells, separately by day, and vary PCs/resolution without using the original labels to train our method.
author_annotated = adata_primary.obs.loc[
    (adata_primary.obs["Experiment"] == "1")
    &
    (adata_primary.obs["Subpopulations"] != "--"),
    ["Day", "Subpopulations", "leiden_r05"]
].copy()

print(pd.crosstab(
    author_annotated["Subpopulations"],
    author_annotated["leiden_r05"]
))

author_comparison = pd.crosstab(
    author_annotated["Subpopulations"],
    author_annotated["leiden_r05"]
)

author_comparison.to_csv(
    "results/13_author_subpopulation_comparison.csv"
)
author_scores = []
for day in ["d0", "d7"]:
    day_labels = author_annotated.loc[author_annotated["Day"] == day]
    if len(day_labels) >= 2:
        score = adjusted_rand_score(day_labels["Subpopulations"],day_labels["leiden_r05"])
        author_scores.append({"Day":day,"n_cells":len(day_labels),"ARI":score})
author_ari = pd.DataFrame(author_scores)
author_ari.to_csv("results/13b_author_ARI_by_day.csv",index=False)
print(author_ari)
test_settings = [
    (5, 0.5),
    (20, 0.5),
    (10, 0.3),
    (10, 0.8)
]

parameter_results = []

baseline_labels = adata_primary.obs["leiden_r05"]

for n_pcs, resolution in test_settings:

    test_adata = adata_primary.copy()

    sc.pp.neighbors(
        test_adata,
        n_neighbors=15,
        n_pcs=n_pcs,
        use_rep="X_pca",
        random_state=42
    )

    sc.tl.leiden(
        test_adata,
        resolution=resolution,
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=42,
        key_added="test_cluster"
    )

    labels = test_adata.obs["test_cluster"]

    parameter_results.append({
        "n_pcs": n_pcs,
        "resolution": resolution,
        "n_clusters": labels.nunique(),
        "ARI_vs_primary": adjusted_rand_score(
            baseline_labels, labels
        )
    })

    del test_adata

parameter_summary = pd.DataFrame(parameter_results)

print(parameter_summary.round(3))

parameter_summary.to_csv(
    "results/14_parameter_sensitivity.csv",
    index=False
)

# %% 10. Save results and environment
# Save generated objects locally, record package versions, and produce a small text report to check before writing conclusions.
adata_primary.write_h5ad(
    "data/03_primary_analysis.h5ad"
)

adata_qc_sensitivity.write_h5ad(
    "data/04_qc_sensitivity.h5ad"
)

adata_primary.obs.to_csv(
    "results/15_final_cell_metadata.csv"
)

from importlib.metadata import version
import sys

packages = [
    "scanpy", "anndata", "numpy", "pandas",
    "scipy", "scikit-learn", "matplotlib",
    "seaborn", "igraph", "leidenalg"
]

software_versions = pd.DataFrame({
    "Package": packages,
    "Version": [version(p) for p in packages]
})

software_versions.to_csv(
    "docs/software_versions.csv",
    index=False
)

print(sys.version)
print(software_versions)
summary = [
    "CORRECTED ANALYSIS: normalize_total(target_sum=10000) then log1p",
    f"Full cells/genes: {adata.shape}",
    f"Shared time points, cells: {adata_shared.n_obs}",
    f"High-mt flags: {int(adata_shared.obs['high_mt_flag'].sum())}",
    f"Primary cells/genes: {adata_primary.shape}",
    f"Sensitivity cells/genes: {adata_qc_sensitivity.shape}",
    f"HVGs: {int(adata_primary.var['highly_variable'].sum())}",
    f"First 10 PCs explain: {pca_variance[:10].sum():.2f}%",
    "\nPrimary composition:\n" + cluster_composition.to_string(),
    "\nQC marker changes (d7 minus d0):\n" + marker_qc_comparison.round(3).to_string(),
    "\nDay 7 marker means and cell counts:\n" + day7_cluster_means.join(day7_sizes).round(3).to_string(),
    "\nQC clustering ARI: " + str(round(ari, 3)),
    "\nAuthor comparison:\n" + author_ari.round(3).to_string(index=False),
    "\nParameter sensitivity:\n" + parameter_summary.round(3).to_string(index=False),
]
report = "\n".join(summary)
Path("results/analysis_summary.txt").write_text(report + "\n")
print(report)

