# Single-cell transcriptomic analysis of early neural differentiation

## Research question

Can transcriptional changes during early neural differentiation be identified consistently across two experiments, and can neuronal differentiation-associated cellular heterogeneity be detected at day 7?

## Dataset

Public single-cell RNA-seq dataset GSE102066, examining human embryonic stem cell-derived neural precursors during differentiation.

- Original dataset: 781 cells and 13,786 genes
- Shared developmental time points: day 0 and day 7
- Primary analysis: 328 cells and 13,773 genes
- QC sensitivity analysis: 315 cells
- Highly variable genes: 2,000

Data source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE102066

Original study: https://pmc.ncbi.nlm.nih.gov/articles/PMC5668937/

## Analysis workflow

1. Data acquisition and validation
2. Metadata extraction and AnnData construction
3. Cell-level quality control
4. Mitochondrial expression assessment
5. Gene filtering
6. Library-size normalization and log transformation
7. Experiment-aware highly variable gene selection
8. PCA and nearest-neighbor graph construction
9. UMAP and Leiden clustering
10. Biological marker characterization
11. QC and clustering parameter sensitivity analyses
12. Comparison with published subpopulation annotations

## Key findings

- Developmental time points showed substantial transcriptional separation.
- Neuronal differentiation-associated markers DCX, STMN2 and MAP2 increased from day 0 to day 7 in both experiments.
- Proliferation-associated markers remained expressed, suggesting heterogeneous early differentiation states.
- A day 7-enriched cluster exhibited relatively high neuronal marker expression in both experiments.
- Clustering remained stable after exclusion of cells flagged for high mitochondrial expression (ARI = 0.959).
- Alternative clustering parameters produced ARI values between 0.850 and 0.924.
- Agreement with published subpopulations was stronger at day 7 (ARI = 0.764) than at day 0 (ARI = 0).

## Selected visualizations

### Developmental and experimental variability

![UMAP overview](figures/05_UMAP_overview.png)

### Cellular heterogeneity

![Leiden clusters](figures/06_Leiden_clusters.png)

### Biological marker expression

![Marker expression](figures/08_marker_dotplot_day_experiment.png)

## Limitations

Substantial experiment-associated variability persisted.
Experiment-aware feature selection does not constitute batch correction.

The limited number of experiments and small sizes of some cellular subpopulations restrict biological inference.

Marker comparisons are descriptive and do not constitute formal differential expression testing. Clustering stability does not independently establish biological validity or lineage relationships.

## Repository structure

- scripts/: executable analysis pipeline
- figures/: generated visualizations
- results/: quantitative analysis outputs
- docs/: methodological audit and software versions
- 01_analysis.ipynb: structured analysis notebook

## Reproducing the analysis

Download the GSE102066 supplementary raw count matrix into the data/ directory.

Use the Python environment documented in docs/software_versions.csv.

Run from the repository root:

    python scripts/run_analysis.py

Raw data and intermediate AnnData files are excluded from version control.

## Tools

Python, Scanpy, AnnData, NumPy, pandas, SciPy,
scikit-learn, Matplotlib, Seaborn and Leiden clustering.

