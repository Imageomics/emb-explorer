# Interpreting Results

The explorer helps you look for patterns in image embeddings. A plot is a
starting point for investigation, not evidence by itself that a model has
learned a biological relationship.

## Projections and clusters

- **A 2D projection is lossy.** PCA, UMAP, and t-SNE can show different
  arrangements of the same high-dimensional embeddings. Apparent distances,
  gaps, and overlaps in a plot do not preserve every relationship in the
  original data.
- **KMeans uses the full embeddings**, not the 2D coordinates. Cluster
  membership can therefore look different from the groups visible in a
  projection. The number of clusters is a user choice, not a discovery of a
  definitive number of biological groups.
- **Coloring by metadata helps generate hypotheses.** Agreement or disagreement
  with species, genus, or other labels may reflect biology, but could also
  reflect image quality, background, sampling, or other confounding factors.
  Inspect individual records and test hypotheses with independent evidence.

Compare multiple methods, parameters, and subsets before relying on a
pattern. The [backend pipeline](BACKEND_PIPELINE.md) describes the processing
and algorithms in more detail.

## Reproducibility

For comparisons, record the dataset and filters, model, projection method,
parameters, cluster count, software versions, and selected backend. Enable
**Use fixed seed** and select a backend instead of `auto` for both projection
and clustering when repeatability matters.

Results can still differ across environments, hardware, and library versions.
In particular, cuML t-SNE is not exactly reproducible with a fixed seed; select
the `sklearn` backend when t-SNE needs to be reproducible. See
[Reproducibility in the README](https://github.com/Imageomics/emb-explorer#reproducibility)
for the project-specific details.
