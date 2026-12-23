---
hide:
  - toc
---

# Image Embedding Explorer

[![DOI: 10.5281/zenodo.18841337](https://zenodo.org/badge/1001126795.svg)](https://doi.org/10.5281/zenodo.18841337)

## About

Image Embedding Explorer is an interactive tool for visualizing and clustering
image embeddings. Embeddings are numerical representations of images produced
by a model; the explorer helps researchers investigate patterns in those
representations.

## Choose your data

- **Your images:** Use **Embed & Explore** to generate embeddings from an image
  folder with a pretrained model.
- **Precomputed embeddings:** Use **Precalculated Embeddings Explorer** to
  load Parquet data. The repository includes a sample dataset to try.

Both apps run on a CPU; GPU acceleration is optional.

## Explore and compare

- Project embeddings into two dimensions using PCA, t-SNE, or UMAP.
- Group similar embeddings with KMeans and compare different cluster counts.
- Select points to inspect records and, when available, explore metadata and
  taxonomic groups.

## Interpreting the results

Projections and clusters can suggest patterns, but they do not prove a
biological relationship. Compare methods and inspect the underlying records;
see [Interpreting Results](interpreting-results.md) for limitations and
reproducibility guidance.
