---
hide:
  - toc
---

<div class="home-hero" markdown="1">

<p class="home-eyebrow">Explore image embeddings</p>

# Image Embedding Explorer

Image Embedding Explorer is an interactive tool for visualizing and clustering
image embeddings. Embeddings are numerical representations of images produced
by a model; the explorer helps researchers investigate patterns in those
representations.

[Get started](getting-started.md){ .home-button }
[Follow the finch tutorial](tutorials/image-embedding-explorer.md){ .home-text-link }

<a class="doi-badge" href="https://doi.org/10.5281/zenodo.18841337">
  <span class="doi-badge__label">DOI</span>
  <span>10.5281/zenodo.18841337</span>
</a>

</div>

## Start with your data

Choose the workflow that fits your starting point. Both apps run on a CPU;
GPU acceleration is optional.

<div class="home-cards" markdown="1">

<div class="home-card" markdown="1">

### Your images

Use **Embed & Explore** to generate embeddings from an image folder with a
pretrained model.

[Explore your own images](getting-started.md#explore-your-own-images)

</div>

<div class="home-card" markdown="1">

### Precomputed embeddings

Use **Precalculated Embeddings Explorer** to load Parquet data, or try the
included sample dataset.

[Explore the example](getting-started.md#explore-the-included-example)

</div>

</div>

## Explore and compare

Project embeddings into two dimensions with PCA, t-SNE, or UMAP. Use KMeans
to compare clusters, and select points to inspect records and available
metadata or taxonomic groups.

<figure class="home-figure" markdown="1">
![A two-dimensional projection of finch embeddings, colored by species](assets/finches/color_by_species.png)
<figcaption>Explore a biological example in the <a href="tutorials/image-embedding-explorer/">finch tutorial</a>.</figcaption>
</figure>

## Interpreting the results

Projections and clusters can suggest patterns, but they do not prove a
biological relationship. Compare methods and inspect the underlying records;
see [Interpreting Results](interpreting-results.md) for limitations and
reproducibility guidance.
