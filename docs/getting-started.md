# Getting Started

Use the explorer in two ways:

- **Precalculated Embeddings Explorer:** Explore embeddings already stored in
  Parquet. Start with the example below or bring your own
  [compatible data](DATA_FORMAT.md).
- **Embed & Explore:** Generate embeddings from a folder of images, then
  project and cluster them. See [Explore your own images](#explore-your-own-images).

## Install

You need Git and Python 3.10–3.13. A GPU is optional; the example below runs
on a CPU. From a terminal, clone the repository and install the app:

```bash
git clone https://github.com/Imageomics/emb-explorer.git
cd emb-explorer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, use `python -m venv .venv` and activate the environment with
`.venv\Scripts\activate` in Command Prompt or `.venv\Scripts\Activate.ps1` in
PowerShell. Then run the same `python -m pip install -e .` command.

Run the following commands from the repository directory with the environment
activated. See the [README installation instructions](https://github.com/Imageomics/emb-explorer#installation)
for `uv` and optional GPU installation.

## Explore the included example

1. Launch the Precalculated Embeddings Explorer:

    ```bash
    streamlit run apps/precalculated/app.py
    ```

2. Open the local URL printed in the terminal if the browser does not open
   automatically.
3. Under **Load Parquet**, enter `data/example_1k.parquet` and select
   **Load File**. The app should report 1,030 records.
4. Open **Project to 2D**, select **PCA**, and select **Project to 2D**.
   The scatter plot shows one point per record.
5. Use **Color by** to select a metadata column such as `kingdom`, or click a
   point to inspect its details. Image previews depend on accessible URLs in
   the metadata; the image files are not included in the example.
6. To compare groups, open **KMeans Clustering**, choose a cluster count,
   select **Run KMeans**, and choose the resulting KMeans entry under
   **Color by**.

The sample contains BioCLIP 2 embeddings and metadata from TreeOfLife-200M.
It is not the finch dataset used in the workshop, so its labels and results
will differ. See the [workshop tutorial](tutorials/image-embedding-explorer.md)
for the finch walkthrough and dataset availability.

## Explore your own images

1. Launch the other app:

    ```bash
    streamlit run apps/embed_explore/app.py
    ```

2. Under **Embed**, enter the path to a folder of images on the machine
   running the app. Select a model and choose **Run Embedding**. The app
   generates an embedding for each readable image; model weights may need
   to be downloaded on first use.
3. Under **Project to 2D**, select a projection method and run it. Then use
   **KMeans Clustering** if you want to compare clusters.

The folder path is not a browser upload: for a remote session, the images
must be accessible on the remote machine. Start with a small folder when
trying the workflow for the first time.

## Troubleshooting

| Problem | What to check |
|---|---|
| Installation fails | Check `python --version` in the activated environment and use Python 3.10–3.13. Check the terminal output for the package that failed. |
| App or example file cannot be found | Run the commands from the cloned repository directory. Check that the virtual environment is activated and that `data/example_1k.parquet` exists. |
| Your Parquet file fails to load | Check the path and the required `uuid` and `emb` columns. Vectors must have consistent dimensions; see the [data format](DATA_FORMAT.md). |
| Projection is slow or memory is exhausted | Try PCA first, filter to fewer records, or select `sklearn` under **Backend**. GPU acceleration is optional. |
| An image preview is missing | The sample includes metadata, not image files. Check that an image URL is present and accessible; see [Data Format](DATA_FORMAT.md). |
| A remote app is not reachable | Use the server's proxy or an SSH tunnel instead of assuming its `localhost` is your own. See [Remote HPC Usage](https://github.com/Imageomics/emb-explorer#remote-hpc-usage) or the [CyVerse setup](tutorials/image-embedding-explorer.md#setup). |

For more detail, see the [tutorial troubleshooting table](tutorials/image-embedding-explorer.md#troubleshooting)
and [backend logging guide](BACKEND_PIPELINE.md#logging). If you need help,
include the relevant error and environment details in a
[GitHub issue](https://github.com/Imageomics/emb-explorer/issues), but do not
include access tokens or private data.

## Next steps

- Learn what plots and clusters can—and cannot—show in
  [Interpreting Results](interpreting-results.md).
- Prepare your own Parquet file using the [data format guide](DATA_FORMAT.md).
- Follow the [finch tutorial](tutorials/image-embedding-explorer.md) for a
  biological example.
