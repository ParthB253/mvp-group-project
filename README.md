# Relightable Gaussian Splats without Ray Tracing

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParthB253/mvp-group-project/blob/main/project.ipynb)

## Running the project

The main entry point is [`project.ipynb`](project.ipynb). It handles setup, data preparation, training, visualisation and evaluation in a single notebook.

### 1. Set up Google Colab

1. Open [`project.ipynb` in Google Colab](https://colab.research.google.com/github/ParthB253/mvp-group-project/blob/main/project.ipynb).
2. Select **Runtime → Change runtime type** and choose a GPU runtime (e.g. L4 or A100). A CUDA-capable GPU is required for the gsplat rasterizer.
3. Edit the configuration cell at the beginning of the notebook as needed.
4. Run the cells in order, from Section 0 through Section 4. The repository-cloning cell retrieves the source modules, and the setup cells install PyCOLMAP, `gsplat==1.5.3` and TorchMetrics.

Ensure the repository clone succeeds before proceeding. If you already have a local checkout and are running Jupyter on a CUDA-enabled machine, open the notebook from the repository root and skip the Colab-specific cloning cell.

### 2. Download the datasets

The experiments use the [TensoIR synthetic dataset](https://github.com/Haian-Jin/TensoIR#dataset), which provides posed images under multiple lighting conditions, ground-truth normals and albedos.

The notebook downloads two archives automatically:

- **Section 0 – Download and extract TensoIR data:** downloads the selected scene ZIP from [Zenodo](https://zenodo.org/records/7880113), then extracts it into `data/<scene>/`.
- **Section 3 – Download and extract environment maps:** downloads the [HDR environment map archive](https://drive.google.com/file/d/10WLc4zk2idf4xGb6nPL43OXTTHvAXSR3/view) using `gdown` and extracts it into `data/envmaps/`.

If an automatic download fails, download the relevant archive manually from the links above, place it at `data/<scene>.zip` or `data/Environment_Maps.zip`, and rerun its extraction cell. Alternatively, extract the data manually into the following layout:

```text
data/
  lego/                         # or armadillo, ficus, hotdog
    transforms_train.json
    transforms_val.json
    transforms_test.json
    train_000/
      rgba.png
      rgba_sunset.png
      rgba_bridge.png
      ...
    test_000/
      albedo.png
      normal.png
      rgba_sunset.png
      ...
    ...
  envmaps/
    high_res_envmaps_2k/
      sunset.hdr
      bridge.hdr
      ...
```

The scene loader also handles ZIPs containing an additional enclosing directory (e.g. `data/lego/lego/`). Make sure all view folders are extracted, not just the three camera JSON files. If the HDR extraction cell skips an incomplete extraction, remove the stale `data/envmaps/.extracted` marker and rerun it.

Earlier notebooks and unused scripts are preserved in [`archive/`](archive/) and are not required to run `project.ipynb`.
