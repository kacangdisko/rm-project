# Experiment summary (detailed)

This document is a **detailed, code-faithful** summary of the current experiment implemented in this repo. It explains:

- **What is being compared** (representations)
- **How data is loaded and preprocessed** (including `dataset_info` for logging)
- **How each representation is produced** (PCA, AE with train/val curves, multiple MAE encoders)
- **How downstream classification is trained and evaluated** (weighted CE, val + test metrics)
- **What artifacts are saved** (`results/results_<dataset>.json` schema + figures under `outputs/<dataset>/`)
- **Important caveats** (especially `DRY_RUN`)

For installation and a user-oriented walkthrough, see [`README.md`](README.md).

---

## Research question and experimental philosophy

**Question:** If we keep the downstream classifier constant, how do different *representations* change classification performance on MedMNIST datasets?

**Core idea:** The experiment **isolates representation quality** by training the same downstream MLP classifier on top of:

- a **linear** representation (**PCA**),
- a **learned unsupervised** representation (**convolutional autoencoder**),
- **frozen pretrained** representations from **MAE-pretrained ViT encoders** (via `timm`).

The MLP head architecture and training recipe are held fixed; only the feature extractor changes.

---

## What is being compared (methods)

### PCA (linear baseline)

- **Implementation:** [`representations/pca_repr.py`](representations/pca_repr.py)
- **Input:** numpy images `(N, C, H, W)` in `float32` with values in `[0, 1]`
- **Procedure:**
  - flatten each image to `(N, C*H*W)`
  - fit PCA **on train split only**
  - transform train/val/test using the fitted PCA
- **Output:** `{"train","val","test"}` feature matrices with shape `(N_split, K)` where
  - \(K = \) `Config.PCA_N_COMPONENTS` (default **128**)
- **Timing:** returns PCA fit time and per-split transform times.

### Convolutional Autoencoder (AE, unsupervised)

- **Model:** [`models/autoencoder.py`](models/autoencoder.py)
- **Train + extract:** [`representations/ae_repr.py`](representations/ae_repr.py)

**Architecture (resolution-aware):**

The AE supports multiple input sizes, but enforces that `input_size` must be:

- divisible by 7, and
- equal to \(7 \times 2^k\) (e.g., **28**, **224**).

The encoder applies repeated blocks:

- `Conv2d(kernel=3,pad=1) -> ReLU -> MaxPool2d(2)`

The number of pooling stages is:

- `pools = log2(input_size // 7)`

The channel schedule is chosen from `[32, 64, 128, 256, 512]` up to the required depth, then the final `(C_out, 7, 7)` map is flattened and projected by:

- `Linear(out_channels * 7 * 7 -> latent_dim)`

The decoder mirrors this:

- `Linear(latent_dim -> bottleneck_channels * 7 * 7)`
- reshape to `(B, bottleneck_channels, 7, 7)`
- repeated `ConvTranspose2d(..., stride=2)` upsampling until the original spatial size
- final `Conv2d(... -> out_channels)` and `Sigmoid()` so reconstructions lie in `[0, 1]`.

**Training objective and optimizer:**

- reconstruction loss: `MSELoss(x_hat, x)`
- optimizer: Adam with `Config.AE_LR` (default **1e-3**)
- epochs: `Config.AE_EPOCHS` (default **30**)

**Representation:**

- features are the encoder latent vectors \(z\) of shape `(N, AE_LATENT_DIM)` (default **128**).

**Training history (for JSON / plots):**

- per-epoch **`train_loss`** and **`val_loss`** (plus legacy `epoch_losses` where applicable)
- wall-clock **`train_seconds`** for the full AE fit
- per-split **`extract_seconds`** when encoding train/val/test into latents (separate from training time)

### MAE-pretrained ViT encoders (frozen, via `timm`)

- **Extractor factory:** [`models/mae_encoder.py`](models/mae_encoder.py)
- **Multi-model extraction:** [`representations/mae_repr.py`](representations/mae_repr.py)

**Default model set** (`Config.MAE_MODEL_NAMES` in [`configs/config.py`](configs/config.py)):

- `vit_base_patch16_224.mae`
- `vit_large_patch16_224.mae`
- `vit_huge_patch14_224.mae`

**Input requirements:**

- numpy float32 `(N, C, 224, 224)` in `[0, 1]`
- `C` in `{1, 3}`
- if `C==1`, it repeats channels to 3 (grayscale → 3ch) before forwarding.

**Feature definition (CLS):**

- loads `timm.create_model(name, pretrained=True, num_classes=0)`
- freezes all parameters (`requires_grad=False`)
- uses `model.forward_features(xt)`
  - if output is `(B, T, D)`, returns CLS: `feats[:, 0, :]`
  - if output is `(B, D)`, uses that directly
- output is `(N, D)` float32 where `D` depends on the model family (commonly 768/1024/1280 for base/large/huge).

---

## Datasets, preprocessing, and splits

### Supported datasets

`load_medmnist` supports (explicit mapping in code):

- `dermamnist`, `pathmnist`, `retinamnist`, `pneumoniamnist`

See [`data/dataset.py`](data/dataset.py).

### Resolution and normalization

Images are requested from MedMNIST using `size=Config.DATASET_SIZE` (default **224**). Each image is converted to a float tensor with:

- scaling to `[0,1]` by dividing by `255.0`
- layout conversion `HWC -> CHW`

### What the loader returns

`load_medmnist(...)` returns a `DatasetBundle`:

- `bundle.loaders`: **images-only** DataLoaders for AE (`"train"`, `"val"`, `"test"`), yielding tensors `(B,C,H,W)`
- `bundle.arrays`: numpy `(x_img, y)` for each split, where `x_img` is `(N,C,H,W)` and `y` is `(N,)`
- `bundle.dataset_info`: metadata dict used in the results JSON — `num_classes`, `class_names` (from MedMNIST `INFO` when available, else `null`), `split_sizes`, and `class_distribution` per split with **string** class indices as keys

### DRY_RUN caveat (very important)

If `Config.DRY_RUN=True`, the loader subsamples by taking the **first indices**, not a stratified sample:

- train: first **200**
- val: first **50**
- test: first **50**

This makes runs fast for debugging, but the subset can be **highly imbalanced** and **not representative**, so results can look “odd” and have high variance.

---

## Downstream classifier (shared MLP)

### Architecture

Defined in [`models/classifier.py`](models/classifier.py) as `MLPClassifier`:

- hidden widths: `Config.MLP_HIDDEN_DIMS` (default `[256, 128]`)
- per hidden layer: `Linear -> BatchNorm1d -> ReLU -> Dropout(p=Config.MLP_DROPOUT)` (default **0.3**)
- output: `Linear -> logits(num_classes)`

### Training

Implemented in `train_mlp(...)`:

- optimizer: Adam (`Config.MLP_LR`, default **1e-3**)
- epochs: `Config.MLP_EPOCHS` (default **50**)
- batch size: `Config.BATCH_SIZE` (default **64**)
- device: `Config.DEVICE`

**History returned for logging / JSON:**

- per-epoch `train_loss`, `val_loss`, `train_acc`, `val_acc`
- total **`train_seconds`**
- **`class_weights`**: the same balanced weight vector passed into `CrossEntropyLoss`, with **string** keys per class index (for JSON compatibility)

### Class imbalance handling

The loss is weighted cross entropy:

- class weights are computed from training labels using `compute_class_weight(class_weight=\"balanced\", ...)`
- passed to `nn.CrossEntropyLoss(weight=weight_t)`

---

## Evaluation and reporting

### Metrics

Computed by [`utils/metrics.py`](utils/metrics.py):

- `compute_metrics(...)` on a single split: accuracy, macro F1, per-class accuracy
- `compute_metrics_val_test(...)`: convenience wrapper so each method gets **both** validation and test metrics in one structure (used when assembling the results JSON)

### Notebook-level reporting

The per-dataset notebooks additionally produce:

- `classification_report` (precision/recall/F1 per class)
- confusion matrices
- `print_metrics_table(...)` summaries across methods

The saved JSON stores metrics under **`metrics[method_key]["val"]`** and **`metrics[method_key]["test"]`**, each with `accuracy`, `macro_f1`, and `per_class_acc` (class indices as **strings** in `per_class_acc`). Method keys are `pca`, `ae`, and `mae:<timm_model_name>` for each MAE backbone.

---

## Visualizations and artifacts

Plot helpers live in [`utils/visualization.py`](utils/visualization.py) and notebooks save figures including:

- AE reconstructions (`plot_reconstruction_samples`)
- MLP curves (loss + accuracy) per representation (`plot_training_curves`)
- per-epoch wall-clock bars (`plot_epoch_times`)
- t-SNE embeddings across methods (`plot_tsne`)
- final comparison bars for accuracy + macro F1 (`plot_final_comparison`)

Outputs are written to:

- `outputs/<dataset_name>/` (figures)
- `results/results_<dataset_name>.json` (structured metrics + config snapshot)

JSON assembly and saving use [`utils/io.py`](utils/io.py): `build_results_payload(...)`, `save_results(...)`, and `collect_environment()`.

### Comprehensive results JSON (schema)

The file is pretty-printed JSON (`sort_keys=True`). Top-level keys:

| Key | Role |
|-----|------|
| `dataset` | Lowercase dataset id (e.g. `dermamnist`) |
| `dataset_size` | Image side length (default **224**) |
| `dry_run`, `seed` | Run flags |
| `config` | **Logging subset** of hyperparameters (not every `Config` field): `pca_n_components`, `ae_latent_dim`, `ae_epochs`, `ae_lr`, `mlp_hidden_dims`, `mlp_epochs`, `mlp_lr`, `mlp_dropout`, `batch_size`, `mae_model_names`, `device` |
| `dataset_info` | From `DatasetBundle.dataset_info` (see above) |
| `class_weights` | Balanced CE weights used by the MLP (string keys) |
| `metrics` | Per-method val + test blocks |
| `training_curves` | Nested dict: `ae` with `train_loss` / `val_loss` lists; per MLP method with `train_loss`, `val_loss`, `train_acc`, `val_acc` |
| `times` | PCA, AE (train + per-split extract), MAE (per model × split), MLP `train_seconds` per method — exact nesting matches notebook assembly |
| `environment` | `python_version`, `torch_version`, `timm_version`, `medmnist_version`, `cuda_version` |

`Config.to_dict()` in [`configs/config.py`](configs/config.py) serializes the full dataclass for notebook code; `build_results_payload` maps the fields it needs into the normalized `config` object inside the JSON.

---

## Orchestration: notebooks

- [`train.ipynb`](train.ipynb): multi-dataset driver notebook
- `train_dermamnist.ipynb`, `train_pathmnist.ipynb`, `train_retinamnist.ipynb`, `train_pneumoniamnist.ipynb`: one notebook per dataset

All notebooks follow the same high-level steps:

1. load data
2. extract PCA / AE / MAE features
3. train MLP heads on each representation
4. evaluate and visualize
5. save results JSON and plots

---

## Reproducibility

`set_global_seed(seed)` in [`configs/config.py`](configs/config.py) seeds:

- Python `random`
- numpy
- torch CPU and CUDA

and configures cuDNN determinism settings.

---

## Automated tests

A pytest suite under `tests/` guards dataset shapes, AE/PCA/MAE APIs, the MLP training loop, plotting, and I/O. [`tests/test_multidataset_extras.py`](tests/test_multidataset_extras.py) covers `collect_environment`, `build_results_payload` / `save_results`, and weighted CE behavior. Run from `project/`: `pytest tests/ -v` (see [`README.md`](README.md)).

---

## One-line takeaway

**Same MLP head, different representations** — PCA vs trained conv AE vs multiple frozen MAE-ViT encoders — on MedMNIST datasets at 224×224, with class-imbalance-aware training and per-dataset JSON + visualization artifacts.

---

## Hyperparameters (current defaults)

This section lists the **current default hyperparameters** (the `Config` dataclass in [`configs/config.py`](configs/config.py)). Notebooks can override any of these when constructing `Config(...)`.

### Dataset + run control

- **`DATASET_NAME`**: `"retinamnist"`  
  Dataset identifier used by `load_medmnist` (`dermamnist`, `pathmnist`, `retinamnist`, `pneumoniamnist`).
- **`DATASET_SIZE`**: `224`  
  Target MedMNIST resolution (the loader requests `size=224` and outputs `(C,224,224)` tensors).
- **`RESULTS_DIR`**: `"results"`  
  Default directory name for results artifacts.
- **`DRY_RUN`**: `False`  
  If `True`, subsamples **first** 200/50/50 examples (train/val/test).
- **`SEED`**: `42`  
  Used by `set_global_seed` (python/numpy/torch + cuDNN determinism settings).
- **`BATCH_SIZE`**: `64`  
  Used for AE loaders and MLP loaders, and indirectly affects MAE extraction batch slicing defaults in notebooks.

### PCA

- **`PCA_N_COMPONENTS`**: `128`  
  Output dimension for PCA features.

### Autoencoder (AE)

- **`AE_EPOCHS`**: `30`
- **`AE_LR`**: `1e-3`
- **`AE_LATENT_DIM`**: `128`  
  Size of the encoder latent vector \(z\).

### Downstream MLP classifier

- **`MLP_HIDDEN_DIMS`**: `[256, 128]`  
  Hidden widths; each block is `Linear → BatchNorm1d → ReLU → Dropout(MLP_DROPOUT)`.
- **`MLP_DROPOUT`**: `0.3`  
  Dropout probability after each hidden ReLU (before the final linear layer).
- **`MLP_EPOCHS`**: `50`
- **`MLP_LR`**: `1e-3`

### Config serialization

- **`Config.to_dict()`** returns all dataclass fields as a plain `dict` (useful for notebooks and debugging). The results JSON’s inner `config` object is the smaller, snake_case subset produced by `build_results_payload` (see table above).

### MAE / ViT feature extraction (timm)

- **`MAE_MODEL_NAME`**: `"vit_base_patch16_224"`  
  Single-model default (legacy / convenience).
- **`MAE_MODEL_NAMES`**:
  - `"vit_base_patch16_224.mae"`
  - `"vit_large_patch16_224.mae"`
  - `"vit_huge_patch14_224.mae"`  
  The per-dataset notebooks typically evaluate all of these.

### Device

- **`DEVICE`**: `"cuda"` if available else `"cpu"`  
  Used for AE training, MAE feature extraction, and MLP training.
