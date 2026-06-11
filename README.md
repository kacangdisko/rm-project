# A Classifier-Controlled Study of Richer Visual Representations for MedMNIST Classification

A controlled comparison of three visual-representation families — **PCA**, a **convolutional autoencoder (CAE)**, and **frozen MAE-pretrained Vision Transformers** — for medical image classification. Every representation is evaluated with the **same downstream MLP classifier** (architecture + training recipe held fixed) so that performance differences are attributable to the representation rather than the classifier. Experiments cover four **MedMNIST v2** datasets at **224×224**, with class-imbalance-aware training. Each run writes a comprehensive JSON artifact plus figures.

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-EE4C2C?logo=pytorch&logoColor=white)
[![Tests: pytest](https://img.shields.io/badge/tests-86%20passing-0A9EDC?logo=pytest&logoColor=white)](./tests)

---

## Authors

Alif Akbar Hafiz · Dzaky Rizha Anargya · Randy Salim · Bakti Amirul Jabar · Rico Halim

*Computer Science Department, School of Computer Science, Bina Nusantara University, Jakarta, Indonesia.* Conducted as a Research Methods project.

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Methods](#methods)
- [Datasets](#datasets)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results Artifacts](#results-artifacts)
- [Reproducibility](#reproducibility)
- [Testing](#testing)
- [Requirements](#requirements)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Overview

Medical image classification is often constrained by limited labeled data. Under these conditions, the quality of the **visual representation** fed to a classifier matters a great deal. This project asks a focused question:

> **If the downstream classifier is held constant, do *richer* representations (higher dimensionality, greater encoder complexity) always improve medical image classification?**

To answer it cleanly, the same two-hidden-layer MLP head — same architecture, optimizer, loss, and epoch budget — is trained separately on features from each representation family:

- **PCA** — a classical linear baseline (fit on training pixels only).
- **Convolutional Autoencoder (CAE)** — a nonlinear, reconstruction-trained encoder learned from scratch on each dataset.
- **Frozen MAE-ViT** — Vision Transformers (Base / Large / Huge) pretrained with masked autoencoding on ImageNet-1K, used as frozen feature extractors via [`timm`](https://github.com/huggingface/pytorch-image-models).

Keeping the MAE-ViT encoders frozen and the MLP head fixed isolates **representation quality** rather than classifier capacity or task-specific fine-tuning.

---

## Key Results

Test-set accuracy and macro-F1 across the four datasets. **Bold** marks the best result per column. (Full per-class breakdowns, timings, and discussion are in the paper; the numbers below are reproduced from the shipped run artifacts in [`results/3_results_final/`](results/3_results_final).)

**DermaMNIST (7-class) and PathMNIST (9-class)**

| Method        | Derma Acc  | Derma F1   | Path Acc   | Path F1    |
|---------------|------------|------------|------------|------------|
| PCA + MLP     | 0.6369     | 0.4767     | 0.6852     | 0.6246     |
| CAE + MLP     | 0.6334     | 0.4525     | 0.7430     | 0.6914     |
| ViT-B + MLP   | 0.7292     | 0.5771     | 0.9375     | 0.9141     |
| ViT-L + MLP   | **0.7895** | **0.6889** | **0.9386** | 0.9182     |
| ViT-H + MLP   | 0.7337     | 0.5192     | 0.9366     | **0.9218** |

**PneumoniaMNIST (2-class) and RetinaMNIST (5-class)**

| Method        | Pneu. Acc  | Pneu. F1   | Ret. Acc   | Ret. F1    |
|---------------|------------|------------|------------|------------|
| PCA + MLP     | 0.8654     | 0.8459     | 0.4775     | 0.3472     |
| CAE + MLP     | 0.8814     | 0.8653     | 0.4275     | 0.3237     |
| ViT-B + MLP   | 0.8558     | 0.8292     | **0.5575** | **0.4028** |
| ViT-L + MLP   | 0.8878     | 0.8712     | 0.4875     | 0.3863     |
| ViT-H + MLP   | **0.9087** | **0.8969** | 0.4325     | 0.3553     |

**Takeaways**

- **MAE-ViT features transfer strongly to complex multi-class tasks** (DermaMNIST, PathMNIST), clearly beating PCA and CAE.
- **Richer is not universally better.** On the binary PneumoniaMNIST, PCA and CAE both outperform ViT-B, and on RetinaMNIST the smallest ViT-B beats the larger variants.
- **MAE-ViT scaling is non-monotonic** under frozen evaluation: ViT-L wins DermaMNIST/PathMNIST accuracy, ViT-H wins PneumoniaMNIST, ViT-B wins RetinaMNIST.
- **RetinaMNIST stays hard for everyone** (best accuracy 0.5575), pointing to small data, fine-grained ordinal labels, and domain mismatch rather than representation richness alone.

---

## Methods

Representations differ in linearity, source of supervision, and whether external pretrained knowledge is used. Feature dimensions follow the defaults in [`configs/config.py`](configs/config.py).

| Method | Type | Pretrained | Feature Dim | Training on target data |
|--------|------|------------|-------------|--------------------------|
| **PCA** | Linear projection | No | `PCA_N_COMPONENTS` (128) | Fit on train-split pixels only |
| **CAE** | Conv encoder–decoder (MSE reconstruction) | No | `AE_LATENT_DIM` (128) | Trained from scratch per dataset |
| **MAE-ViT** | Frozen MAE-pretrained ViT (timm) | Yes (ImageNet-1K) | 768 / 1024 / 1280 (B / L / H) | Encoder frozen; only MLP trained |

**CAE architecture** ([`models/autoencoder.py`](models/autoencoder.py)): resolution-aware encoder of `Conv2d(3×3) → ReLU → MaxPool(2)` blocks with channel schedule `[32, 64, 128, 256, 512]`, pooling down to `7×7`, then a linear projection to the 128-d latent. The decoder mirrors this with transposed convolutions and a final `Sigmoid` (reconstructions in `[0, 1]`). Trained with MSE for 30 epochs.

**MAE-ViT extraction** ([`models/mae_encoder.py`](models/mae_encoder.py)): loads `timm.create_model(name, pretrained=True, num_classes=0)`, freezes all parameters, runs `forward_features`, and takes the final-layer **CLS token** as the image representation. Grayscale inputs are replicated to 3 channels.

**Shared MLP classifier** ([`models/classifier.py`](models/classifier.py)): hidden widths `[256, 128]`; each block is `Linear → BatchNorm1d → ReLU → Dropout(0.3)`, followed by a linear layer to `num_classes`. Trained with **Adam** and **class-weighted cross-entropy** (balanced weights from training-label frequencies) for 50 epochs. `num_classes` is inferred per dataset.

---

## Datasets

All four are **MedMNIST v2** datasets requested at **224×224**, using the official train/val/test splits without modification ([`data/dataset.py`](data/dataset.py) → `load_medmnist`). Images are scaled to `[0, 1]`; grayscale is replicated to 3 channels for ViT extraction.

| Dataset | Modality | Classes | Train / Val / Test |
|---------|----------|---------|--------------------|
| DermaMNIST | Dermatoscopy | 7 | 7,007 / 1,003 / 2,005 |
| PathMNIST | Colorectal histology | 9 | 89,996 / 10,004 / 7,180 |
| PneumoniaMNIST | Chest X-ray | 2 | 4,708 / 524 / 624 |
| RetinaMNIST | Fundus photography | 5 | 1,080 / 120 / 400 |

The first run downloads MedMNIST into `data_cache/` (gitignored) and requires network access.

---

## Repository Structure

```text
.
├── configs/
│   └── config.py               # Config dataclass, to_dict(), set_global_seed()
├── data/
│   └── dataset.py              # MedMNIST loaders (224); numpy arrays + image-only AE loaders; dataset_info
├── models/
│   ├── autoencoder.py          # Conv AE (resolution-aware, 1/3 channels), MSE reconstruction
│   ├── mae_encoder.py          # Frozen timm ViT/MAE CLS-token feature extractor
│   └── classifier.py           # MLP + weighted CE + train_mlp (curves, timings, class weights)
├── representations/
│   ├── pca_repr.py             # PCA fit (train only) + transform + timings
│   ├── ae_repr.py              # AE train + latent extraction + train/val curves + timings
│   └── mae_repr.py             # Single- and multi-model MAE feature extraction
├── utils/
│   ├── metrics.py              # accuracy, macro-F1, per-class acc; val+test helper; metrics table
│   ├── visualization.py        # curves, reconstructions, t-SNE, comparison bars
│   ├── io.py                   # save_json, collect_environment, build_results_payload, save_results
│   └── timer.py                # wall-clock Timer + log_time
├── tests/                      # pytest suite (see Testing)
├── results/
│   └── 3_results_final/        # Shipped final-run artifacts: results_<dataset>.json,
│                               #   executed notebooks, and figure archives
├── train_dermamnist.ipynb      # One full pipeline per dataset:
├── train_pathmnist.ipynb       #   load → PCA/CAE/MAE features → train MLPs →
├── train_pneumoniamnist.ipynb  #   evaluate → visualize → save results JSON
├── train_retinamnist.ipynb
├── experiment_summary.md       # Detailed, code-faithful walkthrough of the pipeline
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── LICENSE
└── SECURITY.md
```

---

## Installation

### Local setup

```bash
git clone https://github.com/kacangdisko/rm-project.git
cd rm-project

python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional, to run the test suite:
python -m pip install -r requirements-dev.txt
```

Python **3.8+** is recommended (matches modern PyTorch / scientific-stack wheels). A GPU is strongly recommended for full runs (224² images × multiple ViT encoders); CPU works but is slow.

### Google Colab

1. Open any per-dataset notebook (e.g. `train_dermamnist.ipynb`) in Colab.
2. Get the code into the session by either cloning the repo into `/content/` or mounting Google Drive, then add the repo folder to `sys.path` (Section 0 of each notebook shows the pattern).
3. Run the dependency install in **Section 0**:

```python
!pip -q install medmnist timm umap-learn ipywidgets seaborn tqdm scikit-learn
```

MedMNIST downloads to `data_cache/` the first time it is invoked.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kacangdisko/rm-project/blob/main/train_dermamnist.ipynb)

---

## Usage

Each dataset has its own notebook that runs the complete pipeline end to end (Sections 0–7): setup → config → data loading → representation extraction (PCA, CAE, all MAE-ViT models) → MLP training → evaluation → visualizations → save results JSON.

### Quick sanity check (dry run)

In the notebook's **Config** cell, `DRY_RUN` is set to `True` by default. This subsamples to **200 / 50 / 50** train/val/test using the **first indices** of each split — fast enough to verify imports, feature extraction, MLP training, figures, and JSON saving.

> The dry-run subset is **not stratified**, so it can be highly imbalanced and its metrics are not meaningful. Use it only to confirm the pipeline runs.

### Full training

In the same **Config** cell, set:

```python
DRY_RUN = False
```

This uses the full official splits and all three MAE-ViT encoders. Expect substantially longer runtimes; a GPU is recommended.

### Outputs of a run

- **Figures** → `outputs/<dataset>/` (sample grids, confusion matrices, MLP/AE curves, epoch-time bars, t-SNE, final comparison charts).
- **Comprehensive JSON** → `results/results_<dataset>.json`.

Both `outputs/` and `data_cache/` are gitignored. The committed reference run lives under `results/3_results_final/`.

---

## Configuration

All hyperparameters live in the frozen `Config` dataclass in [`configs/config.py`](configs/config.py); `Config.to_dict()` provides a full snapshot. Notebooks override fields by constructing `Config(...)`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DATASET_NAME` | `"retinamnist"` | One of `dermamnist`, `pathmnist`, `pneumoniamnist`, `retinamnist`. |
| `DATASET_SIZE` | `224` | MedMNIST image resolution. |
| `DRY_RUN` | `False`* | Subsample to first 200/50/50. *Notebooks set this to `True` in the Config cell.* |
| `SEED` | `42` | Global seed (Python / NumPy / Torch + cuDNN determinism). |
| `BATCH_SIZE` | `64` | AE and MLP batch size. |
| `PCA_N_COMPONENTS` | `128` | PCA output dimension. |
| `AE_LATENT_DIM` | `128` | CAE latent dimension. |
| `AE_EPOCHS` / `AE_LR` | `30` / `1e-3` | CAE training epochs / Adam LR. |
| `MLP_HIDDEN_DIMS` | `[256, 128]` | MLP hidden widths. |
| `MLP_DROPOUT` | `0.3` | Dropout after each hidden ReLU. |
| `MLP_EPOCHS` / `MLP_LR` | `50` / `1e-3` | MLP epochs / Adam LR. |
| `MAE_MODEL_NAMES` | base / large / huge `.mae` | timm ViT encoders compared in the notebooks. |
| `DEVICE` | `cuda` if available else `cpu` | Training / inference device. |

---

## Results Artifacts

Each per-dataset run produces one pretty-printed JSON file (`sort_keys=True`) assembled by [`utils/io.py`](utils/io.py) (`build_results_payload`, `save_results`, `collect_environment`). Top-level keys:

| Key | Contents |
|-----|----------|
| `dataset`, `dataset_size`, `dry_run`, `seed` | Run identity and flags. |
| `config` | Logged hyperparameter subset (PCA / AE / MLP settings, batch size, MAE model names, device). |
| `dataset_info` | `num_classes`, `class_names` (or `null`), `split_sizes`, `class_distribution` (string class keys). |
| `class_weights` | Balanced cross-entropy weights used by the MLP (string keys). |
| `metrics` | Per method (`pca`, `ae`, `mae:<model>`) with `val` and `test` blocks: `accuracy`, `macro_f1`, `per_class_acc`. |
| `training_curves` | AE `train_loss`/`val_loss`; per-method MLP `train_loss`, `val_loss`, `train_acc`, `val_acc`. |
| `times` | PCA fit/transform, AE train + per-split extract, MAE per-model per-split extract, MLP `train_seconds`. |
| `environment` | Python / Torch / timm / medmnist versions and CUDA (or `cpu`). |

The committed reference run is in [`results/3_results_final/`](results/3_results_final): the four `results_<dataset>.json` files, the executed notebooks (`train_<dataset>_3.ipynb`), and per-dataset figure archives. For a full code-level walkthrough see [`experiment_summary.md`](experiment_summary.md).

---

## Reproducibility

`set_global_seed(42)` ([`configs/config.py`](configs/config.py)) seeds Python `random`, NumPy, and Torch (CPU + CUDA) and enables cuDNN determinism. PCA is fit on the training split only (no leakage), MAE-ViT encoders are frozen, and the MLP recipe is identical across representations. The reference results were produced with `seed = 42` on an NVIDIA G4 GPU. Note that the study reports a single seed; multi-seed evaluation is left to future work.

---

## Testing

A pytest suite (**86 tests across 10 modules**) guards dataset shapes, the representation APIs, the MLP training loop, metrics, plotting, and I/O. Tests run **offline on CPU** — pretrained ViT loading is mocked, so no checkpoints are downloaded.

```bash
pip install -r requirements-dev.txt

pytest tests/ -v            # run everything (from the repo root)
pytest tests/test_classifier.py -v   # run one module
pytest tests/ --co -q       # collect without executing
```

| Test module | Covers |
|-------------|--------|
| `test_dataset.py` | Dry-run sizes, shapes, loaders, normalization, NaN checks |
| `test_autoencoder.py` | Encoder/decoder shapes, Sigmoid bounds, gradient flow |
| `test_classifier.py` | MLP logits, `train_epoch`/`evaluate`, `train_mlp` history contract |
| `test_pca_repr.py` | PCA API, leakage-free fitting, timings |
| `test_ae_repr.py` | AE feature shapes and history keys |
| `test_mae_repr.py` | MAE wrappers with mocked pretrained loading |
| `test_metrics.py` | Agreement with sklearn on controlled splits |
| `test_multidataset_extras.py` | JSON I/O, weighted CE, environment dict |
| `test_timer.py` | Timer behavior and `log_time` formatting |
| `test_visualization.py` | Figures save correctly under the `Agg` backend |

Configuration is in [`pytest.ini`](pytest.ini); session fixtures reuse short synthetic models for speed.

---

## Requirements

Runtime dependencies are in [`requirements.txt`](requirements.txt); test tooling in [`requirements-dev.txt`](requirements-dev.txt).

| Package | Purpose |
|---------|---------|
| `torch`, `torchvision` | AE training, MLP classifier, tensor ops |
| `numpy` | Array pipeline for features/metrics |
| `scikit-learn` | PCA, class weights, metrics, t-SNE |
| `matplotlib`, `seaborn` | Figures |
| `tqdm`, `ipywidgets` | Notebook progress bars |
| `medmnist` | MedMNIST v2 dataset loaders |
| `timm` | Pretrained MAE-ViT encoders |
| `umap-learn` | Optional embedding exploration |
| `pytest` (dev) | Test runner |

---

## Citation

If you use this code or framing, please cite the project:

```bibtex
@misc{hafiz2026medmnist_representations,
  title        = {A Classifier-Controlled Study of Richer Visual Representations for MedMNIST Classification},
  author       = {Hafiz, Alif Akbar and Anargya, Dzaky Rizha and Salim, Randy and Jabar, Bakti Amirul and Halim, Rico},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/kacangdisko/rm-project}
}
```

**MedMNIST v2**

```bibtex
@article{yang2023medmnist,
  title   = {{MedMNIST} v2 -- A large-scale lightweight benchmark for 2D and 3D biomedical image classification},
  author  = {Yang, Jiancheng and Shi, Ruiyi and Wei, Donglai and others},
  journal = {Scientific Data},
  year    = {2023},
  volume  = {10},
  number  = {1},
  doi     = {10.1038/s41597-023-02511-9}
}
```

**Masked Autoencoders**

```bibtex
@inproceedings{he2022masked,
  title     = {Masked Autoencoders Are Scalable Vision Learners},
  author    = {He, Kaiming and Chen, Xinlei and Xie, Saining and Li, Yang and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {16000--16009},
  year      = {2022}
}
```

**timm (PyTorch Image Models)**

```bibtex
@misc{rw2019timm,
  author = {Wightman, Ross},
  title  = {{PyTorch Image Models}},
  year   = {2019},
  url    = {https://github.com/huggingface/pytorch-image-models}
}
```

---

## Acknowledgements

- [**MedMNIST**](https://medmnist.com/) — standardized biomedical image benchmarks (Derma, Path, Pneumonia, Retina subsets used here).
- [**Facebook Research MAE**](https://github.com/facebookresearch/mae) — the masked-autoencoder approach motivating the frozen ViT representations.
- [**timm (PyTorch Image Models)**](https://github.com/huggingface/pytorch-image-models) — pretrained MAE-ViT backbones with a reproducible API.

This work was conducted as a Research Methods project at Bina Nusantara University.
