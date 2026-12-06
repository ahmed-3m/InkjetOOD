# InkjetOOD — Reproduction Guide

[![HuggingFace Models](https://img.shields.io/badge/🤗%20HuggingFace-ahmed--3m%2FInkjetOOD-blue)](https://huggingface.co/ahmed-3m/InkjetOOD)
[![GitHub](https://img.shields.io/badge/GitHub-ahmed--3m%2FInkjetOOD-black)](https://github.com/ahmed-3m/InkjetOOD)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Thesis:** *Conditional Diffusion Models as Generative Classifiers for Out-of-Distribution Detection in Inkjet Print Quality Control* ([PDF](https://ahmed-3m.github.io/Mohammed_Ahmed_Thesis_Diffusion_OOD_Detection.pdf) · [JKU Library Record](https://epub.jku.at/obvulihs/content/titleinfo/14374221))  
**Early Industrial Report (2024):** *Diffusion-Based Multi-class Defect Detection* ([PDF](https://ahmed-3m.github.io/Diffusion-Based%20Multi-class%20Defect%20Detection.pdf))  
**Author:** Ahmed Mohammed — M.Sc. AI, Johannes Kepler University Linz  
**Supervisor:** Univ.-Prof. Dr. Sepp Hochreiter · Industrial Partner: PROFACTOR GmbH (Zer0P)

---

## What This Does

This repository implements the two-stage **YOLOv8m + Conditional Diffusion Model (CDM)** pipeline from the JKU M.Sc. thesis (following an earlier 2024 PROFACTOR GmbH Zer0P contract deliverable consisting of Roboflow print-image annotation and a YOLO-only inspection system):

1. **Stage 1 (`YOLOv8m`):** `models/yolo_best.pt` (`25.86 M` parameters; note that the thesis PDF text prints `YOLOv8n` as an erratum, whereas the released checkpoint is verified from `train_args` as fine-tuned `yolov8m.pt`) localizes 8 print feature classes (`angle`, `dist1`, `dist6`, `dots`, `edge1`–`edge4`) into `128×128` RGB crops (`6,408` crops across `573` source-image groups on `FTI_Zer0P`).
2. **Stage 2 (`NoisePredictorV3` CDM):** A 4-head conditioned UNet trained on `GOOD` (`c=0`) and `BAD` (`c=1`) labeled crops (with minority `BAD` oversampling during training) scores each crop at inference via Algorithm 1 (`score = E_t[e_GOOD − e_BAD]` over `K` Monte Carlo timestep trials; `score > 0` flags a defect).

**Headline thesis results (5-fold CV on `FTI_Zer0P`, `K=100`):**
- CDM `λ=0.0` baseline AUROC: **`0.8673 ± 0.0230`** (`0.8094 ± 0.0151` accuracy, `0.5631 ± 0.1697` FPR@95TPR) across 8 print features.
- Separation loss (`λ ∈ {0.01, 0.02, 0.05}`): **no statistically significant improvement over `λ=0.0` after Holm correction (`p > 0.05`)**.
- `YOLOv8m` feature detector (`models/yolo_best.pt`): **`95.0%` mAP@50** (`84.7%` mAP@50-95, `25.86 M` params).

---

## Pretrained Weights on HuggingFace

All trained model weights live at: **[https://huggingface.co/ahmed-3m/InkjetOOD](https://huggingface.co/ahmed-3m/InkjetOOD)**

| File on HF | Local Alias (`download_weights.py`) | Description | AUROC / Metric | Params |
|---|---|---|---|---|
| `models/cdm_v3_baseline.pt` | `models/cdm_baseline.pt` | Pretrained CDM `λ=0.0`, `base_ch=128` — requires `--base_channels 128` in `evaluate.py` | `λ=0.0` baseline checkpoint (thesis 5-fold CV `λ=0.0` baseline: `0.8673 ± 0.0230`) | `34.2 M` |
| `models/cdm_v3_yolo_bbox.pt` | `models/cdm_proposed.pt` | CDM `λ=0.01`, `base_ch=64` — single-split diagnostic best | `0.8603` (single-split) | `9.33 M` |
| `models/cdm_v3_test.pt` | *(manual download)* | CDM `λ=0.01`, `base_ch=64` (dev checkpoint) | `≈0.85` | `9.33 M` |
| `models/yolo_best.pt` | `models/yolo_best.pt` | Fine-tuned `YOLOv8m` detector (8 print features; PDF erratum: `YOLOv8n`) | `mAP@50 = 0.950` | `25.86 M` |
| `models/semantic_mismatch_angle_model.pt` | *(manual download)* | Per-feature CDM: `angle` (`9.67 : 1` GOOD:BAD imbalance) | `0.8166 ± 0.1381` (CV baseline) | `8.94 M` |
| `models/semantic_mismatch_dist1_model.pt` | *(manual download)* | Per-feature CDM: `dist1` | `0.8866 ± 0.0729` (CV baseline) | `8.94 M` |
| `models/semantic_mismatch_dots_model.pt` | *(manual download)* | Per-feature CDM: `dots` (best feature) | `0.9557 ± 0.0353` (CV baseline) | `8.94 M` |

---

## Quick Start

### Path A — Evaluate with pretrained weights (no training needed, ~5 min)

```bash
# 1. Clone and install (Python 3.11 for pinned requirements.txt)
git clone https://github.com/ahmed-3m/InkjetOOD.git
cd InkjetOOD
pip install -r requirements.txt

# 2. Download pretrained weights from HuggingFace
python download_weights.py

# 3. Set your dataset path (see "Dataset" section below)
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

# 4a. Evaluate the λ=0.0 baseline checkpoint (cdm_v3_baseline.pt, base_ch=128)
python evaluate.py \
    --checkpoint models/cdm_baseline.pt \
    --base_channels 128 \
    --num_trials 100 \
    --out_dir results/eval_baseline

# 4b. Or evaluate the single-split λ=0.01 diagnostic checkpoint (cdm_v3_yolo_bbox.pt, base_ch=64)
python evaluate.py \
    --checkpoint models/cdm_proposed.pt \
    --base_channels 64 \
    --num_trials 100 \
    --out_dir results/eval_proposed
```

> **Checkpoint note:** `evaluate.py` defaults to `--base_channels 64` (from `configs/default.py`) and runs a single 80/20 split (`seed=42`) with `yolo_model=None` (fixed boxes). Pass `--base_channels 128` when loading `models/cdm_baseline.pt` (`34.2 M` params), or `--base_channels 64` when loading `models/cdm_proposed.pt` (`9.33 M` params, expected single-split AUROC `≈ 0.8603` in `results/eval_proposed/metrics.json`). For 5-fold CV (and how the repository's row-level CV scripts differ from the thesis image-level protocol), see Path C and [Dataset](#dataset) below.

---

### Path B — Train from scratch (single split, ~3 hours on 32 GB GPU)

```bash
# 1. Set dataset path
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

# 2. Download YOLO weights (needed when using --use_yolo for dynamic bbox extraction)
python download_weights.py

# 3. Train baseline (λ=0.0, no separation loss; add --base_channels 128 to match cdm_v3_baseline.pt)
CUDA_VISIBLE_DEVICES=0 python train.py \
    --epochs 100 \
    --batch_size 128 \
    --sep_loss_weight 0.0 \
    --num_trials 100 \
    --schedule cosine \
    --eval_after \
    --out_dir results/train_baseline

# 4. Train with separation loss (λ=0.01, base_ch=64)
CUDA_VISIBLE_DEVICES=0 python train.py \
    --epochs 100 \
    --batch_size 64 \
    --sep_loss_weight 0.01 \
    --num_trials 100 \
    --schedule cosine \
    --eval_after \
    --out_dir results/train_proposed
```

> **Note on batch size:** With separation loss (`λ > 0`), `src/trainer.py` performs 3 forward passes per step (`mse` + `c=GOOD` + `c=BAD`), so `--batch_size 64` is required to avoid OOM on a 32 GB GPU. The thesis 5-fold CV ablation (`docs/EXPERIMENTS.md`, `run_inkjet_ablation.sh`) uses **`batch_size=64` across all `λ` values (including `λ=0.0`)** to eliminate batch-size confounds (`--batch_size 128` in `configs/default.py` is only for standalone single-split `λ=0.0` runs).

---

### Path C — 5-fold cross-validation (`K=100`, ~15–24 hours on 32 GB GPU)

```bash
# Repository 5-fold CV run at λ=0.0 (shared width base_channels=64, batch_size=64, K=100)
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

CUDA_VISIBLE_DEVICES=0 python run_cv.py \
    --epochs 100 \
    --batch_size 64 \
    --base_channels 64 \
    --sep_loss_weight 0.0 \
    --num_trials 100 \
    --n_folds 5 \
    --seed 42 \
    --out_dir results/cv_lambda0
```

Or run the full `λ ∈ {0.0, 0.01, 0.02, 0.05}` 5-fold CV sweep (`BATCH_SIZE=64`, `BASE_CHANNELS=64`, `NUM_TRIALS=100` for all four `λ` values):

```bash
CUDA_VISIBLE_DEVICES=0 bash run_inkjet_ablation.sh
```

> **Important protocol distinction (thesis image-level CV vs. repository CV scripts):**
> 1. **Split grouping:** The thesis headline (`0.8673 ± 0.0230` AUROC) was evaluated under **image-level grouped 5-fold CV** across the `573` source-image groups (`6,408` `YOLOv8m` crops). In this repository, `src/cross_validation.py` applies row-level `StratifiedKFold` directly to `metadata.csv` rows (`skf.split(df, labels)`) without grouping by source image, so multiple feature rows from the same source print can appear in both train and test folds. The repository CV scripts therefore do **not** reproduce the thesis's image-level grouped split as-is.
> 2. **YOLO cropping (`--use_yolo`):** Both the `run_cv.py` command above and `run_inkjet_ablation.sh` omit `--use_yolo`, so `run_cv.py` sets `yolo_model = None` and `src/dataset.py` uses a fixed normalized bounding box (`[0.5, 0.5, 0.3, 0.3]`) per `metadata.csv` row rather than `YOLOv8m` detections. Pass `--use_yolo` to `run_cv.py` (with `models/yolo_best.pt` downloaded) to enable Stage-1 `YOLOv8m` crop extraction, while keeping in mind that `src/cross_validation.py` still splits by metadata row rather than by source image.
> 3. **Width & batch size:** The 4-`λ` 5-fold CV ablation (`docs/EXPERIMENTS.md`, `run_inkjet_ablation.sh`) uses one shared width (`base_channels=64`, `9.33 M` params) and `batch_size=64` for all `λ ∈ {0.0, 0.01, 0.02, 0.05}` to eliminate confounds. Pass `--base_channels 128` only if training the larger `34.2 M`-parameter architecture matching the hosted `models/cdm_v3_baseline.pt` checkpoint.
> 4. **Script note (`K=100` vs. `K=50`):** `run_inkjet_ablation.sh` uses `NUM_TRIALS=100` and `BATCH_SIZE=64`. The helper scripts `scripts/run_cv.sh` and `scripts/run_cv_ablation.sh` pass `--num_trials 50` (matching the faster exploratory `NUM_TRIALS = 50` default in `configs/default.py`); pass `--num_trials 100` for `K=100` estimates.

---

## Step-by-Step Installation

### Requirements

- **Python 3.11** for the pinned `requirements.txt` (`Pillow==13.0.0` requires Python `>=3.11`; `torch==2.0.1` supports `<=3.11`)
- CUDA GPU (tested on Quadro GV100 32 GB; minimum ~16 GB recommended)
- ~5 GB disk for model weights and dataset metadata

### Install

```bash
git clone https://github.com/ahmed-3m/InkjetOOD.git
cd InkjetOOD
pip install -r requirements.txt
```

Core pinned packages in `requirements.txt`:
- `torch==2.0.1`, `torchvision==0.15.2`
- `ultralytics==8.0.196` (`YOLOv8m`)
- `scikit-learn==1.5.0`, `Pillow==13.0.0`, `opencv-python==4.8.1.78`
- `huggingface-hub==0.20.3`

---

## Step-by-Step: Evaluate with Pretrained Weights

**Step 1 — Download weights**
```bash
python download_weights.py
```
This downloads to `models/`:
- `models/yolo_best.pt` — fine-tuned `YOLOv8m` feature detector (`25.86 M` params)
- `models/cdm_baseline.pt` — copy of HF `models/cdm_v3_baseline.pt` (`λ=0.0`, `base_ch=128`, `34.2 M` params; requires `--base_channels 128` in `evaluate.py`)
- `models/cdm_proposed.pt` — copy of HF `models/cdm_v3_yolo_bbox.pt` (`λ=0.01`, `base_ch=64`, `9.33 M` params; single-split diagnostic: `0.8603`)

**Step 2 — Prepare your dataset**

Download the public `FTI_Zer0P` dataset from [Zenodo (DOI: 10.5281/zenodo.11444566)](https://zenodo.org/records/11444566) (CC BY 4.0, see [DATASET_LICENSE.md](DATASET_LICENSE.md)). Metadata (`feature_cls.csv` → `metadata.csv`) is also available on HuggingFace at [`ahmed-3m/InkjetOOD`](https://huggingface.co/ahmed-3m/InkjetOOD) via `python download_weights.py --also-data`.

> **Path note for `--also-data`:** `download_weights.py --also-data` always writes `metadata.csv` to `data/inkjet_dataset/metadata.csv` inside this repository and ignores `INKJET_DATA_DIR`, whereas `configs/default.py`, `evaluate.py`, and `run_cv.py` read `$INKJET_DATA_DIR/metadata.csv`. When your Zenodo images live in a separate `INKJET_DATA_DIR`, either copy the downloaded file into that directory or pass `--metadata` explicitly:

```bash
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

# Option 1: copy downloaded metadata.csv into $INKJET_DATA_DIR
cp data/inkjet_dataset/metadata.csv "$INKJET_DATA_DIR/metadata.csv"

# Option 2: pass the downloaded path directly to evaluate.py / run_cv.py / train.py
# --metadata data/inkjet_dataset/metadata.csv --img_dir "$INKJET_DATA_DIR"
```

**Step 3 — Run evaluation**
```bash
# Baseline checkpoint (34.2 M params, base_ch=128)
python evaluate.py \
    --checkpoint models/cdm_baseline.pt \
    --base_channels 128 \
    --num_trials 100 \
    --out_dir results/eval_baseline

# Single-split proposed diagnostic checkpoint (9.33 M params, base_ch=64)
python evaluate.py \
    --checkpoint models/cdm_proposed.pt \
    --base_channels 64 \
    --num_trials 100 \
    --out_dir results/eval_proposed
```

**Step 4 — View results**
```text
results/eval_baseline/
├── metrics.json     ← overall AUROC, accuracy, FPR@95TPR, per-feature breakdown
└── scores.csv       ← per-sample scores and true labels
```

---

## Step-by-Step: Train from Scratch

**Step 1 — Set paths and download YOLO weights**
```bash
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset
python download_weights.py
```

**Step 2 — (Optional) Verify your setup with a quick smoke run**
```bash
python train.py \
    --epochs 5 \
    --batch_size 32 \
    --sep_loss_weight 0.0 \
    --out_dir results/smoke_test
```
This takes ~10 min and confirms the data pipeline and model are working.

**Step 3 — Train the baseline (`λ=0.0`)**
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --epochs 100 \
    --batch_size 128 \
    --sep_loss_weight 0.0 \
    --num_trials 100 \
    --schedule cosine \
    --eval_after \
    --out_dir results/train_baseline
```
Pass `--base_channels 128` to train the `34.2 M`-parameter architecture matching `cdm_v3_baseline.pt` (the default `BASE_CHANNELS = 64` trains the `9.33 M`-parameter architecture). Pass `--use_yolo` to extract bounding boxes dynamically with `models/yolo_best.pt`.

**Step 4 — Train with separation loss (`λ=0.01`)**
```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --epochs 100 \
    --batch_size 64 \
    --sep_loss_weight 0.01 \
    --num_trials 100 \
    --schedule cosine \
    --eval_after \
    --out_dir results/train_proposed
```

**Step 5 — Plot results**
```bash
python scripts/plot_inkjet_results.py --out_dir results/figures
```

---

## Step-by-Step: 5-Fold Cross-Validation

5-fold cross-validation (`K=100`, `batch_size=64`, shared `base_channels=64`) is the **primary evaluation protocol** in the thesis, providing cross-fold confidence intervals where a single 80/20 split is too noisy on small industrial data. *(Note: as detailed in Path C above and under [Dataset](#dataset), the repository's `src/cross_validation.py` splits `metadata.csv` rows via `StratifiedKFold` rather than grouping by source image, and omits `--use_yolo` unless explicitly passed.)*

**Step 1 — Run CV for each `λ` value**
```bash
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

for LAM in 0.0 0.01 0.02 0.05; do
  CUDA_VISIBLE_DEVICES=0 python run_cv.py \
      --sep_loss_weight $LAM \
      --epochs 100 \
      --batch_size 64 \
      --base_channels 64 \
      --num_trials 100 \
      --n_folds 5 \
      --seed 42 \
      --out_dir results/cv_lambda${LAM}
done
```

Or run the bundled 4-`λ` CV script (`NUM_TRIALS=100`, `BATCH_SIZE=64`, default `BASE_CHANNELS=64`, without `--use_yolo`):
```bash
CUDA_VISIBLE_DEVICES=0 bash run_inkjet_ablation.sh
```

**Step 2 — View CV summaries**

Each run produces `results/cv_lambdaX.X/cv_summary.json` containing `mean_auroc`, `std_auroc`, `mean_acc`, `std_acc`, `mean_fpr95`, `std_fpr95`, per-fold lists, and per-feature breakdowns.

**Step 3 — Plot CV results**
```bash
python scripts/plot_inkjet_results_cv.py --out_dir results/figures_cv
```

---

## Step-by-Step: Single-Split Separation Loss Ablation

To run the supporting single-split ablation (`run_ablation.py`, 80/20 split of `metadata.csv`, `seed=42`):

```bash
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

python run_ablation.py \
    --weights 0.0 0.01 0.02 0.05 \
    --epochs 100 \
    --batch_size 64 \
    --num_trials 100 \
    --out_dir results/ablation

# View summary
cat results/ablation/ablation_results.json
```

---

## Results

### 5-Fold Cross-Validation (Thesis Main Result, `K=100`)

| λ | Mean AUROC | Std | Accuracy | Mean FPR@95TPR | Holm-adjusted p (vs. λ=0.0) |
|---|---|---|---|---|---|
| **0.0 (baseline)** | **0.8673** | **0.0230** | **0.8094 ± 0.0151** | 0.5631 ± 0.1697 | — |
| 0.01 | 0.8628 | 0.0286 | 0.7928 ± 0.0291 | **0.5516 ± 0.1841** | 0.742 (raw 0.371, n.s.) |
| 0.02 | 0.8510 | 0.0326 | 0.8003 ± 0.0246 | 0.6240 ± 0.1334 | 0.429 (raw 0.143, n.s.) |
| 0.05 | 0.8670 | 0.0256 | 0.8071 ± 0.0241 | 0.5700 ± 0.1948 | 0.967 (raw 0.967, n.s.) |

> The 5-fold CV baseline (`λ=0.0`, **`0.8673 ± 0.0230`** AUROC, `K=100`) is the primary thesis result. Separation loss shows **no statistically significant gain after Holm correction (`p > 0.05`)**.

### Single-Split Diagnostic Evaluation (`seed=42`, `N=266` metadata rows)

| λ | AUROC | FPR@95TPR | K |
|---|---|---|---|
| 0.0 (baseline) | 0.8325 | 0.8161 | 100 |
| **0.01 (single-split best)** | **0.8603** | 0.6264 | 100 |
| 0.02 | 0.8541 | 0.6609 | 100 |
| 0.05 | 0.8553 | **0.5287** | 100 |

> On one fixed 80/20 split of the `1,327` `metadata.csv` rows (`N=266` test rows: `174` GOOD, `92` BAD), `λ=0.01` appears higher than `λ=0.0`, but that gain does **not** hold under 5-fold CV. Always cite the 5-fold CV result (`0.8673 ± 0.0230`).

### Per-Feature AUROC (5-Fold CV, `λ=0.0`, `K=100`)

| Feature | GOOD:BAD ratio | Mean AUROC | Std |
|---|---|---|---|
| `dots` | 3.45 : 1 | 0.9557 | 0.0353 |
| `dist6` | 1.94 : 1 | 0.9362 | 0.0666 |
| `dist1` | 1.82 : 1 | 0.8866 | 0.0729 |
| `angle`† | 9.67 : 1 | 0.8166 | 0.1381 |
| `edge2` | 1.68–2.31 : 1 | 0.8129 | 0.0307 |
| `edge1` | 1.68–2.31 : 1 | 0.7958 | 0.1376 |
| `edge4` | 1.68–2.31 : 1 | 0.7617 | 0.0985 |
| `edge3` | 1.68–2.31 : 1 | 0.7441 | 0.0757 |

† `angle` has severe class imbalance (`9.67 : 1` GOOD:BAD) and high cross-fold variance.

### Stage-1 `YOLOv8m` Feature Detector

| Metric | Value |
|---|---|
| Precision | 94.1% |
| Recall | 89.1% |
| mAP@50 | **95.0%** |
| mAP@50-95 | 84.7% |

### Comparison with Discriminative Baselines (5-Fold CV)

| Method | AUROC | Type |
|---|---|---|
| ResNet-FullImg | **0.9451** | Discriminative |
| Dual-Branch | 0.9274 | Discriminative |
| ResNet-CropOnly | 0.8471 | Discriminative |
| **CDM (`λ=0.0`, ours)** | **0.8673 ± 0.0230** | Generative classifier (OOD) |

> On crop-only inputs, the conditional diffusion model outperforms `ResNet-CropOnly` (`0.8673 ± 0.0230` vs. `0.8471`), while full-image supervised discriminative baselines (`ResNet-FullImg`, `Dual-Branch`) remain stronger when defect labels and global print context are available.

---

## Architecture

Verified against `src/model.py` (`NoisePredictorV3`):

```text
Input crop (128×128×3)
        │
   ┌────▼──────────────────────────────────────────────────────┐
   │  NoisePredictorV3 UNet (base_channels = 64 or 128)        │
   │  ├── Encoder: 3 residual ConvBlocks (bc → 2bc → 4bc)      │
   │  ├── Bottleneck: 1 residual ConvBlock (4bc → 8bc)         │
   │  ├── Decoder: 3 residual ConvBlocks w/ skip connections   │
   │  └── Conditioning injected in every ConvBlock (FiLM sum): │
   │      • Timestep (sinusoidal + MLP, dim=256)               │
   │      • Template type  (A / B / C → 3 classes)             │
   │      • Feature class  (8 YOLO classes)                    │
   │      • Quality label  (GOOD=0 / BAD=1)                    │
   │      • YOLO bbox      (4 normalised coords → MLP)         │
   └────┬──────────────────────────────────────────────────────┘
        │  predicted noise ε̂
   ┌────▼──────────────────────────────────────────────────────┐
   │  Scoring (Algorithm 1, src/evaluate.py)                   │
   │  K uniform timestep samples (K=100 thesis CV; K=50 fast)  │
   │  score(x) = mean_k[ e₀(x, t_k) − e₁(x, t_k) ]             │
   │  e₀ = MSE(ε, ε̂ | c=GOOD),  e₁ = MSE(ε, ε̂ | c=BAD)         │
   └───────────────────────────────────────────────────────────┘
```

- **Parameters (`BASE_CHANNELS`):** `base_channels=64` (default in `configs/default.py` and `NoisePredictorV3`, used across all four `λ` values in `run_inkjet_ablation.sh` and by `cdm_v3_yolo_bbox.pt` / `cdm_proposed.pt`) → **`9.33 M`** params; `base_channels=128` (`--base_channels 128`, matching pretrained `cdm_v3_baseline.pt` / `cdm_baseline.pt`) → **`34.2 M`** params.
- **Diffusion schedule:** Cosine, `T=1000` (`src/diffusion.py`).
- **Training:** `100` epochs, AdamW (`lr=2e-4`, cosine annealing), `batch_size=64` across all `λ` values in the 5-fold CV ablation (`docs/EXPERIMENTS.md`, `run_inkjet_ablation.sh`; `configs/default.py` defaults to `BATCH_SIZE=128` for standalone single-split `λ=0.0` runs).
- **Separation loss (`src/trainer.py`):** `L = L_MSE − λ · MSE(ε̂_GOOD, ε̂_BAD)` (skipped when `λ=0.0`).
- **Stage-1 detector:** Fine-tuned `YOLOv8m` (`models/yolo_best.pt`, `25.86 M` parameters, `mAP@50 = 0.950`; thesis PDF text erratum prints `YOLOv8n`).

---

## Repository Structure

```text
InkjetOOD/
├── README.md                      ← project overview and headline thesis results
├── REPRODUCTION.md                ← this guide
├── LICENSE                        ← MIT License (code only)
├── DATASET_LICENSE.md             ← FTI_Zer0P CC BY 4.0 dataset notice
├── requirements.txt               ← pinned Python 3.11 dependencies
├── download_weights.py            ← download pretrained weights (+ optional metadata) from HF
│
├── train.py                       ← single-split training entry point
├── evaluate.py                    ← single-split checkpoint evaluation entry point
├── run_cv.py                      ← 5-fold cross-validation entry point
├── run_ablation.py                ← single-split separation-loss sweep
├── run_inkjet_ablation.sh         ← full 5-fold CV λ sweep (K=100, batch=64)
│
├── configs/
│   └── default.py                 ← default paths and hyperparameters
│
├── src/
│   ├── model.py                   ← NoisePredictorV3 (4-head conditioned UNet; 9.33M @ bc=64, 34.2M @ bc=128)
│   ├── diffusion.py               ← cosine/linear diffusion schedule (T=1000)
│   ├── dataset.py                 ← InkjetCDMDataset (metadata.csv + optional YOLOv8m cropping + oversampling)
│   ├── trainer.py                 ← training loop + optional separation loss
│   ├── evaluate.py                ← Algorithm 1 scoring + metrics
│   └── cross_validation.py        ← 5-fold CV wrapper
│
├── scripts/
│   ├── run_train.sh               ← single-split training launcher
│   ├── run_cv.sh                  ← single-λ 5-fold CV launcher (passes --num_trials 50)
│   ├── run_cv_ablation.sh         ← 4-λ 5-fold CV launcher (passes --num_trials 50)
│   ├── run_ablation.sh            ← single-split ablation launcher
│   ├── plot_inkjet_results.py     ← single-split figure plotting
│   ├── plot_inkjet_results_cv.py  ← 5-fold CV figure plotting
│   └── plot_sample_predictions.py ← sample prediction grid plotting
│
├── results/
│   └── figures/                   ← published README & thesis figures
└── docs/                          ← EXPERIMENTS.md, RESULTS.md (single-split notes), FIGURES.md
```

---

## Dataset

The public **FTI_Zer0P** inkjet print dataset (PROFACTOR GmbH, Zenodo DOI [`10.5281/zenodo.11444566`](https://doi.org/10.5281/zenodo.11444566), CC BY 4.0 — see [DATASET_LICENSE.md](DATASET_LICENSE.md)) is referenced in two complementary ways across the thesis and codebase:

- **Full thesis two-stage crop corpus (`6,408` crops / `573` source-image groups):** In the thesis protocol, running Stage-1 `YOLOv8m` (`models/yolo_best.pt`) over the `573` source-image groups (`1920×1080` frames) extracts **`6,408` `128×128` RGB crops** (~11 feature detections per frame) across 8 print feature classes (`angle`, `dist1`, `dist6`, `dots`, `edge1`–`edge4`), evaluated under **image-level grouped 5-fold stratified CV** (`K=100`) so all crops from a source image stay in the same fold.
- **Repository tabular metadata & CV scripts (`1,327` rows in `metadata.csv` / `data/metadata/feature_cls.csv`):** Each row in `metadata.csv` is one `(file_name, label, feature)` entry (`1,327` rows total — previously rounded to `~1330` in earlier notes; an 80/20 split yields `N=266` test rows: `174` GOOD, `92` BAD). The `feature` column must use raw metadata names (`angle`, `dist.1`, `dist.6`, `dots`, `e.rought1`–`e.rought4`), which `META_TO_YOLO` in `src/dataset.py` maps to internal YOLO class names.
  - **Row-level splitting caveat:** Unlike the thesis image-level protocol, `src/cross_validation.py` runs `StratifiedKFold` directly on `metadata.csv` rows (`skf.split(df, labels)`) without grouping by source image, so multiple feature rows from one image can enter both training and test folds. This repository's CV scripts therefore do **not** reproduce the thesis's image-level grouped CV split as-is.
  - **Fixed-box default vs. `--use_yolo`:** In `src/dataset.py`, passing `--use_yolo` (`yolo_model` loaded) expands each image into all `YOLOv8m` feature detections, whereas running without `--use_yolo` (the default in `run_cv.py`, `run_inkjet_ablation.sh`, and `evaluate.py`, where `yolo_model=None`) falls back to one fixed normalized bounding box (`[0.5, 0.5, 0.3, 0.3]`) per `metadata.csv` row. During training, minority `BAD` samples are oversampled per feature up to `MAX_RATIO = 3.0` with light augmentation (`_augment_pil`).

To prepare the data locally:
1. Download the raw images from [Zenodo](https://zenodo.org/records/11444566) and set `export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset`.
2. Optionally fetch `metadata.csv` (`data/metadata/feature_cls.csv`) from Hugging Face with `python download_weights.py --also-data`. Because `--also-data` writes to `data/inkjet_dataset/metadata.csv` (ignoring `INKJET_DATA_DIR`), either copy it to `$INKJET_DATA_DIR/metadata.csv` or pass `--metadata data/inkjet_dataset/metadata.csv --img_dir "$INKJET_DATA_DIR"`.

---

## Configuration

All paths and hyperparameters live in `configs/default.py`. On a new machine, set:

```bash
# Required: path to FTI_Zer0P dataset root (must contain metadata.csv)
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset

# Optional: path to YOLO weights (default: models/yolo_best.pt after download_weights.py)
export INKJET_YOLO_WEIGHTS=/path/to/yolo_best.pt
```

Key hyperparameters (verified against `configs/default.py`):

| Parameter | Default in `configs/default.py` | Thesis CV Protocol / Notes |
|---|---|---|
| `SEP_LOSS_WEIGHT` | `0.01` | Exploratory single-split default; use `0.0` for the primary 5-fold CV baseline (`0.8673 ± 0.0230`). |
| `BASE_CHANNELS` | `64` | `64` → `9.33 M` params (used across all `λ` in `run_inkjet_ablation.sh` and by `cdm_proposed.pt`); pass `--base_channels 128` → `34.2 M` params when loading/matching `cdm_baseline.pt` (`cdm_v3_baseline.pt`). |
| `NUM_TRIALS` | `50` | Fast exploratory default (`scripts/run_cv*.sh`); use `--num_trials 100` (`run_inkjet_ablation.sh`) for `K=100` 5-fold CV estimates. |
| `EPOCHS` | `100` | Training epochs per run / per fold. |
| `BATCH_SIZE` | `128` | Single-split `λ=0.0` default; use `--batch_size 64` when `λ > 0` (3 forward passes) and across all `λ` in the 5-fold CV ablation (`docs/EXPERIMENTS.md`, `run_inkjet_ablation.sh`). |
| `SCHEDULE` | `cosine` | Cosine diffusion noise schedule (`T=1000`). |
| `IMG_SIZE` | `128` | `128×128` RGB crop resolution fed to the CDM. |
| `N_FOLDS` | `5` | 5-fold stratified cross-validation. |

---

## Citation

If you use this code, please cite the M.Sc. thesis (and cite the `FTI_Zer0P` Zenodo dataset separately under CC BY 4.0):

```bibtex
@mastersthesis{mohammed2026inkjetood,
  author  = {Mohammed, Ahmed},
  title   = {Conditional Diffusion Models as Generative Classifiers for
             Out-of-Distribution Detection in Inkjet Print Quality Control},
  school  = {Johannes Kepler University Linz},
  year    = {2026},
  type    = {Master's Thesis},
  url     = {https://epub.jku.at/obvulihs/content/titleinfo/14374221}
}
```

---

## License

- **Code:** [MIT License](LICENSE)
- **Dataset (`FTI_Zer0P`):** [Creative Commons Attribution 4.0 International (CC BY 4.0)](DATASET_LICENSE.md)
