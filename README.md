<div align="center">

# InkjetOOD

**Industrial Inkjet Print Inspection & Conditional Diffusion OOD Detection (PROFACTOR GmbH Zer0P · JKU Linz)**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![YOLOv8m](https://img.shields.io/badge/YOLOv8m-25.86M%20detector-111111.svg)](https://docs.ultralytics.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-ahmed--3m%2FInkjetOOD-yellow.svg)](https://huggingface.co/ahmed-3m/InkjetOOD)
[![Dataset DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.11444566-blue.svg)](https://doi.org/10.5281/zenodo.11444566)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#overview) · [Dataset](#dataset) · [How It Works](#how-it-works) · [Results](#results) · [Pretrained Weights](#pretrained-weights) · [Quick Start](#quick-start) · [Reproduction Guide](REPRODUCTION.md) · [Publications](#publications--links) · [Citation](#citation)

</div>

<p align="center">
  <img src="results/figures/fig6_sample_predictions.png" width="85%" alt="Inkjet print sample predictions"/>
</p>

---

## Overview

This project originated during an industrial computer vision research contract with **PROFACTOR GmbH** (Steyr, Austria; Apr–Nov 2024) on the **Zer0P** zero-defect inkjet printing initiative and was completed as part of my M.Sc. thesis at **Johannes Kepler University Linz** (2026, supervised by Univ.-Prof. Dr. Sepp Hochreiter).

It spans **two distinct inspection approaches** on industrial inkjet-printed test patterns:

1. **2024 PROFACTOR Zer0P contract deliverable:** Annotated print images in Roboflow and built a **YOLO-only** visual inspection system for printed features, alongside an early negative-result diffusion exploration documented in the [2024 PROFACTOR technical report](https://ahmed-3m.github.io/Diffusion-Based%20Multi-class%20Defect%20Detection.pdf).
2. **JKU M.Sc. thesis two-stage pipeline (this repository):** A Stage-1 **`YOLOv8m`** detector (`25.86 M` parameters in `models/yolo_best.pt`) localizes eight print feature types and extracts **`6,408` `128×128` RGB crops across `573` source-image groups** from the public **`FTI_Zer0P`** dataset, and a Stage-2 multi-head conditional diffusion U-Net (`NoisePredictorV3`) classifies each crop (`GOOD` vs. `BAD`) via differential denoising reconstruction error.

**Headline thesis result (5-fold CV, `K=100`):** The `λ=0.0` conditional diffusion baseline achieves **`0.8673 ± 0.0230` AUROC** (`0.8094 ± 0.0151` accuracy, `0.5631 ± 0.1697` FPR@95TPR) across folds. Although class-conditional separation loss strongly improved the paired binary CIFAR-10 study ([`ahmed-3m/DiffusionOOD`](https://github.com/ahmed-3m/DiffusionOOD)), on this small industrial dataset **no tested non-zero separation-loss weight (`λ ∈ {0.01, 0.02, 0.05}`) produced a statistically significant gain after Holm correction (`p > 0.05`)**.

> **Thesis PDF erratum (`YOLOv8m` vs. `YOLOv8n`):** The published M.Sc. thesis PDF text identifies the Stage-1 detector as `YOLOv8n`. The actual trained and released checkpoint (`models/yolo_best.pt` on Hugging Face) is a fine-tuned **`YOLOv8m`** (`25.86 M` parameters after the 80→8 class head reduction; verified from its embedded `train_args` recording base model `yolov8m.pt`).

---

## Dataset

This repository evaluates on the public **FTI_Zer0P inkjet print dataset** released by **PROFACTOR GmbH** on Zenodo:

- **Dataset page:** [https://zenodo.org/records/11444566](https://zenodo.org/records/11444566)
- **DOI:** [10.5281/zenodo.11444566](https://doi.org/10.5281/zenodo.11444566)
- **Dataset license:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — see [DATASET_LICENSE.md](DATASET_LICENSE.md)
- **Thesis crop corpus:** `6,408` `128×128` RGB feature crops extracted by `YOLOv8m` across `573` source-image groups (`1920×1080` frames) spanning 8 feature classes (`angle`, `dist1`, `dist6`, `dots`, `edge1`–`edge4`). The tabular metadata index (`metadata.csv`, hosted as `data/metadata/feature_cls.csv` on Hugging Face) contains `1,327` `(image, feature, label)` rows; see [REPRODUCTION.md](REPRODUCTION.md#dataset) for how the scripts map `metadata.csv` rows to YOLO crops.

The dataset is not bundled in this Git repository. Download it from Zenodo, extract it locally, and point the code to it with `INKJET_DATA_DIR`.

Expected metadata file:

```text
metadata.csv
```

Required `metadata.csv` schema:

| Column | Description |
|--------|-------------|
| `file_name` | Relative image or crop filename. |
| `label` | Binary quality label: `1=GOOD`, `0=BAD`. |
| `feature` | Raw metadata feature name accepted by `src/dataset.py`: `angle`, `dist.1`, `dist.6`, `dots`, `e.rought1`, `e.rought2`, `e.rought3`, `e.rought4`. |

> **Feature naming note:** `src/dataset.py` maps these raw `metadata.csv` values internally to YOLO class names via `META_TO_YOLO` (`dist.1` → `dist1`, `dist.6` → `dist6`, `e.rought1`–`e.rought4` → `edge1`–`edge4`). Do **not** put YOLO aliases (`dist1`, `dist6`, `edge2`, etc.) into `metadata.csv` — unrecognized strings silently fall back to `edge1` when running without YOLO.

The source code in this repository is released under the [MIT License](LICENSE). The `FTI_Zer0P` dataset remains under CC BY 4.0 ([DATASET_LICENSE.md](DATASET_LICENSE.md)) and should be attributed separately when used.

---

## How It Works

1. **Stage-1 feature detection (`YOLOv8m`):** `models/yolo_best.pt` (`25.86 M` params, `95.0%` mAP@50) localizes eight print feature types (`dots`, `dist1`, `dist6`, `angle`, and `edge1`–`edge4`) and crops them to `128×128` RGB patches.
2. **Stage-2 multi-head conditional diffusion U-Net (`NoisePredictorV3`):** Conditions noise prediction on template type (`A/B/C`), feature class (8 classes), binary quality label (`GOOD=0`, `BAD=1`), normalized YOLO bounding box, and sinusoidal timestep embedding (`T=1000`, cosine schedule).
3. **Generative classification / OOD scoring (Algorithm 1):** Over `K` sampled timesteps (`K=100` for the thesis 5-fold CV estimates), compares noise-prediction MSE under `c=GOOD` vs. `c=BAD`: `score(x) = E_t[||ε − ε_θ(x_t, t, c=GOOD)||²] − E_t[||ε − ε_θ(x_t, t, c=BAD)||²]`.
4. **Cross-validated evaluation:** Aggregates overall and per-feature AUROC, accuracy, and FPR@95TPR across 5 folds, testing separation-loss weights against `λ=0.0` with Holm multiple-comparison correction.

<p align="center">
  <img src="results/figures/fig5_score_distributions_cv.png" width="72%" alt="Inkjet score distributions"/>
</p>

---

## Results

### Separation-Loss Ablation (5-Fold CV, `K=100`)

<p align="center">
  <img src="results/figures/fig1_inkjet_lambda_ablation_cv.png" width="78%" alt="Inkjet lambda ablation cross-validation"/>
</p>

<div align="center">
<table>
  <thead>
    <tr>
      <th>λ</th>
      <th>AUROC ↑</th>
      <th>Accuracy ↑</th>
      <th>FPR@95TPR ↓</th>
      <th>Holm-adjusted p (vs. λ=0.0)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>0.0 (baseline)</strong></td><td><strong>0.8673 ± 0.0230</strong></td><td><strong>0.8094 ± 0.0151</strong></td><td>0.5631 ± 0.1697</td><td>—</td></tr>
    <tr><td>0.01</td><td>0.8628 ± 0.0286</td><td>0.7928 ± 0.0291</td><td><strong>0.5516 ± 0.1841</strong></td><td>0.742 (raw 0.371, n.s.)</td></tr>
    <tr><td>0.02</td><td>0.8510 ± 0.0326</td><td>0.8003 ± 0.0246</td><td>0.6240 ± 0.1334</td><td>0.429 (raw 0.143, n.s.)</td></tr>
    <tr><td>0.05</td><td>0.8670 ± 0.0256</td><td>0.8071 ± 0.0241</td><td>0.5700 ± 0.1948</td><td>0.967 (raw 0.967, n.s.)</td></tr>
  </tbody>
</table>
</div>

The 5-fold CV baseline (`λ=0.0`, **`0.8673 ± 0.0230` AUROC**) is the thesis headline for InkjetOOD. Every non-zero separation-loss setting remains within cross-fold standard deviation and shows no statistically significant gain after Holm correction (`p > 0.05`).

### Per-Feature AUROC (5-Fold CV, `K=100`)

<p align="center">
  <img src="results/figures/fig2_per_feature_auroc_cv.png" width="82%" alt="Per-feature AUROC on inkjet print features"/>
</p>

<div align="center">
<table>
  <thead>
    <tr>
      <th>Feature</th>
      <th>GOOD:BAD ratio</th>
      <th>λ=0.0</th>
      <th>λ=0.01</th>
      <th>λ=0.02</th>
      <th>λ=0.05</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Dots</td><td>3.45 : 1</td><td>0.9557 ± 0.0353</td><td><strong>0.9655 ± 0.0247</strong></td><td>0.9474 ± 0.0400</td><td>0.9413 ± 0.0394</td></tr>
    <tr><td>Distance 6</td><td>1.94 : 1</td><td>0.9362 ± 0.0666</td><td>0.9423 ± 0.0737</td><td>0.9393 ± 0.0750</td><td><strong>0.9473 ± 0.0710</strong></td></tr>
    <tr><td>Distance 1</td><td>1.82 : 1</td><td><strong>0.8866 ± 0.0729</strong></td><td>0.8508 ± 0.0768</td><td>0.8274 ± 0.1457</td><td>0.8828 ± 0.0581</td></tr>
    <tr><td>Angle†</td><td>9.67 : 1</td><td><strong>0.8166 ± 0.1381</strong></td><td>0.7727 ± 0.1580</td><td>0.7682 ± 0.1836</td><td>0.7378 ± 0.1593</td></tr>
    <tr><td>Edge 2</td><td>1.68–2.31 : 1</td><td>0.8129 ± 0.0307</td><td><strong>0.8426 ± 0.0443</strong></td><td>0.7993 ± 0.0602</td><td>0.8402 ± 0.0283</td></tr>
    <tr><td>Edge 1</td><td>1.68–2.31 : 1</td><td>0.7958 ± 0.1376</td><td>0.8410 ± 0.1379</td><td>0.7823 ± 0.1607</td><td><strong>0.8574 ± 0.1283</strong></td></tr>
    <tr><td>Edge 4</td><td>1.68–2.31 : 1</td><td>0.7617 ± 0.0985</td><td>0.7529 ± 0.0543</td><td>0.7643 ± 0.0898</td><td><strong>0.7775 ± 0.1125</strong></td></tr>
    <tr><td>Edge 3</td><td>1.68–2.31 : 1</td><td>0.7441 ± 0.0757</td><td>0.7008 ± 0.0390</td><td><strong>0.7774 ± 0.0647</strong></td><td>0.7349 ± 0.0596</td></tr>
  </tbody>
</table>
</div>

Dots and distance features are easiest; edge roughness remains harder and more variable. `†` Angle has severe class imbalance (`9.67 : 1` GOOD:BAD, only a few BAD samples per fold), so its per-fold AUROC carries high variance.

### Cross-Domain Lesson

<p align="center">
  <img src="results/figures/fig3_cross_domain_comparison.png" width="76%" alt="Cross-domain comparison of separation loss effect"/>
</p>

<div align="center">
<table>
  <thead>
    <tr>
      <th>Dataset &amp; Protocol</th>
      <th>Baseline (λ=0.0)</th>
      <th>Best separation-loss setting</th>
      <th>Δ AUROC</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>CIFAR-10 airplane-vs-rest (binary, single ID class, 3-seed mean; <a href="https://github.com/ahmed-3m/DiffusionOOD">DiffusionOOD</a>)</td>
      <td>0.9252 ± 0.1107 (92.52% ± 11.07%)</td>
      <td><strong>0.9903 ± 0.0007 (99.03% ± 0.07%, λ=0.02)</strong></td>
      <td><strong>+6.5 pp</strong></td>
    </tr>
    <tr>
      <td>Inkjet QC — FTI_Zer0P (5-fold CV, K=100)</td>
      <td><strong>0.8673 ± 0.0230</strong></td>
      <td>0.8670 ± 0.0256 (λ=0.05)</td>
      <td>≈0.0 pp (Holm p &gt; 0.05, n.s.)</td>
    </tr>
  </tbody>
</table>
</div>

> **Benchmark scope note:** The paired CIFAR-10 result (`99.03% ± 0.07%` vs. `92.52% ± 11.07%` baseline, 3-seed mean) evaluates a **binary airplane-vs-rest (single ID class)** protocol and is **not comparable to multi-class CIFAR-10 OOD leaderboards**.

This is the main boundary condition from the industrial transfer study: separation loss stabilizes and improves OOD separation when class-conditional distributions are semantically distinct at scale, but it does not automatically improve small, fine-grained manufacturing datasets.

---

## Pretrained Weights

Weights are hosted on Hugging Face: [ahmed-3m/InkjetOOD](https://huggingface.co/ahmed-3m/InkjetOOD)

<div align="center">
<table>
  <thead>
    <tr>
      <th>Hugging Face Path</th>
      <th>Local Path (<code>download_weights.py</code>)</th>
      <th>Description</th>
      <th>Result</th>
      <th>Params</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>models/cdm_v3_baseline.pt</code></td>
      <td><code>models/cdm_baseline.pt</code></td>
      <td>Pretrained CDM λ=0.0, <code>base_ch=128</code> (requires <code>--base_channels 128</code> in <code>evaluate.py</code>)</td>
      <td>λ=0.0 baseline checkpoint (thesis 5-fold CV λ=0.0 baseline: 0.8673 ± 0.0230 AUROC)</td>
      <td>34.2 M</td>
    </tr>
    <tr>
      <td><code>models/cdm_v3_yolo_bbox.pt</code></td>
      <td><code>models/cdm_proposed.pt</code></td>
      <td>CDM λ=0.01, <code>base_ch=64</code> (single-split diagnostic)</td>
      <td>0.8603 single-split AUROC</td>
      <td>9.33 M</td>
    </tr>
    <tr>
      <td><code>models/yolo_best.pt</code></td>
      <td><code>models/yolo_best.pt</code></td>
      <td>Fine-tuned YOLOv8m feature detector (thesis PDF erratum: YOLOv8n)</td>
      <td>0.950 mAP@50</td>
      <td>25.86 M</td>
    </tr>
    <tr>
      <td><code>models/semantic_mismatch_*.pt</code></td>
      <td><em>(manual HF download)</em></td>
      <td>Per-feature CDM checkpoints</td>
      <td>feature-specific AUROC</td>
      <td>8.94 M each</td>
    </tr>
  </tbody>
</table>
</div>

---

## Quick Start

### Installation

The pinned `requirements.txt` targets **Python 3.11** (Pillow 13 requires `>=3.11`; `torch==2.0.1` supports `<=3.11`) on CUDA 11.8 / 12.1:

```bash
git clone https://github.com/ahmed-3m/InkjetOOD.git
cd InkjetOOD
pip install -r requirements.txt
```

Download pretrained weights:

```bash
python download_weights.py
```

`download_weights.py` saves three local checkpoints under `models/`:
- `models/yolo_best.pt` ← HF `models/yolo_best.pt` (`YOLOv8m`, `25.86 M` params)
- `models/cdm_baseline.pt` ← HF `models/cdm_v3_baseline.pt` (`λ=0.0`, `base_ch=128`, `34.2 M` params)
- `models/cdm_proposed.pt` ← local alias for HF `models/cdm_v3_yolo_bbox.pt` (`λ=0.01`, `base_ch=64`, `9.33 M` params, single-split diagnostic `0.8603` AUROC — **not** the `0.8673 ± 0.0230` 5-fold CV baseline)

Set the dataset path:

```bash
export INKJET_DATA_DIR=/path/to/FTI_Zer0P_dataset
```

The directory should contain the extracted Zenodo dataset and its `metadata.csv` file with the schema described in [Dataset](#dataset). If you fetch `metadata.csv` via `python download_weights.py --also-data`, it is saved to `data/inkjet_dataset/metadata.csv` (ignoring `INKJET_DATA_DIR`), so either copy it into `$INKJET_DATA_DIR/metadata.csv` or pass `--metadata data/inkjet_dataset/metadata.csv --img_dir "$INKJET_DATA_DIR"`.

### Evaluate A Pretrained Checkpoint

`evaluate.py` runs single-split evaluation (`80/20`, `seed=42`) and defaults to `--base_channels 64` (from `configs/default.py`):

```bash
# Evaluate the λ=0.0 baseline checkpoint (cdm_v3_baseline.pt, base_ch=128 → must pass --base_channels 128)
python evaluate.py \
    --checkpoint models/cdm_baseline.pt \
    --base_channels 128 \
    --num_trials 100 \
    --out_dir results/eval_baseline

# Or evaluate the single-split λ=0.01 diagnostic alias (cdm_v3_yolo_bbox.pt, base_ch=64, ~0.8603 single-split AUROC)
python evaluate.py \
    --checkpoint models/cdm_proposed.pt \
    --base_channels 64 \
    --num_trials 100 \
    --out_dir results/eval_proposed
```

### Run 5-Fold Cross-Validation

The thesis 5-fold CV ablation (`docs/EXPERIMENTS.md`, `K=100`, `epochs=100`, `seed=42`) evaluates all four `λ ∈ {0.0, 0.01, 0.02, 0.05}` settings with one shared width (`--base_channels 64`, `9.33 M` params) and `--batch_size 64` (to eliminate batch-size confounds across `λ=0.0` and `λ>0`):

```bash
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

To sweep all four `λ ∈ {0.0, 0.01, 0.02, 0.05}` values with that shared `base_channels=64` / `BATCH_SIZE=64` / `NUM_TRIALS=100` setup, run `bash run_inkjet_ablation.sh`. Pass `--base_channels 128` only if you want to train the larger `34.2 M`-parameter width matching the pretrained `models/cdm_v3_baseline.pt` checkpoint.

> **Important protocol distinction (thesis vs. repository CV scripts):** The thesis headline (`0.8673 ± 0.0230` AUROC) used **image-level grouped 5-fold CV** over the `573` source-image groups (`6,408` `YOLOv8m` crops). By contrast, `src/cross_validation.py` in this repository applies row-level `StratifiedKFold` directly to `metadata.csv` rows (`skf.split(df, labels)`) without source-image grouping, and `run_cv.py` / `run_inkjet_ablation.sh` default to `yolo_model=None` (fixed bounding boxes) unless `--use_yolo` is passed. Do not report outputs from the unmodified repository CV scripts as image-held-out two-stage thesis results; see [REPRODUCTION.md](REPRODUCTION.md#dataset) for details.

---

## Configuration

<details>
<summary>Key hyperparameters (<code>configs/default.py</code>)</summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEP_LOSS_WEIGHT` | `0.01` | Exploratory single-split λ default; use `--sep_loss_weight 0.0` for the primary 5-fold CV baseline (`0.8673 ± 0.0230` AUROC). |
| `NUM_TRIALS` | `50` | Exploratory MC timestep sample default; use `--num_trials 100` for the retained thesis 5-fold CV estimates. |
| `N_FOLDS` | `5` | Stratified cross-validation folds. |
| `IMG_SIZE` | `128` | Crop size (`128×128` RGB) passed to the CDM. |
| `BASE_CHANNELS` | `64` | `NoisePredictorV3` width (`9.33 M` params, used by `run_inkjet_ablation.sh` across all λ values and by `cdm_proposed.pt`); pass `--base_channels 128` (`34.2 M` params) when loading/matching `cdm_baseline.pt` / `cdm_v3_baseline.pt`. |
| `CONF_THRESHOLD` | `0.3` | `YOLOv8m` feature-detection confidence threshold. |

</details>

<details>
<summary>Project structure</summary>

```text
InkjetOOD/
├── configs/                 # Experiment defaults (configs/default.py)
├── docs/                    # Experiment log, single-split notes, figure captions
├── results/
│   └── figures/             # README and thesis figures
├── scripts/                 # Training, CV, and plotting helpers
├── src/                     # NoisePredictorV3, diffusion schedule, YOLO dataset, trainer, CV
├── DATASET_LICENSE.md       # FTI_Zer0P CC BY 4.0 dataset license & attribution
├── LICENSE                  # MIT License (code only)
├── download_weights.py      # Hugging Face weight downloader
├── evaluate.py              # Single-split checkpoint evaluation
├── run_ablation.py          # Single-split separation-loss sweep
├── run_cv.py                # 5-fold cross-validation entrypoint
├── run_inkjet_ablation.sh   # Full 5-fold CV λ sweep (K=100, batch=64)
├── train.py                 # Single-split CDM training entrypoint
└── REPRODUCTION.md          # Detailed reproduction guide
```

</details>

---

## Publications & Links

- **M.Sc. Thesis PDF (2026):** [Conditional Diffusion Models as Generative Classifiers for Out-of-Distribution Detection in Inkjet Print Quality Control](https://ahmed-3m.github.io/Mohammed_Ahmed_Thesis_Diffusion_OOD_Detection.pdf)
- **Official JKU Library Record:** [epub.jku.at/obvulihs/content/titleinfo/14374221](https://epub.jku.at/obvulihs/content/titleinfo/14374221)
- **2024 PROFACTOR Technical Report (early negative result):** [Diffusion-Based Multi-class Defect Detection: A Generative Approach to Industrial QC](https://ahmed-3m.github.io/Diffusion-Based%20Multi-class%20Defect%20Detection.pdf) *(the `0.8673 ± 0.0230` 5-fold CV baseline is reported in the M.Sc. thesis, not this early report)*
- **Companion CIFAR-10 OOD repository:** [ahmed-3m/DiffusionOOD](https://github.com/ahmed-3m/DiffusionOOD)
- **Portfolio Case Study:** [ahmed-3m.github.io/case-studies/inkjet-ood/](https://ahmed-3m.github.io/case-studies/inkjet-ood/)

---

## Citation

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

**By Ahmed Mohammed** — AI/ML engineer, Linz · [InkjetOOD case study](https://ahmed-3m.github.io/case-studies/inkjet-ood/) · [Portfolio](https://ahmed-3m.github.io) · [LinkedIn](https://www.linkedin.com/in/ahmed-3m/)
