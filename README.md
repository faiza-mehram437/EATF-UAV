# EATF-UAV: Explainability-Aware Trust Fusion for zero-day adversarial attack detection in UAV traffic monitoring

Code for the paper *Explainability-Aware Trust Fusion (EATF) for Zero-Day Adversarial Attack Detection in UAV Traffic Monitoring*.

EATF computes four confidence signals for every window of 10 frames and averages them into one trust score:

| Signal | How it is computed |
|---|---|
| C_s (spatial) | min–max normalised mean L2 norm of the frozen ResNet50 features |
| C_t (sequence) | clean-class probability of a 2-layer LSTM (128 units, dropout 0.3) |
| C_e (explanation) | 1 − normalised mean absolute SHAP attribution (GradientExplainer) |
| C_a (anomaly) | 1 − normalised Isolation Forest score (200 trees, fitted on SHAP of clean windows only) |

T = ¼ (C_s + C_t + C_e + C_a). An alert is raised when T < τ* (τ* = 0.4592). Normalisation ranges and τ* are fixed on a separate calibration split.

Known attacks (training and calibration): FGSM (ε = 0.03) and PGD (ε = 0.03, α = 0.006, 5 steps).
Zero-day attacks (test only): DeepFool (≤ 200 iterations), SquareAttack (ε = 0.05, 300 queries), C&W L2 (≤ 200 iterations).
ε is applied to the ImageNet-normalised input and every adversarial image is clipped to the valid image range.

![EATF pipeline](figures/Fig2_EATF_pipeline.png)

## Repository contents

| Path | Purpose |
|---|---|
| `eatf/config.py` | All settings: attacks, LSTM, SHAP, Isolation Forest, splits, seeds |
| `eatf/data.py` | VisDrone2019-DET and UAVDT loading, labels, disjoint splits |
| `eatf/models.py` | Frozen ResNet50 backbone, attacked classifier, LSTM detector, mean-pooling baseline |
| `eatf/attacks.py` | FGSM, PGD, SquareAttack (ART) and DeepFool, C&W (PyTorch) |
| `eatf/signals.py` | Windows, the four signals, SHAP, Isolation Forest, LID and Mahalanobis baselines |
| `eatf/metrics.py` | Youden threshold, metrics (accuracy, precision, recall, F1, AUC, TPR at fixed FPR), learned fusion |
| `run_features_attacks.py` | Stage 1: ResNet50 features and all attacks |
| `run_seeds.py` | Stage 2: per seed — split, LSTM, SHAP, Isolation Forest, fusion, threshold, baselines, ablations |
| `aggregate.py` | Stage 3: tables over the five seeds |
| `gen_det_norm.py` | Regenerates FGSM, PGD and SquareAttack when earlier clean features exist |
| `analysis/results_at_fixed_tau.py` | Metrics at τ* = 0.4592 |
| `check_setup.py` | Checks libraries and the dataset folders |
| `figures/` | Figures of the paper |

## Installation

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
All experiments were run on CPU. Download the ResNet50 ImageNet weights `resnet50-11ad3fa6.pth` from torchvision.

## Datasets (not included)

Download the datasets from their official pages:

| Dataset | Download | What to use |
|---|---|---|
| VisDrone2019-DET (still images) | https://github.com/VisDrone/VisDrone-Dataset | `VisDrone2019-DET-train` and `VisDrone2019-DET-val` |
| UAVDT (drone video) | https://sites.google.com/view/grli-uavdt/ | `UAV-benchmark-M` (UAVDT-Benchmark-M dataset) |

* **VisDrone2019-DET** — place `VisDrone2019-DET-train` and `VisDrone2019-DET-val` (each with `images/` and `annotations/`) in one folder.
* **UAVDT** — from `UAV-benchmark-M`, prepare `<folder>/<sequence>/imgXXXXXX.jpg` with 20 frames per sequence (every 5th frame) and a `split.json` of the form `{"heldin": [42 sequence names], "zeroday": [8 sequence names]}`.

Please cite the original dataset papers when using them. UAVDT is for research purposes only.

## Reproducing the results

VisDrone2019-DET (seeds 42, 123, 456, 789, 1000):
```
python run_features_attacks.py --data_root <VisDrone folder> --out outputs_det --profile paper_det_norm --weights resnet50-11ad3fa6.pth
python run_seeds.py  --out outputs_det
python aggregate.py  --out outputs_det
python analysis/results_at_fixed_tau.py outputs_det
```
(or `run_all.bat` on Windows / `bash run_all.sh <VisDrone folder> <weights>` on Linux)

UAVDT video:
```
python run_features_attacks.py --data_root <UAVDT folder> --out outputs_uavdt --profile uavdt_norm --weights resnet50-11ad3fa6.pth --head_from outputs_det/head.pt
python run_seeds.py  --out outputs_uavdt
python aggregate.py  --out outputs_uavdt
python analysis/results_at_fixed_tau.py outputs_uavdt
```
Every stage caches its work, so an interrupted run continues where it stopped.

## Figures

| File | Content |
|---|---|
| `Fig1_scenario.png` | UAV traffic-surveillance scenario |
| `Fig2_EATF_pipeline.png` | EATF pipeline |
| `Fig3a_trust_score_heldin.png`, `Fig3b_trust_score_zero_day.png` | Trust-score distributions (held-in, zero-day) |
| `Fig4a_roc_zero_day_visdrone.png`, `Fig4b_roc_zero_day_uavdt.png` | Zero-day ROC curves |
| `Fig5a_threshold_heldin.png`, `Fig5b_threshold_zero_day.png` | Threshold sensitivity |
