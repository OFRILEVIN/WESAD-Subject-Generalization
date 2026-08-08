# WESAD Subject-Generalization Project

This project implements a reproducible feature-based baseline inspired by the reviewed WESAD image-coding paper. It is **not** an exact reproduction of the paper's GASF/GADF/MTF RGB pipeline.

## Pipeline

WESAD signals → clean non-overlapping 30-second windows → handcrafted features → train-only imputation/scaling → Logistic Regression or MLP → LOSO and/or random-window evaluation.

## 1. Download WESAD

Download WESAD from the official University of Siegen page or the UCI dataset page, then extract it so that the folder contains paths such as:

```text
WESAD/
  S2/S2.pkl
  S3/S3.pkl
  ...
  S17/S17.pkl
```

Official pages:
- University of Siegen: https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/
- UCI: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection

## 2. Install

Windows PowerShell:

```powershell
cd C:\path\to\wesad_subject_generalization_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Quick extraction test

```powershell
python main.py --wesad-root "C:\Users\adian\Downloads\WESAD" --output-dir "outputs_test" --features-only
```

## 4. Full four-modality experiment

```powershell
python main.py --wesad-root "C:\Users\adian\Downloads\WESAD" --output-dir "outputs_4modal" --models logreg mlp --protocols loso random --seeds 0 1 2 3 4
```

## 5. Include respiration

```powershell
python main.py --wesad-root "C:\Users\adian\Downloads\WESAD" --output-dir "outputs_5modal" --include-respiration --models logreg mlp --protocols loso random
```

## 6. Reuse extracted features

```powershell
python main.py --features-csv "outputs_4modal\features.csv" --output-dir "outputs_rerun" --models logreg mlp --protocols loso
```

## PyCharm

Create a Python run configuration:
- Script path: `main.py`
- Working directory: the project folder
- Parameters:

```text
--wesad-root "C:\Users\adian\Downloads\WESAD" --output-dir "outputs_4modal" --models logreg mlp --protocols loso random
```

`--output-dir` now has a default (`outputs`), but it is recommended to name each experiment explicitly.

## Outputs

- `features.csv`
- `dataset_summary.csv`
- `feature_names.json`
- `run_config.json`
- `per_fold_metrics.csv`
- `per_subject_loso_metrics.csv`
- `summary_metrics.csv`
- `all_predictions.csv`
- confusion-matrix CSV and PNG files
- LOSO F1-by-subject plots
- random-vs-LOSO comparison plot

## Scientific caution

EDA tonic/phasic separation is implemented as a transparent low-pass approximation, not exact cvxEDA. All imputation and scaling are fitted on training data only to prevent leakage.
