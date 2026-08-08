from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import ExperimentConfig
from .evaluation import run_loso, run_random_window_split, summarize_metrics
from .features import build_feature_dataset, get_feature_columns, validate_dataset
from .io_utils import load_features_csv, save_json
from .reporting import save_confusion_outputs, save_metric_plots


def run_experiment(
    output_dir: Path,
    config: ExperimentConfig,
    wesad_root: Path | None = None,
    features_csv: Path | None = None,
    features_only: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "run_config.json")

    if features_csv is not None:
        dataset = load_features_csv(features_csv)
    elif wesad_root is not None:
        dataset = build_feature_dataset(wesad_root, config.features, output_dir)
    else:
        raise ValueError("Provide either wesad_root or features_csv.")

    validate_dataset(dataset)
    save_json(get_feature_columns(dataset), output_dir / "feature_names.json")
    print(
        f"Dataset: {len(dataset)} windows, {dataset['subject'].nunique()} subjects, "
        f"{len(get_feature_columns(dataset))} features"
    )
    print(dataset["label_name"].value_counts())
    if features_only:
        print(f"Feature extraction completed. Outputs: {output_dir.resolve()}")
        return

    metric_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    for model_name in config.model.models:
        if "loso" in config.evaluation.protocols:
            metrics, predictions = run_loso(dataset, model_name, config.model)
            metric_frames.append(metrics)
            prediction_frames.append(predictions)
        if "random" in config.evaluation.protocols:
            metrics, predictions = run_random_window_split(dataset, model_name, config.model, config.evaluation)
            metric_frames.append(metrics)
            prediction_frames.append(predictions)

    if not metric_frames:
        raise ValueError("No evaluation protocol was selected.")

    metrics = pd.concat(metric_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(output_dir / "per_fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "all_predictions.csv", index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)

    loso = metrics[metrics["protocol"] == "loso"]
    if not loso.empty:
        loso.to_csv(output_dir / "per_subject_loso_metrics.csv", index=False)

    for model_name in config.model.models:
        for protocol in config.evaluation.protocols:
            save_confusion_outputs(predictions, output_dir, model_name, protocol)
    save_metric_plots(metrics, output_dir)

    print("\nSummary")
    print(summary.to_string(index=False))
    print(f"\nSaved outputs to {output_dir.resolve()}")
