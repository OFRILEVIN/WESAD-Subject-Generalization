from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from .config import EvaluationConfig, ModelConfig
from .constants import LABEL_NAME
from .features import get_feature_columns
from .models import fit_probability_ensemble


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def prediction_frame(test: pd.DataFrame, y_pred: np.ndarray, probabilities: np.ndarray, model: str, protocol: str) -> pd.DataFrame:
    output = test[["subject", "start_sec", "end_sec", "label", "label_name"]].copy()
    output["predicted_label"] = y_pred
    output["predicted_name"] = [LABEL_NAME[int(value)] for value in y_pred]
    output[["p_amusement", "p_baseline", "p_stress"]] = probabilities
    output["model"] = model
    output["protocol"] = protocol
    return output


def run_loso(dataset: pd.DataFrame, model_name: str, model_config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = get_feature_columns(dataset)
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []

    for test_subject in sorted(dataset["subject"].unique()):
        train = dataset[dataset["subject"] != test_subject]
        test = dataset[dataset["subject"] == test_subject]
        y_pred, probabilities = fit_probability_ensemble(
            train[features].to_numpy(),
            train["label"].to_numpy(),
            test[features].to_numpy(),
            model_name,
            model_config.seeds,
            model_config,
        )
        y_true = test["label"].to_numpy()
        row: dict[str, object] = {
            "protocol": "loso",
            "model": model_name,
            "test_subject": test_subject,
            "n_test": len(test),
        }
        row.update(metric_row(y_true, y_pred))
        metric_rows.append(row)
        prediction_rows.append(prediction_frame(test, y_pred, probabilities, model_name, "loso"))
        print(f"LOSO {model_name} {test_subject}: macro-F1={row['macro_f1']:.4f}")

    return pd.DataFrame(metric_rows), pd.concat(prediction_rows, ignore_index=True)


def run_random_window_split(
    dataset: pd.DataFrame,
    model_name: str,
    model_config: ModelConfig,
    evaluation_config: EvaluationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = get_feature_columns(dataset)
    train_indices, test_indices = train_test_split(
        np.arange(len(dataset)),
        test_size=evaluation_config.random_test_size,
        random_state=evaluation_config.random_split_seed,
        stratify=dataset["label"],
    )
    train = dataset.iloc[train_indices]
    test = dataset.iloc[test_indices]
    y_pred, probabilities = fit_probability_ensemble(
        train[features].to_numpy(),
        train["label"].to_numpy(),
        test[features].to_numpy(),
        model_name,
        model_config.seeds,
        model_config,
    )
    y_true = test["label"].to_numpy()
    row: dict[str, object] = {
        "protocol": "random",
        "model": model_name,
        "test_subject": "mixed",
        "n_test": len(test),
    }
    row.update(metric_row(y_true, y_pred))
    return pd.DataFrame([row]), prediction_frame(test, y_pred, probabilities, model_name, "random")


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    names = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    rows: list[dict[str, object]] = []
    for (model, protocol), group in metrics.groupby(["model", "protocol"]):
        row: dict[str, object] = {"model": model, "protocol": protocol, "n_folds": len(group)}
        for name in names:
            row[f"{name}_mean"] = group[name].mean()
            row[f"{name}_std"] = group[name].std(ddof=1) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_tables(predictions: pd.DataFrame, model: str, protocol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = predictions[(predictions["model"] == model) & (predictions["protocol"] == protocol)]
    cm = confusion_matrix(subset["label"], subset["predicted_label"], labels=[0, 1, 2])
    names = [LABEL_NAME[index] for index in range(3)]
    counts = pd.DataFrame(cm, index=names, columns=names)
    denominators = cm.sum(axis=1, keepdims=True)
    normalized_array = np.divide(cm, denominators, out=np.zeros_like(cm, dtype=float), where=denominators != 0)
    normalized = pd.DataFrame(normalized_array, index=names, columns=names)
    return counts, normalized
