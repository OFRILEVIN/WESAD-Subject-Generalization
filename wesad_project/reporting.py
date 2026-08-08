from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .constants import LABEL_NAME
from .evaluation import confusion_tables


def save_confusion_outputs(predictions: pd.DataFrame, output_dir: Path, model: str, protocol: str) -> None:
    counts, normalized = confusion_tables(predictions, model, protocol)
    counts.to_csv(output_dir / f"confusion_matrix_{model}_{protocol}.csv")
    normalized.to_csv(output_dir / f"confusion_matrix_normalized_{model}_{protocol}.csv")

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(normalized.to_numpy(), vmin=0, vmax=1)
    names = [LABEL_NAME[index] for index in range(3)]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Normalized confusion matrix — {model}, {protocol}")
    for row in range(3):
        for column in range(3):
            ax.text(column, row, f"{normalized.iloc[row, column]:.2f}\n(n={counts.iloc[row, column]})", ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_normalized_{model}_{protocol}.png", dpi=200)
    plt.close(fig)


def save_metric_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    loso = metrics[metrics["protocol"] == "loso"]
    for model in loso["model"].unique():
        subset = loso[loso["model"] == model].sort_values("test_subject")
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(subset["test_subject"], subset["macro_f1"])
        mean_f1 = subset["macro_f1"].mean()
        ax.axhline(mean_f1, linestyle="--", label=f"Mean={mean_f1:.3f}")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Held-out subject")
        ax.set_ylabel("Macro F1")
        ax.set_title(f"LOSO macro-F1 by subject — {model}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"f1_by_subject_{model}.png", dpi=200)
        plt.close(fig)

    grouped = metrics.groupby(["model", "protocol"], as_index=False)["macro_f1"].mean()
    if not grouped.empty:
        labels = [f"{row.model}\n{row.protocol}" for row in grouped.itertuples()]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(labels, grouped["macro_f1"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Macro F1")
        ax.set_title("Random-window versus subject-independent evaluation")
        fig.tight_layout()
        fig.savefig(output_dir / "protocol_comparison.png", dpi=200)
        plt.close(fig)
