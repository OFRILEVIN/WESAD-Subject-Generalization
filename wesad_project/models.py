from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig


def preprocessing_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def oversample_training(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target_count = int(np.max(counts))
    selected: list[np.ndarray] = []
    for class_id, count in zip(classes, counts):
        class_indices = np.flatnonzero(y == class_id)
        if count < target_count:
            extra = rng.choice(class_indices, size=target_count - count, replace=True)
            class_indices = np.concatenate([class_indices, extra])
        selected.append(class_indices)
    merged = np.concatenate(selected)
    rng.shuffle(merged)
    return X[merged], y[merged]


def create_model(name: str, seed: int, config: ModelConfig):
    if name == "logreg":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=seed,
        )
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=config.mlp_hidden_layers,
            activation="relu",
            solver="adam",
            alpha=config.mlp_alpha,
            batch_size=config.mlp_batch_size,
            learning_rate_init=config.mlp_learning_rate,
            max_iter=config.mlp_max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=config.mlp_patience,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model: {name}")


def fit_probability_ensemble(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    model_name: str,
    seeds: Sequence[int],
    config: ModelConfig,
    n_classes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    preprocessor = preprocessing_pipeline()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    probability_sum = np.zeros((X_test.shape[0], n_classes), dtype=np.float64)

    for seed in seeds:
        model = create_model(model_name, seed, config)
        train_X, train_y = X_train, y_train
        if model_name == "mlp":
            train_X, train_y = oversample_training(X_train, y_train, seed)
        model.fit(train_X, train_y)
        raw_probabilities = model.predict_proba(X_test)
        aligned = np.zeros_like(probability_sum)
        for column_index, class_id in enumerate(model.classes_):
            aligned[:, int(class_id)] = raw_probabilities[:, column_index]
        probability_sum += aligned

    mean_probabilities = probability_sum / len(seeds)
    predictions = np.argmax(mean_probabilities, axis=1)
    return predictions, mean_probabilities
