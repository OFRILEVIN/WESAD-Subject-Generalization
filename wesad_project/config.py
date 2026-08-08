from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FeatureConfig:
    window_seconds: int = 30
    include_respiration: bool = False
    eda_lowpass_hz: float = 1.0
    eda_tonic_lowpass_hz: float = 0.05
    bvp_frequency_low_hz: float = 0.5
    bvp_frequency_high_hz: float = 4.0


@dataclass(frozen=True)
class ModelConfig:
    models: tuple[str, ...] = ("logreg", "mlp")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    mlp_hidden_layers: tuple[int, ...] = (64, 32)
    mlp_alpha: float = 1e-4
    mlp_learning_rate: float = 1e-3
    mlp_batch_size: int = 32
    mlp_max_iter: int = 150
    mlp_patience: int = 15


@dataclass(frozen=True)
class EvaluationConfig:
    protocols: tuple[str, ...] = ("loso", "random")
    random_test_size: float = 0.2
    random_split_seed: int = 42


@dataclass(frozen=True)
class ExperimentConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
