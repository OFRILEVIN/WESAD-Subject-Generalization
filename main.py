#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from wesad_project.config import EvaluationConfig, ExperimentConfig, FeatureConfig, ModelConfig
from wesad_project.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feature-based subject-independent stress recognition on WESAD."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wesad-root", type=Path, help="Folder containing S2/S2.pkl, S3/S3.pkl, ...")
    source.add_argument("--features-csv", type=Path, help="Reuse a previously generated features.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory (default: outputs)")
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--include-respiration", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["logreg", "mlp"], default=["logreg", "mlp"])
    parser.add_argument("--protocols", nargs="+", choices=["loso", "random"], default=["loso", "random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--random-test-size", type=float, default=0.2)
    parser.add_argument("--features-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        features=FeatureConfig(
            window_seconds=args.window_seconds,
            include_respiration=args.include_respiration,
        ),
        model=ModelConfig(
            models=tuple(args.models),
            seeds=tuple(args.seeds),
        ),
        evaluation=EvaluationConfig(
            protocols=tuple(args.protocols),
            random_test_size=args.random_test_size,
        ),
    )
    run_experiment(
        output_dir=args.output_dir,
        config=config,
        wesad_root=args.wesad_root,
        features_csv=args.features_csv,
        features_only=args.features_only,
    )


if __name__ == "__main__":
    main()
