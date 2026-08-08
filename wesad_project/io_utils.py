from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd


def load_pickle(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return pickle.load(handle, encoding="latin1")
    except Exception as exc:
        raise RuntimeError(f"Failed to load WESAD pickle: {path}") from exc


def discover_subject_files(root: Path) -> list[tuple[str, Path]]:
    if not root.exists():
        raise FileNotFoundError(f"WESAD root does not exist: {root}")
    found: list[tuple[str, Path]] = []
    for folder in sorted(root.glob("S*"), key=lambda p: p.name):
        if not folder.is_dir():
            continue
        pkl_path = folder / f"{folder.name}.pkl"
        if pkl_path.exists():
            found.append((folder.name, pkl_path))
    if not found:
        raise FileNotFoundError(
            f"No subject files were found under {root}. Expected paths such as S2/S2.pkl."
        )
    return found


def save_json(data: object, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_features_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Features CSV does not exist: {path}")
    return pd.read_csv(path)
