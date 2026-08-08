from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .config import FeatureConfig
from .constants import LABEL_NAME, METADATA_COLUMNS, SAMPLING_RATES, TARGET_WESAD_LABELS, WESAD_TO_CLASS
from .io_utils import discover_subject_files, load_pickle, save_json
from .signal_processing import as_1d, basic_stats, dominant_frequency, safe_lowpass, slope_per_second


def eda_features(raw: np.ndarray, config: FeatureConfig) -> dict[str, float]:
    filtered = safe_lowpass(raw, SAMPLING_RATES["EDA"], config.eda_lowpass_hz)
    # Reproducible approximation, not exact cvxEDA.
    tonic = safe_lowpass(filtered, SAMPLING_RATES["EDA"], config.eda_tonic_lowpass_hz, order=2)
    phasic = filtered - tonic
    output: dict[str, float] = {}
    output.update(basic_stats(filtered, "EDA_filtered"))
    output.update(basic_stats(tonic, "EDA_tonic"))
    output.update(basic_stats(phasic, "EDA_phasic"))
    return output


def bvp_features(raw: np.ndarray, config: FeatureConfig) -> dict[str, float]:
    x = as_1d(raw)
    output = basic_stats(x, "BVP")
    output["BVP_dominant_frequency"] = dominant_frequency(
        x,
        SAMPLING_RATES["BVP"],
        config.bvp_frequency_low_hz,
        config.bvp_frequency_high_hz,
    )
    return output


def temperature_features(raw: np.ndarray) -> dict[str, float]:
    x = as_1d(raw)
    output = basic_stats(x, "TEMP")
    output["TEMP_slope"] = slope_per_second(x, SAMPLING_RATES["TEMP"])
    return output


def accelerometer_features(raw: np.ndarray) -> dict[str, float]:
    acc = np.asarray(raw, dtype=np.float64)
    expected = {f"ACC_{signal}_{stat}": np.nan for signal in ("x", "y", "z", "mag") for stat in ("mean", "std", "min", "max")}
    if acc.ndim != 2 or acc.shape[1] < 3:
        return expected
    components = {
        "x": acc[:, 0],
        "y": acc[:, 1],
        "z": acc[:, 2],
        "mag": np.sqrt(np.sum(np.square(acc[:, :3]), axis=1)),
    }
    output: dict[str, float] = {}
    for name, values in components.items():
        output.update(basic_stats(values, f"ACC_{name}"))
    return output


def respiration_features(raw: np.ndarray) -> dict[str, float]:
    return basic_stats(raw, "Resp")


def contiguous_target_segments(labels: np.ndarray) -> Iterable[tuple[int, int, int]]:
    labels = np.asarray(labels).reshape(-1)
    if labels.size == 0:
        return
    start = 0
    current = int(labels[0])
    for index in range(1, labels.size):
        value = int(labels[index])
        if value != current:
            if current in TARGET_WESAD_LABELS:
                yield start, index, current
            start = index
            current = value
    if current in TARGET_WESAD_LABELS:
        yield start, labels.size, current


def slice_seconds(signal: np.ndarray, start_sec: float, end_sec: float, fs: int) -> np.ndarray:
    start = int(round(start_sec * fs))
    end = int(round(end_sec * fs))
    return np.asarray(signal)[start:end]


def extract_feature_window(signal: dict, start_sec: float, end_sec: float, config: FeatureConfig) -> dict[str, float]:
    wrist = signal["wrist"]
    chest = signal["chest"]
    output: dict[str, float] = {}
    output.update(eda_features(slice_seconds(wrist["EDA"], start_sec, end_sec, SAMPLING_RATES["EDA"]), config))
    output.update(bvp_features(slice_seconds(wrist["BVP"], start_sec, end_sec, SAMPLING_RATES["BVP"]), config))
    output.update(temperature_features(slice_seconds(wrist["TEMP"], start_sec, end_sec, SAMPLING_RATES["TEMP"])))
    output.update(accelerometer_features(slice_seconds(wrist["ACC"], start_sec, end_sec, SAMPLING_RATES["ACC"])))
    if config.include_respiration:
        output.update(respiration_features(slice_seconds(chest["Resp"], start_sec, end_sec, SAMPLING_RATES["Resp"])))
    return output


def subject_to_dataframe(subject_id: str, data: dict, config: FeatureConfig) -> pd.DataFrame:
    labels = np.asarray(data["label"]).reshape(-1)
    signal = data["signal"]
    label_window_length = config.window_seconds * SAMPLING_RATES["label"]
    rows: list[dict[str, object]] = []

    for segment_start, segment_end, original_label in contiguous_target_segments(labels):
        full_windows = (segment_end - segment_start) // label_window_length
        for window_index in range(full_windows):
            start_index = segment_start + window_index * label_window_length
            end_index = start_index + label_window_length
            start_sec = start_index / SAMPLING_RATES["label"]
            end_sec = end_index / SAMPLING_RATES["label"]
            row: dict[str, object] = extract_feature_window(signal, start_sec, end_sec, config)
            class_id = WESAD_TO_CLASS[original_label]
            row.update(
                {
                    "subject": subject_id,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "original_label": original_label,
                    "label": class_id,
                    "label_name": LABEL_NAME[class_id],
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def get_feature_columns(dataset: pd.DataFrame) -> list[str]:
    return [column for column in dataset.columns if column not in METADATA_COLUMNS]


def validate_dataset(dataset: pd.DataFrame) -> None:
    required = METADATA_COLUMNS
    missing = required.difference(dataset.columns)
    if missing:
        raise ValueError(f"Dataset is missing metadata columns: {sorted(missing)}")
    if dataset.empty:
        raise ValueError("No 30-second target windows were extracted.")
    unknown_labels = set(dataset["label"].unique()).difference(LABEL_NAME)
    if unknown_labels:
        raise ValueError(f"Unexpected class IDs: {sorted(unknown_labels)}")


def build_feature_dataset(wesad_root, config: FeatureConfig, output_dir) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for subject_id, subject_path in discover_subject_files(wesad_root):
        print(f"Extracting {subject_id}: {subject_path}")
        frame = subject_to_dataframe(subject_id, load_pickle(subject_path), config)
        print(f"  retained clean windows: {len(frame)}")
        frames.append(frame)
    dataset = pd.concat(frames, ignore_index=True)
    validate_dataset(dataset)
    dataset.to_csv(output_dir / "features.csv", index=False)
    dataset.groupby(["subject", "label_name"]).size().unstack(fill_value=0).to_csv(output_dir / "dataset_summary.csv")
    save_json(get_feature_columns(dataset), output_dir / "feature_names.json")
    return dataset
