from __future__ import annotations

LABEL_NAME = {0: "amusement", 1: "baseline", 2: "stress"}
WESAD_TO_CLASS = {3: 0, 1: 1, 2: 2}
TARGET_WESAD_LABELS = frozenset(WESAD_TO_CLASS)

SAMPLING_RATES = {
    "label": 700,
    "EDA": 4,
    "BVP": 64,
    "TEMP": 4,
    "ACC": 32,
    "Resp": 700,
}

METADATA_COLUMNS = {
    "subject",
    "start_sec",
    "end_sec",
    "original_label",
    "label",
    "label_name",
}
