from __future__ import annotations

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt, welch


def as_1d(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    return np.ravel(x)


def safe_lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    x = as_1d(x)
    if x.size < max(15, 3 * order):
        return x.copy()
    normalized = cutoff_hz / (fs / 2.0)
    if not 0.0 < normalized < 1.0:
        return x.copy()
    sos = butter(order, normalized, btype="lowpass", output="sos")
    try:
        return sosfiltfilt(sos, x)
    except ValueError:
        return x.copy()


def basic_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    x = as_1d(x)
    finite = x[np.isfinite(x)]
    names = ("mean", "std", "min", "max")
    if finite.size == 0:
        return {f"{prefix}_{name}": np.nan for name in names}
    return {
        f"{prefix}_mean": float(np.mean(finite)),
        f"{prefix}_std": float(np.std(finite, ddof=0)),
        f"{prefix}_min": float(np.min(finite)),
        f"{prefix}_max": float(np.max(finite)),
    }


def slope_per_second(x: np.ndarray, fs: float) -> float:
    x = as_1d(x)
    mask = np.isfinite(x)
    if mask.sum() < 2:
        return np.nan
    time_s = np.arange(x.size, dtype=np.float64) / fs
    return float(np.polyfit(time_s[mask], x[mask], deg=1)[0])


def dominant_frequency(x: np.ndarray, fs: float, low_hz: float, high_hz: float) -> float:
    x = as_1d(x)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return np.nan
    x = detrend(x, type="linear")
    nperseg = min(x.size, max(32, int(fs * 8)))
    frequencies, power = welch(x, fs=fs, nperseg=nperseg)
    valid = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(valid):
        return np.nan
    local_power = power[valid]
    local_frequencies = frequencies[valid]
    return float(local_frequencies[int(np.argmax(local_power))])
