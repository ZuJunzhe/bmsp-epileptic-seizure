"""Loading helpers and hand-crafted EEG feature extraction.

Three feature families are extracted for every 178-sample segment:
1. Time domain  : amplitude statistics, Hjorth parameters, line length, ZCR.
2. Frequency    : FFT-based relative band power, spectral shape descriptors.
3. Wavelet      : relative energy of db4 wavelet sub-bands (level 4) + entropy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy.stats import kurtosis, skew

from config import DATA_CSV, FS, N_SAMPLES

SIGNAL_COLS = [f"X{i}" for i in range(1, N_SAMPLES + 1)]

# Bands as suggested by standard EEG practice (delta ... gamma)
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 85.0),
}


def load_raw(csv_path=DATA_CSV):
    """Return (X, y, groups, segment_ids).

    X : float array (n, 178)
    y : int labels 1..5
    groups : recording-level identifier. The original 23.6 s recordings (4097 samples,
             500 recordings, 100 per class) were cut into 23 one-second chunks and
             shuffled; the CSV name has the form "X{chunk}.V{k}.{recording}" or
             "X{chunk}.V{k}". Hence the prefix X1..X23 is the CHUNK index, while the
             V-part (e.g. "V1.791" or "V14") identifies the original recording.
             There are 500 recordings x 23 chunks = 11,500 segments.
    """
    df = pd.read_csv(csv_path)
    ids = df.iloc[:, 0].astype(str)
    parts = ids.str.split(".", n=2, expand=True)
    chunk = parts[0].to_numpy()
    recording = parts[1].where(parts[2].isna(), parts[1] + "." + parts[2]).to_numpy()
    X = df[SIGNAL_COLS].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    return X, y, recording, ids.to_numpy()


def load_chunk_index(csv_path=DATA_CSV):
    """Return the chunk index (1..23) of every segment."""
    ids = pd.read_csv(csv_path, usecols=[0]).iloc[:, 0].astype(str)
    return ids.str.split(".").str[0].to_numpy()


def time_domain_features(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    std = x.std()
    dx = np.diff(x)
    ddx = np.diff(dx)
    var = np.var(x)
    var_dx = np.var(dx) if dx.size else 0.0
    var_ddx = np.var(ddx) if ddx.size else 0.0
    activity = var
    mobility = np.sqrt(var_dx / var) if var > 0 else 0.0
    complexity = (
        np.sqrt(var_ddx / var_dx) / mobility if var_dx > 0 and mobility > 0 else 0.0
    )
    return {
        "mean": mean,
        "std": std,
        "skewness": float(skew(x)),
        "kurtosis": float(kurtosis(x, fisher=True)),
        "rms": float(np.sqrt(np.mean(x**2))),
        "peak_to_peak": float(x.max() - x.min()),
        "mean_abs": float(np.mean(np.abs(x))),
        "log_energy": float(np.log1p(np.sum(x**2))),
        "zero_crossing_rate": float(np.mean(np.diff(np.signbit(x).astype(int)) != 0)),
        "line_length": float(np.mean(np.abs(dx))),
        "hjorth_activity": float(activity),
        "hjorth_mobility": float(mobility),
        "hjorth_complexity": float(complexity),
    }


def frequency_domain_features(x: np.ndarray, fs: float = FS) -> dict:
    x = np.asarray(x, dtype=float)
    n = x.size
    # Periodogram (one-sided); remove DC first so the 0 bin cannot dominate
    xd = x - x.mean()
    fft_vals = np.fft.rfft(xd)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(fft_vals) ** 2) / n
    # keep the physiological band actually present in the recordings (0.5-85 Hz)
    valid = (freqs >= 0.5) & (freqs <= 85.0)
    f = freqs[valid]
    p = psd[valid]
    total = p.sum() + 1e-12

    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (f >= lo) & (f < hi)
        out[f"rel_power_{name}"] = float(p[mask].sum() / total)

    centroid = float((f * p).sum() / total)
    bandwidth = float(np.sqrt(((f - centroid) ** 2 * p).sum() / total))
    pn = p / total
    entropy = float(-(pn * np.log2(pn + 1e-12)).sum() / np.log2(pn.size))
    cumulative = np.cumsum(pn)
    edge95 = float(f[np.searchsorted(cumulative, 0.95)])
    peak_freq = float(f[int(np.argmax(p))])
    out.update(
        {
            "total_power_log": float(np.log1p(psd.sum())),
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth,
            "spectral_entropy": entropy,
            "spectral_edge_95": edge95,
            "peak_frequency": peak_freq,
        }
    )
    return out


def wavelet_features(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> dict:
    coeffs = pywt.wavedec(np.asarray(x, dtype=float), wavelet, level=level, mode="symmetric")
    # coeffs = [cA4, cD4, cD3, cD2, cD1]
    names = ["A4", "D4", "D3", "D2", "D1"]
    energies = np.array([np.sum(c**2) for c in coeffs], dtype=float)
    total = energies.sum() + 1e-12
    out = {f"wav_rel_energy_{nm}": float(e / total) for nm, e in zip(names, energies)}
    p = energies / total
    out["wav_entropy"] = float(-(p * np.log2(p + 1e-12)).sum() / np.log2(len(p)))
    return out


def extract_feature_table(X: np.ndarray, y: np.ndarray, fs: float = FS) -> pd.DataFrame:
    rows = []
    for seg in X:
        feat = {}
        feat.update(time_domain_features(seg))
        feat.update(frequency_domain_features(seg, fs=fs))
        feat.update(wavelet_features(seg))
        rows.append(feat)
    df = pd.DataFrame(rows)
    df.insert(0, "label", y)
    return df


if __name__ == "__main__":
    X, y, groups, _ = load_raw()
    feat_df = extract_feature_table(X, y)
    print(feat_df.shape)
    print(feat_df.columns.tolist())
    print(feat_df.describe().T.head(40).to_string())
    print("any NaN:", feat_df.isna().any().any())