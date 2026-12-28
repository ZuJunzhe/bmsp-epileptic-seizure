"""Exploratory data analysis: summary statistics and EDA figures."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR, RES_DIR, CLASS_NAMES_5, ensure_dirs
from features import load_raw


def run_eda() -> None:
    ensure_dirs()
    X, y, groups, ids = load_raw()
    n, n_samples = X.shape

    uniq_groups = sorted(set(groups))
    rec_label = pd.Series(y, index=groups).groupby(level=0).agg(["nunique", "first", "size"])
    rec_class_counts = rec_label["first"].value_counts().sort_index().to_dict()
    summary = {
        "n_segments": int(n),
        "n_time_points": int(n_samples),
        "sampling_frequency_hz": 173.61,
        "segment_duration_s": round(n_samples / 173.61, 2),
        "label_counts": {CLASS_NAMES_5[k]: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "binary_counts": {"Seizure": int((y == 1).sum()), "Non-seizure": int((y != 1).sum())},
        "n_recordings": len(uniq_groups),
        "chunks_per_recording": int(rec_label["size"].unique()[0])
        if rec_label["size"].nunique() == 1
        else "varies",
        "recordings_per_class": {CLASS_NAMES_5[k]: int(v) for k, v in rec_class_counts.items()},
        "chunks_per_class": {CLASS_NAMES_5[k]: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "max_distinct_labels_per_recording": int(rec_label["nunique"].max()),
        "missing_values": int(np.isnan(X).sum()),
        "amplitude_min": float(X.min()),
        "amplitude_max": float(X.max()),
        "amplitude_mean": float(X.mean()),
        "amplitude_std": float(X.std()),
    }
    with open(RES_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    rec_label.rename(columns={"first": "label", "size": "n_chunks", "nunique": "n_labels"})[
        ["label", "n_chunks"]
    ].rename_axis("recording").to_csv(RES_DIR / "recording_summary.csv")
    print(json.dumps(summary, indent=2))

    # ---- Figure 1: class distribution ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    counts5 = pd.Series(y).value_counts().sort_index()
    labels = [CLASS_NAMES_5[k] for k in counts5.index]
    bars = axes[0].bar(labels, counts5.values, color=plt.cm.Set2(np.arange(5)))
    axes[0].set_title("(a) 5-class distribution")
    axes[0].set_ylabel("Number of segments")
    axes[0].tick_params(axis="x", rotation=20)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 20, int(b.get_height()),
                     ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, counts5.max() * 1.15)

    bcounts = pd.Series(np.where(y == 1, "Seizure", "Non-seizure")).value_counts()
    bars2 = axes[1].bar(bcounts.index, bcounts.values, color=["#d95f02", "#4c78a8"])
    axes[1].set_title("(b) Binary task distribution")
    axes[1].set_ylabel("Number of segments")
    for b in bars2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 20, int(b.get_height()),
                     ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, bcounts.max() * 1.15)
    fig.suptitle("Dataset class balance (11,500 segments, 178 samples each)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_class_distribution.png", dpi=200)
    plt.close(fig)

    # ---- Figure 2: one sample waveform per class ----
    fig, axes = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    t = np.arange(n_samples) / 173.61
    for k in range(1, 6):
        idx = int(np.where(y == k)[0][0])
        ax = axes[k - 1]
        ax.plot(t, X[idx], lw=0.9, color=plt.cm.Set1(k - 1))
        ax.set_ylabel("Amplitude (a.u.)")
        ax.set_title(f"Class {k}: {CLASS_NAMES_5[k]} (segment #{idx}, original id: {ids[idx]})", fontsize=10)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Example EEG segments from each class", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sample_waveforms.png", dpi=200)
    plt.close(fig)
    print("Saved EDA figures to", FIG_DIR)


if __name__ == "__main__":
    run_eda()