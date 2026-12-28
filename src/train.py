"""Model training, cross-validation, evaluation tables and result figures."""
from __future__ import annotations

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import FEATURE_CSV, FIG_DIR, RES_DIR, SEED, ensure_dirs

MODEL_ORDER = ["Logistic Regression", "SVM (RBF)", "Random Forest", "Hist Gradient Boosting", "MLP"]


def get_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=SEED)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=-1, min_samples_leaf=2
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=SEED
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-4, batch_size=128,
                max_iter=300, early_stopping=True, n_iter_no_change=15,
                random_state=SEED,
            )),
        ]),
    }


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def run_cv(model, X, y, cv, groups=None, task="binary"):
    """Manual CV loop collecting fold metrics and out-of-fold predictions."""
    n = len(y)
    if task == "binary":
        oof_pred = np.zeros(n, dtype=int)
        oof_score = np.zeros(n, dtype=float)
    else:
        n_classes = len(np.unique(y))
        oof_pred = np.zeros(n, dtype=int)
        oof_score = np.zeros((n, n_classes), dtype=float)
    fold_rows = []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        est = clone(model)
        t0 = time.time()
        est.fit(X[tr], y[tr])
        fit_s = time.time() - t0
        pred = est.predict(X[te])
        oof_pred[te] = pred
        sc = _scores(est, X[te])

        if task == "binary":
            s = sc[:, 1] if (sc is not None and sc.ndim == 2) else sc
            oof_score[te] = s
            row = {
                "fold": fold,
                "accuracy": accuracy_score(y[te], pred),
                "precision": precision_score(y[te], pred, zero_division=0),
                "recall": recall_score(y[te], pred, zero_division=0),
                "f1": f1_score(y[te], pred, zero_division=0),
                "roc_auc": roc_auc_score(y[te], s),
                "fit_seconds": round(fit_s, 2),
            }
        else:
            oof_score[te] = sc
            row = {
                "fold": fold,
                "accuracy": accuracy_score(y[te], pred),
                "macro_precision": precision_score(y[te], pred, average="macro", zero_division=0),
                "macro_recall": recall_score(y[te], pred, average="macro", zero_division=0),
                "macro_f1": f1_score(y[te], pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(y[te], pred, average="weighted", zero_division=0),
                "fit_seconds": round(fit_s, 2),
            }
        fold_rows.append(row)
    return pd.DataFrame(fold_rows), oof_pred, oof_score


def summarise_folds(folds: pd.DataFrame) -> dict:
    out = {}
    for col in folds.columns:
        if col in ("fold", "fit_seconds"):
            continue
        out[f"{col}_mean"] = folds[col].mean()
        out[f"{col}_std"] = folds[col].std(ddof=1)
    out["fit_seconds_mean"] = folds["fit_seconds"].mean()
    return out


def oof_metrics_binary(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy_oof": accuracy_score(y, pred),
        "precision_oof": precision_score(y, pred, zero_division=0),
        "recall_oof": recall_score(y, pred, zero_division=0),
        "specificity_oof": tn / (tn + fp),
        "f1_oof": f1_score(y, pred, zero_division=0),
        "roc_auc_oof": roc_auc_score(y, score),
    }


def oof_metrics_multi(y, pred):
    return {
        "accuracy_oof": accuracy_score(y, pred),
        "macro_precision_oof": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall_oof": recall_score(y, pred, average="macro", zero_division=0),
        "macro_f1_oof": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1_oof": f1_score(y, pred, average="weighted", zero_division=0),
    }


def plot_feature_boxplots(feat_df: pd.DataFrame):
    cols = [
        ("rms", "RMS amplitude"),
        ("line_length", "Line length"),
        ("hjorth_complexity", "Hjorth complexity"),
        ("rel_power_delta", "Relative delta power"),
        ("spectral_centroid", "Spectral centroid (Hz)"),
        ("wav_rel_energy_D3", "Wavelet D3 relative energy"),
    ]
    names = {1: "Seizure", 2: "Tumor", 3: "Healthy", 4: "Eyes closed", 5: "Eyes open"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (col, title) in zip(axes.ravel(), cols):
        data = [feat_df.loc[feat_df["label"] == k, col].values for k in range(1, 6)]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                        tick_labels=[names[k] for k in range(1, 6)])
        for patch, color in zip(bp["boxes"], plt.cm.Set2(np.arange(5))):
            patch.set_facecolor(color)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Distributions of representative features across the five classes", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_feature_distributions.png", dpi=200)
    plt.close(fig)


def main():
    ensure_dirs()
    feat_df = pd.read_csv(FEATURE_CSV)
    y5 = feat_df["label"].to_numpy(dtype=int)
    feature_cols = [c for c in feat_df.columns if c != "label"]
    X = feat_df[feature_cols].to_numpy(dtype=float)
    y_bin = (y5 == 1).astype(int)

    # groups are appended when the feature table is built; recover from raw CSV
    from features import load_raw
    _, _, groups, _ = load_raw()
    assert len(groups) == len(feat_df) and (load_raw()[1] == y5).all()

    models = get_models()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # Recording-level grouped CV: all 23 chunks of a recording always stay in the
    # same fold; folds are also stratified by class (100 recordings per class).
    gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    all_summary = {}
    binary_preds, binary_scores, multi_preds, multi_scores = {}, {}, {}, {}
    report_lines = []

    for task in ["binary_stratified", "binary_grouped", "multiclass"]:
        rows = []
        for name in MODEL_ORDER:
            t0 = time.time()
            if task == "binary_stratified":
                folds, oof_p, oof_s = run_cv(models[name], X, y_bin, skf, task="binary")
                s = summarise_folds(folds) | oof_metrics_binary(y_bin, oof_p, oof_s)
                binary_preds[name], binary_scores[name] = oof_p, oof_s
                folds.to_csv(RES_DIR / f"folds_binary_stratified_{name.replace(' ', '_').lower()}.csv", index=False)
            elif task == "binary_grouped":
                folds, oof_p, oof_s = run_cv(models[name], X, y_bin, gkf, groups=groups, task="binary")
                s = summarise_folds(folds) | oof_metrics_binary(y_bin, oof_p, oof_s)
                folds.to_csv(RES_DIR / f"folds_binary_grouped_{name.replace(' ', '_').lower()}.csv", index=False)
            else:
                folds, oof_p, oof_s = run_cv(models[name], X, y5 - 1, skf, task="multiclass")
                s = summarise_folds(folds) | oof_metrics_multi(y5 - 1, oof_p)
                multi_preds[name], multi_scores[name] = oof_p, oof_s
                folds.to_csv(RES_DIR / f"folds_multiclass_{name.replace(' ', '_').lower()}.csv", index=False)
            s["model"] = name
            rows.append(s)
            print(f"[{task}] {name:24s} done in {time.time() - t0:.1f}s  "
                  f"acc_oof={s['accuracy_oof']:.4f}  "
                  f"f1/macroF1={s.get('f1_oof', s.get('macro_f1_oof', float('nan'))):.4f}")
        df = pd.DataFrame(rows).set_index("model").loc[MODEL_ORDER].reset_index()
        df.to_csv(RES_DIR / f"metrics_{task}.csv", index=False)
        all_summary[task] = df.set_index("model").round(4).to_dict(orient="index")

    with open(RES_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2)

    # ---------------- plots ----------------
    plot_feature_boxplots(feat_df)

    # Fig 4: model comparison
    b_df = pd.read_csv(RES_DIR / "metrics_binary_stratified.csv").set_index("model").loc[MODEL_ORDER]
    m_df = pd.read_csv(RES_DIR / "metrics_multiclass.csv").set_index("model").loc[MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    x = np.arange(len(MODEL_ORDER))
    w = 0.38
    axes[0].bar(x - w / 2, b_df["f1_mean"], w, yerr=b_df["f1_std"], capsize=3, label="F1 (seizure class)")
    axes[0].bar(x + w / 2, b_df["roc_auc_mean"], w, yerr=b_df["roc_auc_std"], capsize=3, label="ROC-AUC")
    axes[0].set_xticks(x, MODEL_ORDER, rotation=20, ha="right", fontsize=9)
    axes[0].set_title("(a) Binary task (stratified 5-fold CV)")
    axes[0].set_ylabel("Score (mean ± SD over folds)")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(x - w / 2, m_df["accuracy_mean"], w, yerr=m_df["accuracy_std"], capsize=3, label="Accuracy")
    axes[1].bar(x + w / 2, m_df["macro_f1_mean"], w, yerr=m_df["macro_f1_std"], capsize=3, label="Macro-F1")
    axes[1].set_xticks(x, MODEL_ORDER, rotation=20, ha="right", fontsize=9)
    axes[1].set_title("(b) Five-class task (stratified 5-fold CV)")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3, axis="y")
    axes[0].set_ylim(0.5, 1.02)
    axes[1].set_ylim(0.5, 1.02)
    fig.suptitle("Classifier comparison", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_model_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 5: confusion matrices of best models (OOF)
    best_bin = b_df["f1_oof"].idxmax()
    best_multi = m_df["macro_f1_oof"].idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ConfusionMatrixDisplay.from_predictions(
        y_bin, binary_preds[best_bin], display_labels=["Non-seizure", "Seizure"],
        ax=axes[0], colorbar=False, values_format="d", cmap="Blues",
    )
    axes[0].set_title(f"(a) Binary task - {best_bin}")
    labels5 = ["Seizure", "Tumor", "Healthy", "Eyes closed", "Eyes open"]
    ConfusionMatrixDisplay.from_predictions(
        y5 - 1, multi_preds[best_multi], display_labels=labels5,
        ax=axes[1], colorbar=False, values_format="d", cmap="Blues", xticks_rotation=25,
    )
    axes[1].set_title(f"(b) Five-class task - {best_multi}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_confusion_matrices.png", dpi=200)
    plt.close(fig)

    # Fig 6: ROC curves (binary)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for name in MODEL_ORDER:
        fpr, tpr, _ = roc_curve(y_bin, binary_scores[name])
        auc = roc_auc_score(y_bin, binary_scores[name])
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - binary seizure detection (out-of-fold predictions)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_roc_binary.png", dpi=200)
    plt.close(fig)

    # Fig 7: stratified vs grouped CV
    g_df = pd.read_csv(RES_DIR / "metrics_binary_grouped.csv").set_index("model").loc[MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(MODEL_ORDER))
    w = 0.36
    ax.bar(x - w / 2, b_df["f1_oof"], w, label="Stratified 5-fold (chunks split at random)")
    ax.bar(x + w / 2, g_df["f1_oof"], w, label="Grouped 5-fold (unseen recordings)")
    for i, (a, b) in enumerate(zip(b_df["f1_oof"], g_df["f1_oof"])):
        ax.text(i - w / 2, a + 0.004, f"{a:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, b + 0.004, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, MODEL_ORDER, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Seizure-class F1 (out-of-fold)")
    ax.set_title("Effect of evaluation protocol on binary seizure detection")
    ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_group_cv_comparison.png", dpi=200)
    plt.close(fig)

    # Fig 8: Random Forest feature importance (5-class)
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, min_samples_leaf=2)
    rf.fit(X, y5 - 1)
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    imp.to_csv(RES_DIR / "rf_feature_importance.csv", header=["importance"])
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.index, top.values, color="#4c78a8")
    ax.set_xlabel("Mean decrease in impurity (Gini importance)")
    ax.set_title("Random Forest feature importance (top 15, five-class model)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_feature_importance.png", dpi=200)
    plt.close(fig)

    # classification reports of the best models
    with open(RES_DIR / "classification_report_binary_best.txt", "w", encoding="utf-8") as f:
        f.write(f"Best binary model (by OOF F1): {best_bin}\n\n")
        f.write(classification_report(y_bin, binary_preds[best_bin],
                                      target_names=["Non-seizure", "Seizure"], digits=4))
    with open(RES_DIR / "classification_report_multiclass_best.txt", "w", encoding="utf-8") as f:
        f.write(f"Best five-class model (by OOF macro-F1): {best_multi}\n\n")
        f.write(classification_report(y5 - 1, multi_preds[best_multi],
                                      target_names=labels5, digits=4))
        cm = confusion_matrix(y5 - 1, multi_preds[best_multi])
        f.write("\nConfusion matrix (rows=true, cols=pred), order: " + ", ".join(labels5) + "\n")
        f.write(str(cm))

    meta = {"best_binary_model": best_bin, "best_multiclass_model": best_multi,
            "n_features": len(feature_cols), "feature_names": feature_cols}
    with open(RES_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Best binary:", best_bin, "| Best 5-class:", best_multi)
    print("All results saved to", RES_DIR)


if __name__ == "__main__":
    main()