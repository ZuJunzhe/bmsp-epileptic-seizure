# EEG-Based Epileptic Seizure Detection Using Time-Frequency Features and Classical Machine Learning

**Course:** Biomedical Signal Processing (Course Design Project)
**Student:** Junzhe Zu (祖俊哲) · Student ID: 2315104042 · Class: Integrated Circuits Class 2 (集成2班)
**Date:** December 2026

---

## 1. Overview

This project builds a complete and reproducible biomedical signal processing pipeline on the public
**Epileptic Seizure Recognition** EEG dataset (11,500 segments, 178 samples each, 5 classes).
I try to answer two questions:

1. **Binary task:** If I only use simple features from the time, frequency and wavelet domains, and
   classical machine learning models, how well can I tell seizure segments from non-seizure segments?
2. **Five-class task:** If the non-seizure segments are split into four states (tumour region, healthy
   area, eyes closed, eyes open), which classes are easy to confuse, and why?

The pipeline follows the required steps:
**understand the data → preprocess → extract features → classify and analyse**.

## 2. Dataset

| Item | Value |
|---|---|
| Source | Kaggle: `harunshimanto/epileptic-seizure-recognition` (from the Bonn EEG database, Andrzejak et al., 2001) |
| Samples | 11,500 segments, 178 time points each |
| Sampling rate | 173.61 Hz (about 1.03 s per segment, frequency resolution about 0.98 Hz) |
| Labels | 1 = seizure activity; 2 = tumour region; 3 = healthy brain area; 4 = eyes closed; 5 = eyes open (from the Kaggle description) |
| Class balance | 2,300 segments per class (binary: 2,300 seizure vs 9,200 non-seizure) |
| Original recordings | 500 recordings (100 per class), each 23.6 s / 4,097 samples, cut into 23 shuffled 1-s chunks |
| Segment identifier | `X{chunk}.{recording_id}`, e.g. `X21.V1.791` = chunk 21 of recording `V1.791`, or `X8.V11`. **`X1`–`X23` is the chunk index, not a subject** |
| Missing values | 0 |

> Note: the course slide says each segment is about 23.6 s. That is the length of the original recording.
> The Kaggle release cuts each 4,097-sample recording into 23 chunks of 178 samples (about 1.03 s each;
> also explained on the Kaggle page). So all spectral calculations use 173.61 Hz and a 0.98 Hz bin spacing.

## 3. Method

### 3.1 Preprocessing

- Check the file: 178 numeric sample columns, labels in 1–5, no missing values.
- No extra band-pass filter: the recordings are already limited to 0.5–85 Hz.
- Feature scaling (`StandardScaler`) is put **inside each cross-validation fold** for Logistic Regression,
  SVM and MLP, so the scaler only sees the training folds. Tree models do not need scaling.
- The mean is removed before the FFT, so the zero-frequency bin will not dominate the spectrum.

### 3.2 Feature extraction (30 features per segment)

| Family | Count | Features |
|---|---|---|
| Time domain | 13 | mean, std, skewness, kurtosis, RMS, peak-to-peak, mean absolute amplitude, log energy, zero-crossing rate, line length, Hjorth activity, Hjorth mobility, Hjorth complexity |
| Frequency domain (FFT, 0.5–85 Hz) | 11 | relative band power in delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), gamma (30–85 Hz); log total power; spectral centroid; spectral bandwidth; normalized spectral entropy; spectral edge frequency (95%); peak frequency |
| Wavelet (db4, level 4) | 6 | relative energy of sub-bands A4, D4, D3, D2, D1; wavelet entropy |

### 3.3 Classifiers

Five classifiers are compared, all with random seed 42:

| Model | Setting |
|---|---|
| Logistic Regression | L2 penalty, max_iter = 3000, features standardized |
| SVM (RBF) | C = 10, gamma = "scale", features standardized |
| Random Forest | 300 trees, min_samples_leaf = 2 |
| Hist Gradient Boosting | 300 iterations, learning rate 0.08 |
| MLP | hidden layers (64, 32), early stopping, batch size 128 |

### 3.4 Evaluation protocol

- **Stratified 5-fold cross-validation** (shuffled, seed 42) for both tasks. This is the usual
  segment-level test and can be compared with most published results on this Kaggle dataset.
- **Recording-level grouped 5-fold cross-validation** (`StratifiedGroupKFold` by recording ID) for the
  binary task. All 23 chunks of a recording stay in one fold. Because chunks of one recording are very
  similar, the random split is too optimistic; this grouped test gives the honest result for new recordings.
- Metrics: accuracy, precision, recall, F1 (seizure class), specificity and ROC-AUC for the binary task;
  accuracy, macro-precision, macro-recall, macro-F1 and weighted F1 for the five-class task. Confusion
  matrices, ROC curves and per-class reports are computed from out-of-fold (OOF) predictions. F1 is reported
  together with accuracy because the binary task is imbalanced (1 : 4).

## 4. Results

### 4.1 Binary task — seizure vs non-seizure (stratified 5-fold CV, OOF)

| Model | Accuracy | F1 (seizure) | ROC-AUC | Specificity |
|---|---|---|---|---|
| Logistic Regression | 0.9813 ± 0.0023 | 0.9530 ± 0.0059 | 0.9975 | 0.9897 |
| **SVM (RBF)** | **0.9907 ± 0.0021** | **0.9766 ± 0.0053** | 0.9989 | 0.9952 |
| Random Forest | 0.9865 ± 0.0012 | 0.9661 ± 0.0031 | 0.9983 | 0.9930 |
| Hist Gradient Boosting | 0.9897 ± 0.0018 | 0.9743 ± 0.0045 | **0.9991** | 0.9937 |
| MLP | 0.9887 ± 0.0018 | 0.9717 ± 0.0044 | 0.9989 | 0.9938 |

Best model: **SVM (RBF)**. It finds 2,237 of 2,300 seizure segments (recall 0.9726), and only 44 of 9,200
non-seizure segments are wrongly flagged (precision 0.9807).

### 4.2 Binary task — recording-level grouped 5-fold CV (unseen recordings)

| Model | Accuracy | F1 (seizure) | ROC-AUC | Δ F1 vs stratified |
|---|---|---|---|---|
| Logistic Regression | 0.9785 ± 0.0023 | 0.9460 ± 0.0061 | 0.9958 | −0.0070 |
| SVM (RBF) | 0.9823 ± 0.0026 | 0.9554 ± 0.0072 | 0.9970 | −0.0212 |
| Random Forest | 0.9813 ± 0.0085 | 0.9529 ± 0.0227 | 0.9965 | −0.0132 |
| Hist Gradient Boosting | 0.9820 ± 0.0066 | 0.9547 ± 0.0178 | 0.9974 | −0.0196 |
| MLP | 0.9821 ± 0.0030 | 0.9550 ± 0.0077 | 0.9958 | −0.0166 |

When all 23 chunks of a recording stay in one fold, the seizure-class F1 drops by 0.7–2.1 points
(accuracy from about 0.99 to about 0.98). This shows that part of the stratified-CV result comes from
similar chunks of the same recording being in both training and test folds. Under the grouped test, SVM,
MLP and Histogram Gradient Boosting are almost the same at the top (F1 about 0.955).

### 4.3 Five-class task (stratified 5-fold CV, OOF)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 0.7470 ± 0.0116 | 0.7457 ± 0.0112 |
| SVM (RBF) | 0.7918 ± 0.0157 | 0.7905 ± 0.0159 |
| Random Forest | 0.8012 ± 0.0065 | 0.8005 ± 0.0067 |
| **Hist Gradient Boosting** | **0.8210 ± 0.0077** | **0.8209 ± 0.0076** |
| MLP | 0.7916 ± 0.0091 | 0.7908 ± 0.0092 |

Best model: **Hist Gradient Boosting**. Per-class OOF results:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Seizure | 0.9764 | 0.9717 | 0.9741 |
| Tumour region | 0.7151 | 0.6887 | 0.7017 |
| Healthy area | 0.7114 | 0.7243 | 0.7178 |
| Eyes closed | 0.8979 | 0.8526 | 0.8747 |
| Eyes open | 0.8077 | 0.8674 | 0.8365 |

Most errors are between **tumour region ↔ healthy area** (577 + 515 segments) and between
**eyes closed ↔ eyes open** (302 + 177 segments). Seizure segments are still the easiest to detect.

### 4.4 Feature importance (Random Forest, five-class model)

Top Gini importances: `hjorth_complexity` (0.085), `std` (0.071), `total_power_log` (0.069),
`line_length` (0.058), `hjorth_activity` (0.058), `hjorth_mobility` (0.056), `peak_to_peak` (0.048),
`spectral_centroid` (0.044), `rms` (0.042), `rel_power_beta` (0.040). Full table in
`results/rf_feature_importance.csv`.

### 4.5 Figures

| File | Content |
|---|---|
| `figures/fig1_class_distribution.png` | 5-class and binary class balance |
| `figures/fig2_sample_waveforms.png` | One example EEG segment per class |
| `figures/fig3_feature_distributions.png` | Feature distributions across classes |
| `figures/fig4_model_comparison.png` | Model comparison (binary and five-class) |
| `figures/fig5_confusion_matrices.png` | Confusion matrices of the best models |
| `figures/fig6_roc_binary.png` | ROC curves, binary task |
| `figures/fig7_group_cv_comparison.png` | Stratified vs grouped CV |
| `figures/fig8_feature_importance.png` | Top-15 Random Forest feature importances |

## 5. Repository structure

```
bmsp-epileptic-seizure/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                 # data source and download steps (CSV not committed)
├── src/
│   ├── config.py                 # paths, constants, class names
│   ├── features.py               # loading + 30 hand-made features
│   ├── eda.py                    # summary statistics + EDA figures
│   ├── train.py                  # CV experiments, metrics tables, result figures
│   └── run_all.py                # one command to run the whole pipeline
├── figures/                      # generated figures (PNG)
├── results/                      # metric tables, reports, logs (CSV/JSON/TXT)
├── report/
│   ├── cover/                    # official cover template + filled covers
│   ├── report.html               # English report body (source of the PDF)
│   ├── build_pdfs.py             # cover + report + README -> PDF files
│   └── BMSP_Report_2315104042_ZuJunzhe.pdf
└── docs/
    ├── code_documentation.html   # README rendered to HTML
    └── BMSP_CodeDocumentation_2315104042_ZuJunzhe.pdf   # cover + README rendered to PDF
```

## 6. How to run

Tested with **Python 3.11** on Windows, CPU only. The full pipeline takes about 1.5 minutes.

```bash
# 1. (optional) create an environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 2. install dependencies
pip install -r requirements.txt

# 3. download the dataset into data/ (see data/README.md), then run everything
cd src
python run_all.py
```

You can also run single steps:

```bash
cd src
python eda.py          # EDA summary + figures 1-2
python features.py     # inspect the feature table only
python train.py        # needs results/features.csv; produces metrics + figures 3-8
```

The last lines of the console output should be:

```
Best binary: SVM (RBF) | Best 5-class: Hist Gradient Boosting
Pipeline finished in ~87s
```

### Output files

| Path | Description |
|---|---|
| `results/eda_summary.json` | dataset summary statistics |
| `results/features.csv` | feature table (11,500 × 30 features + label) |
| `results/metrics_binary_stratified.csv` | per-model metrics, binary stratified CV |
| `results/metrics_binary_grouped.csv` | per-model metrics, binary recording-level grouped CV |
| `results/metrics_multiclass.csv` | per-model metrics, five-class CV |
| `results/classification_report_*_best.txt` | per-class report + confusion matrix of best models |
| `results/rf_feature_importance.csv` | Random Forest Gini importance of all 30 features |
| `figures/*.png` | all 8 figures |

## 7. Reproducibility notes

- All random operations use `random_state = 42`: `StratifiedKFold(shuffle=True, random_state=42)` and
  `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- Feature extraction is deterministic. No data augmentation and no pretrained models are used.
- The only data-dependent preprocessing (standardization) is fitted inside each training fold.
- Software versions: Python 3.11.9, numpy 2.4.6, pandas 3.1.2, scipy 1.17.1, scikit-learn 1.8.0,
  matplotlib 3.11.2, PyWavelets 1.9.0.

## 8. References

1. Andrzejak, R. G., et al. (2001). Indications of nonlinear deterministic and finite-dimensional
   structures in time series of brain electrical activity. *Physical Review E*, 64, 061907.
2. Harun Shimanto. *Epileptic Seizure Recognition* dataset, Kaggle.
   https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
3. Hjorth, B. (1970). EEG analysis based on time domain properties.
   *Electroencephalography and Clinical Neurophysiology*, 29(3), 306–310.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.