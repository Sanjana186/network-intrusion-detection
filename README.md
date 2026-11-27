# Machine Learning-Based Network Intrusion Detection and Attack Classification Using UNSW-NB15

An end-to-end, reproducible Machine Learning project for real-time network flow intrusion detection (binary) and granular cyberattack family categorization (10-class multiclass) evaluated on the official UNSW-NB15 benchmark.

---

## 📌 Project Overview

- **Binary Intrusion Detection**: Flags incoming network packet flows as `Normal` (benign) or `Attack` (malicious) with an attack recall of **98.01%** and an F1-score of **90.38%**.
- **Multiclass Attack Classification**: Classifies detected intrusions across 10 distinct categories (`Normal`, `Generic`, `Exploits`, `Fuzzers`, `DoS`, `Reconnaissance`, `Analysis`, `Backdoor`, `Shellcode`, `Worms`).
- **Data Leakage Mitigation**: Implements group-based hashing (`StratifiedGroupKFold`) and distinct evaluation on 73,791 **unseen predictor vectors** to guarantee out-of-sample generalization.
- **Dimensionality Rationale**: Retains the full 42 raw feature space after empirical proof that feature reduction to 20 features results in **297 additional missed cyberattacks**.
- **Interactive Web Application**: Full-featured Streamlit UI for CSV upload, real-time prediction, probability threshold tuning, metrics visualization, and export.

---

## 📊 Summary of Results

### 1. Binary Detection on Official Test Set (82,332 Rows)

| Model Configuration | Accuracy | Attack Recall | Attack Precision | Attack F1 | False Alarm Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline Random Forest (Original 100 Trees) | 87.11% | 98.54% | 81.78% | 89.38% | 26.91% |
| **Balanced Random Forest (42 Features, ROS)** | **88.51%** | **98.01%** | **83.85%** | **90.38%** | **23.12%** |
| Balanced Random Forest (20 Features, ROS) | 88.32% | 97.42% | 83.94% | 90.18% | 22.84% |
| **Generalization on Unseen Vectors (73,791 Rows)** | **87.74%** | **97.70%** | **82.08%** | **89.21%** | **22.98%** |

### 2. Multiclass Classification (10 Categories)

| Attack Family | Test Support | Precision | Recall | F1-Score | Status / Insight |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Generic** | 18,871 | 99.88% | 96.62% | **98.23%** | Clean boundary; highly distinct network signatures. |
| **Normal** | 37,000 | 96.02% | 76.18% | **84.96%** | High precision; misses classified as low-severity fuzzers. |
| **Reconnaissance** | 3,496 | 91.69% | 78.89% | **84.81%** | Strong detection on port scanning and host probing. |
| **Exploits** | 11,132 | 73.82% | 67.18% | **70.35%** | Solid F1; minor overlap with DoS and Fuzzers. |
| **Shellcode** | 378 | 31.14% | 73.81% | **43.80%** | **73.81%** of rare shellcode attacks detected. |
| **Worms** | 44 | 59.26% | 36.36% | **45.07%** | Rare category: Recall raised from 15.9% to 36.36%. |
| **Fuzzers** | 6,062 | 29.50% | 57.82% | **39.06%** | Malformed random packets overlap with generic exploits. |
| **DoS** | 4,089 | 36.14% | 16.80% | **22.94%** | Low packet volume DoS attacks resemble normal traffic. |
| **Backdoor** | 583 | 4.93% | 41.85% | **8.83%** | Recall raised from 29.1% to 41.85%. |
| **Analysis** | 677 | 2.64% | 7.53% | **3.91%** | Highly confused with generic reconnaissance probes. |

---

## 🗂️ Project Directory Structure

```text
ML-Project/
├── app/
│   └── app.py                     # Streamlit interactive web application
├── data/
│   ├── UNSW_NB15_training-set.csv  # 175,341 flows (Official training split)
│   └── UNSW_NB15_testing-set.csv   # 82,332 flows (Official test split)
├── models/
│   ├── binary_pipeline.joblib      # Serialized end-to-end binary detection pipeline (23.9 MB)
│   └── multiclass_pipeline.joblib  # Serialized end-to-end multiclass pipeline (86.6 MB)
├── notebooks/                      # Original exploratory research notebooks
│   ├── 01_Dataset_Exploration_and_Preparation.ipynb
│   ├── 02_Feature_Reduction_and_Evaluation.ipynb
│   ├── 02_Results.zip
│   └── 03_Oversampling_42_vs_20_Features.ipynb
├── results/                        # Visualizations and exported benchmark tables
│   ├── binary_confusion_matrix.png
│   ├── binary_evaluation_summary.csv
│   ├── multiclass_confusion_matrix.png
│   ├── multiclass_evaluation_summary.csv
│   └── multiclass_per_class_metrics.csv
├── src/
│   ├── __init__.py
│   ├── config.py                  # Central configuration and feature metadata
│   ├── preprocess.py              # ColumnTransformer (Median Imputer, Scaler, OneHot)
│   ├── train_binary.py            # Binary model training and serialization
│   └── train_multiclass.py        # Multiclass model training and serialization
├── run_app.bat                    # Single-click launcher for Windows
└── run_app.ps1                    # PowerShell launcher
```

---

## 🚀 How to Run

### 1. Launch the Streamlit Web Application
From the project folder, run:
```bash
streamlit run app/app.py
```
*(Or double-click `run_app.bat` on Windows)*

The web app allows you to:
- Test live flows by uploading any network CSV.
- Load sample flows from the official test dataset with one click.
- Switch between **Binary Intrusion Detection** and **10-Class Attack Family Categorization**.
- Adjust the **Attack Probability Threshold** (0.10 - 0.90) to tune sensitivity.
- Inspect detailed flow tables with Risk Levels (Low, Medium, High, Critical).
- Export predicted records to CSV.
- View interactive confusion matrix heatmaps and viva guides.

### 2. Retrain Models (Optional)
To retrain and serialize models from scratch:
```bash
python -m src.train_binary
python -m src.train_multiclass
```

---

## 🎓 Key Technical Decisions for Defense / Viva

1. **Why StandardScaler with SimpleImputer (median)?**
   Network flow metrics (duration, byte counts, rates) exhibit severe right-skewness and burst outliers. Median imputation prevents outlier distortion, while StandardScaler standardizes numerical features to $\mu=0, \sigma=1$.

2. **Why OneHotEncoder(handle_unknown='ignore')?**
   Live traffic may encounter unseen protocols or states. Using `'ignore'` encodes unfamiliar levels as all zeros rather than raising runtime exceptions.

3. **Why did the dataset check show 0 duplicates initially?**
   Because `df.duplicated()` included the `id` column, which is an auto-incrementing primary key unique to every row. Once `id` is removed, **74,301 duplicate flows** exist in the training set, and **8,541 flows (10.37%)** in the test set are exact matches of training flows.

4. **Why StratifiedGroupKFold?**
   To prevent cross-validation data leakage: grouping by the feature hash guarantees that identical packet summaries are confined to the same fold, ensuring true out-of-fold generalization.

5. **Why keep 42 features instead of 20?**
   The 20-feature model missed **1,170 cyberattacks** on the test set, compared to **873 missed** by the 42-feature model. In cybersecurity, missing 297 additional intrusions (false negatives) is unacceptable.

6. **Why do rare categories (Analysis, Backdoor, Worms) struggle?**
   Severe imbalance (Worms is only $0.07\%$ of data, 431:1 ratio vs. Normal) combined with feature overlap (exploits, port scans, backdoors use similar TCP/UDP signatures). Standard `class_weight='balanced'` assigns a 435x weight, destroying precision. Applying **Targeted Minority Oversampling** (raising rare classes to a 4,000-sample floor) stabilized splits and raised Macro F1 to **50.19%** (test) and **53.57%** (unseen).
