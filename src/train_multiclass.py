"""
Multiclass attack classification module for UNSW-NB15.
Targets 10 attack categories using 42 features.
Implements and compares Balanced Subsample vs. Targeted Minority Oversampling.
Evaluates per-class metrics, visualizes 10x10 confusion matrices,
and serializes the deployable multiclass pipeline to disk.
"""

import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from imblearn.over_sampling import RandomOverSampler

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    RAW_FEATURES,
    SEED,
    JOBS,
    ATTACK_CATEGORIES,
)
from src.preprocess import build_preprocessor, load_dataset, get_feature_names_out
from src.pipelines import MulticlassClassificationPipeline


def evaluate_multiclass(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, split_name: str, classes: list) -> tuple:
    """Computes overall accuracy, macro F1, and per-class precision/recall/F1 metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_rows = []
    for cls in classes:
        per_class_rows.append({
            "model": model_name,
            "split": split_name,
            "category": cls,
            "precision": report_dict[cls]["precision"],
            "recall": report_dict[cls]["recall"],
            "f1_score": report_dict[cls]["f1-score"],
            "support": int(report_dict[cls]["support"]),
        })

    summary_row = {
        "model": model_name,
        "split": split_name,
        "rows": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }

    print(f"\n========================================================")
    print(f"EVALUATION: {model_name} | {split_name}")
    print(f"========================================================")
    print(f"Accuracy:     {acc * 100:.2f}%")
    print(f"Macro F1:     {macro_f1 * 100:.2f}%")
    print(f"Weighted F1:  {weighted_f1 * 100:.2f}%")
    print("\nDetailed Per-Class Performance:")
    print(classification_report(y_true, y_pred, labels=classes, target_names=classes, digits=4, zero_division=0))

    return summary_row, per_class_rows


def plot_multiclass_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list, title: str, save_path: Path):
    """Plots and saves normalized confusion matrix heatmap for all 10 attack classes."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)

    plt.figure(figsize=(11, 9))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
    )
    plt.title(f"{title}\nNormalized Confusion Matrix (Recall per Category)", fontsize=13)
    plt.xlabel("Predicted Category", fontsize=11)
    plt.ylabel("True Category", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved to: {save_path}")


def train_multiclass_models():
    """Main execution comparing multiclass configurations and serializing the best model."""
    start_total = time.perf_counter()

    # 1. Load data
    X_train, _, y_train_multi, X_test, _, y_test_multi, unseen_mask = load_dataset()

    # Standardize category strings (strip whitespace, ensure exact matching)
    y_train_clean = y_train_multi.astype(str).str.strip().to_numpy()
    y_test_clean = y_test_multi.astype(str).str.strip().to_numpy()

    # 2. Fit ColumnTransformer on training features only
    print("\nFitting ColumnTransformer on training features...")
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    encoded_feature_names = get_feature_names_out(preprocessor)
    print(f"Encoded feature dimension: {X_train_proc.shape[1]} columns")

    classes = ATTACK_CATEGORIES
    all_summary = []
    all_per_class = []

    # ---------------------------------------------------------
    # Experiment 1: Balanced Subsample Random Forest (Baseline)
    # ---------------------------------------------------------
    print("\n--- Training Model 1: Balanced Subsample Random Forest (100 Trees) ---")
    start_fit1 = time.perf_counter()
    rf_balanced = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=JOBS,
    )
    rf_balanced.fit(X_train_proc, y_train_clean)
    fit1_time = time.perf_counter() - start_fit1
    print(f"Model 1 fit completed in {fit1_time:.2f} seconds.")

    y_pred_m1_test = rf_balanced.predict(X_test_proc)
    sum_m1_test, pc_m1_test = evaluate_multiclass(
        y_test_clean, y_pred_m1_test, "Balanced Subsample RF", "Official Test (All 82,332)", classes
    )
    all_summary.append(sum_m1_test)
    all_per_class.extend(pc_m1_test)

    # ---------------------------------------------------------
    # Experiment 2: Targeted Minority Oversampling + Balanced RF
    # ---------------------------------------------------------
    print("\n--- Training Model 2: Targeted Minority Oversampling + Balanced RF ---")
    # Technical Decision:
    # Instead of blindly multiplying all classes, selectively boost extreme minority
    # categories (Analysis, Backdoor, Shellcode, Worms) to at least 4,000 samples in training.
    # This prevents the 400x weight disparity from inflating false positives.
    counts = pd.Series(y_train_clean).value_counts().to_dict()
    sampling_strategy = {cls: max(count, 4000) for cls, count in counts.items()}
    print(f"Targeted resampling threshold applied: {sampling_strategy}")

    ros = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=SEED)
    X_train_targeted, y_train_targeted = ros.fit_resample(X_train_proc, y_train_clean)
    print(f"Resampled training size: {len(y_train_targeted):,} rows")

    start_fit2 = time.perf_counter()
    rf_targeted = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=JOBS,
    )
    rf_targeted.fit(X_train_targeted, y_train_targeted)
    fit2_time = time.perf_counter() - start_fit2
    print(f"Model 2 fit completed in {fit2_time:.2f} seconds.")

    # Evaluate on Official Test Set
    y_pred_m2_test = rf_targeted.predict(X_test_proc)
    sum_m2_test, pc_m2_test = evaluate_multiclass(
        y_test_clean, y_pred_m2_test, "Targeted Resampled RF", "Official Test (All 82,332)", classes
    )
    all_summary.append(sum_m2_test)
    all_per_class.extend(pc_m2_test)

    # Evaluate on Unseen Vectors (73,791 rows)
    y_unseen_true = y_test_clean[unseen_mask]
    y_unseen_pred = y_pred_m2_test[unseen_mask]
    sum_m2_unseen, pc_m2_unseen = evaluate_multiclass(
        y_unseen_true, y_unseen_pred, "Targeted Resampled RF", "Unseen Vectors (73,791)", classes
    )
    all_summary.append(sum_m2_unseen)
    all_per_class.extend(pc_m2_unseen)

    # 3. Save metrics to CSV
    summary_df = pd.DataFrame(all_summary)
    summary_path = RESULTS_DIR / "multiclass_evaluation_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary comparison to: {summary_path}")

    per_class_df = pd.DataFrame(all_per_class)
    per_class_path = RESULTS_DIR / "multiclass_per_class_metrics.csv"
    per_class_df.to_csv(per_class_path, index=False)
    print(f"Saved per-class breakdown to: {per_class_path}")

    # 4. Generate Confusion Matrix Plot for Best Model (Targeted Resampled RF)
    cm_plot_path = RESULTS_DIR / "multiclass_confusion_matrix.png"
    plot_multiclass_matrix(
        y_test_clean,
        y_pred_m2_test,
        classes,
        "Targeted Resampled Random Forest (10 Classes)",
        cm_plot_path,
    )

    # 5. Assemble and Serialize Deployable Pipeline
    print("\nAssembling deployable MulticlassClassificationPipeline...")
    pipeline = MulticlassClassificationPipeline(
        preprocessor=preprocessor,
        model=rf_targeted,
        feature_names=encoded_feature_names,
        classes=rf_targeted.classes_,
    )

    model_path = MODELS_DIR / "multiclass_pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Saved multiclass pipeline to: {model_path} ({model_size_mb:.2f} MB)")

    # 6. Sanity testing inference on sample rows
    print("\nSanity testing serialized multiclass pipeline...")
    loaded_pipe = joblib.load(model_path)
    test_slice = X_test.head(5)
    sample_preds = loaded_pipe.predict(test_slice)
    sample_probs = loaded_pipe.predict_proba(test_slice)
    print(f"Sample 5 predicted categories: {sample_preds}")
    print(f"Sample 5 top probability: {np.max(sample_probs, axis=1).round(4)}")

    total_time = time.perf_counter() - start_total
    print(f"\nPhase 3 Multiclass Execution finished successfully in {total_time:.2f} seconds.")


if __name__ == "__main__":
    train_multiclass_models()
