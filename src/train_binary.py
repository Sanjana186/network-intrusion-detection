"""
Binary intrusion detection module for UNSW-NB15.
Fits RandomOverSampler + 100-Tree Random Forest on 42 features.
Evaluates on official test split and unseen vectors.
Serializes the end-to-end inference pipeline to disk.
"""

import sys
import os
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
    BINARY_NAMES,
)
from src.preprocess import build_preprocessor, load_dataset, get_feature_names_out
from src.pipelines import BinaryDetectionPipeline


def evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, split_label: str) -> dict:
    """Computes comprehensive binary intrusion detection metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n==========================================")
    print(f"EVALUATION: {split_label}")
    print(f"==========================================")
    print(f"Accuracy:           {acc * 100:.2f}%")
    print(f"Attack Precision:   {prec * 100:.2f}%")
    print(f"Attack Recall:      {rec * 100:.2f}%")
    print(f"Attack F1-Score:    {f1 * 100:.2f}%")
    print(f"Macro F1-Score:     {macro_f1 * 100:.2f}%")
    print(f"False Alarm Rate:   {far * 100:.2f}%")
    print(f"Confusion Matrix (TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Attack"], digits=4))

    return {
        "split": split_label,
        "rows": len(y_true),
        "accuracy": acc,
        "attack_precision": prec,
        "attack_recall": rec,
        "attack_f1": f1,
        "macro_f1": macro_f1,
        "false_alarm_rate": far,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def plot_confusion_matrices(results: list, save_path: Path):
    """Generates dual confusion matrix plots for official test and unseen vectors."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, res in zip(axes, results):
        cm = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        annot = np.array([
            [f"{cm[0, 0]:,}\n({cm_norm[0, 0]*100:.1f}%)", f"{cm[0, 1]:,}\n({cm_norm[0, 1]*100:.1f}%)"],
            [f"{cm[1, 0]:,}\n({cm_norm[1, 0]*100:.1f}%)", f"{cm[1, 1]:,}\n({cm_norm[1, 1]*100:.1f}%)"],
        ])

        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            ax=ax,
            cbar=False,
            xticklabels=["Normal", "Attack"],
            yticklabels=["Normal", "Attack"],
            annot_kws={"size": 12},
        )
        ax.set_title(f"{res['split']}\nAccuracy: {res['accuracy']*100:.2f}% | Attack F1: {res['attack_f1']*100:.2f}%", fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix plot saved to: {save_path}")


def train_binary_model():
    """Main binary training and evaluation execution."""
    start_total = time.perf_counter()

    # 1. Load data
    X_train, y_train_bin, _, X_test, y_test_bin, _, unseen_mask = load_dataset()

    # 2. Fit preprocessor on training data only
    print("\nFitting ColumnTransformer on training features...")
    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    encoded_feature_names = get_feature_names_out(preprocessor)
    print(f"Encoded feature dimension: {X_train_proc.shape[1]} columns")

    # 3. Apply RandomOverSampler on training data
    print("\nApplying RandomOverSampler to balance training classes...")
    ros = RandomOverSampler(random_state=SEED)
    X_train_bal, y_train_bal = ros.fit_resample(X_train_proc, y_train_bin)

    normal_count = (y_train_bal == 0).sum()
    attack_count = (y_train_bal == 1).sum()
    print(f"Resampled training counts: Normal={normal_count:,}, Attack={attack_count:,} (Total: {len(y_train_bal):,})")

    # 4. Train 100-Tree Random Forest
    print(f"\nTraining 100-Tree Random Forest (jobs={JOBS}, random_state={SEED})...")
    start_fit = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=JOBS,
    )
    rf.fit(X_train_bal, y_train_bal)
    fit_duration = time.perf_counter() - start_fit
    print(f"Random Forest fit completed in {fit_duration:.2f} seconds.")

    # 5. Evaluate on Official Test Set (82,332 rows)
    print("\nGenerating predictions on official test set...")
    y_test_pred = rf.predict(X_test_proc)
    res_official = evaluate_binary(y_test_bin, y_test_pred, "Official Test Set (All 82,332 rows)")

    # 6. Evaluate on Unseen Vectors (73,791 rows)
    y_unseen_true = y_test_bin[unseen_mask]
    y_unseen_pred = y_test_pred[unseen_mask]
    res_unseen = evaluate_binary(y_unseen_true, y_unseen_pred, "Unseen Vectors (73,791 rows)")

    # 7. Save metrics and plot
    eval_df = pd.DataFrame([res_official, res_unseen])
    summary_path = RESULTS_DIR / "binary_evaluation_summary.csv"
    eval_df.to_csv(summary_path, index=False)
    print(f"\nSummary metrics saved to: {summary_path}")

    plot_path = RESULTS_DIR / "binary_confusion_matrix.png"
    plot_confusion_matrices([res_official, res_unseen], plot_path)

    # 8. Assemble end-to-end deployable pipeline & serialize
    print("\nAssembling deployable BinaryDetectionPipeline...")
    pipeline = BinaryDetectionPipeline(
        preprocessor=preprocessor,
        model=rf,
        feature_names=encoded_feature_names,
    )

    model_path = MODELS_DIR / "binary_pipeline.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Saved binary pipeline to: {model_path} ({model_size_mb:.2f} MB)")

    # 9. Sanity test serialized pipeline
    print("\nSanity testing serialized pipeline loading...")
    loaded_pipe = joblib.load(model_path)
    test_slice = X_test.head(5)
    sample_preds = loaded_pipe.predict(test_slice)
    sample_probs = loaded_pipe.predict_proba(test_slice)
    print(f"Sample 5 predictions: {sample_preds} -> {[BINARY_NAMES[p] for p in sample_preds]}")
    print(f"Sample 5 probabilities (P(Attack)): {sample_probs[:, 1].round(4)}")

    total_duration = time.perf_counter() - start_total
    print(f"\nPhase 2 Binary Execution finished successfully in {total_duration:.2f} seconds.")


if __name__ == "__main__":
    train_binary_model()
