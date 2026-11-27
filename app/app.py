"""
Streamlit Web Application: Machine Learning-Based Network Intrusion Detection
and Attack Classification Using UNSW-NB15.
Provides real-time batch CSV inference, model analytics, and interactive visualizations.
"""

import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Ensure project root is in sys.path
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    DATA_DIR,
    TEST_FILE,
    RAW_FEATURES,
    ATTACK_CATEGORIES,
    BINARY_NAMES,
)
from src.pipelines import (
    BinaryDetectionPipeline,
    MulticlassClassificationPipeline,
)

# Page layout configuration
st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    """Loads serialized binary and multiclass pipelines once into memory."""
    bin_path = MODELS_DIR / "binary_pipeline.joblib"
    multi_path = MODELS_DIR / "multiclass_pipeline.joblib"

    if not bin_path.exists():
        st.error(f"Binary model file not found at: {bin_path}")
        return None, None
    if not multi_path.exists():
        st.error(f"Multiclass model file not found at: {multi_path}")
        return None, None

    bin_pipeline = joblib.load(bin_path)
    multi_pipeline = joblib.load(multi_path)
    return bin_pipeline, multi_pipeline


@st.cache_data
def get_cached_test_data():
    """Caches loading of test dataset to make sample extraction instant."""
    if TEST_FILE.exists():
        return pd.read_csv(TEST_FILE)
    return None


# Load models
bin_pipeline, multi_pipeline = load_models()

# Initialize session state variables
if "df_input" not in st.session_state:
    st.session_state["df_input"] = None
if "source_desc" not in st.session_state:
    st.session_state["source_desc"] = ""
if "df_res" not in st.session_state:
    st.session_state["df_res"] = None
if "last_task_mode" not in st.session_state:
    st.session_state["last_task_mode"] = ""

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=64)
st.sidebar.title("NIDS Navigation")
app_mode = st.sidebar.radio(
    "Select Module:",
    [
        "🚀 Live Flow Prediction",
        "📊 Benchmark & Model Analytics",
        "📖 Project Architecture & Viva Guide",
    ],
)

# -----------------------------------------------------------------------------
# Module 1: Live Flow Prediction
# -----------------------------------------------------------------------------
if app_mode == "🚀 Live Flow Prediction":
    st.markdown('<div class="main-title">🛡️ Network Intrusion Detection & Attack Classification</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Automated Packet Flow Inspection using UNSW-NB15 Machine Learning Pipelines</div>', unsafe_allow_html=True)

    st.sidebar.header("Inference Settings")
    task_mode = st.sidebar.radio(
        "Detection Mode:",
        ["Binary Detection (Normal vs. Attack)", "Multiclass Classification (10 Categories)"],
    )

    threshold = 0.50
    if task_mode.startswith("Binary"):
        threshold = st.sidebar.slider(
            "Attack Probability Threshold:",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Lower threshold catches more attacks (higher recall, lower false negatives) at the expense of higher false alarms.",
        )

    # Input section: Upload or Sample
    st.write("### 1. Ingest Network Traffic Flows")
    col_upload, col_sample = st.columns([2.5, 1.2])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Network Traffic Flow CSV (UNSW-NB15 format):",
            type=["csv"],
            help="Upload a CSV containing the 42 raw network flow features.",
        )
        if uploaded_file is not None:
            try:
                loaded_df = pd.read_csv(uploaded_file)
                st.session_state["df_input"] = loaded_df
                st.session_state["source_desc"] = f"Uploaded File: {uploaded_file.name} ({len(loaded_df):,} flows)"
                st.session_state["df_res"] = None
            except Exception as e:
                st.error(f"Error reading uploaded CSV: {e}")

    with col_sample:
        st.write("**Quick Test Demonstration:**")
        sample_size = st.selectbox("Sample Size:", [50, 100, 250, 500, 1000], index=1)
        if st.button("⚡ Load Official Test Sample", use_container_width=True):
            with st.spinner("Extracting sample flows from benchmark..."):
                test_full = get_cached_test_data()
                if test_full is not None:
                    sample_df = test_full.sample(n=sample_size, random_state=int(time.time()) % 1000).reset_index(drop=True)
                    st.session_state["df_input"] = sample_df
                    st.session_state["source_desc"] = f"Official Test Sample: {sample_size} random flows"
                    st.session_state["df_res"] = None
                else:
                    st.error("Test dataset CSV not found in data/ directory.")

    # Check if data is currently loaded in session state
    df_current = st.session_state["df_input"]

    if df_current is not None:
        st.info(f"📁 **Active Dataset**: {st.session_state['source_desc']}")

        # Validate that required 42 features are present
        missing_features = [f for f in RAW_FEATURES if f not in df_current.columns]
        if missing_features:
            st.error(f"Dataset is missing {len(missing_features)} required features: {missing_features[:5]}...")
        else:
            with st.expander("👀 Preview Loaded Raw Features (First 5 Rows)", expanded=False):
                st.dataframe(df_current.head(5), use_container_width=True)

            col_run, col_reset = st.columns([2, 1])
            with col_run:
                run_btn = st.button("🔍 Execute Intrusion Detection Pipeline", type="primary", use_container_width=True)
            with col_reset:
                if st.button("🔄 Clear Active Dataset", use_container_width=True):
                    st.session_state["df_input"] = None
                    st.session_state["source_desc"] = ""
                    st.session_state["df_res"] = None
                    st.rerun()

            # Execute model inference when button is clicked or if already computed for current mode
            mode_changed = st.session_state["last_task_mode"] != task_mode
            if run_btn or (st.session_state["df_res"] is not None and not mode_changed):
                if run_btn or mode_changed:
                    with st.spinner("Processing network flows through preprocessor & ensemble models..."):
                        start_time = time.perf_counter()
                        st.session_state["last_task_mode"] = task_mode

                        if task_mode.startswith("Binary"):
                            probs = bin_pipeline.predict_proba(df_current)
                            attack_probs = probs[:, 1]
                            preds = (attack_probs >= threshold).astype(int)

                            elapsed = time.perf_counter() - start_time
                            df_res = df_current.copy()
                            df_res["Predicted_Class"] = [BINARY_NAMES[p] for p in preds]
                            df_res["Attack_Probability"] = np.round(attack_probs * 100, 2)
                            df_res["Risk_Level"] = pd.cut(
                                attack_probs,
                                bins=[-0.01, 0.30, 0.60, 0.85, 1.0],
                                labels=["Low", "Medium", "High", "Critical"],
                            )
                            st.session_state["df_res"] = (df_res, preds, attack_probs, elapsed)
                        else:
                            preds = multi_pipeline.predict(df_current)
                            probs = multi_pipeline.predict_proba(df_current)
                            max_probs = np.max(probs, axis=1)

                            elapsed = time.perf_counter() - start_time
                            df_res = df_current.copy()
                            df_res["Predicted_Category"] = preds
                            df_res["Confidence_Score"] = np.round(max_probs * 100, 2)
                            st.session_state["df_res"] = (df_res, preds, max_probs, elapsed)

                # Render Results
                if st.session_state["df_res"] is not None:
                    st.write("---")
                    st.write("### 2. Detection Analytics & Inspection")

                    if task_mode.startswith("Binary"):
                        df_res, preds, attack_probs, elapsed = st.session_state["df_res"]

                        total_flows = len(df_res)
                        attack_flows = int((preds == 1).sum())
                        normal_flows = total_flows - attack_flows
                        attack_pct = (attack_flows / total_flows) * 100 if total_flows > 0 else 0
                        critical_flows = int((attack_probs >= 0.85).sum())

                        m1, m2, m3, m4, m5 = st.columns(5)
                        m1.metric("Total Flows", f"{total_flows:,}")
                        m2.metric("Malicious Flows Flagged", f"{attack_flows:,}", f"{attack_pct:.1f}%")
                        m3.metric("Benign Flows", f"{normal_flows:,}")
                        m4.metric("Critical Risk (>85%)", f"{critical_flows:,}")
                        m5.metric("Inference Time", f"{elapsed:.3f} s")

                        v1, v2 = st.columns(2)
                        with v1:
                            st.write("**Traffic Classification Breakdown:**")
                            fig, ax = plt.subplots(figsize=(5, 3.5))
                            colors = ["#22C55E", "#EF4444"]
                            counts = [normal_flows, attack_flows]
                            ax.pie(counts, labels=["Normal", "Attack"], autopct="%1.1f%%", colors=colors, startangle=90, explode=(0, 0.05))
                            st.pyplot(fig)
                            plt.close()

                        with v2:
                            st.write("**Attack Probability Distribution:**")
                            fig, ax = plt.subplots(figsize=(5, 3.5))
                            sns.histplot(attack_probs, bins=20, kde=True, color="#3B82F6", ax=ax)
                            ax.axvline(threshold, color="red", linestyle="--", label=f"Decision Threshold ({threshold:.2f})")
                            ax.set_xlabel("Attack Probability")
                            ax.set_ylabel("Flow Count")
                            ax.legend(fontsize=9)
                            st.pyplot(fig)
                            plt.close()

                        # Ground truth verification if present
                        if "label" in df_current.columns:
                            st.write("---")
                            st.subheader("🎯 Ground Truth Validation (Benchmark Ground Truth Available)")
                            y_true = df_current["label"].to_numpy()
                            y_eval = preds

                            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                            eval_acc = accuracy_score(y_true, y_eval)
                            eval_rec = recall_score(y_true, y_eval, pos_label=1, zero_division=0)
                            eval_prec = precision_score(y_true, y_eval, pos_label=1, zero_division=0)
                            eval_f1 = f1_score(y_true, y_eval, pos_label=1, zero_division=0)

                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Batch Accuracy", f"{eval_acc*100:.2f}%")
                            c2.metric("Attack Precision", f"{eval_prec*100:.2f}%")
                            c3.metric("Attack Recall", f"{eval_rec*100:.2f}%")
                            c4.metric("Attack F1-Score", f"{eval_f1*100:.2f}%")

                    else:
                        # Multiclass mode
                        df_res, preds, max_probs, elapsed = st.session_state["df_res"]

                        total_flows = len(df_res)
                        cat_counts = pd.Series(preds).value_counts()
                        top_cat = cat_counts.index[0] if len(cat_counts) > 0 else "None"
                        top_cat_count = cat_counts.iloc[0] if len(cat_counts) > 0 else 0
                        rare_attacks = ["Analysis", "Backdoor", "Shellcode", "Worms"]
                        rare_detected = int(df_res["Predicted_Category"].isin(rare_attacks).sum())
                        avg_conf = np.mean(max_probs) * 100

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Flows Scanned", f"{total_flows:,}")
                        m2.metric("Top Identified Category", f"{top_cat}", f"{top_cat_count} flows")
                        m3.metric("Rare Attacks Detected", f"{rare_detected:,}", "Worms, Shellcode, etc.")
                        m4.metric("Average Confidence", f"{avg_conf:.1f}%")

                        st.write("**Detected Attack Family Distribution:**")
                        fig, ax = plt.subplots(figsize=(9, 4))
                        sns.barplot(x=cat_counts.values, y=cat_counts.index, palette="viridis", ax=ax)
                        ax.set_xlabel("Number of Flows")
                        ax.set_ylabel("Category")
                        for i, v in enumerate(cat_counts.values):
                            ax.text(v + 0.5, i, f"{v:,}", va="center", fontsize=9)
                        st.pyplot(fig)
                        plt.close()

                    # Detailed Flow Inspection Table
                    st.write("---")
                    st.subheader("📋 Detailed Flow Inspection Table")
                    display_cols = (
                        ["Predicted_Class", "Attack_Probability", "Risk_Level", "proto", "service", "state", "dur", "sbytes", "dbytes", "rate"]
                        if task_mode.startswith("Binary")
                        else ["Predicted_Category", "Confidence_Score", "proto", "service", "state", "dur", "sbytes", "dbytes", "rate"]
                    )
                    st.dataframe(df_res[display_cols].head(250), use_container_width=True)

                    # Download Prediction Results
                    csv_data = df_res.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Full Predictions CSV",
                        data=csv_data,
                        file_name="nids_prediction_results.csv",
                        mime="text/csv",
                    )

# -----------------------------------------------------------------------------
# Module 2: Benchmark & Model Analytics
# -----------------------------------------------------------------------------
elif app_mode == "📊 Benchmark & Model Analytics":
    st.markdown('<div class="main-title">📊 Verified Project Benchmarks & Metrics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Empirical Results on Official UNSW-NB15 Test Splits (82,332 records)</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["⚡ Binary Model Performance", "🎯 Multiclass Attack Categories", "🔬 Feature Selection & 42 vs 20 Features"])

    with tab1:
        st.subheader("Binary Intrusion Detection Benchmark")
        bin_summary_path = RESULTS_DIR / "binary_evaluation_summary.csv"
        if bin_summary_path.exists():
            bin_df = pd.read_csv(bin_summary_path)
            st.dataframe(bin_df, use_container_width=True)

        st.write("**Binary Confusion Matrices (Official Test vs. Unseen Vectors):**")
        cm_bin_img = RESULTS_DIR / "binary_confusion_matrix.png"
        if cm_bin_img.exists():
            st.image(str(cm_bin_img), caption="Official Test Set (82,332) vs. Unseen Predictor Vectors (73,791)", use_container_width=True)

    with tab2:
        st.subheader("10-Class Attack Family Benchmark")
        multi_summary_path = RESULTS_DIR / "multiclass_evaluation_summary.csv"
        if multi_summary_path.exists():
            st.write("**Model Comparison:**")
            st.dataframe(pd.read_csv(multi_summary_path), use_container_width=True)

        multi_pc_path = RESULTS_DIR / "multiclass_per_class_metrics.csv"
        if multi_pc_path.exists():
            st.write("**Detailed Per-Class Performance Breakdown:**")
            st.dataframe(pd.read_csv(multi_pc_path), use_container_width=True)

        st.write("**10x10 Normalized Confusion Matrix Heatmap:**")
        cm_multi_img = RESULTS_DIR / "multiclass_confusion_matrix.png"
        if cm_multi_img.exists():
            st.image(str(cm_multi_img), caption="Normalized Recall per Category for Targeted Resampled RF", use_container_width=True)

    with tab3:
        st.subheader("Why the 42-Feature Model is Retained over 20 Features")
        st.markdown(
            """
            In Notebook 03, the team ran a controlled experiment comparing a **42-feature** Random Forest vs. a selected **20-feature** subset:
            
            | Configuration | Official Test Accuracy | Attack Recall | Missed Attacks (FN) | False Alarm Rate |
            | :--- | :--- | :--- | :--- | :--- |
            | **42 Raw Features** | **88.46%** | **98.07%** | **873 missed** | 23.33% |
            | **20 Raw Features** | **88.32%** | **97.42%** | **1,170 missed** | 22.84% |
            
            **Key Security Takeaway:**
            While the 20-feature model reduced dimensionality, it missed **297 additional cyberattacks** (a 34% increase in false negatives).
            In cybersecurity operations, a false negative is substantially more dangerous than a false alarm. Hence, the **42-feature model is preferred**.
            """
        )

# -----------------------------------------------------------------------------
# Module 3: Project Architecture & Viva Guide
# -----------------------------------------------------------------------------
elif app_mode == "📖 Project Architecture & Viva Guide":
    st.markdown('<div class="main-title">📖 Project Architecture & Viva Guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Technical Rationale and College Presentation Reference</div>', unsafe_allow_html=True)

    with st.expander("1. Why was StandardScaler combined with SimpleImputer and OneHotEncoder?", expanded=True):
        st.markdown(
            """
            - **SimpleImputer (strategy='median')**: Network metrics like duration and packet rates exhibit extreme positive skewness with burst traffic. Median imputation is statistically robust against outliers.
            - **StandardScaler**: Centers numerical features to zero mean and unit variance ($\mu=0, \sigma=1$).
            - **OneHotEncoder (handle_unknown='ignore')**: Categorical columns (`proto`, `service`, `state`) are encoded into 155 binary dummy columns. Setting `handle_unknown='ignore'` guarantees that unknown protocol variants in live traffic will not cause runtime errors.
            """
        )

    with st.expander("2. Why did the dataset check in Notebook 01 show 0 duplicates when duplicates actually existed?"):
        st.markdown(
            """
            - In Notebook 01, `df.duplicated()` was called across all columns including the **`id`** column ($1, 2, 3, \dots$).
            - Because `id` is a unique sequential identifier on every row, no duplicate could ever be flagged.
            - Once `id` is removed, **74,301 duplicate flows** exist in the training set alone, and **8,541 flows (10.37%)** in the official test set are exact duplicates of flows in the training set.
            - This is an inherent property of network traffic generators in the UNSW-NB15 benchmark.
            """
        )

    with st.expander("3. Why did Notebook 02 use StratifiedGroupKFold?"):
        st.markdown(
            """
            - Standard K-Fold Cross Validation would randomly place identical feature vectors across both training and validation folds, causing **intra-validation data leakage** (the model memorizes the vector in train and easily predicts it in validation).
            - `StratifiedGroupKFold` grouped by the feature hash forces all identical copies of a vector into the same fold, ensuring true out-of-fold generalization.
            """
        )

    with st.expander("4. Why do rare attack categories (Analysis, Backdoor, Worms) struggle in multiclass models?"):
        st.markdown(
            """
            - **Extreme Frequency Disparity**: Worms has only 130 samples ($0.07\%$) vs. Normal with 56,000 samples ($31.94\%$), an imbalance ratio of **431 : 1**.
            - **Global Weight Inflation**: Standard `class_weight='balanced'` assigns a 435x weight to rare attacks, causing decision trees to over-predict them on normal and exploit flows, driving precision down to $2\% - 4\%$.
            - **Targeted Resampling Solution**: By applying a targeted threshold (boosting rare classes to 4,000 samples), we stabilized tree splits and raised Macro F1 to **50.19%** on the official test set and **53.57%** on unseen vectors.
            """
        )
