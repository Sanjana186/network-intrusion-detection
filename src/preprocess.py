"""
Preprocessing module for UNSW-NB15 network flow dataset.
Constructs scikit-learn transformers for numerical scaling and categorical one-hot encoding.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.config import (
    TRAIN_FILE,
    TEST_FILE,
    RAW_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    BINARY_TARGET,
    MULTICLASS_TARGET,
    DROP_COLS,
    SEED,
)


def build_preprocessor() -> ColumnTransformer:
    """
    Builds the ColumnTransformer for UNSW-NB15 features.
    
    Technical Decisions:
    - Numerical features (39 columns):
        1. SimpleImputer(strategy='median'): Network metrics (dur, sbytes, rate) exhibit
           extreme positive skewness. Median imputation is robust against burst outliers.
        2. StandardScaler(): Centers features to zero mean and unit variance.
    - Categorical features (3 columns: proto, service, state):
        1. OneHotEncoder(handle_unknown='ignore', sparse_output=False):
           Unknown protocol/service values in future test/live traffic are encoded as
           all zeros rather than throwing an execution exception.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names_out(preprocessor: ColumnTransformer) -> list:
    """
    Retrieves the full list of encoded feature names (numerical + one-hot dummies).
    """
    feature_names = []
    # Numerical column names stay identical
    feature_names.extend(NUMERICAL_FEATURES)

    # One-hot encoded categorical column names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for col, categories in zip(CATEGORICAL_FEATURES, cat_encoder.categories_):
        for cat in categories:
            feature_names.append(f"{col}_{cat}")

    return feature_names


def load_dataset():
    """
    Loads official UNSW-NB15 training and testing CSVs.
    
    Returns:
        X_train (pd.DataFrame): 42 raw features for training (175,341 rows)
        y_train_bin (np.ndarray): Binary targets for training (0=Normal, 1=Attack)
        y_train_multi (pd.Series): Multiclass category targets for training
        X_test (pd.DataFrame): 42 raw features for testing (82,332 rows)
        y_test_bin (np.ndarray): Binary targets for testing
        y_test_multi (pd.Series): Multiclass category targets for testing
        unseen_test_mask (np.ndarray): Boolean mask indicating test rows that have
            NO matching 42-feature predictor vector in the training set (73,791 rows).
    """
    print(f"Loading training data from: {TRAIN_FILE}")
    train_df = pd.read_csv(TRAIN_FILE)

    print(f"Loading testing data from: {TEST_FILE}")
    test_df = pd.read_csv(TEST_FILE)

    # Validate row counts
    assert len(train_df) == 175341, f"Expected 175,341 train rows, got {len(train_df)}"
    assert len(test_df) == 82332, f"Expected 82,332 test rows, got {len(test_df)}"

    # Separate 42 raw input features from targets
    X_train = train_df[RAW_FEATURES].copy()
    y_train_bin = train_df[BINARY_TARGET].to_numpy()
    y_train_multi = train_df[MULTICLASS_TARGET].copy()

    X_test = test_df[RAW_FEATURES].copy()
    y_test_bin = test_df[BINARY_TARGET].to_numpy()
    y_test_multi = test_df[MULTICLASS_TARGET].copy()

    # Identify exact predictor duplicates between test and train
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = pd.util.hash_pandas_object(X_test, index=False).to_numpy()
    unseen_test_mask = ~np.isin(test_hashes, list(train_hashes))

    print(f"Data loaded successfully.")
    print(f"  Training rows: {len(X_train):,}")
    print(f"  Testing rows:  {len(X_test):,}")
    print(f"  Unseen test flows (no train match): {unseen_test_mask.sum():,} ({unseen_test_mask.mean()*100:.2f}%)")

    return (
        X_train,
        y_train_bin,
        y_train_multi,
        X_test,
        y_test_bin,
        y_test_multi,
        unseen_test_mask,
    )
