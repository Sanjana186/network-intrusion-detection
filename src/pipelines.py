"""
Deployable inference pipelines for UNSW-NB15 Intrusion Detection and Classification.
Defining them in a dedicated module guarantees consistent pickle/joblib module resolution
across training scripts, Streamlit apps, and external notebooks.
"""

import numpy as np
import pandas as pd
from src.config import RAW_FEATURES, BINARY_NAMES


class BinaryDetectionPipeline:
    """
    End-to-end inference wrapper for UNSW-NB15 binary classification.
    Accepts raw DataFrame inputs with 42 features, runs preprocessing,
    and returns binary predictions and class probabilities.
    """

    def __init__(self, preprocessor, model, feature_names):
        self.preprocessor = preprocessor
        self.model = model
        self.feature_names = feature_names
        self.target_names = ["Normal", "Attack"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts binary class (0: Normal, 1: Attack)."""
        X_input = X[RAW_FEATURES] if set(RAW_FEATURES).issubset(X.columns) else X
        X_trans = self.preprocessor.transform(X_input)
        return self.model.predict(X_trans)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts probability scores for [Normal, Attack]."""
        X_input = X[RAW_FEATURES] if set(RAW_FEATURES).issubset(X.columns) else X
        X_trans = self.preprocessor.transform(X_input)
        return self.model.predict_proba(X_trans)


class MulticlassClassificationPipeline:
    """
    End-to-end inference wrapper for UNSW-NB15 10-class attack classification.
    Accepts raw DataFrame inputs with 42 features, runs preprocessing,
    and returns predicted category names and class probability distributions.
    """

    def __init__(self, preprocessor, model, feature_names, classes):
        self.preprocessor = preprocessor
        self.model = model
        self.feature_names = feature_names
        self.classes = list(classes)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts attack category names (e.g. 'Normal', 'Exploits', 'DoS')."""
        X_input = X[RAW_FEATURES] if set(RAW_FEATURES).issubset(X.columns) else X
        X_trans = self.preprocessor.transform(X_input)
        return self.model.predict(X_trans)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts probability distribution across all 10 categories."""
        X_input = X[RAW_FEATURES] if set(RAW_FEATURES).issubset(X.columns) else X
        X_trans = self.preprocessor.transform(X_input)
        return self.model.predict_proba(X_trans)
