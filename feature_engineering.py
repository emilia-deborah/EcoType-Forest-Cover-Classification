"""Reusable feature engineering for EcoType forest-cover classification."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_NUMERIC_COLUMNS = [
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
CATEGORICAL_COLUMNS = ["Wilderness_Area", "Soil_Type"]
RAW_FEATURE_COLUMNS = RAW_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
ENGINEERED_NUMERIC_COLUMNS = RAW_NUMERIC_COLUMNS + [
    "Distance_To_Hydrology", "Hillshade_9am_minus_3pm",
    "Hillshade_Noon_minus_3pm", "Hillshade_Mean",
]
ENGINEERED_FEATURE_COLUMNS = ENGINEERED_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

class ForestFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create interpretable terrain features and tame skewed distance columns.

    Expects the 12 original input columns (without Cover_Type). The transform is
    deterministic and uses no statistics learned from the complete dataset.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)

        missing = [c for c in RAW_FEATURE_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        frame = frame[RAW_FEATURE_COLUMNS].copy()
        for col in RAW_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        # Compute these from raw measurements before transforming the distances.
        frame["Distance_To_Hydrology"] = np.hypot(
            frame["Horizontal_Distance_To_Hydrology"],
            frame["Vertical_Distance_To_Hydrology"],
        )
        frame["Hillshade_9am_minus_3pm"] = frame["Hillshade_9am"] - frame["Hillshade_3pm"]
        frame["Hillshade_Noon_minus_3pm"] = frame["Hillshade_Noon"] - frame["Hillshade_3pm"]
        frame["Hillshade_Mean"] = frame[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].mean(axis=1)

        # Log1p is applied only to non-negative distance measurements.
        for col in [
            "Horizontal_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
            "Horizontal_Distance_To_Fire_Points", "Distance_To_Hydrology",
        ]:
            frame[col] = np.log1p(frame[col].clip(lower=0))

        # Vertical distance may be negative; a signed log preserves its direction.
        vertical = frame["Vertical_Distance_To_Hydrology"]
        frame["Vertical_Distance_To_Hydrology"] = np.sign(vertical) * np.log1p(np.abs(vertical))
        return frame[ENGINEERED_FEATURE_COLUMNS]
