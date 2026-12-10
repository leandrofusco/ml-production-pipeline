"""Behavioral peer lookup for contextual customer comparisons."""
from __future__ import annotations
from typing import Any
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def find_similar_customers(
    reference_data: pd.DataFrame,
    target_customer: pd.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str] | None = None,
    outcome_column: str | None = None,
    n_neighbors: int = 5,
) -> list[dict[str, Any]]:
    """Find nearest behavioral peers using scaled numeric and one-hot categorical features.

    The target row must be a single customer. Similarity is a distance-based
    descriptor, not a churn probability or a guarantee of shared outcomes.
    """
    if len(target_customer) != 1:
        raise ValueError("target_customer must contain exactly one row")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    categorical = list(categorical_columns or [])
    if not set(categorical).issubset(feature_columns):
        raise ValueError("categorical_columns must be included in feature_columns")
    required = set(feature_columns)
    if outcome_column:
        required.add(outcome_column)
    if missing := required - set(reference_data.columns):
        raise ValueError(f"reference_data missing columns: {sorted(missing)}")
    if missing := set(feature_columns) - set(target_customer.columns):
        raise ValueError(f"target_customer missing columns: {sorted(missing)}")
    if reference_data.empty:
        raise ValueError("reference_data must not be empty")

    numeric = [column for column in feature_columns if column not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    if not transformers:
        raise ValueError("At least one feature column is required")
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    model = make_pipeline(preprocessor, NearestNeighbors(metric="euclidean"))
    model.fit(reference_data[feature_columns])
    count = min(n_neighbors, len(reference_data))
    distances, indices = model.named_steps["nearestneighbors"].kneighbors(
        model.named_steps["columntransformer"].transform(target_customer[feature_columns]),
        n_neighbors=count,
    )
    peers = []
    for distance, index in zip(distances[0], indices[0]):
        row = reference_data.iloc[int(index)]
        peer = {
            "reference_index": int(index),
            "distance": float(distance),
            "similarity_score": float(1.0 / (1.0 + distance)),
        }
        if outcome_column:
            value = row[outcome_column]
            peer["historical_outcome"] = value.item() if hasattr(value, "item") else value
        peers.append(peer)
    return peers
