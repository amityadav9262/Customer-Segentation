from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .data_loader import get_project_root

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "TenureMonths",
    "AvgTransactionValue",
    "LoyaltyScore",
]
SEGMENT_LABELS = [
    "Premium Customers",
    "Loyal Customers",
    "Regular Customers",
    "Budget Customers",
]
MODEL_FILENAME = "kmeans_model.pkl"


def get_model_path() -> Path:
    model_dir = get_project_root() / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / MODEL_FILENAME


def clean_and_prepare(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    df_clean = df.copy()
    df_clean = df_clean.drop_duplicates(subset=["CustomerID"]).reset_index(drop=True)
    df_clean["Age"] = df_clean["Age"].fillna(df_clean["Age"].median()).astype(int)
    df_clean["AnnualIncome"] = df_clean["AnnualIncome"].fillna(df_clean["AnnualIncome"].median()).astype(int)
    df_clean["SpendingScore"] = df_clean["SpendingScore"].fillna(df_clean["SpendingScore"].median()).astype(int)
    df_clean["TenureMonths"] = df_clean["TenureMonths"].fillna(df_clean["TenureMonths"].median()).astype(int)
    df_clean["AvgTransactionValue"] = df_clean["AvgTransactionValue"].fillna(df_clean["AvgTransactionValue"].median()).astype(float)
    df_clean["LoyaltyScore"] = df_clean["LoyaltyScore"].fillna(df_clean["LoyaltyScore"].median()).astype(int)
    df_clean = df_clean[df_clean["AnnualIncome"] > 0].copy()
    df_clean = df_clean[df_clean["SpendingScore"].between(0, 100)].copy()

    feature_matrix = df_clean[FEATURE_COLUMNS].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_matrix)
    return df_clean, X_scaled, scaler


def compute_elbow(X: np.ndarray, max_clusters: int = 8) -> list:
    sse = []
    for k in range(1, max_clusters + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X)
        sse.append(model.inertia_)
    return sse


def train_kmeans(X: np.ndarray, n_clusters: int = 4) -> KMeans:
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    model.fit(X)
    return model


def save_trained_model(model: KMeans, scaler: StandardScaler, model_path: Optional[Path] = None) -> Path:
    if model_path is None:
        model_path = get_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, model_path)
    logger.info("Saved trained KMeans model to %s", model_path)
    return model_path


def load_trained_model(model_path: Optional[Path] = None) -> Tuple[KMeans, StandardScaler]:
    if model_path is None:
        model_path = get_model_path()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    data = joblib.load(model_path)
    logger.info("Loaded trained KMeans model from %s", model_path)
    return data["model"], data["scaler"]


def create_segment_map(model: KMeans) -> Dict[int, str]:
    centers = model.cluster_centers_
    cluster_rank = []
    for index, center in enumerate(centers):
        score = center[1] * 0.45 + center[2] * 0.35 + center[5] * 0.2
        cluster_rank.append((index, score))

    cluster_rank.sort(key=lambda item: item[1], reverse=True)
    rank_order = [cluster for cluster, _ in cluster_rank]
    labels = SEGMENT_LABELS if len(centers) == len(SEGMENT_LABELS) else [f"Segment {i + 1}" for i in range(len(centers))]
    segment_map = {cluster: labels[pos] for pos, cluster in enumerate(rank_order)}
    logger.debug("Generated segment map: %s", segment_map)
    return segment_map


def assign_clusters(df: pd.DataFrame, X_scaled: np.ndarray, model: KMeans) -> pd.DataFrame:
    df_segmented = df.copy()
    df_segmented["Cluster"] = model.predict(X_scaled)
    segment_map = create_segment_map(model)
    df_segmented["Segment"] = df_segmented["Cluster"].map(segment_map)
    return df_segmented


def get_cluster_summary(df_segmented: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df_segmented.groupby("Segment")[FEATURE_COLUMNS + ["CustomerID"]]
        .agg(
            Customers=("CustomerID", "count"),
            Age=("Age", "mean"),
            AnnualIncome=("AnnualIncome", "mean"),
            SpendingScore=("SpendingScore", "mean"),
            TenureMonths=("TenureMonths", "mean"),
            AvgTransactionValue=("AvgTransactionValue", "mean"),
            LoyaltyScore=("LoyaltyScore", "mean"),
        )
        .round(1)
        .reset_index()
    )
    return summary


def get_recommendations() -> dict:
    return {
        "Premium Customers": "Offer bespoke loyalty benefits, premium bundles, and invitation-only promotions.",
        "Loyal Customers": "Reward repeat purchases with accelerated points, referral bonuses, and personalized offers.",
        "Regular Customers": "Use targeted campaigns, upsell relevant services, and incentivize larger shopping baskets.",
        "Budget Customers": "Promote value-driven packages, cost-saving offers, and loyalty programs for long-term retention.",
    }
