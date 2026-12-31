"""Evaluation metrics for recommendation ranking and rating prediction."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd

from src.utils import DATA_DIR

# Keep Surprise's optional built-in-dataset cache inside this project's writable data folder.
os.environ.setdefault("SURPRISE_DATA_FOLDER", str(DATA_DIR / "surprise_data"))

from surprise import Dataset, KNNBasic, Reader, SVD, accuracy
from surprise.model_selection import train_test_split


def _group_predictions(predictions: Iterable[object]) -> dict[object, list[object]]:
    """Group Surprise prediction objects by user and rank them by estimate.

    Args:
        predictions: Surprise prediction results with uid, r_ui, and est fields.

    Returns:
        Mapping of user IDs to descending estimated-rating predictions.
    """
    grouped_predictions: dict[object, list[object]] = defaultdict(list)
    for prediction in predictions:
        grouped_predictions[prediction.uid].append(prediction)
    # Sorting here gives every ranking metric the same deterministic recommendation order.
    return {
        user_id: sorted(user_predictions, key=lambda item: item.est, reverse=True)
        for user_id, user_predictions in grouped_predictions.items()
    }


def precision_at_k(predictions: Iterable[object], k: int = 10, threshold: float = 3.5) -> float:
    """Compute mean Precision@K using ratings at or above a relevance threshold.

    Args:
        predictions: Surprise predictions from an evaluation test set.
        k: Number of highest-ranked predictions considered per user.
        threshold: Actual rating that defines a relevant movie.

    Returns:
        Average precision across users who received at least one prediction.
    """
    grouped = _group_predictions(predictions)
    values: list[float] = []
    for user_predictions in grouped.values():
        top_predictions = user_predictions[:k]
        relevant_recommended = sum(
            prediction.r_ui >= threshold for prediction in top_predictions
        )
        # Short test lists use their actual length as the denominator.
        values.append(relevant_recommended / len(top_predictions) if top_predictions else 0.0)
    return float(np.mean(values)) if values else 0.0


def recall_at_k(predictions: Iterable[object], k: int = 10, threshold: float = 3.5) -> float:
    """Compute mean Recall@K against relevant items in each user's test predictions.

    Args:
        predictions: Surprise predictions from an evaluation test set.
        k: Number of highest-ranked predictions considered per user.
        threshold: Actual rating that defines a relevant movie.

    Returns:
        Average recall across users with at least one relevant test item.
    """
    grouped = _group_predictions(predictions)
    values: list[float] = []
    for user_predictions in grouped.values():
        relevant_total = sum(prediction.r_ui >= threshold for prediction in user_predictions)
        if not relevant_total:
            continue
        relevant_recommended = sum(
            prediction.r_ui >= threshold for prediction in user_predictions[:k]
        )
        values.append(relevant_recommended / relevant_total)
    return float(np.mean(values)) if values else 0.0


def mean_average_precision(
    predictions: Iterable[object],
    k: int = 10,
    threshold: float = 3.5,
) -> float:
    """Compute MAP@K for ranked Surprise predictions.

    Args:
        predictions: Surprise predictions from an evaluation test set.
        k: Maximum ranking depth included in average precision.
        threshold: Actual rating that defines a relevant movie.

    Returns:
        Mean of each user's average precision at K.
    """
    grouped = _group_predictions(predictions)
    average_precisions: list[float] = []
    for user_predictions in grouped.values():
        total_relevant = sum(prediction.r_ui >= threshold for prediction in user_predictions)
        if not total_relevant:
            continue
        hits = 0
        precision_sum = 0.0
        for rank, prediction in enumerate(user_predictions[:k], start=1):
            if prediction.r_ui >= threshold:
                hits += 1
                precision_sum += hits / rank
        average_precisions.append(precision_sum / min(total_relevant, k))
    return float(np.mean(average_precisions)) if average_precisions else 0.0


def root_mean_squared_error(predictions: Iterable[object]) -> float:
    """Compute RMSE for Surprise predictions without printing to standard output.

    Args:
        predictions: Surprise predictions containing actual and estimated ratings.

    Returns:
        Root mean squared prediction error.
    """
    # Surprise's accuracy helper is battle-tested and supports standard prediction objects.
    return float(accuracy.rmse(list(predictions), verbose=False))


def evaluate_algorithms(ratings: pd.DataFrame, test_size: float = 0.2) -> pd.DataFrame:
    """Train a holdout split and compare KNN user/item methods with SVD.

    Args:
        ratings: Ratings dataframe with userId, movieId, and rating columns.
        test_size: Fraction of ratings held out for evaluation.

    Returns:
        Dataframe with RMSE, Precision@10, Recall@10, and MAP@10 per algorithm.
    """
    ratings_data = ratings[["userId", "movieId", "rating"]].dropna().copy()
    reader = Reader(
        rating_scale=(float(ratings_data["rating"].min()), float(ratings_data["rating"].max()))
    )
    dataset = Dataset.load_from_df(ratings_data, reader)
    trainset, testset = train_test_split(dataset, test_size=test_size, random_state=42)
    algorithms = {
        "user_based_knn": KNNBasic(sim_options={"name": "cosine", "user_based": True}),
        "item_based_knn": KNNBasic(sim_options={"name": "cosine", "user_based": False}),
        "svd": SVD(n_factors=100, n_epochs=25, random_state=42),
    }
    evaluation_rows: list[dict[str, float | str]] = []
    for algorithm_name, algorithm in algorithms.items():
        # Use the same split for all algorithms so their scores are directly comparable.
        predictions = algorithm.fit(trainset).test(testset)
        evaluation_rows.append(
            {
                "algorithm": algorithm_name,
                "rmse": root_mean_squared_error(predictions),
                "precision_at_10": precision_at_k(predictions),
                "recall_at_10": recall_at_k(predictions),
                "map_at_10": mean_average_precision(predictions),
            }
        )
    return pd.DataFrame(evaluation_rows).sort_values("rmse").reset_index(drop=True)
