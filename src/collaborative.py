"""User, item, and matrix-factorization collaborative filtering models."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from src.utils import DATA_DIR

# Keep Surprise's optional built-in-dataset cache inside this project's writable data folder.
os.environ.setdefault("SURPRISE_DATA_FOLDER", str(DATA_DIR / "surprise_data"))

from surprise import Dataset, KNNBasic, Reader, SVD


LOGGER = logging.getLogger(__name__)
RecommendationMethod = Literal["user", "item", "svd"]


@dataclass
class CollaborativeRecommender:
    """Train and query user-based, item-based, and SVD recommender models."""

    user_model: KNNBasic | None = field(default=None, init=False)
    item_model: KNNBasic | None = field(default=None, init=False)
    svd_model: SVD | None = field(default=None, init=False)
    trainset: object | None = field(default=None, init=False)
    movies: pd.DataFrame | None = field(default=None, init=False)

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> "CollaborativeRecommender":
        """Train all collaborative algorithms using MovieLens ratings.

        Args:
            ratings: Ratings dataframe with userId, movieId, and rating columns.
            movies: Processed movie dataframe used to map IDs to titles.

        Returns:
            This fitted recommender instance.
        """
        required_columns = {"userId", "movieId", "rating"}
        missing_columns = required_columns.difference(ratings.columns)
        if missing_columns:
            raise ValueError(f"Ratings dataframe missing columns: {sorted(missing_columns)}")

        cleaned_ratings = ratings[["userId", "movieId", "rating"]].dropna().copy()
        rating_minimum = float(cleaned_ratings["rating"].min())
        rating_maximum = float(cleaned_ratings["rating"].max())
        reader = Reader(rating_scale=(rating_minimum, rating_maximum))
        surprise_data = Dataset.load_from_df(cleaned_ratings, reader)
        self.trainset = surprise_data.build_full_trainset()
        self.movies = movies.drop_duplicates("movieId").copy()

        # KNN similarity operates across users when user_based is True and items otherwise.
        self.user_model = KNNBasic(sim_options={"name": "cosine", "user_based": True})
        self.item_model = KNNBasic(sim_options={"name": "cosine", "user_based": False})
        self.svd_model = SVD(n_factors=100, n_epochs=25, lr_all=0.005, reg_all=0.02, random_state=42)

        for model in (self.user_model, self.item_model, self.svd_model):
            model.fit(self.trainset)
        LOGGER.info("Fitted collaborative models using %s ratings", len(cleaned_ratings))
        return self

    def _require_fitted(self) -> None:
        """Ensure all collaborative models have completed training.

        Raises:
            RuntimeError: If a caller requests a prediction before ``fit``.
        """
        models_ready = all((self.user_model, self.item_model, self.svd_model, self.trainset))
        metadata_ready = self.movies is not None
        if not models_ready or not metadata_ready:
            raise RuntimeError("Collaborative models are not fitted. Call fit() first.")

    def get_model(self, method: RecommendationMethod):
        """Return one trained collaborative algorithm by its public method name.

        Args:
            method: ``user``, ``item``, or ``svd``.

        Returns:
            The selected fitted Surprise algorithm.
        """
        self._require_fitted()
        model_lookup = {"user": self.user_model, "item": self.item_model, "svd": self.svd_model}
        if method not in model_lookup:
            raise ValueError(f"Unknown collaborative method: {method}")
        return model_lookup[method]

    def predict_rating(self, user_id: int, movie_id: int, method: RecommendationMethod = "svd") -> float:
        """Estimate a user's rating for an individual movie.

        Args:
            user_id: MovieLens user identifier.
            movie_id: MovieLens movie identifier.
            method: Collaborative algorithm used for prediction.

        Returns:
            Predicted rating as a floating-point number.
        """
        # Surprise handles unknown users and items by backing off to learned global estimates.
        prediction = self.get_model(method).predict(user_id, movie_id)
        return float(prediction.est)

    def recommend_for_user(
        self,
        user_id: int,
        method: RecommendationMethod = "svd",
        top_n: int = 10,
        genre: str | None = None,
    ) -> pd.DataFrame:
        """Recommend unseen movies by scoring each candidate for a known user.

        Args:
            user_id: MovieLens user identifier that exists in the training data.
            method: Collaborative algorithm used to estimate ratings.
            top_n: Number of ranked movie recommendations to return.
            genre: Optional genre that must occur in a recommendation's genre string.

        Returns:
            Movie dataframe with a ``predicted_rating`` column.

        Raises:
            ValueError: If the requested user has no ratings in the trained data.
        """
        self._require_fitted()
        try:
            inner_user_id = self.trainset.to_inner_uid(user_id)
        except ValueError as error:
            raise ValueError(
                f"User {user_id} is not in the dataset. Choose an existing MovieLens user ID."
            ) from error

        # Do not recommend movies the user has already rated.
        rated_items = {
            self.trainset.to_raw_iid(inner_item_id)
            for inner_item_id, _rating in self.trainset.ur[inner_user_id]
        }
        candidates = self.movies[~self.movies["movieId"].isin(rated_items)].copy()
        if genre and genre != "All":
            candidates = candidates[
                candidates["genres"].str.contains(genre, case=False, regex=False, na=False)
            ]

        model = self.get_model(method)
        # Score only unseen candidates and retain a numeric prediction for UI display.
        candidates["predicted_rating"] = candidates["movieId"].map(
            lambda movie_id: float(model.predict(user_id, movie_id).est)
        )
        return candidates.sort_values("predicted_rating", ascending=False).head(top_n)

    def compare_recommendations(self, user_id: int, top_n: int = 10) -> dict[str, pd.DataFrame]:
        """Generate side-by-side top-N recommendations from all three algorithms.

        Args:
            user_id: MovieLens user identifier.
            top_n: Number of recommendations per algorithm.

        Returns:
            Dictionary keyed by model name with its recommendation dataframe.
        """
        return {
            "user_based": self.recommend_for_user(user_id, "user", top_n),
            "item_based": self.recommend_for_user(user_id, "item", top_n),
            "svd": self.recommend_for_user(user_id, "svd", top_n),
        }
