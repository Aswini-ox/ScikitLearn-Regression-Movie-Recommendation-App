"""Matplotlib visualizations for MovieLens exploration and reporting."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.utils import IMAGES_DIR, safe_filename


# Matplotlib otherwise uses a home-directory cache that can be unavailable in sandboxed setups.
MATPLOTLIB_CONFIG_DIR = IMAGES_DIR / ".matplotlib"
MATPLOTLIB_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CONFIG_DIR))

import matplotlib.pyplot as plt


class MovieVisualizer:
    """Create and save clear dataset-exploration charts as PNG images."""

    def __init__(self, output_directory: Path = IMAGES_DIR) -> None:
        """Set the output directory and use a consistent chart appearance.

        Args:
            output_directory: Directory where generated PNG charts are saved.
        """
        self.output_directory = output_directory
        self.output_directory.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-darkgrid")

    def _save_figure(self, figure: plt.Figure, name: str) -> Path:
        """Save, close, and return a Matplotlib figure path.

        Args:
            figure: Matplotlib figure to persist.
            name: Friendly chart name used to construct a safe filename.

        Returns:
            Absolute path to the saved PNG image.
        """
        output_path = self.output_directory / f"{safe_filename(name)}.png"
        figure.tight_layout()
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        return output_path

    def most_rated_movies(self, ratings: pd.DataFrame, top_n: int = 10) -> Path:
        """Plot the movies with the greatest number of user ratings.

        Args:
            ratings: Processed ratings including a movie ``title`` column.
            top_n: Number of movies to display.

        Returns:
            Path to the saved chart image.
        """
        movie_counts = ratings.groupby("title").size().nlargest(top_n).sort_values()
        figure, axis = plt.subplots(figsize=(10, 6))
        axis.barh(movie_counts.index, movie_counts.values, color="#5B8FF9")
        axis.set(title="Most Rated Movies", xlabel="Number of Ratings", ylabel="Movie")
        return self._save_figure(figure, "most_rated_movies")

    def rating_distribution(self, ratings: pd.DataFrame) -> Path:
        """Plot the distribution of rating values.

        Args:
            ratings: Processed ratings containing numeric ``rating`` values.

        Returns:
            Path to the saved chart image.
        """
        figure, axis = plt.subplots(figsize=(9, 5))
        axis.hist(ratings["rating"].dropna(), bins=10, color="#61DDAA", edgecolor="white")
        axis.set(title="Rating Distribution", xlabel="Rating", ylabel="Frequency")
        return self._save_figure(figure, "rating_distribution")

    def genre_distribution(self, movies: pd.DataFrame, top_n: int = 15) -> Path:
        """Plot the most frequently assigned genres across movies.

        Args:
            movies: Processed movies containing pipe-separated ``genres``.
            top_n: Number of genres to display.

        Returns:
            Path to the saved chart image.
        """
        genre_counts = (
            movies["genres"].fillna("").str.split("|").explode().replace("", pd.NA).dropna()
            .value_counts().head(top_n).sort_values()
        )
        figure, axis = plt.subplots(figsize=(10, 6))
        axis.barh(genre_counts.index, genre_counts.values, color="#9270CA")
        axis.set(title="Genre Distribution", xlabel="Movies", ylabel="Genre")
        return self._save_figure(figure, "genre_distribution")

    def movie_popularity(self, ratings: pd.DataFrame, top_n: int = 15) -> Path:
        """Plot rating volume against average rating for popular movies.

        Args:
            ratings: Processed ratings including ``title`` and ``rating`` columns.
            top_n: Number of highly rated-volume movies to annotate.

        Returns:
            Path to the saved chart image.
        """
        popularity = ratings.groupby("title")["rating"].agg(["count", "mean"])
        popular_movies = popularity.nlargest(top_n, "count")
        figure, axis = plt.subplots(figsize=(10, 6))
        axis.scatter(popularity["count"], popularity["mean"], alpha=0.35, color="#F6BD16")
        for title, row in popular_movies.iterrows():
            axis.annotate(title[:25], (row["count"], row["mean"]), fontsize=7)
        axis.set(title="Movie Popularity", xlabel="Number of Ratings", ylabel="Average Rating")
        return self._save_figure(figure, "movie_popularity")

    def user_activity(self, ratings: pd.DataFrame, top_n: int = 15) -> Path:
        """Plot the users with the most recorded movie ratings.

        Args:
            ratings: Processed ratings containing ``userId``.
            top_n: Number of active users to display.

        Returns:
            Path to the saved chart image.
        """
        activity = ratings.groupby("userId").size().nlargest(top_n).sort_values()
        figure, axis = plt.subplots(figsize=(9, 6))
        axis.barh(activity.index.astype(str), activity.values, color="#E8684A")
        axis.set(title="Most Active Users", xlabel="Number of Ratings", ylabel="User ID")
        return self._save_figure(figure, "user_activity")

    def correlation_heatmap(self, ratings: pd.DataFrame) -> Path:
        """Plot correlations among numeric rating fields.

        Args:
            ratings: Processed ratings with numeric columns including rating.

        Returns:
            Path to the saved chart image.
        """
        numeric_columns = ratings.select_dtypes(include="number")
        correlation = numeric_columns.corr(numeric_only=True)
        figure, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        axis.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45, ha="right")
        axis.set_yticks(range(len(correlation.index)), correlation.index)
        axis.set_title("Correlation Heatmap")
        figure.colorbar(image, ax=axis, label="Correlation")
        return self._save_figure(figure, "correlation_heatmap")

    def generate_all(self, movies: pd.DataFrame, ratings: pd.DataFrame) -> list[Path]:
        """Create every project visualization and return their output paths.

        Args:
            movies: Processed movie dataframe.
            ratings: Processed ratings dataframe.

        Returns:
            List of paths for all saved chart images.
        """
        # Keeping the orchestration in one method makes train.py straightforward to read.
        return [
            self.most_rated_movies(ratings),
            self.rating_distribution(ratings),
            self.genre_distribution(movies),
            self.movie_popularity(ratings),
            self.user_activity(ratings),
            self.correlation_heatmap(ratings),
        ]
