"""Load, clean, merge, and feature-engineer MovieLens data."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils import DATA_DIR, get_dataset_directory, parse_title_and_year


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration values used by :class:`MovieDataPreprocessor`.

    Attributes:
        source_directory: Folder containing MovieLens CSV source files.
        output_directory: Folder where processed CSV files are written.
    """

    source_directory: Path | None = None
    output_directory: Path = DATA_DIR


class MovieDataPreprocessor:
    """Prepare clean movie and rating tables for recommendation algorithms."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        """Initialize the preprocessor with default or supplied file locations.

        Args:
            config: Optional configuration object for custom input/output paths.
        """
        # Resolve the dataset folder at initialization so a just-downloaded dataset is found.
        if config is None:
            self.config = PreprocessingConfig(source_directory=get_dataset_directory())
        elif config.source_directory is None:
            self.config = PreprocessingConfig(
                source_directory=get_dataset_directory(),
                output_directory=config.output_directory,
            )
        else:
            self.config = config

    def load_csv_files(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load every MovieLens CSV file used by the application.

        Returns:
            Movies, ratings, tags, and links dataframes in that order.

        Raises:
            FileNotFoundError: If a required MovieLens file is missing.
        """
        file_names = ("movies.csv", "ratings.csv", "tags.csv", "links.csv")
        paths = {name: self.config.source_directory / name for name in file_names}
        missing_files = [name for name, path in paths.items() if not path.exists()]
        if missing_files:
            raise FileNotFoundError(
                f"Missing MovieLens files in {self.config.source_directory}: {missing_files}"
            )

        # Explicit reads make each expected source table visible and easy to debug.
        movies = pd.read_csv(paths["movies.csv"])
        ratings = pd.read_csv(paths["ratings.csv"])
        tags = pd.read_csv(paths["tags.csv"])
        links = pd.read_csv(paths["links.csv"])
        return movies, ratings, tags, links

    @staticmethod
    def clean_text(value: object) -> str:
        """Normalize free text to lowercase words suitable for TF-IDF.

        Args:
            value: Any value, including missing values, that may contain text.

        Returns:
            Whitespace-normalized lowercase text without punctuation.
        """
        # Convert missing values to empty text before applying regular expressions.
        if pd.isna(value):
            return ""
        text = str(value).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _aggregate_tags(tags: pd.DataFrame) -> pd.DataFrame:
        """Combine all tags for each movie into one cleaned text field.

        Args:
            tags: Raw tags dataframe containing a ``tag`` column.

        Returns:
            One row per movie with a ``tags_text`` column.
        """
        tags_copy = tags.copy()
        tags_copy["tag"] = tags_copy["tag"].fillna("").astype(str)
        # Grouping tags retains useful human-provided vocabulary for content similarity.
        return (
            tags_copy.groupby("movieId", as_index=False)["tag"]
            .agg(" ".join)
            .rename(columns={"tag": "tags_text"})
        )

    @staticmethod
    def _encode_genres(movies: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode MovieLens genres while retaining the original genre string.

        Args:
            movies: Movie dataframe containing the pipe-separated ``genres`` column.

        Returns:
            Dataframe with ``genre_*`` binary columns appended.
        """
        movies_copy = movies.copy()
        # Replace MovieLens' no-genre marker with empty text before splitting categories.
        genre_values = movies_copy["genres"].fillna("").replace("(no genres listed)", "")
        encoded_genres = genre_values.str.get_dummies(sep="|").add_prefix("genre_")
        return pd.concat([movies_copy, encoded_genres], axis=1)

    def preprocess(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create clean movie features and enriched ratings dataframes.

        The method removes duplicate records, fills missing tags and genres, extracts
        release year, creates a TF-IDF-ready combined text feature, and merges ratings
        with movie metadata. It also writes both processed tables to ``data/``.

        Returns:
            A tuple of processed movie features and processed ratings dataframes.
        """
        movies, ratings, tags, _links = self.load_csv_files()

        # Deduplication protects later joins from unexpectedly multiplying rows.
        movies = movies.drop_duplicates(subset="movieId").copy()
        ratings = ratings.drop_duplicates(subset=["userId", "movieId", "timestamp"]).copy()
        tags = tags.drop_duplicates().copy()

        movies["genres"] = movies["genres"].fillna("(no genres listed)")
        movies[["clean_title", "year"]] = movies["title"].apply(
            lambda title: pd.Series(parse_title_and_year(title))
        )
        movies["year"] = movies["year"].astype("Int64")

        tag_summary = self._aggregate_tags(tags)
        movies = movies.merge(tag_summary, on="movieId", how="left")
        movies["tags_text"] = movies["tags_text"].fillna("")
        movies["genres_text"] = movies["genres"].str.replace("|", " ", regex=False)

        # Combining title, genres, and tags gives content filtering richer movie descriptions.
        movies["combined_features"] = (
            movies["clean_title"].map(self.clean_text)
            + " "
            + movies["genres_text"].map(self.clean_text)
            + " "
            + movies["tags_text"].map(self.clean_text)
        ).str.strip()
        movies = self._encode_genres(movies)

        ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
        ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
        ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s", errors="coerce")

        # Aggregate rating signals for the dashboard's trending-movie view.
        rating_summary = (
            ratings.groupby("movieId", as_index=False)["rating"]
            .agg(rating_count="count", average_rating="mean")
        )
        movies = movies.merge(rating_summary, on="movieId", how="left")
        movies["rating_count"] = movies["rating_count"].fillna(0).astype(int)
        movies["average_rating"] = movies["average_rating"].fillna(0.0)

        # Add descriptive fields to each rating so charts and evaluation can use one table.
        processed_ratings = ratings.merge(
            movies[["movieId", "title", "genres", "year"]], on="movieId", how="left"
        )

        self.config.output_directory.mkdir(parents=True, exist_ok=True)
        movies.to_csv(self.config.output_directory / "processed_movies.csv", index=False)
        processed_ratings.to_csv(
            self.config.output_directory / "processed_ratings.csv", index=False
        )
        LOGGER.info("Saved %s movies and %s ratings after preprocessing", len(movies), len(ratings))
        return movies, processed_ratings


def load_processed_data(data_directory: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed data previously written by :class:`MovieDataPreprocessor`.

    Args:
        data_directory: Directory containing the processed CSV files.

    Returns:
        Processed movie features and processed ratings dataframes.
    """
    movies_path = data_directory / "processed_movies.csv"
    ratings_path = data_directory / "processed_ratings.csv"
    if not movies_path.exists() or not ratings_path.exists():
        raise FileNotFoundError("Processed data is missing. Run `python train.py` first.")
    return pd.read_csv(movies_path), pd.read_csv(ratings_path)
