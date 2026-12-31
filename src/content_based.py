"""Content-based recommendation using TF-IDF and cosine similarity."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LOGGER = logging.getLogger(__name__)


@dataclass
class ContentBasedRecommender:
    """Recommend movies whose metadata and tags resemble a selected movie."""

    max_features: int = 10_000
    vectorizer: TfidfVectorizer = field(init=False)
    similarity_matrix: csr_matrix | np.ndarray | None = field(default=None, init=False)
    movies: pd.DataFrame | None = field(default=None, init=False)
    movie_id_to_index: dict[int, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        """Initialize the TF-IDF vectorizer after dataclass fields are available."""
        # Bigrams capture useful phrases such as "science fiction" and "martial arts".
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=self.max_features,
        )

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        """Learn TF-IDF features and pairwise cosine similarity from movie metadata.

        Args:
            movies: Processed movie dataframe containing ``combined_features``.

        Returns:
            This fitted recommender instance.
        """
        required_columns = {"movieId", "title", "genres", "combined_features"}
        missing_columns = required_columns.difference(movies.columns)
        if missing_columns:
            raise ValueError(f"Movies dataframe missing columns: {sorted(missing_columns)}")

        self.movies = movies.reset_index(drop=True).copy()
        feature_text = self.movies["combined_features"].fillna("")
        # Fit TF-IDF first, then compare normalized sparse vectors with cosine similarity.
        tfidf_matrix = self.vectorizer.fit_transform(feature_text)
        self.similarity_matrix = cosine_similarity(tfidf_matrix, dense_output=False)
        self.movie_id_to_index = {
            int(movie_id): index for index, movie_id in enumerate(self.movies["movieId"])
        }
        LOGGER.info("Fitted content model for %s movies", len(self.movies))
        return self

    def _require_fitted(self) -> None:
        """Raise a clear error if a prediction method is called before ``fit``.

        Raises:
            RuntimeError: If fitted movie metadata or similarity scores are unavailable.
        """
        if self.movies is None or self.similarity_matrix is None:
            raise RuntimeError("Content model is not fitted. Call fit() before recommending.")

    def search_movies(self, query: str, limit: int = 20) -> pd.DataFrame:
        """Find movie titles that contain a case-insensitive text query.

        Args:
            query: Text to search for in movie titles.
            limit: Maximum number of matching movie rows to return.

        Returns:
            Matching movie metadata sorted alphabetically by title.
        """
        self._require_fitted()
        if not query.strip():
            return self.movies.head(0).copy()
        # Escaping the query avoids treating user-entered characters as regex syntax.
        mask = self.movies["title"].str.contains(query, case=False, regex=False, na=False)
        return self.movies.loc[mask].sort_values("title").head(limit).copy()

    def recommend_by_movie_id(
        self,
        movie_id: int,
        top_n: int = 10,
        genre: str | None = None,
    ) -> pd.DataFrame:
        """Return the most similar movies, optionally restricted to a genre.

        Args:
            movie_id: MovieLens ID of the seed movie.
            top_n: Number of recommendations to return.
            genre: Optional genre that must occur in a recommendation's genre string.

        Returns:
            Recommendation dataframe with a ``similarity_score`` column.
        """
        self._require_fitted()
        if movie_id not in self.movie_id_to_index:
            raise ValueError(f"Unknown movieId: {movie_id}")

        seed_index = self.movie_id_to_index[movie_id]
        # Convert this one sparse similarity row into an ordinary numeric vector for sorting.
        similarity_row = self.similarity_matrix.getrow(seed_index).toarray().ravel()
        recommendations = self.movies.copy()
        recommendations["similarity_score"] = similarity_row
        recommendations = recommendations[recommendations["movieId"] != movie_id]

        if genre and genre != "All":
            recommendations = recommendations[
                recommendations["genres"].str.contains(genre, case=False, regex=False, na=False)
            ]

        return recommendations.sort_values("similarity_score", ascending=False).head(top_n)

    def recommend_by_title(
        self,
        title: str,
        top_n: int = 10,
        genre: str | None = None,
    ) -> pd.DataFrame:
        """Recommend movies similar to the first exact or partial title match.

        Args:
            title: Exact title or search phrase for the seed movie.
            top_n: Number of recommendations to return.
            genre: Optional genre filter for results.

        Returns:
            Recommendation dataframe with similarity scores.
        """
        self._require_fitted()
        exact_matches = self.movies[self.movies["title"].str.casefold() == title.casefold()]
        matches = exact_matches if not exact_matches.empty else self.search_movies(title, limit=1)
        if matches.empty:
            raise ValueError(f"No movie found for title: {title}")
        return self.recommend_by_movie_id(int(matches.iloc[0]["movieId"]), top_n, genre)
