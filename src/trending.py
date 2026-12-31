"""Live Bollywood and Hollywood movie discovery through the TMDb API."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
import requests


LOGGER = logging.getLogger(__name__)
TMDB_BASE_URL = "https://api.themoviedb.org/3"
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w342"
MAX_SUPPORTED_YEAR = 2026

# TMDb's stable movie-genre IDs make the UI usable without a separate API request.
MOVIE_GENRES: dict[str, int | None] = {
    "All genres": None,
    "Action": 28,
    "Adventure": 12,
    "Animation": 16,
    "Comedy": 35,
    "Crime": 80,
    "Documentary": 99,
    "Drama": 18,
    "Family": 10751,
    "Fantasy": 14,
    "History": 36,
    "Horror": 27,
    "Music": 10402,
    "Mystery": 9648,
    "Romance": 10749,
    "Science Fiction": 878,
    "Thriller": 53,
    "War": 10752,
    "Western": 37,
}


class TrendingMovieError(RuntimeError):
    """Raised when TMDb cannot return a usable list of trending movies."""


@dataclass(frozen=True)
class MarketConfig:
    """TMDb query settings that define a movie market.

    Attributes:
        region: ISO 3166-1 market code sent to TMDb.
        language: Localized response language requested from TMDb.
        original_language: Optional ISO language filter for the original audio.
    """

    region: str | None
    language: str
    original_language: str | None = None


MARKETS: dict[str, MarketConfig] = {
    "All markets": MarketConfig(region=None, language="en-US"),
    "Hollywood": MarketConfig(region="US", language="en-US", original_language="en"),
    "Bollywood (Hindi)": MarketConfig(region="IN", language="hi-IN", original_language="hi"),
}


class TrendingMovieService:
    """Retrieve current and recent movie recommendations from TMDb."""

    def __init__(self, api_key: str) -> None:
        """Initialize a service with a TMDb v3 API key.

        Args:
            api_key: Private TMDb v3 API key. It is never written to disk or logs.
        """
        self.api_key = api_key.strip()

    def _request(self, endpoint: str, parameters: dict[str, object]) -> dict[str, object]:
        """Call a TMDb endpoint and translate network errors into a clear app error.

        Args:
            endpoint: API route starting with a slash.
            parameters: Query parameters excluding the private API key.

        Returns:
            Parsed JSON response from TMDb.

        Raises:
            TrendingMovieError: If credentials, networking, or TMDb response is invalid.
        """
        if not self.api_key:
            raise TrendingMovieError(
                "Add a TMDB_API_KEY to Streamlit secrets or environment variables to load live trends."
            )
        request_parameters = {"api_key": self.api_key, **parameters}
        try:
            response = requests.get(
                f"{TMDB_BASE_URL}{endpoint}", params=request_parameters, timeout=20
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            raise TrendingMovieError(f"TMDb request failed: {error}") from error
        except ValueError as error:
            raise TrendingMovieError("TMDb returned an unreadable response.") from error

    @staticmethod
    def _to_dataframe(results: list[dict[str, object]]) -> pd.DataFrame:
        """Convert TMDb movie results into display-ready records.

        Args:
            results: Raw ``results`` list from a TMDb response.

        Returns:
            Dataframe containing titles, dates, scores, summaries, and poster URLs.
        """
        records: list[dict[str, object]] = []
        for movie in results:
            poster_path = movie.get("poster_path")
            records.append(
                {
                    "tmdb_id": movie.get("id"),
                    "title": movie.get("title") or movie.get("original_title") or "Untitled",
                    "release_date": movie.get("release_date") or "Release date unavailable",
                    "vote_average": float(movie.get("vote_average") or 0.0),
                    "vote_count": int(movie.get("vote_count") or 0),
                    "popularity": float(movie.get("popularity") or 0.0),
                    "overview": movie.get("overview") or "No synopsis is available yet.",
                    "poster_url": f"{POSTER_BASE_URL}{poster_path}" if poster_path else None,
                    "genre_ids": movie.get("genre_ids") or [],
                }
            )
        return pd.DataFrame(records)

    def discover_movies(
        self,
        market: str,
        genre_id: int | None,
        start_year: int,
        end_year: int,
        category: str,
        limit: int = 20,
    ) -> pd.DataFrame:
        """Return current movie recommendations filtered by market, genre, and years.

        Args:
            market: Key from :data:`MARKETS`.
            genre_id: Optional TMDb genre identifier.
            start_year: Earliest included release year.
            end_year: Latest included release year; capped at 2026.
            category: ``Popular now``, ``Top rated``, or ``Trending this week``.
            limit: Maximum number of movie cards returned, up to 20 per TMDb page.

        Returns:
            Display-ready dataframe of live movie results.

        Raises:
            ValueError: If filter values are outside the supported range.
        """
        if market not in MARKETS:
            raise ValueError(f"Unsupported market: {market}")
        if start_year > end_year or end_year > MAX_SUPPORTED_YEAR:
            raise ValueError(f"Choose a valid range ending no later than {MAX_SUPPORTED_YEAR}.")

        market_config = MARKETS[market]
        if category == "Trending this week" and market == "All markets":
            # TMDb has a dedicated global daily/weekly trend signal distinct from popularity.
            response = self._request("/trending/movie/week", {"language": market_config.language})
            results = response.get("results", [])
            return self._to_dataframe(results[:limit])

        sort_by = "vote_average.desc" if category == "Top rated" else "popularity.desc"
        parameters: dict[str, object] = {
            "language": market_config.language,
            "sort_by": sort_by,
            "include_adult": "false",
            "include_video": "false",
            "primary_release_date.gte": f"{start_year}-01-01",
            "primary_release_date.lte": f"{end_year}-12-31",
            "vote_count.gte": 25 if category == "Top rated" else 0,
            "page": 1,
        }
        if market_config.region:
            parameters["region"] = market_config.region
        if market_config.original_language:
            parameters["with_original_language"] = market_config.original_language
        if genre_id is not None:
            parameters["with_genres"] = genre_id

        response = self._request("/discover/movie", parameters)
        results = response.get("results", [])
        if not isinstance(results, list):
            raise TrendingMovieError("TMDb returned no valid movie results.")
        return self._to_dataframe(results[:limit])
