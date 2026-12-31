"""Professional Streamlit interface for movie recommendations."""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender
from src.trending import (
    MARKETS,
    MAX_SUPPORTED_YEAR,
    MOVIE_GENRES,
    TrendingMovieError,
    TrendingMovieService,
)
from src.utils import MODELS_DIR, load_pickle


st.set_page_config(page_title="CineMatch | Movie Recommendations", page_icon="🎬", layout="wide")


def apply_dark_theme() -> None:
    """Apply lightweight CSS that gives the app a polished dark appearance."""
    # Native Streamlit controls stay accessible while the surrounding surface changes.
    st.markdown(
        """
        <style>
        .stApp { background: #0b1020; color: #e5e7eb; }
        [data-testid="stSidebar"] { background: #121a2e; }
        .movie-card { background: #18233c; border: 1px solid #2d3a58; border-radius: 14px;
                       padding: 16px; min-height: 140px; margin-bottom: 12px; }
        .poster-placeholder { background: linear-gradient(135deg, #3b4d7d, #1d2946);
                              border-radius: 12px; font-size: 3rem; padding: 22px 4px; text-align: center; }
        .muted { color: #9ca3af; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained recommendation models...")
def load_resources() -> tuple[ContentBasedRecommender, CollaborativeRecommender, pd.DataFrame]:
    """Load trusted trained artifacts once per Streamlit server process.

    Returns:
        Fitted content model, collaborative model, and movie metadata.

    Raises:
        FileNotFoundError: If training artifacts have not been created yet.
    """
    artifact_paths = {
        "content": MODELS_DIR / "content_based_model.pkl",
        "collaborative": MODELS_DIR / "collaborative_models.pkl",
        "metadata": MODELS_DIR / "movies_metadata.pkl",
    }
    missing = [path.name for path in artifact_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained artifacts: {', '.join(missing)}. Run `python train.py`."
        )
    return (
        load_pickle(artifact_paths["content"]),
        load_pickle(artifact_paths["collaborative"]),
        load_pickle(artifact_paths["metadata"]),
    )


def initialise_session_state() -> None:
    """Create session collections used for favorites, history, and searches."""
    # ``setdefault`` preserves choices during Streamlit's automatic script reruns.
    st.session_state.setdefault("favorites", [])
    st.session_state.setdefault("recommendation_history", [])
    st.session_state.setdefault("recent_searches", [])


def get_tmdb_api_key() -> str:
    """Read a TMDb API key from Streamlit secrets or an environment variable.

    Returns:
        Trimmed TMDb key, or an empty string when live movie discovery is not configured.
    """
    # Secrets take precedence so deployed applications do not expose keys in shell history.
    try:
        secret_key = st.secrets.get("TMDB_API_KEY", "")
    except FileNotFoundError:
        secret_key = ""
    return str(secret_key or os.getenv("TMDB_API_KEY", "")).strip()


def add_recent_search(title: str) -> None:
    """Place a selected title at the front of the recent-searches list.

    Args:
        title: Movie title selected by the user.
    """
    prior_searches = [item for item in st.session_state.recent_searches if item != title]
    st.session_state.recent_searches = [title, *prior_searches][:8]


def render_movie_card(movie: pd.Series, score_column: str | None = None) -> None:
    """Render movie information, a poster placeholder, and favorite control.

    Args:
        movie: Movie metadata and optional recommendation score.
        score_column: Name of a numeric score column to show, when available.
    """
    movie_id = int(movie["movieId"])
    year = "—" if pd.isna(movie.get("year")) else int(movie["year"])
    score_html = ""
    if score_column and score_column in movie and pd.notna(movie[score_column]):
        label = "Similarity" if score_column == "similarity_score" else "Predicted rating"
        score_html = f"<p><b>{label}:</b> {float(movie[score_column]):.3f}</p>"

    poster_column, information_column = st.columns([1, 4])
    with poster_column:
        # This avoids needing an external poster API or API key for the project to work.
        st.markdown("<div class='poster-placeholder'>🎬</div>", unsafe_allow_html=True)
    with information_column:
        st.markdown(
            f"<div class='movie-card'><h4>{movie['title']}</h4>"
            f"<p class='muted'>{movie.get('genres', 'Genres unavailable')} · {year}</p>"
            f"{score_html}</div>",
            unsafe_allow_html=True,
        )
        favorite = movie_id in st.session_state.favorites
        if st.button("★ Saved" if favorite else "☆ Add to favorites", key=f"favorite_{movie_id}", disabled=favorite):
            st.session_state.favorites.append(movie_id)
            st.rerun()


def filter_movies(movies: pd.DataFrame, genre: str, year_range: tuple[int, int]) -> pd.DataFrame:
    """Filter movies by optional genre and inclusive release-year range.

    Args:
        movies: Source movie dataframe.
        genre: Genre name or ``All``.
        year_range: Inclusive minimum and maximum release years.

    Returns:
        Filtered movie dataframe.
    """
    filtered = movies.copy()
    if genre != "All":
        filtered = filtered[filtered["genres"].str.contains(genre, case=False, regex=False, na=False)]
    # Missing release years never pass a concrete range filter.
    return filtered[filtered["year"].fillna(0).between(*year_range)]


def render_dashboard(movies: pd.DataFrame) -> None:
    """Render discovery content, trending movies, and recent searches.

    Args:
        movies: Movie metadata dataframe.
    """
    st.title("CineMatch")
    st.caption("Personal movie discovery powered by content and collaborative filtering.")
    st.subheader("Trending movies")
    # Rating count is calculated in preprocessing and is a simple, transparent trend signal.
    trending = movies.nlargest(10, "rating_count")
    st.dataframe(trending[["title", "genres", "year", "rating_count", "average_rating"]], use_container_width=True, hide_index=True)
    if st.session_state.recent_searches:
        st.subheader("Recent searches")
        st.write(" · ".join(st.session_state.recent_searches))


def render_live_trending() -> None:
    """Render live Hollywood and Bollywood discovery with TMDb-powered filters."""
    st.title("Latest & Trending Movies")
    st.caption(
        "Discover live Bollywood, Hollywood, and worldwide movie trends through 2026. "
        "Popularity and ratings are provided by TMDb."
    )
    api_key = get_tmdb_api_key()
    if not api_key:
        st.info("Live results need a free TMDb API key. The existing MovieLens recommenders remain available.")
        st.code(
            'TMDB_API_KEY = "paste_your_tmdb_v3_api_key_here"',
            language="toml",
        )
        st.caption("Save this in `.streamlit/secrets.toml`, then restart Streamlit.")
        return

    market_column, genre_column, category_column = st.columns(3)
    with market_column:
        market = st.selectbox("Cinema", list(MARKETS))
    with genre_column:
        genre_name = st.selectbox("Movie type / genre", list(MOVIE_GENRES))
    with category_column:
        category = st.selectbox("Recommendation type", ["Trending this week", "Popular now", "Top rated"])
    year_range = st.slider(
        "Release years", min_value=2020, max_value=MAX_SUPPORTED_YEAR, value=(2024, MAX_SUPPORTED_YEAR)
    )

    if st.button("Load live recommendations", type="primary"):
        try:
            service = TrendingMovieService(api_key)
            movies = service.discover_movies(
                market=market,
                genre_id=MOVIE_GENRES[genre_name],
                start_year=year_range[0],
                end_year=year_range[1],
                category=category,
            )
            if movies.empty:
                st.warning("No movies match those live filters. Try a different genre or year range.")
                return
            st.subheader(f"{market} · {genre_name} · {category}")
            for _, movie in movies.iterrows():
                poster_column, detail_column = st.columns([1, 4])
                with poster_column:
                    if movie["poster_url"]:
                        st.image(movie["poster_url"], use_container_width=True)
                    else:
                        st.markdown("<div class='poster-placeholder'>🎬</div>", unsafe_allow_html=True)
                with detail_column:
                    st.markdown(f"#### {movie['title']}")
                    st.caption(
                        f"Released: {movie['release_date']} · TMDb rating: {movie['vote_average']:.1f}/10 "
                        f"({int(movie['vote_count']):,} votes)"
                    )
                    st.write(movie["overview"])
                    st.divider()
        except (TrendingMovieError, ValueError) as error:
            st.error(str(error))


def render_recommendations(
    content_model: ContentBasedRecommender,
    collaborative_model: CollaborativeRecommender,
    movies: pd.DataFrame,
) -> None:
    """Render filters, search, method selection, and ranked recommendations.

    Args:
        content_model: Fitted content-based recommender.
        collaborative_model: Fitted collaborative recommender.
        movies: Movie metadata used in discovery controls.
    """
    st.title("Find your next movie")
    genres = sorted({genre for value in movies["genres"].dropna() for genre in value.split("|")})
    years = movies["year"].dropna().astype(int)
    allowed_years = (int(years.min()), int(years.max()))
    genre_column, year_column = st.columns(2)
    with genre_column:
        selected_genre = st.selectbox("Genre filter", ["All", *genres])
    with year_column:
        selected_years = st.slider("Release year", allowed_years[0], allowed_years[1], allowed_years)

    available_movies = filter_movies(movies, selected_genre, selected_years)
    if available_movies.empty:
        st.warning("No movies match those filters. Try a broader range.")
        return

    method = st.selectbox(
        "Recommendation method",
        ["Content-based", "User-based collaborative", "Item-based collaborative", "SVD matrix factorization"],
    )
    title = st.selectbox("Movie search", available_movies["title"].sort_values().tolist())
    add_recent_search(title)
    user_id = None
    if method != "Content-based":
        user_id = st.number_input("MovieLens user ID", min_value=1, value=1, step=1)

    if st.button("Generate top 10 recommendations", type="primary"):
        try:
            if method == "Content-based":
                selected_movie = available_movies.loc[available_movies["title"] == title].iloc[0]
                recommendations = content_model.recommend_by_movie_id(
                    int(selected_movie["movieId"]), top_n=10, genre=selected_genre
                )
                score_column = "similarity_score"
            else:
                method_map = {
                    "User-based collaborative": "user",
                    "Item-based collaborative": "item",
                    "SVD matrix factorization": "svd",
                }
                recommendations = collaborative_model.recommend_for_user(
                    int(user_id), method=method_map[method], top_n=10, genre=selected_genre
                )
                recommendations = filter_movies(recommendations, "All", selected_years)
                score_column = "predicted_rating"
            st.session_state.recommendation_history = ([
                {"method": method, "seed_movie": title, "results": len(recommendations)}
            ] + st.session_state.recommendation_history)[:10]
            st.subheader("Top recommendations")
            for _, movie in recommendations.iterrows():
                render_movie_card(movie, score_column)
        except (RuntimeError, ValueError) as error:
            st.error(str(error))


def render_favorites(movies: pd.DataFrame) -> None:
    """Render saved favorite movies from the current browser session.

    Args:
        movies: Movie metadata used to resolve favorite movie IDs.
    """
    st.title("Favorite movies")
    saved_movies = movies[movies["movieId"].isin(st.session_state.favorites)]
    if saved_movies.empty:
        st.info("Your favorites list is empty. Add a movie from a recommendation card.")
        return
    for _, movie in saved_movies.iterrows():
        render_movie_card(movie)


def render_history() -> None:
    """Render recommendation requests made in the current browser session."""
    st.title("Recommendation history")
    if not st.session_state.recommendation_history:
        st.info("Recommendations you generate will appear here.")
        return
    st.dataframe(pd.DataFrame(st.session_state.recommendation_history), use_container_width=True, hide_index=True)


def main() -> None:
    """Run the Streamlit interface and route to the chosen page."""
    apply_dark_theme()
    initialise_session_state()
    with st.sidebar:
        st.header("🎬 CineMatch")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Recommendations", "Latest & Trending", "Favorites", "History"],
        )
        st.caption("Train models with `python train.py` before first use.")
    try:
        content_model, collaborative_model, movies = load_resources()
    except FileNotFoundError as error:
        st.title("CineMatch")
        st.warning(str(error))
        st.code("python train.py\nstreamlit run app.py", language="bash")
        return

    if page == "Dashboard":
        render_dashboard(movies)
    elif page == "Recommendations":
        render_recommendations(content_model, collaborative_model, movies)
    elif page == "Latest & Trending":
        render_live_trending()
    elif page == "Favorites":
        render_favorites(movies)
    else:
        render_history()


if __name__ == "__main__":
    main()
