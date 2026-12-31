"""Train all Movie Recommendation System models and save project artifacts."""

from __future__ import annotations

import argparse
import logging

from download_dataset import dataset_exists, download_dataset
from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender
from src.evaluation import evaluate_algorithms
from src.preprocessing import MovieDataPreprocessor
from src.utils import DATA_DIR, MODELS_DIR, configure_logging, ensure_project_directories, save_pickle
from src.visualization import MovieVisualizer


LOGGER = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse optional command-line flags for the training workflow.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Train the Movie Recommendation System")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip holdout evaluation to shorten training time.",
    )
    return parser.parse_args()


def train_all_models(skip_evaluation: bool = False) -> None:
    """Download data when needed, train all models, and save application artifacts.

    Args:
        skip_evaluation: Do not compute holdout metrics when set to ``True``.
    """
    ensure_project_directories()
    if not dataset_exists(DATA_DIR / "ml-latest-small"):
        download_dataset()

    # Preprocessing produces the two canonical dataframes consumed by later stages.
    preprocessor = MovieDataPreprocessor()
    movies, ratings = preprocessor.preprocess()

    content_recommender = ContentBasedRecommender().fit(movies)
    collaborative_recommender = CollaborativeRecommender().fit(ratings, movies)

    # Store complete fitted objects; the Streamlit app loads these without retraining.
    save_pickle(content_recommender, MODELS_DIR / "content_based_model.pkl")
    save_pickle(collaborative_recommender, MODELS_DIR / "collaborative_models.pkl")
    save_pickle(content_recommender.similarity_matrix, MODELS_DIR / "content_similarity_matrix.pkl")
    save_pickle(movies, MODELS_DIR / "movies_metadata.pkl")

    MovieVisualizer().generate_all(movies, ratings)
    if not skip_evaluation:
        metrics = evaluate_algorithms(ratings)
        metrics.to_csv(MODELS_DIR / "evaluation_metrics.csv", index=False)
        LOGGER.info("Saved model evaluation metrics to models/evaluation_metrics.csv")

    LOGGER.info("Training complete. Start the application with: streamlit run app.py")


def main() -> None:
    """Configure logging and run the command-line training entry point."""
    configure_logging()
    arguments = parse_arguments()
    train_all_models(skip_evaluation=arguments.skip_evaluation)


if __name__ == "__main__":
    main()
