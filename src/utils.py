"""Shared utilities for paths, logging, persistence, and text parsing."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a consistent, readable logger for command-line scripts.

    Args:
        level: Standard library logging level to apply to the root logger.
    """
    # Avoid adding duplicate handlers when a module is imported more than once.
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def ensure_project_directories() -> None:
    """Create the directories used for downloaded data, models, and images."""
    # ``exist_ok`` makes this operation safe to run repeatedly.
    for directory in (DATA_DIR, MODELS_DIR, IMAGES_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_pickle(object_to_save: Any, destination: Path) -> None:
    """Serialize a Python object to a pickle file.

    Args:
        object_to_save: The trained model or metadata object to serialize.
        destination: File path where the pickle object will be written.
    """
    # Ensure a caller can save to a new nested directory without extra setup.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as pickle_file:
        pickle.dump(object_to_save, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(source: Path) -> Any:
    """Load a trusted pickle file from disk.

    Warning:
        Pickle files can execute code when deserialized. Only load files created
        by this project or another source you explicitly trust.

    Args:
        source: Path to the pickle file.

    Returns:
        The deserialized Python object.
    """
    if not source.exists():
        raise FileNotFoundError(f"Model file was not found: {source}")

    with source.open("rb") as pickle_file:
        return pickle.load(pickle_file)


def get_dataset_directory() -> Path:
    """Return the MovieLens directory if downloaded, otherwise the data folder.

    Returns:
        Directory containing the source MovieLens CSV files.
    """
    extracted_directory = DATA_DIR / "ml-latest-small"
    return extracted_directory if extracted_directory.exists() else DATA_DIR


def parse_title_and_year(title: str) -> tuple[str, int | None]:
    """Split a MovieLens title into its display title and final parenthesized year.

    Args:
        title: MovieLens movie title, usually in the form ``Title (1999)``.

    Returns:
        A tuple containing cleaned title text and an optional four-digit year.
    """
    # MovieLens occasionally has parentheses in titles; only treat a final year as metadata.
    matched_year = re.search(r"\s*\((\d{4})\)$", str(title))
    if not matched_year:
        return str(title).strip(), None

    cleaned_title = str(title)[: matched_year.start()].strip()
    return cleaned_title, int(matched_year.group(1))


def safe_filename(value: str) -> str:
    """Convert arbitrary display text into a filesystem-safe filename fragment.

    Args:
        value: Input text that may include unsafe filename characters.

    Returns:
        Lowercase filename fragment containing letters, numbers, and underscores.
    """
    # Replace runs of unsupported characters so generated report names remain portable.
    normalised = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return normalised.strip("_") or "untitled"
