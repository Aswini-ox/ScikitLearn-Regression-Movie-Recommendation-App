"""Download and safely extract the MovieLens Latest Small dataset."""

from __future__ import annotations

import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.utils import DATA_DIR, ensure_project_directories, get_dataset_directory


LOGGER = logging.getLogger(__name__)
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
REQUIRED_FILES = ("movies.csv", "ratings.csv", "tags.csv")


def dataset_exists(dataset_directory: Path | None = None) -> bool:
    """Check whether all source CSV files required by the project are present.

    Args:
        dataset_directory: Optional directory to inspect. Defaults to MovieLens data.

    Returns:
        ``True`` when movies, ratings, and tags files are all present.
    """
    # Use the extracted directory by default while keeping the function testable.
    directory_to_check = dataset_directory or get_dataset_directory()
    return all((directory_to_check / file_name).is_file() for file_name in REQUIRED_FILES)


def extract_zip_safely(zip_path: Path, destination: Path) -> None:
    """Extract a ZIP archive while preventing path-traversal entries.

    Args:
        zip_path: ZIP file to extract.
        destination: Directory receiving extracted files.

    Raises:
        ValueError: If an archive member tries to write outside ``destination``.
    """
    destination.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve()

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            # Validate every path before extracting the archive contents.
            resolved_member = (destination / member.filename).resolve()
            if not resolved_member.is_relative_to(resolved_destination):
                raise ValueError(f"Unsafe path in downloaded archive: {member.filename}")
        archive.extractall(destination)


def download_dataset(force: bool = False) -> Path:
    """Download, extract, and verify MovieLens Latest Small.

    Args:
        force: Download again even when a verified local dataset already exists.

    Returns:
        Path to the directory containing the MovieLens CSV files.

    Raises:
        RuntimeError: If the download or post-extraction validation fails.
    """
    ensure_project_directories()
    extracted_directory = DATA_DIR / "ml-latest-small"
    archive_path = DATA_DIR / "ml-latest-small.zip"

    if dataset_exists(extracted_directory) and not force:
        LOGGER.info("MovieLens dataset already exists at %s", extracted_directory)
        return extracted_directory

    try:
        # A user-agent improves compatibility with servers that reject default clients.
        request = urllib.request.Request(
            DATASET_URL,
            headers={"User-Agent": "Movie-Recommendation-System/1.0"},
        )
        LOGGER.info("Downloading MovieLens Latest Small dataset...")
        with urllib.request.urlopen(request, timeout=60) as response:
            with archive_path.open("wb") as archive_file:
                shutil.copyfileobj(response, archive_file)

        LOGGER.info("Extracting dataset into %s", DATA_DIR)
        extract_zip_safely(archive_path, DATA_DIR)
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as error:
        raise RuntimeError(f"Could not download or extract MovieLens: {error}") from error
    finally:
        # Keep the project lean while preserving the extracted, reproducible source data.
        if archive_path.exists():
            archive_path.unlink()

    if not dataset_exists(extracted_directory):
        raise RuntimeError(
            "Dataset extraction completed, but required CSV files are missing."
        )

    LOGGER.info("Dataset verified successfully at %s", extracted_directory)
    return extracted_directory


def main() -> None:
    """Run the dataset downloader as a command-line program."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    download_dataset()


if __name__ == "__main__":
    main()
