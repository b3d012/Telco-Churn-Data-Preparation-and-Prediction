"""Shared utility helpers for the telco churn project."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_parent_dir(path: str | Path) -> Path:
    """Create the parent directory for a file path if needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def clean_text_value(value: object) -> object:
    """Normalize text values while preserving missing values."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text == "":
        return pd.NA
    text = " ".join(text.split())
    return text


def normalize_case_insensitive(value: object) -> str | None:
    """Return a lowercase normalized string or None for missing."""
    cleaned = clean_text_value(value)
    if cleaned is pd.NA:
        return None
    return str(cleaned).lower()


def print_section_header(title: str) -> None:
    """Print a consistent terminal section header."""
    line = "=" * len(title)
    print(f"\n{line}\n{title}\n{line}")


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 200) -> Path:
    """Save a matplotlib figure and close it."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def ordered_unique(values: Iterable[object]) -> list[object]:
    """Return unique values in first-seen order."""
    seen: set[object] = set()
    result: list[object] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
