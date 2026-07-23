"""Categorization of newsletter items into editorial sections.

Reads the top-tag-filtered dataset and, for each row, calls out to
``LocalInference`` to classify it into one of a fixed set of newsletter
sections (research highlights, industry news, cool use cases).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ai_newsletter.inference import LocalInference

logger = logging.getLogger(__name__)

CATEGORIES = ["research highlights", "industry news", "cool use cases"]


@dataclass
class Categorization:
    """Assigns each row of the most-important dataset to a newsletter section."""

    input_path: Path = Path("data/mostimportant.parquet")
    categories: list[str] = field(default_factory=lambda: list(CATEGORIES))
    inference: LocalInference = field(default_factory=LocalInference)

    def load_input(self) -> pd.DataFrame:
        """Load the filtered, top-tag dataset to categorize."""
        logger.info("Loading dataset from %s", self.input_path)
        return pd.read_parquet(self.input_path)

    def categorize_row(self, row: pd.Series) -> str:
        """Classify a single row into one of ``self.categories``."""
        result = self.inference.categorize(row.to_dict(), self.categories)
        return result["category"]

    def run(self) -> pd.DataFrame:
        """Categorize every row and attach the result as a ``category`` column."""
        df = self.load_input()
        df["category"] = df.apply(self.categorize_row, axis=1)
        return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    Categorization().run()


if __name__ == "__main__":
    main()
