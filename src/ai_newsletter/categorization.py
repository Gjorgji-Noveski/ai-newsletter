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
    output_path: Path = Path("data/categorized.parquet")
    categories: list[str] = field(default_factory=lambda: list(CATEGORIES))
    inference: LocalInference = field(default_factory=LocalInference)
    limit: int = 10

    def load_input(self) -> pd.DataFrame:
        """Load the filtered, top-tag dataset to categorize, capped at ``limit`` rows."""
        logger.info("Loading dataset from %s", self.input_path)
        df = pd.read_parquet(self.input_path)
        return df.head(self.limit).reset_index(drop=True)

    def categorize_row(self, row: pd.Series) -> str:
        """Classify a single row into one of ``self.categories``."""
        result = self.inference.categorize(row.to_dict(), self.categories)
        return result["category"]

    def run(self) -> pd.DataFrame:
        """Categorize rows and write the result (with a ``category`` column)."""
        df = self.load_input()
        df["category"] = df.apply(self.categorize_row, axis=1)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.output_path, index=False)
        logger.info("Wrote %d categorized rows to %s", len(df), self.output_path)
        return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    Categorization().run()


if __name__ == "__main__":
    main()
