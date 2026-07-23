"""Trending tag calculation for the cleaned LLMOps news dataset.

Reads the cleaned dataset and computes the frequency of tags found in the
comma-separated ``application_tags`` column, then filters the dataset down to
rows that mention one of the most common tags.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TrendingCalculation:
    """Computes trending application tags from the cleaned dataset."""

    cleaned_path: Path = Path("data/cleaned.parquet")
    output_path: Path = Path("data/mostimportant.parquet")
    tags_column: str = "application_tags"
    top_n: int = 3

    def load_cleaned(self) -> pd.DataFrame:
        """Load the cleaned dataset."""
        logger.info("Loading cleaned dataset from %s", self.cleaned_path)
        return pd.read_parquet(self.cleaned_path)

    def split_tags(self, raw_tags: str) -> list[str]:
        """Split a comma-separated tag string into cleaned, non-empty tags."""
        if not raw_tags:
            return []
        return [tag.strip() for tag in raw_tags.split(",") if tag.strip()]

    def tag_frequencies(self, df: pd.DataFrame) -> Counter:
        """Count how often each tag appears across the dataset."""
        counts: Counter = Counter()
        for raw_tags in df[self.tags_column].fillna(""):
            counts.update(self.split_tags(raw_tags))
        return counts

    def top_tags(self, df: pd.DataFrame) -> list[str]:
        """Return the ``top_n`` most common tags."""
        counts = self.tag_frequencies(df)
        return [tag for tag, _ in counts.most_common(self.top_n)]

    def filter_by_top_tags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter the dataset to rows that mention one of the top tags."""
        top_tags = set(self.top_tags(df))
        logger.info("Top %d tags: %s", self.top_n, sorted(top_tags))

        mask = df[self.tags_column].fillna("").apply(
            lambda raw_tags: bool(set(self.split_tags(raw_tags)) & top_tags)
        )
        filtered = df.loc[mask].reset_index(drop=True)
        logger.info(
            "Filtered %d rows down to %d rows matching top tags",
            len(df),
            len(filtered),
        )
        return filtered

    def run(self) -> pd.DataFrame:
        """Load the cleaned dataset, filter to top tags, and write the result."""
        df = self.load_cleaned()
        filtered = self.filter_by_top_tags(df)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        filtered.to_parquet(self.output_path, index=False)
        logger.info("Wrote %d rows to %s", len(filtered), self.output_path)
        return filtered


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    TrendingCalculation().run()


if __name__ == "__main__":
    main()
