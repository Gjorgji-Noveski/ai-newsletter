"""Ingestion pipeline for the LLMOps news dataset.

Downloads the dataset from the Hugging Face Hub (caching a local copy), then
runs a cleaning pipeline: drop rows older than one year, drop duplicate rows,
and filter out news that has already appeared in a previous ingestion run
(tracked by a persisted set of title+short_summary hashes).

The output is a cleaned dataset ready for downstream newsletter generation.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from datasets import load_dataset

logger = logging.getLogger(__name__)


@dataclass
class IngestionConfig:
    """Configuration for the ingestion pipeline."""

    dataset_name: str = "zenml/llmops-database"
    split: str = "train"

    # Directory where all local artifacts live.
    data_dir: Path = Path("data")

    # File names (resolved against data_dir).
    raw_filename: str = "raw.parquet"
    cleaned_filename: str = "cleaned.parquet"
    appeared_filename: str = "appeared_news.json"

    # Column names used by the pipeline.
    date_column: str = "created_at"
    title_column: str = "title"
    summary_column: str = "short_summary"

    # Rows with a date older than this many days are dropped.
    max_age_days: int = 365

    # Re-download from the Hub even if a local raw copy exists.
    force_download: bool = False

    @property
    def raw_path(self) -> Path:
        return self.data_dir / self.raw_filename

    @property
    def cleaned_path(self) -> Path:
        return self.data_dir / self.cleaned_filename

    @property
    def appeared_path(self) -> Path:
        return self.data_dir / self.appeared_filename


class AppearedNewsStore:
    """Persisted set of hashes for news that has already been processed.

    A hash is derived from a row's title and short summary. This lets a later
    ingestion run skip articles that were already emitted, even when the source
    dataset is updated with a mix of old and new rows.
    """

    def __init__(self, path: Path, title_column: str, summary_column: str) -> None:
        self._path = path
        self._title_column = title_column
        self._summary_column = summary_column
        self._hashes: set[str] = self._load()

    def _load(self) -> set[str]:
        if not self._path.exists():
            return set()
        with self._path.open("r", encoding="utf-8") as fh:
            return set(json.load(fh))

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as fh:
            # Sorted for a stable, diff-friendly file.
            json.dump(sorted(self._hashes), fh, indent=2)

    @staticmethod
    def hash_row(title: str, summary: str) -> str:
        payload = f"{title}\x00{summary}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def __contains__(self, digest: str) -> bool:
        return digest in self._hashes

    def add(self, digest: str) -> None:
        self._hashes.add(digest)

    def filter_new(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return only rows whose hash is not yet known, registering new hashes.

        New hashes are added to the in-memory set so duplicates *within* this
        batch are also skipped. Call ``save`` to persist.
        """
        keep_mask = []
        for _, row in df.iterrows():
            digest = self.hash_row(
                str(row[self._title_column]), str(row[self._summary_column])
            )
            is_new = digest not in self._hashes
            if is_new:
                self._hashes.add(digest)
            keep_mask.append(is_new)
        return df.loc[keep_mask].reset_index(drop=True)


class NewsIngestion:
    """End-to-end ingestion pipeline producing a cleaned dataset."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        self.config = config or IngestionConfig()
        self.store = AppearedNewsStore(
            self.config.appeared_path,
            self.config.title_column,
            self.config.summary_column,
        )

    def load_raw(self) -> pd.DataFrame:
        """Load the raw dataset, downloading from the Hub if needed."""
        cfg = self.config
        if cfg.raw_path.exists() and not cfg.force_download:
            logger.info("Loading cached raw dataset from %s", cfg.raw_path)
            return pd.read_parquet(cfg.raw_path)

        logger.info("Downloading dataset %r from the Hub", cfg.dataset_name)
        dataset = load_dataset(cfg.dataset_name)
        split = cfg.split if cfg.split in dataset else next(iter(dataset.keys()))
        df = dataset[split].to_pandas()

        cfg.raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cfg.raw_path, index=False)
        logger.info("Cached %d raw rows to %s", len(df), cfg.raw_path)
        return df

    def filter_by_age(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop rows whose date is older than ``max_age_days``."""
        cfg = self.config
        parsed = pd.to_datetime(df[cfg.date_column], utc=True, errors="coerce")
        cutoff = datetime.now(timezone.utc) - timedelta(days=cfg.max_age_days)
        mask = parsed >= cutoff
        dropped = int((~mask).sum())
        logger.info("Age filter: dropping %d rows older than %s", dropped, cutoff.date())
        return df.loc[mask].reset_index(drop=True)

    def drop_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop exact duplicate rows (all columns)."""
        before = len(df)
        deduped = df.drop_duplicates().reset_index(drop=True)
        logger.info("Dedup: dropped %d duplicate rows", before - len(deduped))
        return deduped

    def run(self) -> pd.DataFrame:
        """Run the full pipeline and write the cleaned dataset to disk."""
        cfg = self.config
        df = self.load_raw()
        logger.info("Loaded %d raw rows", len(df))

        df = self.filter_by_age(df)
        df = self.drop_duplicates(df)
        df = self.store.filter_new(df)
        logger.info("%d new rows found after skipping already-appeared news", len(df))

        if cfg.cleaned_path.exists():
            existing = pd.read_parquet(cfg.cleaned_path)
            df = pd.concat([existing, df], ignore_index=True)

        self.store.save()
        cfg.cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cfg.cleaned_path, index=False)
        logger.info("Wrote cleaned dataset (%d rows) to %s", len(df), cfg.cleaned_path)
        return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    NewsIngestion().run()


if __name__ == "__main__":
    main()
