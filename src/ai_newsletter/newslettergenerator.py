"""Newsletter generation from the categorized dataset.

Reads the categorized dataset and renders it into a markdown newsletter:
an LLM-generated introduction, one section per category with a bulleted
list of summaries and links, and an LLM-generated closing section.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ai_newsletter.inference import LocalInference

logger = logging.getLogger(__name__)

SECTION_TITLES = {
    "cool use cases": "Cool Use Cases",
    "industry news": "Industry News",
    "research highlights": "Research Highlights",
}


@dataclass
class NewsletterGenerator:
    """Renders the categorized dataset into a markdown newsletter."""

    input_path: Path = Path("data/categorized.parquet")
    output_path: Path = Path("data/newsletter.md")
    category_column: str = "category"
    title_column: str = "title"
    summary_column: str = "short_summary"
    link_column: str = "source_url"
    section_titles: dict[str, str] = field(default_factory=lambda: dict(SECTION_TITLES))
    inference: LocalInference = field(default_factory=LocalInference)

    def load_input(self) -> pd.DataFrame:
        """Load the categorized dataset."""
        logger.info("Loading dataset from %s", self.input_path)
        return pd.read_parquet(self.input_path)

    def render_item(self, row: pd.Series) -> str:
        """Render a single row as a bullet point with summary and link."""
        return f"- {row[self.summary_column]} ([source]({row[self.link_column]}))"

    def render_section(self, category: str, rows: pd.DataFrame) -> str:
        """Render a category's section heading and bulleted items."""
        heading = self.section_titles.get(category, category.title())
        items = "\n".join(self.render_item(row) for _, row in rows.iterrows())
        return f"## {heading}\n\n{items}"

    def render(self, df: pd.DataFrame) -> str:
        """Render the full markdown newsletter for ``df``."""
        titles = df[self.title_column].tolist()
        copy = self.inference.generate_newsletter_intro_and_closing(titles)
        intro, closing = copy["intro"], copy["closing"]

        sections = [
            self.render_section(category, rows)
            for category, rows in df.groupby(self.category_column, sort=False)
        ]

        parts = [intro, *sections, closing]
        return "\n\n".join(parts) + "\n"

    def run(self) -> str:
        """Generate the newsletter and write it to ``output_path``."""
        df = self.load_input()
        markdown = self.render(df)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(markdown, encoding="utf-8")
        logger.info("Wrote newsletter to %s", self.output_path)
        return markdown


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    NewsletterGenerator().run()


if __name__ == "__main__":
    main()
