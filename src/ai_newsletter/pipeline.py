"""End-to-end pipeline runner.

Runs ingestion, trending filtering, categorization, and newsletter
generation in sequence.
"""

from __future__ import annotations

import logging

from ai_newsletter.categorization import Categorization
from ai_newsletter.importance import TrendingCalculation
from ai_newsletter.ingestion import NewsIngestion
from ai_newsletter.newslettergenerator import NewsletterGenerator

logger = logging.getLogger(__name__)


def run() -> str:
    """Run the full pipeline end to end and return the generated markdown."""
    logger.info("Starting ingestion")
    NewsIngestion().run()

    logger.info("Starting trending calculation")
    TrendingCalculation().run()

    logger.info("Starting categorization")
    Categorization().run()

    logger.info("Starting newsletter generation")
    markdown = NewsletterGenerator().run()

    logger.info("Pipeline complete")
    return markdown


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run()


if __name__ == "__main__":
    main()
