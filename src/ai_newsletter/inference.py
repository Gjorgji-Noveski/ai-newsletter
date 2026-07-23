"""Local model inference for classifying newsletter items via Ollama.

``LocalInference`` talks to a local Ollama server, starting it (``ollama
serve``) if it isn't already running, and uses it to classify a single row
of newsletter data into one of a fixed set of categories.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = "http://localhost:11434"


@dataclass
class LocalInference:
    """Runs classification inference against a locally hosted Ollama model."""

    host: str = DEFAULT_HOST
    model: str = field(default="")
    startup_timeout: float = 30.0

    def __post_init__(self) -> None:
        load_dotenv()
        if not self.model:
            self.model = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        self.ensure_server_running()

    def is_server_running(self) -> bool:
        """Check whether the Ollama server is reachable."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=2)
            return response.ok
        except requests.exceptions.RequestException:
            return False

    def ensure_server_running(self) -> None:
        """Start the Ollama server if it isn't already running, and wait for it."""
        if self.is_server_running():
            logger.info("Ollama server already running at %s", self.host)
            return

        logger.info("Ollama server not running, starting `ollama serve`")
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.is_server_running():
                logger.info("Ollama server is up at %s", self.host)
                return
            time.sleep(0.5)

        raise RuntimeError(
            f"Ollama server did not become reachable at {self.host} "
            f"within {self.startup_timeout}s"
        )

    def categorize(self, row: dict[str, Any], categories: list[str]) -> dict[str, str]:
        """Classify a single dataset row into one of ``categories``.

        ``row`` is a single record from ``mostimportant.parquet`` (e.g. a
        ``pandas.Series.to_dict()``). Sends a prompt to the local model asking
        it to pick one of ``categories`` and return JSON of the shape
        ``{"category": "<one of categories>"}``.
        """
        prompt = self._build_prompt(row, categories)
        response = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        return json.loads(response.json()["response"])

    def _build_prompt(self, row: dict[str, Any], categories: list[str]) -> str:
        title = row.get("title", "")
        summary = row.get("short_summary", "")
        tags = row.get("application_tags", "")
        options = ", ".join(categories)
        return (
            "Classify the following news item into exactly one of these "
            f"categories: {options}.\n\n"
            f"Title: {title}\n"
            f"Summary: {summary}\n"
            f"Tags: {tags}\n\n"
            'Respond with JSON only, in the form {"category": "<category>"}.'
        )
