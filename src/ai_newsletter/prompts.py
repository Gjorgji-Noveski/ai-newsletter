"""Centralized prompt templates for LLM inference calls."""

from __future__ import annotations

from typing import Any

CATEGORIZE_ROW_TEMPLATE = (
    "You are an expert news classification system with extensive experience "
    "categorizing news articles across a wide range of topics. Your task is "
    "to assign the article to the single most appropriate category based on "
    "its primary subject matter. Consider the title, summary, and tags "
    "together, and choose exactly one category from the provided list. "
    "Do not invent new categories or return multiple categories.\n\n"
    "Available categories: {options}\n\n"
    "Title: {title}\n"
    "Summary: {summary}\n"
    "Tags: {tags}\n\n"
    'Respond with JSON only, in the form {{"category": "<category>"}}.'
)


def build_categorize_prompt(row: dict[str, Any], categories: list[str]) -> str:
    """Build the prompt used to classify a single row into one of ``categories``."""
    return CATEGORIZE_ROW_TEMPLATE.format(
        options=", ".join(categories),
        title=row.get("title", ""),
        summary=row.get("short_summary", ""),
        tags=row.get("application_tags", ""),
    )


NEWSLETTER_INTRO_CLOSING_TEMPLATE = (
    "You are the editor of an AI/LLMOps newsletter. Write two short pieces "
    "of copy for today's issue:\n"
    "1. An introduction (2-3 sentences) welcoming readers and teasing the "
    "topics covered below without listing every item verbatim. Do not use "
    "a greeting like 'Dear reader'.\n"
    "2. A closing section (1-2 sentences) that wraps up today's issue and "
    "thanks the reader for reading.\n"
    "Do not use markdown headings in either piece.\n\n"
    "Today's headlines:\n{titles}\n\n"
    'Respond with JSON only, in the form {{"intro": "<introduction>", "closing": "<closing>"}}.'
)


def build_newsletter_intro_closing_prompt(titles: list[str]) -> str:
    """Build the prompt used to generate the newsletter's intro and closing."""
    return NEWSLETTER_INTRO_CLOSING_TEMPLATE.format(
        titles="\n".join(f"- {t}" for t in titles)
    )
