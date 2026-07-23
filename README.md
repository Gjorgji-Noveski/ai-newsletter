# AI Newsletter

Generates an AI/LLMOps newsletter from the [zenml/llmops-database](https://huggingface.co/datasets/zenml/llmops-database) Hugging Face dataset. The pipeline downloads and cleans the dataset, finds the most trending items, categorizes them into editorial sections using a local LLM, and renders the result as a markdown newsletter.

## Pipeline

1. **Ingestion** (`ingestion.py`) — downloads the dataset from the Hugging Face Hub (caching it locally), drops rows older than one year, removes duplicates, and filters out news already emitted in a previous run.
2. **Trending** (`importance.py`) — computes the most frequent `application_tags` and filters the cleaned dataset down to rows matching the top tags.
3. **Categorization** (`categorization.py`) — classifies each item into one of `research highlights`, `industry news`, or `cool use cases` using a local Ollama model.
4. **Newsletter generation** (`newslettergenerator.py`) — writes a markdown newsletter with an LLM-generated intro/closing and one section per category.

Each stage reads/writes parquet files under `data/`.

## Prerequisites

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) for dependency management
- [Ollama](https://ollama.com/) for local LLM inference

Install Ollama and pull the model used for categorization and copywriting:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
```

## Setup

```bash
uv sync
cp .env.example .env
```

Set the model to use in `.env` (defaults to `llama3.2`):

```
OLLAMA_MODEL=llama3.2
```

## Usage

Run the full pipeline end to end:

```bash
uv run python -m ai_newsletter.pipeline
```

The final newsletter is written to `data/newsletter.md`.

Alternatively, run each stage individually:

```bash
uv run python -m ai_newsletter.ingestion
uv run python -m ai_newsletter.importance
uv run python -m ai_newsletter.categorization
uv run python -m ai_newsletter.newslettergenerator
```

## Scheduled runs

A GitHub Actions workflow (`.github/workflows/weekly-newsletter.yml`) runs the full pipeline every Sunday at 08:00 UTC, installing Ollama, pulling the model, and running `ai_newsletter.pipeline`. The generated newsletter is uploaded as a build artifact. It can also be triggered manually from the Actions tab (`workflow_dispatch`).

## Project structure

```
src/ai_newsletter/
├── pipeline.py             # End-to-end runner (all stages in sequence)
├── ingestion.py            # Download + clean the raw dataset
├── importance.py           # Trending-tag filtering
├── categorization.py       # LLM-based section classification
├── newslettergenerator.py  # Markdown newsletter rendering
├── inference.py            # Ollama client (server lifecycle + prompting)
└── prompts.py              # Prompt templates
```
