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

Set the model to use in `.env` (defaults to `llama3.2:3b`, matching the model pulled above):

```
OLLAMA_MODEL=llama3.2:3b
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

> **Resource note:** GitHub-hosted `ubuntu-latest` runners have 7 GB of RAM and 2 CPU cores (no GPU). `llama3.2:3b` fits within that, but there's little headroom — larger models will likely fail or run too slowly. Each run also re-downloads Ollama and re-pulls the model from a clean VM, adding a few minutes of overhead. For anything bigger than the 3b model, or for faster/cheaper runs, use a self-hosted runner (see below) where Ollama stays warm between runs.

### Running Ollama as a systemd service (self-hosted runner)

If you're running the pipeline on your own machine or a [self-hosted GitHub Actions runner](https://docs.github.com/en/actions/hosting-your-own-runners), keep Ollama running persistently as a `systemd` service instead of starting it manually or per-job:

```bash
sudo tee /etc/systemd/system/ollama.service > /dev/null <<'EOF'
[Unit]
Description=Ollama server
After=network-online.target

[Service]
ExecStart=/usr/local/bin/ollama serve
User=ollama
Group=ollama
Restart=on-failure
Environment="OLLAMA_HOST=0.0.0.0:11434"

[Install]
WantedBy=default.target
EOF

sudo useradd -r -s /bin/false -m -d /usr/share/ollama ollama
sudo systemctl daemon-reload
sudo systemctl enable --now ollama
```

Then pull the model once (it persists across restarts):

```bash
ollama pull llama3.2:3b
```

Check status/logs:

```bash
systemctl status ollama
journalctl -u ollama -f
```

With Ollama managed by systemd, `LocalInference` (in `inference.py`) will detect the already-running server and skip starting its own — the pipeline just connects to `http://localhost:11434`. To point a self-hosted runner's workflow job at this, remove the "Install Ollama" / "Start Ollama and pull model" steps from the workflow and run the job with `runs-on: self-hosted`.

### Scheduling the pipeline itself with a systemd timer (self-hosted)

If you're running on your own machine instead of GitHub Actions, schedule `ai_newsletter.pipeline` directly with a systemd timer (a cron-equivalent, but with built-in logging via `journalctl` and dependency ordering on the `ollama` service above).

Create a service unit that runs the pipeline once:

```bash
sudo tee /etc/systemd/system/ai-newsletter.service > /dev/null <<EOF
[Unit]
Description=AI Newsletter pipeline
After=ollama.service
Requires=ollama.service

[Service]
Type=oneshot
WorkingDirectory=$(pwd)
ExecStart=$(command -v uv) run python -m ai_newsletter.pipeline
User=$(whoami)
EOF
```

Create a timer unit that fires it every Sunday:

```bash
sudo tee /etc/systemd/system/ai-newsletter.timer > /dev/null <<'EOF'
[Unit]
Description=Run AI Newsletter pipeline weekly on Sunday

[Timer]
OnCalendar=Sun *-*-* 08:00:00
Persistent=true

[Install]
WantedBy=timers.target
EOF
```

Enable and start the timer:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now ai-newsletter.timer
```

Check it's scheduled, and inspect run logs:

```bash
systemctl list-timers ai-newsletter.timer
journalctl -u ai-newsletter.service -f
```

Trigger a run manually without waiting for Sunday:

```bash
sudo systemctl start ai-newsletter.service
```

If a plain cron job is preferred instead of systemd, the equivalent crontab entry (`crontab -e`) is:

```cron
0 8 * * 0 cd /path/to/ai_newsletter && /path/to/uv run python -m ai_newsletter.pipeline >> /var/log/ai-newsletter.log 2>&1
```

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
