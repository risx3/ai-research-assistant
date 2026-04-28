# AI Research Assistant

A multi-agent RAG (Retrieval-Augmented Generation) pipeline that produces structured research notes, citations, and summaries — powered entirely by local LLMs via [Ollama](https://ollama.com/).

## Architecture

```text
User Query
    │
    ▼
┌─────────────────┐
│  Query Planner  │  Decomposes query into sub-queries + search keywords
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Retriever    │  Searches local vector store (ChromaDB) + DuckDuckGo web
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Summarizer    │  Synthesizes retrieved chunks into structured notes per sub-query
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│     Critic      │  Evaluates completeness, gaps, and overall confidence
└────────┬────────┘
         │
         ▼
   Research Report
   ├── Executive Summary
   ├── Research Notes (with key points)
   ├── Citations (source + URL + relevance score)
   └── Critique (strengths, gaps, recommendations)
```

## Interfaces

| Interface              | Command                          | Best for                                           |
| ---------------------- | -------------------------------- | -------------------------------------------------- |
| **Web UI** (Streamlit) | `uv run research-ui`             | Interactive use, document upload, history browsing |
| **CLI**                | `uv run research research "..."` | Scripting, quick queries, CI                       |

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- [Ollama](https://ollama.com/) running locally

## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Install Ollama & pull models

```bash
# Install Ollama: https://ollama.com/download

# Start the server (runs in background)
ollama serve

# Pull the LLM (default: llama3.2)
ollama pull llama3.2

# Pull the embedding model
ollama pull nomic-embed-text
```

### 3. Install dependencies

```bash
uv sync
```

### 4. (Optional) Configure via `.env`

```bash
cp .env.example .env
# Edit .env to change models, enable/disable web search, etc.
```

## Usage

### Web UI

```bash
uv run research-ui
# Opens http://localhost:8501
```

The sidebar lets you switch Ollama models, toggle web search, upload documents to index, and browse past reports.

### CLI

```bash
# Run a research query
uv run research research "What are the key differences between RAG and fine-tuning for LLMs?"

# Skip saving the JSON output file
uv run research research "..." --no-save

# Index local documents before researching
uv run research index --dir ./data/documents

# Show active configuration
uv run research config
```

### Index local documents

Drop PDF, TXT, or MD files into `data/documents/`, then:

```bash
uv run research index
```

The retriever will search your indexed documents alongside web results on every subsequent query.

## Configuration

All settings can be overridden via environment variables or a `.env` file:

| Variable                   | Default                   | Description                        |
| -------------------------- | ------------------------- | ---------------------------------- |
| `OLLAMA_MODEL`             | `llama3.2`                | LLM used for generation            |
| `EMBEDDING_MODEL`          | `nomic-embed-text`        | Embedding model for vector search  |
| `OLLAMA_BASE_URL`          | `http://localhost:11434`  | Ollama server URL                  |
| `WEB_SEARCH_ENABLED`       | `true`                    | Enable DuckDuckGo web search       |
| `MAX_RETRIEVAL_DOCS`       | `5`                       | Max vector store results per query |
| `CHUNK_SIZE`               | `512`                     | Words per document chunk           |
| `CHUNK_OVERLAP`            | `64`                      | Overlapping words between chunks   |
| `WEB_SEARCH_MAX_RESULTS`   | `5`                       | Max web results per search         |

## Output

Each research run produces:

- **Web UI** — interactive report with tabs for Summary, Notes, Citations, Critique, and raw JSON download
- **Console output** (CLI) — Rich-formatted panels and a citations table
- **JSON file** — saved to `output/<query>_<timestamp>.json`

### Output schema

```json
{
  "query": "...",
  "query_plan": {
    "sub_queries": ["...", "..."],
    "search_keywords": ["...", "..."],
    "reasoning": "..."
  },
  "notes": [
    {
      "topic": "...",
      "content": "...",
      "key_points": ["...", "..."],
      "confidence": 0.82,
      "citations": [
        { "source": "...", "url": "...", "excerpt": "...", "relevance_score": 0.91 }
      ]
    }
  ],
  "summary": "...",
  "critique": {
    "strengths": ["..."],
    "weaknesses": ["..."],
    "missing_aspects": ["..."],
    "confidence_score": 0.75,
    "recommendation": "..."
  },
  "generated_at": "2026-04-28T23:15:00"
}
```

## Project Structure

```text
ai-research-assistant/
├── app.py                     # Streamlit web UI
├── src/research_assistant/
│   ├── agents/
│   │   ├── query_planner.py   # Decomposes query into sub-queries
│   │   ├── retriever.py       # Fetches from ChromaDB + DuckDuckGo
│   │   ├── summarizer.py      # Synthesizes notes per sub-query
│   │   └── critic.py          # Evaluates research quality
│   ├── models/
│   │   └── research_output.py # Pydantic models for all outputs
│   ├── utils/
│   │   ├── ollama_client.py   # Ollama LLM + embedding wrapper
│   │   └── vector_store.py    # ChromaDB wrapper with chunking
│   ├── config.py              # Settings via pydantic-settings + .env
│   ├── main.py                # CLI entry point
│   └── ui_launcher.py         # Launches Streamlit via uv script
├── data/documents/            # Drop PDFs / TXTs / MDs here to index
├── pyproject.toml
└── .env.example
```

## Development

```bash
# Lint
uv run ruff check src/ app.py

# Auto-fix lint issues
uv run ruff check --fix src/ app.py

# Run tests
uv run pytest
```
