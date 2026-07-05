# NovelGraph

> Research hypothesis generation powered by Cognee knowledge graphs and AI agents.

NovelGraph transforms research papers into an explorable [Cognee](https://cognee.ai/) knowledge graph, automatically identifies untested Method/Dataset combinations, and generates evidence-backed hypotheses through a Cognee-powered Generator/Critic verification loop.

## Features

- **Automated Ingestion** — Upload PDFs, DOCX, PPTX, TXT, MD, or CSV files. Rich markdown extraction with Cognee preserves tables, headings, and figure captions
- **Knowledge Graph Construction** — Cognee-powered typed graph schema mapping Methods, Datasets, Tasks, Papers, and Results with semantic relationships
- **Novelty Detection** — Structural analysis ranks untested Method/Dataset pairs by shared task connections
- **Hypothesis Generation** — Multi-hop chain-of-thought retrieval via Cognee seeds a Generator/Critic loop for verification
- **Evidence Assembly** — Cognee triplet knowledge powers citation assembly from the source literature
- **Interactive Exploration** — Query your corpus via natural language or explore the Cognee graph visually

## Tech Stack

| Layer | Technology |
|-------|------------|
| Knowledge Graph | [Cognee](https://cognee.ai/) |
| Agentic Reasoning | LangGraph + Cognee integration |
| Embeddings | OpenAI text-embedding-3-small |
| LLMs | OpenAI gpt-4.1-mini |
| Web Interface | Streamlit |
| Persistence | SQLite (Cognee default) |

## Quick Start

```bash
# Clone and setup
git clone https://github.com/user/novelgraph.git
cd novelgraph
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies (includes cognee)
pip install -r requirements.txt
cp .env.example .env

# Add your OpenAI API key to .env
# OPENAI_API_KEY=sk-...
# LLM_API_KEY=sk-...  # same key, different variable for Cognee
```

### Run the Pipeline

```bash
# Drop papers into data/papers/, then:
python main.py

# Skip re-ingestion on subsequent runs:
SKIP_INGEST=true python main.py
```

### Run a Smoke Test (Recommended First)

Validate extraction quality on a small sample before ingesting your full corpus:

```bash
python smoke_test.py
```

### Interactive UI

```bash
streamlit run app.py
```

Access the web interface at `http://localhost:8501`.

### Chat with Your Papers

```bash
python chat.py
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pipeline Stages                         │
├──────────┬───────────┬───────────┬───────────┬─────────────────┤
│ Stage 1  │ Stage 2   │ Stage 3    │ Stage 4   │ Stage 5-8        │
│ Schema   │ Ingest     │ Novelty   │ Hypothesis│ Cognee +        │
│ Define   │ + Cognify  │ Detection │ Generation│ LangGraph Loop │
└──────────┴───────────┴───────────┴───────────┴─────────────────┘
```

| Stage | File | Description |
|-------|------|-------------|
| 1 | `schema.py` | Defines DataPoint graph schema (Paper, Method, Dataset, Task, Result) |
| 2 | `ingest.py` | Cognee text extraction, embeddings, and graph population |
| 3 | `novelty.py` | Ranks Method/Dataset pairs by structural novelty |
| 4 | `hypothesis.py` | Cognee chain-of-thought hypothesis seed generation |
| 5 | `temporal.py` | Checks prior art against publication year |
| 6 | `agents.py` | Cognee + LangGraph Generator/Critic verify loop |
| 7 | `evidence.py` | Cognee triplet knowledge citation assembly |
| 8 | `eval.py` | Run-level evaluation metrics |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Required. OpenAI API key |
| `LLM_API_KEY` | — | Same as `OPENAI_API_KEY` (Cognee requires its own variable) |
| `COGNEE_SQLITE_PATH` | `.cognee_system/` | Graph database location |
| `TRIPLET_EMBEDDING` | `true` | Required for evidence assembly (Stage 7) |
| `SKIP_INGEST` | `false` | Skip Stages 1-2, use existing Cognee graph |
| `RESET_GRAPH` | `false` | Wipe and rebuild Cognee graph from scratch |
| `CAPTION_FIGURES` | `false` | Vision API captioning for embedded images |
| `SKIP_COT_SEED` | `false` | Skip Cognee hypothesis seed generation |
| `LLM_MODEL` | `gpt-4.1-mini` | Model for Generator/Critic agents |

## Memory & Persistence

Cognee writes its knowledge graph to `.cognee_system/` on disk, persisting across runs. Three layers of caching minimize redundant API calls:

1. **Content-hash deduplication** — Unchanged files skip re-extraction at Cognee ingest
2. **Pipeline-status checks** — Cognee skips items already processed via `cognify()`
3. **Run history** — Verified pairs logged to `run_history.jsonl`, results reused on re-run

> **Note:** For Streamlit Cloud deployments, configure `COGNEE_SQLITE_PATH` to a persistent location or use a remote database. See [Cognee persistence docs](https://docs.cognee.ai/).

## File Structure

```
.
├── app.py                  # Streamlit web interface
├── main.py                 # CLI pipeline entry point
├── chat.py                 # Interactive Q&A REPL
├── schema.py               # Graph schema definition
├── ingest.py               # Cognee document ingestion
├── novelty.py              # Novel pair detection
├── hypothesis.py           # Cognee hypothesis generation
├── temporal.py             # Temporal/prior-art checks
├── agents.py               # Cognee + LangGraph Generator/Critic
├── evidence.py             # Cognee evidence assembly
├── eval.py                 # Evaluation metrics
├── run_history.py          # Persistent verdict log
├── graph_store.py          # Direct SQLite graph queries (Cognee db)
├── pdf_preprocess.py       # PDF-to-markdown extraction
├── search_utils.py         # Cognee search result parsing
├── smoke_test.py           # Cost-safety protocol
├── requirements.txt
├── .env.example
└── data/papers/            # Drop research papers here
```

## Requirements

- Python 3.10+
- OpenAI API key (gpt-4.1-mini, text-embedding-3-small)
- [Cognee](https://cognee.ai/) (included via requirements.txt)

## License

MIT