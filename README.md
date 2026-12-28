# LLM-Assisted Evidence Extraction for 4–20mer Peptide Self-Assembly Literature

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-009688?logo=materialformkdocs&logoColor=white)](https://can-ersoyy.github.io/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research/)

**Documentation:** https://can-ersoyy.github.io/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research/

`peptide_extractor` is an end-to-end scientific literature curation pipeline that discovers publications on short-peptide self-assembly, screens abstracts for experimental relevance, fetches and parses full-text JATS XML and PDFs into a unified citation-grounded node tree, extracts structured `PeptideEntry` records via LLMs, and evaluates both reference-free grounding and golden-dataset accuracy.

---

## Documentation Index

### Results
- **[Results notebooks](notebooks/)**: `results.ipynb` (pm_test20: every method raw and audit-adjusted, vs PeptideMiner) and `dev10.ipynb` (development baseline, raw).

### System & Technical Guides
- **[System Design & Pipeline Architecture](docs/project_notes/architecture.md)**:
  - [End-to-End Pipeline Flow](docs/project_notes/architecture.md#1-end-to-end-pipeline-flow)
  - [Pipeline Lifecycle & Data Models](docs/project_notes/architecture.md#2-pipeline-lifecycle--data-models)
  - [CLI & YAML Configuration](docs/project_notes/architecture.md#3-cli--yaml-configuration)
  - [Module Map](docs/project_notes/architecture.md#4-module-map-srcpeptide_extractor)
- **[Document Parsing & Multimodal Construction](docs/project_notes/parsing.md)**:
  - [Supported Input Formats & Conversion Flow](docs/project_notes/parsing.md#1-supported-input-formats--conversion-flow)
  - [Unified Node Object Tree (`sec`/`p`/`s`/`table`/`fig`)](docs/project_notes/parsing.md#2-the-unified-node-object-tree)
  - [PDF Table & Figure Cropping](docs/project_notes/parsing.md#3-pdf-table--figure-cropping-table_rendererpy)
  - [Serialization Formats for LLMs (`to_llm_string` & `to_llm_blocks`)](docs/project_notes/parsing.md#4-serialization-formats-for-llms)
- **[LLM Workflows, Prompts & Extraction Modes](docs/project_notes/llm_methods.md)**:
  - [Provider & Structured Output Layer](docs/project_notes/llm_methods.md#1-provider--structured-output-layer-llmpy)
  - [Stage 1: Abstract Relevance Screening](docs/project_notes/llm_methods.md#2-stage-1-abstract-relevance-screening-relevancepy)
  - [Stage 2: Peptide Extraction (Multi-Agent, Direct PDF, Factored Two-Pass, Multimodal, Text-Only)](docs/project_notes/llm_methods.md#3-stage-2-peptide-extraction-extractionpy-agentic--pipelinepy)
  - [Stage 3: Evaluation, Golden & PeptideMiner Benchmarking](docs/project_notes/llm_methods.md#4-stage-3-evaluation--benchmarking)
- **[Multi-Agent Peptide Extraction](docs/project_notes/agentic_extraction.md)**:
  - [Orchestration Flow & Six Agent Roles (Scout, Prose, Table, Figure, Reviewer, Refiner)](docs/project_notes/agentic_extraction.md#2-orchestration-flow)
  - [Deterministic Chemistry Sandbox](docs/project_notes/agentic_extraction.md#4-deterministic-chemistry-sandbox-chemistry_sandboxpy)
  - [Opt-In Protocol Modes (`standard`, `hybrid_protocol`, `peptideminer_protocol`)](docs/project_notes/agentic_extraction.md#5-opt-in-extraction-protocol-modes)
- **[Benchmarking, Evaluation Metrics & Diagrams](docs/project_notes/benchmarks.md)**:
  - [Benchmark & Evaluation Taxonomy](docs/project_notes/benchmarks.md#1-benchmark--evaluation-taxonomy)
  - [Strict 1-to-1 Golden Dataset Benchmark](docs/project_notes/benchmarks.md#3-benchmark-type-1-strict-1-to-1-golden-dataset-benchmark)
  - [PeptideMiner Paper Evaluation Protocol (Fig. 4c & 4d)](docs/project_notes/benchmarks.md#4-benchmark-type-2-peptideminer-paper-evaluation-protocol)
  - [Per-Paper Diagnostics (Micro / Macro / Median) & Audit-Adjusted Benchmarking](docs/project_notes/benchmarks.md#5-benchmark-type-3-per-paper-diagnostics--aggregation-modes)
  - [Reference-Free Completeness & Groundness Evaluation](docs/project_notes/benchmarks.md#7-benchmark-type-5-reference-free-extraction-evaluation)
  - [Benchmark Diagrams & How to Read Them](docs/project_notes/benchmarks.md#8-benchmark-diagrams--how-to-read-them)
- **[Evidence-Grounded Golden Disagreement Auditor](docs/project_notes/golden_auditor.md)**:
  - [Disagreement Collection (`FIELD_MISMATCH`, `LLM_ONLY_ENTRY`, `MANUAL_ONLY_ENTRY`)](docs/project_notes/golden_auditor.md#2-stage-1-disagreement-collection-collect_disagreements)
  - [Source Document Parsing & AST Evidence Resolution](docs/project_notes/golden_auditor.md#3-stage-2-source-document-parsing--evidence-resolution)
  - [Independent LLM/VLM Adjudication & Reporting](docs/project_notes/golden_auditor.md#4-stage-3-independent-llmvlm-adjudication-adjudicate_candidate)
- **[Literature Providers, Storage & Visualization](docs/project_notes/providers_and_data.md)**:
  - [Literature Providers & Full-Text Fetching](docs/project_notes/providers_and_data.md#1-literature-providers-providerspy)
  - [Azure Blob Storage & Caching](docs/project_notes/providers_and_data.md#2-azure-blob-storage--local-caching-azure_storagepy)
  - [Visualization Framework](docs/project_notes/providers_and_data.md#3-visualization-framework-visualizationpy)

### Further Setup Details (`docs/project_notes/`)
- **[Document Parsing Guide (`parsing.md`)](docs/project_notes/parsing.md)**: Unified node tree, **MinerU** (preferred PDF backend), JATS XML, and legacy GROBID parsing.
- **[GROBID Setup & PDF Preprocessing Guide](docs/project_notes/grobid_setup.md)**: Legacy Docker/standalone setup for converting scholarly PDFs into TEI XML (only needed for older comparisons).
- **[Alembic Database Migration Guide](docs/project_notes/alembic_tutorial.md)**: Creating and applying SQLModel schema migrations.

## Setup

### Requirements

| Tool | Why | Notes |
| :--- | :--- | :--- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Python environment + dependencies | installs Python 3.10 (pinned in `.python-version`) by itself |
| MinerU 4.x *(preferred for PDFs)* | PDF → `docvortex.middle` JSON parser (`pdf_backend: mineru`) | cached in `data/cache/mineru/` (optional `MINERU_BIN` or `MINERU_URL` for uncached PDFs) |
| [Docker](https://docs.docker.com/get-docker/) (or Podman) *(legacy)* | GROBID, legacy PDF → TEI XML parser (only for older comparisons) | ~4 GB RAM for the container |
| access to the private `idp-data` repository *(optional)* | `data/` submodule: golden dataset, shared database, experiment outputs | only for golden benchmarks / experiments; without it `data/` starts empty and fills itself |
| [Ollama](https://ollama.com) *(optional)* | local models for the `hybrid_ollama` / `local_ollama` presets | `gemma4:26b` needs ~18 GB VRAM |

All Python dependencies (LangChain, Google GenAI / Ollama / OpenRouter / OpenAI clients, SQLModel, Alembic, PyMuPDF, spaCy +
`en_core_sci_sm`, …) are declared in `pyproject.toml` and locked in `uv.lock`; `uv sync` installs them, together with the
dev tools (pytest, ruff, matplotlib).

### Steps

```bash
# 1. Code + data submodule
git clone git@github.com:can-ersoyy/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research.git
cd LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research
git submodule update --init      # only with access to the private idp-data repo

# 2. Python environment (creates .venv/)
uv sync

# 3. API keys
cp .env.example .env            # then fill in the keys you need (table below)

# 4. PDF parsing
#    Preferred: MinerU (`pdf_backend: mineru`), middle JSON cached in data/cache/mineru/
#    For uncached PDFs, set MINERU_BIN (path to MinerU CLI) or MINERU_URL (HTTP endpoint) in .env.
#
#    Legacy GROBID on localhost:8070 (only needed for older presets/comparisons without MinerU):
# docker compose up -d grobid        # Podman: podman-compose up -d grobid
# curl -s localhost:8070/api/isalive # -> true (the first start takes ~1 min)

# 5. Database (data/peptide-extractor.db): a new empty one: create the tables, mark them up to date for Alembic
#    (maintainers: uv run python data/sync_db.py pull fetches the shared one instead)
uv run python -c "from peptide_extractor.db.database import init_db; init_db()"
uv run alembic stamp head
# Later schema changes (git pull): uv run alembic upgrade head

# 6. Check the install
uv run pytest
uv run python -m peptide_extractor.cli experiment run experiments/presets/quickstart.yaml   # 2 papers, a few cents (needs the golden data)
```

| `.env` key | Needed for |
| :--- | :--- |
| `GOOGLE_API_KEY` | Gemini models: relevance screening, extraction, auditing (all presets) |
| `NCBI_API_KEY`, `SCOPUS_API_KEY`, `OPEN_ALEX_API_KEY` | `search`, `find_abstracts`, `fetch_fulltext` pipeline steps |
| `OPENROUTER_API_KEY` | only when a config uses `provider: openrouter` |
| `OPENAI_API_KEY` | only when a config uses `provider: openai` (e.g. `experiments/presets/openai.yaml`) |
| `MINERU_BIN`, `MINERU_URL`, `MINERU_CACHE_DIR` *(optional)* | **MinerU** PDF parsing (`pdf_backend: mineru`): CLI binary, HTTP service URL, or custom cache dir (default `data/cache/mineru/`) |
| `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_*` *(optional)* | storing full texts in Azure Blob Storage, and `data/sync_db.py`. Without them full texts are stored locally in `data/cache/xml/` and `data/cache/pdf/` |
| `DATABASE_URL` *(optional)* | another database than `data/peptide-extractor.db` |

**Local models (optional):** install Ollama, run `ollama pull gemma4:26b`, and point the `*_base_url` fields of
`experiments/presets/hybrid_ollama.yaml` / `local_ollama.yaml` at your server (a default install listens on
`http://localhost:11434`). Check it with `curl -s localhost:11434/api/tags`.

All commands below run from the project root.

---

## Quick Start (CLI)

### 1. Extract Data from Your Own Papers

[`default_config.yaml`](default_config.yaml) is a commented, ready-to-run example of the whole pipeline. On a new database it
finds 7 open-access papers on KLVFF, screens their abstracts, fetches the full texts, extracts peptide records with the
agentic pipeline, and checks them, for a few cents:

```bash
uv run python -m peptide_extractor.cli run_pipeline --config default_config.yaml
```

| Step | What it does | Output |
| :--- | :--- | :--- |
| `search` | NCBI query (`queries`, `max_results` per query) | `paper_metadata` rows |
| `deduplicate`, `find_abstracts`, `clean_empty` | drop duplicate DOIs, fill missing abstracts (OpenAlex), drop papers without abstract | |
| `relevance` | LLM screening of title + abstract | paper status `usable` / `discard` |
| `fetch_fulltext` | full text of usable papers (PMC XML, or open-access PDF) | files in `data/cache/xml/`, `data/cache/pdf/` |
| `extraction` | LLM extraction, each field grounded in a sentence / table / figure id | `peptide_entry` rows (one run per call) |
| `evaluation` | completeness + groundedness check by an LLM judge | `extraction_evaluation` rows |
| `visualization` | plots | `data/diagrams/<run_id>/` |

To use it for your own topic, change `search.queries` (NCBI syntax, e.g. `diphenylalanine[Title] AND hydrogel`) and
`max_results`, and raise or remove `extraction.kwargs.limit`. Results are in the SQLite database
`data/peptide-extractor.db`; logs in `data/logs/<step>/`. The command exits with code 1 if a step had failures.

> [!NOTE]
> **Tables and figures as images need PDFs.** PMC XML (the default `fetch_fulltext.content_format: xml`) gives the
> extraction the text and the table contents, but no figure images. With `content_format: pdf` the open-access PDF is
> downloaded and parsed — **prefer MinerU** (`pdf_backend: mineru`, cached in `data/cache/mineru/`, using `MINERU_BIN`
> or `MINERU_URL` for uncached PDFs). Legacy GROBID (`docker compose up -d grobid`) is only needed for older
> comparisons; XML papers don't need either PDF parser.

### 2. Run a Ready-Made Extraction Experiment

Commented presets in [`experiments/presets/`](experiments/presets/) run extraction on benchmark papers and score it against the golden dataset (Gemini only, Gemini + local Ollama, or fully local). See [`experiments/README.md`](experiments/README.md).

The golden dataset is derived from third-party databases and is not public (private `idp-data` submodule). Without it, `experiment run` stops before any LLM call and lists what is missing; extraction on your own papers (`run_pipeline`) does not need it.

```bash
uv run python -m peptide_extractor.cli experiment run experiments/presets/quickstart.yaml   # 2 papers, install check
uv run python -m peptide_extractor.cli experiment run experiments/presets/gemini.yaml       # reference setup, 10 papers
uv run python -m peptide_extractor.cli experiment list
```

### 3. Generate Visualizations

```bash
uv run python -m peptide_extractor.cli visualize \
  --model peptide_entry \
  --operation peptide_column_completion \
  --format png
```

### 4. Run Tests

```bash
uv run pytest                                # whole suite (CI runs this on every push)
uv run pytest --cov=peptide_extractor        # with coverage
```
