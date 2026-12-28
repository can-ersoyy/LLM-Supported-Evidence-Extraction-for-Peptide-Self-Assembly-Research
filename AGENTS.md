# AI Agent & LLM Onboarding Guide (`AGENTS.md`)

This document is the authoritative developer and agent onboarding guide. Any AI agent, coding assistant, or developer working in this repository **must** read and follow these guidelines.

> [!NOTE]
> **Living Document Disclaimer**: This guide is continuously updated as research, empirical benchmarks, and system requirements evolve. Architectural decisions (LLM model selection, gateway providers, parsing strategies) are iterative. The detailed, topic-specific references live in `docs/project_notes/` (see §8); when this file and those notes disagree, check the code and recent git commits, then fix whichever is stale.

---

## 1. Project Mission & Scientific Background

### 1.1 What is this project about?

- **Full Title**: *LLM-Assisted Evidence Extraction for 4–20mer Peptide Self-Assembly Literature*

### 1.2 The Core Problem

Experimental records on peptide self-assembly are scattered across tens of thousands of scientific publications spanning several decades. Crucial experimental variables, such as:

- Primary amino acid sequences and terminal caps ($N$-terminal / $C$-terminal modifications)
- Environmental conditions ($\text{pH}$, temperature, peptide concentration, incubation period)
- Solutions, solvents, volume ratios, and conjugates / mixtures
- Observed nanostructure morphology outcomes
- Analytical detection methods ($\text{TEM}$, $\text{Cryo-EM}$, $\text{AFM}$, $\text{ThT}$, $\text{CD}$, $\text{NMR}$)
- Preparation and dissolution protocols

are embedded within unstructured prose, tables, figures, captions, and supplementary materials. Existing databases (SAPDB, PeptideMiner, CPAD 2.0, Cross-Beta DB, …) are fragmented, cover different scopes, use disparate schemas, and lack scalable automated literature curation.

### 1.3 The Ultimate Goals

1. **Automated Literature Retrieval**: Query scientific APIs (NCBI PubMed/PMC, Scopus, Europe PMC, OpenAlex) for primary literature on 4–20mer peptide self-assembly.
2. **Abstract-Level Relevance Screening**: LLM-screen titles/abstracts before downloading full texts, saving bandwidth, storage, and tokens.
3. **Structured Document Parsing**: Parse JATS XML (PMC) and PDFs (**prefer MinerU**, `pdf_backend: mineru`, cached in `data/cache/mineru/`; legacy GROBID → TEI XML is only for older comparisons) into one unified, addressable node tree.
4. **LLM-Based Structured Extraction**: Extract normalized `PeptideEntry` records with schema-constrained outputs (single-pass, factored, direct-PDF, or multi-agent), each grounded in node-ID evidence spans.
5. **Evaluation & Benchmarking**: Score extractions reference-free (completeness, groundedness) and against the golden dataset (precision/recall/F1, PeptideMiner protocol, audit-adjusted).
6. **Unified Curation Database**: Maintain an auditable SQLite database (SQLModel + Alembic) of papers, screening verdicts, contents, extracted entries, evaluations, audits, and experiment runs.

---

## 2. System Architecture & Extraction Pipeline

Orchestration lives in `src/peptide_extractor/pipeline.py`, exposed through the Click CLI in `src/peptide_extractor/cli.py`. Full detail: [`docs/project_notes/architecture.md`](docs/project_notes/architecture.md).

```mermaid
flowchart TD
    subgraph S1["1. Discovery & Metadata Cleaning"]
        Q["Search Queries"] -->|"NCBIProvider / ScopusProvider"| RPR[("RawProviderRecord")]
        RPR --> PM[("PaperMetadata<br/>(status: not_processed)")]
        PM -->|"deduplicate_by_doi"| PM
        PM -->|"find_abstracts_by_doi (OpenAlex)"| PM
        PM -->|"remove_empty_abstract_title_papers"| PM
    end

    subgraph S2["2. Abstract Relevance Screening"]
        PM -->|"run_bulk_relevance_screening"| REL["LLMController<br/>(RelevanceResult / BulkRelevanceResults)"]
        REL --> PR[("PaperRelevance")]
        REL -->|"not relevant"| DISC["PaperStatus.DISCARD"]
        REL -->|"relevant"| USABLE["PaperStatus.USABLE"]
    end

    subgraph S3["3. Full-Text Retrieval & Storage"]
        USABLE -->|"fetch_paper_fulltexts<br/>(PMC XML / OpenAlex PDF)"| AZ["local cache data/cache/ (+ Azure Blob Storage if configured)"]
        MAN["Manual PDFs (ingest_manual_pdfs)"] --> AZ
        AZ --> PC[("PaperContent (format: xml | pdf)")]
    end

    subgraph S4["4. Parsing & Extraction"]
        PC -->|"parse_document (JATS / MinerU / legacy GROBID TEI)"| TREE["Unified Node Tree<br/>(sec / p / s / table / fig)"]
        TREE -->|"to_llm_string / to_llm_blocks"| EXT["run_peptide_extraction<br/>(extraction.py / agentic/)"]
        PC -->|"direct_pdf"| EXT
        EXT --> PE[("PeptideEntry (extraction_mode: llm)")]
    end

    subgraph S5["5. Evaluation & Benchmarking"]
        PE -->|"evaluate_extraction"| EE[("ExtractionEvaluation")]
        PE -->|"audit_run_against_golden"| GDA[("GoldenDisagreementAudit")]
        PE & GDA -->|"golden_benchmark.py"| GB["Golden / PeptideMiner reports<br/>(raw & audit-adjusted)"]
        RUN[("ExtractionRun")] -.->|"experiment harness"| PE
    end
```

### 2.1 Paper Lifecycle (`PaperStatus`, `DatasetSubset`)

Defined in `src/peptide_extractor/db/paper_metadata.py`:

- `PaperStatus`: `not_processed` (after search ingestion) → `usable` (relevant, or golden-dataset paper) | `discard` (review, computational-only, intact full-length protein, …).
- `DatasetSubset`: `golden_benchmark` (papers from the curated reference databases) | `scraped` (found by search queries).

### 2.2 Extraction Methods

`PeptideEntry.extraction_method` (`ExtractionMethod`): `text`, `multimodal_blocks`, `factored`, `direct_pdf`, `agentic`. The **agentic** pipeline is the current focus: `ExtractionOrchestrator` in `agentic/orchestrator.py` runs `EntityScoutAgent` → `ProseExtractorAgent` / `TableExtractorAgent` / `FigureExtractorAgent` → deterministic `chemistry_sandbox.py` validation/normalization → optional `ReviewerAgent` / `RefinerAgent`. Every knob is a field of `AgenticExtractionConfig` (`agentic/schemas.py`), including per-role provider/model overrides, Ollama sampling/loop-guard settings, table splitting, and figure derendering. See [`docs/project_notes/agentic_extraction.md`](docs/project_notes/agentic_extraction.md).

### 2.3 LLM Providers

`llm.py` (`LLMController`, `get_chat_model`) wraps LangChain chat models for **Google GenAI** (`google` / `google_genai`), **Ollama** (`ollama`, local/remote via `base_url`), **OpenRouter**, and **OpenAI** (`openai`, `OPENAI_API_KEY`; strict `json_schema` structured output, no `temperature` sent to reasoning models). Ollama calls are streamed through `loop_guard.py`, which aborts degenerate repetition loops and retries/falls back. Small local models need non-zero sampling temperature (greedy decoding makes them loop). See [`docs/project_notes/llm_methods.md`](docs/project_notes/llm_methods.md).

---

## 3. Repository Structure & Key Components

```
project/
├── AGENTS.md                      # <-- YOU ARE HERE
├── README.md                      # Project summary + documentation index + quick start
├── pyproject.toml / uv.lock       # uv package config, dependencies, pytest settings
├── .env.example                   # Required API keys / Azure settings (copy to .env)
├── default_config.yaml            # Example YAML config for `run_pipeline`
├── docker-compose.yml             # GROBID 0.8.1 service on localhost:8070
├── alembic.ini, alembic/          # Migrations (env.py, versions/)
├── .github/workflows/tests.yml    # CI: `uv sync --locked && uv run pytest` on every push
├── src/peptide_extractor/         # *** CORE PRODUCTION LIBRARY ***
│   ├── cli.py                     # Click CLI: run_pipeline, visualize, experiment <...>
│   ├── pipeline.py                # Step orchestrators (search, relevance, fetch, extraction, evaluation, ...)
│   ├── providers.py               # NCBIProvider, ScopusProvider, EuropePMCProvider, OpenAlexProvider, SemanticScholarProvider
│   ├── parsers.py                 # JATS/TEI/PDF → Node tree (Root/Section/Paragraph/Sentence/Table/Image), GrobidClient
│   ├── mineru_parser.py           # Preferred PDF backend: MinerU 4.x (`docvortex.middle`) JSON → Node tree (`data/cache/mineru/`)
│   ├── table_renderer.py          # PyMuPDF cropping of PDF tables/figures from MinerU/GROBID coords
│   ├── llm.py                     # LLMController, get_chat_model (Google / Ollama / OpenRouter / OpenAI)
│   ├── loop_guard.py              # Repetition-loop detection for streamed Ollama output
│   ├── relevance.py               # Abstract screening (screen_papers, bulk_screen_papers)
│   ├── extraction.py              # Single-pass / factored / direct-PDF / agentic-routed extraction
│   ├── agentic/                   # orchestrator.py, agents.py, schemas.py, chemistry_sandbox.py
│   ├── evaluation.py              # Reference-free completeness & groundedness
│   ├── golden_benchmark.py        # Golden P/R/F1, PeptideMiner protocol, audit-adjusted scoring, DEV/PM PMID sets
│   ├── golden_auditor.py          # Evidence-grounded LLM/VLM adjudication of golden disagreements
│   ├── golden_dataset_utils.py    # Golden dataset ingestion helpers (data/golden_dataset_final.csv)
│   ├── experiments/               # Experiment harness: spec, runner, runtime (LLM cache), scoring, compare, corpora, cli
│   ├── visualization.py           # Matplotlib/Seaborn plots over all tables
│   ├── azure_storage.py           # Blob upload/download with local caching
│   ├── schemas.py                 # Relevance schemas (RelevanceResult, BulkRelevanceResults)
│   ├── env.py, logging_utils.py, utils.py
│   └── db/                        # SQLModel tables (see §4.2) + database.py (engine/sessions)
├── tests/                         # pytest suite (one test_*.py per module)
├── experiments/                   # Experiment specs: presets/ (ready to run), history/, benchmark_pm20/ (reported runs), scripts/, prices.yaml
├── notebooks/                     # results.ipynb (pm_test20, raw + audit-adjusted) + dev10.ipynb (dev baseline, raw)
├── data/                          # Git submodule (idp-data)
│   ├── peptide-extractor.db       # Primary SQLite DB (Alembic-managed)
│   ├── sync_db.py                 # Pull/push the DB to Azure Blob Storage
│   ├── golden_dataset_final.csv   # Golden dataset (ground truth)
│   ├── literature/                # Raw source databases (cpad-2.0, cross-beta, amylobase, ...)
│   ├── cache/                     # llm_cache.sqlite, cached pdf/ and xml/
│   ├── experiments/               # Experiment harness outputs
│   └── logs/
└── docs/
    ├── project_notes/             # *** Technical reference docs (see §8) ***
    ├── personal_notes/            # plan.md, journal.md, paper-retrieval / golden-dataset / extraction notes
    ├── seminar_notes/             # Weekly seminar notes
    └── presentations/, system_design/, diagram_scripts/
```

---

## 4. Data Dictionaries & Standards

### 4.1 `PeptideEntry` fields (`db/peptide_entry.py`) & golden dataset

The golden dataset (`data/golden_dataset_final.csv`) has 19 columns: `sequence, length, type, n_terminal, c_terminal, temperature, ph, peptide_concentration, solution, solvent, volume_ratio, incubation_period, peptide/conjugate/mixture, conjugate_partner, linear/cyclic, detection_method, preparation_protocol, pmid, database`. They map onto `PeptideEntry` as follows (`/` in CSV names becomes `_`):

| Field | Type | Notes / allowed values |
| :--- | :--- | :--- |
| `sequence` | str | Uppercase single-letter amino acid code (`KLVFF`, `VQIVYK`) |
| `length` | int | Residues; target 4–20 (benchmark data also has di-/tri-peptides and longer) |
| `type` | str? | `PeptideAssemblyType`: `hydrogel`, `fiber`, `tube`, `nanosphere`, `ribbon`, `vesicle`, `particle`, `organogel`, `amyloid`, `none` |
| `n_terminal` / `c_terminal` | str? | Caps/modifications (`Fmoc`, `Acetylation`, `Amidation`, `Free`, …) |
| `temperature` | float? | °C |
| `ph` | float? | |
| `peptide_concentration` | float? | Normalized numeric concentration |
| `incubation_period` | float? | |
| `solution` / `solvent` / `volume_ratio` | str? | Solution/buffer, solvent, mixing ratio |
| `peptide_conjugate_mixture` | str? | `PeptideConjugateMixture`: `peptide`, `conjugate`, `mixture` |
| `conjugate_partner` | str? | |
| `linear_cyclic` | str? | `PeptideLinearity`: `linear`, `cyclic` |
| `chirality` | str? | Stereochemistry (`l`, `d`, `heterochiral`, …); not in the golden CSV |
| `detection_method`, `preparation_protocol` | str? | |
| `pmid`, `database` | str | Source paper; provenance database for golden rows |
| `evidence_span` | JSON text | Per-field node-ID locations (`EvidenceSpan`), e.g. `{"sequence": "sec-1/p-2/s-3", ...}` |
| `paper_id` | FK | → `paper_metadata.id` |
| `extraction_mode` | enum | `manual` (golden, `run_identifier=0`) or `llm` |
| `extraction_method`, `model`, `run_identifier` | | Extraction provenance; `run_identifier` links to `extraction_run` |

> [!NOTE]
> Missing or unmentioned experimental variables are left `None`, never filled with placeholders such as `'NP'`.

### 4.2 Database tables (`src/peptide_extractor/db/`)

`raw_provider_record`, `paper_metadata`, `paper_relevance`, `paper_content` (pointer `blob_url` / `pdf_url`: Azure URL or local blob name, not raw content), `peptide_entry`, `extraction_evaluation`, `golden_disagreement_audit`, `extraction_run` (experiment registry: spec, corpus, git SHA, tokens, cost, metrics).

### 4.3 Benchmark corpora (`experiments/corpora.py`)

`dev10` (development set, 530 golden rows: the only set used to improve the pipeline), `pm_test23` (PeptideMiner test set, 23 papers; runs go here), `pm_test20` (`pm_test23` without the 3 papers shared with `dev10`: **the set we report**), and the 2-paper `smoke2`, `visual2`, `prose2`. An inline comma-separated PMID list also works.

---

## 5. Development Workflow & Commands

### 5.1 Environment

Setup (uv, `.env` keys, GROBID, database, optional Ollama) is in the [README](README.md#setup). Run everything from the project root with `uv run`:

```bash
uv run pytest
uv run pytest --cov=peptide_extractor
```

> [!NOTE]
> **Maintainer's machine**: the environment lives in a Distrobox container named `idp-dev`. If `uv` or the `.venv` is
> missing in your shell, check whether you are already inside it (`cat /run/.containerenv` shows `name="idp-dev"`);
> if not, prefix commands with `distrobox enter idp-dev --`. Other machines don't need Distrobox.
> **PDF parsing**: Always use **MinerU** (`pdf_backend: mineru`, cached in `data/cache/mineru/`) for new runs and experiments. Legacy GROBID is only needed when reproducing older baselines (`distrobox-host-exec podman-compose up -d grobid` from inside `idp-dev`).

### 5.2 Running the pipeline

```bash
uv run python -m peptide_extractor.cli run_pipeline --config default_config.yaml
uv run python -m peptide_extractor.cli visualize --model peptide_entry --operation peptide_column_completion --format png
```

Steps: `search`, `deduplicate`, `find_abstracts`, `clean_empty`, `relevance`, `fetch_fulltext`, `extraction`, `evaluation`, `visualization` (config fields in [`architecture.md` §3](docs/project_notes/architecture.md#3-cli--yaml-configuration)).

### 5.3 Extraction Experiments

Evaluate extraction changes with the experiment harness, not ad-hoc scripts: start from a preset in `experiments/presets/` (see `experiments/README.md`), or copy `experiments/_template.yaml` (`base: gemini`, the current reference) and change one thing, then:

```bash
uv run python -m peptide_extractor.cli experiment run experiments/<spec>.yaml [--corpus smoke2|dev10|pm_test23] [--repeats N]
uv run python -m peptide_extractor.cli experiment list|diff|plot|rescore|audit|register-legacy
```

LLM responses are cached (`data/cache/llm_cache.sqlite`), runs are registered in the `extraction_run` table, and outputs go to `data/experiments/`. Commit code before a run you want to keep (`git_dirty` flags runs made with uncommitted `src/` changes). Record kept results in the experiment log in [`experiment_harness.md` §10](docs/project_notes/experiment_harness.md#10-experiment-log).

### 5.4 Database Migrations (Alembic + SQLModel)

**Never** modify tables in `data/peptide-extractor.db` directly. All schema changes go through Alembic ([`alembic_tutorial.md`](docs/project_notes/alembic_tutorial.md)):

```bash
uv run alembic revision --autogenerate -m "describe changes here"   # after editing a model in db/
# inspect the generated script in alembic/versions/
uv run alembic upgrade head
uv run alembic current
```

The maintainer's DB is shared through Azure Blob Storage (`uv run python data/sync_db.py pull|push`); without Azure, a new DB is created on first use.

### 5.5 Benchmarking against the golden dataset

Use `golden_benchmark.py` (strict 1-to-1 P/R/F1, `diagnose_run_per_pmid`, PeptideMiner protocol, `benchmark_run_with_audit`) and `golden_auditor.py` (`audit_run_against_golden`), normally via `experiment run` / `rescore` / `audit`. See [`benchmarks.md`](docs/project_notes/benchmarks.md) and [`golden_auditor.md`](docs/project_notes/golden_auditor.md).

---

## 6. Current Status & Open Work

Implemented: NCBI/Scopus/Europe PMC/OpenAlex providers, abstract screening, full-text fetching with local or Azure storage (Azure optional), JATS/TEI/PDF parsing, the `PeptideEntry` schema, all extraction methods including the multi-agent pipeline, reference-free evaluation, golden/PeptideMiner benchmarking, the disagreement auditor, and the experiment harness.

Active work (see `docs/project_notes/experiment_harness.md` §10–11, `docs/personal_notes/plan.md`, and the latest `docs/seminar_notes/`):

- Improving agentic extraction quality on `dev10` (current Gemini reference: preset `gemini` = `table_split`); paper results on `pm_test20`: runs pinned in `experiments/benchmark_pm20/methods.yaml`, shown in `notebooks/results.ipynb`, dev10 raw vs audit-adjusted in `notebooks/dev10.ipynb`.
- Running the agentic pipeline on **local models** via Ollama (e.g. `gemma4:26b`; presets `hybrid_ollama` / `local_ollama`, history in `experiments/history/ollama/`, `experiments/scripts/`): sampling settings, loop guard, mixed local/Gemini role assignments.
- Recovering missed `none` (non-assembling) rows, especially from figures and large screening tables.

---

## 7. Mandatory Rules for AI Agents

> [!IMPORTANT]
> 1. **Do Not Break Tests**: Run `uv run pytest` before and after modifying code. All tests must pass (CI runs them on every push).
> 2. **Production Code in `src/peptide_extractor/`**: Parsers, providers, schemas, and models belong in `src/peptide_extractor/` with dedicated unit tests in `tests/`. Do not add ad-hoc scratch directories to the repository root.
> 3. **Always Use Alembic for Database Changes**: Any change to tables or fields in `src/peptide_extractor/db/` requires an Alembic revision and `alembic upgrade head`.
> 4. **Evaluate Extraction Changes with the Experiment Harness**: one spec per change, smoke-check on `smoke2`, compare with `experiment diff`; don't trust differences marked `~noise`.
> 5. **Improve Only on `dev10`**: develop, diagnose and validate pipeline changes on `dev10` (and its subsets) only. `pm_test23` runs are for reporting (on `pm_test20`); no per-paper error analysis or fixes motivated by test papers. A crash on a test paper gets a robustness fix only.
> 6. **Respect External API Rate Limits**:
>    - NCBI Entrez: always supply `api_key`, batch 100–150 IDs per request, sleep `0.1–0.2 s` between calls.
>    - Europe PMC: cursor pagination with delays.
>    - LLM APIs: honour `delay_seconds` / `max_parallel_visual_calls`; reuse the LLM cache instead of re-paying calls.
> 7. **Preserve Biochemical Conventions**:
>    - Sequences are strictly uppercase single-letter codes (`A-Z`).
>    - Target oligopeptides are 4–20 residues (benchmark data may include di-/tri-peptides).
>    - Keep $N$-/$C$-terminal modifications separate from the sequence itself.
> 8. **Ground LLM Extractions in Evidence**: every extracted `PeptideEntry` must carry an `evidence_span` pointing to node IDs (section / paragraph / sentence / table / figure) in the parsed paper, for full auditability.
> 9. **Use MinerU for PDF Parsing**: set `pdf_backend: mineru` in all new experiment specs and runs (middle JSON cached in `data/cache/mineru/`). Do not default new work to legacy GROBID.

---

## 8. Further Documentation (`docs/project_notes/`)

| Doc | Topic |
| :--- | :--- |
| [`architecture.md`](docs/project_notes/architecture.md) | Pipeline flow, tables, CLI & YAML config, module map |
| [`parsing.md`](docs/project_notes/parsing.md) | Node tree, GROBID/JATS parsing, table/figure cropping, LLM serialization |
| [`llm_methods.md`](docs/project_notes/llm_methods.md) | Providers, relevance screening, extraction modes, prompts |
| [`agentic_extraction.md`](docs/project_notes/agentic_extraction.md) | Multi-agent orchestrator, chemistry sandbox, protocol modes |
| [`experiment_harness.md`](docs/project_notes/experiment_harness.md) | Specs, cache, run registry, diffs, experiment log |
| [`benchmarks.md`](docs/project_notes/benchmarks.md) | Benchmark types, metrics, diagrams |
| [`golden_auditor.md`](docs/project_notes/golden_auditor.md) | Disagreement auditor |
| [`providers_and_data.md`](docs/project_notes/providers_and_data.md) | Literature providers, Azure storage, visualization |
| [`grobid_setup.md`](docs/project_notes/grobid_setup.md), [`alembic_tutorial.md`](docs/project_notes/alembic_tutorial.md) | Setup guides |
