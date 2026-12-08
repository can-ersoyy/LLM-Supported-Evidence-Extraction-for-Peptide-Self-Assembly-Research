# LLM-Assisted Evidence Extraction for 4–20mer Peptide Self-Assembly Literature

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-009688?logo=materialformkdocs&logoColor=white)](https://can-ersoyy.github.io/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research/)

**Documentation:** https://can-ersoyy.github.io/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research/

`peptide_extractor` is an end-to-end scientific literature curation pipeline that discovers publications on short-peptide self-assembly, screens abstracts for experimental relevance, fetches and parses full-text JATS XML and PDFs into a unified citation-grounded node tree, extracts structured `PeptideEntry` records via LLMs, and evaluates both reference-free grounding and golden-dataset accuracy.

---

## Documentation Index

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

### Setup Guides (`docs/project_notes/`)
- **[GROBID Setup & PDF Preprocessing Guide](docs/project_notes/grobid_setup.md)**: Docker/standalone setup for converting scholarly PDFs into TEI XML.
- **[Alembic Database Migration Guide](docs/project_notes/alembic_tutorial.md)**: Creating and applying SQLModel schema migrations.

---

## Quick Start (CLI)

### 1. Run Pipeline Steps via YAML Config

Create a `config.yaml` (or use `default_config.yaml`):

```yaml
log_level: "INFO"
log_to_file: true
ncbi_batch_size: 100

steps:
  - search
  - deduplicate
  - find_abstracts
  - clean_empty
  - relevance
  - fetch_fulltext
  - extraction
  - evaluation

search:
  db: "pmc"
  queries:
    - "peptide self-assembly"

relevance:
  model_name: "gemini-3.5-flash-lite"
  provider: "google"
  batch_size: 50
  delay_seconds: 3

extraction:
  provider: "google"
  model_name: "gemini-3.5-flash-lite"
  delay_seconds: 4
```

Execute the pipeline:

```bash
uv run src/peptide_extractor/cli.py run_pipeline --config config.yaml
```

### 2. Generate Visualizations

```bash
uv run src/peptide_extractor/cli.py visualize \
  --model peptide_entry \
  --operation peptide_column_completion \
  --format png
```

### 3. Run Tests

Development commands run inside the `idp-dev` Distrobox container:

```bash
distrobox enter idp-dev -- uv run pytest
```
