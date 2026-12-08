# Peptide Extractor

**LLM-Assisted Evidence Extraction for 4–20mer Peptide Self-Assembly Literature**

`peptide_extractor` is an end-to-end scientific literature curation pipeline that discovers publications on short-peptide self-assembly, screens abstracts for experimental relevance, fetches and parses full-text JATS XML and PDFs into a unified citation-grounded node tree, extracts structured `PeptideEntry` records via LLMs, and evaluates both reference-free grounding and golden-dataset accuracy.

---

## Documentation Map

<div class="grid cards" markdown>

-   **System & Architecture**

    Pipeline orchestration, SQLModel data models, CLI configuration, and module layout.

    [→ Architecture Guide](project_notes/architecture.md)

-   **Parsing & Extraction**

    JATS/TEI/PDF node trees, multimodal table/figure cropping, and the multi-agent extraction pipeline.

    [→ Document Parsing](project_notes/parsing.md) · [→ Multi-Agent Extraction](project_notes/agentic_extraction.md)

-   **Experiments & Benchmarks**

    Reproducible experiment specs, Strict 1-to-1 & PeptideMiner benchmarks, and evidence-grounded auditing.

    [→ Experiment Harness](project_notes/experiment_harness.md) · [→ Benchmarks](project_notes/benchmarks.md)

-   **API Reference**

    Auto-generated reference documentation pulled directly from `src/peptide_extractor/` docstrings and type annotations.

    [→ Browse API Reference](reference/index.md)

</div>

---

## Quick Start

### 1. Run Pipeline Steps via YAML Config

Create a `config.yaml` (or start from `default_config.yaml`):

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
uv run python -m peptide_extractor.cli run_pipeline --config config.yaml
```

### 2. Run Extraction Experiments

```bash
uv run python -m peptide_extractor.cli experiment run experiments/<spec>.yaml --corpus dev10
uv run python -m peptide_extractor.cli experiment list
```

### 3. Serve Documentation Locally

```bash
uv sync --group docs
uv run --group docs mkdocs serve
```
