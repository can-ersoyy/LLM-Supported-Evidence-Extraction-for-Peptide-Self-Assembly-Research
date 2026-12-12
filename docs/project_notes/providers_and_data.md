# Literature Providers, Storage & Visualization

This document covers data acquisition providers, full-text storage/caching, and the unified visualization framework.

---

## 1. Literature Providers (`providers.py`)

All retrieval providers live in `src/peptide_extractor/providers.py` and normalize external API responses into `PaperMetadata` records (and `RawProviderRecord` archives).

| Provider Class              | API / Source                               | Capabilities                                                                                    | Notes                                                                                                                                                              |
| :-------------------------- | :----------------------------------------- | :---------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `NCBIProvider`            | NCBI E-Utilities (`esearch`, `efetch`) | `search_by_query`, `search_by_ids`, `fetch` (JATS XML)                                    | Supports `db="pmc"` and `db="pubmed"`. Uses `NCBI_API_KEY`, batches requests (`batch_size=100`–`150`), and sleeps between calls to respect rate limits. |
| `OpenAlexProvider`        | OpenAlex Works REST API                    | Abstract retrieval by DOI (`find_abstracts_by_doi`), Open Access PDF URL discovery & download | Uses `OPEN_ALEX_API_KEY` (or polite pool). Used as a fallback when PMC JATS XML is unavailable.                                                                  |
| `ScopusProvider`          | Elsevier Scopus Search API                 | `search_by_query` (title/DOI metadata)                                                        | Uses `SCOPUS_API_KEY`. Metadata-only (no full text).                                                                                                             |
| `SemanticScholarProvider` | Semantic Scholar API                       | Metadata / abstract lookup                                                                      | Auxiliary metadata provider.                                                                                                                                       |

### Metadata Cleaning & Full-Text Fetching (`pipeline.py`)

1. **`deduplicate_by_doi(normalize=True, remove_empty=True)`**: Normalizes DOIs (lowercasing, stripping URL prefixes) and removes duplicate `PaperMetadata` rows.
2. **`find_abstracts_by_doi(open_alex_api_key)`**: Backfills missing abstracts via OpenAlex.
3. **`remove_empty_abstract_title_papers()`**: Deletes papers that still lack a title or abstract before LLM screening.
4. **`fetch_paper_fulltexts()`**: Targets `PaperStatus.USABLE` papers without existing `PaperContent`. Attempts **PMC JATS XML** first via `NCBIProvider`; if unavailable, falls back to **PDF** download via `OpenAlexProvider` / `pdf_url`.
5. **`ingest_manual_pdfs()`**: Ingests manually downloaded PDFs from a local directory (e.g., for paywalled golden-dataset papers) and links them to `PaperMetadata`.

---

## 2. Azure Blob Storage & Local Caching (`azure_storage.py`)

Full-text JATS XML strings and PDF bytes are **not** stored inside SQLite. Instead:

- `upload_xml()` / `upload_pdf()` store content in Azure Blob Storage and save the resulting `blob_url` on `PaperContent`.
- `PaperContent.get_content(use_cache=True)` calls `download_xml()` or `download_pdf()`, checking a local cache directory first before fetching from Azure Blob Storage.
- **Azure is optional.** Without `AZURE_STORAGE_CONNECTION_STRING` (`azure_configured()` is false), uploads are written to the
  local cache only (`data/cache/<format>/<name>`, uncompressed, the same layout as downloaded files) and `blob_url` holds the
  relative blob name, e.g. `xml/ncbi/PMC123.xml.gz`. Reads never need Azure for files in the cache, so existing full Azure URLs
  keep working once their files are local. A file missing from the cache then raises `FileNotFoundError`.

---

## 3. Visualization Framework (`visualization.py`)

`src/peptide_extractor/visualization.py` provides a unified `visualize()` function and CLI command (`peptide_extractor visualize` or the `visualization` pipeline step) that validates `(model, operation)` compatibility, queries records via `get_records()`, and exports PNG/SVG figures.

### Supported Operations (`VisualizationOperation`)

| Target Model             | Operation                           | Description                                                                                                          |
| :----------------------- | :---------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| `PeptideEntry`         | `peptide_column_completion`       | Non-null completion percentage across all extracted columns.                                                         |
| `PeptideEntry`         | `peptide_length_distribution`     | Histogram/bar chart of peptide sequence lengths.                                                                     |
| `PeptideEntry`         | `extractions_per_paper`           | Distribution of extracted entry counts per paper.                                                                    |
| `PeptideEntry`         | `peptide_morphology_distribution` | Counts of `type` morphology classes (`hydrogel`, `fiber`, `amyloid`, `none`, etc.).                                  |
| `PeptideEntry`         | `peptide_run_comparison`          | Side-by-side comparison of total entries, unique papers, and mean completion across `run_identifier` values.         |
| `PeptideEntry`         | `peptideminer_categorical_accuracy` | Grouped bar chart of 7-field categorical accuracy (PeptideMiner Fig. 4c style; supports `overlay_audit_adjustments`). |
| `PeptideEntry`         | `peptideminer_numerical_mae`      | Violin plot or Raw-vs-Adjusted grouped bar chart of `[0, 1]`-normalized numerical MAE (PeptideMiner Fig. 4d style).  |
| `PeptideEntry`         | `golden_benchmark_summary`        | Grouped bar chart of the 6 core Strict 1-to-1 `GoldenBenchmarkReport` metrics (supports `overlay_audit_adjustments`). |
| `PeptideEntry`         | `per_paper_benchmark_breakdown`   | 2-panel per-PMID heatmap (`MICRO` / `MACRO` / `MEDIAN` summary rows) + aligned manual row counts bar chart.          |
| `PeptideEntry`         | `per_paper_categorical_grid`      | Small-multiples grid of per-paper accuracy across all 7 categorical columns + `LLM Rows / Paper`.                    |
| `PeptideEntry`         | `per_paper_recall_grid`           | 2×3 grid of per-paper 1-to-1 Sequence/Condition Recall & Precision + `Manual Rows / Paper`.                          |
| `PeptideEntry`         | `per_paper_numerical_mae_grid`    | 2×3 grid of per-paper `[0, 1]`-normalized MAE per numerical field + `LLM Rows / Paper`.                              |
| `ExtractionEvaluation` | `evaluation_boxplot`              | Boxplots of `groundness_rate`, `faithfulness_rate`, and `completeness_rate`.                                         |
| `ExtractionEvaluation` | `evaluation_summary_range`        | Min–max vertical range bars with mean markers across evaluation metrics.                                             |
| `ExtractionEvaluation` | `evaluation_distribution`         | Dodged distribution histograms of evaluation metric rates.                                                           |
| `PaperRelevance`       | `relevance_confidence_hist`       | Histogram of abstract screening confidence scores split by `is_relevant`.                                            |
| `PaperRelevance`       | `relevance_outcome_counts`        | Counts of relevant vs. discarded papers.                                                                             |
| `PaperMetadata`        | `paper_status_counts`             | Breakdown of `not_processed`, `usable`, and `discard` papers (grouped by `dataset_subset`).                          |

> [!TIP]
> For mathematical definitions of all benchmark metrics, Micro vs. Macro vs. Median aggregation formulas, and visual reading guides for the Raw vs. Audit-Adjusted overlay charts and per-paper grids, see [benchmarks.md](benchmarks.md#8-benchmark-diagrams--how-to-read-them).
