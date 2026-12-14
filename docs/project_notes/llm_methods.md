# LLM Workflows, Prompt Structures & Extraction Modes

This document details how `peptide_extractor` interacts with LLMs across its three LLM-driven stages—**Relevance Screening**, **Peptide Extraction**, and **Grounding Evaluation**—including the exact message payloads, prompt templates, decision branches, and Pydantic structured output schemas.

---

## 1. Provider & Structured Output Layer (`llm.py`)

All LLM calls go through `LLMController` (`src/peptide_extractor/llm.py`), which wraps `get_chat_model()` with `temperature=0.0` (default) and LangChain's `.with_structured_output(...)`.

### 1.1 Supported Providers

| Provider String(s) | LangChain Class | API Key Env Var(s) | Structured Output Method |
| :--- | :--- | :--- | :--- |
| `google_genai`, `google`, `google-genai` | `ChatGoogleGenerativeAI` | `GOOGLE_AI_KEY`, `GOOGLE_API_KEY`, `GEMINI_API_KEY` | `method="json_mode"` (fallback to default) |
| `ollama`, `langchain_ollama` | `ChatOllama` (`num_ctx=32000`, `num_predict=5000`) | None (`base_url` optional, e.g. `http://localhost:11435`) | `method="json_schema"` (fallback to default) |
| `open_router`, `openrouter`, `open-router` | `ChatOpenRouter` | `OPENROUTER_API_KEY`, `OPEN_ROUTER_API_KEY` | `method="json_mode"` (fallback to default) |
| `openai`, `open_ai`, `open-ai` | `ChatOpenAI` (`langchain-openai`, synchronous Chat Completions) | `OPENAI_API_KEY` (`base_url` ignored; `OPENAI_BASE_URL` for a proxy) | strict `method="json_schema"`; `function_calling` for schemas strict mode rejects (see 1.2) |

Streaming token output to `stdout` is supported via `StreamingTokenPrinter` (`stream=True`).

### 1.2 OpenAI Specifics

- **Structured output.** `openai_structured_method()` picks `json_schema` when `openai_strict_compatible()` accepts the
  Pydantic schema (checked with the OpenAI SDK's own `to_strict_json_schema`, the conversion `chat.completions.parse`
  sends). That is strict Structured Outputs: decoding is constrained to the schema, optional fields become required but
  nullable, so every answer parses. All extraction, agentic, relevance and auditor schemas pass. Schemas with free-form
  `dict` fields (`GroundnessVerdict.field_verdict`) cannot be strict and use non-strict `function_calling`. `json_mode`
  (used for Google) is not used: on OpenAI it does not enforce the schema and requires "JSON" in the prompt.
- **Images and PDFs.** Table/figure crops are already `image_url` blocks with `data:image/png;base64,...` URLs
  (`parsers._node_image_block`), which `ChatOpenAI` sends unchanged; direct-PDF `file` blocks are converted to OpenAI
  `file_data` parts. No OpenAI-specific message code.
- **Sampling parameters.** Reasoning models (`o1`/`o3`/`o4*`, `gpt-5*` except `*-chat*` and `reasoning_effort="none"`)
  reject `temperature`/`top_p`; `get_chat_model` does not send them for those names, and `temperature=None` is never sent.
  For other models that reject them, `LLMController` catches the 400 ("Unsupported value/parameter"), rebuilds the model
  without them and retries the call once. Other providers are unaffected.
- **Usage and cache.** Token counts come from LangChain `usage_metadata` (OpenAI `output_tokens` include reasoning tokens);
  the LLM cache key contains provider and model, so OpenAI and Gemini answers never collide. Prices go into
  `experiments/prices.yaml` (no OpenAI prices are filled in). Example spec: `experiments/presets/openai.yaml`.
- Per-role overrides work as for any provider, e.g. `figure_provider: openai` with everything else on Gemini.

---

## 2. Stage 1: Abstract Relevance Screening (`relevance.py`)

Relevance screening triages `PaperMetadata` records (`status == not_processed`) using only their title and abstract, prioritizing **high recall** (borderline wet-lab papers are marked relevant with lower confidence; only purely computational, review, or intact full-length protein studies are discarded).

### 2.1 Single-Paper vs. Bulk Screening

| Mode | Function | LLM Method | Input Payload | Output Schema |
| :--- | :--- | :--- | :--- | :--- |
| **Single** | `screen_papers()` | `classify_paper(title, abstract)` | `HumanMessage` with `Title:` and `Abstract:` | `RelevanceResult` |
| **Bulk** (CLI default) | `bulk_screen_papers()` | `bulk_classify_paper(id_title_abstract_pairs)` | `SystemMessage(SYSTEM_PROMPT_BULK)` + `HumanMessage` containing `batch_size` papers delimited by `---` with `ID:`, `Title:`, `Abstract:` | `BulkRelevanceResults` (`results: List[PerPaperResult]`) |

### 2.2 Output Schema (`schemas.py`)

- `RelevanceResult`:
  - `detected_clues: Optional[List[str]]` — specific experimental techniques, peptide identities, or conditions.
  - `explanation: Optional[str]` — justification focusing on experimental conditions.
  - `is_relevant: Optional[bool]` — `True` -> `PaperStatus.USABLE`, `False` -> `PaperStatus.DISCARD`.
  - `confidence: Optional[float]` — score in `[0.0, 1.0]`.

Results are saved to `paper_relevance` with `provider`, `model_name`, and `run_identifier`.

---

## 3. Stage 2: Peptide Extraction (`extraction.py`, `agentic/` & `pipeline.py`)

`run_peptide_extraction()` in `src/peptide_extractor/pipeline.py` prepares the input payload (raw PDF, multimodal blocks, or citation-tagged text) and routes to `run_extraction()`, which selects either the **Multi-Agent Orchestrator (`agentic=True`)** or one of **four non-agentic extraction pathways**.

### 3.1 Input Routing Decision Tree

```mermaid
flowchart TD
    START["run_peptide_extraction(paper)"] --> CHK0{"agentic == True?"}
    CHK0 -->|"Yes"| MODE_D["Mode D: Multi-Agent Orchestrator\n(agentic/orchestrator.py:\nScout -> Prose/Table -> Sandbox -> Review/Refine)"]
    CHK0 -->|"No"| CHK1{"format == 'pdf' AND\npass_pdf_directly == True?"}
    CHK1 -->|"Yes"| MODE_A["Mode A: Direct Raw PDF\n(PDF_EXTRACTION_SYSTEM_PROMPT)"]
    CHK1 -->|"No"| CHK2{"tables_as_images == True OR\nimages_as_images == True?"}

    CHK2 -->|"No"| MODE_C["Mode C: Text-Only Grounded\n(to_extraction_ready_string\n+ EXTRACTION_SYSTEM_PROMPT_V6)"]

    CHK2 -->|"Yes"| BLK["Build multimodal blocks\n(to_extraction_ready_blocks)"]
    BLK --> CHK3{"factored_extraction == True\nAND tables exist?"}
    CHK3 -->|"No"| MODE_B2["Mode B2: Single-Pass Multimodal\n(EXTRACTION_SYSTEM_PROMPT_V6)"]
    CHK3 -->|"Yes"| MODE_B1["Mode B1: Two-Pass Factored\n(Pass 1: Shared + Prose\nPass 2: Per-Table Image)"]
```

### 3.2 Detailed Structure of What Is Passed to the LLM

#### Mode A: Direct Raw PDF (`pass_pdf_directly=True`, `format="pdf"`)
- **System Prompt**: `PDF_EXTRACTION_SYSTEM_PROMPT` (exhaustive matrix unrolling, cross-referencing shared conditions, 3-letter to 1-letter sequence conversion, terminal cap separation; no bracketed `LOCATION_GROUNDING_RULES`).
- **User Message (`HumanMessage.content`)**:
  ```python
  [
      {"type": "text", "text": "Extract all experimental peptide self-assembly information from the attached PDF document."},
      {"type": "file", "base64": "<base64-pdf>", "mime_type": "application/pdf", "filename": "paper_<id>.pdf"},
  ]
  ```
- **Output Schema**: `PeptideExtractionResult` (`entries: list[PeptideLLMEntry]`).
- **Constraint**: Raises `ValueError` if `provider` is `ollama` / `langchain_ollama`.

#### Mode B1: Two-Pass Factored Extraction (`tables_as_images=True` or `images_as_images=True`, `factored_extraction=True` [default])
Designed to prevent LLMs from truncating or dropping rows in large screening tables while avoiding redundant repetition of paper-wide defaults:

1. **Block Splitting (`_split_blocks_for_factored_extraction`)**:
   - Separates `to_extraction_ready_blocks()` output into `prose_text` (all narrative text + table/figure anchors) and `table_items: list[(table_id, caption_text, image_block)]`.
   - If `table_items` is empty, automatically falls back to single-pass `run_extraction(..., factored=False)`.

2. **Pass 1 — Paper-Wide Shared Conditions & Prose Entries**:
   - **System Prompt**: `SHARED_CONDITIONS_SYSTEM_PROMPT` (includes `LOCATION_GROUNDING_RULES`).
   - **User Message**: `HumanMessage("Fulltext:\n\n{prose_text}")`.
   - **Output Schema**: `PaperWideExtractionResult`:
     - `shared_conditions: SharedExperimentalConditions` (`n_terminal`, `c_terminal`, `temperature`, `ph`, `peptide_concentration`, `solution`, `solvent`, `volume_ratio`, `incubation_period`, `peptide_conjugate_mixture`, `conjugate_partner`, `linear_cyclic`, `chirality`, `detection_method`, `preparation_protocol`, `evidence_span`).
     - `prose_entries: list[PeptideLLMEntry]` — only entries reported in prose that are **not** covered by tables.

3. **Pass 2 — Per-Table Image Extraction (1 independent LLM call per table)**:
   - **System Prompt**: `TABLE_EXTRACTION_SYSTEM_PROMPT`.
   - **User Message (`HumanMessage.content`)**:
     ```python
     [
         {
             "type": "text",
             "text": (
                 "Paper-wide shared conditions (merged automatically; only override if this table differs):\n"
                 "<formatted shared_conditions summary>\n\n"
                 "Table location ID: [<table_id>]\n"
                 "<caption_text>\n"
                 "Extract EVERY row and EVERY tested cell from the attached table image."
             ),
         },
         {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
     ]
     ```
   - **Output Schema**: `TableExtractionResult`:
     - `table_defaults: Optional[SharedExperimentalConditions]`
     - `rows: list[CompactTableRow]` — each row has `sequence`, optional `n_terminal`/`c_terminal`, and `conditions: list[CompactTableCondition]` (`solution`, `solvent`, `volume_ratio`, `type`, `peptide_concentration`, `temperature`, `ph`, `incubation_period`).

4. **Deterministic Merge (`merge_table_result_with_shared`)**:
   - Unrolls each `(row, cell)` into a full `PeptideLLMEntry` using precedence:
     **`cell` -> `row` -> `table_defaults` -> `shared_conditions`**.
   - Automatically populates `EvidenceSpan` fields with `[table_id]` when sourced from the cell/row/table, or inherits the Pass 1 `shared_conditions.evidence_span` tag when sourced from paper-wide defaults.

#### Mode B2: Single-Pass Multimodal (`tables_as_images=True` or `images_as_images=True`, `factored_extraction=False`)
- **System Prompt**: `EXTRACTION_SYSTEM_PROMPT_V6` (exhaustive matrix unrolling + `LOCATION_GROUNDING_RULES`).
- **User Message**: `HumanMessage(content=blocks)` where `blocks` is the full list of text and `image_url` blocks from `to_extraction_ready_blocks(layout=table_image_layout)` (`"interleaved"` or `"appendix"`).
- **Output Schema**: `PeptideExtractionResult`.

#### Mode C: Text-Only Citation-Grounded Extraction (Default)
- **System Prompt**: `EXTRACTION_SYSTEM_PROMPT_V6` (exhaustive rules + `LOCATION_GROUNDING_RULES`).
- **User Message**: `HumanMessage(content=f"Fulltext:\n\n{extraction_ready_string}")` produced by `to_extraction_ready_string()` (either from JATS XML or GROBID TEI XML).
- **Output Schema**: `PeptideExtractionResult`.

#### Mode D: Multi-Agent Orchestrated Extraction (`agentic=True`)
- **Entrypoint**: `run_agentic_extraction()` / `ExtractionOrchestrator` in `src/peptide_extractor/agentic/`.
- **Workflow**: `EntityScoutAgent` (alias registry + shared defaults + attached chemical-structure scheme figures) → `ProseExtractorAgent`, per-table `TableExtractorAgent`, & per-figure `FigureExtractorAgent` (phase diagrams / parameter sweeps / gelation grids) → deterministic `chemistry_sandbox.py` (alias resolution, cap/cyclic splitting, `solvent → solution`, neat `volume_ratio=[1]`, MW `mg/ml` conversion, `25.0 °C` RT fallback, structural defaults, `detection_method` scan, deduplication) → bounded `ReviewerAgent` ↔ patch-based `RefinerAgent` loop.
- **Protocol Modes**: Supports **Standard Grounded** (default), **Hybrid Grounded** (`hybrid_protocol=True` — canonical non-null `type`, `"Free"` termini, protecting-group vs `conjugate_partner` hygiene), and **PeptideMiner Paper Protocol** (`peptideminer_protocol=True` — Yang et al. p. 9 range/critical-value sampling + solvent pH estimation).
- **Figure & table options**: `figure_derender` (transcribe every grid cell/point first, then extract) and `table_split_parts` (re-read large tables in row blocks) are on in the current best setup (`experiments/presets/gemini.yaml`); the reviewer/refiner loop is off.
- **Full Documentation**: See [agentic_extraction.md](agentic_extraction.md) (§0 is a plain-language guide to every feature and the current best setup) for detailed agent roles, schemas, sandbox rules, and heterogeneous model configuration.

### 3.3 `PeptideLLMEntry` & `EvidenceSpan` Schema (`db/peptide_entry.py`)

Each extracted `PeptideLLMEntry` contains:
- **Sequence & Structure**: `sequence` (uppercase 1-letter IUPAC), `n_terminal`, `c_terminal`, `linear_cyclic` (`linear` | `cyclic`), `chirality` (`L`, `D`, `heterochiral`, `racemic`, `achiral`), `peptide_conjugate_mixture` (`peptide` | `conjugate` | `mixture`), `conjugate_partner`.
- **Outcome**: `type` (`PeptideAssemblyType`: `none`, `ribbon`, `nanosphere`, `organogel`, `tube`, `particle`, `vesicle`, `hydrogel`, `fiber`, `amyloid`).
- **Experimental Conditions**: `temperature` (°C float, RT -> `25.0`), `ph` (float), `peptide_concentration` (mg/ml float, `1 wt%` -> `10.0`), `solution`, `solvent`, `volume_ratio` (`list[int]`, e.g. `[50, 50]` or `[1]`), `incubation_period` (minutes int).
- **Methodology**: `detection_method` (`list[str]`), `preparation_protocol` (verbatim string).
- **Grounding (`EvidenceSpan`)**: Maps 12 properties (`sequence`, `type`, `n_terminal`, `c_terminal`, `temperature`, `ph`, `peptide_concentration`, `solution`, `solvent`, `incubation_period`, `conjugate_partner`, `chirality`) to a single bracketed location tag (e.g., `"[sec-1/p-2/s-1]"` or `"[sec-1/table-0]"`).

`peptide_llm_entry_to_peptide_entry()` normalizes casing, computes `length`, formats `volume_ratio` (`"50/50"` or `"1"`), joins `detection_method` with commas, serializes `evidence_span` to JSON, and sets `extraction_mode=ExtractionMode.LLM`.

---

## 4. Stage 3: Evaluation & Benchmarking

> [!TIP]
> For the complete mathematical reference—including default biochemical assumptions, synthetic range/bracketing expansion, Micro vs. Macro vs. Median per-paper formulas, audit-adjusted scoring, and diagram reading guides—see [benchmarks.md](benchmarks.md).

### 4.1 Reference-Free Grounding & Completeness (`evaluation.py`)

`evaluate_extraction(extraction, fulltext, model=None)` computes two metrics per `PeptideEntry` without requiring ground truth:

1. **`completeness_rate`**: Fraction of non-null fields out of **16** (if `peptide_conjugate_mixture == "peptide"`) or **17** (if `conjugate` / `mixture`, where `conjugate_partner` is expected).
2. **`groundness_rate`**: Fraction of checkable non-null fields that are verified against `fulltext`:
   - **Location-grounded fields (`EVIDENCE_SPAN_FIELDS` + optional `conjugate_partner`)**:
     1. Parses `fulltext` into a sentence-segmented `Node` tree (`parse_xml` -> `add_sentences`).
     2. Looks up each field's `evidence_span` location tag via `get_node_by_id()`.
     3. Sends `[(field, value, quote_text), ...]` to `groundness_check_llm()` (`GROUNDNESS_CHECK_SYSTEM_PROMPT` -> `GroundnessVerdict(field_verdict: dict)`, defaulting to Google `gemini-3.5-flash-lite`; set `provider`/`model_name`/`base_url` in the `evaluation` config to use another judge, e.g. a local Ollama model).
   - **Verbatim fields (`preparation_protocol`)**: Verified directly via exact substring match or `rapidfuzz.fuzz.partial_ratio >= 90.0`.
   - **Detection methods (`detection_method`)**: Split by `,`; grounded if `>= 80%` of listed methods match in `fulltext` (exact or fuzzy `>= 90.0`).

### 4.2 Golden Dataset & PeptideMiner Benchmarking (`golden_benchmark.py` & `golden_auditor.py`)

`golden_benchmark.py` provides two complementary evaluation protocols against `ExtractionMode.MANUAL` (`run_identifier=0`) entries across either the 10-paper `DEV_BENCHMARK_PMIDS` slice, the 23-paper `PEPTIDEMINER_TEST_PMIDS` held-out test set (mapped 1:1 from `lamm-mit/PeptideMiner/data/testset.jsonl`), or all 75 papers:

1. **Strict 1-to-1 Recall/Precision Benchmark (`benchmark_run_against_golden`, `diagnose_run_per_pmid`)**:
   - **Normalization**: Canonicalizes `n_terminal` (`Ac` → `acetylation`, PeptideMiner `'Napthalene'` typo & naphthyl/naphthol derivatives → `naphthalene`, `Fc` → `ferrocene`), `c_terminal` (`NH2` → `amidation`, `Methoxy`/`OMe` → `methyl ester`, `OCH2Ph`/`OBn` → `benzylation`), `conjugate_partner` (`Napthalene`/naphthols → `naphthalene`, `NDI`), `type` (`nanofibers` → `fiber`, `liquid solution` → `none`, etc.), `volume_ratio` (`5/95` vs `95/5`, `100` → `1`), solvent tokens (`HFIP`/`HFP`, `PB`, `PBS`, `TFE`, `EtOAc`, `isopropanol`, etc.), detection methods, and numeric tolerances (`ph` ±0.25, `temperature` ±2.0 °C, `peptide_concentration`/`incubation_period` ±max(0.05, 5%)).
   - **Entry Matching**: Groups manual and LLM entries by `(pmid, sequence)`, enforces strict `none` vs assembling separation, and performs greedy 1-to-1 bipartite matching requiring `condition_similarity >= min_similarity` (`0.1`).
   - **Reporting (`GoldenBenchmarkReport`)**: Outputs sequence **Recall / Precision / F1**, assembling & `none` condition recall, condition precision, and per-field exact/normalized accuracy.

2. **PeptideMiner Paper Protocol (`compare_runs_peptideminer`, `benchmark_run_peptideminer_vs_paper`)**:
   - Mirrors Yang et al. (`arXiv:2411.05421v1`, Methods p. 10, Fig. 4c & 4d): prediction-driven best-match pairing (`sequence` + `phase`, falling back to closest remaining entities), null-aligned categorical accuracy across 7 overlapping fields, and raw + `[0, 1]` min-max normalized MAE across `ph`, `temperature`, `concentration`, and numeric `solvent_ratio`.
   - Loads saved `Pretrained (GPT-3.5)` (60 entries) and `Fine-tuned (GPT-3.5)` (175 entries) baseline predictions from `data/literature/peptideminer/paper_baselines.json` (`load_peptideminer_paper_baselines()`) for direct 3-way console tables and Fig. 4c/4d-style diagrams (`peptideminer_categorical_accuracy`, `peptideminer_numerical_mae` in `visualization.py`).

3. **Evidence-Grounded Disagreement Auditor & Audit-Adjusted Benchmarking (`golden_auditor.py` & `golden_benchmark.py`)**:
   - Resolves LLM `evidence_span` location tags (and unmatched manual rows via `MANUAL_ONLY_ENTRY`) back to verbatim sentences or cropped table images and invokes an independent adjudicator LLM/VLM to classify discrepancies (`llm_correct_golden_wrong`, `golden_correct_llm_wrong`, `equivalent_normalization`, `valid_uncurated_in_golden`, `hallucinated_or_out_of_scope`, `golden_wrong_or_unsupported`, `golden_correct_llm_missed`, `ambiguous_needs_human`).
   - `benchmark_run_with_audit()` / `run_audit_adjusted_benchmark()` apply high-confidence or human-verified verdicts to in-memory clones to report Raw vs. Audit-Adjusted metrics and hatched overlay diagrams. See [golden_auditor.md](golden_auditor.md) and [benchmarks.md](benchmarks.md#6-benchmark-type-4-audit-adjusted-benchmarking).
