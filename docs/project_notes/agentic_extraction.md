# Multi-Agent Peptide Extraction (`src/peptide_extractor/agentic/`)

This document covers the dedicated multi-agent extraction architecture implemented in `src/peptide_extractor/agentic/`. It replaces open-loop single-pass or two-pass LLM chains with a deterministic **Code-Agency Orchestrator** (`ExtractionOrchestrator`) coordinating **six narrow-scope LLM/VLM agents** and a zero-LLM deterministic chemistry sandbox.

---

## 0. Feature Guide & Current Best Setup (06.12.2026)

A plain-language map of every feature, in the order a paper flows through the pipeline. "Default" means the current best setup, `experiments/presets/gemini.yaml` (= `table_split`) (≈ $0.066/paper on dev10 with `gemini-3.5-flash-lite`). Evidence comes from the experiment log in [experiment_harness.md](experiment_harness.md#10-experiment-log).

> **Best setup in one line:** agentic + hybrid protocol on `flash-lite`, tables and figures sent as images, figures read in two steps (`figure_derender`), large tables re-read in halves (`table_split_parts: 2`), no reviewer, deterministic sandbox cleanup.

### 0.1 Input preparation
| Feature | What it does | Default |
| :--- | :--- | :--- |
| MinerU parsing *(preferred)* | PDF → tree of sections/paragraphs/tables/figures with stable ids (`[sec-1/p-2/s-3]`) from `data/cache/mineru/` (`pdf_backend: mineru`); legacy GROBID is only for older comparisons. | on |
| `tables_as_images` | Tables are sent as cropped images instead of flattened text (text tables lost their structure). | on |
| `images_as_images` | Figures are sent as cropped images. | on |
| Multi-panel crop fix | For captions with (a), (b), … panels, the crop is grown upward to include all panels (bounding boxes often cover only the last panel). Code, always on (`table_renderer._extend_multi_panel_figure_top`). | on |

### 0.2 Agents (LLM calls)
| Agent | What it does |
| :--- | :--- |
| Scout | Reads the text once; builds the peptide registry ("1a" = Boc-SVG-OBn, caps, topology) and paper-wide shared conditions. All other agents receive it. |
| Prose | Extracts experiments described in the running text. |
| Table | One call per table image; every row and every tested cell. |
| Figure | One call per (non-scheme) figure image: phase diagrams, gelation grids, sweeps. |
| Reviewer ↔ Refiner | Checks the rows and patches them. |

| Flag | What it does | Default | Evidence |
| :--- | :--- | :--- | :--- |
| `figure_derender` | Two-step figure reading. Step 1 transcribes the figure into a list of every grid cell / plotted point (including empty "no assembly" cells) without interpretation (`FIGURE_DERENDER_SYSTEM_PROMPT` → `FigureTranscription`). Step 2 extracts rows from image + transcription. Stops the model from reading the first row of a grid and quitting. | **on** | dev10: recall via figure 19.6 → 28.3, 51 golden rows gained / 2 lost, +32% cost; 25391268 phase diagram finally yields `none` rows |
| `table_split_parts` / `table_split_min_cells` | If a table's first read has ≥ `table_split_min_cells` (60) cells, it is re-read in N (2) row blocks ("extract only block k of N"), full image each time. Replaces the first read only if it finds at least as many cells (`orchestrator._split_large_table`). Long single responses drop or misread whole rows. | **on** (2 / 60) | Only 20460796 triggers it on dev10: None R 66.2 → 80.7, Cond F1 54.6 → 57.7, run-to-run spread much smaller, +10% cost |
| `table_gleaning_rounds` | Extra "return only the rows you missed" pass per table. | off | No effect, +9% cost |
| `figure_model_name` / `figure_provider` | Different model for figure calls only. | off | `gemini-3.5-flash` was worse (still read 15 grid cells; runaway-number outputs) |
| `enable_reviewer` / `max_refinement_rounds` | Reviewer + patch-based refiner loop (Stage 4). | **off** | Identical results, −23% cost, −39% tokens |
| `hybrid_protocol` | Prompt addendum + sandbox rules: non-null canonical `type`, `"Free"` termini, protecting group vs `conjugate_partner` hygiene. | on | Best earlier setup |
| `peptideminer_protocol` | Reproduces Yang et al.'s curation rules (range/critical-value sampling, solvent pH). Only for apples-to-apples comparison with their paper. | off | |

### 0.3 Chemistry sandbox (deterministic, no LLM cost)
Alias resolution ("1a" → sequence) · sequence/cap splitting (`Fmoc-FF-OH` → `FF` + caps, 3-letter → 1-letter, `cyclo(...)`) · unit conversion to mg/ml via molecular weight · defaults (25 °C, ratio `[1]` for neat solvents, pH from solvent) · **mixture normalization** (`water-ethanol 1/9` → `Ethanol/H2O 90/10`; no score effect, cleaner data) · paper-wide detection-method scan · deduplication and **subsumption** (an under-specified row is absorbed into a richer row of the same peptide; trades ≈ 5 pts recall for precision, net positive). Details in [§4](#4-deterministic-chemistry-sandbox-chemistry_sandboxpy).

### 0.4 Robustness & speed
| Feature | What it does |
| :--- | :--- |
| `max_retries` + malformed-output retry | Retries transient API errors; table/figure calls also re-sample degenerate outputs (unparseable JSON, schema failures, runaway numbers with thousands of digits) instead of silently skipping the figure (`utils.retry_on_external_error(..., retry_malformed_output=True)`). |
| Partial results on stage failure | A failing table/figure call skips only that item. A failing scout, prose, reviewer or refiner call is logged and recorded in `AgenticExtractionTrace.stage_errors`; the paper keeps the entries of the other stages. Only if prose fails and no table/figure entries exist is the paper marked failed. |
| `max_parallel_visual_calls` (4) | Table/figure calls of one paper run in parallel; results are merged in input order (no effect on results). |

### 0.5 Benchmark-side settings (scoring only)
| Setting | What it does | Default |
| :--- | :--- | :--- |
| `apply_assumptions` | Applies the same defaults (25 °C, Free caps, …) to golden and LLM rows before comparing. | on |
| `synthetic_sampling` | Scores PeptideMiner-style with sampled range rows. | off |
| Audit-adjusted scores | Uses LLM-judge verdicts (`experiment audit`) to correct golden errors. The judge (`flash-lite`) is itself noisy, e.g. it calls insoluble → `none` "hallucinated". | when audits exist |

### 0.6 Cost breakdown (best setup, dev10, per 10 papers)
Figure extraction 35% · figure derender 23% · prose 19% · tables 14% · scout 9% → ≈ $0.066/paper. Output tokens dominate (≈ 8× the input price).

---

## 1. Package Layout

| File | Responsibility |
| :--- | :--- |
| `agentic/__init__.py` | Public exports (`ExtractionOrchestrator`, `run_agentic_extraction`, `AgenticExtractionConfig`, `AgenticExtractionTrace`, agents, schemas, and sandbox utilities). |
| `agentic/schemas.py` | Typed Pydantic contracts for inter-agent handoffs (`PeptideAlias`, `EntityRegistryResult`, `ValidationIssue`, `DeterministicValidationReport`, `ReviewIssue`, `ReviewerFeedback`, `FieldUpdate`, `RefinerPatchResult`, `AgenticExtractionConfig`, `AgenticExtractionTrace`). |
| `agentic/agents.py` | Six specialized agent classes wrapping `LLMController`: `EntityScoutAgent`, `ProseExtractorAgent`, `TableExtractorAgent`, `FigureExtractorAgent`, `ReviewerAgent`, and `RefinerAgent`, plus opt-in protocol prompt addenda (`PEPTIDEMINER_PROTOCOL_PROMPT_ADDENDUM`, `HYBRID_PROTOCOL_PROMPT_ADDENDUM`). |
| `agentic/chemistry_sandbox.py` | Zero-LLM deterministic normalization, biochemical validation, MW-based molar/`wt%` → `mg/ml` conversion, default room-temperature / opt-in solvent-pH imputation, terminal/conjugate hygiene, paper-wide detection-method scanning, and cross-pass deduplication. |
| `agentic/orchestrator.py` | `ExtractionOrchestrator`, `apply_refiner_patch()`, `_is_scheme_figure()`, `_extract_table_context()`, and convenience entrypoint `run_agentic_extraction()`. |

---

## 2. Orchestration Flow

```mermaid
flowchart TD
    IN["Paper Input\n(Text / Multimodal Blocks / Raw PDF)"] --> DEC["Input Decomposition\n(prose_text + table images + figure images)"]
    DEC -->|"prose_text + scheme figures\n(attach_schemes_to_scout)"| S1["Stage 1: EntityScoutAgent\nPeptideRegistry (aliases -> seq + caps + topology)\n+ Paper-Wide SharedExperimentalConditions"]

    S1 --> S2A["Stage 2A: ProseExtractorAgent\nProse-only entries (or full text if no tables)"]
    S1 --> S2B["Stage 2B: TableExtractorAgent\n1 scoped call per table image\n(+ table legend/footnotes + deterministic merge)"]
    S1 --> S2C["Stage 2C: FigureExtractorAgent\n1 scoped call per non-scheme figure\n(phase diagrams, parameter sweeps, gelation grids)"]

    S2A --> S3["Stage 3: Deterministic Chemistry Sandbox\nAlias resolution, IUPAC/cap/cyclic split,\nsolvent->solution, neat volume_ratio=[1],\nMW mg/ml conversion, RT/pH/hygiene rules,\ndetection_method scan, cross-pass dedup"]
    S2B --> S3
    S2C --> S3

    S3 --> S4A["Stage 4A: ReviewerAgent (CONSTRUCT-style)\nComplete per-sequence summary + flagged preview\n-> approved, trust_score, issues, missing_sequences"]
    S4A -->|"Approved & trust >= min_trust_score\n& no sandbox errors"| OUT["PeptideExtractionResult\n(+ AgenticExtractionTrace)"]
    S4A -->|"Needs revision\n(up to max_refinement_rounds)"| S4B["Stage 4B: RefinerAgent\nEmit minimal RefinerPatchResult\n(update_fields, add_entries, delete_indices)"]
    S4B --> PATCH["apply_refiner_patch()\n(untouched rows preserved deterministically)"]
    PATCH --> S3
```

---

## 3. Agent Roles & Contracts (`agents.py` & `schemas.py`)

Each agent runs a narrow, single-hop prompt with strict Pydantic structured output via `LLMController`, enabling heterogeneous model assignment (e.g., local Ollama SLMs, `gemma-4-31b-it`, `gemini-3.5-flash-lite`, or OpenRouter models per role).

### 3.1 `EntityScoutAgent` (Stage 1)
- **Purpose**: Resolves paper-specific compound identifiers before condition extraction so tables and figures never emit raw labels (`"1a"`, `"P3"`) or drop terminal caps.
- **Scheme Image Attachment (`attach_schemes_to_scout=True`)**: Figures whose captions match chemical structure / synthesis schemes (`_is_scheme_figure()`) are automatically attached directly to `EntityScoutAgent` so it can visually verify compound numbers, sequences, and N-/C-terminal modifications, while being excluded from condition-level figure extraction.
- **Canonical Residue Mapping**: Maps 3-letter codes and dehydro / D-enantiomer derivatives (`ΔPhe`, `α,β-dehydrophenylalanine`, `D-Phe` → `F`) to their parent canonical 1-letter IUPAC code.
- **Output (`EntityRegistryResult`)**:
  - `peptides: list[PeptideAlias]` — maps `label` → canonical 1-letter `sequence`, `n_terminal`, `c_terminal`, `linear_cyclic` (`linear` | `cyclic`), `chirality`, `peptide_conjugate_mixture` (`peptide` | `conjugate` | `mixture`), `conjugate_partner`, and `evidence_tag`.
  - `shared_conditions: SharedExperimentalConditions` — paper-wide defaults (`temperature`, `incubation_period`, `ph`, `peptide_concentration`, `peptide_concentration_unit`, `solution`, `solvent`, `volume_ratio`, `linear_cyclic`, `peptide_conjugate_mixture`, `detection_method`, `preparation_protocol`, `evidence_span`).

### 3.2 `ProseExtractorAgent` (Stage 2A)
- **Purpose**: Extracts experimental `(peptide, condition)` records reported in narrative prose, conditioned on the `PeptideRegistry` and `shared_conditions`.
- **Scope**: When table images are present (`tables_extracted_separately=True`), extracts only prose-reported entries not already covered by tables; otherwise extracts all entries from text and inline tables.
- **Output**: `PeptideExtractionResult`.

### 3.3 `TableExtractorAgent` (Stage 2B)
- **Purpose**: Extracts every row and tested cell from a single cropped table image into a compact row-grouped schema (`TableExtractionResult`) to avoid output truncation and repetitive JSON loops.
- **Context Provided**:
  - Compact `PeptideRegistry` summary (for alias/cap resolution)
  - Paper-wide `shared_conditions` summary
  - Table caption + surrounding legend/footnotes extracted by `_extract_table_context()` from the prose around `[table_id]`
  - Explicit screening-table symbol guidance (`G`/`TG`/`OG`/`CG`/`PG`/`WG`/`HG` → `organogel`/`hydrogel`; only `S`/`Sol`/`I`/`P`/`NG`/`-` → `none`) and `table_defaults` concentration/unit extraction
- **Merge**: `merge_table_result_with_shared()` unrolls each `(row, cell)` with precedence `cell → row → table_defaults → shared_conditions` and propagates `[table_id]` or Pass-1 `evidence_span` tags.

### 3.4 `FigureExtractorAgent` (Stage 2C)
- **Purpose**: Inspects non-scheme figure images (`enable_figure_extraction=True`) and extracts condition-level assembly outcomes from **2D phase diagrams**, **parameter sweeps** (pH, concentration, temperature, solvent ratio), and **vial-inversion / gelation photo grids** into `TableExtractionResult`.
- **Selective Filtering**: Micrographs give rows only when the panels or caption name tested conditions and the observed morphology. Measured-signal curves (fluorescence/CD/NMR/modulus vs. concentration, temperature, pH or time), melting / gel-to-sol (`T_gel`) curves and variable-temperature spectra give no rows (the `figure_derender` pass returns no points for them), and every figure row must carry a `type` (`figure_curves`: Cond P 46.5 → 54.6 on dev10). Phase diagrams and critical-concentration boundaries are still read point by point.
- **Trace**: `AgenticExtractionTrace.figures_processed` records how many figure images were evaluated.

### 3.5 `ReviewerAgent` (Stage 4A)
- **Purpose**: Evidence-independent CONSTRUCT-style auditor that critiques candidate entries against the source text, `PeptideRegistry`, and `DeterministicValidationReport`.
- **Full-Table Visibility**: Receives a **complete per-sequence coverage summary** across *all* extracted entries (sequence, total/assembling/none counts, N-/C-caps, solution coverage) plus an indexed JSON preview prioritizing flagged entries—preventing blind spots on 200+ row screening tables.
- **Output (`ReviewerFeedback`)**: `approved`, `trust_score` (`[0.0, 1.0]`), `issues: list[ReviewIssue]`, `missing_sequences: list[str]`, and `revision_instructions`.
- **Early Exit**: If `approved=True`, `trust_score >= min_trust_score`, `missing_sequences` is empty, and the sandbox reports no unresolved errors, the orchestrator exits immediately without invoking `RefinerAgent`.

### 3.6 `RefinerAgent` (Stage 4B)
- **Purpose**: Applies targeted fixes based on `ReviewerFeedback` and unresolved sandbox errors.
- **Patch-Based Safety (`RefinerPatchResult`)**: Instead of regenerating the full `PeptideExtractionResult` array (which would truncate or drop rows on large screening tables), `RefinerAgent` emits minimal patches:
  - `update_fields: list[FieldUpdate]` (`entry_index`, `field`, `value`)
  - `add_entries: list[PeptideLLMEntry]`
  - `delete_indices: list[int]`
- Applied deterministically by `apply_refiner_patch()`, then re-validated by the Chemistry Sandbox.

---

## 4. Deterministic Chemistry Sandbox (`chemistry_sandbox.py`)

Runs after Stage 2 (and after every Stage 4 patch) at **zero LLM token cost**:

1. **Alias Resolution**: Resolves labels like `"1a"` or `"P2"` left in `sequence` via `PeptideRegistry` and backfills missing `n_terminal`, `c_terminal`, `linear_cyclic`, `chirality`, `peptide_conjugate_mixture`, and `conjugate_partner`.
2. **Sequence & Cap Splitting (`split_sequence_and_caps`)**:
   - Unwraps `cyclo(...)` / `c[...]` → sets `linear_cyclic = "cyclic"`.
   - Strips leaked N-terminal prefixes (`Fmoc-`, `Boc-`, `Cbz-`, `Ac-`, `Nap-`, `H2N-`) and C-terminal suffixes (`-NH2`, `-CONH2`, `-OH`, `-COOH`, `-OMe`, `-OEt`, `-OBn`, `-OCH2Ph`).
   - Converts 3-letter (`Ser-Val-Gly`, `ΔPhe`) or hyphenated 1-letter (`K-L-V-F-F`) sequences into uppercase 1-letter IUPAC codes.
3. **Solvent, Terminal & Ratio Normalization**:
   - Mirrors `solvent` into `solution` whenever `solution` is null/empty and canonicalizes solution/terminal cap strings (`canonicalize_solution`, `normalize_terminal_cap`).
   - Brings mixtures into the curated form (`normalize_mixture`): `water-ethanol` / `water and ethanol mixture` → `Ethanol/H2O` (aqueous component last, ratio reordered with it), ratios rescaled to percent (`1/9` → `10/90`), neat solvent with ratio `100` → `[1]`, single organic solvent with a two-part ratio → `<solvent>/H2O`. Hyphens only split when one side is water; `+`, `,`, `;` are not split (additives such as `H2O + NaCl`).
   - Defaults `volume_ratio = [1]` for neat single-component solvents.
4. **Structural Field Defaults & Opt-In Hybrid Hygiene**:
   - Sets `linear_cyclic = "linear"` if still null after registry inheritance, and `peptide_conjugate_mixture = "conjugate"` (if `conjugate_partner` is set) or `"peptide"`.
   - When `strict_terminal_and_conjugate_hygiene=True` (auto-enabled by `hybrid_protocol=True`): defaults omitted `n_terminal`/`c_terminal` to `"Free"`, strips leaked protecting groups (`Fmoc`, `Boc`, `Cbz`, `Acetylation`, etc.) from `conjugate_partner`, and clears `conjugate_partner` on pure `peptide` entries.
5. **Molecular Weight & Molar / `wt%` Conversion (`estimate_peptide_mw`, `convert_concentration_to_mg_ml`)**:
   - Deterministically converts `M`/`mM`/`µM`/`nM`/`wt%`/`% w/v` concentrations into `mg/ml` using residue masses + N-/C-terminal cap mass deltas.
6. **Temperature & Opt-In Solvent pH Fallbacks**:
   - `default_room_temperature=True`: fills omitted `temperature` with `25.0 °C`.
   - `estimate_solvent_ph=True` (default; also implied by `peptideminer_protocol=True`): estimates omitted `ph` via `estimate_ph_from_solution()` (`PBS`/`Tris`/`HEPES` → `7.4`, `Methanol/H2O` → `8.3`, `H2O`/neutral → `7.0`, `acetic acid`/`GdL` → `4.0`, `NaOH` → `11.0`).
7. **Paper-Wide Detection Method Supplementation (`extract_paper_detection_methods`)**:
   - Regex-scans the paper text for canonical techniques (`Vial Inversion`, `TEM`, `Cryo-EM`, `SEM`, `AFM`, `CD`, `FTIR`, `NMR`, `XRD`, `DLS`, `UV-Vis`, `Fluorescence`, `Rheology`, `Optical Microscopy`, `Confocal Microscopy`, `ThT`, `Congo Red`, `Raman`, `Turbidity`) and unions missing techniques into entries.
8. **Physical & IUPAC Validation**:
   - Flags non-IUPAC characters, `ph` outside `[0, 14]`, `temperature` outside `[-80, 250] °C`, `peptide_concentration <= 0`, `incubation_period < 0`, and `conjugate_partner` conflicts.
9. **Cross-Pass Deduplication**:
   - Merges duplicate `(sequence, n_terminal, c_terminal, type, solution, solvent, volume_ratio, temperature, ph, concentration)` rows from prose, tables, and figures, keeping the richer entry and unioning `evidence_span` tags.

---

## 5. Opt-In Extraction Protocol Modes

All three modes share the exact same 6-agent architecture and deterministic sandbox, differing only in opt-in prompt addenda and sandbox imputation flags:

| Mode | Config Flag | Behavior & Use Case |
| :--- | :--- | :--- |
| **Standard Grounded** *(default)* | `peptideminer_protocol=False`, `hybrid_protocol=False` | Strictly evidence-grounded extraction; midpoints for numeric ranges; MW `mg/ml` conversion; `25.0 °C` RT fallback; leaves unmentioned `ph` as `None`. |
| **Hybrid Grounded** *(best-of-both-worlds)* | `hybrid_protocol=True` | Keeps strictly evidence-grounded extraction (no synthetic sampling, no pH guessing) while enforcing canonical non-null `type`, `"Free"` terminal defaults, and strict protecting-group vs `conjugate_partner` hygiene. |
| **PeptideMiner Paper Protocol** | `peptideminer_protocol=True` | Mirrors Yang et al. (`arXiv:2411.05421v1`, Methods p. 9) for apples-to-apples ablation: uniform 6-point range sampling, `0.8×/0.9×` & `1.1×/1.2×` critical-value bracketing, MW `mg/ml` conversion, solvent-based pH estimation, and `25.0 °C` RT fallback. |

> [!NOTE]
> For how these extraction modes are scored under the **Strict 1-to-1 Golden Benchmark**, **PeptideMiner Paper Protocol**, **Per-Paper Micro/Macro/Median Diagnostics**, and **Audit-Adjusted Benchmarking**, see [benchmarks.md](benchmarks.md).

---

## 6. Configuration & Usage

### 6.1 `AgenticExtractionConfig` Options

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `provider` / `model_name` | `"google_genai"` / `"gemma-4-31b-it"` | Default LLM provider and model for all roles. |
| `base_url` | `None` | Optional Ollama endpoint (e.g., `"http://localhost:11435"`). |
| `scout_provider` / `scout_model_name` | `None` | Optional override for `EntityScoutAgent`. |
| `table_provider` / `table_model_name` | `None` | Optional override for `TableExtractorAgent` (e.g., VLM). |
| `figure_provider` / `figure_model_name` | `None` | Optional override for `FigureExtractorAgent` (falls back to table → default). |
| `reviewer_provider` / `reviewer_model_name` / `reviewer_base_url` | `None` | Optional cross-family override for `ReviewerAgent`. |
| `refiner_provider` / `refiner_model_name` | `None` | Optional override for `RefinerAgent`. |
| `enable_entity_scout` | `True` | Toggle Stage 1 Entity & Alias Scout. |
| `enable_figure_extraction` | `True` | Toggle Stage 2C Figure Extractor for phase diagrams & gelation grids. |
| `attach_schemes_to_scout` | `True` | Route chemical structure / synthesis scheme figures to `EntityScoutAgent`. |
| `enable_chemistry_sandbox` | `True` | Toggle Stage 3 Deterministic Chemistry Sandbox. |
| `enable_reviewer` | `True` | Toggle Stage 4 Review → Refine loop (`false` in the best setup: no measurable effect). |
| `default_room_temperature` | `True` | Fill omitted `temperature` with `25.0 °C` in the sandbox. |
| `estimate_solvent_ph` | `True` | Fill omitted `ph` from solvent/buffer defaults. |
| `strict_terminal_and_conjugate_hygiene` | `True` | `"Free"` terminal defaults and protecting-group vs `conjugate_partner` hygiene in the sandbox. |
| `figure_derender` | `False` | Two-step figure reading: transcribe every point/grid cell first, then extract (on in the best setup). |
| `table_split_parts` / `table_split_min_cells` | `1` / `60` | Re-read tables with ≥ `min_cells` cells in N row blocks (`2` in the best setup; `1` = off). |
| `table_gleaning_rounds` | `0` | Extra "missing rows only" passes per table (no measurable effect). |
| `max_parallel_visual_calls` | `4` | Concurrent table/figure calls per paper (results keep input order). |
| `peptideminer_protocol` | `False` | Opt-in Yang et al. p. 9 range/critical-value sampling + solvent pH mode. |
| `hybrid_protocol` | `False` | Opt-in grounded mode with canonical `type`, `"Free"` termini, and conjugate hygiene. |
| `max_refinement_rounds` | `1` | Maximum patch rounds (`0`–`3`). |
| `min_trust_score` | `0.8` | Minimum Reviewer `trust_score` required to skip refinement. |
| `max_retries` / `retry_delay` | `0` / `2.0` | Retry configuration per agent call: transient API errors, plus malformed/degenerate outputs for table and figure calls. |

### 6.2 Pipeline Wrapper (`pipeline.py`)

```python
from peptide_extractor.pipeline import run_peptide_extraction
from peptide_extractor.golden_benchmark import PEPTIDEMINER_TEST_PMIDS

failed_ids, run_id = run_peptide_extraction(
    provider="google",
    model_name="gemini-3.5-flash-lite",
    tables_as_images=True,
    images_as_images=True,
    table_provider="google",
    table_model_name="gemini-3.5-flash-lite",
    agentic=True,
    hybrid_protocol=True,  # or peptideminer_protocol=True, or omit for standard grounded
    max_refinement_rounds=2,
    pmid=PEPTIDEMINER_TEST_PMIDS,
)
```

### 6.3 Auditable Trace Mode (`orchestrator.py`)

```python
from peptide_extractor.agentic import AgenticExtractionConfig, ExtractionOrchestrator

cfg = AgenticExtractionConfig(
    provider="google_genai",
    model_name="gemini-3.5-flash-lite",
    hybrid_protocol=True,
    max_refinement_rounds=2,
)
trace = ExtractionOrchestrator(cfg).run_with_trace(extraction_payload, filename="paper_9.pdf")
print(trace.initial_entry_count, "->", trace.final_entry_count, "figures:", trace.figures_processed)
print(trace.review_history)
```

### 6.4 CLI YAML Configuration (`cli.py`)

```yaml
steps:
  - extraction

extraction:
  provider: "google_genai"
  model_name: "gemini-3.5-flash-lite"
  tables_as_images: true
  images_as_images: true
  agentic: true
  reviewer_provider: "ollama"
  reviewer_model_name: "deepseek-r1:8b"
  max_refinement_rounds: 2
  delay_seconds: 4
```
