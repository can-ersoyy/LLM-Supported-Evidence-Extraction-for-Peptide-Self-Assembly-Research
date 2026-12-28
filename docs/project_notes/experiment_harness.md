# Experiment Harness (`experiment_harness.md`)

One command runs an experiment and adds it to a leaderboard; another compares two experiments down to individual golden rows. Diagrams are drawn only on request, using the existing `visualization.py`.

Code: `src/peptide_extractor/experiments/` · Specs: `experiments/` (ready-to-run presets: [`experiments/README.md`](https://github.com/can-ersoyy/LLM-Supported-Evidence-Extraction-for-Peptide-Self-Assembly-Research/blob/master/experiments/README.md)) · Outputs: `data/experiments/` · Tests: `tests/test_experiments.py`

---

## 1. Quick start

```bash
alias pe="uv run python -m peptide_extractor.cli"

pe experiment run experiments/presets/quickstart.yaml       # 2-paper install check
pe experiment run experiments/presets/gemini.yaml           # reference setup on dev10
pe experiment run experiments/presets/gemini.yaml --corpus smoke2 --repeats 1   # any spec, other papers
pe experiment list                                          # leaderboard
pe experiment diff agentic_baseline no_reviewer             # metrics, per-paper, golden rows gained/lost
pe experiment diff agentic_baseline no_reviewer --rows      # ... plus the individual rows
pe experiment plot agentic_baseline no_reviewer             # existing diagrams, for these runs only
pe experiment audit no_reviewer                             # LLM audit (reuses existing audits), then rescore
pe experiment rescore no_reviewer                           # recompute metrics after changing scoring code
```

A selector is an experiment name (all finished repeats), `name#1` (one repeat) or a raw run id.

---

## 1b. Running it yourself (typical loop)

Everything runs from the project root. New specs should set `pdf_backend: mineru` (cached in `data/cache/mineru/`; set `MINERU_BIN` or `MINERU_URL` for uncached PDFs). Legacy GROBID (`localhost:8070`) is only needed when reproducing older presets as-is.
`experiment run` first checks that every corpus PMID has its paper, a readable full text and golden rows
(`experiments/preflight.py`); otherwise it stops before any LLM call and lists what is missing.

1. **Write a spec** that inherits the current reference and changes one thing:
   ```yaml
   # experiments/my_change.yaml   (cp experiments/_template.yaml)
   name: my_change
   base: gemini                 # current reference preset (= table_split: derender + table split, no reviewer)
   hypothesis: what you expect to move, and where
   extraction:
     agentic_config:
       figure_derender: true    # any AgenticExtractionConfig field
   ```
   For prompt/code changes there is nothing to put under `extraction:`; just give it a new name.
2. **Smoke check** (2 papers, 1 repeat; files under `my_change@smoke2`, so it never mixes with real results):
   `pe experiment run experiments/my_change.yaml --corpus smoke2 --repeats 1`
3. **Iterate cheaply** with one repeat: `pe experiment run experiments/my_change.yaml --repeats 1`.
   Only calls whose input changed hit the API; the rest come from the cache.
4. **Before keeping a change**, run all 3 repeats (`pe experiment run experiments/my_change.yaml`;
   repeats already done are not re-paid if you continue with `--start-repeat 1 --repeats 2`).
5. **Compare**: `pe experiment diff table_split my_change`, then `--rows` or `--pmid 25391268` to see which golden rows moved.
   Trust only differences not marked `~noise`, plus "golden rows gained/lost".
6. **Plot** only if you need a figure: `pe experiment plot table_split my_change`.
7. **Commit** the code once a change is kept, so later runs are no longer `*dirty`. Then add a row to section 10.

Watch a run: `tail -f data/logs/experiments/<run_id>.log` (run id printed at start, also in `pe experiment list`).
Code changes (not config) are always on for every later run; to compare against the old behaviour, rely on the
stored runs of the reference experiment rather than re-running it.

Cost and time per dev10 repeat at `gemini-3.5-flash-lite`: ≈ $0.45 and ≈ 4–5 min for a fully fresh run
(table/figure calls run 4 at a time: `max_parallel_visual_calls`, set it to 1 in a spec if Gemini returns rate-limit errors);
cached calls, cached GROBID parses and the skipped `delay_seconds` make a run where nothing changed take under a minute.

Presets (`experiments/presets/`, self-contained and commented): `quickstart`, `gemini` (= `table_split`),
`hybrid_ollama` (= `ollama_visual`), `local_ollama` (= `ollama_prose_series`); same spec hashes, so they share the cache.

History (`experiments/history/gemini/`, each inherits the previous via `base:`):
`agentic_baseline` → `no_reviewer` → `baseline_v2` (+ crop fix) → `figure_derender` → `solvent_norm` →
**`table_split` (current best setup, ≈ $0.066/paper)**. Side branches: `table_glean` (no effect),
`figure_flash` (worse). What each feature does: [agentic_extraction.md §0](agentic_extraction.md#0-feature-guide--current-best-setup-06122026).
For a new experiment, use `base: gemini`. Local-model history: `experiments/history/ollama/`.

---

## 2. Why

| Problem before | Now |
| :--- | :--- |
| A run was just a timestamp; its config lived in `journal.md` | `ExtractionRun` table stores spec, git commit, repeat, corpus, tokens, cost, metrics |
| Every change re-paid every LLM call | Content-addressed LLM cache: only calls whose input changed are re-run |
| Identical configs differ by ~5 pts (V3 rerun) | `repeats:`; `diff` shows mean (min–max) and marks changes inside that range as `~noise` |
| Every benchmark redrew all diagrams | Text leaderboard/diff by default; `plot` on demand |
| Metrics copied to the journal by hand | `data/experiments/results.csv` regenerated after every run |

---

## 3. Experiment specs (`experiments/**/*.yaml`)

```yaml
name: figure_derender_v1
base: agentic_baseline       # inherit by file name, searched next to the spec, then anywhere below experiments/
                             # (or a relative path: base: ../presets/gemini)
hypothesis: Reading the plot first raises none-recall on phase-diagram papers.
corpus: dev10                # dev10 | pm_test23 | smoke2 | "pmid1,pmid2"
repeats: 3
cache: read_write            # read_write | refresh | off
extraction:                  # passed straight to pipeline.run_peptide_extraction()
  agentic_config:            # dict -> AgenticExtractionConfig (merged with provider/model above)
    enable_reviewer: false
benchmark:
  apply_assumptions: true
  synthetic_sampling: false
  min_similarity: 0.1
  audit: false               # true = run the LLM audit right after extraction
```

- `base:` is resolved from the same folder and merged deeply; `name`, `hypothesis` and `notes` are not inherited.
- `spec_hash` covers everything that changes results (extraction, benchmark, corpus), not the name, hypothesis or repeat count.
- Unknown keys are rejected, so typos fail loudly.
- Files: `agentic_baseline.yaml` (current best setup), `_example_ablation.yaml` (template), `legacy_runs.yaml` (imported old runs), `prices.yaml` (USD per 1M tokens: **fill in** to get cost columns; tokens are recorded regardless).

---

## 4. LLM response cache

- **Where:** `LLMController._invoke()` (all LLM calls already go through it). Outside an experiment the call is unchanged; there is no caching in normal pipeline use.
- **Key:** provider, model, temperature, all messages (large base64 payloads hashed), output schema, and `sample_index` (= repeat index).
  - Editing a prompt changes the key only for calls using that prompt.
  - Repeat 0 and repeat 1 are different samples; re-running repeat 0 returns the same answers, so runs are reproducible even though Gemini is not deterministic.
- **Effect on stages:** after changing only the figure prompt, scout/prose/table calls are cache hits; figure calls and everything downstream of them (reviewer/refiner) run again. No "run only stage X" plumbing is needed.
- **Storage:** `data/cache/llm_cache.sqlite` (gitignored in the data submodule).
- Hits still report their original token usage, so cost numbers mean "cost to produce this run".
- To compare against a *fresh* sample of the same config, add repeats (`--start-repeat 3 --repeats 2`), or use `--cache refresh`.

---

## 5. Run registry: `ExtractionRun` table

`run_identifier` (same id as `PeptideEntry.run_identifier`), `experiment_name`, `spec_hash`, `spec_json`, `repeat_index`, `corpus`, `pmids_json`, `git_sha`, `git_dirty` (uncommitted changes under `src/`; shown as `*dirty` in `list`), `is_legacy`, `status`, timestamps, `n_llm_calls`, `n_cache_hits`, `tokens_in/out`, `cost_usd`, `usage_json` (per stage: scout, prose, table, figure, reviewer, refiner, …), `metrics_json`, `failed_paper_ids_json`, `notes`.

Migration: `alembic/versions/1c7f2de8f2b8_add_extraction_run_table.py`.

---

## 6. Outputs (`data/experiments/`)

```
data/experiments/
├── results.csv                    # leaderboard, one row per run (regenerated from the table)
├── _plots/<a>__vs__<b>_<ts>/      # only when `experiment plot` is used
└── <experiment>/<run_id>/
    ├── spec.yaml                  # resolved spec
    ├── metrics.json               # all metrics + benchmark settings
    ├── per_pmid.csv               # existing per-paper diagnostics
    ├── rows.csv                   # every golden row (matched / missed) + every LLM-only row, with source
    ├── report.txt                 # existing strict 1-to-1 report text
    ├── usage.json                 # per-stage calls / tokens / cache hits
    └── src.diff                   # only for *dirty runs: `git diff HEAD -- src` at run time
```

Per-run logs (INFO level, incl. raw LLM outputs) go to `data/logs/experiments/<run_id>.log` (gitignored).
Running a spec with `--corpus X` different from the spec's own corpus files the runs under `<name>@X`
so smoke checks never mix into the main experiment's statistics.

### Metrics
All scoring reuses `golden_benchmark.py` (strict 1-to-1, PeptideMiner protocol, per-paper). New:

- **Source of each row** (`prose` / `table` / `figure`), from the LLM row's `evidence_span` tags. This gives `recall_from_<source>`, `precision_<source>` and `llm_rows_<source>`. Use these to see whether a figure change helps or just adds false positives.
- **Audit-adjusted metrics** (`adj_*`) appear automatically when audits for the run already exist in the DB (no LLM cost). New audits only via `experiment audit` or `benchmark.audit: true`.
- `match_golden_rows()` (new in `golden_benchmark.py`) is the matching step that `compare_runs()` now uses, so `rows.csv` and the headline numbers always agree.

---

## 7. Reading a diff

```
metric        agentic_baseline (n=3)   no_reviewer (n=3)     Δ
Condition F1  56.1 (54.0–58.3)         55.4 (53.1–57.0)   -0.7  ~noise
None R        76.0 (75.1–77.6)         81.2 (80.4–82.0)   +5.2  better
...
Papers (condition F1, |Δ|>2 pts): better 6 / worse 1 / same 3
Golden rows gained (23): 19 none via figure, 4 assembling via table
Golden rows lost   (5):  3 assembling via prose, 2 none via table
```
(Illustrative numbers.)

- `~noise`: |Δ| is within the larger min–max range of either side.
- With one run per side there is no noise estimate; `diff` says so.
- A golden row counts as gained or lost when its match rate across repeats changes by ≥ 0.5.
- Warnings are printed if the corpora or benchmark settings differ between the two sides.

---

## 8. Legacy runs

`experiments/legacy_runs.yaml` lists runs named in the seminar notes (V0–V3, factored-normalized, GROBID-fix, Direct PDF, Agentic Hybrid). `register-legacy --from-file` re-scores their existing `PeptideEntry` rows with the **current** scoring code; no LLM calls. Numbers can differ slightly from the seminar notes for runs scored before later scoring changes (e.g. V1). V3 and the GROBID-fix run reproduce the notes exactly.

---

## 9. Plots

`experiment plot A B [--ops ...] [--audit] [--baselines]` calls the existing `pipeline.run_visualization()` with `run_identifier=[0, *runs]`, the union of the runs' PMIDs and `run_labels` from experiment names. Any `VisualizationOperation` works. Default: `golden_benchmark_summary`, `per_paper_recall_grid`, `peptideminer_categorical_accuracy`. `--audit` overlays audit-adjusted scores from existing audits only.

Pre-harness diagrams were moved to `data/archive/diagrams_legacy/`.

---

## 10. Experiment log

> [!WARNING]
> **Most rows below are single runs, and the noise band is wider than most of the deltas.**
> Three repeats of the same commit on dev10 spread 52.1-57.0 Cond F1 (sd 2.5), and on `pm_test23` the
> agentic preset spread 32.1-54.0 over six repeats. So any delta under about 5 F1 here - `figure_derender`
> +1.9, `table_glean` 0, `solvent_norm` ~0 - is indistinguishable from noise, and the single-repeat
> highlights (`figure_curves` 64.0, `gemini@pm_test23` 53.5) do not reproduce. Read this table as a record
> of what was tried and why, not as measured effect sizes. The repeat-backed numbers are in the two
> sections below and in `notebooks/`.

| Experiment | What changed | Result (dev10; repeats vary, see warning) |
| :--- | :--- | :--- |
| `agentic_baseline` | current agentic + hybrid setup | Cond F1 50.8 (47.1–53.2); None R 62.0 (49.1–69.0); $0.059/paper |
| `no_reviewer` | `enable_reviewer: false` | Identical metrics (0 golden rows gained/lost); **−23% cost, −39% tokens** |
| `no_reviewer_no_subsume` | what-if: sandbox subsumption patched out (scratch script) | Asm R +5.5, Cond P −5.7, Cond F1 −3.1 → subsumption is a net-positive precision trade |
| `baseline_v2` | `no_reviewer` + multi-panel figure crop fix | Asm R +7.6, Cond F1 +1.3, recall via figure +3.6 (better); 25391268 F1 28.5→45.6; 12 golden rows gained, 0 lost; +1% cost. Still 0/40 `none` rows: the model now sees the phase diagram but only reports the assembling wells |
| `table_glean` | `baseline_v2` + `table_gleaning_rounds: 1` | No measurable effect (0 golden rows gained/lost), +9% cost. Bad repeat of 20460796 only 123→137 `none` rows. Kept off by default |
| `figure_derender` | `baseline_v2` + `figure_derender: true` (2 repeats) | Recall via figure +8.7 (better), Asm R +7.4, None R +4.3, Cond F1 +1.9 (~noise), Cond P unchanged; 51 golden rows gained, 2 lost; +32% cost. 25391268 F1 45.6→68.5; 28589640 −4.6 |
| `figure_flash` | `baseline_v2` + figure calls on `gemini-3.5-flash` (29303206 + 25391268 only, 2 repeats) | Worse: still 15 grid cells on 29303206, 59 golden rows lost; runaway-number outputs crashed 2 figure calls (now re-sampled via `retry_malformed_output`) |
| `solvent_norm` | `figure_derender` + sandbox `normalize_mixture` (code, always on; LLM fully cached, $0) | No measurable effect: Cond P +1.0, 3 golden rows gained / 10 lost (matcher re-pairing). Kept for cleaner data, not for the score |
| `table_split` | `solvent_norm` + `table_split_parts: 2` for tables with >= 60 cells (2 repeats) | Only 20460796 triggers it: None R 66.2 → 80.7 (dev10), Cond F1 54.6 → 57.7 with a tight range (57.1–58.3), Table recall +7.5; 88 golden rows gained / 11 lost; +10% cost |
| `figure_curves` | `table_split` + figure prompts: no rows from `T_gel`/melting curves, measured-signal curves (fluorescence/CD/NMR/modulus) or variable-temperature spectra; every figure row needs a `type` (code, 1 repeat, 2026-12-12) | **Cond P 46.5 → 54.6, Cond F1 57.7 → 64.0 (both "better" vs both `table_split` repeats)**; recall within noise (Asm R −2.6, None R +4.9); −16% cost. LLM rows 896 → 751, type-less figure rows 154 → 88. 25391268 F1 68 → 98; lost rows are mostly 29303206's known figure noise (63 / 23 figure rows in the two `table_split` repeats, 23 here) |
| `sandbox_fixes` | `figure_curves` + sandbox: alias lookup by sequence only if unique, conjugate mass in molar → mg/ml, `H-F-F` keeps His, sodium phosphate → pH 7.4, D/heterochiral/cyclic never deduplicated into L/linear (code; LLM fully cached, $0) | No effect on dev10: 3 rows changed (25068387 `FFKK` no longer borrows a sibling's conjugate). Kept for cleaner data. Not done on purpose: pH 7.0 fallback for organic solvents (the golden rows use pH 7 there: 144 rows) |
| `gemini@pm_test23` | current `gemini` preset (after `figure_curves` + `sandbox_fixes`) on the held-out `pm_test23`, 1 repeat, vs. `legacy_agentic_hybrid_pm23` | Cond F1 37.5 → 53.5, Cond P 31.4 → 45.3, None R 6.4 → 56.9 (**1 repeat, and it does not hold**: 5 repeats scored on `pm_test20` give Cond F1 34.8 ± 4.7, below single-pass text at 40.4 ± 2.3; the 3 dev10 papers inside `pm_test23` were inflating this), Asm R 67.1 → 69.7; $0.036/paper; 92 golden rows gained / 31 lost; papers 11 better / 5 worse. `figure_curves` is too strict on heat-stability (16430299: 6 tube rows at 25–90 °C lost) and pH-series figures (22129632: 4 rows lost) |

Speed changes (no effect on results; same cache keys): table/figure calls of a paper run in parallel and are merged
in input order; GROBID TEI is cached in the experiment cache (`text_cache` table); `delay_seconds` is skipped for
papers that made no live LLM call.

### dev10 baseline with repeats (2026-12-15)

3 fresh repeats of preset `gemini` (runs 1797338743 / 1797339135 / 1797339616), then
`experiment audit gemini --max-unmatched 0`. (A test of the audit; audits are now run on `pm_test20` only, `notebooks/results.ipynb`.)

| metric | raw (3 repeats) | audit-adjusted |
| :-- | :-- | :-- |
| Condition P | 48.7 ± 1.9 | 59.3 ± 2.2 |
| Condition R | 62.2 ± 3.2 | 67.1 ± 3.1 |
| Condition F1 | **54.6 ± 2.5** | **62.9 ± 2.6** |
| None R | 67.1 ± 8.6 | 73.2 ± 8.2 |

- **The `figure_curves` / `gemini` dev10 figure of 64.0 above is a single repeat and does not reproduce**
  (fresh repeats: 54.8 / 52.1 / 57.0). Use 54.6 ± 2.5 as the dev10 baseline.
- Dropping the per-paper audit cap (`--max-unmatched 0`) matters: judging all 1040 unmatched rows gives
  35 % `valid_uncurated_in_golden`, where the earlier capped audits (10 per paper) reported 52–63 %.
  Per-paper valid share runs from 11 % (20460796) to 100 % (25391268).
- Cost: auditing roughly doubles a run ($0.055/paper extraction + $0.055/paper audit); `cost_by_phase()`
  splits them, since `cost_usd` covers extraction only.

### `pm_test20` benchmark (the numbers we report)

Methods, pinned runs and pipeline versions: `experiments/benchmark_pm20/methods.yaml`; audits:
`audits.yaml`; table and spread: `experiments/benchmark_pm20/results.py`; `notebooks/results.ipynb`. The runs were
made on `pm_test23` on 2026-12-14 (Gemini 3.5 Flash-Lite, fresh LLM calls, commit 8b19caf) and are scored on
`pm_test20` = `pm_test23` without the 3 papers shared with dev10 (25068387, 25391268, 25694059). 3 repeats per method.

| Method (experiment) | n | Cond P / R / F1 | Asm R | $/paper |
| :--- | :--- | :--- | :--- | :--- |
| Single pass, text only (`pm20_text`) | 3 | 44.4 / 37.1 / 40.4 ± 2.3 | 45.6 | 0.011 |
| Single pass, text + images (`pm20_visual`) | 3 | 46.8 / 37.1 / 41.4 ± 1.4 | 47.5 | 0.013 |
| Agentic v0 (`pm20_agentic_v0`) | 3 | 35.8 / 33.0 / 34.3 ± 0.6 | 41.9 | 0.027 |
| Agentic v1 (`pm20_agentic_v1` = `gemini` preset) | 3 | 26.4 / 44.7 / 33.1 ± 2.9 | 60.8 | 0.037 |
| PeptideMiner fine-tuned GPT-3.5 (published predictions) | – | 34.7 / 26.8 / 30.2 | 36.8 | – |

- Agentic v1 has the highest recall (Asm R +13 over single pass) but the lowest precision, so a lower Cond F1 than
  single pass. Its repeats differ mostly through 28994295 (30 / 13 / 3 matched rows; 90 % of the variance).
  Gemini 3.5 Flash-Lite ignores the `temperature` setting (fixed sampling defaults), so repeats differ by design.
- `pm20_agentic_v1` has 2 more fresh repeats (1797251581, 1797252351; with them Cond F1 34.8 ± 4.7) and a cached
  replay (1797246600, = `gemini@pm_test23`, the lucky 53.5 on all 23 papers); none of them are reported.
- Scores on all 23 papers are no longer reported: the 3 dev10 papers were used for tuning.
- Audits (2026-12-16): all 12 runs judged by gemma4:26b (`judges/gemma4_local.yaml`, 4076 verdicts, pinned in
  `audits.yaml`). Audit-adjusted Cond F1: text 45.3 ± 3.2, visual 45.6 ± 1.0, agentic v0 40.5 ± 0.7, agentic v1
  42.9 ± 4.5; agentic v1 gains most (precision 26.4 → 36.9). PeptideMiner not adjusted yet.

Noise: None R varies by 20 pts between identical repeats, almost entirely from one large screening table
(20460796: 182 / 123 / 178 of 210 `none` rows matched; repeat 1 dropped ~8 whole peptide rows).

## 11. Notes / next steps

- Fill in `experiments/prices.yaml` to get cost per paper.
- Planned corpus: `figure_negatives` (papers whose missed `none` rows come from figures), built from `rows.csv`.
- Commit code changes before a run you want to keep, so `git_sha` identifies the code (`git_dirty` flags runs made with uncommitted `src/` changes).
