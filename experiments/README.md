# `experiments/`: extraction configs (specs)

Each YAML file is one extraction **experiment**: which models run which agent, which pipeline
options are on, which papers to run on, and how to score the result against the golden dataset.
Outputs go to `data/experiments/<name>@<corpus>/`, and every run is recorded in the `extraction_run` table.
Full reference: [`docs/project_notes/experiment_harness.md`](../docs/project_notes/experiment_harness.md).

## Start here

```bash
alias pe="uv run python -m peptide_extractor.cli"     # from the project root (setup: main README)     
# Use `pdf_backend: mineru` (cached in data/cache/mineru/) for all new experiments.
# Legacy GROBID is only needed to reproduce older presets as-is:
# docker compose up -d grobid                         # PDF parsing (localhost:8070)

pe experiment run experiments/presets/quickstart.yaml # 1. check the install: 2 papers, a few cents
pe experiment run experiments/presets/gemini.yaml     # 2. the reference setup on dev10 (10 papers)
pe experiment list                                    # 3. leaderboard
```

| Preset                                         | Models                                            | Needs                               | dev10 cond. F1 | Cost / paper         |
| :--------------------------------------------- | :------------------------------------------------ | :---------------------------------- | :------------- | :------------------- |
| [`quickstart`](presets/quickstart.yaml)       | `gemini` on 2 papers                            | `GOOGLE_API_KEY`                  | (smoke2 only)  | a few cents in total |
| [`gemini`](presets/gemini.yaml)               | all Gemini 3.5 Flash-Lite                         | `GOOGLE_API_KEY`                  | ~58            | ~$0.066              |
| [`hybrid_ollama`](presets/hybrid_ollama.yaml) | scout/prose Gemini, tables/figures `gemma4:26b` | `GOOGLE_API_KEY` + Ollama server | ~57            | ~$0.02               |
| [`local_ollama`](presets/local_ollama.yaml)   | all `gemma4:26b`, Gemini only as loop fallback  | `GOOGLE_API_KEY` + Ollama server | ~50            | < $0.01              |
| [`openai`](presets/openai.yaml)               | all OpenAI (model id to fill in)                  | `OPENAI_API_KEY`                  | not run yet    | add to `prices.yaml` |

Every preset is self-contained and commented: read it to see what each option does.
All presets score against the golden dataset (private, see the main README); without it a run stops before any LLM call and says what is missing.
Useful command-line overrides: `--corpus smoke2|dev10|pm_test23|"pmid1,pmid2"`, `--repeats 3`.

## Your own experiment

```bash
cp experiments/_template.yaml experiments/my_change.yaml   # base: gemini, change one thing
pe experiment run experiments/my_change.yaml --corpus smoke2
pe experiment run experiments/my_change.yaml --repeats 3
pe experiment diff gemini my_change                         # trust only changes not marked ~noise
```

`base: <name>` inherits another spec by file name, from any subfolder here (or `base: ../presets/gemini`
as a relative path). Only LLM calls whose input changed are paid; the rest comes from `data/cache/llm_cache.sqlite`.

## Layout

| Path                 | What                                                                                                                                                                                                                                                                 |
| :------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `presets/`         | Ready-to-run, commented configs (above). Change these only when the reference setup changes.                                                                                                                                                                         |
| `_template.yaml`   | Starting point for a new experiment.                                                                                                                                                                                                                                 |
| `history/gemini/`  | The ablation chain that led to `gemini`: `agentic_baseline` → `no_reviewer` → `baseline_v2` → `figure_derender` → `solvent_norm` → `table_split` (= `gemini`), plus side branches (`table_glean`, `figure_flash`, `table_split_sampled`). |
| `history/ollama/`  | Local-model experiments: `ollama_visual` (= `hybrid_ollama`) → `ollama_scout` → `ollama_all` → `ollama_prose_*` → `ollama_prose_series` (= `local_ollama`), plus Qwen tests.                                                                       |
| `benchmark_pm20/`  | The method comparison we report on `pm_test20`: pinned runs per method / pipeline version (`methods.yaml`), their audits, frozen specs, `results.py`. See its README. |
| `scripts/`         | Overnight shell scripts for long local-model runs (dated, kept for reproducibility), and `fp_analysis.py` (where unmatched rows come from). |
| `prices.yaml`      | USD per 1M tokens per model, for the cost columns. Add new models here.                                                                                                                                                                                              |
| `legacy_runs.yaml` | Runs from before the harness, for `experiment register-legacy --from-file`.                                                                                                                                                                                        |

History specs keep their experiment names, so `pe experiment diff table_split ...` still finds their runs.
Their `hypothesis`/`notes` fields and the log in `experiment_harness.md` §10 explain each step;
don't edit them, add a new spec instead.
