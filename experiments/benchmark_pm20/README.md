# `experiments/benchmark_pm20/`: the method comparison we report

Every extraction method we built, compared on **`pm_test20`** (the PeptideMiner test papers without the 3 that are
also in `dev10`), 3 independent repeats each. The pipeline is only improved on `dev10`; these papers are for
reporting only.

| File | What |
| :-- | :-- |
| [`methods.yaml`](methods.yaml) | One entry per method / pipeline version: label, model, spec, git commit, the 3 pinned `extraction_run` ids, and for versions what changed and the dev10 evidence. **A run counts only if it is listed here.** |
| [`audits.yaml`](audits.yaml) | Disagreement audits of those runs: run id, audit run id, judge provider/model. A run can have audits from several judges. |
| `judges/` | Audit judge settings (`golden_auditor.AuditJudge`): `gemma4_local.yaml` (Ollama, like the local extraction presets), `gemini_flash_lite.yaml`. |
| `specs/` | The frozen specs the runs were made with. Never edited; a new version gets a new spec. |
| `results.py` | Scores the listed runs (and the PeptideMiner baselines) on pm_test20 → `results/`. No LLM calls. |
| `results/` | Generated, the input for the paper diagrams (no DB needed): `pm20_results` (per method, raw and audit-adjusted), `pm20_runs.csv` (every metric per run), `pm20_per_paper.csv` (per run and paper), `pm20_audits.csv` (every verdict of the pinned audits), `pm20_spread`, `pm20_paper_spread`, quick-look plots. |

```bash
uv run python experiments/benchmark_pm20/results.py
```

The first four methods were run on `pm_test23` on 2026-12-14: papers are extracted independently, so scoring
those runs on the 20 papers is the same as running on `pm_test20`. Anything new runs on `pm_test20` directly.

## Adding a pipeline version

When a change is validated on `dev10` (3 repeats, not `~noise` in `experiment diff`):

1. Commit it.
2. Write `specs/pm20_agentic_vN.yaml`: `name: pm20_agentic_vN`, `base: gemini` (or the preset the change
   went into), `corpus: pm_test20`, `repeats: 3`, plus the change if it is not in the preset yet.
3. `uv run python -m peptide_extractor.cli experiment run experiments/benchmark_pm20/specs/pm20_agentic_vN.yaml --cache refresh`
4. Add an `agentic_vN` entry to `methods.yaml` (run ids from `experiment list`, `changes`, `dev10`), then audit
   the runs (below) and rerun `results.py`.

## Audits

```bash
uv run python -m peptide_extractor.cli experiment audit <run_id> --corpus pm_test20 --max-unmatched 0 \
    --judge experiments/benchmark_pm20/judges/gemma4_local.yaml
```

`--corpus pm_test20` audits only the reported papers of a `pm_test23` run; `--max-unmatched 0` judges every
unmatched row (the per-paper cap biases the precision adjustment). Existing audits of a run by the same judge model are
reused unless `--force`; another judge makes its own audit run, and both are kept. The gemma judge sends one
call at a time (the Ollama server holds a single gemma4 instance): don't run it next to another gemma job. Record each audit in
`audits.yaml`; `results.py` uses the audits of `AUDIT_JUDGE` (default `gemma4_local`). PeptideMiner is not audited itself; its predictions are rescored against the golden dataset with
the corrections our audits found.
