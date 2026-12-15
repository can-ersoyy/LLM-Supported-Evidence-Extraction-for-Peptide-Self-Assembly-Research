# `experiments/paper/`: experiments for the paper (PeptideMiner test set)

All specs run on `pm_test23`, the 23 papers Yang et al. used to test PeptideMiner, so our numbers sit next to their
published GPT-3.5 predictions. **We report `pm_test20`**: the same runs rescored without the 3 papers that are also in
`dev10`. The pipeline is only improved on `dev10`, never on these papers. Each step is one experiment (3 repeats);
`notebooks/results.ipynb` shows the results.

```bash
alias pe="uv run python -m peptide_extractor.cli"
pe experiment run experiments/paper/<spec>.yaml     # one step
uv run python experiments/paper/results.py          # table + quick plots from everything run so far
```

| Step | Spec | Pipeline | Models | Status |
| :-- | :-- | :-- | :-- | :-- |
| 1 | `pm23_agentic` | Agentic, latest (= `gemini` preset) | Gemini 3.5 Flash-Lite | done 14.12: 5 fresh repeats (3–5 added with `--start-repeat 3`; replayed repeat 0 left out) |
| 2 | `pm23_agentic_v0` | Agentic, first version (tables as images, no figures, reviewer on) | Gemini 3.5 Flash-Lite | done 14.12: 3 fresh repeats (`--cache refresh`) |
| 3 | `pm23_visual` | Single pass, text + table/figure images | Gemini 3.5 Flash-Lite | done 14.12: 3 fresh repeats (`--cache refresh`) |
| 4 | `pm23_text` | Single pass, text only | Gemini 3.5 Flash-Lite | done 14.12: 3 fresh repeats (`--cache refresh`) |
| 5 | `pm23_hybrid_gemma` | Agentic, latest | scout/prose Gemini, tables/figures gemma4:26b | ready (needs a free GPU) |
| 6 | `pm23_local_gemma` | Agentic, latest | everything gemma4:26b | planned |

The gemma steps need the shared GPU; the first attempt (14.12) was stopped after one paper because the GPU was
crowded (~10 min per paper). Results and findings of steps 1–4 are logged in `docs/project_notes/experiment_harness.md` §10 ("Paper runs on
`pm_test23`").

Outputs of `results.py`, all scored on `pm_test20` (repeats: mean ± sample sd of the per-run scores; F1 averaged per run):

- `pm20_results.{csv,md}`: one row per config, with API cost and wall time per paper.
- `pm20_spread.{csv,md}`: per config and metric, n, mean, sd, min–max and a 95 % bootstrap CI (papers
  resampled, each run's pooled metric recomputed, averaged over runs).
- `pm20_paper_spread.md`: per paper, matched / predicted rows in every repeat and its share of the
  run-to-run variance.
- Repeats served mostly from the LLM cache (replays of an earlier run) are left out of all statistics
  when fresh repeats exist; the table notes name them.
- `pm20_scores.png`: Condition precision / recall / F1 per config, PeptideMiner baselines on top.
- `pm20_repeats.png`: every repeat as a dot for Seq F1, Asm R, None R and Cond F1 (stable vs noisy metrics).
- `pm20_cost.png`: Condition F1 vs API cost per paper (local GPU time is not priced).
- `pre_agentic/`: the regular benchmark diagrams (`golden_benchmark_summary`, `per_paper_recall_grid`,
  PeptideMiner categorical accuracy and numerical MAE) for the methods before the agentic pipeline (single pass
  text-only and text + images, median repeat each; direct PDF), against PeptideMiner fine-tuned, on `pm_test20`.
