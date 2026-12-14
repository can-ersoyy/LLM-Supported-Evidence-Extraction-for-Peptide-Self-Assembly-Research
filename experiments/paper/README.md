# `experiments/paper/`: experiments for the paper (PeptideMiner test set)

All specs run on `pm_test23`: the 23 papers Yang et al. used to test PeptideMiner, so our numbers sit next to
their published GPT-3.5 baselines. Each step is one experiment (3 repeats), followed by a look at the results
(`experiments/paper/results/`, no LLM calls). Configs without runs are left out. These are working results,
not paper-ready figures; those are made separately.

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
`pm_test23`"). Report `pm_test20` as the held-out number: the other 3 papers are in dev10, which the pipeline was tuned on.

Outputs of `results.py` (repeats: mean ± sample sd of the per-run scores; F1 averaged per run):

- `pm23_results.{csv,md}`: one row per config; also Condition F1 on `pm_test20`
  (the 20 papers not shared with dev10, from the same runs), API cost and wall time per paper.
- `pm23_spread.{csv,md}`: per config and metric, n, mean, sd, min–max and a 95 % bootstrap CI (papers
  resampled, each run's pooled metric recomputed, averaged over runs); also Condition F1 and none recall
  without 25391268, the paper that holds 40 of the 109 golden `none` rows.
- `pm23_paper_spread.md`: per paper, matched / predicted rows in every repeat and its share of the
  run-to-run variance.
- Repeats served mostly from the LLM cache (replays of an earlier run) are left out of all statistics
  when fresh repeats exist; the table notes name them.
- `pm23_scores.png`: Condition precision / recall / F1 per config, PeptideMiner baselines on top.
- `pm23_repeats.png`: every repeat as a dot for Seq F1, Asm R, None R and Cond F1 (stable vs noisy metrics).
- `pm23_cost.png`: Condition F1 vs API cost per paper (local GPU time is not priced).
