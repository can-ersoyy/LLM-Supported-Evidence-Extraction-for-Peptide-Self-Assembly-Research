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
| 1 | `pm23_agentic` | Agentic, latest (= `gemini` preset) | Gemini 3.5 Flash-Lite | ready |
| 2 | `pm23_agentic_v0` | Agentic, first version (tables as images, no figures, reviewer on) | Gemini 3.5 Flash-Lite | ready |
| 3 | `pm23_visual` | Single pass, text + table/figure images | Gemini 3.5 Flash-Lite | ready |
| 4 | `pm23_text` | Single pass, text only | Gemini 3.5 Flash-Lite | ready |
| 5 | `pm23_hybrid_gemma` | Agentic, latest | scout/prose Gemini, tables/figures gemma4:26b | ready (needs a free GPU) |
| 6 | `pm23_local_gemma` | Agentic, latest | everything gemma4:26b | planned |

The gemma steps need the shared GPU; the first attempt (14.12) was stopped after one paper because the GPU was
crowded (~10 min per paper). Until step 1 has run, the results use the single earlier `gemini@pm_test23` run
for the all-Gemini agentic row.

Outputs of `results.py` (repeats: mean ± sample sd of the per-run scores; F1 averaged per run):

- `pm23_results.{csv,md}`: one row per config; also Condition F1 on `pm_test20`
  (the 20 papers not shared with dev10, from the same runs), API cost and wall time per paper.
- `pm23_scores.png`: Condition precision / recall / F1 per config, PeptideMiner baselines on top.
- `pm23_cost.png`: Condition F1 vs API cost per paper (local GPU time is not priced).
