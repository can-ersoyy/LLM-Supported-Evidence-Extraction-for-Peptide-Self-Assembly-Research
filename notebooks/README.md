# `notebooks/`: results at a glance

Two notebooks, one per benchmark set. Both are committed **with their outputs**, so they read on GitHub
without running anything, and both load registered runs from the DB (no LLM calls).

| Notebook | Set | Shows |
| :-- | :-- | :-- |
| `results.ipynb` | `pm_test20` (reported) | Every method in `experiments/benchmark_pm20/methods.yaml` vs PeptideMiner fine-tuned: raw **and** audit-adjusted scores (gemma4 judge, `audits.yaml`), micro and macro Condition F1, what the judge said per method, extra rows judged real per paper, run-to-run spread, recall by evidence source, per-paper F1, cost |
| `dev10.ipynb` | `dev10` (development) | The current pipeline (`gemini` preset), raw, 3 repeats: the baseline a new version has to beat, per paper, extraction cost |

Audits are only run on `pm_test20`. `dev10.ipynb` has no PeptideMiner comparison: Yang et al. published
predictions only for their 23 test papers.

```bash
uv sync --group notebooks
uv run python experiments/benchmark_pm20/results.py                                  # pm20 tables + exports
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb   # refresh outputs
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/dev10.ipynb
```

Producing the inputs (runs and audits) is described in `experiments/benchmark_pm20/README.md`.
