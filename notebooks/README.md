# `notebooks/`: results at a glance

Two notebooks, one per benchmark set. Both are committed **with their outputs**, so they read on GitHub
without running anything, and both load registered runs from the DB (no LLM calls).

| Notebook | Set | Shows |
| :-- | :-- | :-- |
| `results.ipynb` | `pm_test20` (reported) | Main table vs PeptideMiner fine-tuned, micro and macro Condition F1, run-to-run spread, recall by evidence source, per-paper F1, cost |
| `dev10.ipynb` | `dev10` (development) | Current agentic pipeline, raw **and** audit-adjusted, what the judge said about every unmatched row, per-paper check on the judge, extraction vs audit cost |

`dev10.ipynb` has no PeptideMiner comparison: Yang et al. published predictions only for their 23 test
papers, so there is no baseline for 7 of the 10 dev10 papers.

```bash
uv sync --group notebooks
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb   # refresh outputs
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/dev10.ipynb
```

Producing the inputs (LLM calls, costs money):

```bash
pe="uv run python -m peptide_extractor.cli"
$pe experiment run experiments/presets/gemini.yaml --repeats 3   # dev10 runs
$pe experiment audit gemini --max-unmatched 0                    # judge every unmatched row
```

`--max-unmatched 0` removes the per-paper cap of 10. The cap under-samples exactly the papers that produce
the most extra rows, which biases the precision adjustment; with it removed the share of unmatched rows
judged to be real records drops from ~56 % to 35 %.
