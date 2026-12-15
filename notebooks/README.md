# `notebooks/`: results at a glance

`results.ipynb` is the one place to read the paper results: main table on pm_test20 (micro and macro
Condition F1, vs PeptideMiner fine-tuned), precision/recall/F1, run-to-run spread, where the gains come from
(evidence source, per-paper F1) and cost. It is committed with its outputs, so it reads on GitHub without running.

It loads the registered runs from the DB with the scoring code of `experiments/paper/results.py`; new configs
show up once they are listed in `CONFIGS` there. No LLM calls unless `RUN_EXPERIMENTS = True` (API cost, hours).

```bash
uv sync --group notebooks
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb   # refresh outputs
```
