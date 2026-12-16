"""Shared setup for the result notebooks: project paths, the pm_test20 benchmark module, display helpers.

Every notebook starts with ``from nbsetup import ...``. The notebooks read registered runs from the
SQLite DB (``data/peptide-extractor.db``); they make no LLM calls unless a notebook's
``RUN_EXPERIMENTS`` flag is set.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "experiments" / "benchmark_pm20"
sys.path.insert(0, str(BENCH_DIR))

import results as paper  # noqa: E402  (experiments/benchmark_pm20/results.py: collect, scoring, plots)

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 200)


def quiet(fn, *args, **kwargs):
    """Call ``fn`` without its console output (results.py prints its tables)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def show_md(path_or_text: str | Path) -> None:
    """Render a markdown file (or a markdown string) in the notebook."""
    p = Path(path_or_text)
    text = p.read_text() if p.suffix == ".md" and p.exists() else str(path_or_text)
    display(Markdown(text))


def label(row) -> str:
    """One-line label of a results.py Row: method, model."""
    return f"{row.method} · {row.model}"


def run_specs(specs: list[str], *, repeats: int | None = None, corpus: str | None = None) -> None:
    """Run experiment specs (paths relative to the project root) through the experiment harness.

    Same as ``experiment run`` on the CLI: runs are registered in ``extraction_run`` and LLM calls
    go through the cache. This costs API money and time (hours for pm_test23).
    """
    from peptide_extractor.experiments.runner import run_experiment
    from peptide_extractor.experiments.spec import load_spec

    for spec_path in specs:
        overrides = {"corpus": corpus} if corpus else None
        spec = load_spec(ROOT / spec_path, overrides)
        runs = run_experiment(spec, repeats=repeats)
        print(f"{spec.name}: runs {[r.run_identifier for r in runs]}")
