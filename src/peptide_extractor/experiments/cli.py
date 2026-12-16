"""`experiment` command group: run | list | diff | plot | rescore | audit | register-legacy.

Usage: ``uv run python -m peptide_extractor.cli experiment <command> ...``
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click

from peptide_extractor.experiments.runtime import CacheMode

DEFAULT_PLOT_OPS = (
    "golden_benchmark_summary",
    "per_paper_recall_grid",
    "peptideminer_categorical_accuracy",
)


def _setup_logging(level: str = "INFO") -> None:
    lvl = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=lvl, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", force=True)
    for h in logging.getLogger().handlers:
        h.setLevel(lvl)  # console keeps this level; per-run log files capture INFO


@click.group(name="experiment")
def experiment() -> None:
    """Run and compare extraction experiments (see docs/project_notes/experiment_harness.md)."""


@experiment.command(name="run")
@click.argument("spec_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--repeats", type=int, default=None, help="Override the spec's repeat count.")
@click.option("--start-repeat", type=int, default=0, show_default=True,
              help="First repeat index (e.g. 1 to add repeats to an experiment that has repeat 0).")
@click.option("--corpus", default=None, help="Override corpus (name or comma-separated PMIDs).")
@click.option("--cache", "cache_mode", type=click.Choice([m.value for m in CacheMode]), default=None)
@click.option("--log-level", default="INFO", show_default=True)
def run_cmd(spec_path, repeats, start_repeat, corpus, cache_mode, log_level):
    """Extract + score SPEC_PATH; registers each repeat and updates data/experiments/results.csv."""
    from peptide_extractor.experiments.runner import run_experiment
    from peptide_extractor.experiments.spec import load_spec
    from peptide_extractor.experiments.compare import format_leaderboard
    from peptide_extractor.db.database import get_session_context

    _setup_logging(log_level)
    spec = load_spec(spec_path, overrides={"corpus": corpus})
    if corpus and corpus != load_spec(spec_path).corpus:
        # Keep runs on a different corpus out of the main experiment's statistics.
        spec.name = f"{spec.name}@{corpus}"
    from peptide_extractor.experiments.preflight import GoldenDataMissing

    try:
        runs = run_experiment(
            spec,
            repeats=repeats,
            start_repeat=start_repeat,
            cache_mode=CacheMode(cache_mode) if cache_mode else None,
        )
    except GoldenDataMissing as e:
        raise click.ClickException(str(e)) from None
    for r in runs:
        calls = f"{r.n_llm_calls} calls ({r.n_cache_hits} cached)"
        click.echo(f"run {r.run_identifier} [{spec.name} #{r.repeat_index}] {r.status.value}: {calls}")
    with get_session_context() as s:
        click.echo("\n" + format_leaderboard(s, name_glob=spec.name))


@experiment.command(name="list")
@click.option("--corpus", default=None)
@click.option("--name", "name_glob", default=None, help="Glob on experiment name, e.g. 'figure_*'.")
def list_cmd(corpus, name_glob):
    """Leaderboard: one line per experiment, mean (min–max) over repeats."""
    from peptide_extractor.db.database import get_session_context, init_db
    from peptide_extractor.experiments.compare import format_leaderboard

    init_db()
    with get_session_context() as s:
        click.echo(format_leaderboard(s, corpus=corpus, name_glob=name_glob))


@experiment.command(name="diff")
@click.argument("a")
@click.argument("b")
@click.option("--rows", "show_rows", is_flag=True, help="List the individual golden rows gained/lost.")
@click.option("--pmid", default=None, help="Restrict gained/lost rows to one paper.")
@click.option("--max-rows", default=40, show_default=True)
def diff_cmd(a, b, show_rows, pmid, max_rows):
    """Compare A and B (experiment name, name#repeat, or run id)."""
    from peptide_extractor.db.database import get_session_context, init_db
    from peptide_extractor.experiments.compare import format_diff

    init_db()
    with get_session_context() as s:
        click.echo(format_diff(s, a, b, show_rows=show_rows, pmid=pmid, max_rows=max_rows))


@experiment.command(name="plot")
@click.argument("selectors", nargs=-1, required=True)
@click.option("--ops", default=",".join(DEFAULT_PLOT_OPS), show_default=True,
              help="Comma-separated VisualizationOperation names.")
@click.option("--audit", "audit_overlay", is_flag=True,
              help="Overlay audit-adjusted scores (uses existing audits only).")
@click.option("--baselines", is_flag=True, help="Include published PeptideMiner GPT-3.5 baselines.")
@click.option("--out", "output_dir", type=click.Path(file_okay=False), default=None)
def plot_cmd(selectors, ops, audit_overlay, baselines, output_dir):
    """Draw the existing benchmark diagrams for one or more experiments (no LLM calls)."""
    from peptide_extractor.db.database import get_session_context, init_db
    from peptide_extractor.experiments.compare import plot_selectors
    from peptide_extractor.experiments.runner import OUTPUT_ROOT
    from peptide_extractor.pipeline import run_visualization

    _setup_logging("INFO")
    init_db()
    with get_session_context() as s:
        ids, labels, pmids = plot_selectors(s, selectors)
    target = Path(output_dir) if output_dir else (
        OUTPUT_ROOT / "_plots" / f"{'__vs__'.join(sel.replace('#', '-') for sel in selectors)}_{int(time.time())}"
    )
    plot_kwargs: dict = {"run_labels": labels}
    op_list = [o.strip() for o in ops.split(",") if o.strip()]
    if audit_overlay:
        plot_kwargs["overlay_audit_adjustments"] = True
    if baselines:
        plot_kwargs["include_paper_baselines"] = True
    results, _ = run_visualization(
        op_list,
        "peptide_entry",
        run_identifier=[0, *ids],
        pmid=pmids,
        output_dir=target,
        plot_kwargs=plot_kwargs,
    )
    (target / "selection.json").write_text(json.dumps(
        {"selectors": list(selectors), "run_identifiers": ids, "ops": op_list}, indent=2))
    for op, res in results.items():
        click.echo(f"{op.value}: {res.output_path}")


@experiment.command(name="rescore")
@click.argument("selector")
def rescore_cmd(selector):
    """Recompute metrics/outputs for runs (no LLM calls; picks up audits already in the DB)."""
    from peptide_extractor.db.database import get_session_context, init_db
    from peptide_extractor.experiments.compare import select_runs
    from peptide_extractor.experiments.runner import rescore_run

    init_db()
    with get_session_context() as s:
        ids = [r.run_identifier for r in select_runs(s, selector).runs]
    for rid in ids:
        rescore_run(rid)
        click.echo(f"rescored {rid}")


@experiment.command(name="audit")
@click.argument("selector")
@click.option("--provider", default="google_genai", show_default=True)
@click.option("--model", "model_name", default="gemini-3.5-flash-lite", show_default=True)
@click.option("--force", is_flag=True, help="Re-audit even if audits exist for the run.")
@click.option("--max-unmatched", "max_unmatched", default=10, show_default=True,
              help="Unmatched LLM rows audited per paper; 0 = all of them (needed for an unbiased "
                   "precision adjustment: the cap under-samples exactly the papers with most extra rows).")
@click.option("--corpus", default=None,
              help="Audit only these papers of each run (corpus name or comma-separated PMIDs), e.g. "
                   "pm_test20 for a pm_test23 run. Default: all papers of the run.")
@click.option("--judge", "judge_file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="YAML with the full adjudicator settings (golden_auditor.AuditJudge), e.g. a local "
                   "Ollama model with sampling, loop guard and fallback. Overrides --provider/--model.")
def audit_cmd(selector, provider, model_name, force, max_unmatched, corpus, judge_file):
    """Audit golden disagreements (LLM calls; existing audits reused unless --force), then rescore."""
    from peptide_extractor.db.database import get_session_context, init_db
    from peptide_extractor.experiments.compare import select_runs
    from peptide_extractor.experiments.corpora import resolve_corpus
    from peptide_extractor.experiments.runner import audit_run

    from peptide_extractor.golden_auditor import load_judge

    pmids = resolve_corpus(corpus) if corpus else None
    judge = load_judge(judge_file) if judge_file else None
    _setup_logging("INFO")
    init_db()
    with get_session_context() as s:
        ids = [r.run_identifier for r in select_runs(s, selector).runs]
    for rid in ids:
        audit_run(rid, provider=provider, model_name=model_name, force=force,
                  max_unmatched_per_pmid=max_unmatched or None, pmids=pmids, judge=judge)
        click.echo(f"audited + rescored {rid}")


@experiment.command(name="register-legacy")
@click.argument("run_identifier", type=int, required=False)
@click.option("--name", default=None)
@click.option("--notes", default=None)
@click.option("--corpus", default=None)
@click.option("--from-file", "from_file", type=click.Path(exists=True, dir_okay=False), default=None,
              help="YAML with a `runs:` list (see experiments/legacy_runs.yaml).")
def register_legacy_cmd(run_identifier, name, notes, corpus, from_file):
    """Import runs made before the harness (scores from DB rows; no LLM calls)."""
    from peptide_extractor.experiments.runner import register_legacy, register_legacy_from_file

    if from_file:
        runs = register_legacy_from_file(Path(from_file))
    elif run_identifier is not None and name:
        runs = [register_legacy(run_identifier, name, notes=notes, corpus=corpus)]
    else:
        raise click.UsageError("Give RUN_IDENTIFIER and --name, or --from-file.")
    for r in runs:
        click.echo(f"registered {r.run_identifier} as {r.experiment_name} (corpus={r.corpus})")
