"""Run, rescore, audit and register experiments; write standard outputs per run."""

from __future__ import annotations

import csv
import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import yaml
from sqlmodel import Session, select

from peptide_extractor.db.database import get_session_context, init_db
from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus
from peptide_extractor.db.peptide_entry import ExtractionMode, PeptideEntry
from peptide_extractor.experiments.corpora import guess_corpus_name, resolve_corpus
from peptide_extractor.experiments.preflight import check_golden_data
from peptide_extractor.experiments.runtime import (
    CacheMode,
    ExperimentRuntime,
    LLMCache,
    UsageTracker,
    activate_runtime,
)
from peptide_extractor.experiments.scoring import HEADLINE_METRICS, RunScore, score_run
from peptide_extractor.experiments.spec import BenchmarkSettings, ExperimentSpec
from peptide_extractor.utils import get_utc_now

if TYPE_CHECKING:
    from peptide_extractor.golden_auditor import AuditJudge

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"  # specs (in git)
OUTPUT_ROOT = PROJECT_ROOT / "data" / "experiments"  # outputs (data submodule)
CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "llm_cache.sqlite"
PRICES_PATH = EXPERIMENTS_DIR / "prices.yaml"
LOG_DIR = PROJECT_ROOT / "data" / "logs" / "experiments"  # gitignored in the data submodule


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _git_info() -> tuple[Optional[str], Optional[bool]]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
                cwd=PROJECT_ROOT,
                text=True,
            ).strip()
        )
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _git_src_diff() -> str:
    try:
        return subprocess.check_output(
            ["git", "diff", "HEAD", "--", "src"], cwd=PROJECT_ROOT, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return ""


def _load_prices(path: Path = PRICES_PATH) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    return (yaml.safe_load(path.read_text()) or {}).get("models", {}) or {}


def estimate_cost(usage: dict[str, Any], prices: dict[str, dict[str, float]]) -> Optional[float]:
    """USD cost from per-stage usage; None if any used model has no price entry."""
    total = 0.0
    for st in usage.values():
        if not st.get("calls"):
            continue
        models = st.get("models") or []
        price = prices.get(models[0]) if models else None
        if price is None:
            return None
        total += st.get("input_tokens", 0) / 1e6 * float(price.get("input_per_mtok", 0))
        total += st.get("output_tokens", 0) / 1e6 * float(price.get("output_per_mtok", 0))
    return total


def cost_by_phase(
    usage: dict[str, Any], prices: Optional[dict[str, dict[str, float]]] = None
) -> dict[str, Optional[float]]:
    """Split a run's usage into extraction and audit cost (USD).

    ``audit_run`` records its stages under ``audit:<judge model>:<stage>`` keys, so a run that was audited
    carries both phases in one ``usage_json``. ``cost_usd`` on the run covers extraction only
    (it is written before any audit), so audit cost has to be derived here. Keeping them apart
    matters for reporting: extraction is what a new paper costs, auditing is a one-off
    evaluation cost that production runs never pay.
    """
    prices = _load_prices() if prices is None else prices
    extraction = {k: v for k, v in usage.items() if not k.startswith("audit:")}
    audit = {k: v for k, v in usage.items() if k.startswith("audit:")}
    return {
        "extraction": estimate_cost(extraction, prices) if extraction else None,
        "audit": estimate_cost(audit, prices) if audit else None,
    }


def _new_run_identifier(session: Session) -> int:
    rid = int(time.time())
    while (
        session.get(ExtractionRun, rid) is not None
        or session.exec(select(PeptideEntry.id).where(PeptideEntry.run_identifier == rid)).first()
        is not None
    ):
        rid += 1
    return rid


def run_output_dir(run: ExtractionRun) -> Path:
    return OUTPUT_ROOT / run.experiment_name / str(run.run_identifier)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _store_score(session: Session, run: ExtractionRun, score: RunScore, settings: BenchmarkSettings) -> None:
    out = run_output_dir(run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps({"benchmark": settings.model_dump(), "metrics": score.metrics}, indent=2, default=str)
    )
    _write_csv(out / "per_pmid.csv", score.per_pmid)
    _write_csv(out / "rows.csv", score.rows)
    (out / "report.txt").write_text(score.golden_report_text + "\n")
    if run.spec_json:
        (out / "spec.yaml").write_text(yaml.safe_dump(json.loads(run.spec_json), sort_keys=False))
    run.metrics_json = json.dumps(score.metrics, default=str)
    session.add(run)
    session.commit()


def export_results_csv(session: Session, path: Path = OUTPUT_ROOT / "results.csv") -> Path:
    """Regenerate the leaderboard CSV (one row per run) from the ExtractionRun table."""
    runs = session.exec(select(ExtractionRun).order_by(ExtractionRun.run_identifier)).all()  # type: ignore[arg-type]
    rows = []
    for r in runs:
        metrics = json.loads(r.metrics_json or "{}")
        n_papers = len(json.loads(r.pmids_json or "[]")) or None
        row: dict[str, Any] = {
            "experiment": r.experiment_name,
            "run_identifier": r.run_identifier,
            "repeat": r.repeat_index,
            "corpus": r.corpus,
            "status": r.status.value if r.status else None,
            "legacy": r.is_legacy,
            "started_at": r.started_at.isoformat() if r.started_at else None,
            "git_sha": r.git_sha,
            "git_dirty": r.git_dirty,
            "spec_hash": r.spec_hash,
        }
        for key, _, _ in HEADLINE_METRICS:
            v = metrics.get(key)
            row[key] = round(v, 4) if isinstance(v, float) else v
        row["scored_pmids"] = metrics.get("scored_pmids")
        row["covered_pmids"] = metrics.get("covered_pmids")
        row["adj_scored_pmids"] = metrics.get("adj_scored_pmids")
        row["pm_num_fields_evaluated"] = metrics.get("pm_num_fields_evaluated")
        row["audit_run_identifier"] = metrics.get("audit_run_identifier")
        row["llm_calls"] = r.n_llm_calls
        row["cache_hits"] = r.n_cache_hits
        row["tokens_in"] = r.tokens_in
        row["tokens_out"] = r.tokens_out
        row["cost_usd"] = round(r.cost_usd, 4) if r.cost_usd is not None else None
        row["cost_per_paper"] = (
            round(r.cost_usd / n_papers, 4) if (r.cost_usd is not None and n_papers) else None
        )
        row["notes"] = r.notes
        rows.append(row)
    _write_csv(path, rows)
    return path


def _build_extraction_kwargs(spec: ExperimentSpec) -> dict[str, Any]:
    kwargs = dict(spec.extraction)
    agentic_cfg = kwargs.get("agentic_config")
    if isinstance(agentic_cfg, dict):
        from peptide_extractor.agentic.schemas import AgenticExtractionConfig

        fields = AgenticExtractionConfig.model_fields
        base = {
            k: kwargs[k]
            for k in (
                "provider",
                "model_name",
                "table_provider",
                "table_model_name",
                "reviewer_provider",
                "reviewer_model_name",
                "max_refinement_rounds",
                "peptideminer_protocol",
                "hybrid_protocol",
                "max_retries",
                "retry_delay",
            )
            if k in kwargs and k in fields and kwargs[k] is not None
        }
        kwargs["agentic_config"] = AgenticExtractionConfig(**{**base, **agentic_cfg})
    return kwargs


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def run_experiment(
    spec: ExperimentSpec,
    *,
    repeats: Optional[int] = None,
    start_repeat: int = 0,
    cache_mode: Optional[CacheMode] = None,
    cache_path: Path = CACHE_PATH,
) -> list[ExtractionRun]:
    """Extract + score ``spec`` once per repeat; returns the registered runs."""
    from peptide_extractor.pipeline import run_peptide_extraction

    init_db()
    pmids = list(resolve_corpus(spec.corpus))
    with get_session_context() as s:
        # Fail before any LLM call / registered run if the corpus can't be scored.
        check_golden_data(s, pmids, spec.corpus)
    n_repeats = repeats or spec.repeats
    mode = cache_mode or spec.cache
    prices = _load_prices()
    sha, dirty = _git_info()
    src_diff = _git_src_diff() if dirty else ""
    if dirty:
        logger.warning("src/ has uncommitted changes; the run records git_dirty=True and saves src.diff.")
    cache = LLMCache(cache_path) if mode != CacheMode.OFF else None
    spec_json = json.dumps(spec.model_dump(mode="json"), default=str)
    runs: list[ExtractionRun] = []

    try:
        for rep in range(start_repeat, start_repeat + n_repeats):
            with get_session_context() as s:
                run = ExtractionRun(
                    run_identifier=_new_run_identifier(s),
                    experiment_name=spec.name,
                    spec_hash=spec.spec_hash,
                    spec_json=spec_json,
                    repeat_index=rep,
                    corpus=spec.corpus,
                    pmids_json=json.dumps(pmids),
                    git_sha=sha,
                    git_dirty=dirty,
                    notes=spec.notes,
                )
                s.add(run)
                s.commit()
                s.refresh(run)

            logger.info(
                f"[{spec.name}] repeat {rep} -> run_identifier={run.run_identifier} "
                f"({len(pmids)} papers, cache={mode.value})"
            )
            runtime = ExperimentRuntime(cache=cache, cache_mode=mode, sample_index=rep, usage=UsageTracker())
            status = ExtractionRunStatus.DONE
            failed: list[int] = []
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_handler = logging.FileHandler(LOG_DIR / f"{run.run_identifier}.log", encoding="utf-8")
            log_handler.setLevel(logging.INFO)
            log_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
            root_logger = logging.getLogger()
            prev_level = root_logger.level
            root_logger.addHandler(log_handler)
            if root_logger.level > logging.INFO or root_logger.level == logging.NOTSET:
                root_logger.setLevel(logging.INFO)
            try:
                with activate_runtime(runtime):
                    failed, _ = run_peptide_extraction(
                        run_identifier=run.run_identifier,
                        pmid=pmids,
                        **_build_extraction_kwargs(spec),
                    )
            except Exception:
                logger.exception(f"[{spec.name}] extraction failed for run {run.run_identifier}")
                status = ExtractionRunStatus.FAILED
            except KeyboardInterrupt:
                # Mark the run FAILED instead of leaving it RUNNING forever, then stop.
                _mark_run_failed(run.run_identifier, "interrupted by user")
                raise
            finally:
                root_logger.removeHandler(log_handler)
                root_logger.setLevel(prev_level)
                log_handler.close()

            usage = runtime.usage.to_dict()
            totals = runtime.usage.totals()
            with get_session_context() as s:
                run = s.get(ExtractionRun, run.run_identifier)  # type: ignore[assignment]
                assert run is not None
                run.usage_json = json.dumps(usage)
                run.n_llm_calls = totals.calls
                run.n_cache_hits = totals.cache_hits
                run.tokens_in = totals.input_tokens
                run.tokens_out = totals.output_tokens
                run.cost_usd = estimate_cost(usage, prices)
                run.failed_paper_ids_json = json.dumps(failed)
                run.finished_at = get_utc_now()
                run.status = status
                s.add(run)
                s.commit()
                if status == ExtractionRunStatus.DONE:
                    try:
                        score = score_run(s, run.run_identifier, pmids, spec.benchmark)
                        _store_score(s, run, score, spec.benchmark)
                    except Exception:
                        # The extraction is saved; don't lose the remaining repeats over scoring.
                        s.rollback()
                        logger.exception(
                            f"[{spec.name}] scoring failed for run {run.run_identifier}; "
                            f"fix and use `experiment rescore {run.run_identifier}`"
                        )
                    run_output_dir(run).mkdir(parents=True, exist_ok=True)
                    (run_output_dir(run) / "usage.json").write_text(json.dumps(usage, indent=2))
                    if dirty:
                        # Exact code state of a run made with uncommitted src/ changes.
                        (run_output_dir(run) / "src.diff").write_text(src_diff)
                export_results_csv(s)
                s.refresh(run)
                runs.append(run)

            if status == ExtractionRunStatus.DONE and spec.benchmark.audit:
                try:
                    audit_run(run.run_identifier, provider=spec.benchmark.audit_provider,
                              model_name=spec.benchmark.audit_model_name, cache_path=cache_path)
                except Exception:
                    logger.exception(
                        f"[{spec.name}] audit failed for run {run.run_identifier}; "
                        f"rerun with `experiment audit {run.run_identifier}`"
                    )
    finally:
        if cache is not None:
            cache.close()
    return runs


def _mark_run_failed(run_identifier: int, note: str) -> None:
    try:
        with get_session_context() as s:
            run = s.get(ExtractionRun, run_identifier)
            if run is not None and run.status == ExtractionRunStatus.RUNNING:
                run.status = ExtractionRunStatus.FAILED
                run.finished_at = get_utc_now()
                run.notes = f"{run.notes or ''} [{note}]".strip()
                s.add(run)
                s.commit()
    except Exception:
        logger.exception(f"Could not mark run {run_identifier} as failed")


def _settings_for(run: ExtractionRun) -> BenchmarkSettings:
    if run.spec_json:
        return BenchmarkSettings(**json.loads(run.spec_json).get("benchmark", {}))
    return BenchmarkSettings()


def rescore_run(run_identifier: int, settings: Optional[BenchmarkSettings] = None) -> ExtractionRun:
    """Recompute metrics/outputs for an existing run (no LLM calls; reuses existing audits)."""
    init_db()
    with get_session_context() as s:
        run = s.get(ExtractionRun, run_identifier)
        if run is None:
            raise KeyError(f"No ExtractionRun {run_identifier}; use register-legacy first.")
        resolved = settings or _settings_for(run)
        pmids = json.loads(run.pmids_json or "null")
        score = score_run(s, run_identifier, pmids, resolved)
        _store_score(s, run, score, resolved)
        export_results_csv(s)
        s.refresh(run)
        return run


def audit_run(
    run_identifier: int,
    *,
    provider: str = "google_genai",
    model_name: str = "gemini-3.5-flash-lite",
    force: bool = False,
    max_unmatched_per_pmid: Optional[int] = 10,
    pmids: Optional[Sequence[str]] = None,
    judge: Optional["AuditJudge"] = None,
    cache_path: Path = CACHE_PATH,
) -> ExtractionRun:
    """Run the golden disagreement audit (LLM calls) unless audits exist, then rescore.

    Existing audits in the DB are reused unless ``force=True``. Audit calls go through the
    LLM cache too, so re-auditing an unchanged run is free. ``pmids`` limits the audit to those
    papers of the run (e.g. the pm_test20 papers of a pm_test23 run). ``judge`` (e.g. from
    ``golden_auditor.load_judge``) replaces ``provider`` / ``model_name`` with full adjudicator
    settings; audits are reused only from the same adjudicator model.
    """
    from peptide_extractor.pipeline import run_audit_adjusted_benchmark

    init_db()
    with get_session_context() as s:
        run = s.get(ExtractionRun, run_identifier)
        if run is None:
            raise KeyError(f"No ExtractionRun {run_identifier}.")
        pmids = audit_pmids(json.loads(run.pmids_json or "null"), pmids)
        settings = _settings_for(run)
        pdf_backend = (
            (json.loads(run.spec_json or "{}").get("extraction") or {}).get("pdf_backend")
            or "grobid"
        )

    cache = LLMCache(cache_path)
    runtime = ExperimentRuntime(cache=cache, usage=UsageTracker())
    try:
        with activate_runtime(runtime):
            run_audit_adjusted_benchmark(
                run_identifier,
                pmids=pmids,
                run_audit_if_missing=True,
                force_reaudit=force,
                provider=provider,
                model_name=model_name,
                max_unmatched_per_pmid=max_unmatched_per_pmid,
                judge=judge,
                pdf_backend=pdf_backend,
                min_similarity=settings.min_similarity,
                synthetic_sampling=settings.synthetic_sampling,
            )
    finally:
        cache.close()

    with get_session_context() as s:
        run = s.get(ExtractionRun, run_identifier)
        assert run is not None
        usage = json.loads(run.usage_json or "{}")
        # Keyed by judge model too: a second judge must not overwrite the first one's usage.
        judge_model = judge.model_name if judge is not None else model_name
        for stage, st in runtime.usage.to_dict().items():
            usage[f"audit:{judge_model}:{stage}"] = st
        run.usage_json = json.dumps(usage)
        s.add(run)
        s.commit()
    return rescore_run(run_identifier, settings)


def audit_pmids(run_pmids: Optional[Sequence[str]], requested: Optional[Sequence[str]]) -> Optional[list[str]]:
    """Papers to audit: the run's papers, or the ``requested`` subset of them (in run order)."""
    if requested is None:
        return list(run_pmids) if run_pmids is not None else None
    wanted = set(requested)
    if run_pmids is None:
        return sorted(wanted)
    missing = wanted - set(run_pmids)
    if missing:
        raise ValueError(f"Papers not in the run: {', '.join(sorted(missing))}")
    return [p for p in run_pmids if p in wanted]


def register_legacy(
    run_identifier: int,
    name: str,
    *,
    notes: Optional[str] = None,
    corpus: Optional[str] = None,
    settings: Optional[BenchmarkSettings] = None,
) -> ExtractionRun:
    """Register an existing DB run (no spec, no LLM calls) and score it."""
    init_db()
    with get_session_context() as s:
        pmids_in_run = sorted(
            set(
                s.exec(
                    select(PeptideEntry.pmid).where(
                        PeptideEntry.run_identifier == run_identifier,
                        PeptideEntry.extraction_mode == ExtractionMode.LLM,
                    )
                ).all()
            )
            - {None}
        )
        if not pmids_in_run:
            raise KeyError(f"No LLM PeptideEntry rows for run_identifier={run_identifier}.")
        if corpus is None:
            # A known corpus that contains every paper of the run (papers with 0 rows are
            # then still counted as misses), else the run's own papers.
            corpus = guess_corpus_name(pmids_in_run)
            if corpus is None:
                from peptide_extractor.experiments.corpora import CORPORA

                for cname, members in CORPORA.items():
                    if set(pmids_in_run) <= set(members) and len(pmids_in_run) >= len(members) - 2:
                        corpus = cname
                        break
        pmids = list(resolve_corpus(corpus)) if corpus else pmids_in_run
        resolved = settings or BenchmarkSettings()

        run = s.get(ExtractionRun, run_identifier) or ExtractionRun(
            run_identifier=run_identifier, experiment_name=name
        )
        run.experiment_name = name
        run.is_legacy = True
        run.corpus = corpus or "custom"
        run.pmids_json = json.dumps(pmids)
        run.spec_json = json.dumps({"legacy": True, "benchmark": resolved.model_dump()})
        run.status = ExtractionRunStatus.DONE
        run.started_at = datetime.fromtimestamp(run_identifier, tz=timezone.utc)
        run.notes = notes
        s.add(run)
        s.commit()
        s.refresh(run)
        score = score_run(s, run_identifier, pmids, resolved)
        _store_score(s, run, score, resolved)
        export_results_csv(s)
        s.refresh(run)
        return run


def register_legacy_from_file(path: Path) -> list[ExtractionRun]:
    entries = (yaml.safe_load(path.read_text()) or {}).get("runs", [])
    return [
        register_legacy(
            int(e["run_identifier"]), e["name"], notes=e.get("notes"), corpus=e.get("corpus")
        )
        for e in entries
    ]
