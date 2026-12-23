"""Score an extraction run against the golden dataset. Never calls an LLM.

Thin layer over the existing engines in ``golden_benchmark.py``:
- strict 1-to-1 (``match_golden_rows`` / ``compare_runs``)
- PeptideMiner protocol (``compare_runs_peptideminer``)
- per-paper diagnostics (``compare_runs_per_pmid``)
- audit-adjusted metrics, only when audits for the run already exist in the DB
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from sqlmodel import Session, select

from peptide_extractor.db.golden_disagreement_audit import GoldenDisagreementAudit
from peptide_extractor.db.peptide_entry import ExtractionMode, PeptideEntry
from peptide_extractor.experiments.spec import BenchmarkSettings
from peptide_extractor.golden_benchmark import (
    GoldenBenchmarkReport,
    PeptideMinerBenchmarkReport,
    compare_runs,
    compare_runs_peptideminer,
    compare_runs_per_pmid,
    compute_audit_adjusted_benchmark,
    condition_similarity,
    extract_detection_tokens,
    match_golden_rows,
    restrict_manual_to_llm_pmids,
)

SOURCES = ("prose", "table", "figure")

# Fields whose evidence tag decides where a condition row came from (first present wins).
_SOURCE_FIELDS = ("type", "peptide_concentration", "ph", "temperature", "solution", "sequence")

# Headline metrics, in display order: (key, label, higher_is_better)
HEADLINE_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("sequence_f1", "Sequence F1", True),
    ("assembling_recall", "Assembling R", True),
    ("none_recall", "None R", True),
    ("condition_precision", "Condition P", True),
    ("condition_f1", "Condition F1", True),
    ("strict_condition_f1", "Strict Cond F1", True),
    ("pm_avg_norm_accuracy", "PM categorical acc", True),
    ("pm_nonnull_avg_accuracy", "PM non-null acc", True),
    ("pm_mean_norm_mae", "PM mean norm MAE", False),
    ("pm_clamped_mean_norm_mae", "PM clamped MAE", False),
    ("pm_covered_ratio", "PM PMID coverage", True),
    ("field_jaccard_detection_method", "Detection Jaccard", True),
    ("recall_from_prose", "Recall via prose", True),
    ("recall_from_table", "Recall via table", True),
    ("recall_from_figure", "Recall via figure", True),
    ("adj_condition_f1", "Audit-adj Condition F1", True),
    ("adj_strict_condition_f1", "Adj Strict Cond F1", True),
)


@dataclass
class RunScore:
    metrics: dict[str, Any]
    per_pmid: list[dict[str, Any]]
    rows: list[dict[str, Any]]
    field_accuracy: dict[str, Optional[float]] = field(default_factory=dict)
    golden_report_text: str = ""


def classify_source(evidence_span: Optional[str]) -> str:
    """Return 'prose' | 'table' | 'figure' | 'unknown' from an entry's evidence_span JSON."""
    if not evidence_span:
        return "unknown"
    try:
        spans = json.loads(evidence_span)
    except (TypeError, ValueError):
        spans = {"_": evidence_span}
    if not isinstance(spans, dict):
        spans = {"_": str(spans)}
    ordered = [spans.get(f) for f in _SOURCE_FIELDS] + list(spans.values())
    for tag in ordered:
        if not tag:
            continue
        t = str(tag).lower()
        if re.search(r"(?<![a-z])fig(?:ure|\.)?(?![a-z])", t):
            return "figure"
        if re.search(r"(?<![a-z])table(?![a-z])", t):
            return "table"
        if re.search(r"(?<![a-z])(?:sec|p|s)-\d|\b(?:abstract|title)\b", t):
            return "prose"
    return "unknown"


def load_entries(
    session: Session,
    run_identifier: int,
    pmids: Optional[Sequence[str]] = None,
    manual_run_identifier: int = 0,
) -> tuple[list[PeptideEntry], list[PeptideEntry]]:
    m_stmt = select(PeptideEntry).where(
        PeptideEntry.run_identifier == manual_run_identifier,
        PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
    )
    l_stmt = select(PeptideEntry).where(
        PeptideEntry.run_identifier == run_identifier,
        PeptideEntry.extraction_mode == ExtractionMode.LLM,
    )
    if pmids is not None:
        m_stmt = m_stmt.where(PeptideEntry.pmid.in_(list(pmids)))  # type: ignore[union-attr]
        l_stmt = l_stmt.where(PeptideEntry.pmid.in_(list(pmids)))  # type: ignore[union-attr]
    manual = list(session.exec(m_stmt).all())
    llm = list(session.exec(l_stmt).all())
    if pmids is None:
        # No test set given: score the papers the run produced output for.
        manual = restrict_manual_to_llm_pmids(manual, llm)
    return manual, llm


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def _golden_metrics(rep: GoldenBenchmarkReport, prefix: str = "") -> dict[str, Any]:
    cond_recall = (
        rep.matched_condition_pairs / rep.manual_rows_scored
        if rep.manual_rows_scored
        else 0.0
    )
    return {
        f"{prefix}scored_pmids": rep.manual_pmids,
        f"{prefix}covered_pmids": rep.covered_pmids,  # scored PMIDs with any LLM output
        f"{prefix}manual_rows": rep.manual_rows_scored,
        f"{prefix}llm_rows": rep.llm_rows_total,
        f"{prefix}matched_rows": rep.matched_condition_pairs,
        f"{prefix}sequence_recall": rep.sequence_recall,
        f"{prefix}sequence_precision": rep.sequence_precision,
        f"{prefix}sequence_f1": rep.sequence_f1,
        f"{prefix}assembling_recall": rep.assembling_condition_recall,
        f"{prefix}none_recall": rep.none_condition_recall,
        f"{prefix}condition_precision": rep.condition_precision,
        f"{prefix}condition_recall": cond_recall,
        f"{prefix}condition_f1": _f1(rep.condition_precision, cond_recall),
    }


def _strict_golden_metrics(rep: GoldenBenchmarkReport, prefix: str = "") -> dict[str, Any]:
    cond_recall = (
        rep.matched_condition_pairs / rep.manual_rows_scored
        if rep.manual_rows_scored
        else 0.0
    )
    return {
        f"{prefix}strict_matched_rows": rep.matched_condition_pairs,
        f"{prefix}strict_condition_precision": rep.condition_precision,
        f"{prefix}strict_condition_recall": cond_recall,
        f"{prefix}strict_condition_f1": _f1(rep.condition_precision, cond_recall),
    }


def _pm_metrics(rep: Optional[PeptideMinerBenchmarkReport], prefix: str = "") -> dict[str, Any]:
    if rep is None:
        return {}
    maes = [
        st.normalized_mae for st in rep.numerical_stats.values() if st.normalized_mae is not None
    ]
    clamped_maes = [
        st.clamped_normalized_mae
        for st in rep.numerical_stats.values()
        if st.clamped_normalized_mae is not None
    ]
    return {
        f"{prefix}pm_avg_norm_accuracy": rep.average_categorical_normalized_accuracy,
        f"{prefix}pm_nonnull_avg_accuracy": rep.average_categorical_nonnull_accuracy,
        f"{prefix}pm_mean_norm_mae": statistics.fmean(maes) if maes else None,
        f"{prefix}pm_clamped_mean_norm_mae": (
            statistics.fmean(clamped_maes) if clamped_maes else None
        ),
        f"{prefix}pm_num_fields_evaluated": len(maes),
        f"{prefix}pm_covered_ratio": (
            rep.covered_pmids / rep.manual_pmids if rep.manual_pmids else 0.0
        ),
    }


def latest_audit_id(session: Session, run_identifier: int) -> Optional[int]:
    stmt = (
        select(GoldenDisagreementAudit.audit_run_identifier)
        .where(GoldenDisagreementAudit.llm_run_identifier == run_identifier)
        .order_by(GoldenDisagreementAudit.audit_run_identifier.desc())  # type: ignore[attr-defined]
    )
    return session.exec(stmt).first()


def score_entries(
    manual: Sequence[PeptideEntry],
    llm: Sequence[PeptideEntry],
    settings: BenchmarkSettings,
    audits: Optional[Sequence[GoldenDisagreementAudit]] = None,
) -> RunScore:
    """Compute headline metrics, per-paper diagnostics and row-level match outcomes."""
    kw = dict(
        apply_assumptions=settings.apply_assumptions,
        synthetic_sampling=settings.synthetic_sampling,
    )
    golden = compare_runs(manual, llm, min_similarity=settings.min_similarity, **kw)
    strict_golden = compare_runs(
        manual, llm, min_similarity=settings.min_similarity, require_identity=True, **kw
    )
    pm = compare_runs_peptideminer(manual, llm, **kw) if llm else None
    metrics: dict[str, Any] = {
        **_golden_metrics(golden),
        **_strict_golden_metrics(strict_golden),
        **_pm_metrics(pm),
    }

    # Row-level outcome + recall/precision by evidence source.
    match = match_golden_rows(manual, llm, min_similarity=settings.min_similarity, **kw)
    llm_source = {id(e): classify_source(e.evidence_span) for e in match.llm_entries}
    rows: list[dict[str, Any]] = []
    matched_by_source = {s: 0 for s in SOURCES + ("unknown",)}
    for m, l in match.pairs:
        src = llm_source[id(l)]
        matched_by_source[src] += 1
        rows.append(_row(m, l, src, condition_similarity(m, l)))
    for m in match.unmatched_manual:
        rows.append(_row(m, None, None, None))
    for l in match.unmatched_llm:
        rows.append(_row(None, l, llm_source[id(l)], None))

    covered_llm = [e for e in match.llm_entries if e.pmid in match.scored_pmids]
    llm_by_source = {s: 0 for s in SOURCES + ("unknown",)}
    for e in covered_llm:
        llm_by_source[llm_source[id(e)]] += 1
    n_manual = len(match.manual_covered)
    for s in SOURCES + ("unknown",):
        metrics[f"recall_from_{s}"] = matched_by_source[s] / n_manual if n_manual else 0.0
        metrics[f"precision_{s}"] = (
            matched_by_source[s] / llm_by_source[s] if llm_by_source[s] else None
        )
        metrics[f"llm_rows_{s}"] = llm_by_source[s]

    if audits:
        adj = compute_audit_adjusted_benchmark(
            manual, llm, audits, min_similarity=settings.min_similarity, **kw
        )
        adj_strict = compute_audit_adjusted_benchmark(
            manual,
            llm,
            audits,
            min_similarity=settings.min_similarity,
            include_peptideminer_protocol=False,
            require_identity=True,
            **kw,
        )
        metrics.update(_golden_metrics(adj.adjusted_golden, prefix="adj_"))
        metrics.update(_strict_golden_metrics(adj_strict.adjusted_golden, prefix="adj_"))
        metrics.update(_pm_metrics(adj.adjusted_peptideminer, prefix="adj_"))

    det_jaccards: list[float] = []
    for m, l in match.pairs:
        md = extract_detection_tokens(m.detection_method)
        ld = extract_detection_tokens(l.detection_method)
        if md and ld:
            det_jaccards.append(len(md & ld) / len(md | ld))
    metrics["field_jaccard_detection_method"] = (
        statistics.fmean(det_jaccards) if det_jaccards else None
    )

    per_pmid = [
        d.to_dict()
        for d in compare_runs_per_pmid(
            manual, llm, min_similarity=settings.min_similarity, **kw
        )
    ]
    field_accuracy = {
        f: (st.normalized_match / st.both_nonnull if st.both_nonnull else None)
        for f, st in golden.field_stats.items()
    }
    for f, acc in field_accuracy.items():
        metrics[f"field_norm_acc_{f}"] = acc

    return RunScore(
        metrics=metrics,
        per_pmid=per_pmid,
        rows=rows,
        field_accuracy=field_accuracy,
        golden_report_text=golden.format_report(),
    )


def _row(
    m: Optional[PeptideEntry],
    l: Optional[PeptideEntry],
    source: Optional[str],
    similarity: Optional[float],
) -> dict[str, Any]:
    ref = m or l
    assert ref is not None
    return {
        "pmid": ref.pmid,
        "sequence": (ref.sequence or "").upper(),
        "manual_id": m.id if m else None,
        "llm_id": l.id if l else None,
        "status": "matched" if (m and l) else ("missed" if m else "llm_only"),
        "is_none": ((ref.type or "").strip().lower() == "none"),
        "manual_type": m.type if m else None,
        "llm_type": l.type if l else None,
        "llm_source": source,
        "similarity": round(similarity, 4) if similarity is not None else None,
        "concentration": ref.peptide_concentration,
        "ph": ref.ph,
        "temperature": ref.temperature,
        "solution": ref.solution,
        "volume_ratio": ref.volume_ratio,
    }


def score_run(
    session: Session,
    run_identifier: int,
    pmids: Optional[Sequence[str]],
    settings: BenchmarkSettings,
    *,
    use_existing_audits: bool = True,
    audit_run_identifier: Optional[int] = None,
) -> RunScore:
    """Load a run from the DB and score it; audit-adjusted metrics only if audits already exist.

    ``audit_run_identifier`` pins which audit run to apply (default: the latest one of the run).
    """
    manual, llm = load_entries(session, run_identifier, pmids)
    audits: list[GoldenDisagreementAudit] = []
    if use_existing_audits:
        audit_id = audit_run_identifier or latest_audit_id(session, run_identifier)
        if audit_id is not None:
            stmt = select(GoldenDisagreementAudit).where(
                GoldenDisagreementAudit.llm_run_identifier == run_identifier,
                GoldenDisagreementAudit.audit_run_identifier == audit_id,
            )
            if pmids is not None:
                stmt = stmt.where(GoldenDisagreementAudit.pmid.in_(list(pmids)))  # type: ignore[union-attr]
            audits = list(session.exec(stmt).all())
    score = score_entries(manual, llm, settings, audits=audits or None)
    score.metrics["audit_run_identifier"] = (
        audits[0].audit_run_identifier if audits else None
    )
    return score
