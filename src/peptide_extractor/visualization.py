"""Unified visualization framework for peptide_extractor results.

Provides individual plotting functions for PeptideEntry, ExtractionEvaluation,
PaperRelevance, and PaperMetadata records, plus a single unified `visualize()`
interface that validates (model, operation) compatibility, fetches records via
`get_records(**db_kwargs)`, and renders/saves the requested diagrams.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sqlmodel import Session, SQLModel

from peptide_extractor.golden_benchmark import restrict_manual_to_llm_pmids
from peptide_extractor.db.database import _resolve_model, get_records
from peptide_extractor.db.extraction_evaluation import ExtractionEvaluation
from peptide_extractor.db.paper_metadata import PaperMetadata
from peptide_extractor.db.paper_relevance import PaperRelevance
from peptide_extractor.db.peptide_entry import PeptideEntry

logger = logging.getLogger(__name__)


class VisualizationCompatibilityError(ValueError):
    """Raised when a visualization operation is incompatible with the target data type."""


class VisualizationOperation(str, Enum):
    """Supported visualization operations across pipeline result tables."""

    # PeptideEntry operations
    PEPTIDE_COLUMN_COMPLETION = "peptide_column_completion"
    PEPTIDE_LENGTH_DISTRIBUTION = "peptide_length_distribution"
    EXTRACTIONS_PER_PAPER = "extractions_per_paper"
    PEPTIDE_MORPHOLOGY_DISTRIBUTION = "peptide_morphology_distribution"
    PEPTIDE_RUN_COMPARISON = "peptide_run_comparison"
    PEPTIDEMINER_CATEGORICAL_ACCURACY = "peptideminer_categorical_accuracy"
    PEPTIDEMINER_NUMERICAL_MAE = "peptideminer_numerical_mae"
    GOLDEN_BENCHMARK_SUMMARY = "golden_benchmark_summary"
    PER_PAPER_BENCHMARK_BREAKDOWN = "per_paper_benchmark_breakdown"
    PER_PAPER_CATEGORICAL_GRID = "per_paper_categorical_grid"
    PER_PAPER_RECALL_GRID = "per_paper_recall_grid"
    PER_PAPER_NUMERICAL_MAE_GRID = "per_paper_numerical_mae_grid"

    # ExtractionEvaluation operations
    EVALUATION_BOXPLOT = "evaluation_boxplot"
    EVALUATION_SUMMARY_RANGE = "evaluation_summary_range"
    EVALUATION_DISTRIBUTION = "evaluation_distribution"

    # PaperRelevance operations
    RELEVANCE_CONFIDENCE_HIST = "relevance_confidence_hist"
    RELEVANCE_OUTCOME_COUNTS = "relevance_outcome_counts"

    # PaperMetadata operations
    PAPER_STATUS_COUNTS = "paper_status_counts"


@dataclass(frozen=True)
class VisualizationSpec:
    """Metadata and handler binding for a visualization operation."""

    operation: VisualizationOperation
    supported_models: Tuple[Type[SQLModel], ...]
    handler: Callable[..., Figure]
    default_filename: str
    description: str


@dataclass
class VisualizationResult:
    """Output container for a single rendered visualization."""

    operation: VisualizationOperation
    model_name: str
    record_count: int
    figure: Figure
    output_path: Optional[Path] = None


# Default PeptideEntry columns inspected for completion rate
DEFAULT_PEPTIDE_COMPLETION_COLUMNS: Tuple[str, ...] = (
    "sequence",
    "length",
    "type",
    "n_terminal",
    "c_terminal",
    "temperature",
    "ph",
    "peptide_concentration",
    "solution",
    "solvent",
    "volume_ratio",
    "incubation_period",
    "peptide_conjugate_mixture",
    "conjugate_partner",
    "linear_cyclic",
    "chirality",
    "detection_method",
    "preparation_protocol",
    "evidence_span",
)

DEFAULT_EVALUATION_METRICS: Tuple[str, ...] = (
    "groundness_rate",
    "faithfulness_rate",
    "completeness_rate",
)


# ---------------------------------------------------------------------------
# Data conversion & validation helpers
# ---------------------------------------------------------------------------


def _serialize_value(val: Any) -> Any:
    if isinstance(val, Enum):
        return val.value
    return val


def records_to_dataframe(records: Sequence[SQLModel]) -> pd.DataFrame:
    """Convert a sequence of SQLModel instances into a cleaned pandas DataFrame."""
    if not records:
        return pd.DataFrame()

    rows = []
    for rec in records:
        raw = rec.model_dump()
        rows.append({k: _serialize_value(v) for k, v in raw.items()})

    df = pd.DataFrame(rows)
    return df.replace(r"^\s*$", np.nan, regex=True)


def resolve_operation(
    operation: Union[VisualizationOperation, str],
) -> VisualizationOperation:
    """Resolve an enum or string name to a VisualizationOperation."""
    if isinstance(operation, VisualizationOperation):
        return operation
    if isinstance(operation, str):
        normalized = operation.strip().lower()
        try:
            return VisualizationOperation(normalized)
        except ValueError as exc:
            available = [op.value for op in VisualizationOperation]
            raise ValueError(
                f"Unknown visualization operation '{operation}'. "
                f"Available operations: {available}"
            ) from exc
    raise TypeError(
        f"Expected VisualizationOperation or str, got {type(operation).__name__}"
    )


def resolve_visualization_model(
    model: Union[Type[SQLModel], str],
) -> Type[SQLModel]:
    """Resolve a SQLModel class or table name string for visualization."""
    return _resolve_model(model)


def get_supported_operations(
    model: Optional[Union[Type[SQLModel], str]] = None,
) -> List[VisualizationOperation]:
    """Return all registered visualization operations, optionally filtered by model."""
    if model is None:
        return list(VISUALIZATION_REGISTRY.keys())
    resolved_model = resolve_visualization_model(model)
    return [
        op
        for op, spec in VISUALIZATION_REGISTRY.items()
        if resolved_model in spec.supported_models
    ]


def validate_operations_for_model(
    operations: Union[
        VisualizationOperation,
        str,
        Sequence[Union[VisualizationOperation, str]],
    ],
    model: Union[Type[SQLModel], str],
) -> List[VisualizationOperation]:
    """Normalize and validate that every requested operation supports `model`."""
    resolved_model = resolve_visualization_model(model)

    if isinstance(operations, (VisualizationOperation, str)):
        op_list = [operations]
    else:
        op_list = list(operations)

    if not op_list:
        raise ValueError("At least one visualization operation must be provided.")

    resolved_ops: List[VisualizationOperation] = []
    for op in op_list:
        resolved_op = resolve_operation(op)
        spec = VISUALIZATION_REGISTRY[resolved_op]
        if resolved_model not in spec.supported_models:
            supported_names = [m.__name__ for m in spec.supported_models]
            valid_for_model = [
                o.value for o in get_supported_operations(resolved_model)
            ]
            raise VisualizationCompatibilityError(
                f"Operation '{resolved_op.value}' is not compatible with data type "
                f"'{resolved_model.__name__}'. Supported data types for this operation: "
                f"{supported_names}. Valid operations for '{resolved_model.__name__}': "
                f"{valid_for_model}"
            )
        resolved_ops.append(resolved_op)

    return resolved_ops


# ---------------------------------------------------------------------------
# Individual plotting functions: PeptideEntry
# ---------------------------------------------------------------------------


def plot_peptide_column_completion(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    group_by: Optional[str] = None,
    figsize: Tuple[float, float] = (9, 6),
    title: Optional[str] = None,
) -> Figure:
    """Plot percentage of non-null/non-empty values across PeptideEntry columns."""
    cols = [c for c in (columns or DEFAULT_PEPTIDE_COMPLETION_COLUMNS) if c in df.columns]
    if not cols:
        raise ValueError("No valid peptide columns found in DataFrame to plot.")

    fig, ax = plt.subplots(figsize=figsize)

    if group_by and group_by in df.columns and df[group_by].nunique(dropna=True) > 1:
        grouped = (
            df.groupby(group_by, dropna=False)[cols]
            .apply(lambda g: g.notna().mean() * 100)
            .reset_index()
        )
        melted = grouped.melt(
            id_vars=[group_by], var_name="column", value_name="non_null_percentage"
        )
        melted[group_by] = melted[group_by].astype(str)
        sns.barplot(
            data=melted,
            x="non_null_percentage",
            y="column",
            hue=group_by,
            ax=ax,
        )
    else:
        completion_pct = (df[cols].notna().mean() * 100).reset_index()
        completion_pct.columns = ["column", "non_null_percentage"]
        sns.barplot(
            data=completion_pct,
            x="non_null_percentage",
            y="column",
            color="steelblue",
            ax=ax,
        )
        for p in ax.patches:
            width = p.get_width()
            ax.annotate(
                f"{width:.1f}%",
                (width, p.get_y() + p.get_height() / 2.0),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Completion Rate (%)")
    ax.set_ylabel("Columns")
    ax.set_title(title or "Percentage of Valid (Non-Empty / Non-Null) Data by Column")
    sns.despine(ax=ax, left=True, bottom=False)
    fig.tight_layout()
    return fig


def plot_peptide_length_distribution(
    df: pd.DataFrame,
    min_count: int = 1,
    figsize: Tuple[float, float] = (10, 5),
    title: Optional[str] = None,
) -> Figure:
    """Plot distribution of peptide sequence lengths."""
    if "length" not in df.columns:
        raise ValueError("Column 'length' not found in DataFrame.")

    clean = df.dropna(subset=["length"]).copy()
    counts = clean["length"].value_counts()
    valid_lengths = sorted(counts[counts >= min_count].index.tolist())
    if not valid_lengths:
        raise ValueError(
            f"No peptide lengths have at least {min_count} occurrences."
        )

    df_filtered = clean[clean["length"].isin(valid_lengths)]
    fig, ax = plt.subplots(figsize=figsize)
    sns.countplot(
        data=df_filtered,
        x="length",
        order=valid_lengths,
        color="steelblue",
        ax=ax,
    )
    ax.set_xlabel("Peptide Length (residues)")
    ax.set_ylabel("Count")
    ax.set_title(
        title
        or (
            f"Peptide Length Distribution (min_count={min_count})"
            if min_count > 1
            else "Peptide Length Distribution"
        )
    )
    if ax.containers:
        ax.bar_label(ax.containers[0], fontsize=8)
    fig.tight_layout()
    return fig


def plot_extractions_per_paper(
    df: pd.DataFrame,
    id_col: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Plot distribution of extracted PeptideEntry counts per paper."""
    col = id_col
    if col is None:
        if "pmid" in df.columns and df["pmid"].notna().any():
            col = "pmid"
        elif "paper_id" in df.columns:
            col = "paper_id"
        else:
            raise ValueError("Neither 'pmid' nor 'paper_id' found in DataFrame.")

    occurrences = df[col].dropna().value_counts()
    if occurrences.empty:
        raise ValueError(f"No non-null values found for '{col}'.")

    fig, ax = plt.subplots(figsize=figsize)
    sns.countplot(
        x=occurrences.values,
        color="steelblue",
        edgecolor="black",
        ax=ax,
    )
    ax.set_xlabel("Extraction count per paper")
    ax.set_ylabel("Number of papers")
    ax.set_title(title or f"Extractions per Paper ({col})")
    if ax.containers:
        ax.bar_label(ax.containers[0])
    fig.tight_layout()
    return fig


def plot_peptide_morphology_distribution(
    df: pd.DataFrame,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
) -> Figure:
    """Plot counts of nanostructure morphology outcomes (`type`)."""
    if "type" not in df.columns:
        raise ValueError("Column 'type' not found in DataFrame.")

    series = df["type"].fillna("missing").astype(str)
    order = series.value_counts().index.tolist()

    fig, ax = plt.subplots(figsize=figsize)
    sns.countplot(
        y=series,
        order=order,
        color="steelblue",
        ax=ax,
    )
    ax.set_xlabel("Count")
    ax.set_ylabel("Morphology Type")
    ax.set_title(title or "Peptide Self-Assembly Morphology Distribution")
    if ax.containers:
        ax.bar_label(ax.containers[0], padding=3)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig



def plot_peptide_run_comparison(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (12, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Compare extraction volume, unique papers, and mean completion across runs."""
    if "run_identifier" not in df.columns:
        raise ValueError("Column 'run_identifier' not found in DataFrame.")

    work = df.copy()
    work["run_label"] = work["run_identifier"].fillna("unknown").astype(str)
    cols = [c for c in (columns or DEFAULT_PEPTIDE_COMPLETION_COLUMNS) if c in work.columns]
    paper_col = "pmid" if "pmid" in work.columns and work["pmid"].notna().any() else "paper_id"

    summary_rows = []
    for run_val, grp in work.groupby("run_label", sort=True):
        mean_comp = float(grp[cols].notna().mean().mean() * 100) if cols else 0.0
        unique_papers = int(grp[paper_col].nunique(dropna=True)) if paper_col in grp.columns else 0
        summary_rows.append(
            {
                "run_identifier": run_val,
                "entries": len(grp),
                "unique_papers": unique_papers,
                "mean_completion_pct": mean_comp,
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    sns.barplot(data=summary_df, x="run_identifier", y="entries", color="steelblue", ax=axes[0])
    axes[0].set_title("Total Extracted Entries")
    axes[0].set_xlabel("Run Identifier")
    axes[0].set_ylabel("Entries")
    if axes[0].containers:
        axes[0].bar_label(axes[0].containers[0])

    sns.barplot(data=summary_df, x="run_identifier", y="unique_papers", color="teal", ax=axes[1])
    axes[1].set_title("Unique Papers")
    axes[1].set_xlabel("Run Identifier")
    axes[1].set_ylabel("Papers")
    if axes[1].containers:
        axes[1].bar_label(axes[1].containers[0])

    sns.barplot(
        data=summary_df, x="run_identifier", y="mean_completion_pct", color="slateblue", ax=axes[2]
    )
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Mean Field Completion (%)")
    axes[2].set_xlabel("Run Identifier")
    axes[2].set_ylabel("Completion (%)")
    if axes[2].containers:
        axes[2].bar_label(axes[2].containers[0], fmt="%.1f%%")

    for a in axes:
        a.tick_params(axis="x", rotation=20)

    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Individual plotting functions: PeptideMiner Paper Benchmark (Fig. 4c & 4d)
# ---------------------------------------------------------------------------


def _clean_df_val(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return val


def _df_to_peptide_entries(df: pd.DataFrame) -> List[PeptideEntry]:
    """Reconstruct lightweight PeptideEntry objects from a DataFrame."""
    from peptide_extractor.db.peptide_entry import ExtractionMode

    entries: List[PeptideEntry] = []
    for row in df.to_dict(orient="records"):
        mode_raw = _clean_df_val(row.get("extraction_mode"))
        mode = (
            ExtractionMode(str(mode_raw).lower())
            if mode_raw is not None
            else ExtractionMode.MANUAL
        )
        seq = str(_clean_df_val(row.get("sequence")) or "")
        raw_id = _clean_df_val(row.get("id"))
        raw_len = _clean_df_val(row.get("length"))
        raw_run = _clean_df_val(row.get("run_identifier"))
        entries.append(
            PeptideEntry(
                id=int(raw_id) if raw_id is not None else None,
                pmid=str(_clean_df_val(row.get("pmid")) or ""),
                sequence=seq,
                length=int(raw_len) if raw_len is not None else len(seq),
                type=_clean_df_val(row.get("type")),
                n_terminal=_clean_df_val(row.get("n_terminal")),
                c_terminal=_clean_df_val(row.get("c_terminal")),
                temperature=_clean_df_val(row.get("temperature")),
                ph=_clean_df_val(row.get("ph")),
                peptide_concentration=_clean_df_val(row.get("peptide_concentration")),
                solution=_clean_df_val(row.get("solution")),
                solvent=_clean_df_val(row.get("solvent")),
                volume_ratio=_clean_df_val(row.get("volume_ratio")),
                incubation_period=_clean_df_val(row.get("incubation_period")),
                peptide_conjugate_mixture=_clean_df_val(
                    row.get("peptide_conjugate_mixture")
                ),
                conjugate_partner=_clean_df_val(row.get("conjugate_partner")),
                linear_cyclic=_clean_df_val(row.get("linear_cyclic")),
                detection_method=_clean_df_val(row.get("detection_method")),
                extraction_mode=mode,
                model=_clean_df_val(row.get("model")),
                run_identifier=int(raw_run) if raw_run is not None else None,
            )
        )
    return entries


def _extract_manual_and_llm_runs(
    df: pd.DataFrame,
) -> Tuple[List[PeptideEntry], Dict[Any, List[PeptideEntry]]]:
    """Split a PeptideEntry DataFrame into manual golden entries and LLM entries by run."""
    from peptide_extractor.db.peptide_entry import ExtractionMode

    entries = _df_to_peptide_entries(df)
    manual = [e for e in entries if e.extraction_mode == ExtractionMode.MANUAL]
    if not manual:
        raise ValueError(
            "No manual golden-dataset PeptideEntry rows (extraction_mode='manual') "
            "found in DataFrame. Include run_identifier=0 in your query."
        )

    llm_by_run: Dict[Any, List[PeptideEntry]] = {}
    for e in entries:
        if e.extraction_mode == ExtractionMode.LLM:
            llm_by_run.setdefault(e.run_identifier, []).append(e)
    return manual, llm_by_run


def _resolve_run_audits(
    run_id: Any,
    manual_pmids: set[str],
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    session: Optional[Session] = None,
) -> List[Any]:
    """Load GoldenDisagreementAudit rows for ``run_id`` from ``audits_by_run`` or DB."""
    if audits_by_run is not None:
        raw_audits = list(audits_by_run.get(run_id, ()))
        if manual_pmids:
            return [a for a in raw_audits if getattr(a, "pmid", None) in manual_pmids]
        return raw_audits

    if run_id is None:
        return []

    from sqlmodel import select
    from peptide_extractor.db.database import get_session_context
    from peptide_extractor.db.golden_disagreement_audit import GoldenDisagreementAudit

    def _query(s: Session) -> List[Any]:
        latest_stmt = (
            select(GoldenDisagreementAudit.audit_run_identifier)
            .where(GoldenDisagreementAudit.llm_run_identifier == int(run_id))
            .order_by(GoldenDisagreementAudit.audit_run_identifier.desc())  # type: ignore[attr-defined]
        )
        latest_audit_id = s.exec(latest_stmt).first()
        if latest_audit_id is None:
            return []
        a_stmt = select(GoldenDisagreementAudit).where(
            GoldenDisagreementAudit.llm_run_identifier == int(run_id),
            GoldenDisagreementAudit.audit_run_identifier == latest_audit_id,
        )
        if manual_pmids:
            a_stmt = a_stmt.where(
                GoldenDisagreementAudit.pmid.in_(list(manual_pmids))  # type: ignore[union-attr]
            )
        return list(s.exec(a_stmt).all())

    if session is not None:
        return _query(session)
    with get_session_context() as s:
        return _query(s)


def _format_llm_run_label(
    run_id: Any,
    run_entries: Sequence[PeptideEntry],
    labels_map: Dict[Any, str],
    *,
    adjusted: bool = False,
) -> str:
    """Resolve display label for an LLM run, preserving custom ``run_labels``."""
    if run_id in labels_map:
        return labels_map[run_id]

    models = sorted({e.model for e in run_entries if e.model})
    if models and run_id is not None:
        label = f"{models[0]} (run {run_id})"
    elif models:
        label = models[0]
    elif run_id is not None:
        label = f"LLM (run {run_id})"
    else:
        label = "LLM"

    if adjusted and "adj" not in label.lower():
        label = f"{label} (Adj)"
    return label


def _build_peptideminer_reports_from_df(
    df: pd.DataFrame,
    *,
    include_paper_baselines: bool = True,
    paper_baselines: Optional[Sequence[str]] = None,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    session: Optional[Session] = None,
) -> Dict[str, Any]:
    """Compute PeptideMinerBenchmarkReport per LLM run (+ optional paper baselines)."""
    from peptide_extractor.golden_benchmark import (
        compare_runs_peptideminer,
        compute_audit_adjusted_benchmark,
        load_peptideminer_paper_baselines,
    )

    manual, llm_by_run = _extract_manual_and_llm_runs(df)
    all_manual = manual  # every manual row in df; each run is scored on its own papers
    manual_pmids = {e.pmid for e in manual if e.pmid}

    reports: Dict[str, Any] = {}
    if include_paper_baselines:
        allowed = set(paper_baselines) if paper_baselines is not None else None
        for base_label, base_entries in load_peptideminer_paper_baselines().items():
            if allowed is not None and base_label not in allowed:
                continue
            rep = compare_runs_peptideminer(manual, base_entries)
            if rep.llm_rows_evaluated > 0:
                reports[base_label] = rep

    labels_map = run_labels or {}
    for run_id, run_entries in llm_by_run.items():
        # No explicit test set in a plot: score each run on the papers it covered.
        manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
        run_audits: List[Any] = []
        if apply_audit_adjustments:
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )

        label = _format_llm_run_label(
            run_id,
            run_entries,
            labels_map,
            adjusted=bool(apply_audit_adjustments and run_audits),
        )
        if apply_audit_adjustments and run_audits:
            adj_res = compute_audit_adjusted_benchmark(
                manual,
                run_entries,
                run_audits,
                min_confidence=min_confidence,
                prefer_human_verdict=prefer_human_verdict,
                uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
                include_peptideminer_protocol=True,
            )
            reports[label] = (
                adj_res.adjusted_peptideminer
                if adj_res.adjusted_peptideminer is not None
                else compare_runs_peptideminer(manual, run_entries)
            )
        else:
            reports[label] = compare_runs_peptideminer(manual, run_entries)

    if not reports:
        raise ValueError(
            "No LLM runs or PeptideMiner paper baselines available to plot."
        )
    return reports


def plot_peptideminer_categorical_accuracy(
    df: pd.DataFrame,
    *,
    include_paper_baselines: bool = True,
    paper_baselines: Optional[Sequence[str]] = None,
    use_normalized: bool = True,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    overlay_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    reports: Optional[Dict[str, Any]] = None,
    figsize: Tuple[float, float] = (12.5, 5.8),
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot grouped bar chart of categorical feature extraction accuracy (PeptideMiner Fig. 4c).

    When ``overlay_audit_adjustments=True``, plots each method's raw accuracy as a solid bar
    and overlays the audit-adjusted gain as a lighter hatched cap on the same bar so raw vs.
    audit-adjusted performance can be read directly on one chart.

    Operation: ``VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY`` (model: ``PeptideEntry``).
    """
    if overlay_audit_adjustments and reports is None:
        raw_reports = _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=False,
            session=session,
        )
        adj_reports = _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=True,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            audits_by_run=audits_by_run,
            session=session,
        )

        model_names = list(raw_reports.keys())
        first_rep = next(iter(raw_reports.values()))
        categories = list(first_rep.categorical_stats.keys())
        n_cats = len(categories)
        n_models = len(model_names)

        palette = sns.color_palette("tab10", n_colors=max(n_models, 5))
        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(n_cats)
        group_width = 0.82
        bar_w = group_width / max(n_models, 1)

        legend_handles: List[Patch] = []
        for m_idx, model_label in enumerate(model_names):
            raw_rep = raw_reports[model_label]
            adj_rep = adj_reports.get(model_label, raw_rep)
            color = palette[m_idx]

            raw_avg = (
                raw_rep.average_categorical_normalized_accuracy
                if use_normalized
                else raw_rep.average_categorical_exact_accuracy
            ) * 100.0
            adj_avg = (
                adj_rep.average_categorical_normalized_accuracy
                if use_normalized
                else adj_rep.average_categorical_exact_accuracy
            ) * 100.0
            has_diff = abs(adj_avg - raw_avg) >= 0.05

            leg_label = (
                f"{model_label} (raw {raw_avg:.1f}% → adj {adj_avg:.1f}%)"
                if has_diff
                else f"{model_label} (avg {raw_avg:.1f}%)"
            )
            legend_handles.append(Patch(facecolor=color, edgecolor="none", label=leg_label))

            offsets = x - group_width / 2 + (m_idx + 0.5) * bar_w
            for c_idx, cat in enumerate(categories):
                r_st = raw_rep.categorical_stats[cat]
                a_st = adj_rep.categorical_stats[cat]
                r_val = (r_st.normalized_accuracy if use_normalized else r_st.exact_accuracy) * 100.0
                a_val = (a_st.normalized_accuracy if use_normalized else a_st.exact_accuracy) * 100.0
                pos = offsets[c_idx]

                # Solid bar for raw accuracy
                ax.bar(pos, r_val, width=bar_w * 0.94, color=color, edgecolor="white", linewidth=0.5, zorder=3)

                if a_val > r_val + 0.4:
                    # Hatched translucent cap for audit-adjusted gain
                    ax.bar(
                        pos,
                        a_val - r_val,
                        bottom=r_val,
                        width=bar_w * 0.94,
                        color=color,
                        alpha=0.38,
                        edgecolor=color,
                        linewidth=0.8,
                        hatch="///",
                        zorder=3,
                    )
                    # Top label: audit-adjusted value
                    ax.text(
                        pos,
                        a_val + 1.2,
                        f"{a_val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#111111",
                    )
                    # Inside label: raw value if bar is tall enough
                    if r_val >= 20.0:
                        ax.text(
                            pos,
                            r_val - 2.2,
                            f"{r_val:.0f}",
                            ha="center",
                            va="top",
                            fontsize=7.0,
                            color="white",
                            fontweight="bold",
                        )
                elif a_val < r_val - 0.4:
                    # Rare decrease: show horizontal marker at adjusted value
                    ax.plot(
                        [pos - bar_w * 0.42, pos + bar_w * 0.42],
                        [a_val, a_val],
                        color="#111111",
                        linewidth=1.5,
                        zorder=4,
                    )
                    ax.text(
                        pos,
                        r_val + 1.2,
                        f"{a_val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color="#111111",
                    )
                else:
                    ax.text(
                        pos,
                        r_val + 1.2,
                        f"{r_val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        color="#222222",
                    )

        legend_handles.append(
            Patch(
                facecolor="#888888",
                alpha=0.38,
                edgecolor="#444444",
                hatch="///",
                label="Hatched cap = Audit-Adjusted gain (top = adj, inside = raw)",
            )
        )

        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=20, ha="right")
        ax.set_ylim(0, 114)
        ax.set_xlabel("Category")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)

        legend_cols = 2
        legend_rows = (len(legend_handles) + legend_cols - 1) // legend_cols
        title_pad = 16 + legend_rows * 15
        default_title = (
            "Categorical Feature Extraction Accuracy: Raw vs. Audit-Adjusted (PeptideMiner Protocol)"
            if use_normalized
            else "Categorical Exact Accuracy: Raw vs. Audit-Adjusted (PeptideMiner Protocol)"
        )
        ax.set_title(title or default_title, pad=title_pad)
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=legend_cols,
            frameon=True,
            fontsize=8,
        )
        sns.despine(ax=ax)
        fig.tight_layout()
        return fig

    resolved_reports = (
        reports
        if reports is not None
        else _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=apply_audit_adjustments,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            audits_by_run=audits_by_run,
            session=session,
        )
    )

    rows = []
    for model_label, rep in resolved_reports.items():
        avg_acc = (
            rep.average_categorical_normalized_accuracy
            if use_normalized
            else rep.average_categorical_exact_accuracy
        )
        legend_label = f"{model_label} (avg {avg_acc * 100:.1f}%)"
        for field_name, st in rep.categorical_stats.items():
            acc = (st.normalized_accuracy if use_normalized else st.exact_accuracy) * 100.0
            rows.append(
                {
                    "Category": field_name,
                    "Accuracy (%)": acc,
                    "Model": legend_label,
                }
            )

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=plot_df,
        x="Category",
        y="Accuracy (%)",
        hue="Model",
        ax=ax,
    )
    ax.set_ylim(0, 112)
    ax.set_xlabel("Category")
    ax.set_ylabel("Accuracy (%)")
    n_models = len(resolved_reports)
    legend_cols = 3 if n_models >= 5 else (2 if n_models > 3 else min(3, n_models))
    legend_rows = (n_models + legend_cols - 1) // legend_cols
    title_pad = 16 + legend_rows * 15
    default_title = (
        "Categorical Feature Extraction Accuracy (PeptideMiner Protocol)"
        if use_normalized
        else "Categorical Feature Extraction Exact Accuracy (PeptideMiner Protocol)"
    )
    if apply_audit_adjustments:
        default_title = f"{default_title} (Audit-Adjusted)"
    ax.set_title(title or default_title, pad=title_pad)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=8, padding=2)
    ax.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=legend_cols,
        frameon=True,
        fontsize=8,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig



def plot_peptideminer_numerical_mae(
    df: pd.DataFrame,
    *,
    include_paper_baselines: bool = True,
    paper_baselines: Optional[Sequence[str]] = None,
    normalized: bool = True,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    overlay_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    reports: Optional[Dict[str, Any]] = None,
    figsize: Tuple[float, float] = (12.0, 5.6),
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot numerical extraction MAE (PeptideMiner Fig. 4d).

    When ``overlay_audit_adjustments=True``, plots a grouped bar chart comparing Raw vs.
    Audit-Adjusted Mean MAE on the same bars (solid lower bar = Audit-Adjusted MAE, hatched
    upper cap = error removed by audit adjustment up to Raw MAE; lower is better).

    Operation: ``VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE`` (model: ``PeptideEntry``).
    """
    if overlay_audit_adjustments and reports is None:
        raw_reports = _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=False,
            session=session,
        )
        adj_reports = _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=True,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            audits_by_run=audits_by_run,
            session=session,
        )

        model_names = list(raw_reports.keys())
        first_rep = next(iter(raw_reports.values()))
        categories = list(first_rep.numerical_stats.keys())
        n_cats = len(categories)
        n_models = len(model_names)

        palette = sns.color_palette("tab10", n_colors=max(n_models, 5))
        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(n_cats)
        group_width = 0.82
        bar_w = group_width / max(n_models, 1)

        max_y = 0.0
        legend_handles: List[Patch] = []
        for m_idx, model_label in enumerate(model_names):
            raw_rep = raw_reports[model_label]
            adj_rep = adj_reports.get(model_label, raw_rep)
            color = palette[m_idx]

            def _mean_mae(rep_obj: Any) -> float:
                vals = [
                    (st.normalized_mae if normalized else st.raw_mae)
                    for st in rep_obj.numerical_stats.values()
                ]
                valid = [float(v) for v in vals if v is not None]
                return sum(valid) / len(valid) if valid else 0.0

            raw_avg = _mean_mae(raw_rep)
            adj_avg = _mean_mae(adj_rep)
            has_diff = abs(adj_avg - raw_avg) >= 0.0005
            leg_label = (
                f"{model_label} (raw {raw_avg:.3f} → adj {adj_avg:.3f})"
                if has_diff
                else f"{model_label} (avg {raw_avg:.3f})"
            )
            legend_handles.append(Patch(facecolor=color, edgecolor="none", label=leg_label))

            offsets = x - group_width / 2 + (m_idx + 0.5) * bar_w
            for c_idx, cat in enumerate(categories):
                r_st = raw_rep.numerical_stats[cat]
                a_st = adj_rep.numerical_stats[cat]
                r_raw = r_st.normalized_mae if normalized else r_st.raw_mae
                a_raw = a_st.normalized_mae if normalized else a_st.raw_mae
                r_val = float(r_raw) if r_raw is not None else 0.0
                a_val = float(a_raw) if a_raw is not None else 0.0
                pos = offsets[c_idx]
                max_y = max(max_y, r_val, a_val)

                if r_val > a_val + 0.001:
                    # Audit-adjusted reduced MAE: solid = adj (lower), hatched cap = raw - adj
                    ax.bar(pos, a_val, width=bar_w * 0.94, color=color, edgecolor="white", linewidth=0.5, zorder=3)
                    ax.bar(
                        pos,
                        r_val - a_val,
                        bottom=a_val,
                        width=bar_w * 0.94,
                        color=color,
                        alpha=0.35,
                        edgecolor=color,
                        linewidth=0.8,
                        hatch="///",
                        zorder=3,
                    )
                    ax.text(
                        pos,
                        r_val + 0.006,
                        f"{r_val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        color="#555555",
                    )
                    if a_val >= 0.035:
                        ax.text(
                            pos,
                            a_val - 0.005,
                            f"{a_val:.3f}",
                            ha="center",
                            va="top",
                            fontsize=7.0,
                            color="white",
                            fontweight="bold",
                        )
                    else:
                        ax.text(
                            pos,
                            a_val + 0.003,
                            f"{a_val:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            color="#111111",
                            fontweight="bold",
                        )
                elif a_val > r_val + 0.001:
                    # Rare increase after audit: solid = raw, hatched = increase
                    ax.bar(pos, r_val, width=bar_w * 0.94, color=color, edgecolor="white", linewidth=0.5, zorder=3)
                    ax.bar(
                        pos,
                        a_val - r_val,
                        bottom=r_val,
                        width=bar_w * 0.94,
                        color=color,
                        alpha=0.35,
                        edgecolor="#111111",
                        linewidth=0.8,
                        hatch="xxx",
                        zorder=3,
                    )
                    ax.text(pos, a_val + 0.006, f"{a_val:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111111")
                else:
                    ax.bar(pos, r_val, width=bar_w * 0.94, color=color, edgecolor="white", linewidth=0.5, zorder=3)
                    ax.text(pos, r_val + 0.006, f"{r_val:.3f}", ha="center", va="bottom", fontsize=7.2, color="#222222")

        legend_handles.append(
            Patch(
                facecolor="#888888",
                alpha=0.35,
                edgecolor="#444444",
                hatch="///",
                label="Hatched cap = MAE reduction after audit (solid = adj, top = raw)",
            )
        )

        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=15, ha="right")
        ax.set_ylim(0, max(0.25, max_y * 1.24))
        ax.set_xlabel("Category")
        ax.set_ylabel("Mean Normalized MAE [0–1] (Lower = Better)" if normalized else "Mean Raw MAE (Lower = Better)")
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)

        legend_cols = 2
        legend_rows = (len(legend_handles) + legend_cols - 1) // legend_cols
        title_pad = 16 + legend_rows * 15
        default_title = (
            "Numerical Feature Extraction Normalized MAE: Raw vs. Audit-Adjusted (Lower = Better)"
            if normalized
            else "Numerical Feature Extraction Raw MAE: Raw vs. Audit-Adjusted (Lower = Better)"
        )
        ax.set_title(title or default_title, pad=title_pad)
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=legend_cols,
            frameon=True,
            fontsize=8,
        )
        sns.despine(ax=ax)
        fig.tight_layout()
        return fig

    resolved_reports = (
        reports
        if reports is not None
        else _build_peptideminer_reports_from_df(
            df,
            include_paper_baselines=include_paper_baselines,
            paper_baselines=paper_baselines,
            run_labels=run_labels,
            apply_audit_adjustments=apply_audit_adjustments,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            audits_by_run=audits_by_run,
            session=session,
        )
    )

    rows = []
    for model_label, rep in resolved_reports.items():
        for field_name, st in rep.numerical_stats.items():
            errs = st.normalized_errors if normalized else st.raw_errors
            for err in errs:
                rows.append(
                    {
                        "Category": field_name,
                        "MAE": err,
                        "Model": model_label,
                    }
                )

    if not rows:
        raise ValueError("No non-null numerical errors available to plot.")

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=figsize)
    sns.violinplot(
        data=plot_df,
        x="Category",
        y="MAE",
        hue="Model",
        cut=0,
        inner="quartile",
        density_norm="width",
        ax=ax,
    )
    ax.set_xlabel("Category")
    ax.set_ylabel("Normalized MAE [0-1]" if normalized else "Raw Absolute Error")
    n_models = len(resolved_reports)
    legend_cols = 3 if n_models >= 5 else (2 if n_models > 3 else min(3, n_models))
    legend_rows = (n_models + legend_cols - 1) // legend_cols
    title_pad = 16 + legend_rows * 15
    default_title = (
        "Numerical Feature Extraction Normalized MAE (PeptideMiner Protocol)"
        if normalized
        else "Numerical Feature Extraction Raw Error (PeptideMiner Protocol)"
    )
    if apply_audit_adjustments:
        default_title = f"{default_title} (Audit-Adjusted)"
    ax.set_title(title or default_title, pad=title_pad)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=legend_cols,
        frameon=True,
        fontsize=8,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig



def plot_golden_benchmark_summary(
    df: pd.DataFrame,
    *,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    overlay_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    reports: Optional[Dict[str, Any]] = None,
    include_paper_baselines: bool = False,
    paper_baselines: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (12.5, 5.8),
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot grouped bar chart of the 6 core 1-to-1 GoldenBenchmarkReport metrics across runs.

    When ``overlay_audit_adjustments=True``, plots each run's raw score as a solid bar and
    overlays the audit-adjusted gain as a lighter hatched cap on the same bar.

    Operation: ``VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY`` (model: ``PeptideEntry``).
    """
    _ = (include_paper_baselines, paper_baselines)
    from peptide_extractor.golden_benchmark import (
        compare_runs,
        compute_audit_adjusted_benchmark,
    )

    metric_specs = (
        ("Sequence Recall", "sequence_recall"),
        ("Sequence Precision", "sequence_precision"),
        ("Sequence F1", "sequence_f1"),
        ("Assembling Recall", "assembling_condition_recall"),
        ("None Recall", "none_condition_recall"),
        ("Condition Precision", "condition_precision"),
    )

    if overlay_audit_adjustments and reports is None:
        manual, llm_by_run = _extract_manual_and_llm_runs(df)
        all_manual = manual  # every manual row in df; each run is scored on its own papers
        if not llm_by_run:
            raise ValueError("No LLM extraction runs found in DataFrame to plot.")
        manual_pmids = {e.pmid for e in manual if e.pmid}
        labels_map = run_labels or {}

        raw_reports: Dict[str, Any] = {}
        adj_reports: Dict[str, Any] = {}
        for run_id, run_entries in llm_by_run.items():
            # No explicit test set in a plot: score each run on the papers it covered.
            manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
            label = _format_llm_run_label(run_id, run_entries, labels_map, adjusted=False)
            raw_reports[label] = compare_runs(manual, run_entries)
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )
            if run_audits:
                adj_res = compute_audit_adjusted_benchmark(
                    manual,
                    run_entries,
                    run_audits,
                    min_confidence=min_confidence,
                    prefer_human_verdict=prefer_human_verdict,
                    uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
                    include_peptideminer_protocol=False,
                )
                adj_reports[label] = adj_res.adjusted_golden
            else:
                adj_reports[label] = raw_reports[label]

        model_names = list(raw_reports.keys())
        n_models = len(model_names)
        palette = sns.color_palette("tab10", n_colors=max(n_models, 4))
        fig, ax = plt.subplots(figsize=figsize)
        x = np.arange(len(metric_specs))
        group_width = 0.80
        bar_w = group_width / max(n_models, 1)

        legend_handles: List[Patch] = []
        for m_idx, model_label in enumerate(model_names):
            color = palette[m_idx]
            legend_handles.append(Patch(facecolor=color, edgecolor="none", label=model_label))
            r_rep = raw_reports[model_label]
            a_rep = adj_reports[model_label]
            offsets = x - group_width / 2 + (m_idx + 0.5) * bar_w
            for c_idx, (_, attr_name) in enumerate(metric_specs):
                r_val = float(getattr(r_rep, attr_name)) * 100.0
                a_val = float(getattr(a_rep, attr_name)) * 100.0
                pos = offsets[c_idx]
                ax.bar(pos, r_val, width=bar_w * 0.94, color=color, edgecolor="white", linewidth=0.5, zorder=3)
                if a_val > r_val + 0.4:
                    ax.bar(
                        pos,
                        a_val - r_val,
                        bottom=r_val,
                        width=bar_w * 0.94,
                        color=color,
                        alpha=0.38,
                        edgecolor=color,
                        linewidth=0.8,
                        hatch="///",
                        zorder=3,
                    )
                    ax.text(pos, a_val + 1.2, f"{a_val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
                    if r_val >= 18.0:
                        ax.text(pos, r_val - 2.2, f"{r_val:.1f}", ha="center", va="top", fontsize=6.8, color="white", fontweight="bold")
                else:
                    ax.text(pos, r_val + 1.2, f"{r_val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#222222")

        legend_handles.append(
            Patch(
                facecolor="#888888",
                alpha=0.38,
                edgecolor="#444444",
                hatch="///",
                label="Hatched cap = Audit-Adjusted gain (top = adj, inside = raw)",
            )
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metric_specs], rotation=15, ha="right")
        ax.set_ylim(0, 114)
        ax.set_xlabel("Metric")
        ax.set_ylabel("Score (%)")
        ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
        legend_cols = 2
        legend_rows = (len(legend_handles) + legend_cols - 1) // legend_cols
        title_pad = 16 + legend_rows * 15
        ax.set_title(title or "Golden Benchmark 1-to-1 Summary: Raw vs. Audit-Adjusted", pad=title_pad)
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=legend_cols,
            frameon=True,
            fontsize=8,
        )
        sns.despine(ax=ax)
        fig.tight_layout()
        return fig

    if reports is not None:
        resolved_reports = reports
    else:
        manual, llm_by_run = _extract_manual_and_llm_runs(df)
        all_manual = manual  # every manual row in df; each run is scored on its own papers
        if not llm_by_run:
            raise ValueError("No LLM extraction runs found in DataFrame to plot.")

        manual_pmids = {e.pmid for e in manual if e.pmid}
        labels_map = run_labels or {}
        resolved_reports = {}
        for run_id, run_entries in llm_by_run.items():
            # No explicit test set in a plot: score each run on the papers it covered.
            manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
            run_audits: List[Any] = []
            if apply_audit_adjustments:
                run_audits = _resolve_run_audits(
                    run_id,
                    manual_pmids,
                    audits_by_run=audits_by_run,
                    session=session,
                )

            label = _format_llm_run_label(
                run_id,
                run_entries,
                labels_map,
                adjusted=bool(apply_audit_adjustments and run_audits),
            )
            if apply_audit_adjustments and run_audits:
                adj_res = compute_audit_adjusted_benchmark(
                    manual,
                    run_entries,
                    run_audits,
                    min_confidence=min_confidence,
                    prefer_human_verdict=prefer_human_verdict,
                    uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
                    include_peptideminer_protocol=False,
                )
                resolved_reports[label] = adj_res.adjusted_golden
            else:
                resolved_reports[label] = compare_runs(manual, run_entries)

    if not resolved_reports:
        raise ValueError("No GoldenBenchmarkReport data available to plot.")

    rows = []
    for model_label, rep in resolved_reports.items():
        for metric_label, attr_name in metric_specs:
            rows.append(
                {
                    "Metric": metric_label,
                    "Score (%)": float(getattr(rep, attr_name)) * 100.0,
                    "Model": model_label,
                }
            )

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score (%)",
        hue="Model",
        ax=ax,
    )
    ax.set_ylim(0, 110)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score (%)")
    n_models = len(resolved_reports)
    legend_cols = 3 if n_models >= 5 else (2 if n_models > 3 else min(3, n_models))
    legend_rows = max(1, (n_models + legend_cols - 1) // legend_cols)
    title_pad = 16 + legend_rows * 15
    default_title = "Golden Benchmark 1-to-1 Summary"
    if apply_audit_adjustments:
        default_title = f"{default_title} (Audit-Adjusted)"
    ax.set_title(title or default_title, pad=title_pad)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)
    ax.legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=legend_cols,
        frameon=True,
        fontsize=8,
    )
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


_PER_PAPER_METRIC_SPEC: Dict[str, Tuple[str, str]] = {
    "condition_f1": ("Condition F1 (%)", "condition_f1"),
    "condition_recall": ("Condition Recall (%)", "condition_recall"),
    "condition_precision": ("Condition Precision (%)", "condition_precision"),
    "assembling_recall": ("Assembling Recall (%)", "assembling_recall"),
    "sequence_f1": ("Sequence F1 (%)", "sequence_f1"),
    "pm_avg_categorical_accuracy": ("PeptideMiner Avg Cat Acc (%)", "pm_avg_categorical_accuracy"),
}


def plot_per_paper_benchmark_breakdown(
    df: pd.DataFrame,
    *,
    metric: str = "condition_f1",
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    include_paper_baselines: bool = False,
    paper_baselines: Optional[Sequence[str]] = None,
    overlay_audit_adjustments: bool = False,
    sort_by: str = "manual_rows",
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot a 2-panel per-paper benchmark breakdown across runs.

    Panel A (left): Heatmap of per-PMID scores across runs, plus ``MICRO``, ``MACRO``,
    and ``MEDIAN`` summary rows at the bottom to expose single-paper outlier skew.
    Panel B (right): Horizontal bar chart of manual ground-truth row counts per paper
    aligned to the same y-axis.

    Operation: ``VisualizationOperation.PER_PAPER_BENCHMARK_BREAKDOWN`` (model: ``PeptideEntry``).
    """
    _ = (include_paper_baselines, paper_baselines, overlay_audit_adjustments)
    from statistics import median as _median

    from peptide_extractor.golden_benchmark import (
        apply_audit_adjustments_to_entries,
        compare_runs_per_pmid,
    )

    if metric not in _PER_PAPER_METRIC_SPEC:
        raise ValueError(
            f"Unsupported per-paper metric '{metric}'. "
            f"Choose one of: {sorted(_PER_PAPER_METRIC_SPEC.keys())}"
        )

    metric_label, metric_attr = _PER_PAPER_METRIC_SPEC[metric]

    manual, llm_by_run = _extract_manual_and_llm_runs(df)
    all_manual = manual  # every manual row in df; each run is scored on its own papers
    if not manual:
        raise ValueError("No manual ground-truth rows found in DataFrame.")
    if not llm_by_run:
        raise ValueError("No LLM extraction runs found in DataFrame to plot.")

    manual_pmids = {e.pmid for e in manual if e.pmid}
    labels_map = run_labels or {}

    diags_by_model: Dict[str, Dict[str, Any]] = {}
    summary_rows_by_model: Dict[str, Tuple[float, float, float]] = {}

    for run_id, run_entries in llm_by_run.items():
        # No explicit test set in a plot: score each run on the papers it covered.
        manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
        run_audits: List[Any] = []
        if apply_audit_adjustments:
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )

        label = _format_llm_run_label(
            run_id,
            run_entries,
            labels_map,
            adjusted=bool(apply_audit_adjustments and run_audits),
        )
        if apply_audit_adjustments and run_audits:
            adj_m, adj_l, adj_m_pm, adj_l_pm, _ = apply_audit_adjustments_to_entries(
                manual,
                run_entries,
                run_audits,
                min_confidence=min_confidence,
                prefer_human_verdict=prefer_human_verdict,
                uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
            )
            diags = compare_runs_per_pmid(
                adj_m, adj_l, pm_manual_entries=adj_m_pm, pm_llm_entries=adj_l_pm
            )
        else:
            diags = compare_runs_per_pmid(manual, run_entries)

        by_pmid = {d.pmid: d for d in diags if d.pmid in manual_pmids}
        diags_by_model[label] = by_pmid

        valid_diags = [d for d in by_pmid.values() if d.manual_rows > 0]
        vals = [
            float(getattr(d, metric_attr)) * 100.0
            for d in valid_diags
            if getattr(d, metric_attr) is not None
        ]
        macro_val = sum(vals) / len(vals) if vals else 0.0
        med_val = _median(vals) if vals else 0.0

        # Compute micro aggregate matching the requested metric
        if metric == "condition_recall":
            tm = sum(d.manual_rows for d in valid_diags)
            th = sum(d.matched_rows for d in valid_diags)
            micro_val = (th / tm * 100.0) if tm else 0.0
        elif metric == "condition_precision":
            tl = sum(d.llm_rows for d in valid_diags)
            th = sum(d.matched_rows for d in valid_diags)
            micro_val = (th / tl * 100.0) if tl else 0.0
        elif metric == "assembling_recall":
            tm = sum(d.manual_assembling for d in valid_diags)
            th = sum(d.matched_assembling for d in valid_diags)
            micro_val = (th / tm * 100.0) if tm else 0.0
        elif metric == "sequence_f1":
            tm = sum(d.manual_seqs for d in valid_diags)
            tl = sum(d.llm_seqs for d in valid_diags)
            to = sum(d.seq_overlap for d in valid_diags)
            p = to / tl if tl else 0.0
            r = to / tm if tm else 0.0
            micro_val = (2 * p * r / (p + r) * 100.0) if (p + r) else 0.0
        elif metric == "pm_avg_categorical_accuracy":
            weighted_num = sum(
                float(d.pm_avg_categorical_accuracy) * d.llm_rows
                for d in valid_diags
                if d.pm_avg_categorical_accuracy is not None
            )
            weighted_den = sum(
                d.llm_rows
                for d in valid_diags
                if d.pm_avg_categorical_accuracy is not None
            )
            micro_val = (weighted_num / weighted_den * 100.0) if weighted_den else 0.0
        else:  # condition_f1
            tm = sum(d.manual_rows for d in valid_diags)
            tl = sum(d.llm_rows for d in valid_diags)
            th = sum(d.matched_rows for d in valid_diags)
            p = th / tl if tl else 0.0
            r = th / tm if tm else 0.0
            micro_val = (2 * p * r / (p + r) * 100.0) if (p + r) else 0.0

        summary_rows_by_model[label] = (micro_val, macro_val, med_val)

    # Canonical manual row counts per PMID (from raw manual entries)
    manual_counts: Dict[str, int] = {}
    for e in all_manual:
        if e.pmid:
            manual_counts[e.pmid] = manual_counts.get(e.pmid, 0) + 1

    model_names = list(diags_by_model.keys())
    pmids_list = sorted(manual_counts.keys())

    if sort_by == "score":
        def _mean_score(p: str) -> float:
            vs = [
                float(getattr(diags_by_model[m][p], metric_attr))
                for m in model_names
                if p in diags_by_model[m] and getattr(diags_by_model[m][p], metric_attr) is not None
            ]
            return sum(vs) / len(vs) if vs else 0.0

        pmids_list.sort(key=lambda p: (_mean_score(p), -manual_counts[p]))
    else:
        pmids_list.sort(key=lambda p: (-manual_counts[p], p))

    row_labels: List[str] = [f"PMID {p}" for p in pmids_list] + [
        "MICRO (row-weighted)",
        "MACRO (per-paper mean)",
        "MEDIAN (per-paper)",
    ]
    matrix_rows: List[List[float]] = []
    for p in pmids_list:
        row = []
        for m in model_names:
            d = diags_by_model[m].get(p)
            val = getattr(d, metric_attr) if d is not None else None
            row.append(float(val) * 100.0 if val is not None else float("nan"))
        matrix_rows.append(row)

    for idx in range(3):
        matrix_rows.append([summary_rows_by_model[m][idx] for m in model_names])

    heat_df = pd.DataFrame(matrix_rows, index=row_labels, columns=model_names)

    n_rows = len(row_labels)
    n_cols = len(model_names)
    resolved_figsize = figsize or (max(9.5, 2.3 * n_cols + 4.5), max(6.0, 0.36 * n_rows + 2.0))

    fig, (ax_heat, ax_bar) = plt.subplots(
        1,
        2,
        figsize=resolved_figsize,
        gridspec_kw={"width_ratios": [max(2.6, 0.9 * n_cols), 1.2], "wspace": 0.12},
        constrained_layout=True,
    )

    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=0.0,
        vmax=100.0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": metric_label, "shrink": 0.75},
        ax=ax_heat,
        annot_kws={"fontsize": 8.5},
    )
    # Visual separator above the 3 summary rows
    ax_heat.axhline(len(pmids_list), color="#222222", linewidth=2.0)
    ax_heat.set_xlabel("")
    ax_heat.set_ylabel("")
    ax_heat.tick_params(axis="x", rotation=15, labelsize=9)
    ax_heat.tick_params(axis="y", rotation=0, labelsize=8.5)

    # Panel B: Manual rows per paper aligned with heatmap rows
    y_positions = [i + 0.5 for i in range(len(pmids_list))]
    counts = [manual_counts[p] for p in pmids_list]
    total_manual = sum(counts) or 1
    bars = ax_bar.barh(y_positions, counts, height=0.72, color="#4c78a8", alpha=0.85)
    ax_bar.set_ylim(n_rows, 0)  # Match seaborn heatmap inverted y-axis [0..n_rows]
    ax_bar.axhline(len(pmids_list), color="#222222", linewidth=2.0)
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Manual Rows (n)")
    max_count = max(counts) if counts else 1
    ax_bar.set_xlim(0, max_count * 1.38)
    for bar, cnt in zip(bars, counts):
        pct = cnt / total_manual * 100.0
        ax_bar.text(
            cnt + max_count * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt} ({pct:.0f}%)",
            va="center",
            ha="left",
            fontsize=8,
            color="#222222",
        )
    ax_bar.grid(axis="x", linestyle="--", alpha=0.3)
    sns.despine(ax=ax_bar, left=True)

    default_title = f"Per-Paper Breakdown: {metric_label}"
    if apply_audit_adjustments:
        default_title = f"{default_title} (Audit-Adjusted)"
    fig.suptitle(title or default_title, fontsize=12, fontweight="bold")
    return fig


def plot_per_paper_categorical_grid(
    df: pd.DataFrame,
    *,
    columns: Optional[Sequence[str]] = None,
    use_normalized: bool = True,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    include_paper_baselines: bool = False,
    paper_baselines: Optional[Sequence[str]] = None,
    overlay_audit_adjustments: bool = False,
    include_manual_row_panel: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot a grid of small subplots — one per categorical column — showing per-paper accuracy.

    Papers on the x-axis are sorted from most manual ground-truth rows (left) to fewest (right),
    making it immediately visible when low aggregate accuracy is driven by a few large papers.
    Optionally appends a final panel showing manual row counts per paper in the same order.

    Operation: ``VisualizationOperation.PER_PAPER_CATEGORICAL_GRID`` (model: ``PeptideEntry``).
    """
    _ = (include_paper_baselines, paper_baselines, overlay_audit_adjustments)
    import math
    from collections import defaultdict
    from statistics import median as _median

    from peptide_extractor.golden_benchmark import (
        PEPTIDEMINER_CATEGORICAL_FIELDS,
        apply_audit_adjustments_to_entries,
        compare_runs_peptideminer,
    )

    all_cat_names = [label for label, _ in PEPTIDEMINER_CATEGORICAL_FIELDS]
    target_cols = list(columns) if columns is not None else all_cat_names
    unknown = [c for c in target_cols if c not in all_cat_names]
    if unknown:
        raise ValueError(
            f"Unsupported categorical column(s) {unknown}. Expected subset of {all_cat_names}."
        )

    manual, llm_by_run = _extract_manual_and_llm_runs(df)
    all_manual = manual  # every manual row in df; each run is scored on its own papers
    if not manual:
        raise ValueError("No manual ground-truth rows found in DataFrame.")
    if not llm_by_run:
        raise ValueError("No LLM extraction runs found in DataFrame to plot.")

    manual_counts: Dict[str, int] = {}
    for e in all_manual:
        if e.pmid:
            manual_counts[e.pmid] = manual_counts.get(e.pmid, 0) + 1
    manual_pmids = set(manual_counts.keys())

    # Sort papers by primary run's LLM row count (the actual weight of PeptideMiner micro accuracy)
    first_llm_entries = next(iter(llm_by_run.values()))
    llm_counts: Dict[str, int] = {p: 0 for p in manual_pmids}
    for e in first_llm_entries:
        if e.pmid in llm_counts:
            llm_counts[e.pmid] += 1
    pmids_sorted = sorted(manual_pmids, key=lambda p: (-llm_counts[p], -manual_counts[p], p))

    labels_map = run_labels or {}
    # model_label -> col -> {pmid: acc_pct}, plus overall micro accuracy per col
    per_paper_acc: Dict[str, Dict[str, Dict[str, float]]] = {}
    micro_acc: Dict[str, Dict[str, float]] = {}

    for run_id, run_entries in llm_by_run.items():
        # No explicit test set in a plot: score each run on the papers it covered.
        manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
        run_audits: List[Any] = []
        if apply_audit_adjustments:
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )

        label = _format_llm_run_label(
            run_id,
            run_entries,
            labels_map,
            adjusted=bool(apply_audit_adjustments and run_audits),
        )
        if apply_audit_adjustments and run_audits:
            _, _, pm_manual, pm_llm, _ = apply_audit_adjustments_to_entries(
                manual,
                run_entries,
                run_audits,
                min_confidence=min_confidence,
                prefer_human_verdict=prefer_human_verdict,
                uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
            )
        else:
            pm_manual = list(manual)
            pm_llm = list(run_entries)

        overall_rep = compare_runs_peptideminer(pm_manual, pm_llm)
        micro_acc[label] = {
            col: (
                overall_rep.categorical_stats[col].normalized_accuracy
                if use_normalized
                else overall_rep.categorical_stats[col].exact_accuracy
            ) * 100.0
            for col in target_cols
        }

        m_by_p: Dict[str, List[PeptideEntry]] = defaultdict(list)
        for e in pm_manual:
            if e.pmid:
                m_by_p[e.pmid].append(e)
        l_by_p: Dict[str, List[PeptideEntry]] = defaultdict(list)
        for e in pm_llm:
            if e.pmid:
                l_by_p[e.pmid].append(e)

        col_map: Dict[str, Dict[str, float]] = {c: {} for c in target_cols}
        for p in pmids_sorted:
            if m_by_p.get(p) and l_by_p.get(p):
                p_rep = compare_runs_peptideminer(m_by_p[p], l_by_p[p])
                for col in target_cols:
                    st = p_rep.categorical_stats[col]
                    col_map[col][p] = (
                        st.normalized_accuracy if use_normalized else st.exact_accuracy
                    ) * 100.0
        per_paper_acc[label] = col_map

    model_names = list(per_paper_acc.keys())
    n_models = len(model_names)
    total_panels = len(target_cols) + (1 if include_manual_row_panel else 0)
    ncols = 4 if total_panels > 6 else min(3, total_panels)
    nrows = math.ceil(total_panels / ncols)
    resolved_figsize = figsize or (ncols * 4.3, nrows * 3.6 + 1.3)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=resolved_figsize,
    )
    axes_flat = np.atleast_1d(axes).ravel()
    x = np.arange(len(pmids_sorted))
    palette = sns.color_palette("tab10", n_colors=max(n_models, 4))

    for idx, col in enumerate(target_cols):
        ax = axes_flat[idx]
        if n_models == 1:
            m_name = model_names[0]
            vals = [per_paper_acc[m_name][col].get(p, float("nan")) for p in pmids_sorted]
            bar_colors = [
                "#2ca02c" if (not np.isnan(v) and v >= 80.0)
                else ("#ff7f0e" if (not np.isnan(v) and v >= 50.0) else "#d62728")
                for v in vals
            ]
            ax.bar(x, [0.0 if np.isnan(v) else v for v in vals], color=bar_colors, width=0.78, alpha=0.88)
            valid_vals = [v for v in vals if not np.isnan(v)]
            med_v = _median(valid_vals) if valid_vals else 0.0
            mic_v = micro_acc[m_name][col]
            ax.axhline(mic_v, color="#d62728", linestyle="--", linewidth=1.2, label=f"Micro ({mic_v:.0f}%)")
            ax.axhline(med_v, color="#1f77b4", linestyle=":", linewidth=1.4, label=f"Median ({med_v:.0f}%)")
            ax.set_title(f"{col}  (micro {mic_v:.0f}% | med {med_v:.0f}%)", fontsize=9.5, fontweight="bold")
        else:
            group_w = 0.82
            bw = group_w / n_models
            for m_idx, m_name in enumerate(model_names):
                vals = [per_paper_acc[m_name][col].get(p, float("nan")) for p in pmids_sorted]
                offsets = x - group_w / 2 + (m_idx + 0.5) * bw
                ax.bar(
                    offsets,
                    [0.0 if np.isnan(v) else v for v in vals],
                    width=bw * 0.92,
                    color=palette[m_idx],
                    alpha=0.85,
                    label=m_name if idx == 0 else None,
                )
            # Show primary (first) model's micro vs median in title
            m0 = model_names[0]
            v0 = [per_paper_acc[m0][col].get(p, float("nan")) for p in pmids_sorted]
            valid_v0 = [v for v in v0 if not np.isnan(v)]
            med0 = _median(valid_v0) if valid_v0 else 0.0
            mic0 = micro_acc[m0][col]
            ax.set_title(f"{col}  ({m0}: micro {mic0:.0f}% | med {med0:.0f}%)", fontsize=8.8, fontweight="bold")

        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)" if idx % ncols == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(ax=ax)

    if include_manual_row_panel:
        ax_cnt = axes_flat[len(target_cols)]
        counts = [llm_counts[p] for p in pmids_sorted]
        total_l = sum(counts) or 1
        ax_cnt.bar(x, counts, color="#4c78a8", width=0.78, alpha=0.88)
        top4_pct = sum(counts[:4]) / total_l * 100.0 if len(counts) >= 4 else 100.0
        ax_cnt.set_title(
            f"LLM Rows / Paper (top 4 = {top4_pct:.0f}%)",
            fontsize=9.2,
            fontweight="bold",
        )
        ax_cnt.set_ylabel("Rows (n)")
        ax_cnt.set_xticks(x)
        ax_cnt.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
        ax_cnt.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(ax=ax_cnt)

    for extra_idx in range(total_panels, len(axes_flat)):
        axes_flat[extra_idx].set_visible(False)

    if n_models > 1:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=min(4, n_models),
            frameon=True,
            fontsize=8.5,
        )
    else:
        legend_items = [
            Patch(facecolor="#2ca02c", alpha=0.88, label="≥ 80%"),
            Patch(facecolor="#ff7f0e", alpha=0.88, label="50–79%"),
            Patch(facecolor="#d62728", alpha=0.88, label="< 50%"),
            plt.Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.2, label="Micro Avg (row-weighted)"),
            plt.Line2D([0], [0], color="#1f77b4", linestyle=":", linewidth=1.4, label="Per-Paper Median"),
        ]
        fig.legend(
            handles=legend_items,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.935),
            ncol=5,
            frameon=True,
            fontsize=8.5,
        )

    suffix = " (Audit-Adjusted)" if apply_audit_adjustments else " (Raw)"
    run_note = f" — {model_names[0]}" if n_models == 1 else ""
    fig.suptitle(
        title or f"Per-Paper Categorical Accuracy by Column{run_note}{suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.05, right=0.98, hspace=0.52, wspace=0.20)
    return fig


def plot_per_paper_recall_grid(
    df: pd.DataFrame,
    *,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    overlay_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    include_paper_baselines: bool = False,
    paper_baselines: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot a 2x3 small-multiples grid of per-paper 1-to-1 Recall & Precision metrics.

    Panels: ``Sequence Recall``, ``Sequence Precision``, ``Assembling Recall``,
    ``None Recall``, ``Condition Precision``, and ``Manual Rows / Paper``.
    Papers on the x-axis are sorted by Manual Row count (descending) so the high-row-count
    papers that dominate micro Recall sit on the left.

    Operation: ``VisualizationOperation.PER_PAPER_RECALL_GRID`` (model: ``PeptideEntry``).
    """
    _ = (include_paper_baselines, paper_baselines, overlay_audit_adjustments)
    from statistics import median as _median

    from peptide_extractor.golden_benchmark import (
        apply_audit_adjustments_to_entries,
        compare_runs,
        compare_runs_per_pmid,
    )

    manual, llm_by_run = _extract_manual_and_llm_runs(df)
    all_manual = manual  # every manual row in df; each run is scored on its own papers
    if not manual:
        raise ValueError("No manual ground-truth rows found in DataFrame.")
    if not llm_by_run:
        raise ValueError("No LLM extraction runs found in DataFrame to plot.")

    manual_counts: Dict[str, int] = {}
    for e in all_manual:
        if e.pmid:
            manual_counts[e.pmid] = manual_counts.get(e.pmid, 0) + 1
    pmids_sorted = sorted(manual_counts.keys(), key=lambda p: (-manual_counts[p], p))
    manual_pmids = set(pmids_sorted)

    labels_map = run_labels or {}
    metric_panels = (
        ("Sequence Recall", "sequence_recall", "sequence_recall"),
        ("Sequence Precision", "sequence_precision", "sequence_precision"),
        ("Assembling Recall", "assembling_recall", "assembling_condition_recall"),
        ("None Recall", "none_recall", "none_condition_recall"),
        ("Condition Precision", "condition_precision", "condition_precision"),
    )

    per_paper_diags: Dict[str, Dict[str, Any]] = {}
    overall_reports: Dict[str, Any] = {}

    for run_id, run_entries in llm_by_run.items():
        # No explicit test set in a plot: score each run on the papers it covered.
        manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
        run_audits: List[Any] = []
        if apply_audit_adjustments:
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )
        label = _format_llm_run_label(
            run_id,
            run_entries,
            labels_map,
            adjusted=bool(apply_audit_adjustments and run_audits),
        )
        if apply_audit_adjustments and run_audits:
            adj_m, adj_l, _, _, _ = apply_audit_adjustments_to_entries(
                manual,
                run_entries,
                run_audits,
                min_confidence=min_confidence,
                prefer_human_verdict=prefer_human_verdict,
                uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
            )
            diags = compare_runs_per_pmid(adj_m, adj_l, include_peptideminer=False)
            overall_reports[label] = compare_runs(adj_m, adj_l)
        else:
            diags = compare_runs_per_pmid(manual, run_entries, include_peptideminer=False)
            overall_reports[label] = compare_runs(manual, run_entries)
        per_paper_diags[label] = {d.pmid: d for d in diags}

    model_names = list(per_paper_diags.keys())
    n_models = len(model_names)
    resolved_figsize = figsize or (13.2, 8.2)
    fig, axes = plt.subplots(2, 3, figsize=resolved_figsize)
    axes_flat = axes.ravel()
    x = np.arange(len(pmids_sorted))
    palette = sns.color_palette("tab10", n_colors=max(n_models, 4))

    for idx, (panel_title, diag_attr, overall_attr) in enumerate(metric_panels):
        ax = axes_flat[idx]
        if n_models == 1:
            m_name = model_names[0]
            vals: List[float] = []
            for p in pmids_sorted:
                d = per_paper_diags[m_name].get(p)
                # Exclude papers with 0 relevant manual rows from None/Assembling recall median
                if d is None or (diag_attr == "none_recall" and d.manual_none == 0) or (
                    diag_attr == "assembling_recall" and d.manual_assembling == 0
                ) or (diag_attr in {"sequence_recall"} and d.manual_seqs == 0):
                    vals.append(float("nan"))
                else:
                    vals.append(float(getattr(d, diag_attr)) * 100.0)
            bar_colors = [
                "#cccccc" if np.isnan(v)
                else ("#2ca02c" if v >= 80.0 else ("#ff7f0e" if v >= 50.0 else "#d62728"))
                for v in vals
            ]
            ax.bar(x, [0.0 if np.isnan(v) else v for v in vals], color=bar_colors, width=0.78, alpha=0.88)
            valid_vals = [v for v in vals if not np.isnan(v)]
            med_v = _median(valid_vals) if valid_vals else 0.0
            mic_v = float(getattr(overall_reports[m_name], overall_attr)) * 100.0
            ax.axhline(mic_v, color="#d62728", linestyle="--", linewidth=1.2)
            ax.axhline(med_v, color="#1f77b4", linestyle=":", linewidth=1.4)
            ax.set_title(f"{panel_title}  (micro {mic_v:.0f}% | med {med_v:.0f}%)", fontsize=9.5, fontweight="bold")
        else:
            group_w = 0.82
            bw = group_w / n_models
            for m_idx, m_name in enumerate(model_names):
                vals = [
                    float(getattr(per_paper_diags[m_name][p], diag_attr)) * 100.0
                    if p in per_paper_diags[m_name]
                    else 0.0
                    for p in pmids_sorted
                ]
                offsets = x - group_w / 2 + (m_idx + 0.5) * bw
                ax.bar(offsets, vals, width=bw * 0.92, color=palette[m_idx], alpha=0.85, label=m_name if idx == 0 else None)
            m0 = model_names[0]
            mic0 = float(getattr(overall_reports[m0], overall_attr)) * 100.0
            ax.set_title(f"{panel_title}  ({m0} micro {mic0:.0f}%)", fontsize=9.0, fontweight="bold")

        ax.set_ylim(0, 108)
        ax.set_ylabel("Score (%)" if idx % 3 == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(ax=ax)

    # 6th panel: Manual Rows / Paper
    ax_cnt = axes_flat[5]
    counts = [manual_counts[p] for p in pmids_sorted]
    total_m = sum(counts) or 1
    ax_cnt.bar(x, counts, color="#4c78a8", width=0.78, alpha=0.88)
    top4_pct = sum(counts[:4]) / total_m * 100.0 if len(counts) >= 4 else 100.0
    ax_cnt.set_title(f"Manual Rows / Paper (top 4 = {top4_pct:.0f}%)", fontsize=9.5, fontweight="bold")
    ax_cnt.set_ylabel("Rows (n)")
    ax_cnt.set_xticks(x)
    ax_cnt.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
    ax_cnt.grid(axis="y", linestyle="--", alpha=0.3)
    sns.despine(ax=ax_cnt)

    if n_models > 1:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=min(4, n_models), frameon=True, fontsize=8.5)
    else:
        legend_items = [
            Patch(facecolor="#2ca02c", alpha=0.88, label="≥ 80%"),
            Patch(facecolor="#ff7f0e", alpha=0.88, label="50–79%"),
            Patch(facecolor="#d62728", alpha=0.88, label="< 50%"),
            plt.Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.2, label="Micro Avg (row-weighted)"),
            plt.Line2D([0], [0], color="#1f77b4", linestyle=":", linewidth=1.4, label="Per-Paper Median"),
        ]
        fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, frameon=True, fontsize=8.5)

    suffix = " (Audit-Adjusted)" if apply_audit_adjustments else " (Raw)"
    run_note = f" — {model_names[0]}" if n_models == 1 else ""
    fig.suptitle(
        title or f"Per-Paper 1-to-1 Recall & Precision{run_note}{suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.98, hspace=0.52, wspace=0.22)
    return fig


def plot_per_paper_numerical_mae_grid(
    df: pd.DataFrame,
    *,
    run_labels: Optional[Dict[Any, str]] = None,
    apply_audit_adjustments: bool = False,
    overlay_audit_adjustments: bool = False,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: str = "exclude_from_fp",
    audits_by_run: Optional[Dict[Any, Sequence[Any]]] = None,
    include_paper_baselines: bool = False,
    paper_baselines: Optional[Sequence[str]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    session: Optional[Session] = None,
) -> Figure:
    """Plot a 2x3 small-multiples grid of per-paper Normalized MAE [0-1] for each numerical field.

    Panels: ``ph``, ``temperature``, ``concentration``, ``solvent_ratio``, ``Mean Norm MAE``,
    and ``LLM Rows / Paper`` (sorted by LLM row count descending). Lower MAE is better.

    Operation: ``VisualizationOperation.PER_PAPER_NUMERICAL_MAE_GRID`` (model: ``PeptideEntry``).
    """
    _ = (include_paper_baselines, paper_baselines, overlay_audit_adjustments)
    from collections import defaultdict
    from statistics import median as _median

    from peptide_extractor.golden_benchmark import (
        PEPTIDEMINER_NUMERICAL_FIELDS,
        apply_audit_adjustments_to_entries,
        compare_runs_peptideminer,
    )

    num_fields = [label for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS]

    manual, llm_by_run = _extract_manual_and_llm_runs(df)
    all_manual = manual  # every manual row in df; each run is scored on its own papers
    if not manual:
        raise ValueError("No manual ground-truth rows found in DataFrame.")
    if not llm_by_run:
        raise ValueError("No LLM extraction runs found in DataFrame to plot.")

    manual_counts: Dict[str, int] = {}
    for e in all_manual:
        if e.pmid:
            manual_counts[e.pmid] = manual_counts.get(e.pmid, 0) + 1
    manual_pmids = set(manual_counts.keys())

    first_llm_entries = next(iter(llm_by_run.values()))
    llm_counts: Dict[str, int] = {p: 0 for p in manual_pmids}
    for e in first_llm_entries:
        if e.pmid in llm_counts:
            llm_counts[e.pmid] += 1
    pmids_sorted = sorted(manual_pmids, key=lambda p: (-llm_counts[p], -manual_counts[p], p))

    labels_map = run_labels or {}
    # model -> field -> {pmid: norm_mae}, plus micro norm_mae
    per_paper_mae: Dict[str, Dict[str, Dict[str, float]]] = {}
    micro_mae: Dict[str, Dict[str, Optional[float]]] = {}

    for run_id, run_entries in llm_by_run.items():
        # No explicit test set in a plot: score each run on the papers it covered.
        manual = restrict_manual_to_llm_pmids(all_manual, run_entries)
        run_audits: List[Any] = []
        if apply_audit_adjustments:
            run_audits = _resolve_run_audits(
                run_id,
                manual_pmids,
                audits_by_run=audits_by_run,
                session=session,
            )
        label = _format_llm_run_label(
            run_id,
            run_entries,
            labels_map,
            adjusted=bool(apply_audit_adjustments and run_audits),
        )
        if apply_audit_adjustments and run_audits:
            _, _, pm_manual, pm_llm, _ = apply_audit_adjustments_to_entries(
                manual,
                run_entries,
                run_audits,
                min_confidence=min_confidence,
                prefer_human_verdict=prefer_human_verdict,
                uncurated_llm_handling=uncurated_llm_handling,  # type: ignore[arg-type]
            )
        else:
            pm_manual = list(manual)
            pm_llm = list(run_entries)

        overall_rep = compare_runs_peptideminer(pm_manual, pm_llm)
        micro_mae[label] = {
            f: overall_rep.numerical_stats[f].normalized_mae for f in num_fields
        }
        valid_ov = [v for v in micro_mae[label].values() if v is not None]
        micro_mae[label]["mean_mae"] = (sum(valid_ov) / len(valid_ov)) if valid_ov else None

        m_by_p: Dict[str, List[PeptideEntry]] = defaultdict(list)
        for e in pm_manual:
            if e.pmid:
                m_by_p[e.pmid].append(e)
        l_by_p: Dict[str, List[PeptideEntry]] = defaultdict(list)
        for e in pm_llm:
            if e.pmid:
                l_by_p[e.pmid].append(e)

        f_map: Dict[str, Dict[str, float]] = {f: {} for f in [*num_fields, "mean_mae"]}
        for p in pmids_sorted:
            if m_by_p.get(p) and l_by_p.get(p):
                p_rep = compare_runs_peptideminer(m_by_p[p], l_by_p[p])
                p_vals: List[float] = []
                for f in num_fields:
                    nm = p_rep.numerical_stats[f].normalized_mae
                    if nm is not None:
                        f_map[f][p] = nm
                        p_vals.append(nm)
                if p_vals:
                    f_map["mean_mae"][p] = sum(p_vals) / len(p_vals)
        per_paper_mae[label] = f_map

    model_names = list(per_paper_mae.keys())
    n_models = len(model_names)
    resolved_figsize = figsize or (13.2, 8.2)
    fig, axes = plt.subplots(2, 3, figsize=resolved_figsize)
    axes_flat = axes.ravel()
    x = np.arange(len(pmids_sorted))
    palette = sns.color_palette("tab10", n_colors=max(n_models, 4))

    panel_specs = [
        ("ph", "pH Norm MAE"),
        ("temperature", "Temperature Norm MAE"),
        ("concentration", "Concentration Norm MAE"),
        ("solvent_ratio", "Solvent Ratio Norm MAE"),
        ("mean_mae", "Mean Numerical Norm MAE"),
    ]

    for idx, (f_key, f_title) in enumerate(panel_specs):
        ax = axes_flat[idx]
        if n_models == 1:
            m_name = model_names[0]
            vals = [per_paper_mae[m_name][f_key].get(p, float("nan")) for p in pmids_sorted]
            bar_colors = [
                "#cccccc" if np.isnan(v)
                else ("#2ca02c" if v <= 0.05 else ("#ff7f0e" if v <= 0.20 else "#d62728"))
                for v in vals
            ]
            # Plot a tiny visible bar (0.008) for exact 0.000 errors so evaluated zeros are distinct from N/A
            heights = [
                0.0 if np.isnan(v) else (0.008 if v == 0.0 else v)
                for v in vals
            ]
            ax.bar(x, heights, color=bar_colors, width=0.78, alpha=0.88)
            valid_vals = [v for v in vals if not np.isnan(v)]
            med_v = _median(valid_vals) if valid_vals else 0.0
            mic_v = micro_mae[m_name][f_key]
            if mic_v is not None:
                ax.axhline(mic_v, color="#d62728", linestyle="--", linewidth=1.2)
            ax.axhline(med_v, color="#1f77b4", linestyle=":", linewidth=1.4)
            mic_txt = f"{mic_v:.3f}" if mic_v is not None else "n/a"
            ax.set_title(f"{f_title}  (micro {mic_txt} | med {med_v:.3f})", fontsize=9.0, fontweight="bold")
        else:
            group_w = 0.82
            bw = group_w / n_models
            for m_idx, m_name in enumerate(model_names):
                vals = [per_paper_mae[m_name][f_key].get(p, 0.0) for p in pmids_sorted]
                offsets = x - group_w / 2 + (m_idx + 0.5) * bw
                ax.bar(offsets, vals, width=bw * 0.92, color=palette[m_idx], alpha=0.85, label=m_name if idx == 0 else None)
            m0 = model_names[0]
            mic0 = micro_mae[m0][f_key]
            mic_txt = f"{mic0:.3f}" if mic0 is not None else "n/a"
            ax.set_title(f"{f_title}  ({m0} micro {mic_txt})", fontsize=8.8, fontweight="bold")

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Normalized MAE [0–1]" if idx % 3 == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        sns.despine(ax=ax)

    # 6th panel: LLM Rows / Paper
    ax_cnt = axes_flat[5]
    counts = [llm_counts[p] for p in pmids_sorted]
    total_l = sum(counts) or 1
    ax_cnt.bar(x, counts, color="#4c78a8", width=0.78, alpha=0.88)
    top4_pct = sum(counts[:4]) / total_l * 100.0 if len(counts) >= 4 else 100.0
    ax_cnt.set_title(f"LLM Rows / Paper (top 4 = {top4_pct:.0f}%)", fontsize=9.5, fontweight="bold")
    ax_cnt.set_ylabel("Rows (n)")
    ax_cnt.set_xticks(x)
    ax_cnt.set_xticklabels(pmids_sorted, rotation=75, ha="right", fontsize=6.5)
    ax_cnt.grid(axis="y", linestyle="--", alpha=0.3)
    sns.despine(ax=ax_cnt)

    if n_models > 1:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=min(4, n_models), frameon=True, fontsize=8.5)
    else:
        legend_items = [
            Patch(facecolor="#2ca02c", alpha=0.88, label="≤ 0.05 (good)"),
            Patch(facecolor="#ff7f0e", alpha=0.88, label="0.05–0.20"),
            Patch(facecolor="#d62728", alpha=0.88, label="> 0.20 (outlier)"),
            plt.Line2D([0], [0], color="#d62728", linestyle="--", linewidth=1.2, label="Micro MAE (row-weighted)"),
            plt.Line2D([0], [0], color="#1f77b4", linestyle=":", linewidth=1.4, label="Per-Paper Median MAE"),
        ]
        fig.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, frameon=True, fontsize=8.2)

    suffix = " (Audit-Adjusted)" if apply_audit_adjustments else " (Raw)"
    run_note = f" — {model_names[0]}" if n_models == 1 else ""
    fig.suptitle(
        title or f"Per-Paper Numerical Normalized MAE (Lower = Better){run_note}{suffix}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.98, hspace=0.52, wspace=0.22)
    return fig


# ---------------------------------------------------------------------------
# Individual plotting functions: ExtractionEvaluation
# ---------------------------------------------------------------------------


def _melt_evaluation_metrics(
    df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    max_rate: Optional[float] = 1.0,
) -> pd.DataFrame:
    metric_cols = [m for m in (metrics or DEFAULT_EVALUATION_METRICS) if m in df.columns]
    if not metric_cols:
        raise ValueError("No evaluation metric columns found in DataFrame.")

    id_vars = ["run_identifier"] if "run_identifier" in df.columns else []
    melted = df[id_vars + metric_cols].melt(
        id_vars=id_vars, var_name="metric", value_name="rate"
    )
    melted = melted.dropna(subset=["rate"])
    if max_rate is not None:
        melted = melted[melted["rate"] <= max_rate]
    if melted.empty:
        raise ValueError("No valid evaluation metric values remain after filtering.")
    return melted


def plot_evaluation_boxplot(
    df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    max_rate: Optional[float] = 1.0,
    figsize: Tuple[float, float] = (8, 5),
    title: Optional[str] = None,
) -> Figure:
    """Plot boxplots for ExtractionEvaluation rates (grouped by run if multiple).

    Operation: ``VisualizationOperation.EVALUATION_BOXPLOT`` (model: ``ExtractionEvaluation``).

    Args:
        df: DataFrame produced from ``ExtractionEvaluation`` records.
        metrics: Evaluation rate columns to plot (defaults to ``groundness_rate``, ``faithfulness_rate``, ``completeness_rate``).
        max_rate: Upper threshold to filter out-of-range rates (set ``None`` to keep all values).
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["evaluation_boxplot"], "extraction_evaluation", run_identifier=[300, 301])
    """
    melted = _melt_evaluation_metrics(df, metrics=metrics, max_rate=max_rate)

    fig, ax = plt.subplots(figsize=figsize)
    has_multi_runs = (
        "run_identifier" in melted.columns
        and melted["run_identifier"].nunique(dropna=True) > 1
    )
    if has_multi_runs:
        melted["run_label"] = melted["run_identifier"].fillna("unknown").astype(str)
        sns.boxplot(data=melted, x="metric", y="rate", hue="run_label", ax=ax)
        ax.legend(title="Run Identifier")
    else:
        sns.boxplot(data=melted, x="metric", y="rate", color="steelblue", ax=ax)

    ax.set_ylim(-0.05, 1.08 if max_rate is None or max_rate <= 1.0 else max_rate * 1.05)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Rate")
    ax.set_title(title or "Extraction Evaluation Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_evaluation_summary_range(
    df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    max_rate: Optional[float] = 1.0,
    figsize: Tuple[float, float] = (7, 5),
    title: Optional[str] = None,
) -> Figure:
    """Plot min-max vertical range lines with mean markers for evaluation metrics.

    Operation: ``VisualizationOperation.EVALUATION_SUMMARY_RANGE`` (model: ``ExtractionEvaluation``).

    Args:
        df: DataFrame produced from ``ExtractionEvaluation`` records.
        metrics: Evaluation rate columns to summarize.
        max_rate: Upper threshold to filter out-of-range rates (set ``None`` to keep all values).
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["evaluation_summary_range"], "extraction_evaluation", run_identifier=300)
    """
    melted = _melt_evaluation_metrics(df, metrics=metrics, max_rate=max_rate)
    has_multi_runs = (
        "run_identifier" in melted.columns
        and melted["run_identifier"].nunique(dropna=True) > 1
    )

    if has_multi_runs:
        melted["label"] = (
            melted["metric"].astype(str)
            + "\n(run "
            + melted["run_identifier"].fillna("unknown").astype(str)
            + ")"
        )
    else:
        melted["label"] = melted["metric"].astype(str)

    stats = (
        melted.groupby("label", sort=False)["rate"]
        .agg(["min", "max", "mean", "count"])
        .reset_index()
    )

    palette = ["steelblue", "seagreen", "darkorange", "slateblue", "crimson", "teal"]
    fig, ax = plt.subplots(figsize=figsize)
    x_positions = list(range(1, len(stats) + 1))

    for idx, row in stats.iterrows():
        x = x_positions[idx]
        color = palette[idx % len(palette)]
        ax.vlines(x=x, ymin=row["min"], ymax=row["max"], color=color, linewidth=2, alpha=0.75)
        ax.hlines(y=row["min"], xmin=x - 0.1, xmax=x + 0.1, color=color, linewidth=2)
        ax.hlines(y=row["max"], xmin=x - 0.1, xmax=x + 0.1, color=color, linewidth=2)
        ax.scatter([x], [row["mean"]], color=color, s=90, zorder=3, marker="o")
        ax.text(
            x + 0.14,
            row["mean"],
            f"Avg: {row['mean']:.2f}",
            va="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(stats["label"].tolist(), rotation=15 if len(stats) > 3 else 0)
    ax.set_xlim(0.4, len(stats) + 0.7)
    ax.set_ylim(-0.1, 1.1)
    ax.set_ylabel("Rate", fontweight="bold")
    ax.set_title(
        title or f"Evaluation Summary Range ({len(df)} entries)",
        pad=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_evaluation_distribution(
    df: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    max_rate: Optional[float] = 1.0,
    figsize: Tuple[float, float] = (8, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Plot histogram of evaluation rates across metrics.

    Operation: ``VisualizationOperation.EVALUATION_DISTRIBUTION`` (model: ``ExtractionEvaluation``).

    Args:
        df: DataFrame produced from ``ExtractionEvaluation`` records.
        metrics: Evaluation rate columns to plot.
        max_rate: Upper threshold to filter out-of-range rates (set ``None`` to keep all values).
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["evaluation_distribution"], "extraction_evaluation", run_identifier=300)
    """
    melted = _melt_evaluation_metrics(df, metrics=metrics, max_rate=max_rate)
    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(
        data=melted,
        x="rate",
        hue="metric",
        multiple="dodge",
        bins=10,
        shrink=0.85,
        ax=ax,
    )
    ax.set_xlabel("Rate")
    ax.set_ylabel("Count")
    ax.set_title(title or "Distribution of Evaluation Rates")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Individual plotting functions: PaperRelevance
# ---------------------------------------------------------------------------


def plot_relevance_confidence_hist(
    df: pd.DataFrame,
    figsize: Tuple[float, float] = (8, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Plot dodged histogram of relevance confidence scores split by `is_relevant`.

    Operation: ``VisualizationOperation.RELEVANCE_CONFIDENCE_HIST`` (model: ``PaperRelevance``).

    Args:
        df: DataFrame produced from ``PaperRelevance`` records (requires ``confidence`` and ``is_relevant``).
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["relevance_confidence_hist"], "paper_relevance", model_name="gemma-4-31b-it")
    """
    if "confidence" not in df.columns or "is_relevant" not in df.columns:
        raise ValueError("Columns 'confidence' and 'is_relevant' are required.")

    df_plot = df.dropna(subset=["confidence"]).copy()
    if df_plot.empty:
        raise ValueError("No non-null confidence values found in DataFrame.")

    df_plot["is_relevant_label"] = df_plot["is_relevant"].map(
        {True: "True", False: "False", 1: "True", 0: "False"}
    ).fillna("Unknown")

    order = [lbl for lbl in ("True", "False", "Unknown") if lbl in set(df_plot["is_relevant_label"])]

    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(
        data=df_plot,
        x="confidence",
        hue="is_relevant_label",
        hue_order=order,
        multiple="dodge",
        shrink=0.8,
        ax=ax,
    )
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Paper Count")
    ax.set_title(title or "Relevance Screening Confidence Distribution")
    fig.tight_layout()
    return fig


def plot_relevance_outcome_counts(
    df: pd.DataFrame,
    figsize: Tuple[float, float] = (7, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Plot counts of relevant vs non-relevant screening outcomes.

    Operation: ``VisualizationOperation.RELEVANCE_OUTCOME_COUNTS`` (model: ``PaperRelevance``).

    Args:
        df: DataFrame produced from ``PaperRelevance`` records (requires ``is_relevant``).
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["relevance_outcome_counts"], "paper_relevance", run_identifier=[400, 401])
    """
    if "is_relevant" not in df.columns:
        raise ValueError("Column 'is_relevant' is required.")

    df_plot = df.copy()
    df_plot["outcome"] = df_plot["is_relevant"].map(
        {True: "Relevant", False: "Not Relevant", 1: "Relevant", 0: "Not Relevant"}
    ).fillna("Unknown")

    fig, ax = plt.subplots(figsize=figsize)
    if "run_identifier" in df_plot.columns and df_plot["run_identifier"].nunique(dropna=True) > 1:
        df_plot["run_label"] = df_plot["run_identifier"].fillna("unknown").astype(str)
        sns.countplot(data=df_plot, x="outcome", hue="run_label", ax=ax)
        ax.legend(title="Run Identifier")
    else:
        sns.countplot(data=df_plot, x="outcome", color="steelblue", ax=ax)

    ax.set_xlabel("Screening Outcome")
    ax.set_ylabel("Paper Count")
    ax.set_title(title or "Relevance Screening Outcomes")
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Individual plotting functions: PaperMetadata
# ---------------------------------------------------------------------------


def plot_paper_status_counts(
    df: pd.DataFrame,
    group_by: Optional[str] = "dataset_subset",
    figsize: Tuple[float, float] = (8, 4.5),
    title: Optional[str] = None,
) -> Figure:
    """Plot PaperMetadata counts by lifecycle status.

    Operation: ``VisualizationOperation.PAPER_STATUS_COUNTS`` (model: ``PaperMetadata``).

    Args:
        df: DataFrame produced from ``PaperMetadata`` records (requires ``status``).
        group_by: Optional column (default ``"dataset_subset"``) used to split bars by hue.
        figsize: Figure size as ``(width, height)`` in inches.
        title: Optional custom plot title.

    Usage:
        >>> visualize(["paper_status_counts"], "paper_metadata", dataset_subset="scraped")
    """
    if "status" not in df.columns:
        raise ValueError("Column 'status' is required.")

    df_plot = df.copy()
    df_plot["status"] = df_plot["status"].fillna("unknown").astype(str)

    fig, ax = plt.subplots(figsize=figsize)
    if group_by and group_by in df_plot.columns and df_plot[group_by].nunique(dropna=True) > 1:
        df_plot[group_by] = df_plot[group_by].fillna("unknown").astype(str)
        sns.countplot(data=df_plot, x="status", hue=group_by, ax=ax)
    else:
        sns.countplot(data=df_plot, x="status", color="steelblue", ax=ax)

    ax.set_xlabel("Paper Status")
    ax.set_ylabel("Count")
    ax.set_title(title or "Paper Metadata Status Counts")
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Registry & unified interface
# ---------------------------------------------------------------------------

VISUALIZATION_REGISTRY: Dict[VisualizationOperation, VisualizationSpec] = {
    VisualizationOperation.PEPTIDE_COLUMN_COMPLETION: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDE_COLUMN_COMPLETION,
        supported_models=(PeptideEntry,),
        handler=plot_peptide_column_completion,
        default_filename="peptide_column_completion",
        description="Percentage of non-null/non-empty values across PeptideEntry columns.",
    ),
    VisualizationOperation.PEPTIDE_LENGTH_DISTRIBUTION: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDE_LENGTH_DISTRIBUTION,
        supported_models=(PeptideEntry,),
        handler=plot_peptide_length_distribution,
        default_filename="peptide_length_distribution",
        description="Distribution of extracted peptide sequence lengths.",
    ),
    VisualizationOperation.EXTRACTIONS_PER_PAPER: VisualizationSpec(
        operation=VisualizationOperation.EXTRACTIONS_PER_PAPER,
        supported_models=(PeptideEntry,),
        handler=plot_extractions_per_paper,
        default_filename="extractions_per_paper",
        description="Distribution of extracted peptide counts per paper.",
    ),
    VisualizationOperation.PEPTIDE_MORPHOLOGY_DISTRIBUTION: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDE_MORPHOLOGY_DISTRIBUTION,
        supported_models=(PeptideEntry,),
        handler=plot_peptide_morphology_distribution,
        default_filename="peptide_morphology_distribution",
        description="Counts of observed nanostructure morphology classes.",
    ),
    VisualizationOperation.PEPTIDE_RUN_COMPARISON: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDE_RUN_COMPARISON,
        supported_models=(PeptideEntry,),
        handler=plot_peptide_run_comparison,
        default_filename="peptide_run_comparison",
        description="Side-by-side comparison of entries, unique papers, and completion across runs.",
    ),
    VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY,
        supported_models=(PeptideEntry,),
        handler=plot_peptideminer_categorical_accuracy,
        default_filename="peptideminer_categorical_accuracy",
        description="Grouped bar chart of categorical extraction accuracy (PeptideMiner Fig. 4c style).",
    ),
    VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE: VisualizationSpec(
        operation=VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE,
        supported_models=(PeptideEntry,),
        handler=plot_peptideminer_numerical_mae,
        default_filename="peptideminer_numerical_mae",
        description="Violin plot of numerical extraction MAE distributions (PeptideMiner Fig. 4d style).",
    ),
    VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY: VisualizationSpec(
        operation=VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY,
        supported_models=(PeptideEntry,),
        handler=plot_golden_benchmark_summary,
        default_filename="golden_benchmark_summary",
        description="Grouped bar chart of 6 core 1-to-1 GoldenBenchmarkReport metrics across runs.",
    ),
    VisualizationOperation.PER_PAPER_BENCHMARK_BREAKDOWN: VisualizationSpec(
        operation=VisualizationOperation.PER_PAPER_BENCHMARK_BREAKDOWN,
        supported_models=(PeptideEntry,),
        handler=plot_per_paper_benchmark_breakdown,
        default_filename="per_paper_benchmark_breakdown",
        description="2-panel per-paper heatmap with Micro/Macro/Median summary and manual row counts.",
    ),
    VisualizationOperation.PER_PAPER_CATEGORICAL_GRID: VisualizationSpec(
        operation=VisualizationOperation.PER_PAPER_CATEGORICAL_GRID,
        supported_models=(PeptideEntry,),
        handler=plot_per_paper_categorical_grid,
        default_filename="per_paper_categorical_grid",
        description="Small-multiples grid of per-paper accuracy for each categorical column plus LLM row counts.",
    ),
    VisualizationOperation.PER_PAPER_RECALL_GRID: VisualizationSpec(
        operation=VisualizationOperation.PER_PAPER_RECALL_GRID,
        supported_models=(PeptideEntry,),
        handler=plot_per_paper_recall_grid,
        default_filename="per_paper_recall_grid",
        description="2x3 small-multiples grid of per-paper 1-to-1 Recall/Precision metrics plus manual row counts.",
    ),
    VisualizationOperation.PER_PAPER_NUMERICAL_MAE_GRID: VisualizationSpec(
        operation=VisualizationOperation.PER_PAPER_NUMERICAL_MAE_GRID,
        supported_models=(PeptideEntry,),
        handler=plot_per_paper_numerical_mae_grid,
        default_filename="per_paper_numerical_mae_grid",
        description="2x3 small-multiples grid of per-paper numerical Normalized MAE plus LLM row counts.",
    ),
    VisualizationOperation.EVALUATION_BOXPLOT: VisualizationSpec(
        operation=VisualizationOperation.EVALUATION_BOXPLOT,
        supported_models=(ExtractionEvaluation,),
        handler=plot_evaluation_boxplot,
        default_filename="evaluation_boxplot",
        description="Boxplot of groundness, faithfulness, and completeness rates.",
    ),
    VisualizationOperation.EVALUATION_SUMMARY_RANGE: VisualizationSpec(
        operation=VisualizationOperation.EVALUATION_SUMMARY_RANGE,
        supported_models=(ExtractionEvaluation,),
        handler=plot_evaluation_summary_range,
        default_filename="evaluation_summary_range",
        description="Min-max range and average markers for evaluation metrics.",
    ),
    VisualizationOperation.EVALUATION_DISTRIBUTION: VisualizationSpec(
        operation=VisualizationOperation.EVALUATION_DISTRIBUTION,
        supported_models=(ExtractionEvaluation,),
        handler=plot_evaluation_distribution,
        default_filename="evaluation_distribution",
        description="Histogram of evaluation metric rates.",
    ),
    VisualizationOperation.RELEVANCE_CONFIDENCE_HIST: VisualizationSpec(
        operation=VisualizationOperation.RELEVANCE_CONFIDENCE_HIST,
        supported_models=(PaperRelevance,),
        handler=plot_relevance_confidence_hist,
        default_filename="relevance_confidence_hist",
        description="Histogram of relevance confidence split by relevance outcome.",
    ),
    VisualizationOperation.RELEVANCE_OUTCOME_COUNTS: VisualizationSpec(
        operation=VisualizationOperation.RELEVANCE_OUTCOME_COUNTS,
        supported_models=(PaperRelevance,),
        handler=plot_relevance_outcome_counts,
        default_filename="relevance_outcome_counts",
        description="Counts of relevant vs non-relevant screening results.",
    ),
    VisualizationOperation.PAPER_STATUS_COUNTS: VisualizationSpec(
        operation=VisualizationOperation.PAPER_STATUS_COUNTS,
        supported_models=(PaperMetadata,),
        handler=plot_paper_status_counts,
        default_filename="paper_status_counts",
        description="Counts of PaperMetadata records by lifecycle status.",
    ),
}


def _default_output_dir() -> Path:
    project_root = Path(__file__).resolve().parent.parent.parent
    return project_root / "data" / "diagrams" / str(int(time.time()))


def visualize(
    operations: Union[
        VisualizationOperation,
        str,
        Sequence[Union[VisualizationOperation, str]],
    ],
    model: Optional[Union[Type[SQLModel], str]] = None,
    *,
    records: Optional[Sequence[SQLModel]] = None,
    session: Optional[Session] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    output_dir: Optional[Union[str, Path]] = None,
    save: bool = True,
    show: bool = False,
    file_format: str = "png",
    dpi: int = 150,
    plot_kwargs: Optional[Dict[str, Any]] = None,
    **db_kwargs: Any,
) -> Dict[VisualizationOperation, VisualizationResult]:
    """Unified interface to validate, query, and render visualizations.

    Args:
        operations: Single operation or sequence of operations to execute.
        model: Target SQLModel class or table name (e.g. `PeptideEntry`, `"peptide_entry"`).
            Optional if `records` is provided; if both are provided, they must match.
        records: Optional pre-fetched sequence of SQLModel records. If omitted,
            records are queried via `get_records(model, session=session, limit=limit, offset=offset, **db_kwargs)`.
        session: Optional SQLModel Session passed to `get_records`.
        limit: Optional row limit passed to `get_records`.
        offset: Row offset passed to `get_records`.
        output_dir: Directory where saved figures are written when `save=True`.
        save: Whether to save rendered figures to disk.
        show: Whether to call `plt.show()` on each figure.
        file_format: Image extension when saving (default `"png"`).
        dpi: Resolution in DPI when saving.
        plot_kwargs: Optional dict of extra keyword arguments forwarded to the plot handler.
        **db_kwargs: Column filters forwarded to `get_records` (e.g., `run_identifier=[1, 2]`).

    Returns:
        Mapping from `VisualizationOperation` to `VisualizationResult`.
    """
    if records is not None:
        record_list = list(records)
        if model is None:
            if not record_list:
                raise ValueError(
                    "`model` must be provided when `records` is empty."
                )
            resolved_model = type(record_list[0])
        else:
            resolved_model = resolve_visualization_model(model)

        for rec in record_list:
            if not isinstance(rec, resolved_model):
                raise VisualizationCompatibilityError(
                    f"Record of type '{type(rec).__name__}' does not match "
                    f"expected data type '{resolved_model.__name__}'."
                )
    else:
        if model is None:
            raise ValueError("Either `model` or `records` must be provided.")
        resolved_model = resolve_visualization_model(model)
        record_list = []  # populated after operation validation

    # Validate compatibility BEFORE querying the DB so mismatches fail fast
    resolved_ops = validate_operations_for_model(operations, resolved_model)

    if records is None:
        record_list = get_records(
            resolved_model,
            session=session,
            limit=limit,
            offset=offset,
            **db_kwargs,
        )

    if not record_list:
        logger.warning(
            f"No '{resolved_model.__name__}' records found for filters={db_kwargs}; "
            "skipping visualization."
        )
        return {}

    df = records_to_dataframe(record_list)

    target_dir: Optional[Path] = None
    if save:
        target_dir = Path(output_dir) if output_dir is not None else _default_output_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

    extra_plot_kwargs = dict(plot_kwargs or {})
    results: Dict[VisualizationOperation, VisualizationResult] = {}

    for op in resolved_ops:
        spec = VISUALIZATION_REGISTRY[op]
        handler_kwargs = dict(extra_plot_kwargs)
        if (
            session is not None
            and "session" not in handler_kwargs
            and "session" in inspect.signature(spec.handler).parameters
        ):
            handler_kwargs["session"] = session
        fig = spec.handler(df, **handler_kwargs)

        out_path: Optional[Path] = None
        if save and target_dir is not None:
            out_path = target_dir / f"{spec.default_filename}.{file_format.lstrip('.')}"
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            logger.info(f"Saved visualization '{op.value}' to '{out_path}'")

        if show:
            plt.show()

        results[op] = VisualizationResult(
            operation=op,
            model_name=resolved_model.__name__,
            record_count=len(record_list),
            figure=fig,
            output_path=out_path,
        )

    return results
