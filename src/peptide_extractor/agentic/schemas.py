"""Typed Pydantic schemas for the agentic peptide extraction workflow."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from peptide_extractor.db.peptide_entry import (
    PeptideConjugateMixture,
    PeptideExtractionResult,
    PeptideLinearity,
    PeptideLLMEntry,
)
from peptide_extractor.extraction import SharedExperimentalConditions


class PeptideAlias(BaseModel):
    """Maps a paper-specific label/shorthand (e.g. '1a', 'P3', 'Fmoc-FF') to a canonical peptide."""

    label: str = Field(
        description="Identifier or shorthand used in the paper (e.g. '1a', 'Peptide 2', 'Fmoc-FF')."
    )
    sequence: str = Field(
        description="Uppercase 1-letter IUPAC amino acid sequence (no spaces, hyphens, or terminal caps)."
    )
    n_terminal: str | None = Field(
        default=None,
        description="N-terminal cap/modification (e.g. 'Fmoc', 'Boc', 'Acetylation', 'Free').",
    )
    c_terminal: str | None = Field(
        default=None,
        description="C-terminal cap/modification (e.g. 'Amidation', 'Free', 'Methyl ester', 'OBn').",
    )
    linear_cyclic: PeptideLinearity | None = Field(
        default=None,
        description="Whether this peptide is 'linear' or 'cyclic'.",
    )
    chirality: str | None = Field(
        default=None,
        description="Stereochemistry/chirality ('l', 'd', 'heterochiral', 'racemic', 'achiral').",
    )
    peptide_conjugate_mixture: PeptideConjugateMixture | None = Field(
        default=None,
        description="Whether this system is a pure 'peptide', 'conjugate', or 'mixture'.",
    )
    conjugate_partner: str | None = Field(
        default=None,
        description="Conjugate or mixture partner if applicable.",
    )
    evidence_tag: str | None = Field(
        default=None,
        description="Exact bracketed location tag where this peptide identity is defined (e.g. '[sec-1/p-2/s-1]').",
    )


class EntityRegistryResult(BaseModel):
    """Output of the Entity & Alias Scout agent (Stage 1)."""

    peptides: list[PeptideAlias] = Field(
        default_factory=list,
        description="All distinct experimentally studied peptides/aliases defined in the paper.",
    )
    shared_conditions: SharedExperimentalConditions = Field(
        default_factory=SharedExperimentalConditions,
        description="Paper-wide default experimental conditions and their location tags.",
    )


class ValidationIssue(BaseModel):
    """A single deterministic validation or normalization finding on an extracted entry."""

    entry_index: int | None = Field(
        default=None,
        description="0-based index of the affected entry, or None for paper-level issues.",
    )
    field: str = Field(description="Affected field name.")
    severity: Literal["error", "warning", "info"] = Field(
        default="warning",
        description="Severity level; 'error' triggers refinement when reviewer is active.",
    )
    message: str = Field(description="Human-readable diagnostic message.")
    auto_fixed: bool = Field(
        default=False,
        description="True if the deterministic chemistry sandbox automatically corrected this issue.",
    )


class DeterministicValidationReport(BaseModel):
    """Summary of deterministic biochemical validation, normalization, and deduplication."""

    total_before: int = 0
    total_after: int = 0
    duplicates_merged: int = 0
    auto_fixes_applied: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" and not issue.auto_fixed for issue in self.issues)

    def to_prompt_summary(self) -> str:
        unresolved = [i for i in self.issues if not i.auto_fixed]
        if not unresolved:
            return "All deterministic chemistry and schema checks passed."
        lines = []
        for issue in unresolved[:25]:
            prefix = f"Entry #{issue.entry_index}" if issue.entry_index is not None else "Paper"
            lines.append(f"- [{issue.severity.upper()}] {prefix}.{issue.field}: {issue.message}")
        if len(unresolved) > 25:
            lines.append(f"... and {len(unresolved) - 25} additional issue(s).")
        return "\n".join(lines)


class ReviewIssue(BaseModel):
    """A specific field-level or entry-level issue flagged by the Reviewer agent."""

    entry_index: int | None = Field(
        default=None,
        description="0-based index of the entry with the issue, or None if missing/paper-level.",
    )
    field: str = Field(description="Field name (or 'missing_row' / 'extra_row').")
    reason: str = Field(description="Why this field or entry is unsupported, inconsistent, or wrong.")
    suggested_fix: str = Field(
        description="Concrete, actionable correction grounded in the paper text or table."
    )


class ReviewerFeedback(BaseModel):
    """CONSTRUCT-style structured verdict from the evidence-independent Reviewer agent."""

    approved: bool = Field(
        description="True if the extracted entries are accurate, complete, and ready to save without revision."
    )
    trust_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Overall trustworthiness score in [0.0, 1.0] after checking flagged issues.",
    )
    issues: list[ReviewIssue] = Field(
        default_factory=list,
        description="Specific field/entry errors, hallucinations, or misattributions found.",
    )
    missing_sequences: list[str] = Field(
        default_factory=list,
        description="Experimental peptide sequences reported in the paper that are missing from the extraction.",
    )
    revision_instructions: str | None = Field(
        default=None,
        description="Concise, actionable patch instructions for the Refiner agent if approved is False.",
    )


class FieldUpdate(BaseModel):
    """A targeted single-field update to an existing candidate entry by 0-based index."""

    entry_index: int = Field(description="0-based index of the entry to update.")
    field: str = Field(description="PeptideLLMEntry field name to update.")
    value: Any = Field(description="Corrected value for that field.")


class RefinerPatchResult(BaseModel):
    """Patch-based output from RefinerAgent so untouched rows are never dropped."""

    update_fields: list[FieldUpdate] = Field(
        default_factory=list,
        description="Targeted field corrections to apply to existing entries by index.",
    )
    add_entries: list[PeptideLLMEntry] = Field(
        default_factory=list,
        description="New entries to append for previously missed peptides or conditions.",
    )
    delete_indices: list[int] = Field(
        default_factory=list,
        description="0-based indices of hallucinated or out-of-scope entries to remove.",
    )


class AgenticExtractionConfig(BaseModel):
    """Configuration for the multi-role agentic extraction orchestrator.

    Supports heterogeneous SLM-first setups (e.g., cheap local Ollama or flash models
    for scouting/extraction and an independent model family for reviewing/refining).
    """

    # A misspelled option must fail loudly instead of silently running the default.
    model_config = ConfigDict(extra="forbid")

    provider: str = "google_genai"
    model_name: str = "gemma-4-31b-it"
    base_url: str | None = None

    # Optional per-role model overrides (defaults fall back to provider/model_name)
    scout_provider: str | None = None
    scout_model_name: str | None = None
    scout_base_url: str | None = None
    table_provider: str | None = None
    table_model_name: str | None = None
    table_base_url: str | None = None
    figure_provider: str | None = None
    figure_model_name: str | None = None
    figure_base_url: str | None = None
    ollama_num_ctx: int | None = Field(
        default=None,
        description="Context window for Ollama table/figure calls (None = llm.py default 32000).",
    )
    ollama_num_predict: int | None = Field(
        default=None,
        description="Max output tokens for Ollama table/figure calls (None = llm.py default 5000).",
    )
    ollama_temperature: float | None = Field(
        default=None,
        description=(
            "Sampling temperature for Ollama table/figure calls (None = 0.0 like all calls). Greedy "
            "decoding makes small local models loop; vendor defaults (gemma: 1.0) avoid that."
        ),
    )
    ollama_top_k: int | None = None
    ollama_top_p: float | None = None
    ollama_loop_guard: bool = Field(
        default=True,
        description=(
            "Stream Ollama table/figure calls and abort on repetition loops, then retry once with a "
            "new seed (see peptide_extractor.loop_guard)."
        ),
    )
    fallback_provider: str | None = Field(
        default=None,
        description=(
            "Model that takes over a call after the Ollama loop guard gave up (None = provider/model_name). "
            "Needed when provider itself is Ollama; no fallback when it is an Ollama model too."
        ),
    )
    fallback_model_name: str | None = None
    ollama_fallback: bool = Field(
        default=True,
        description="If the retry loops as well, re-run that call on the fallback model (see fallback_provider).",
    )
    ollama_think: bool | None = Field(
        default=None,
        description=(
            "Thinking mode for Ollama table/figure calls (ChatOllama `reasoning`): False turns hidden "
            "reasoning off (much faster), None keeps the model default."
        ),
    )
    reviewer_provider: str | None = None
    reviewer_model_name: str | None = None
    reviewer_base_url: str | None = None
    refiner_provider: str | None = None
    refiner_model_name: str | None = None

    # Orchestration controls
    enable_entity_scout: bool = True
    enable_figure_extraction: bool = True
    attach_schemes_to_scout: bool = True
    attach_visuals_to_reviewer: bool = True
    attach_visuals_to_refiner: bool = True
    enable_chemistry_sandbox: bool = True
    enable_reviewer: bool = True
    default_room_temperature: bool = True
    estimate_solvent_ph: bool = True
    strict_terminal_and_conjugate_hygiene: bool = True
    peptideminer_protocol: bool = Field(
        default=False,
        description=(
            "Opt-in alternative mode matching Yang et al. (arXiv:2411.05421v1, p. 9): "
            "6-point uniform sampling over ranges, 0.8x/0.9x & 1.1x/1.2x bracketing "
            "around critical phase-transition values, solvent-based pH estimation, "
            "and 25.0 C room-temperature fallback."
        ),
    )
    hybrid_protocol: bool = Field(
        default=False,
        description=(
            "Opt-in best-of-both-worlds mode: keeps strictly evidence-grounded extraction "
            "(no synthetic range/critical-value sampling) while applying deterministic "
            "biochemical defaults (canonical non-null phase types, 'Free' terminal defaults, "
            "MW mg/ml standardization, 25.0 C RT fallback, solvent-based pH estimation, "
            "and strict protecting-group vs conjugate_partner hygiene)."
        ),
    )
    max_refinement_rounds: int = Field(default=1, ge=0, le=3)
    figure_derender: bool = Field(
        default=False,
        description=(
            "Two-step figure extraction: first transcribe every plotted point / grid cell "
            "(incl. empty, non-assembling ones) into a list, then extract rows from image + transcription."
        ),
    )
    max_parallel_visual_calls: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Table/figure calls of one paper run concurrently (results keep input order).",
    )
    ollama_role_options: dict[Literal["scout", "prose", "table", "figure"], dict[
        Literal["temperature", "top_k", "top_p", "num_ctx", "num_predict", "think"], float | int | bool
    ]] = Field(
        default_factory=dict,
        description=(
            "Per-role Ollama options overriding the ollama_* defaults, e.g. "
            "{'table': {'temperature': 1.0, 'top_k': 64}} when tables run on another model "
            "than prose. Figure falls back to table."
        ),
    )
    prose_peptides_per_call: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Split the prose stage into one call per N scouted peptides (None = one call for the "
            "whole paper). Keeps each output short; small local models loop on long entry lists."
        ),
    )
    prose_compact_output: bool = Field(
        default=False,
        description=(
            "Prose stage writes the table-style compact format (each peptide once, its conditions "
            "listed under it, one location tag per condition) instead of full entries."
        ),
    )
    prose_merge_fragments: bool = Field(
        default=False,
        description=(
            "Compact prose only: merge conditions of one peptide that split a single experiment "
            "(no conflicting fields + at least one shared condition value) before unrolling."
        ),
    )
    prose_series: bool = Field(
        default=False,
        description=(
            "Compact prose only: rows may also report `series` (one varied parameter, its values "
            "and the outcome per value), expanded into conditions in code."
        ),
    )
    prose_drop_vague: bool = Field(
        default=False,
        description=(
            "Compact prose only: drop conditions without an outcome type or without any tested "
            "value (e.g. bare {type: tube} or {ph: 10}); applied after prose_merge_fragments."
        ),
    )
    prose_grounding: bool = Field(
        default=True,
        description=(
            "Experiments only: False drops the location tags from the compact prose format "
            "(entries are then ungrounded, which AGENTS.md does not allow in production)."
        ),
    )
    table_gleaning_rounds: int = Field(
        default=0,
        ge=0,
        le=3,
        description=(
            "Extra 'add only the rows you missed' passes per table (0 = off). Each pass re-sends "
            "the table image with the list of peptides already extracted."
        ),
    )
    table_split_parts: int = Field(
        default=1,
        ge=1,
        le=4,
        description=(
            "Re-read large tables in N row-range parts (1 = off). Only tables whose first pass "
            "returned >= table_split_min_cells cells are split; the split result replaces the first "
            "pass if it has at least as many cells."
        ),
    )
    table_split_min_cells: int = Field(default=60, ge=1)
    min_trust_score: float = Field(default=0.8, ge=0.0, le=1.0)
    stream: bool = False
    max_retries: int = 0
    retry_delay: float = 2.0


class AgenticExtractionTrace(BaseModel):
    """Auditable execution trace returned by ExtractionOrchestrator.run_with_trace()."""

    entity_registry: EntityRegistryResult | None = None
    initial_entry_count: int = 0
    final_entry_count: int = 0
    figures_processed: int = 0
    refinement_rounds_executed: int = 0
    validation_reports: list[DeterministicValidationReport] = Field(default_factory=list)
    review_history: list[ReviewerFeedback] = Field(default_factory=list)
    stage_errors: list[str] = Field(
        default_factory=list,
        description="Non-fatal stage failures (scout, prose, reviewer, refiner); the result is partial.",
    )
    result: PeptideExtractionResult = Field(
        default_factory=lambda: PeptideExtractionResult(entries=[])
    )


class FigureDataPoint(BaseModel):
    """One plotted point, grid cell, vial or labelled panel read off a figure."""

    panel: str | None = None
    peptide_label: str | None = Field(default=None, description="Peptide/compound as labelled in the figure.")
    x: str | None = Field(default=None, description="x-axis / column value with unit, as read.")
    y: str | None = Field(default=None, description="y-axis / row value with unit, as read.")
    other_conditions: str | None = None
    state: str = Field(
        description="Observed state exactly as the legend/caption names it (e.g. 'clear solution', 'tubes', 'empty well')."
    )


class FigureTranscription(BaseModel):
    """First pass of `figure_derender`: what the figure shows, before mapping to peptide rows."""

    figure_kind: str = Field(
        description="phase_diagram | grid_or_well_plate | sweep | curve | micrograph | spectrum | scheme | other"
    )
    x_axis: str | None = None
    y_axis: str | None = None
    legend: list[str] = Field(default_factory=list, description="Every legend/colour/symbol entry and its meaning.")
    points: list[FigureDataPoint] = Field(default_factory=list)

