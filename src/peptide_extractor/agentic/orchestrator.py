"""Code-Agency Orchestrator coordinating Scout, Extractors, Chemistry Sandbox, Reviewer, and Refiner."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from typing import Any

from peptide_extractor.agentic.agents import (
    EntityScoutAgent,
    FigureExtractorAgent,
    ProseExtractorAgent,
    RefinerAgent,
    ReviewerAgent,
    TableExtractorAgent,
)
from peptide_extractor.agentic.chemistry_sandbox import sanitize_and_validate_entries
from peptide_extractor.agentic.schemas import (
    AgenticExtractionConfig,
    AgenticExtractionTrace,
    DeterministicValidationReport,
    EntityRegistryResult,
    RefinerPatchResult,
)
from peptide_extractor.db.peptide_entry import PeptideExtractionResult, PeptideLLMEntry
from peptide_extractor.extraction import (
    SharedExperimentalConditions,
    _split_blocks_for_visual_extraction,
    merge_table_result_with_shared,
)
from peptide_extractor.logging_utils import logger

_SCHEME_CAPTION_RE = re.compile(
    r"\b(?:scheme|chemical\s+structure|molecular\s+structure|synthesis\s+of|structures?\s+of\s+(?:the\s+)?(?:peptide|compound|gelator|amphiphile|dipeptide|tripeptide))",
    re.IGNORECASE,
)

_EXPERIMENTAL_FIGURE_RE = re.compile(
    r"\b(?:phase\s+diagram|hydrogel|organogel|gelat(?:ion|or)|micrograph|morpholog|self-?assembl|"
    r"nanospher|nanotub|nanofib|fiber|fibre|vesicl|tube|ribbon|tem|sem|afm|cryo-?em|"
    r"precipitat|solubil|vial|invert|inversion)\b",
    re.IGNORECASE,
)

_SCHEME_PREFIX_RE = re.compile(r"^\s*(?:scheme|chart)\s*[0-9ivx]+", re.IGNORECASE)


def _record_stage_error(trace: Any, stage: str, filename: str, exc: BaseException) -> None:
    """Log a failed (non-fatal) stage and note it in the trace."""
    message = f"{stage}: {type(exc).__name__}: {str(exc)[:200]}"
    trace.stage_errors.append(message)
    logger.warning(f"[Orchestrator] Stage failed for {filename} ({message}); continuing")


def _is_scheme_figure(caption_text: str) -> bool:
    """Return True if a figure caption looks like a chemical structure or synthesis scheme."""
    return bool(caption_text and _SCHEME_CAPTION_RE.search(caption_text))


def _is_pure_scheme_figure(caption_text: str) -> bool:
    """Return True only when a figure is purely a structure/synthesis scheme (safe to skip)."""
    if not caption_text:
        return False
    if _EXPERIMENTAL_FIGURE_RE.search(caption_text):
        return False
    return bool(_SCHEME_PREFIX_RE.search(caption_text) or _SCHEME_CAPTION_RE.search(caption_text))


_FLOAT_LABEL_RE = re.compile(
    r"\b(?P<kind>table|figure|fig\.?)\s*(?P<num>S?\d+[A-Za-z]?)\b",
    re.IGNORECASE,
)


def _float_reference_pattern(caption_text: str) -> re.Pattern[str] | None:
    """Build a regex matching prose references to the table/figure named in ``caption_text``."""
    if not caption_text:
        return None
    m = _FLOAT_LABEL_RE.search(caption_text[:120])
    if not m:
        return None
    kind = m.group("kind").lower()
    num = re.escape(m.group("num"))
    if kind.startswith("table"):
        return re.compile(rf"\btable\s*{num}(?![0-9A-Za-z])", re.IGNORECASE)
    return re.compile(rf"\bfig(?:ure|\.)?\s*{num}(?![0-9A-Za-z])", re.IGNORECASE)


def _extract_table_context(
    prose_text: str,
    table_id: str,
    caption_text: str,
    window_lines: int = 8,
    max_chars: int = 2400,
) -> str:
    """Gather float footnotes/legends plus document-wide prose references to this table/figure."""
    if not prose_text:
        return ""
    lines = prose_text.splitlines()
    selected: list[str] = []
    seen: set[str] = set()

    def _add(raw_line: str) -> None:
        cleaned = raw_line.strip()
        if not cleaned or cleaned in seen or (caption_text and cleaned in caption_text):
            return
        seen.add(cleaned)
        selected.append(cleaned)

    ref_re = _float_reference_pattern(caption_text)
    anchor_indices = [i for i, ln in enumerate(lines) if table_id in ln]

    if ref_re is not None:
        # First include a tight local window around the anchor for immediate footnotes/legends.
        for idx in anchor_indices[:1]:
            for ln in lines[max(0, idx - 2) : min(len(lines), idx + 3)]:
                _add(ln)
        # Then pull every prose line across the document that mentions e.g. "Table 1" / "Fig. 2".
        for ln in lines:
            if ref_re.search(ln):
                _add(ln)

    if not selected and anchor_indices:
        idx = anchor_indices[0]
        start = max(0, idx - window_lines)
        end = min(len(lines), idx + window_lines + 1)
        for ln in lines[start:end]:
            _add(ln)

    if not selected:
        return ""
    return "\n".join(selected)[:max_chars]


def _count_table_cells(table_res: Any) -> int:
    return sum(len(row.conditions) for row in table_res.rows)


def _split_large_table(
    table_agent: TableExtractorAgent,
    table_res: Any,
    parts: int,
    min_cells: int,
    **run_kwargs: Any,
) -> Any:
    """Re-read a large table in ``parts`` row ranges so no single response has to list every cell.

    One long response tends to drop or misread whole rows of big screening tables; each part
    call sees the full image (headers included) but only lists its own rows. The split result
    replaces ``table_res`` only if it covers at least as many cells; otherwise the first pass
    is kept. Overlapping rows at part borders are merged later by the sandbox deduplication.
    """
    first_cells = _count_table_cells(table_res)
    if parts <= 1 or first_cells < min_cells:
        return table_res
    table_id = run_kwargs.get("table_id")
    rows: list[Any] = []
    for k in range(1, parts + 1):
        instruction = (
            f"This table is large, so it is read in {parts} parts. Extract ONLY the table rows in "
            f"part {k} of {parts}: divide the table body into {parts} consecutive blocks of rows "
            f"from top to bottom and take block {k}. For every row in this block extract EVERY "
            "tested cell, using the column headers at the top of the table and the legend/"
            "footnotes for all rows. Always populate `solution` with the tested solvent/buffer "
            "name and `volume_ratio: [1]` for neat solvents."
        )
        try:
            part_res = table_agent.run(**run_kwargs, instruction=instruction)
        except Exception as exc:
            logger.warning(
                f"[Orchestrator] Table split part {k}/{parts} failed for [{table_id}] "
                f"(keeping first pass): {type(exc).__name__}: {str(exc)[:200]}"
            )
            return table_res
        rows.extend(part_res.rows)
    split_res = table_res.model_copy(update={"rows": rows})
    split_cells = _count_table_cells(split_res)
    logger.info(
        f"[Orchestrator] Table [{table_id}] split into {parts} parts: "
        f"{first_cells} -> {split_cells} cells"
    )
    return split_res if split_cells >= first_cells else table_res


def apply_refiner_patch(
    entries: Sequence[PeptideLLMEntry], patch: RefinerPatchResult
) -> list[PeptideLLMEntry]:
    """Deterministically apply RefinerPatchResult without ever dropping untouched rows."""
    updated = [e.model_copy(deep=True) for e in entries]
    valid_fields = set(PeptideLLMEntry.model_fields.keys())

    # 1. Apply targeted field updates
    for upd in patch.update_fields:
        if not (0 <= upd.entry_index < len(updated)):
            logger.warning(f"[RefinerPatch] Skipping out-of-range index {upd.entry_index}")
            continue
        if upd.field not in valid_fields:
            logger.warning(f"[RefinerPatch] Skipping unknown field '{upd.field}'")
            continue
        candidate_data = updated[upd.entry_index].model_dump()
        candidate_data[upd.field] = upd.value
        try:
            updated[upd.entry_index] = PeptideLLMEntry(**candidate_data)
        except (ValueError, TypeError) as e:
            logger.warning(
                f"[RefinerPatch] Failed to apply {upd.field}={upd.value!r} on entry {upd.entry_index}: {e}"
            )

    # 2. Remove explicitly flagged hallucinated indices
    delete_set = {i for i in patch.delete_indices if 0 <= i < len(updated)}
    result = [e for idx, e in enumerate(updated) if idx not in delete_set]

    # 3. Append newly recovered entries
    if patch.add_entries:
        result.extend(patch.add_entries)

    return result


class ExtractionOrchestrator:
    """Deterministic state-graph orchestrator for multi-agent peptide extraction.

    Execution stages:
    1. Input decomposition (plain text, multimodal prose + table images, or raw PDF)
    2. Stage 1 — Entity & Alias Scout + Paper-Wide Shared Conditions
    3. Stage 2 — Scoped Extraction (Per-Table Image Workers + Prose Worker)
    4. Stage 3 — Deterministic Chemistry & Schema Sandbox (normalize, validate, dedup)
    5. Stage 4 — Evidence-Independent Review -> Patch-Based Refine Loop (bounded rounds)
    """

    def __init__(self, config: AgenticExtractionConfig | None = None):
        self.config = config or AgenticExtractionConfig()

    def _decompose_input(
        self, paper_content: str | bytes | Path | list[dict[str, Any]]
    ) -> tuple[
        str | bytes | Path,
        list[tuple[str, str, dict[str, Any]]],
        list[tuple[str, str, dict[str, Any]]],
    ]:
        if isinstance(paper_content, list):
            prose_text, table_items, figure_items = _split_blocks_for_visual_extraction(
                paper_content
            )
            return prose_text, table_items, figure_items
        return paper_content, [], []

    def run_with_trace(
        self,
        paper_content: str | bytes | Path | list[dict[str, Any]],
        filename: str = "paper.pdf",
    ) -> AgenticExtractionTrace:
        """Execute the full multi-agent workflow and return an auditable trace + final entries."""
        trace = AgenticExtractionTrace()
        prose_or_raw, table_items, figure_items = self._decompose_input(paper_content)
        is_binary_pdf = isinstance(prose_or_raw, (bytes, Path))
        source_text = prose_or_raw if isinstance(prose_or_raw, str) else ""

        scheme_images = [
            item
            for item in figure_items
            if self.config.attach_schemes_to_scout and _is_scheme_figure(item[1])
        ]

        # ------------------------------------------------------------------
        # Stage 1: Entity & Alias Scout (+ paper-wide shared conditions)
        # ------------------------------------------------------------------
        registry: EntityRegistryResult | None = None
        if self.config.enable_entity_scout:
            logger.info(
                f"[Orchestrator] Stage 1: Running EntityScoutAgent for {filename} "
                f"(schemes={len(scheme_images)})"
            )
            scout = EntityScoutAgent(self.config)
            try:
                registry = scout.run(
                    prose_or_raw,
                    filename=filename,
                    scheme_images=scheme_images or None,
                )
            except Exception as exc:
                # Tables/figures/prose can still be read without the alias registry.
                _record_stage_error(trace, "entity_scout", filename, exc)
                registry = None
            if registry is not None:
                trace.entity_registry = registry
                logger.info(
                    f"[Orchestrator] Scout identified {len(registry.peptides)} peptide alias(es)."
                )

        shared_defaults = (
            registry.shared_conditions
            if registry is not None
            else SharedExperimentalConditions()
        )

        # ------------------------------------------------------------------
        # Stage 2: Scoped Extraction (Per-Table + Per-Figure -> Prose)
        # ------------------------------------------------------------------
        active_figures = (
            [item for item in figure_items if not _is_pure_scheme_figure(item[1])]
            if self.config.enable_figure_extraction
            else []
        )
        skipped_schemes = len(figure_items) - len(active_figures) if self.config.enable_figure_extraction else 0
        logger.info(
            f"[Orchestrator] Stage 2: Running extraction "
            f"(tables={len(table_items)}, figures={len(active_figures)}, "
            f"schemes_skipped={skipped_schemes}) for {filename}"
        )
        all_entries: list[PeptideLLMEntry] = []
        visual_entries: list[PeptideLLMEntry] = []

        def _table_job(item: tuple[str, str, dict[str, Any]]) -> list[PeptideLLMEntry] | None:
            table_id, caption_text, image_block = item
            table_ctx = _extract_table_context(source_text, table_id, caption_text)
            try:
                table_res = table_agent.run(
                    table_id=table_id,
                    caption_text=caption_text,
                    image_block=image_block,
                    registry=registry,
                    table_context=table_ctx,
                    filename=filename,
                )
            except Exception as exc:
                # One malformed/degenerate response must not discard the whole paper.
                logger.warning(
                    f"[Orchestrator] Skipping table [{table_id}] in {filename}: "
                    f"{type(exc).__name__}: {str(exc)[:200]}"
                )
                return None
            table_res = _split_large_table(
                table_agent,
                table_res,
                self.config.table_split_parts,
                self.config.table_split_min_cells,
                table_id=table_id,
                caption_text=caption_text,
                image_block=image_block,
                registry=registry,
                table_context=table_ctx,
                filename=filename,
            )
            for glean_round in range(self.config.table_gleaning_rounds):
                try:
                    gleaned = table_agent.glean(
                        table_res,
                        table_id=table_id,
                        caption_text=caption_text,
                        image_block=image_block,
                        registry=registry,
                        table_context=table_ctx,
                        filename=filename,
                    )
                except Exception as exc:
                    logger.warning(
                        f"[Orchestrator] Gleaning round {glean_round + 1} failed for table "
                        f"[{table_id}] in {filename}: {type(exc).__name__}: {str(exc)[:200]}"
                    )
                    break
                logger.info(
                    f"[Orchestrator] Gleaning round {glean_round + 1} for table [{table_id}]: "
                    f"+{len(gleaned.rows)} row(s)"
                )
                if not gleaned.rows:
                    break
                table_res = table_res.model_copy(
                    update={"rows": list(table_res.rows) + list(gleaned.rows)}
                )
            return merge_table_result_with_shared(table_res, shared_defaults, table_id)

        def _figure_job(item: tuple[str, str, dict[str, Any]]) -> list[PeptideLLMEntry] | None:
            fig_id, caption_text, image_block = item
            fig_ctx = _extract_table_context(source_text, fig_id, caption_text)
            transcription = None
            if self.config.figure_derender:
                try:
                    transcription = figure_agent.derender(
                        figure_id=fig_id,
                        caption_text=caption_text,
                        image_block=image_block,
                        registry=registry,
                        figure_context=fig_ctx,
                        filename=filename,
                    )
                    logger.info(
                        f"[Orchestrator] Figure [{fig_id}] transcription: kind={transcription.figure_kind}, "
                        f"{len(transcription.points)} point(s)"
                    )
                except Exception as exc:
                    logger.warning(
                        f"[Orchestrator] Figure derender failed for [{fig_id}] in {filename} "
                        f"(continuing without it): {type(exc).__name__}: {str(exc)[:200]}"
                    )
            try:
                fig_res = figure_agent.run(
                    figure_id=fig_id,
                    caption_text=caption_text,
                    image_block=image_block,
                    registry=registry,
                    figure_context=fig_ctx,
                    filename=filename,
                    transcription=transcription,
                )
            except Exception as exc:
                # One malformed/degenerate response must not discard the whole paper.
                logger.warning(
                    f"[Orchestrator] Skipping figure [{fig_id}] in {filename}: "
                    f"{type(exc).__name__}: {str(exc)[:200]}"
                )
                return None
            if not fig_res.rows:
                return []
            return merge_table_result_with_shared(fig_res, shared_defaults, fig_id)

        table_agent = TableExtractorAgent(self.config) if table_items else None
        figure_agent = FigureExtractorAgent(self.config) if active_figures else None
        jobs = [(_table_job, item) for item in table_items] + [
            (_figure_job, item) for item in active_figures
        ]
        workers = min(self.config.max_parallel_visual_calls, len(jobs)) if jobs else 1
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(lambda job: job[0](job[1]), jobs))
        else:
            results = [fn(item) for fn, item in jobs]
        # Merge in input order (tables first, then figures) so output does not depend on timing.
        for (fn, _), res in zip(jobs, results):
            if res is None:
                continue
            if fn is _figure_job:
                trace.figures_processed += 1
            visual_entries.extend(res)

        all_entries.extend(visual_entries)

        prose_agent = ProseExtractorAgent(self.config)
        try:
            prose_result = prose_agent.run(
                prose_or_raw,
                registry=registry,
                tables_extracted_separately=bool(table_items),
                filename=filename,
            )
            all_entries.extend(prose_result.entries)
        except Exception as exc:
            _record_stage_error(trace, "prose", filename, exc)
            if not visual_entries:
                # Nothing at all was extracted: fail the paper instead of saving an
                # empty result that looks like "no peptides in this paper".
                raise

        if trace.stage_errors:
            logger.warning(
                f"[Orchestrator] {filename}: continuing with partial results after "
                f"{len(trace.stage_errors)} failed stage(s): {trace.stage_errors}"
            )

        trace.initial_entry_count = len(all_entries)

        # ------------------------------------------------------------------
        # Stage 3: Deterministic Chemistry & Schema Sandbox
        # ------------------------------------------------------------------
        aliases = registry.peptides if registry is not None else None
        if self.config.enable_chemistry_sandbox:
            all_entries, val_report = sanitize_and_validate_entries(
                all_entries,
                aliases=aliases,
                source_text=source_text,
                default_room_temperature=(
                    self.config.default_room_temperature
                    or self.config.peptideminer_protocol
                ),
                estimate_solvent_ph=(
                    self.config.estimate_solvent_ph
                    or self.config.peptideminer_protocol
                ),
                strict_terminal_and_conjugate_hygiene=(
                    self.config.strict_terminal_and_conjugate_hygiene
                    or self.config.hybrid_protocol
                    or self.config.peptideminer_protocol
                ),
            )
        else:
            val_report = DeterministicValidationReport(
                total_before=len(all_entries), total_after=len(all_entries)
            )
        trace.validation_reports.append(val_report)
        logger.info(
            f"[Orchestrator] Stage 3 Sandbox: {val_report.total_before} -> {val_report.total_after} entries "
            f"(dedup={val_report.duplicates_merged}, auto_fixes={val_report.auto_fixes_applied}, "
            f"has_errors={val_report.has_errors})"
        )

        # ------------------------------------------------------------------
        # Stage 4: Evidence-Independent Review -> Patch-Based Refine Loop
        # ------------------------------------------------------------------
        visual_items = (table_items + active_figures) or None
        if self.config.enable_reviewer and not is_binary_pdf and (source_text.strip() or visual_items):
            reviewer = ReviewerAgent(self.config)
            refiner: RefinerAgent | None = None
            reviewer_visuals = visual_items if self.config.attach_visuals_to_reviewer else None
            refiner_visuals = visual_items if self.config.attach_visuals_to_refiner else None

            for round_idx in range(self.config.max_refinement_rounds + 1):
                try:
                    feedback = reviewer.run(
                        source_text=source_text,
                        entries=all_entries,
                        validation_report=val_report,
                        registry=registry,
                        filename=filename,
                        visual_items=reviewer_visuals,
                    )
                except Exception as exc:
                    # Review is optional polish: keep the sandboxed entries.
                    _record_stage_error(trace, f"reviewer_round_{round_idx}", filename, exc)
                    break
                trace.review_history.append(feedback)
                logger.info(
                    f"[Orchestrator] Stage 4 Review (round {round_idx}): "
                    f"approved={feedback.approved}, trust={feedback.trust_score:.2f}, "
                    f"issues={len(feedback.issues)}, missing_seqs={len(feedback.missing_sequences)}"
                )

                needs_refinement = (
                    not feedback.approved
                    or feedback.trust_score < self.config.min_trust_score
                    or val_report.has_errors
                    or bool(feedback.missing_sequences)
                )
                if not needs_refinement:
                    break
                if round_idx >= self.config.max_refinement_rounds:
                    logger.info(
                        "[Orchestrator] Reached max_refinement_rounds; stopping refinement loop."
                    )
                    break

                if refiner is None:
                    refiner = RefinerAgent(self.config)
                logger.info(
                    f"[Orchestrator] Stage 4 Refine Patch (round {round_idx + 1}) for {filename}"
                )
                try:
                    patch_result = refiner.run(
                        source_text=source_text,
                        entries=all_entries,
                        feedback=feedback,
                        validation_report=val_report,
                        registry=registry,
                        filename=filename,
                        visual_items=refiner_visuals,
                    )
                except Exception as exc:
                    _record_stage_error(trace, f"refiner_round_{round_idx + 1}", filename, exc)
                    break
                trace.refinement_rounds_executed += 1
                all_entries = apply_refiner_patch(all_entries, patch_result)

                if self.config.enable_chemistry_sandbox:
                    all_entries, val_report = sanitize_and_validate_entries(
                        all_entries,
                        aliases=aliases,
                        source_text=source_text,
                        default_room_temperature=(
                            self.config.default_room_temperature
                            or self.config.peptideminer_protocol
                        ),
                        estimate_solvent_ph=(
                            self.config.estimate_solvent_ph
                            or self.config.peptideminer_protocol
                        ),
                        strict_terminal_and_conjugate_hygiene=(
                    self.config.strict_terminal_and_conjugate_hygiene
                    or self.config.hybrid_protocol
                    or self.config.peptideminer_protocol
                ),
                    )
                    trace.validation_reports.append(val_report)

        trace.final_entry_count = len(all_entries)
        trace.result = PeptideExtractionResult(entries=all_entries)
        return trace

    def run(
        self,
        paper_content: str | bytes | Path | list[dict[str, Any]],
        filename: str = "paper.pdf",
    ) -> PeptideExtractionResult:
        """Execute the multi-agent workflow and return PeptideExtractionResult."""
        return self.run_with_trace(paper_content, filename=filename).result


def run_agentic_extraction(
    paper_content: str | bytes | Path | list[dict[str, Any]],
    provider: str = "google_genai",
    model_name: str = "gemma-4-31b-it",
    filename: str = "paper.pdf",
    table_provider: str | None = None,
    table_model_name: str | None = None,
    reviewer_provider: str | None = None,
    reviewer_model_name: str | None = None,
    max_refinement_rounds: int = 1,
    peptideminer_protocol: bool = False,
    hybrid_protocol: bool = False,
    config: AgenticExtractionConfig | None = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
) -> PeptideExtractionResult:
    """Convenience entrypoint for multi-agent peptide extraction."""
    resolved_config = config or AgenticExtractionConfig(
        provider=provider,
        model_name=model_name,
        table_provider=table_provider,
        table_model_name=table_model_name,
        reviewer_provider=reviewer_provider,
        reviewer_model_name=reviewer_model_name,
        max_refinement_rounds=max_refinement_rounds,
        peptideminer_protocol=peptideminer_protocol,
        hybrid_protocol=hybrid_protocol,
        max_retries=max_retries,
        retry_delay=retry_delay,
    )
    orchestrator = ExtractionOrchestrator(resolved_config)
    return orchestrator.run(paper_content, filename=filename)
