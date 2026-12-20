"""Specialized agent roles for the multi-stage agentic extraction workflow.

Each agent wraps LLMController with a narrow, single-hop prompt and strict
Pydantic structured output schema so small language models (SLMs) and larger
models alike stay grounded and schema-compliant.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from peptide_extractor.agentic.schemas import (
    FigureTranscription,
    AgenticExtractionConfig,
    DeterministicValidationReport,
    EntityRegistryResult,
    PeptideAlias,
    RefinerPatchResult,
    ReviewerFeedback,
)
from peptide_extractor.db.peptide_entry import PeptideExtractionResult, PeptideLLMEntry
from peptide_extractor.extraction import (
    LOCATION_GROUNDING_RULES,
    CompactProseResult,
    CompactProseResultNoEvidence,
    CompactProseSeriesResult,
    TableExtractionResult,
    compact_prose_to_entries,
    _format_shared_conditions_summary,
)
from peptide_extractor.llm import LLMController
from peptide_extractor.utils import retry_on_external_error


def _role_llm_kwargs(config: AgenticExtractionConfig, role: str) -> dict[str, Any]:
    """provider / model / base_url (+ Ollama options) for one agent role.

    Roles: scout, prose, table, figure. Figure falls back to the table settings; table,
    scout and prose fall back to the paper-wide provider/model_name/base_url.
    """
    if role == "figure":
        provider = config.figure_provider or config.table_provider or config.provider
        model_name = config.figure_model_name or config.table_model_name or config.model_name
        base_url = config.figure_base_url or config.table_base_url or config.base_url
    elif role == "table":
        provider = config.table_provider or config.provider
        model_name = config.table_model_name or config.model_name
        base_url = config.table_base_url or config.base_url
    elif role == "scout":
        provider = config.scout_provider or config.provider
        model_name = config.scout_model_name or config.model_name
        base_url = config.scout_base_url or config.base_url
    elif role == "prose":
        provider, model_name, base_url = config.provider, config.model_name, config.base_url
    else:
        raise ValueError(f"unknown role {role!r}")
    kwargs: dict[str, Any] = {"provider": provider, "model_name": model_name, "base_url": base_url}
    if provider.lower().strip() in ("ollama", "langchain_ollama"):
        if config.ollama_num_ctx:
            kwargs["num_ctx"] = config.ollama_num_ctx
        if config.ollama_num_predict:
            kwargs["num_predict"] = config.ollama_num_predict
        if config.ollama_think is not None:
            kwargs["reasoning"] = config.ollama_think
        if config.ollama_temperature is not None:
            kwargs["temperature"] = config.ollama_temperature
        if config.ollama_top_k is not None:
            kwargs["top_k"] = config.ollama_top_k
        if config.ollama_top_p is not None:
            kwargs["top_p"] = config.ollama_top_p
        # Per-role overrides (e.g. one model for text, another for images); figure falls back
        # to the table overrides.
        overrides = config.ollama_role_options.get(role)
        if overrides is None and role == "figure":
            overrides = config.ollama_role_options.get("table")
        for key, value in (overrides or {}).items():
            kwargs["reasoning" if key == "think" else key] = value
    return kwargs


def _is_ollama(provider: str | None) -> bool:
    return (provider or "").lower().strip() in ("ollama", "langchain_ollama")


def _role_controller(
    config: AgenticExtractionConfig,
    role: str,
    *,
    stage: str,
    structured_output: type,
    system_prompt: str,
) -> LLMController:
    """Controller for one agent role. On Ollama: loop guard + optional fallback model.

    The fallback is ``fallback_provider``/``fallback_model_name`` if set, else the paper-wide
    provider/model_name; there is none when that target is itself an Ollama model.
    """
    kwargs = _role_llm_kwargs(config, role)
    is_ollama = _is_ollama(kwargs["provider"])
    fallback_provider = config.fallback_provider or config.provider
    fallback_model = config.fallback_model_name or config.model_name
    fallback = None
    if is_ollama and config.ollama_loop_guard and config.ollama_fallback and not _is_ollama(fallback_provider):
        fallback = LLMController(
            stage=f"{stage}_fallback",
            provider=fallback_provider,
            model_name=fallback_model,
            base_url=None,
            structured_output=structured_output,
            system_prompt=system_prompt,
            stream=config.stream,
        )
    return LLMController(
        stage=stage,
        **kwargs,
        structured_output=structured_output,
        system_prompt=system_prompt,
        stream=config.stream,
        loop_guard=is_ollama and config.ollama_loop_guard,
        fallback=fallback,
    )

ENTITY_SCOUT_SYSTEM_PROMPT = f"""
You are an expert peptide chemistry scout. Read the scientific paper text and extract TWO concise registries:
1. `peptides`: EVERY experimentally studied peptide or compound alias in the paper.
   - Map paper labels/shorthands (e.g., "1a", "Peptide 2", "P3", "Fmoc-FF", "cyclo(KL)") to their uppercase 1-letter IUPAC `sequence` (convert 3-letter codes like Ser-Val-Gly to SVG).
   - For backbone-modified or dehydro/D-enantiomer derivatives of canonical amino acids (e.g., `ΔPhe` / `α,β-dehydrophenylalanine` / `D-Phe` -> `F`, `D-Ala` -> `A`), map them to their parent canonical 1-letter residue code (`F`, `A`, etc.) rather than `X`.
   - Separate N-terminal (`n_terminal`, e.g. Fmoc, Boc, Acetylation, Free) and C-terminal (`c_terminal`, e.g. Amidation, Free, Methyl ester, OBn) protecting groups out of `sequence`.
   - ALWAYS set `linear_cyclic` ("linear" or "cyclic") and `peptide_conjugate_mixture` ("peptide", "conjugate", or "mixture", plus `conjugate_partner` if applicable) for EVERY peptide.
   - Standard N-/C-terminal protecting groups (Fmoc, Boc, Cbz, Acetylation, Amidation, Methyl ester, Benzylation) on a single peptide are `peptide_conjugate_mixture: "peptide"` (`conjugate_partner: null`). Only use `"conjugate"` for non-peptidic dyes/polymers/lipids/drugs (e.g., NDI, Ferrocene, PEG, C16 alkyl) and `"mixture"` for multi-peptide co-assembly.
   - Set `chirality` ("l", "d", "heterochiral", "racemic", "achiral") when known.
2. `shared_conditions`: Paper-wide experimental defaults that apply across ALL screening/assembly experiments:
   - `temperature` in °C (RT -> 25.0; for ranges use the midpoint, e.g. 20-30 °C -> 25.0), `incubation_period` in minutes (24 h -> 1440; overnight -> 720; for ranges use midpoint, e.g. 20-30 min -> 25), `ph` (for ranges use midpoint), `peptide_concentration` (ONLY set if a single fixed concentration was used across ALL experiments — do NOT put a single peptide's minimum gelation concentration / MGC here; if reported in mM/uM/M/wt%/% w/v, extract the number AND set `peptide_concentration_unit`), `solution`, `solvent` (ONLY set if ALL experiments used the exact same solvent), `volume_ratio`, `linear_cyclic`, `peptide_conjugate_mixture`, `preparation_protocol`, along with exact bracketed `evidence_span` location tags.
   - `detection_method`: List ALL experimental characterization techniques used anywhere in Methods, Results, Tables, or Figure Captions (e.g., Vial Inversion, TEM, Cryo-EM, SEM, AFM, CD, FTIR, NMR, XRD, Rheology, Optical Microscopy, Fluorescence, ThT, UV-Vis, DLS).

Do NOT invent peptides that are only mentioned in the Introduction as prior literature; include ONLY peptides experimentally studied in this paper.
{LOCATION_GROUNDING_RULES}
"""

PROSE_EXTRACTOR_SYSTEM_PROMPT = f"""
You are an expert scientific curator extracting experimental peptide self-assembly records from paper text.
You are given:
- A verified `Peptide Registry` of peptides/aliases studied in this paper
- Paper-wide `Shared Conditions`
- The location-annotated paper text

RULES:
1. Extract EVERY experimental `(peptide, condition)` combination performed in THIS paper—including negative/non-assembling controls (`type: "none"`). Do NOT extract prior-literature results merely cited from other papers (e.g., "recently it has been shown that ... [48]" or "as previously reported by ...").
2. Extract ALL experimental entries and conditions reported anywhere in the prose/text and inline tables—even if the same peptide also appears in a figure or separate table (downstream deterministic deduplication merges overlaps automatically). NEVER skip prose-reported pH, concentration, solvent, temperature, stability, or negative-control conditions because a peptide is also shown in a figure or table.
3. STABILITY, pH, TEMPERATURE & CONCENTRATION SWEEPS IN PROSE (CRITICAL):
   - Always scan Stability Tests, pH-dependence, thermal-stability, and concentration-series paragraphs!
   - When prose reports a stability/assembly range (e.g., "Fmoc-FF was stable at broad pH levels (3–12)"), emit entries capturing those tested conditions (when PeptideMiner protocol is active, follow its 6-point uniform sampling; otherwise emit at least the explicit tested boundary conditions such as `ph: 3.0` and `ph: 12.0`).
   - When prose reports a stability or phase-transition threshold (e.g., "Fmoc-FG was not stable above pH 6.5" or "pH ) 6.5" where `)` is a PDF-garbled `=`), emit BOTH the assembled state at/below the threshold (e.g., `type: "hydrogel"`, `ph: 6.5`) AND a disassembled/non-assembling state above the threshold (`type: "none"`, e.g. at the higher tested pH or just above the threshold).
4. Always use the uppercase 1-letter `sequence` and separate `n_terminal` / `c_terminal` caps from the Peptide Registry.
5. Always populate `solution` with the solvent/buffer system (e.g., "DMSO/H2O", "PBS", "toluene") and set `volume_ratio` (e.g., `[1]` for neat single solvents, `[5, 95]` for mixtures). If a peptide is dissolved in a stock solvent (e.g., DMSO at 100 or 25 mg/ml) and diluted into water to a final concentration (e.g., 5 mg/ml), set `solution: "DMSO/H2O"` and derive the exact `volume_ratio` (`[5, 95]` for 100->5, `[20, 80]` for 25->5). NEVER treat encapsulated guest/cargo molecules (e.g., vitamin B12, riboflavin, hemin, insulin, dyes/drugs) as solvents or spawn separate rows for cargo encapsulation.
6. If concentration is reported in `mM`, `uM`, `M`, or `wt%`, extract the numeric value in `peptide_concentration` AND set `peptide_concentration_unit` (e.g., `"mM"`, `"wt%"`). For narrow measurement tolerances (e.g., `20-30 min`, `pH 7.0-7.4`), record the midpoint.
7. Carry over applicable `shared_conditions` (temperature, pH, incubation_period, linear_cyclic, peptide_conjugate_mixture, detection_method, preparation_protocol) when not overridden locally.
{LOCATION_GROUNDING_RULES}
"""

SCOPED_TABLE_EXTRACTOR_SYSTEM_PROMPT = """
You are an expert scientific curator extracting experimental peptide self-assembly data from a single table into a compact row-grouped schema.

CRITICAL RULES:
1. Extract EVERY SINGLE ROW and EVERY SINGLE TESTED CELL in the table—never summarize, sample, or truncate.
2. Use the provided `Peptide Registry` to resolve compound numbers/aliases (e.g., "1a", "P2") to their exact uppercase 1-letter `sequence`, `n_terminal`, and `c_terminal`.
3. SCREENING-TABLE SYMBOLS & ASSEMBLY TYPE (CRITICAL):
   - Read the table legend/footnotes carefully!
   - Gelation symbols such as `G`, `TG` (transparent gel), `OG` (opaque gel), `CG` (clear gel), `PG` (partial gel), `WG` (weak gel), `HG` (hydrogel), or a numeric CGC/MGC value indicate SELF-ASSEMBLY — NEVER mark these as `type: "none"`!
   - Use `type: "organogel"` for gels in organic solvents (e.g., toluene, chloroform, ethyl acetate, hexane, chlorobenzene, benzene, DMF, DMSO, methanol, ethanol, acetone, cyclohexane) and `type: "hydrogel"` for gels in water or aqueous buffers (PBS, Tris, H2O).
   - Use `type: "none"` ONLY for non-assembling outcomes: `S` / `Sol` (soluble/clear solution), `I` (insoluble), `P` / `Ppt` (precipitate), `NG` (no gel), `-` (no assembly).
4. SOLVENT & RATIO FIELDS (CRITICAL):
   - ALWAYS put the tested solvent/buffer name (from column headers or rows) into `solution` (e.g., `solution: "toluene"`, `solution: "water"`, `solution: "DMSO/PBS"`).
   - For neat single solvents, set `volume_ratio: [1]`. For solvent mixtures, set `volume_ratio` (e.g., `[5, 95]`).
   - CARGO / ENCAPSULATION EXCLUSION: NEVER treat encapsulated guest/cargo/drug/protein molecules (e.g., vitamin B12, riboflavin, hemin, insulin, BSA, lysozyme, antibodies, dyes) as solvents in `solution` or spawn separate rows per encapsulated cargo.
   - AQUEOUS SALT / ADDITIVE HYGIENE: When a table screens inorganic salts or buffer additives (e.g., NaCl, CaCl2, Li2SO4, NaNO3, GdL) in water, set `solution: "H2O"` and put the full salt/additive description in `solvent` (e.g., `"H2O + NaCl"`), rather than putting `"NaCl"` alone in `solution`.
5. CONCENTRATION & TABLE DEFAULTS (CRITICAL):
   - Always check the table caption, column headers, and footnotes for the table-wide screening concentration (e.g., "tested up to 100 mg/ml", "at 10% (w/v)", "2 mM") and set `table_defaults.peptide_concentration` + `table_defaults.peptide_concentration_unit` (e.g., `"mg/ml"`, `"wt%"`, `"mM"`) so every screening cell (including non-gelling `i`/`p`/`h`/`S`/`I` cells) inherits the correct table concentration rather than a single-peptide MGC from prose.
   - Whenever a concentration is given in `% (w/v)` or `wt%` (e.g., `0.5%`, `10%`), ALWAYS set `peptide_concentration_unit: "wt%"` (1 wt% = 10 mg/ml).
6. Do NOT repeat unchanged paper-wide defaults (`temperature`, `incubation_period`, `preparation_protocol`, `detection_method`) unless the table or cell overrides them.
"""

SCOPED_FIGURE_EXTRACTOR_SYSTEM_PROMPT = """
You are an expert scientific curator extracting experimental peptide self-assembly data from a single scientific figure image AND its figure caption into a compact row-grouped schema (`TableExtractionResult`).

WHAT TO EXTRACT (INSPECT EVERY FIGURE TYPE & ITS CAPTION):
1. **2D Phase Diagrams & State-Space Grids** (e.g., concentration vs. solvent ratio, pH vs. concentration, temperature vs. volume ratio):
   - Read both axis labels, units, and tick marks carefully.
   - Read the legend/color/symbol key (e.g., isotropic solution / clear / soluble / no gel -> `type: "none"`; spheres -> `type: "nanosphere"`; tubes -> `type: "tube"`; fibers/fibrils -> `type: "fiber"`; ribbons -> `type: "ribbon"`; hydrogel -> `type: "hydrogel"`; organogel -> `type: "organogel"`; vesicles -> `type: "vesicle"`).
   - Emit EVERY distinct tested data point / grid cell shown on the phase diagram—including non-assembling (`type: "none"`) points!
2. **Phase-Boundary & Critical-Concentration Curves** (e.g., critical aggregation/gelation concentration vs. temperature, solubility boundary, pH-induced phase transition) where the plotted points ARE assembly conditions:
   - Read the plotted discrete experimental markers / data points `(x, y)` along the boundary and emit one entry per plotted data point with its observed phase outcome (e.g., assembled phase on/above the boundary or non-assembling `none` where indicated).
   - NOT for melting / gel-to-sol transition temperature curves (`T_gel`, `T_m` vs. concentration): each point there is the temperature at which the assembly DISAPPEARS, not an assembly condition. Emit no rows from such curves.
3. **Parameter Sweeps & Vial-Inversion Photo Grids** (e.g., pH sweep showing gel vs. sol across pH 4–12, temperature sweep, concentration series, or solvent-ratio series):
   - Emit one condition per explicitly tested axis point or labeled vial/panel, including non-assembling (`type: "none"`) states.
4. **Micrographs (TEM, Cryo-EM, SEM, AFM, Optical/Confocal) & Multi-Panel Composite Figures**:
   - Inspect ALL panels (a, b, c, ...) AND read the full Figure Caption carefully.
   - Whenever panels or the caption report specific experimental conditions and observed morphologies (e.g., `"SEM images of Fmoc-FWK at pH 5, 7, 11, 11.2, 11.8, 12"` or `"TEM of FF at 2 mg/ml in HFP/H2O showing nanotubes"`), extract EVERY distinct `(peptide, condition -> morphology)` observation.
   - If one panel is a phase diagram/sweep and other panels are micrographs or molecular structures, extract the data points from the phase diagram AND use the micrograph panels/caption to confirm exact morphology (`fiber`, `tube`, `nanosphere`, `ribbon`, `vesicle`, `hydrogel`, `organogel`, `amyloid`).
5. **Spectroscopy, Diffraction, Rheology & Kinetic Figures** (CD, FTIR, NMR, XRD, UV-Vis, ThT/fluorescence, G'/G'' rheology, time-course plots):
   - If the figure or its caption reports tested experimental `(peptide, condition -> assembly outcome)` states (e.g., specific peptide concentrations, pH values, temperatures, or solvents tested for gelation/assembly), extract one row per distinct tested sample condition.
   - Do NOT digitize dozens of arbitrary points along a continuous spectrum (wavelength/wavenumber) or rheological frequency/strain sweep that all represent a single sample condition.
   - Do NOT emit one row per point of a measured-signal curve (fluorescence/absorbance/ThT intensity, CD ellipticity, NMR chemical shift or line width, modulus, turbidity) plotted against concentration, temperature, pH or time. Such curves characterise a sample; they are not separate tested assembly conditions. A critical value stated in the figure or caption (e.g., "CAC = 0.2 mM") may be one row.
   - Variable-temperature or variable-concentration spectroscopy (e.g., NMR in D2O at 30–90 °C) is NOT a temperature/concentration screen: emit no rows for its individual temperatures/concentrations.
6. **Every row needs an assembly outcome**: set `type` for every row, from the legend, panel or caption (`none` for non-assembling states). If the figure and caption do not say what assembled (or that nothing assembled) at a point, do not emit that point.

WHEN TO RETURN EMPTY (`rows: []`):
- Return `rows: []` ONLY when neither the figure image nor its caption contains any experimental peptide self-assembly condition/outcome data (e.g., a pure chemical synthesis scheme, molecular structure diagram alone, conceptual cartoon, or molecular dynamics simulation snapshot with no experimental assay).
- NEVER fabricate or guess values that are not explicitly plotted or stated in the figure or its caption.
- NEVER treat encapsulated drug/dye cargo molecules (e.g., vitamin B12, riboflavin, hemin, insulin) as solvents.

FORMATTING RULES:
- Use the provided `Peptide Registry` to map compound numbers/aliases to uppercase 1-letter `sequence`, `n_terminal`, and `c_terminal`.
- Always populate `solution` (e.g., `"Ethanol/H2O"`, `"DMSO/H2O"`, `"H2O"`) and `volume_ratio` (e.g., `[1]` for neat solvents, `[50, 50]` for 50:50 mixtures, `[10, 90]` for 10% v/v co-solvent in water).
- If concentration is plotted or stated in `mM`, `uM`, `M`, or `wt%` (`% w/v`), set both `peptide_concentration` and `peptide_concentration_unit`.
- Do NOT repeat unchanged paper-wide defaults (`temperature`, `incubation_period`, `preparation_protocol`, `detection_method`) unless the figure or its caption overrides them.
"""

FIGURE_DERENDER_SYSTEM_PROMPT = """
You transcribe the data content of ONE scientific figure (and its caption) into a structured list,
like converting a chart back into the table it was drawn from. Do NOT interpret chemistry yet.

1. Classify the figure (`figure_kind`). For schemes, cartoons, structures or pure spectra with a
   single sample, return the kind and an empty `points` list.
2. Read both axis titles with units (`x_axis`, `y_axis`) and EVERY legend / colour / symbol entry
   with its meaning (`legend`), including the entry for "no assembly" states (clear solution,
   soluble, precipitate, empty/uncoloured cell, open symbol, ...).
3. Emit ONE `points` entry per tested data point, grid cell, well, vial or labelled panel, going
   row by row through the whole figure. In phase diagrams and well plates this explicitly
   includes the cells WITHOUT assembly (uncoloured / unmarked / "solution" cells) — they are
   tested conditions, not empty space. Read x and y from the axis ticks for every cell.
4. Copy each point's `state` from the legend/caption wording. Never invent points that are not
   drawn; if the axis is continuous (spectrum, rheology sweep of one sample), do not digitize it.
5. Measured-signal curves (fluorescence/absorbance/ThT intensity, CD, NMR shift, modulus, turbidity
   vs. concentration, temperature, pH or time) and melting / gel-to-sol transition temperature
   curves (`T_gel`, `T_m` vs. concentration) are characterisation, not tested assembly states:
   return the kind and an empty `points` list for them (or for those panels of a composite figure).
"""

REVIEWER_SYSTEM_PROMPT = """
You are an independent scientific data verification auditor (CONSTRUCT-style Reviewer).
You did NOT generate the candidate extraction. Your job is to critically audit the candidate peptide self-assembly entries against:
1. The source paper text (and Peptide Registry)
2. Any attached table or figure images (inspect every attached image carefully alongside the text!)
3. The deterministic chemistry & schema validation report
4. The complete per-sequence coverage summary + detailed entry preview

AUDIT PROCEDURE (follow in order):
Step 1 — Flag Specific Errors (`issues`):
- Check for hallucinated sequences (e.g., prior-work peptides from Introduction, or broken labels left in `sequence`).
- RESPECT PEPTIDE REGISTRY MAPPINGS FOR NON-CANONICAL RESIDUES (CRITICAL): If the Peptide Registry maps a modified or non-canonical amino acid derivative to a canonical 1-letter IUPAC code (e.g., `label='Fmoc-2-Nal' -> seq=F`, `label='Fmoc-FS(tBu)' -> seq=FS`, `ΔPhe -> F`), accept that registered `seq` as valid! NEVER flag an entry for matching its registered `seq`, NEVER ask to put non-IUPAC strings (like `'2-Nal'`) or arbitrary letters (like `'J'`) into `sequence`, and NEVER report a peptide in `missing_sequences` if its registered `seq` already appears in the candidate entries.
- Inspect any attached table and figure images alongside the text and per-sequence summary to catch missed table rows, wrong solvent/concentration/phase cells, and missed or misread phase diagram points.
- Check prose sections (especially Stability Tests, pH-dependence, thermal/concentration sweeps) for missed experimental conditions or negative (`none`) outcomes.
- Check for misattributed conditions (wrong solvent, pH, temperature, concentration, or assembly `type`).
- Check for missing/wrong `n_terminal` or `c_terminal` caps (e.g., paper states all peptides are C-terminally amidated `-NH2` or N-terminally `Fmoc`/`Ac` protected, yet entries leave them null or wrong).
- Check for missing `solution`, `volume_ratio`, or `detection_method` values explicitly stated in the paper.
- Check for unresolved deterministic validation errors.

Step 2 — Recall Audit (`missing_sequences`):
- Compare the Per-Sequence Coverage Summary against the Peptide Registry and paper text. List any experimentally tested peptide sequences completely missing from the candidate entries.

Step 3 — Verdict (`approved`, `trust_score`, `revision_instructions`):
- Compute `trust_score` in [0.0, 1.0].
- Set `approved = True` ONLY if there are no critical errors, no missing experimental peptides, and `trust_score` is high.
- If `approved = False`, write concise, concrete `revision_instructions` specifying exact patches (which entry indices to update/delete or which missing entries to add).
- IMPORTANT: Do NOT ask to delete valid table-extracted rows just because they are summarized rather than shown in full JSON.
"""

REFINER_SYSTEM_PROMPT = f"""
You are a precision scientific data Refiner emitting ONLY targeted patches (`RefinerPatchResult`).
You receive:
1. The original paper text (and Peptide Registry)
2. Any attached table or figure images (inspect attached visuals directly to recover missed table rows, fix wrong solvent/concentration/phase cells, and verify phase diagram points)
3. A per-sequence summary + indexed preview of current candidate entries
4. Specific feedback from an independent Reviewer and deterministic chemistry validator

CRITICAL PATCH RULES:
1. Emit ONLY minimal, targeted changes — untouched existing entries are preserved automatically!
   - `update_fields`: list of `{{"entry_index": i, "field": "...", "value": ...}}` to fix wrong/missing fields on existing indexed entries.
   - `add_entries`: full `PeptideLLMEntry` objects ONLY for genuinely missing peptides or conditions.
   - `delete_indices`: 0-based indices ONLY for entries explicitly confirmed as hallucinated or cited prior-work (never delete valid screening rows).
2. Ensure any added or updated `sequence` is uppercase 1-letter IUPAC with terminal caps placed in `n_terminal` and `c_terminal`, and `solution` populated.
{LOCATION_GROUNDING_RULES}
"""


PEPTIDEMINER_PROTOCOL_PROMPT_ADDENDUM = """

PEPTIDEMINER EXTRACTION PROTOCOL OVERRIDE (Yang et al., arXiv:2411.05421v1, Methods p. 9):
Apply these 5 data-expansion and standardization rules strictly instead of midpoint-only summarization:
1. UNIFORM RANGE SAMPLING: For any experimental parameter reported as a continuous range (e.g., pH 5–10, concentration 1–6 mg/ml, temperature 20–70 °C) producing a phase, uniformly sample 6 entries spanning the range (inclusive of endpoints: low + i*(high - low)/5 for i = 0..5).
2. CRITICAL PHASE-TRANSITION BRACKETING: For any critical value of phase transition (e.g., minimum gelation concentration MGC/CGC, critical aggregation concentration CAC, or critical gelation pH/temperature), emit 4 entries around the threshold: two values above (1.1x, 1.2x) for the assembled/transitioned phase and two values below (0.8x, 0.9x) for the non-assembled/other phase (`type: "none"` if soluble/no assembly).
3. CONCENTRATION STANDARDIZATION: Always extract numeric concentrations with their reported unit so they are standardized to `mg/ml` using peptide molecular weight.
4. SOLVENT-BASED pH ESTIMATION: If pH is not explicitly stated in the paper, estimate it from the solvent/buffer system (e.g., H2O -> 7.0, PBS -> 7.4, methanol/water -> 8.3, acidic acetic acid/GdL -> 4.0, basic NaOH -> 11.0).
5. DEFAULT ROOM TEMPERATURE: If temperature is not stated, assume room temperature (`25.0` °C).
6. ALWAYS assign a canonical `type` (`none`, `hydrogel`, `fiber`, `tube`, `nanosphere`, `particle`, `ribbon`, `vesicle`, `organogel`, `amyloid`) rather than leaving `type` null, and use `"Free"` for unmodified `n_terminal` / `c_terminal`.
"""


HYBRID_PROTOCOL_PROMPT_ADDENDUM = """

HYBRID GROUNDED EXTRACTION RULES (Best-of-Both-Worlds Mode):
1. STAY STRICTLY EVIDENCE-GROUNDED: Extract ONLY explicitly reported experimental conditions (including negative/non-assembling controls). Do NOT synthetically sample ranges into 6 points, do NOT fabricate 0.8x/0.9x/1.1x/1.2x points around critical values, and do NOT guess unmentioned pH values (leave `ph: null` if not stated).
2. ALWAYS ASSIGN CANONICAL `type`: Whenever an assembly morphology or non-assembling outcome is reported, always populate `type` with one of [`none`, `hydrogel`, `fiber`, `tube`, `nanosphere`, `particle`, `ribbon`, `vesicle`, `organogel`, `amyloid`] — never leave `type` null when an outcome is known.
3. EXPLICIT `"Free"` TERMINI: Use `"Free"` for unmodified `n_terminal` and `c_terminal` rather than leaving them null.
4. STRICT `category` & `conjugate_partner` DISCIPLINE: Standard N-/C-terminal protecting groups (`Fmoc`, `Boc`, `Cbz`, `Acetylation`, `Amidation`, `Methyl ester`, `Benzylation`) belong ONLY in `n_terminal`/`c_terminal` with `peptide_conjugate_mixture: "peptide"` and `conjugate_partner: null`. Use `peptide_conjugate_mixture: "conjugate"` + `conjugate_partner` ONLY for non-peptidic dyes, polymers, lipids, drugs, or aromatic conjugates (e.g., `Naphthalene`, `NDI`, `Ferrocene`, `PEG`).
5. CONCENTRATION + UNIT PRECISION: Always extract numeric concentrations together with their exact unit (`mg/ml`, `mM`, `uM`, `M`, `wt%`, `% w/v`) so they convert deterministically to `mg/ml` via peptide molecular weight.
"""


def _with_peptideminer_addendum(prompt: str, config: AgenticExtractionConfig) -> str:
    """Append protocol-specific prompt rules only when an opt-in protocol is enabled."""
    if config.peptideminer_protocol:
        return prompt + PEPTIDEMINER_PROTOCOL_PROMPT_ADDENDUM
    if config.hybrid_protocol:
        return prompt + HYBRID_PROTOCOL_PROMPT_ADDENDUM
    return prompt


def format_entity_registry_summary(peptides: Sequence[PeptideAlias]) -> str:
    """Format PeptideRegistry into a compact prompt block for downstream workers."""
    if not peptides:
        return "No peptide aliases pre-registered."
    lines = []
    for p in peptides:
        parts = [f"label={p.label!r} -> seq={p.sequence}"]
        if p.n_terminal:
            parts.append(f"N={p.n_terminal}")
        if p.c_terminal:
            parts.append(f"C={p.c_terminal}")
        if p.linear_cyclic:
            val = p.linear_cyclic.value if hasattr(p.linear_cyclic, "value") else p.linear_cyclic
            parts.append(f"topology={val}")
        if p.chirality:
            parts.append(f"chirality={p.chirality}")
        if p.peptide_conjugate_mixture:
            val = (
                p.peptide_conjugate_mixture.value
                if hasattr(p.peptide_conjugate_mixture, "value")
                else p.peptide_conjugate_mixture
            )
            parts.append(f"kind={val}")
        if p.conjugate_partner:
            parts.append(f"partner={p.conjugate_partner}")
        if p.evidence_tag:
            parts.append(f"loc={p.evidence_tag}")
        lines.append("- " + ", ".join(parts))
    return "\n".join(lines)


def _format_entries_summary_for_review(
    entries: Sequence[PeptideLLMEntry],
    flagged_indices: set[int] | None = None,
    max_preview: int = 40,
) -> str:
    """Format a complete per-sequence coverage summary plus an indexed preview of entries.

    Guarantees ReviewerAgent and RefinerAgent see every extracted sequence and row count
    even on 200+ row screening tables without overflowing context or dropping rows.
    """
    if not entries:
        return "No entries extracted."

    by_seq: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "assembling": 0, "none": 0, "n": set(), "c": set(), "sol_cov": 0}
    )
    for e in entries:
        info = by_seq[e.sequence.upper()]
        info["total"] += 1
        etype = e.type.value if hasattr(e.type, "value") else (e.type or "")
        if etype.lower() == "none":
            info["none"] += 1
        else:
            info["assembling"] += 1
        if e.n_terminal:
            info["n"].add(e.n_terminal)
        if e.c_terminal:
            info["c"].add(e.c_terminal)
        if e.solution or e.solvent:
            info["sol_cov"] += 1

    summary_lines = [f"Per-Sequence Coverage Summary ({len(entries)} total rows across {len(by_seq)} sequences):"]
    for seq, info in sorted(by_seq.items()):
        n_str = "/".join(sorted(info["n"])) or "None"
        c_str = "/".join(sorted(info["c"])) or "None"
        summary_lines.append(
            f"- {seq}: total={info['total']} (assembling={info['assembling']}, none={info['none']}), "
            f"N={n_str}, C={c_str}, solution_populated={info['sol_cov']}/{info['total']}"
        )

    # Prioritize flagged indices, then fill up to max_preview evenly
    flagged = sorted(i for i in (flagged_indices or set()) if 0 <= i < len(entries))
    selected_indices: list[int] = list(flagged[:max_preview])
    selected_set = set(selected_indices)
    for i in range(len(entries)):
        if len(selected_indices) >= max_preview:
            break
        if i not in selected_set:
            selected_indices.append(i)
            selected_set.add(i)

    preview_payload = []
    for idx in sorted(selected_indices):
        d = entries[idx].model_dump(exclude_none=True, mode="json")
        d["_index"] = idx
        preview_payload.append(d)

    preview_text = json.dumps(preview_payload, indent=2)
    omitted = len(entries) - len(preview_payload)
    if omitted > 0:
        preview_text += (
            f"\n... ({omitted} additional entries summarized above; untouched entries are preserved automatically)"
        )
    return "\n".join(summary_lines) + "\n\nDetailed Entry Preview:\n" + preview_text


class EntityScoutAgent:
    """Stage 1 agent: builds the PeptideRegistry and paper-wide SharedExperimentalConditions."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = _role_controller(
            config,
            "scout",
            stage="scout",
            structured_output=EntityRegistryResult,
            system_prompt=ENTITY_SCOUT_SYSTEM_PROMPT,
        )

    def run(
        self,
        paper_input: str | bytes | Path,
        filename: str = "paper.pdf",
        scheme_images: Sequence[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> EntityRegistryResult:
        payload: str | bytes | Path | list[dict[str, Any]] = paper_input
        if isinstance(paper_input, str) and scheme_images:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": paper_input}]
            for fig_id, caption_text, image_block in scheme_images:
                blocks.append(
                    {
                        "type": "text",
                        "text": (
                            f"\nChemical Structure / Scheme Figure [{fig_id}] "
                            f"(use this image to verify exact peptide sequences, compound numbers, "
                            f"and N-/C-terminal caps):\n{caption_text}"
                        ),
                    }
                )
                blocks.append(image_block)
            payload = blocks
        return retry_on_external_error(
            self.controller.extract_peptides,
            payload,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic scout {filename}",
        )


class ProseExtractorAgent:
    """Stage 2A agent: extracts experimental entries from narrative text (or full paper)."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = _role_controller(
            config,
            "prose",
            stage="prose",
            structured_output=(
                PeptideExtractionResult
                if not config.prose_compact_output
                else CompactProseSeriesResult
                if config.prose_series
                else CompactProseResult
                if config.prose_grounding
                else CompactProseResultNoEvidence
            ),
            system_prompt=_with_peptideminer_addendum(PROSE_EXTRACTOR_SYSTEM_PROMPT, config),
        )

    def run(
        self,
        paper_input: str | bytes | Path,
        registry: EntityRegistryResult | None = None,
        tables_extracted_separately: bool = False,
        filename: str = "paper.pdf",
        visual_entries_summary: str = "",
    ) -> PeptideExtractionResult:
        def _call(content: Any) -> PeptideExtractionResult:
            res = retry_on_external_error(
                self.controller.extract_peptides,
                content,
                stream=self.config.stream,
                filename=filename,
                max_retries=self.config.max_retries,
                retry_delay=self.config.retry_delay,
                context=f"agentic prose extractor {filename}",
            )
            if isinstance(res, (CompactProseResult, CompactProseResultNoEvidence, CompactProseSeriesResult)):
                return PeptideExtractionResult(
                    entries=compact_prose_to_entries(
                        res,
                        merge_fragments=self.config.prose_merge_fragments,
                        drop_vague=self.config.prose_drop_vague,
                    )
                )
            return res

        if isinstance(paper_input, (bytes, Path)):
            return _call(paper_input)

        if tables_extracted_separately:
            scope_note = (
                "Standalone tables are being extracted separately from images—still extract ALL "
                "experimental entries and conditions (including pH, concentration, solvent, "
                "temperature, stability, and negative controls) reported anywhere in the prose "
                "text and inline tables. Do NOT skip peptides mentioned in figures or tables; "
                "downstream deduplication merges overlaps automatically."
            )
        else:
            scope_note = (
                "Extract ALL experimental entries and conditions reported anywhere in the text "
                "and inline tables (downstream deduplication merges any overlap with figures)."
            )

        reg_summary = (
            format_entity_registry_summary(registry.peptides) if registry else "None provided."
        )
        shared_summary = (
            _format_shared_conditions_summary(registry.shared_conditions)
            if registry
            else "None provided."
        )
        prompt_text = (
            f"{scope_note}\n\n"
            f"Peptide Registry:\n{reg_summary}\n\n"
            f"Paper-wide Shared Conditions:\n{shared_summary}\n\n"
            f"Paper Text:\n{paper_input}"
        )
        if self.config.prose_compact_output:
            prompt_text += (
                "\n\nOUTPUT FORMAT (overrides the entry/evidence_span format above): list each peptide "
                "ONCE under `rows` with its peptide-level fields and one `evidence` location tag; put every "
                "tested condition (solution, pH, concentration, temperature, outcome `type`, ...) as one "
                "item in that peptide's `conditions`, each with its own single `evidence` location tag. "
                "Never repeat a peptide row or an identical condition."
            )
            if self.config.prose_series:
                prompt_text += (
                    " When the paper varies ONE parameter (pH, temperature, concentration, incubation "
                    "time, volume ratio or solvent) and reports an outcome per value, write it as one "
                    "`series` item instead of separate conditions: `parameter`, the tested `values` in "
                    "order, the `outcomes` in the same order (one per value), the shared `fixed` "
                    "conditions and one `evidence` tag. Use `conditions` only for single experiments."
                )
            if not self.config.prose_grounding:
                prompt_text += " Do NOT output any location tags or evidence; the format has no fields for them."

        per_call = self.config.prose_peptides_per_call
        if not per_call or not registry or not registry.peptides:
            return _call(prompt_text)

        # One call per group of scouted peptides. The focus note goes AFTER the shared prefix
        # (registry + paper text) so a local server can reuse its prompt cache across calls.
        peptides = list(registry.peptides)
        groups = [peptides[i : i + per_call] for i in range(0, len(peptides), per_call)]
        prompts = [
            f"{prompt_text}\n\n"
            "FOCUS FOR THIS CALL: extract entries ONLY for the following registry peptide(s); "
            "other peptides are handled by separate calls, do not emit entries for them. "
            "Emit each distinct peptide/condition combination exactly once.\n"
            f"{format_entity_registry_summary(group)}"
            for group in groups
        ]
        workers = min(self.config.max_parallel_visual_calls, len(prompts))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_call, prompts))
        else:
            results = [_call(p) for p in prompts]
        return PeptideExtractionResult(entries=[e for r in results for e in r.entries])


class TableExtractorAgent:
    """Stage 2B agent: extracts a single table image conditioned on PeptideRegistry + SharedDefaults + footnotes."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = _role_controller(
            config,
            "table",
            stage="table",
            structured_output=TableExtractionResult,
            system_prompt=_with_peptideminer_addendum(SCOPED_TABLE_EXTRACTOR_SYSTEM_PROMPT, config),
        )
        self._glean_controller: LLMController | None = None

    def run(
        self,
        table_id: str,
        caption_text: str,
        image_block: dict[str, Any],
        registry: EntityRegistryResult | None = None,
        table_context: str = "",
        filename: str = "paper.pdf",
        instruction: str | None = None,
        controller: LLMController | None = None,
    ) -> TableExtractionResult:
        reg_summary = (
            format_entity_registry_summary(registry.peptides) if registry else "None provided."
        )
        shared_summary = (
            _format_shared_conditions_summary(registry.shared_conditions)
            if registry
            else "None specified."
        )
        context_block = (
            f"\nSurrounding Table Legend / Footnotes from Paper:\n{table_context}\n"
            if table_context.strip()
            else ""
        )
        blocks = [
            {
                "type": "text",
                "text": (
                    f"Peptide Registry (resolve aliases/caps from here):\n{reg_summary}\n\n"
                    f"Paper-wide shared conditions (merged automatically; only override if this table differs):\n"
                    f"{shared_summary}\n\n"
                    f"Table location ID: [{table_id}]\n"
                    f"{caption_text}\n"
                    f"{context_block}"
                    + (
                        instruction
                        or "Extract EVERY row and EVERY tested cell from the attached table image. "
                        "Always populate `solution` with the tested solvent/buffer name and `volume_ratio: [1]` for neat solvents."
                    )
                ),
            },
            image_block,
        ]
        return retry_on_external_error(
            (controller or self.controller).extract_peptides,
            blocks,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic table [{table_id}] {filename}",
            retry_malformed_output=True,
        )

    def glean(
        self,
        previous: TableExtractionResult,
        table_id: str,
        caption_text: str,
        image_block: dict[str, Any],
        registry: EntityRegistryResult | None = None,
        table_context: str = "",
        filename: str = "paper.pdf",
    ) -> TableExtractionResult:
        """Gleaning pass: re-read the table and return ONLY rows/cells missing from ``previous``."""
        if self._glean_controller is None:
            self._glean_controller = _role_controller(
                self.config,
                "table",
                stage="table_glean",
                structured_output=TableExtractionResult,
                system_prompt=_with_peptideminer_addendum(SCOPED_TABLE_EXTRACTOR_SYSTEM_PROMPT, self.config),
            )
        lines = []
        for row in previous.rows:
            cells = ", ".join(
                sorted({(c.solution or "?") for c in row.conditions})
            )
            lines.append(
                f"- {row.n_terminal or ''}-{row.sequence}-{row.c_terminal or ''}: "
                f"{len(row.conditions)} cell(s) [{cells}]"
            )
        already = "\n".join(lines) or "(nothing)"
        instruction = (
            "A previous pass over the attached table image already extracted these rows "
            f"({len(previous.rows)} rows):\n{already}\n\n"
            "Re-read the table image ROW BY ROW from top to bottom and compare with this list. "
            "Return ONLY table rows (peptides) or tested cells that are MISSING from the list above, "
            "using the same rules and schema. Do NOT repeat rows/cells that are already listed. "
            "If nothing is missing, return `rows: []`."
        )
        return self.run(
            table_id=table_id,
            caption_text=caption_text,
            image_block=image_block,
            registry=registry,
            table_context=table_context,
            filename=filename,
            instruction=instruction,
            controller=self._glean_controller,
        )


class FigureExtractorAgent:
    """Stage 2C agent: extracts experimental self-assembly data from any figure image and its caption."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = _role_controller(
            config,
            "figure",
            stage="figure",
            structured_output=TableExtractionResult,
            system_prompt=_with_peptideminer_addendum(SCOPED_FIGURE_EXTRACTOR_SYSTEM_PROMPT, config),
        )
        self._derender_controller: LLMController | None = None

    def derender(
        self,
        figure_id: str,
        caption_text: str,
        image_block: dict[str, Any],
        registry: EntityRegistryResult | None = None,
        figure_context: str = "",
        filename: str = "paper.pdf",
    ) -> FigureTranscription:
        """First pass of ``figure_derender``: transcribe every plotted point / grid cell."""
        if self._derender_controller is None:
            self._derender_controller = _role_controller(
                self.config,
                "figure",
                stage="figure_derender",
                structured_output=FigureTranscription,
                system_prompt=FIGURE_DERENDER_SYSTEM_PROMPT,
            )
        caption_block = caption_text.strip() if caption_text and caption_text.strip() else "(No caption provided)"
        reg_block = (
            f"Peptide Registry (compound labels/sequences to recognize in legends):\n"
            f"{format_entity_registry_summary(registry.peptides)}\n\n"
            if registry and registry.peptides
            else ""
        )
        ctx_block = (
            f"Figure Discussion / Context from Paper:\n{figure_context.strip()}\n\n"
            if figure_context and figure_context.strip()
            else ""
        )
        blocks = [
            {
                "type": "text",
                "text": (
                    f"{reg_block}"
                    f"Figure location ID: [{figure_id}]\nFigure Caption:\n{caption_block}\n\n"
                    f"{ctx_block}"
                    "Transcribe the attached figure."
                ),
            },
            image_block,
        ]
        return retry_on_external_error(
            self._derender_controller.extract_peptides,
            blocks,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic figure derender [{figure_id}] {filename}",
            retry_malformed_output=True,
        )

    def run(
        self,
        figure_id: str,
        caption_text: str,
        image_block: dict[str, Any],
        registry: EntityRegistryResult | None = None,
        figure_context: str = "",
        filename: str = "paper.pdf",
        transcription: FigureTranscription | None = None,
    ) -> TableExtractionResult:
        reg_summary = (
            format_entity_registry_summary(registry.peptides) if registry else "None provided."
        )
        shared_summary = (
            _format_shared_conditions_summary(registry.shared_conditions)
            if registry
            else "None specified."
        )
        caption_block = caption_text.strip() if caption_text and caption_text.strip() else "(No caption provided)"
        context_block = (
            f"\nSurrounding Figure Discussion / Legend from Paper:\n{figure_context}\n"
            if figure_context.strip()
            else ""
        )
        blocks = [
            {
                "type": "text",
                "text": (
                    f"Peptide Registry (resolve aliases/caps from here):\n{reg_summary}\n\n"
                    f"Paper-wide shared conditions (merged automatically; only override if this figure differs):\n"
                    f"{shared_summary}\n\n"
                    f"Figure location ID: [{figure_id}]\n"
                    f"Figure Caption:\n{caption_block}\n"
                    f"{context_block}\n"
                    "Inspect BOTH the attached figure image AND its caption/discussion above. "
                    "Extract EVERY explicitly reported experimental (peptide, condition -> assembly outcome) "
                    "data point from any figure type—including 2D phase diagrams, solubility/phase-boundary curves, "
                    "parameter sweeps, vial-inversion grids, micrographs with labeled conditions, or "
                    "characterization panels showing tested self-assembly states (including non-assembling 'none' points). "
                    "Return an empty rows list ONLY if neither the image nor its caption contains any experimental "
                    "self-assembly condition/outcome data."
                    + format_figure_transcription(transcription)
                ),
            },
            image_block,
        ]
        return retry_on_external_error(
            self.controller.extract_peptides,
            blocks,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic figure [{figure_id}] {filename}",
            retry_malformed_output=True,
        )


def format_figure_transcription(transcription: FigureTranscription | None) -> str:
    """Prompt suffix with a first-pass figure transcription ('' when absent or empty)."""
    if transcription is None or not transcription.points:
        return ""
    lines = []
    for p in transcription.points:
        parts = [
            f"panel {p.panel}" if p.panel else None,
            p.peptide_label,
            f"x={p.x}" if p.x else None,
            f"y={p.y}" if p.y else None,
            p.other_conditions,
        ]
        lines.append("- " + "; ".join(x for x in parts if x) + f" -> {p.state}")
    legend = "; ".join(transcription.legend) or "(none read)"
    return (
        "\n\nFIRST-PASS TRANSCRIPTION of this figure (verify against the image; it may contain mistakes):\n"
        f"kind: {transcription.figure_kind}; x-axis: {transcription.x_axis or '-'}; "
        f"y-axis: {transcription.y_axis or '-'}\nlegend: {legend}\n"
        f"{len(transcription.points)} point(s):\n" + "\n".join(lines) + "\n"
        "Emit one condition per transcribed point that is a tested experimental condition, mapping its "
        "state to `type` — points whose state means no assembly (solution, soluble, precipitate, "
        "empty/uncoloured cell) become `type: \"none\"`. Resolve peptide labels via the Peptide Registry."
    )


def _build_multimodal_visual_payload(
    prompt_text: str,
    visual_items: Sequence[tuple[str, str, dict[str, Any]]] | None,
) -> str | list[dict[str, Any]]:
    """Attach labeled table/figure image blocks to a prompt when visuals are available."""
    if not visual_items:
        return prompt_text
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for loc_id, caption_text, image_block in visual_items:
        is_fig = "fig-" in loc_id.lower() or loc_id.lower().startswith("fig")
        kind = "Figure" if is_fig else "Table"
        blocks.append(
            {
                "type": "text",
                "text": f"\nAttached {kind} Image [{loc_id}]:\n{caption_text}",
            }
        )
        blocks.append(image_block)
    return blocks


class ReviewerAgent:
    """Stage 4A agent: evidence-independent CONSTRUCT-style auditor & recall checker."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = LLMController(
            stage="reviewer",
            provider=config.reviewer_provider or config.provider,
            model_name=config.reviewer_model_name or config.model_name,
            structured_output=ReviewerFeedback,
            system_prompt=_with_peptideminer_addendum(REVIEWER_SYSTEM_PROMPT, config),
            base_url=config.reviewer_base_url or config.base_url,
            stream=config.stream,
        )

    def run(
        self,
        source_text: str,
        entries: Sequence[PeptideLLMEntry],
        validation_report: DeterministicValidationReport,
        registry: EntityRegistryResult | None = None,
        filename: str = "paper.pdf",
        visual_items: Sequence[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> ReviewerFeedback:
        reg_summary = (
            format_entity_registry_summary(registry.peptides) if registry else "None provided."
        )
        flagged = {
            issue.entry_index
            for issue in validation_report.issues
            if issue.entry_index is not None and not issue.auto_fixed
        }
        review_prompt = (
            f"Peptide Registry:\n{reg_summary}\n\n"
            f"Deterministic Chemistry & Schema Validation Report:\n"
            f"{validation_report.to_prompt_summary()}\n\n"
            f"Candidate Extracted Entries:\n"
            f"{_format_entries_summary_for_review(entries, flagged_indices=flagged)}\n\n"
            f"Source Paper Text:\n{source_text}"
        )
        payload = _build_multimodal_visual_payload(
            review_prompt,
            visual_items if self.config.attach_visuals_to_reviewer else None,
        )
        return retry_on_external_error(
            self.controller.extract_peptides,
            payload,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic reviewer {filename}",
        )


class RefinerAgent:
    """Stage 4B agent: emits targeted RefinerPatchResult edits without dropping untouched rows."""

    def __init__(self, config: AgenticExtractionConfig):
        self.config = config
        self.controller = LLMController(
            stage="refiner",
            provider=config.refiner_provider or config.provider,
            model_name=config.refiner_model_name or config.model_name,
            structured_output=RefinerPatchResult,
            system_prompt=_with_peptideminer_addendum(REFINER_SYSTEM_PROMPT, config),
            base_url=config.base_url,
            stream=config.stream,
        )

    def run(
        self,
        source_text: str,
        entries: Sequence[PeptideLLMEntry],
        feedback: ReviewerFeedback,
        validation_report: DeterministicValidationReport,
        registry: EntityRegistryResult | None = None,
        filename: str = "paper.pdf",
        visual_items: Sequence[tuple[str, str, dict[str, Any]]] | None = None,
    ) -> RefinerPatchResult:
        reg_summary = (
            format_entity_registry_summary(registry.peptides) if registry else "None provided."
        )
        flagged = {
            issue.entry_index
            for issue in validation_report.issues
            if issue.entry_index is not None and not issue.auto_fixed
        } | {
            issue.entry_index
            for issue in feedback.issues
            if issue.entry_index is not None
        }
        feedback_json = json.dumps(feedback.model_dump(mode="json"), indent=2)
        refine_prompt = (
            f"Peptide Registry:\n{reg_summary}\n\n"
            f"Deterministic Validation Issues:\n{validation_report.to_prompt_summary()}\n\n"
            f"Reviewer Feedback (emit targeted patches only):\n{feedback_json}\n\n"
            f"Current Candidate Entries:\n"
            f"{_format_entries_summary_for_review(entries, flagged_indices=flagged)}\n\n"
            f"Source Paper Text:\n{source_text}"
        )
        payload = _build_multimodal_visual_payload(
            refine_prompt,
            visual_items if self.config.attach_visuals_to_refiner else None,
        )
        return retry_on_external_error(
            self.controller.extract_peptides,
            payload,
            stream=self.config.stream,
            filename=filename,
            max_retries=self.config.max_retries,
            retry_delay=self.config.retry_delay,
            context=f"agentic refiner {filename}",
        )
