"""Benchmarking and comparison utilities for LLM extractions vs the golden dataset."""

from __future__ import annotations

import csv
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Literal, Mapping, Optional, Sequence

from sqlmodel import Session, select

from peptide_extractor.agentic.chemistry_sandbox import (
    _is_single_neat_solvent,
    estimate_ph_from_solution,
)
from peptide_extractor.db import (
    AuditType,
    DisagreementVerdict,
    ExtractionMode,
    GoldenDisagreementAudit,
    PeptideEntry,
    get_session_context,
)

logger = logging.getLogger(__name__)

DEV_BENCHMARK_PMIDS: tuple[str, ...] = (
    "20460796",
    "28589640",
    "29303206",
    "18052148",
    "25391268",
    "28767108",
    "25068387",
    "25229206",
    "25694059",
    "18358051",
)

# Exact 23 held-out test papers from lamm-mit/PeptideMiner/data/testset.jsonl
# (Yang et al., arXiv:2411.05421v1, 316 ground-truth rows total).
PEPTIDEMINER_TEST_PMIDS: tuple[str, ...] = (
    "30452865",
    "21995651",
    "22005767",
    "18035858",
    "22159641",
    "25391268",
    "20356006",
    "20695592",
    "21833387",
    "28518205",
    "24837840",
    "24895323",
    "16430299",
    "22129632",
    "25068387",
    "25694059",
    "23871602",
    "24700146",
    "19705843",
    "22955637",
    "30104564",
    "28994295",
    "30267640",
)

# Min/max bounds across all 1,017 PeptideMiner manual entries for [0, 1] min-max
# normalized MAE (matching Yang et al. Fig. 2b & Fig. 4d).
PEPTIDEMINER_NUMERICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "ph": (3.0, 12.0),
    "temperature": (-80.0, 200.0),
    "peptide_concentration": (0.005, 144.0),
    "volume_ratio": (0.01, 1.0),
}

_N_TERM_FREE = {"free", "nh2", "h2n", "h", "-h", "unmodified", "none"}
_C_TERM_FREE = {"free", "cooh", "oh", "-oh", "unmodified", "none"}

_N_TERM_ALIASES = {
    "ac": "acetylation",
    "acetyl": "acetylation",
    "acetylation": "acetylation",
    "fmoc": "fmoc",
    "9-fluorenylmethoxycarbonyl": "fmoc",
    "boc": "boc",
    "t-boc": "boc",
    "tert-butyloxycarbonyl": "boc",
    "t-butyloxycarbonyl": "boc",
    "cbz": "cbz",
    "z": "cbz",
    "nap": "naphthalene",
    "2-nap": "naphthalene",
    "napthalene": "naphthalene",
    "naphthalene": "naphthalene",
    "ferrocene": "ferrocene",
    "fc": "ferrocene",
    "chlorination": "chlorination",
}

_N_TERM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"nap(?:hth|th)(?:alene|yl|ol)|(?:^|[\s-])nap(?:$|[\s-])"), "naphthalene"),
    (re.compile(r"fluorenylmethoxycarbonyl|\bfmoc\b"), "fmoc"),
    (re.compile(r"butyloxycarbonyl|\bt?-?boc\b"), "boc"),
    (re.compile(r"\bferrocen|\bfc\b"), "ferrocene"),
    (re.compile(r"\bacet(?:yl|ylation)\b"), "acetylation"),
]

_C_TERM_ALIASES = {
    "nh2": "amidation",
    "conh2": "amidation",
    "amide": "amidation",
    "amidation": "amidation",
    "ome": "methyl ester",
    "och3": "methyl ester",
    "methoxy": "methyl ester",
    "methyl ester": "methyl ester",
    "oet": "ethyl ester",
    "ethyl ester": "ethyl ester",
    "obn": "benzylation",
    "och2ph": "benzylation",
    "obzl": "benzylation",
    "benzyl ester": "benzylation",
    "benzylation": "benzylation",
    "n-hexadecylamine": "n-hexadecylamine",
    "hexadecylamine": "n-hexadecylamine",
}

_CONJUGATE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bndi\b|naphthalenetetracarboxylic|naphthalene\s+diimide"), "ndi"),
    (re.compile(r"nap(?:hth|th)(?:alene|yl|ol)|(?:^|[\s-])nap(?:$|[\s-])"), "naphthalene"),
    (re.compile(r"\bferrocen|\bfc\b"), "ferrocene"),
    (re.compile(r"poly\s*\(?\s*ethylene\s+glycol\s*\)?|\bpeg\b"), "peg"),
]

_PHASE_ALIASES = {
    "none": "none",
    "no assembly": "none",
    "no-assembly": "none",
    "liquid solution": "none",
    "solution": "none",
    "soluble": "none",
    "clear solution": "none",
    "hydrogel": "hydrogel",
    "hydrogels": "hydrogel",
    "gel": "hydrogel",
    "gels": "hydrogel",
    "organogel": "organogel",
    "organogels": "organogel",
    "fiber": "fiber",
    "fibers": "fiber",
    "fibril": "fiber",
    "fibrils": "fiber",
    "nanofiber": "fiber",
    "nanofibers": "fiber",
    "nanofibril": "fiber",
    "nanofibrils": "fiber",
    "filament": "fiber",
    "filaments": "fiber",
    "tube": "tube",
    "tubes": "tube",
    "nanotube": "tube",
    "nanotubes": "tube",
    "microtube": "tube",
    "microtubes": "tube",
    "nanosphere": "nanosphere",
    "nanospheres": "nanosphere",
    "sphere": "nanosphere",
    "spheres": "nanosphere",
    "microsphere": "nanosphere",
    "microspheres": "nanosphere",
    "ribbon": "ribbon",
    "ribbons": "ribbon",
    "nanoribbon": "ribbon",
    "nanoribbons": "ribbon",
    "tape": "ribbon",
    "tapes": "ribbon",
    "nanotape": "ribbon",
    "nanotapes": "ribbon",
    "belt": "ribbon",
    "belts": "ribbon",
    "vesicle": "vesicle",
    "vesicles": "vesicle",
    "nanovesicle": "vesicle",
    "nanovesicles": "vesicle",
    "particle": "particle",
    "particles": "particle",
    "nanoparticle": "particle",
    "nanoparticles": "particle",
    "microparticle": "particle",
    "microparticles": "particle",
    "amyloid": "amyloid",
    "amyloids": "amyloid",
}

_SOLVENT_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(?:1,1,1,3,3,3-)?hexafluoro-?(?:2-)?(?:propanol|isopropanol)\b|\bhfip\b|\bhfp\b"
        ),
        "hfp",
    ),
    (re.compile(r"\b(?:2,2,2-)?trifluoroethanol\b|\btfe\b"), "tfe"),
    (re.compile(r"\bdimethyl\s*sulfoxide\b|\bdimethylsulfoxide\b|\bdmso\b"), "dmso"),
    (re.compile(r"\bdimethyl\s*formamide\b|\bdimethylformamide\b|\bdmf\b"), "dmf"),
    (re.compile(r"\bphosphate[- ]buffered saline\b|\bpbs(?:\s*1x)?\b"), "pbs"),
    (
        re.compile(
            r"\b(?:sodium\s+|potassium\s+)?phosphate\s+(?:buffer|solution)\b|\bpb\b"
        ),
        "pb",
    ),
    (
        re.compile(
            r"\b(?:deionized\s+|distilled\s+|milli-?q\s+|ultra-?pure\s+)?water\b|\bh2o\b|\baqueous(?:\s+dispersion|\s+buffer)?\b"
        ),
        "h2o",
    ),
    (re.compile(r"\bdichloromethane\b|\bdcm\b"), "dcm"),
    (re.compile(r"\btetrahydrofuran\b|\bthf\b"), "thf"),
    (re.compile(r"\bacetonitrile\b|\bmecn\b|\bch3cn\b"), "acetonitrile"),
    (re.compile(r"\bmethanol\b|\bmeoh\b"), "methanol"),
    (re.compile(r"\bethanol\b|\betoh\b"), "ethanol"),
    (re.compile(r"(?<![a-z0-9-])(?:2-propanol|isopropanol|ipa)\b"), "isopropanol"),
    (re.compile(r"\bchloroform\b|\bchcl3\b"), "chloroform"),
    (re.compile(r"\bacetone\b"), "acetone"),
    (re.compile(r"\btoluene\b"), "toluene"),
    (re.compile(r"\bhexane\b"), "hexane"),
    (re.compile(r"\bethyl\s*acetate\b|\betoac\b"), "ethyl acetate"),
    (re.compile(r"\bchlorobenzene\b"), "chlorobenzene"),
    (re.compile(r"\bacetic\s*acid\b"), "acetic acid"),
    (re.compile(r"\btris(?:\s+buffer)?\b"), "tris"),
    (re.compile(r"\bhepes\b"), "hepes"),
]

_DETECTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"cryo[- ]?(?:em|electron\s+microscopy)"), "cryo-em"),
    (re.compile(r"transmission\s+electron\s+microscop|\btem\b"), "tem"),
    (re.compile(r"scanning\s+electron\s+microscop|\bsem\b"), "sem"),
    (re.compile(r"atomic\s+force\s+microscop|\bafm\b"), "afm"),
    (re.compile(r"confocal"), "confocal"),
    (
        re.compile(r"optical\s+microscop|light\s+microscop|polarizing\s+microscop"),
        "optical microscopy",
    ),
    (re.compile(r"circular\s+dichroism|\bcd\b"), "cd"),
    (re.compile(r"fourier\s+transform\s+infrared|\bft-?ir\b|\batr-?ir\b"), "ftir"),
    (re.compile(r"thioflavin|\btht\b"), "tht"),
    (re.compile(r"\bnmr\b|nuclear\s+magnetic\s+resonance"), "nmr"),
    (re.compile(r"x-?ray\s+diffraction|\bxrd\b|\bsaxs\b|\bwaxs\b"), "xrd"),
    (re.compile(r"dynamic\s+light\s+scattering|\bdls\b"), "dls"),
    (re.compile(r"uv[-/–]?vis"), "uv-vis"),
    (re.compile(r"fluorescence"), "fluorescence"),
    (re.compile(r"rheolog"), "rheology"),
    (re.compile(r"congo\s+red"), "congo red"),
    (re.compile(r"mass\s+spectrom|\bmaldi\b"), "ms"),
    (re.compile(r"raman"), "raman"),
    (re.compile(r"turbidit"), "turbidity"),
    (re.compile(r"vial\s+inversion|tube\s+inversion"), "vial inversion"),
]


def normalize_n_terminal(value: Optional[str]) -> Optional[str]:
    """Normalize N-terminal modification names into canonical lowercase tokens."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned in _N_TERM_FREE:
        return "free"
    if cleaned in _N_TERM_ALIASES:
        return _N_TERM_ALIASES[cleaned]
    for pattern, canonical in _N_TERM_PATTERNS:
        if pattern.search(cleaned):
            return canonical
    return cleaned


def normalize_c_terminal(value: Optional[str]) -> Optional[str]:
    """Normalize C-terminal modification names into canonical lowercase tokens."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned in _C_TERM_FREE:
        return "free"
    return _C_TERM_ALIASES.get(cleaned, cleaned)


def normalize_conjugate_partner(value: Optional[str]) -> Optional[str]:
    """Normalize conjugate partner names (including PeptideMiner 'Napthalene' typo & NDI)."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned or cleaned in {"none", "nan", "np", "n/a", "-"}:
        return None
    for pattern, canonical in _CONJUGATE_PATTERNS:
        if pattern.search(cleaned):
            return canonical
    return cleaned


def normalize_phase(value: Optional[str]) -> Optional[str]:
    """Normalize self-assembly phase/morphology labels into canonical PeptideMiner classes."""
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    return _PHASE_ALIASES.get(cleaned, cleaned)


def normalize_volume_ratio(value: Optional[str]) -> Optional[str]:
    """Normalize volume ratio strings (e.g. '100' -> '1', whitespace stripped)."""
    if value is None:
        return None
    cleaned = re.sub(r"\s+", "", value.strip())
    if not cleaned:
        return None
    if cleaned in {"100", "100%", "100/0", "100:0", "1/0", "1:0"}:
        return "1"
    return cleaned


def _volume_ratios_match(manual_vr: Optional[str], llm_vr: Optional[str]) -> bool:
    """Compare volume ratios, treating '/' and ':' equally, reversed 2-part ratios, and equal fractions."""
    mvr = normalize_volume_ratio(manual_vr)
    lvr = normalize_volume_ratio(llm_vr)
    if mvr is None or lvr is None:
        return False
    if mvr == lvr:
        return True
    m_sep = mvr.replace(":", "/")
    l_sep = lvr.replace(":", "/")
    if m_sep == l_sep:
        return True
    if "/" in m_sep and len(m_sep.split("/")) == 2 and "/".join(reversed(m_sep.split("/"))) == l_sep:
        return True
    mf = parse_volume_ratio_float(mvr)
    lf = parse_volume_ratio_float(lvr)
    return mf is not None and lf is not None and abs(mf - lf) <= 1e-6


def extract_solvent_tokens(
    solution: Optional[str], solvent: Optional[str] = None
) -> set[str]:
    """Extract canonical solvent component tokens from solution and solvent strings."""
    combined = " ".join(part for part in (solution, solvent) if part).lower()
    if not combined.strip():
        return set()
    tokens: set[str] = set()
    for pattern, canonical in _SOLVENT_ALIASES:
        if pattern.search(combined):
            tokens.add(canonical)
    if not tokens:
        for chunk in re.split(r"[,/+;]|\band\b", combined):
            c = chunk.strip()
            if c and c not in {"dispersion", "medium", "solution", "buffer"}:
                tokens.add(c)
    return tokens


def extract_detection_tokens(detection_method: Optional[str]) -> set[str]:
    """Extract canonical detection-method tokens from a free-text or comma-separated string."""
    if not detection_method or not detection_method.strip():
        return set()
    text = detection_method.lower()
    tokens: set[str] = set()
    for pattern, canonical in _DETECTION_PATTERNS:
        if pattern.search(text):
            tokens.add(canonical)
    if not tokens:
        for part in re.split(r"[,;]", text):
            p = part.strip()
            if p:
                tokens.add(p)
    return tokens


def condition_similarity(manual: PeptideEntry, llm: PeptideEntry) -> float:
    """Compute a similarity score in [0, 1] between two entries sharing (pmid, sequence)."""
    score = 0.0
    weight = 0.0

    def _add(match: bool, w: float) -> None:
        nonlocal score, weight
        weight += w
        if match:
            score += w

    if manual.type is not None and llm.type is not None:
        _add(normalize_phase(manual.type) == normalize_phase(llm.type), 2.0)

    m_sol_only = extract_solvent_tokens(manual.solution)
    l_sol_only = extract_solvent_tokens(llm.solution)
    m_sol_all = extract_solvent_tokens(manual.solution, manual.solvent)
    l_sol_all = extract_solvent_tokens(llm.solution, llm.solvent)
    jaccards: list[float] = []
    if m_sol_only and l_sol_only:
        jaccards.append(len(m_sol_only & l_sol_only) / len(m_sol_only | l_sol_only))
    if m_sol_all and l_sol_all:
        jaccards.append(len(m_sol_all & l_sol_all) / len(m_sol_all | l_sol_all))
    if jaccards:
        weight += 2.0
        score += 2.0 * max(jaccards)

    if normalize_volume_ratio(manual.volume_ratio) and normalize_volume_ratio(llm.volume_ratio):
        _add(_volume_ratios_match(manual.volume_ratio, llm.volume_ratio), 1.5)

    if manual.ph is not None and llm.ph is not None:
        _add(abs(manual.ph - llm.ph) <= 0.25, 1.5)

    if manual.temperature is not None and llm.temperature is not None:
        _add(abs(manual.temperature - llm.temperature) <= 2.0, 1.0)

    if (
        manual.peptide_concentration is not None
        and llm.peptide_concentration is not None
    ):
        tol = max(0.05, 0.05 * abs(manual.peptide_concentration))
        _add(abs(manual.peptide_concentration - llm.peptide_concentration) <= tol, 1.5)

    return score / weight if weight > 0 else 0.0


@dataclass
class FieldMatchStats:
    """Exact vs normalized agreement counts for a single field on matched pairs."""

    manual_nonnull: int = 0
    llm_nonnull: int = 0
    both_nonnull: int = 0
    exact_match: int = 0
    normalized_match: int = 0


@dataclass
class GoldenBenchmarkReport:
    """Summary of comparing an LLM extraction run against golden-dataset manual entries."""

    manual_pmids: int
    llm_pmids: int
    covered_pmids: int
    manual_rows_total: int
    manual_rows_scored: int
    manual_assembling_rows_scored: int
    manual_none_rows_scored: int
    llm_rows_total: int
    llm_none_rows: int
    manual_unique_sequences: int
    llm_unique_sequences: int
    sequence_overlap: int
    sequence_recall: float
    sequence_precision: float
    sequence_f1: float
    matched_condition_pairs: int
    matched_assembling_pairs: int
    matched_none_pairs: int
    assembling_condition_recall: float
    none_condition_recall: float
    condition_precision: float
    unmatched_manual_rows: int
    unmatched_llm_rows: int
    field_stats: dict[str, FieldMatchStats] = field(default_factory=dict)

    def format_report(self) -> str:
        """Return a human-readable scorecard of sequence, condition, and field metrics."""
        lines = [
            f"PMIDs scored: {self.manual_pmids} (with LLM output: {self.covered_pmids}; "
            f"papers without output count as fully missed)",
            (
                f"Sequences: Manual={self.manual_unique_sequences}, LLM={self.llm_unique_sequences}, "
                f"Overlap={self.sequence_overlap} | R={self.sequence_recall:.1%}, "
                f"P={self.sequence_precision:.1%}, F1={self.sequence_f1:.1%}"
            ),
            (
                f"Condition rows: Manual={self.manual_rows_scored} "
                f"(assembling={self.manual_assembling_rows_scored}, none={self.manual_none_rows_scored}) | "
                f"LLM={self.llm_rows_total} (none={self.llm_none_rows})"
            ),
            (
                f"Matched pairs: {self.matched_condition_pairs} | "
                f"Assembling R={self.assembling_condition_recall:.1%} ({self.matched_assembling_pairs}/{self.manual_assembling_rows_scored}), "
                f"None R={self.none_condition_recall:.1%} ({self.matched_none_pairs}/{self.manual_none_rows_scored}), "
                f"Condition P={self.condition_precision:.1%}"
            ),
            "",
            f"{'Field':<26} {'Cov':>7} {'Exact':>7} {'Norm':>7}",
        ]
        for fname, st in self.field_stats.items():
            cov = f"{st.both_nonnull}/{st.manual_nonnull}"
            ex = (
                f"{(st.exact_match / st.both_nonnull * 100):.1f}%"
                if st.both_nonnull
                else "-"
            )
            nm = (
                f"{(st.normalized_match / st.both_nonnull * 100):.1f}%"
                if st.both_nonnull
                else "-"
            )
            lines.append(f"{fname:<26} {cov:>7} {ex:>7} {nm:>7}")
        return "\n".join(lines)


def _is_none_type(entry: PeptideEntry) -> bool:
    """Return True if an entry represents a non-assembling ('none') condition."""
    return normalize_phase(entry.type) == "none"


def strict_identity_match(manual: PeptideEntry, llm: PeptideEntry) -> bool:
    """Return True if two entries agree on identity fields beyond (pmid, sequence, is_none).

    Checks normalized N/C termini, peptide/conjugate/mixture class, and linearity
    whenever both entries provide a non-null value.
    """
    if _is_nonnull(manual.n_terminal) and _is_nonnull(llm.n_terminal):
        if normalize_n_terminal(manual.n_terminal) != normalize_n_terminal(llm.n_terminal):
            return False
    if _is_nonnull(manual.c_terminal) and _is_nonnull(llm.c_terminal):
        if normalize_c_terminal(manual.c_terminal) != normalize_c_terminal(llm.c_terminal):
            return False
    if _is_nonnull(manual.peptide_conjugate_mixture) and _is_nonnull(llm.peptide_conjugate_mixture):
        if (
            manual.peptide_conjugate_mixture.strip().lower()
            != llm.peptide_conjugate_mixture.strip().lower()
        ):
            return False
    if _is_nonnull(manual.linear_cyclic) and _is_nonnull(llm.linear_cyclic):
        if manual.linear_cyclic.strip().lower() != llm.linear_cyclic.strip().lower():
            return False
    return True


def _match_entries_for_sequence(
    manual_list: Sequence[PeptideEntry],
    llm_list: Sequence[PeptideEntry],
    min_similarity: float = 0.1,
    *,
    require_identity: bool = False,
) -> tuple[
    list[tuple[PeptideEntry, PeptideEntry]], list[PeptideEntry], list[PeptideEntry]
]:
    """Greedily pair manual and LLM entries for the same (pmid, sequence) by condition similarity.

    Entries with ``type == 'none'`` (non-assembling) are never paired with assembling entries,
    and candidate pairs with similarity below ``min_similarity`` are not matched.
    When ``require_identity=True``, candidate pairs must also satisfy :func:`strict_identity_match`.
    """
    candidates: list[tuple[float, int, int]] = []
    for mi, m in enumerate(manual_list):
        m_none = _is_none_type(m)
        for li, l in enumerate(llm_list):
            if m_none != _is_none_type(l):
                continue
            if require_identity and not strict_identity_match(m, l):
                continue
            sim = condition_similarity(m, l)
            if sim < min_similarity:
                continue
            candidates.append((sim, mi, li))
    candidates.sort(key=lambda x: x[0], reverse=True)

    used_m: set[int] = set()
    used_l: set[int] = set()
    pairs: list[tuple[PeptideEntry, PeptideEntry]] = []
    for _, mi, li in candidates:
        if mi not in used_m and li not in used_l:
            used_m.add(mi)
            used_l.add(li)
            pairs.append((manual_list[mi], llm_list[li]))

    unmatched_m = [m for i, m in enumerate(manual_list) if i not in used_m]
    unmatched_l = [l for i, l in enumerate(llm_list) if i not in used_l]
    return pairs, unmatched_m, unmatched_l


def _values_match_normalized(
    field_name: str, m: PeptideEntry, l: PeptideEntry
) -> tuple[bool, bool]:
    """Return (exact_match, normalized_match) for a field on a paired (manual, llm) entry."""
    mv = getattr(m, field_name)
    lv = getattr(l, field_name)
    exact = mv == lv

    if field_name == "type":
        return exact, normalize_phase(mv) == normalize_phase(lv)
    if field_name == "n_terminal":
        return exact, normalize_n_terminal(mv) == normalize_n_terminal(lv)
    if field_name == "c_terminal":
        return exact, normalize_c_terminal(mv) == normalize_c_terminal(lv)
    if field_name == "conjugate_partner":
        return exact, normalize_conjugate_partner(mv) == normalize_conjugate_partner(lv)
    if field_name == "volume_ratio":
        return exact, _volume_ratios_match(mv, lv)
    if field_name == "solution":
        if exact:
            return True, True
        ms_sol = extract_solvent_tokens(m.solution)
        ls_sol = extract_solvent_tokens(l.solution)
        if ms_sol and ls_sol and ms_sol == ls_sol:
            return exact, True
        ms_all = extract_solvent_tokens(m.solution, m.solvent)
        ls_all = extract_solvent_tokens(l.solution, l.solvent)
        return exact, bool(ms_all and ls_all and ms_all == ls_all)
    if field_name == "detection_method":
        md = extract_detection_tokens(mv)
        ld = extract_detection_tokens(lv)
        return exact, bool(md and ld and md.issubset(ld))
    if field_name in {
        "temperature",
        "ph",
        "peptide_concentration",
        "incubation_period",
    }:
        if mv is None or lv is None:
            return exact, False
        tol = (
            0.25
            if field_name == "ph"
            else (
                2.0 if field_name == "temperature" else max(0.05, 0.05 * abs(float(mv)))
            )
        )
        return exact, abs(float(mv) - float(lv)) <= tol
    if isinstance(mv, str) and isinstance(lv, str):
        return exact, mv.strip().lower() == lv.strip().lower()
    return exact, exact


@dataclass
class SyntheticSamplingConfig:
    """Configuration for PeptideMiner-style synthetic entry sampling (Yang et al., Methods p. 9).

    Mirrors the two synthetic data-expansion rules used when constructing PeptideMiner's
    ground-truth dataset:
    1. Uniform range sampling (``range_sample_points=6`` points across ``[low, high]``).
    2. Critical phase-transition bracketing (``1.1x/1.2x`` assembled, ``0.8x/0.9x`` ``none``).
    Optionally also applies PeptideMiner standardization defaults (room temperature 25 °C,
    solvent-estimated pH, ``"Free"`` termini, and ``"1"`` neat volume ratio).
    """

    enable_range_sampling: bool = True
    range_sample_points: int = 6
    range_fields: tuple[str, ...] = ("ph", "temperature", "peptide_concentration")
    enable_critical_bracketing: bool = True
    above_factors: tuple[float, ...] = (1.1, 1.2)
    below_factors: tuple[float, ...] = (0.8, 0.9)
    bracket_field: str = "peptide_concentration"
    bracket_mode: Literal["min_per_group", "all_assembling"] = "min_per_group"
    apply_peptideminer_defaults: bool = True
    deduplicate: bool = True


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    return round(float(val), digits) if val is not None else None


def _synthetic_dedup_key(entry: PeptideEntry) -> tuple[Any, ...]:
    return (
        entry.pmid,
        entry.sequence.strip().upper(),
        normalize_phase(entry.type),
        normalize_n_terminal(entry.n_terminal),
        normalize_c_terminal(entry.c_terminal),
        frozenset(extract_solvent_tokens(entry.solution, entry.solvent)),
        normalize_volume_ratio(entry.volume_ratio),
        _round_opt(entry.ph, 2),
        _round_opt(entry.temperature, 2),
        _round_opt(entry.peptide_concentration, 4),
    )


def apply_default_assumptions(
    entries: Sequence[PeptideEntry],
) -> list[PeptideEntry]:
    """Apply standard biochemical default assumptions to in-memory clones of PeptideEntry rows.

    Operates strictly on in-memory clones without mutating input objects or DB rows:
    - ``temperature`` -> ``25.0`` °C when omitted (room temperature)
    - ``ph`` -> ``estimate_ph_from_solution(solution, solvent)`` when omitted
      (e.g., ``H2O`` -> ``7.0``, ``PBS`` -> ``7.4``, ``Methanol/H2O`` -> ``8.3``)
    - ``n_terminal`` / ``c_terminal`` -> ``"Free"`` when omitted
    - ``volume_ratio`` -> ``"1"`` when omitted for a neat single-component solvent
    """
    cloned = [_clone_peptide_entry(e) for e in entries]
    for e in cloned:
        if e.temperature is None:
            e.temperature = 25.0
        if e.ph is None:
            est_ph = estimate_ph_from_solution(e.solution, e.solvent)
            if est_ph is not None:
                e.ph = est_ph
        if not _is_nonnull(e.n_terminal):
            e.n_terminal = "Free"
        if not _is_nonnull(e.c_terminal):
            e.c_terminal = "Free"
        if (
            not _is_nonnull(e.volume_ratio)
            and e.solution
            and _is_single_neat_solvent(e.solution)
        ):
            e.volume_ratio = "1"
    return cloned


def expand_entries_peptideminer_synthetic(
    entries: Sequence[PeptideEntry],
    config: Optional[SyntheticSamplingConfig] = None,
) -> list[PeptideEntry]:
    """Synthetically expand extracted PeptideEntry rows using PeptideMiner sampling rules.

    Operates strictly on in-memory clones without mutating input objects or DB rows.
    """
    cfg = config if config is not None else SyntheticSamplingConfig()
    if cfg.apply_peptideminer_defaults:
        base_entries = apply_default_assumptions(entries)
    else:
        base_entries = [_clone_peptide_entry(e) for e in entries]

    result: list[PeptideEntry] = list(base_entries)
    seen_keys: set[tuple[Any, ...]] = {_synthetic_dedup_key(e) for e in base_entries}

    def _maybe_append(candidate: PeptideEntry) -> None:
        if cfg.deduplicate:
            key = _synthetic_dedup_key(candidate)
            if key in seen_keys:
                return
            seen_keys.add(key)
        result.append(candidate)

    # 1. Uniform range sampling (default: 6 points inclusive of endpoints)
    if cfg.enable_range_sampling and cfg.range_sample_points >= 2:
        n_pts = cfg.range_sample_points
        for field_name in cfg.range_fields:
            groups: dict[tuple[Any, ...], list[PeptideEntry]] = defaultdict(list)
            for e in base_entries:
                val = getattr(e, field_name, None)
                if val is None:
                    continue
                other_vals = tuple(
                    _round_opt(getattr(e, other, None), 3)
                    for other in cfg.range_fields
                    if other != field_name
                )
                gkey = (
                    e.pmid,
                    e.sequence.strip().upper(),
                    normalize_phase(e.type),
                    normalize_n_terminal(e.n_terminal),
                    normalize_c_terminal(e.c_terminal),
                    frozenset(extract_solvent_tokens(e.solution, e.solvent)),
                    normalize_volume_ratio(e.volume_ratio),
                    other_vals,
                )
                groups[gkey].append(e)

            for group in groups.values():
                vals = sorted({float(getattr(e, field_name)) for e in group})
                if len(vals) < 2 or vals[-1] <= vals[0]:
                    continue
                low, high = vals[0], vals[-1]
                template = group[0]
                for i in range(n_pts):
                    sampled = round(low + i * (high - low) / (n_pts - 1), 4)
                    clone = _clone_peptide_entry(template)
                    clone.id = None
                    setattr(clone, field_name, sampled)
                    _maybe_append(clone)

    # 2. Critical phase-transition bracketing (1.1x/1.2x assembled, 0.8x/0.9x none)
    if cfg.enable_critical_bracketing:
        assembling_with_val = [
            e
            for e in base_entries
            if _is_nonnull(e.type)
            and normalize_phase(e.type) != "none"
            and getattr(e, cfg.bracket_field, None) is not None
            and float(getattr(e, cfg.bracket_field)) > 0
        ]

        if cfg.bracket_mode == "min_per_group":
            asm_groups: dict[tuple[Any, ...], list[PeptideEntry]] = defaultdict(list)
            for e in assembling_with_val:
                other_num = tuple(
                    _round_opt(getattr(e, f, None), 2)
                    for f in ("ph", "temperature", "peptide_concentration")
                    if f != cfg.bracket_field
                )
                gkey = (
                    e.pmid,
                    e.sequence.strip().upper(),
                    normalize_phase(e.type),
                    normalize_n_terminal(e.n_terminal),
                    normalize_c_terminal(e.c_terminal),
                    frozenset(extract_solvent_tokens(e.solution, e.solvent)),
                    normalize_volume_ratio(e.volume_ratio),
                    other_num,
                )
                asm_groups[gkey].append(e)
            anchors = [
                min(grp, key=lambda e: float(getattr(e, cfg.bracket_field)))
                for grp in asm_groups.values()
            ]
        else:
            anchors = assembling_with_val

        for anchor in anchors:
            base_val = float(getattr(anchor, cfg.bracket_field))
            for factor in cfg.above_factors:
                clone = _clone_peptide_entry(anchor)
                clone.id = None
                setattr(clone, cfg.bracket_field, round(base_val * factor, 4))
                _maybe_append(clone)
            for factor in cfg.below_factors:
                clone = _clone_peptide_entry(anchor)
                clone.id = None
                clone.type = "none"
                setattr(clone, cfg.bracket_field, round(base_val * factor, 4))
                _maybe_append(clone)

    return result


@dataclass
class GoldenMatchResult:
    """Row-level outcome of the strict 1-to-1 matching used by :func:`compare_runs`."""

    llm_entries: list[PeptideEntry]  # after assumptions / synthetic expansion
    scored_pmids: set[str]  # every PMID with manual rows: the test set
    covered_pmids: set[str]  # scored PMIDs the LLM produced at least one row for
    manual_covered: list[PeptideEntry]  # manual rows of all scored PMIDs
    pairs: list[tuple[PeptideEntry, PeptideEntry]]
    unmatched_manual: list[PeptideEntry]
    unmatched_llm: list[PeptideEntry]


def restrict_manual_to_llm_pmids(
    manual_entries: Sequence[PeptideEntry], llm_entries: Sequence[PeptideEntry]
) -> list[PeptideEntry]:
    """Manual rows of the PMIDs the LLM run produced output for.

    Only for comparisons without an explicit test set (``pmids=None``), where scoring
    every golden paper would be wrong. With a PMID list, papers without output must
    stay in and count as missed.
    """
    llm_pmids = {e.pmid for e in llm_entries}
    return [e for e in manual_entries if e.pmid in llm_pmids]


def match_golden_rows(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    min_similarity: float = 0.1,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    require_identity: bool = False,
) -> GoldenMatchResult:
    """Preprocess LLM entries and greedily pair them 1-to-1 with manual rows per (pmid, sequence).

    Every PMID in ``manual_entries`` is scored: a paper the LLM returned nothing for
    (failed or empty extraction) counts all its manual rows as missed. Restrict
    ``manual_entries`` to the test set first (see :func:`restrict_manual_to_llm_pmids`
    when no explicit PMID list exists). LLM rows on PMIDs without manual rows are ignored.
    """
    if synthetic_sampling:
        processed = expand_entries_peptideminer_synthetic(llm_entries, config=synthetic_config)
    elif apply_assumptions:
        processed = apply_default_assumptions(llm_entries)
    else:
        processed = list(llm_entries)

    scored_pmids = {e.pmid for e in manual_entries}
    covered_pmids = scored_pmids & {e.pmid for e in processed}
    manual_covered = list(manual_entries)

    m_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in manual_covered:
        m_by_ps[(e.pmid, e.sequence.upper())].append(e)
    l_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in processed:
        if e.pmid in scored_pmids:
            l_by_ps[(e.pmid, e.sequence.upper())].append(e)

    pairs: list[tuple[PeptideEntry, PeptideEntry]] = []
    unmatched_m: list[PeptideEntry] = []
    unmatched_l: list[PeptideEntry] = []
    # Sorted for deterministic output ordering.
    for key in sorted(set(m_by_ps) | set(l_by_ps)):
        p, um, ul = _match_entries_for_sequence(
            m_by_ps.get(key, []),
            l_by_ps.get(key, []),
            min_similarity=min_similarity,
            require_identity=require_identity,
        )
        pairs.extend(p)
        unmatched_m.extend(um)
        unmatched_l.extend(ul)

    return GoldenMatchResult(
        llm_entries=list(processed),
        scored_pmids=scored_pmids,
        covered_pmids=covered_pmids,
        manual_covered=manual_covered,
        pairs=pairs,
        unmatched_manual=unmatched_m,
        unmatched_llm=unmatched_l,
    )


def compare_runs(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    min_similarity: float = 0.1,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    require_identity: bool = False,
) -> GoldenBenchmarkReport:
    """Compare LLM-extracted entries against golden-dataset manual entries."""
    match = match_golden_rows(
        manual_entries,
        llm_entries,
        min_similarity=min_similarity,
        apply_assumptions=apply_assumptions,
        synthetic_sampling=synthetic_sampling,
        synthetic_config=synthetic_config,
        require_identity=require_identity,
    )
    llm_entries = match.llm_entries
    manual_pmids = {e.pmid for e in manual_entries}
    llm_pmids = {e.pmid for e in llm_entries}
    covered_pmids = match.covered_pmids

    manual_covered = match.manual_covered
    manual_none_covered = sum(1 for e in manual_covered if _is_none_type(e))
    manual_assembling_covered = len(manual_covered) - manual_none_covered
    scored_llm = [e for e in llm_entries if e.pmid in match.scored_pmids]
    llm_none_rows = sum(1 for e in scored_llm if _is_none_type(e))

    m_seqs = {(e.pmid, e.sequence.upper()) for e in manual_covered}
    l_seqs = {(e.pmid, e.sequence.upper()) for e in scored_llm}
    seq_overlap = len(m_seqs & l_seqs)

    matched_pairs = match.pairs
    unmatched_m_count = len(match.unmatched_manual)
    unmatched_l_count = len(match.unmatched_llm)

    eval_fields = [
        "type",
        "n_terminal",
        "c_terminal",
        "temperature",
        "ph",
        "peptide_concentration",
        "solution",
        "volume_ratio",
        "incubation_period",
        "peptide_conjugate_mixture",
        "linear_cyclic",
        "detection_method",
    ]
    field_stats: dict[str, FieldMatchStats] = {
        f: FieldMatchStats() for f in eval_fields
    }

    for m, l in matched_pairs:
        for f in eval_fields:
            st = field_stats[f]
            mv = getattr(m, f)
            lv = getattr(l, f)
            m_ok = _is_nonnull(mv)
            l_ok = _is_nonnull(lv)
            if m_ok:
                st.manual_nonnull += 1
            if l_ok:
                st.llm_nonnull += 1
            if m_ok and l_ok:
                st.both_nonnull += 1
                ex, norm = _values_match_normalized(f, m, l)
                if ex:
                    st.exact_match += 1
                if norm:
                    st.normalized_match += 1

    seq_rec = seq_overlap / len(m_seqs) if m_seqs else 0.0
    seq_prec = seq_overlap / len(l_seqs) if l_seqs else 0.0
    seq_f1 = (
        (2 * seq_rec * seq_prec / (seq_rec + seq_prec)) if (seq_rec + seq_prec) else 0.0
    )

    matched_none = sum(1 for m, _ in matched_pairs if _is_none_type(m))
    matched_assembling = len(matched_pairs) - matched_none

    return GoldenBenchmarkReport(
        manual_pmids=len(manual_pmids),
        llm_pmids=len(llm_pmids),
        covered_pmids=len(covered_pmids),
        manual_rows_total=len(manual_entries),
        manual_rows_scored=len(manual_covered),
        manual_assembling_rows_scored=manual_assembling_covered,
        manual_none_rows_scored=manual_none_covered,
        llm_rows_total=len(scored_llm),
        llm_none_rows=llm_none_rows,
        manual_unique_sequences=len(m_seqs),
        llm_unique_sequences=len(l_seqs),
        sequence_overlap=seq_overlap,
        sequence_recall=seq_rec,
        sequence_precision=seq_prec,
        sequence_f1=seq_f1,
        matched_condition_pairs=len(matched_pairs),
        matched_assembling_pairs=matched_assembling,
        matched_none_pairs=matched_none,
        assembling_condition_recall=(
            matched_assembling / manual_assembling_covered
            if manual_assembling_covered
            else 0.0
        ),
        none_condition_recall=(
            matched_none / manual_none_covered if manual_none_covered else 0.0
        ),
        condition_precision=(
            len(matched_pairs) / len(scored_llm) if scored_llm else 0.0
        ),
        unmatched_manual_rows=unmatched_m_count,
        unmatched_llm_rows=unmatched_l_count,
        field_stats=field_stats,
    )


def benchmark_run_against_golden(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    pmids: Optional[Sequence[str]] = None,
    session: Optional[Session] = None,
    min_similarity: float = 0.1,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> GoldenBenchmarkReport:
    """Load manual and LLM PeptideEntry rows from the DB and compute GoldenBenchmarkReport."""

    def _run(s: Session) -> GoldenBenchmarkReport:
        m_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == manual_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
        )
        l_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == llm_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.LLM,
        )
        if pmids is not None:
            pmid_list = list(pmids)
            m_stmt = m_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
            l_stmt = l_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
        manual = s.exec(m_stmt).all()
        llm = s.exec(l_stmt).all()
        if pmids is None:
            manual = restrict_manual_to_llm_pmids(manual, llm)
        return compare_runs(
            manual,
            llm,
            min_similarity=min_similarity,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )

    if session is not None:
        return _run(session)
    with get_session_context() as s:
        return _run(s)


@dataclass
class PmidDiagnostic:
    """Per-PMID breakdown of sequence, assembling/none row recall, precision, and solution accuracy."""

    pmid: str
    manual_seqs: int
    llm_seqs: int
    seq_overlap: int
    missing_seqs: list[str]
    extra_seqs: list[str]
    manual_assembling: int
    llm_assembling: int
    matched_assembling: int
    assembling_recall: float
    manual_none: int
    llm_none: int
    matched_none: int
    none_recall: float
    condition_precision: float
    solution_both_nonnull: int
    solution_norm_match: int
    pm_avg_categorical_accuracy: Optional[float] = None
    pm_sequence_accuracy: Optional[float] = None
    pm_phase_accuracy: Optional[float] = None

    @property
    def missed_assembling(self) -> int:
        return self.manual_assembling - self.matched_assembling

    @property
    def manual_rows(self) -> int:
        return self.manual_assembling + self.manual_none

    @property
    def llm_rows(self) -> int:
        return self.llm_assembling + self.llm_none

    @property
    def matched_rows(self) -> int:
        return self.matched_assembling + self.matched_none

    @property
    def missed_rows(self) -> int:
        return self.manual_rows - self.matched_rows

    @property
    def condition_recall(self) -> float:
        return self.matched_rows / self.manual_rows if self.manual_rows else 0.0

    @property
    def condition_f1(self) -> float:
        p, r = self.condition_precision, self.condition_recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    @property
    def sequence_recall(self) -> float:
        return self.seq_overlap / self.manual_seqs if self.manual_seqs else 0.0

    @property
    def sequence_precision(self) -> float:
        return self.seq_overlap / self.llm_seqs if self.llm_seqs else 0.0

    @property
    def sequence_f1(self) -> float:
        p, r = self.sequence_precision, self.sequence_recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pmid": self.pmid,
            "manual_seqs": self.manual_seqs,
            "llm_seqs": self.llm_seqs,
            "seq_overlap": self.seq_overlap,
            "sequence_recall": self.sequence_recall,
            "sequence_precision": self.sequence_precision,
            "sequence_f1": self.sequence_f1,
            "manual_rows": self.manual_rows,
            "llm_rows": self.llm_rows,
            "matched_rows": self.matched_rows,
            "missed_rows": self.missed_rows,
            "manual_assembling": self.manual_assembling,
            "llm_assembling": self.llm_assembling,
            "matched_assembling": self.matched_assembling,
            "assembling_recall": self.assembling_recall,
            "manual_none": self.manual_none,
            "llm_none": self.llm_none,
            "matched_none": self.matched_none,
            "none_recall": self.none_recall,
            "condition_recall": self.condition_recall,
            "condition_precision": self.condition_precision,
            "condition_f1": self.condition_f1,
            "pm_avg_categorical_accuracy": self.pm_avg_categorical_accuracy,
            "pm_sequence_accuracy": self.pm_sequence_accuracy,
            "pm_phase_accuracy": self.pm_phase_accuracy,
            "solution_both_nonnull": self.solution_both_nonnull,
            "solution_norm_match": self.solution_norm_match,
            "missing_seqs": ";".join(self.missing_seqs),
            "extra_seqs": ";".join(self.extra_seqs),
        }


def compare_runs_per_pmid(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    *,
    include_peptideminer: bool = True,
    pm_manual_entries: Optional[Sequence[PeptideEntry]] = None,
    pm_llm_entries: Optional[Sequence[PeptideEntry]] = None,
    min_similarity: float = 0.1,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> list[PmidDiagnostic]:
    """Compute per-PMID diagnostic metrics sorted by missed assembling rows (descending)."""
    if synthetic_sampling:
        llm_entries = expand_entries_peptideminer_synthetic(
            llm_entries, config=synthetic_config
        )
        if pm_llm_entries is not None:
            pm_llm_entries = expand_entries_peptideminer_synthetic(
                pm_llm_entries, config=synthetic_config
            )
    elif apply_assumptions:
        llm_entries = apply_default_assumptions(llm_entries)
        if pm_llm_entries is not None:
            pm_llm_entries = apply_default_assumptions(pm_llm_entries)
    m_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in manual_entries:
        m_by_pmid[e.pmid].append(e)

    l_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in llm_entries:
        l_by_pmid[e.pmid].append(e)

    pm_m_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in (pm_manual_entries if pm_manual_entries is not None else manual_entries):
        pm_m_by_pmid[e.pmid].append(e)

    pm_l_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in (pm_llm_entries if pm_llm_entries is not None else llm_entries):
        pm_l_by_pmid[e.pmid].append(e)

    all_pmids = sorted(set(m_by_pmid.keys()) | set(l_by_pmid.keys()))
    diagnostics: list[PmidDiagnostic] = []

    for pmid in all_pmids:
        m_list = m_by_pmid.get(pmid, [])
        l_list = l_by_pmid.get(pmid, [])

        m_seq_set = {e.sequence.upper() for e in m_list}
        l_seq_set = {e.sequence.upper() for e in l_list}
        missing = sorted(m_seq_set - l_seq_set)
        extra = sorted(l_seq_set - m_seq_set)

        m_none = sum(1 for e in m_list if (e.type or "").strip().lower() == "none")
        m_asm = len(m_list) - m_none
        l_none = sum(1 for e in l_list if (e.type or "").strip().lower() == "none")
        l_asm = len(l_list) - l_none

        if m_list and l_list:
            rep = compare_runs(
                m_list,
                l_list,
                min_similarity=min_similarity,
                apply_assumptions=False,
            )
            matched_asm = rep.matched_assembling_pairs
            matched_none = rep.matched_none_pairs
            asm_rec = rep.assembling_condition_recall
            none_rec = rep.none_condition_recall
            cond_prec = rep.condition_precision
            sol_stats = rep.field_stats.get("solution", FieldMatchStats())
            sol_both = sol_stats.both_nonnull
            sol_norm = sol_stats.normalized_match
        else:
            matched_asm = 0
            matched_none = 0
            asm_rec = 0.0
            none_rec = 0.0
            cond_prec = 0.0
            sol_both = 0
            sol_norm = 0

        pm_avg_acc: Optional[float] = None
        pm_seq_acc: Optional[float] = None
        pm_phase_acc: Optional[float] = None
        if include_peptideminer:
            pm_m = pm_m_by_pmid.get(pmid, [])
            pm_l = pm_l_by_pmid.get(pmid, [])
            if pm_m and pm_l:
                pm_rep = compare_runs_peptideminer(
                    pm_m, pm_l, apply_assumptions=False
                )
                if pm_rep.categorical_stats:
                    pm_avg_acc = sum(
                        s.normalized_accuracy for s in pm_rep.categorical_stats.values()
                    ) / len(pm_rep.categorical_stats)
                    if "sequence" in pm_rep.categorical_stats:
                        pm_seq_acc = pm_rep.categorical_stats["sequence"].normalized_accuracy
                    if "phase" in pm_rep.categorical_stats:
                        pm_phase_acc = pm_rep.categorical_stats["phase"].normalized_accuracy

        diagnostics.append(
            PmidDiagnostic(
                pmid=pmid,
                manual_seqs=len(m_seq_set),
                llm_seqs=len(l_seq_set),
                seq_overlap=len(m_seq_set & l_seq_set),
                missing_seqs=missing,
                extra_seqs=extra,
                manual_assembling=m_asm,
                llm_assembling=l_asm,
                matched_assembling=matched_asm,
                assembling_recall=asm_rec,
                manual_none=m_none,
                llm_none=l_none,
                matched_none=matched_none,
                none_recall=none_rec,
                condition_precision=cond_prec,
                solution_both_nonnull=sol_both,
                solution_norm_match=sol_norm,
                pm_avg_categorical_accuracy=pm_avg_acc,
                pm_sequence_accuracy=pm_seq_acc,
                pm_phase_accuracy=pm_phase_acc,
            )
        )

    diagnostics.sort(key=lambda d: (d.missed_assembling, d.manual_assembling), reverse=True)
    return diagnostics


def export_per_pmid_diagnostics_csv(
    diagnostics: Sequence[PmidDiagnostic],
    output_path: str | Path,
) -> Path:
    """Export per-PMID diagnostics to a CSV file for reproducible reporting."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [d.to_dict() for d in diagnostics]
    fieldnames = list(rows[0].keys()) if rows else [
        "pmid", "manual_rows", "llm_rows", "matched_rows", "condition_recall",
        "condition_precision", "condition_f1", "pm_avg_categorical_accuracy",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out


def format_per_pmid_diagnostics(diagnostics: Sequence[PmidDiagnostic]) -> str:
    """Format per-PMID diagnostics as an aligned summary table plus macro/median vs micro stats."""
    header = (
        f"{'PMID':<10} {'Rows(M/L/Hit)':>13} {'CondR':>6} {'CondP':>6} {'CondF1':>7} "
        f"{'Seq(M/L/O)':>11} {'SeqR':>6} {'SeqP':>6} {'AsmR':>6} {'NoneR':>6} {'PM-Avg':>7}"
    )
    lines = [header, "-" * len(header)]
    for d in diagnostics:
        rows_col = f"{d.manual_rows}/{d.llm_rows}/{d.matched_rows}"
        seq_col = f"{d.manual_seqs}/{d.llm_seqs}/{d.seq_overlap}"
        seq_r_col = f"{d.sequence_recall:>5.1%}" if d.manual_seqs > 0 else f"{'-':>6}"
        seq_p_col = f"{d.sequence_precision:>5.1%}" if d.llm_seqs > 0 else f"{'-':>6}"
        asm_col = f"{d.assembling_recall:>5.1%}" if d.manual_assembling > 0 else f"{'-':>6}"
        none_col = f"{d.none_recall:>5.1%}" if d.manual_none > 0 else f"{'-':>6}"
        pm_col = (
            f"{d.pm_avg_categorical_accuracy:>6.1%}"
            if d.pm_avg_categorical_accuracy is not None
            else f"{'-':>7}"
        )
        lines.append(
            f"{d.pmid:<10} {rows_col:>13} {d.condition_recall:>5.1%} "
            f"{d.condition_precision:>5.1%} {d.condition_f1:>6.1%} "
            f"{seq_col:>11} {seq_r_col:>6} {seq_p_col:>6} {asm_col:>6} {none_col:>6} {pm_col}"
        )

    if diagnostics:
        tot_m = sum(d.manual_rows for d in diagnostics)
        tot_l = sum(d.llm_rows for d in diagnostics)
        tot_hit = sum(d.matched_rows for d in diagnostics)
        micro_r = tot_hit / tot_m if tot_m else 0.0
        micro_p = tot_hit / tot_l if tot_l else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

        tot_m_seq = sum(d.manual_seqs for d in diagnostics)
        tot_l_seq = sum(d.llm_seqs for d in diagnostics)
        tot_o_seq = sum(d.seq_overlap for d in diagnostics)
        micro_seq_r = f"{(tot_o_seq / tot_m_seq):>5.1%}" if tot_m_seq else f"{'-':>6}"
        micro_seq_p = f"{(tot_o_seq / tot_l_seq):>5.1%}" if tot_l_seq else f"{'-':>6}"

        tot_m_asm = sum(d.manual_assembling for d in diagnostics)
        tot_hit_asm = sum(d.matched_assembling for d in diagnostics)
        micro_asm_r = f"{(tot_hit_asm / tot_m_asm):>5.1%}" if tot_m_asm else f"{'-':>6}"

        tot_m_none = sum(d.manual_none for d in diagnostics)
        tot_hit_none = sum(d.matched_none for d in diagnostics)
        micro_none_r = f"{(tot_hit_none / tot_m_none):>5.1%}" if tot_m_none else f"{'-':>6}"

        with_manual = [d for d in diagnostics if d.manual_rows > 0]
        macro_r = sum(d.condition_recall for d in with_manual) / len(with_manual) if with_manual else 0.0
        macro_p = sum(d.condition_precision for d in with_manual) / len(with_manual) if with_manual else 0.0
        macro_f1 = sum(d.condition_f1 for d in with_manual) / len(with_manual) if with_manual else 0.0
        med_r = median([d.condition_recall for d in with_manual]) if with_manual else 0.0
        med_p = median([d.condition_precision for d in with_manual]) if with_manual else 0.0
        med_f1 = median([d.condition_f1 for d in with_manual]) if with_manual else 0.0

        seq_r_vals = [d.sequence_recall for d in diagnostics if d.manual_seqs > 0]
        macro_seq_r = f"{(sum(seq_r_vals) / len(seq_r_vals)):>5.1%}" if seq_r_vals else f"{'-':>6}"
        med_seq_r = f"{median(seq_r_vals):>5.1%}" if seq_r_vals else f"{'-':>6}"

        seq_p_vals = [d.sequence_precision for d in diagnostics if d.llm_seqs > 0]
        macro_seq_p = f"{(sum(seq_p_vals) / len(seq_p_vals)):>5.1%}" if seq_p_vals else f"{'-':>6}"
        med_seq_p = f"{median(seq_p_vals):>5.1%}" if seq_p_vals else f"{'-':>6}"

        asm_vals = [d.assembling_recall for d in diagnostics if d.manual_assembling > 0]
        macro_asm_r = f"{(sum(asm_vals) / len(asm_vals)):>5.1%}" if asm_vals else f"{'-':>6}"
        med_asm_r = f"{median(asm_vals):>5.1%}" if asm_vals else f"{'-':>6}"

        none_vals = [d.none_recall for d in diagnostics if d.manual_none > 0]
        macro_none_r = f"{(sum(none_vals) / len(none_vals)):>5.1%}" if none_vals else f"{'-':>6}"
        med_none_r = f"{median(none_vals):>5.1%}" if none_vals else f"{'-':>6}"

        pm_vals = [
            d.pm_avg_categorical_accuracy
            for d in with_manual
            if d.pm_avg_categorical_accuracy is not None
        ]
        macro_pm = f"{(sum(pm_vals) / len(pm_vals)):>6.1%}" if pm_vals else f"{'-':>7}"
        med_pm = f"{median(pm_vals):>6.1%}" if pm_vals else f"{'-':>7}"

        lines.append("-" * len(header))
        lines.append(
            f"{'MICRO':<10} {f'{tot_m}/{tot_l}/{tot_hit}':>13} {micro_r:>5.1%} "
            f"{micro_p:>5.1%} {micro_f1:>6.1%} "
            f"{f'{tot_m_seq}/{tot_l_seq}/{tot_o_seq}':>11} "
            f"{micro_seq_r:>6} {micro_seq_p:>6} {micro_asm_r:>6} {micro_none_r:>6}"
        )
        lines.append(
            f"{'MACRO':<10} {'(per-paper)':>13} {macro_r:>5.1%} "
            f"{macro_p:>5.1%} {macro_f1:>6.1%} {'':>11} "
            f"{macro_seq_r:>6} {macro_seq_p:>6} {macro_asm_r:>6} {macro_none_r:>6} {macro_pm}"
        )
        lines.append(
            f"{'MEDIAN':<10} {'(per-paper)':>13} {med_r:>5.1%} "
            f"{med_p:>5.1%} {med_f1:>6.1%} {'':>11} "
            f"{med_seq_r:>6} {med_seq_p:>6} {med_asm_r:>6} {med_none_r:>6} {med_pm}"
        )

    detail_lines = []
    for d in diagnostics:
        if d.missing_seqs or d.extra_seqs:
            parts = [f"PMID {d.pmid}:"]
            if d.missing_seqs:
                parts.append(f"missing_seqs={d.missing_seqs}")
            if d.extra_seqs:
                parts.append(f"extra_seqs={d.extra_seqs}")
            detail_lines.append("  " + " | ".join(parts))

    if detail_lines:
        lines.append("")
        lines.append("Sequence Mismatches:")
        lines.extend(detail_lines)

    return "\n".join(lines)


def diagnose_run_per_pmid(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    pmids: Optional[Sequence[str]] = None,
    *,
    apply_audit_adjustments: bool = False,
    audit_run_identifier: Optional[int] = None,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: Literal["exclude_from_fp", "promote_to_ground_truth"] = "exclude_from_fp",
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    export_csv_path: Optional[str | Path] = None,
    session: Optional[Session] = None,
) -> tuple[list[PmidDiagnostic], str]:
    """Load manual and LLM rows from DB and return (per-PMID diagnostics, formatted table).

    When ``apply_audit_adjustments=True``, applies saved ``GoldenDisagreementAudit``
    verdicts to in-memory clones before computing per-paper metrics.
    """

    def _run(s: Session) -> tuple[list[PmidDiagnostic], str]:
        m_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == manual_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
        )
        l_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == llm_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.LLM,
        )
        if pmids is not None:
            pmid_list = list(pmids)
            m_stmt = m_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
            l_stmt = l_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
        manual = s.exec(m_stmt).all()
        llm = s.exec(l_stmt).all()
        if pmids is None:
            manual = restrict_manual_to_llm_pmids(manual, llm)

        pm_manual: Optional[Sequence[PeptideEntry]] = None
        pm_llm: Optional[Sequence[PeptideEntry]] = None
        if apply_audit_adjustments:
            a_stmt = select(GoldenDisagreementAudit).where(
                GoldenDisagreementAudit.llm_run_identifier == llm_run_identifier
            )
            if audit_run_identifier is not None:
                a_stmt = a_stmt.where(
                    GoldenDisagreementAudit.audit_run_identifier == audit_run_identifier
                )
            if pmids is not None:
                a_stmt = a_stmt.where(
                    GoldenDisagreementAudit.pmid.in_(list(pmids))  # type: ignore[union-attr]
                )
            audits = s.exec(a_stmt).all()
            if audits:
                manual, llm, pm_manual, pm_llm, _ = apply_audit_adjustments_to_entries(
                    manual,
                    llm,
                    audits,
                    min_confidence=min_confidence,
                    prefer_human_verdict=prefer_human_verdict,
                    uncurated_llm_handling=uncurated_llm_handling,
                    apply_assumptions=apply_assumptions,
                    synthetic_sampling=synthetic_sampling,
                    synthetic_config=synthetic_config,
                )

        diags = compare_runs_per_pmid(
            manual,
            llm,
            pm_manual_entries=pm_manual,
            pm_llm_entries=pm_llm,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )
        if export_csv_path is not None:
            export_per_pmid_diagnostics_csv(diags, export_csv_path)
        return diags, format_per_pmid_diagnostics(diags)

    if session is not None:
        return _run(session)
    with get_session_context() as s:
        return _run(s)


# ---------------------------------------------------------------------------
# PeptideMiner Paper Evaluation Protocol (Yang et al., arXiv:2411.05421v1)
# ---------------------------------------------------------------------------

PEPTIDEMINER_CATEGORICAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("sequence", "sequence"),
    ("phase", "type"),
    ("n_terminal", "n_terminal"),
    ("c_terminal", "c_terminal"),
    ("category", "peptide_conjugate_mixture"),
    ("conjugate_partner", "conjugate_partner"),
    ("solution", "solution"),
)

PEPTIDEMINER_NUMERICAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("ph", "ph"),
    ("temperature", "temperature"),
    ("concentration", "peptide_concentration"),
    ("solvent_ratio", "volume_ratio"),
)


def parse_volume_ratio_float(value: Optional[str]) -> Optional[float]:
    """Parse a volume_ratio string into a numeric fraction in [0, 1].

    Examples:
        '1', '100', '100/0' -> 1.0
        '5/95'              -> 0.05
        '50:50'             -> 0.5
        '0.05'              -> 0.05
    """
    norm = normalize_volume_ratio(value)
    if norm is None:
        return None
    if norm == "1":
        return 1.0
    sep = "/" if "/" in norm else (":" if ":" in norm else None)
    if sep is not None:
        parts = norm.split(sep)
        if len(parts) == 2:
            try:
                a, b = float(parts[0]), float(parts[1])
            except ValueError:
                return None
            if a < 0 or b < 0 or (a + b) == 0:
                return None
            return a / (a + b)
        return None
    try:
        val = float(norm)
    except ValueError:
        return None
    if val < 0:
        return None
    if val > 1.0 and val <= 100.0:
        return val / 100.0
    return val


def _is_nonnull(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        cleaned = value.strip().lower()
        return bool(cleaned) and cleaned not in {"nan", "np", "n/a", "null"}
    return True


def _peptideminer_categorical_match(
    attr_name: str, manual: PeptideEntry, llm: PeptideEntry
) -> tuple[bool, bool, bool]:
    """Return (exact_match, normalized_match, both_nonnull) under PeptideMiner rules.

    Following Yang et al. (Methods, p. 10), both-empty / both-'nan' predictions
    count as True (aligned), while one-missing vs one-present counts as False.
    For 'solution', both solute and solvent components must match completely.
    """
    mv = getattr(manual, attr_name)
    lv = getattr(llm, attr_name)
    m_ok = _is_nonnull(mv)
    l_ok = _is_nonnull(lv)

    if not m_ok and not l_ok:
        return True, True, False
    if m_ok != l_ok:
        return False, False, False

    if attr_name == "sequence":
        m_str = str(mv).strip()
        l_str = str(lv).strip()
        return m_str == l_str, m_str.upper() == l_str.upper(), True
    if attr_name == "type":
        m_str = str(mv).strip()
        l_str = str(lv).strip()
        return m_str == l_str, normalize_phase(m_str) == normalize_phase(l_str), True
    if attr_name == "n_terminal":
        return mv == lv, normalize_n_terminal(mv) == normalize_n_terminal(lv), True
    if attr_name == "c_terminal":
        return mv == lv, normalize_c_terminal(mv) == normalize_c_terminal(lv), True
    if attr_name == "conjugate_partner":
        return (
            mv == lv,
            normalize_conjugate_partner(mv) == normalize_conjugate_partner(lv),
            True,
        )
    if attr_name == "solution":
        exact = str(mv).strip().lower() == str(lv).strip().lower()
        if exact:
            return True, True, True
        ms_sol = extract_solvent_tokens(manual.solution)
        ls_sol = extract_solvent_tokens(llm.solution)
        if ms_sol and ls_sol and ms_sol == ls_sol:
            return False, True, True
        ms_all = extract_solvent_tokens(manual.solution, manual.solvent)
        ls_all = extract_solvent_tokens(llm.solution, llm.solvent)
        return False, bool(ms_all and ls_all and ms_all == ls_all), True

    m_str = str(mv).strip()
    l_str = str(lv).strip()
    return m_str == l_str, m_str.lower() == l_str.lower(), True


def _get_numeric_value(entry: PeptideEntry, attr_name: str) -> Optional[float]:
    if attr_name == "volume_ratio":
        return parse_volume_ratio_float(entry.volume_ratio)
    val = getattr(entry, attr_name)
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _peptideminer_alignment_score(
    manual: PeptideEntry,
    llm: PeptideEntry,
    bounds: Mapping[str, tuple[float, float]],
    include_seq_phase: bool = False,
) -> float:
    """Score closeness of a ground-truth row to an LLM prediction on target entities."""
    score = 0.0
    if include_seq_phase:
        if manual.sequence.strip().upper() == llm.sequence.strip().upper():
            score += 2.0
        if normalize_phase(manual.type) == normalize_phase(llm.type):
            score += 2.0

    for _, attr in PEPTIDEMINER_CATEGORICAL_FIELDS:
        if attr in {"sequence", "type"}:
            continue
        _, norm_match, _ = _peptideminer_categorical_match(attr, manual, llm)
        if norm_match:
            score += 1.0

    for _, attr in PEPTIDEMINER_NUMERICAL_FIELDS:
        mv = _get_numeric_value(manual, attr)
        lv = _get_numeric_value(llm, attr)
        if mv is not None and lv is not None:
            lo, hi = bounds.get(attr, (0.0, 1.0))
            span = (hi - lo) if hi > lo else 1.0
            norm_err = min(1.0, abs(mv - lv) / span)
            score += 1.0 - norm_err
    return score


def _find_best_peptideminer_match(
    pred: PeptideEntry,
    manual_candidates: Sequence[PeptideEntry],
    bounds: Mapping[str, tuple[float, float]],
) -> PeptideEntry:
    """Select the ground-truth entry for a prediction per Yang et al. Methods (p. 10).

    1. Filter manual entries for the same PMID that match both predicted sequence
       and self-assembly phase.
    2. If multiple direct matches exist, pick the one closest on remaining entities.
    3. If no direct match exists, pick the closest manual entry across all entities.
    """
    pred_seq = pred.sequence.strip().upper()
    pred_phase = normalize_phase(pred.type)

    direct = [
        m
        for m in manual_candidates
        if m.sequence.strip().upper() == pred_seq
        and normalize_phase(m.type) == pred_phase
    ]
    if len(direct) == 1:
        return direct[0]
    if len(direct) > 1:
        return max(
            direct,
            key=lambda m: _peptideminer_alignment_score(
                m, pred, bounds, include_seq_phase=False
            ),
        )
    return max(
        manual_candidates,
        key=lambda m: _peptideminer_alignment_score(
            m, pred, bounds, include_seq_phase=True
        ),
    )


@dataclass
class PeptideMinerCategoricalStats:
    """Prediction-driven categorical accuracy stats matching Yang et al. Fig. 4c."""

    total: int = 0
    exact_correct: int = 0
    normalized_correct: int = 0
    both_nonnull: int = 0
    both_nonnull_normalized_correct: int = 0

    @property
    def exact_accuracy(self) -> float:
        return self.exact_correct / self.total if self.total else 0.0

    @property
    def normalized_accuracy(self) -> float:
        return self.normalized_correct / self.total if self.total else 0.0

    @property
    def nonnull_accuracy(self) -> float:
        return (
            self.both_nonnull_normalized_correct / self.both_nonnull
            if self.both_nonnull
            else 0.0
        )


@dataclass
class PeptideMinerNumericalStats:
    """Numerical MAE stats matching Yang et al. Fig. 4d (excluding missing predictions)."""

    manual_nonnull: int = 0
    evaluated: int = 0
    raw_mae: Optional[float] = None
    normalized_mae: Optional[float] = None
    clamped_normalized_mae: Optional[float] = None
    median_abs_error: Optional[float] = None
    max_abs_error: Optional[float] = None
    raw_errors: list[float] = field(default_factory=list)
    normalized_errors: list[float] = field(default_factory=list)


@dataclass
class PeptideMinerBenchmarkReport:
    """Benchmark report implementing the PeptideMiner paper evaluation protocol."""

    manual_pmids: int
    llm_pmids: int
    covered_pmids: int
    manual_rows_scored: int
    llm_rows_evaluated: int
    categorical_stats: dict[str, PeptideMinerCategoricalStats] = field(
        default_factory=dict
    )
    numerical_stats: dict[str, PeptideMinerNumericalStats] = field(default_factory=dict)

    @property
    def average_categorical_exact_accuracy(self) -> float:
        vals = [st.exact_accuracy for st in self.categorical_stats.values() if st.total]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def average_categorical_normalized_accuracy(self) -> float:
        vals = [
            st.normalized_accuracy for st in self.categorical_stats.values() if st.total
        ]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def average_categorical_nonnull_accuracy(self) -> float:
        """Mean normalized accuracy over fields where both manual and LLM are non-null."""
        vals = [
            st.nonnull_accuracy
            for st in self.categorical_stats.values()
            if st.both_nonnull
        ]
        return sum(vals) / len(vals) if vals else 0.0

    def format_report(self) -> str:
        """Format categorical accuracy (Fig. 4c) and numerical MAE (Fig. 4d) tables."""
        lines = [
            f"PMIDs covered: {self.covered_pmids}/{self.manual_pmids} "
            f"(LLM PMIDs: {self.llm_pmids})",
            f"Entries: Manual (covered PMIDs)={self.manual_rows_scored} | "
            f"LLM evaluated={self.llm_rows_evaluated}",
            f"Avg Categorical Accuracy: Exact={self.average_categorical_exact_accuracy:.1%}, "
            f"Normalized={self.average_categorical_normalized_accuracy:.1%}",
            "",
            f"{'Categorical Field':<22} {'Exact':>8} {'Norm':>8} {'NonNull':>9} {'N':>6}",
        ]
        for label, st in self.categorical_stats.items():
            ex = f"{st.exact_accuracy:.1%}" if st.total else "-"
            nm = f"{st.normalized_accuracy:.1%}" if st.total else "-"
            nn = (
                f"{st.nonnull_accuracy:.1%}"
                if st.both_nonnull
                else "-"
            )
            lines.append(f"{label:<22} {ex:>8} {nm:>8} {nn:>9} {st.total:>6}")

        lines.extend(
            [
                "",
                f"{'Numerical Field':<22} {'NormMAE':>8} {'RawMAE':>9} {'MedAE':>8} {'Eval/Man':>10}",
            ]
        )
        for label, st in self.numerical_stats.items():
            nmae = f"{st.normalized_mae:.4f}" if st.normalized_mae is not None else "-"
            rmae = f"{st.raw_mae:.4f}" if st.raw_mae is not None else "-"
            med = (
                f"{st.median_abs_error:.4f}"
                if st.median_abs_error is not None
                else "-"
            )
            cov = f"{st.evaluated}/{st.manual_nonnull}"
            lines.append(f"{label:<22} {nmae:>8} {rmae:>9} {med:>8} {cov:>10}")

        lines.append("")
        lines.append(
            "Note: Mirrors Yang et al. (arXiv:2411.05421v1) prediction-driven matching, "
            "null-aligned categorical accuracy, and [0,1]-normalized MAE (excluding missing predictions). "
            "Non-terminal modification and thermal process are omitted as they are not in PeptideEntry."
        )
        return "\n".join(lines)


def compare_runs_peptideminer(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    numerical_bounds: Optional[Mapping[str, tuple[float, float]]] = None,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> PeptideMinerBenchmarkReport:
    """Evaluate LLM extractions against manual entries using the PeptideMiner paper protocol."""
    if synthetic_sampling:
        llm_entries = expand_entries_peptideminer_synthetic(
            llm_entries, config=synthetic_config
        )
    elif apply_assumptions:
        llm_entries = apply_default_assumptions(llm_entries)
    bounds = (
        dict(numerical_bounds)
        if numerical_bounds is not None
        else dict(PEPTIDEMINER_NUMERICAL_BOUNDS)
    )

    m_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in manual_entries:
        m_by_pmid[e.pmid].append(e)

    l_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
    for e in llm_entries:
        l_by_pmid[e.pmid].append(e)

    manual_pmids = set(m_by_pmid.keys())
    llm_pmids = set(l_by_pmid.keys())
    covered_pmids = manual_pmids & llm_pmids

    manual_rows_covered = sum(len(m_by_pmid[p]) for p in covered_pmids)

    cat_stats: dict[str, PeptideMinerCategoricalStats] = {
        label: PeptideMinerCategoricalStats()
        for label, _ in PEPTIDEMINER_CATEGORICAL_FIELDS
    }
    raw_errors: dict[str, list[float]] = {
        label: [] for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS
    }
    norm_errors: dict[str, list[float]] = {
        label: [] for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS
    }
    num_manual_nonnull: dict[str, int] = {
        label: 0 for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS
    }

    llm_rows_evaluated = 0
    for pmid in sorted(covered_pmids):
        m_list = m_by_pmid[pmid]
        for pred in l_by_pmid[pmid]:
            llm_rows_evaluated += 1
            gt = _find_best_peptideminer_match(pred, m_list, bounds)

            for label, attr in PEPTIDEMINER_CATEGORICAL_FIELDS:
                st = cat_stats[label]
                st.total += 1
                ex, nm, both_nn = _peptideminer_categorical_match(attr, gt, pred)
                if ex:
                    st.exact_correct += 1
                if nm:
                    st.normalized_correct += 1
                if both_nn:
                    st.both_nonnull += 1
                    if nm:
                        st.both_nonnull_normalized_correct += 1

            for label, attr in PEPTIDEMINER_NUMERICAL_FIELDS:
                mv = _get_numeric_value(gt, attr)
                lv = _get_numeric_value(pred, attr)
                if mv is not None:
                    num_manual_nonnull[label] += 1
                if mv is not None and lv is not None:
                    err = abs(lv - mv)
                    raw_errors[label].append(err)
                    lo, hi = bounds.get(attr, (0.0, 1.0))
                    span = (hi - lo) if hi > lo else 1.0
                    norm_errors[label].append(err / span)

    num_stats: dict[str, PeptideMinerNumericalStats] = {}
    for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS:
        errs = raw_errors[label]
        nerrs = norm_errors[label]
        if errs:
            num_stats[label] = PeptideMinerNumericalStats(
                manual_nonnull=num_manual_nonnull[label],
                evaluated=len(errs),
                raw_mae=sum(errs) / len(errs),
                normalized_mae=sum(nerrs) / len(nerrs),
                clamped_normalized_mae=sum(min(1.0, e) for e in nerrs) / len(nerrs),
                median_abs_error=median(errs),
                max_abs_error=max(errs),
                raw_errors=list(errs),
                normalized_errors=list(nerrs),
            )
        else:
            num_stats[label] = PeptideMinerNumericalStats(
                manual_nonnull=num_manual_nonnull[label],
                evaluated=0,
            )

    return PeptideMinerBenchmarkReport(
        manual_pmids=len(manual_pmids),
        llm_pmids=len(llm_pmids),
        covered_pmids=len(covered_pmids),
        manual_rows_scored=manual_rows_covered,
        llm_rows_evaluated=llm_rows_evaluated,
        categorical_stats=cat_stats,
        numerical_stats=num_stats,
    )


def benchmark_run_peptideminer(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    pmids: Optional[Sequence[str]] = PEPTIDEMINER_TEST_PMIDS,
    session: Optional[Session] = None,
    numerical_bounds: Optional[Mapping[str, tuple[float, float]]] = None,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> PeptideMinerBenchmarkReport:
    """Load manual and LLM rows from DB and evaluate using the PeptideMiner paper protocol."""

    def _run(s: Session) -> PeptideMinerBenchmarkReport:
        m_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == manual_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
        )
        l_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == llm_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.LLM,
        )
        if pmids is not None:
            pmid_list = list(pmids)
            m_stmt = m_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
            l_stmt = l_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
        manual = s.exec(m_stmt).all()
        llm = s.exec(l_stmt).all()
        if pmids is None:
            manual = restrict_manual_to_llm_pmids(manual, llm)
        return compare_runs_peptideminer(
            manual,
            llm,
            numerical_bounds=numerical_bounds,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )

    if session is not None:
        return _run(session)
    with get_session_context() as s:
        return _run(s)


PEPTIDEMINER_PAPER_BASELINES_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "data"
    / "literature"
    / "peptideminer"
    / "paper_baselines.json"
)


def load_peptideminer_paper_baselines(
    path: Optional[Path | str] = None,
) -> dict[str, list[PeptideEntry]]:
    """Load PeptideMiner paper baseline predictions (Pretrained & Fine-tuned GPT-3.5).

    Parsed from ``lamm-mit/PeptideMiner`` saved notebook outputs
    (``scripts/comparison/pretrain.ipynb`` and ``fine-tuning.ipynb``) across
    all 23 held-out test papers.
    """
    target = Path(path) if path is not None else PEPTIDEMINER_PAPER_BASELINES_PATH
    if not target.exists():
        return {}

    payload = json.loads(target.read_text(encoding="utf-8"))
    baselines: dict[str, list[PeptideEntry]] = {}
    for label, rows in payload.get("baselines", {}).items():
        baselines[label] = [
            PeptideEntry(
                pmid=str(r["pmid"]),
                sequence=str(r.get("sequence") or ""),
                length=int(r.get("length") or len(str(r.get("sequence") or ""))),
                type=r.get("type"),
                n_terminal=r.get("n_terminal"),
                c_terminal=r.get("c_terminal"),
                peptide_conjugate_mixture=r.get("peptide_conjugate_mixture"),
                conjugate_partner=r.get("conjugate_partner"),
                solution=r.get("solution"),
                volume_ratio=r.get("volume_ratio"),
                ph=r.get("ph"),
                temperature=r.get("temperature"),
                peptide_concentration=r.get("peptide_concentration"),
                extraction_mode=ExtractionMode.LLM,
                model=label,
            )
            for r in rows
        ]
    return baselines


def format_peptideminer_comparison(
    reports: Mapping[str, PeptideMinerBenchmarkReport],
    *,
    use_normalized: bool = True,
) -> str:
    """Format a side-by-side comparison table across multiple PeptideMinerBenchmarkReports."""
    if not reports:
        return "No reports to compare."

    names = list(reports.keys())
    col_w = max(20, *(len(n) + 2 for n in names))
    header = f"{'Metric':<24}" + "".join(f"{n:>{col_w}}" for n in names)
    sep = "-" * len(header)
    lines = [header, sep]

    lines.append(
        f"{'PMIDs covered':<24}"
        + "".join(
            f"{f'{r.covered_pmids}/{r.manual_pmids}':>{col_w}}"
            for r in reports.values()
        )
    )
    lines.append(
        f"{'LLM entries evaluated':<24}"
        + "".join(f"{r.llm_rows_evaluated:>{col_w}}" for r in reports.values())
    )
    lines.append(
        f"{'Avg Categorical Acc':<24}"
        + "".join(
            f"{(r.average_categorical_normalized_accuracy if use_normalized else r.average_categorical_exact_accuracy):>{col_w}.1%}"
            for r in reports.values()
        )
    )
    lines.append(sep)

    for label, _ in PEPTIDEMINER_CATEGORICAL_FIELDS:
        row_vals = []
        for r in reports.values():
            st = r.categorical_stats.get(label)
            if st and st.total:
                acc = st.normalized_accuracy if use_normalized else st.exact_accuracy
                row_vals.append(f"{acc:>{col_w}.1%}")
            else:
                row_vals.append(f"{'-':>{col_w}}")
        lines.append(f"{label:<24}" + "".join(row_vals))

    lines.append(sep)
    for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS:
        row_vals = []
        for r in reports.values():
            st = r.numerical_stats.get(label)
            if st and st.normalized_mae is not None and st.raw_mae is not None:
                cell = f"{st.normalized_mae:.4f} ({st.raw_mae:.2f})"
                row_vals.append(f"{cell:>{col_w}}")
            else:
                row_vals.append(f"{'-':>{col_w}}")
        lines.append(f"{label + ' NormMAE (Raw)':<24}" + "".join(row_vals))

    return "\n".join(lines)


def benchmark_run_peptideminer_vs_paper(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    pmids: Optional[Sequence[str]] = PEPTIDEMINER_TEST_PMIDS,
    llm_label: Optional[str] = None,
    session: Optional[Session] = None,
    numerical_bounds: Optional[Mapping[str, tuple[float, float]]] = None,
    *,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> tuple[dict[str, PeptideMinerBenchmarkReport], str]:
    """Compare an LLM run against both PeptideMiner paper baselines on the same manual set."""

    def _run(s: Session) -> tuple[dict[str, PeptideMinerBenchmarkReport], str]:
        m_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == manual_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
        )
        l_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == llm_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.LLM,
        )
        if pmids is not None:
            pmid_list = list(pmids)
            m_stmt = m_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
            l_stmt = l_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]

        manual = s.exec(m_stmt).all()
        llm = s.exec(l_stmt).all()
        if pmids is None:
            manual = restrict_manual_to_llm_pmids(manual, llm)

        reports: dict[str, PeptideMinerBenchmarkReport] = {}
        for base_name, base_entries in load_peptideminer_paper_baselines().items():
            reports[base_name] = compare_runs_peptideminer(
                manual, base_entries, numerical_bounds=numerical_bounds
            )

        if llm_label is not None:
            label = llm_label
        else:
            models = sorted({e.model for e in llm if e.model})
            label = (
                f"{models[0]} (run {llm_run_identifier})"
                if models
                else f"Our LLM (run {llm_run_identifier})"
            )

        reports[label] = compare_runs_peptideminer(
            manual,
            llm,
            numerical_bounds=numerical_bounds,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )
        return reports, format_peptideminer_comparison(reports)

    if session is not None:
        return _run(session)
    with get_session_context() as s:
        return _run(s)


# ---------------------------------------------------------------------------
# Audit-Adjusted Benchmark Engine
# ---------------------------------------------------------------------------

_NUMERIC_ENTRY_FIELDS = frozenset(
    {"temperature", "ph", "peptide_concentration", "incubation_period"}
)


@dataclass
class AuditAdjustmentSummary:
    """Counts of high-confidence / human-verified audit adjustments applied."""

    field_fixes_applied: int = 0
    equivalent_normalizations_applied: int = 0
    valid_uncurated_llm_excluded_from_fp: int = 0
    erroneous_manual_excluded: int = 0
    min_confidence: float = 0.8
    uncurated_llm_handling: str = "exclude_from_fp"
    valid_uncurated_llm_promoted: int = 0


@dataclass
class AuditAdjustedBenchmarkReport:
    """Side-by-side comparison of raw golden metrics vs audit-adjusted metrics."""

    raw_golden: GoldenBenchmarkReport
    adjusted_golden: GoldenBenchmarkReport
    raw_peptideminer: Optional[PeptideMinerBenchmarkReport]
    adjusted_peptideminer: Optional[PeptideMinerBenchmarkReport]
    adjustment_summary: AuditAdjustmentSummary

    def format_report(self) -> str:
        """Render a side-by-side Raw vs Audit-Adjusted comparison table."""
        s = self.adjustment_summary
        r_g = self.raw_golden
        a_g = self.adjusted_golden

        lines = [
            "# Audit-Adjusted Benchmark Report",
            "",
            (
                f"Adjustments applied (min_confidence={s.min_confidence:.2f}, "
                f"uncurated_llm_handling={s.uncurated_llm_handling}): "
                f"field_fixes={s.field_fixes_applied}, "
                f"equiv_norm={s.equivalent_normalizations_applied}, "
                f"erroneous_manual_excluded={s.erroneous_manual_excluded}, "
                f"valid_uncurated_excluded_from_fp={s.valid_uncurated_llm_excluded_from_fp}, "
                f"valid_uncurated_promoted={s.valid_uncurated_llm_promoted}"
            ),
            "",
            f"{'Metric':<28} {'Raw':>14} {'Audit-Adj':>14} {'Delta':>10}",
            "-" * 68,
            f"{'PMIDs covered':<28} {f'{r_g.covered_pmids}/{r_g.manual_pmids}':>14} {f'{a_g.covered_pmids}/{a_g.manual_pmids}':>14} {'-':>10}",
            f"{'Manual rows (covered)':<28} {r_g.manual_rows_scored:>14} {a_g.manual_rows_scored:>14} {a_g.manual_rows_scored - r_g.manual_rows_scored:>+10d}",
            f"{'LLM rows total':<28} {r_g.llm_rows_total:>14} {a_g.llm_rows_total:>14} {a_g.llm_rows_total - r_g.llm_rows_total:>+10d}",
            f"{'Sequence Recall':<28} {r_g.sequence_recall:>13.1%} {a_g.sequence_recall:>13.1%} {(a_g.sequence_recall - r_g.sequence_recall) * 100:>+9.1f}%",
            f"{'Sequence Precision':<28} {r_g.sequence_precision:>13.1%} {a_g.sequence_precision:>13.1%} {(a_g.sequence_precision - r_g.sequence_precision) * 100:>+9.1f}%",
            f"{'Sequence F1':<28} {r_g.sequence_f1:>13.1%} {a_g.sequence_f1:>13.1%} {(a_g.sequence_f1 - r_g.sequence_f1) * 100:>+9.1f}%",
            f"{'Assembling Condition R':<28} {r_g.assembling_condition_recall:>13.1%} {a_g.assembling_condition_recall:>13.1%} {(a_g.assembling_condition_recall - r_g.assembling_condition_recall) * 100:>+9.1f}%",
            f"{'None Condition R':<28} {r_g.none_condition_recall:>13.1%} {a_g.none_condition_recall:>13.1%} {(a_g.none_condition_recall - r_g.none_condition_recall) * 100:>+9.1f}%",
            f"{'Condition Precision':<28} {r_g.condition_precision:>13.1%} {a_g.condition_precision:>13.1%} {(a_g.condition_precision - r_g.condition_precision) * 100:>+9.1f}%",
            "",
            f"{'Field (Norm Acc)':<28} {'Raw':>14} {'Audit-Adj':>14} {'Delta':>10}",
            "-" * 68,
        ]

        for fname in r_g.field_stats:
            r_st = r_g.field_stats[fname]
            a_st = a_g.field_stats.get(fname, FieldMatchStats())
            r_acc = (r_st.normalized_match / r_st.both_nonnull) if r_st.both_nonnull else None
            a_acc = (a_st.normalized_match / a_st.both_nonnull) if a_st.both_nonnull else None
            r_cell = f"{r_acc:.1%} ({r_st.both_nonnull})" if r_acc is not None else "-"
            a_cell = f"{a_acc:.1%} ({a_st.both_nonnull})" if a_acc is not None else "-"
            if r_acc is not None and a_acc is not None:
                d_cell = f"{(a_acc - r_acc) * 100:>+9.1f}%"
            else:
                d_cell = f"{'-':>10}"
            lines.append(f"{fname:<28} {r_cell:>14} {a_cell:>14} {d_cell:>10}")

        if self.raw_peptideminer is not None and self.adjusted_peptideminer is not None:
            r_pm = self.raw_peptideminer
            a_pm = self.adjusted_peptideminer
            lines.extend(
                [
                    "",
                    "PeptideMiner Protocol (Raw vs Audit-Adjusted)",
                    f"{'Metric':<28} {'Raw':>18} {'Audit-Adj':>18} {'Delta':>10}",
                    "-" * 76,
                    (
                        f"{'Avg Categorical Exact':<28} "
                        f"{r_pm.average_categorical_exact_accuracy:>17.1%} "
                        f"{a_pm.average_categorical_exact_accuracy:>17.1%} "
                        f"{(a_pm.average_categorical_exact_accuracy - r_pm.average_categorical_exact_accuracy) * 100:>+9.1f}%"
                    ),
                    (
                        f"{'Avg Categorical Norm':<28} "
                        f"{r_pm.average_categorical_normalized_accuracy:>17.1%} "
                        f"{a_pm.average_categorical_normalized_accuracy:>17.1%} "
                        f"{(a_pm.average_categorical_normalized_accuracy - r_pm.average_categorical_normalized_accuracy) * 100:>+9.1f}%"
                    ),
                ]
            )
            for label, _ in PEPTIDEMINER_CATEGORICAL_FIELDS:
                r_cat = r_pm.categorical_stats.get(label)
                a_cat = a_pm.categorical_stats.get(label)
                if r_cat and a_cat and r_cat.total and a_cat.total:
                    r_val = r_cat.normalized_accuracy
                    a_val = a_cat.normalized_accuracy
                    lines.append(
                        f"{f'  {label} (Norm)':<28} {r_val:>17.1%} {a_val:>17.1%} {(a_val - r_val) * 100:>+9.1f}%"
                    )

            for label, _ in PEPTIDEMINER_NUMERICAL_FIELDS:
                r_num = r_pm.numerical_stats.get(label)
                a_num = a_pm.numerical_stats.get(label)
                r_cell = (
                    f"{r_num.normalized_mae:.4f} ({r_num.raw_mae:.2f})"
                    if r_num and r_num.normalized_mae is not None and r_num.raw_mae is not None
                    else "-"
                )
                a_cell = (
                    f"{a_num.normalized_mae:.4f} ({a_num.raw_mae:.2f})"
                    if a_num and a_num.normalized_mae is not None and a_num.raw_mae is not None
                    else "-"
                )
                if (
                    r_num
                    and a_num
                    and r_num.normalized_mae is not None
                    and a_num.normalized_mae is not None
                ):
                    d_cell = f"{a_num.normalized_mae - r_num.normalized_mae:>+10.4f}"
                else:
                    d_cell = f"{'-':>10}"
                lines.append(
                    f"{f'{label} NormMAE (Raw)':<28} {r_cell:>18} {a_cell:>18} {d_cell:>10}"
                )

        return "\n".join(lines)


def _clone_peptide_entry(entry: PeptideEntry) -> PeptideEntry:
    """Create a detached in-memory clone of a PeptideEntry (preserving id)."""
    return PeptideEntry(**entry.model_dump())


def _resolve_effective_verdict(
    audit: GoldenDisagreementAudit,
    *,
    min_confidence: float,
    prefer_human_verdict: bool,
) -> Optional[DisagreementVerdict]:
    """Return the actionable verdict for an audit row, or None if below min_confidence."""
    if prefer_human_verdict and audit.human_verdict is not None:
        return (
            audit.human_verdict
            if isinstance(audit.human_verdict, DisagreementVerdict)
            else DisagreementVerdict(audit.human_verdict)
        )
    conf = audit.confidence if audit.confidence is not None else 0.0
    if conf < min_confidence:
        return None
    return (
        audit.verdict
        if isinstance(audit.verdict, DisagreementVerdict)
        else DisagreementVerdict(audit.verdict)
    )


def _format_audit_entry_summary(entry: PeptideEntry) -> str:
    return (
        f"seq={entry.sequence}, type={entry.type}, "
        f"N={entry.n_terminal}, C={entry.c_terminal}, "
        f"solution={entry.solution or entry.solvent}, "
        f"ratio={entry.volume_ratio}, "
        f"T={entry.temperature}, pH={entry.ph}, "
        f"conc={entry.peptide_concentration}"
    )


def _parse_audit_field_value(field_name: str, raw_value: Optional[str]) -> Any:
    if raw_value is None:
        return None
    if field_name in _NUMERIC_ENTRY_FIELDS:
        try:
            return float(raw_value)
        except (TypeError, ValueError):
            return raw_value
    return raw_value


def _normalize_audit_type(audit_type: Any) -> AuditType:
    return audit_type if isinstance(audit_type, AuditType) else AuditType(audit_type)


def apply_audit_adjustments_to_entries(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    audits: Sequence[GoldenDisagreementAudit],
    *,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: Literal["exclude_from_fp", "promote_to_ground_truth"] = "exclude_from_fp",
    min_similarity: float = 0.1,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
) -> tuple[
    list[PeptideEntry],
    list[PeptideEntry],
    list[PeptideEntry],
    list[PeptideEntry],
    AuditAdjustmentSummary,
]:
    """Apply verified audit verdicts to in-memory entry clones without mutating DB rows.

    Returns ``(adj_manual_for_golden, adj_llm_for_golden, adj_manual_for_pm, adj_llm_for_pm, summary)``.
    In ``exclude_from_fp`` mode, unmatched valid uncurated LLM rows are excluded from both
    ``adj_llm_for_golden`` and ``adj_llm_for_pm`` rather than promoted as self-matching ground truth.
    """
    if uncurated_llm_handling not in {"exclude_from_fp", "promote_to_ground_truth"}:
        raise ValueError(
            f"Unsupported uncurated_llm_handling '{uncurated_llm_handling}'. "
            "Expected 'exclude_from_fp' or 'promote_to_ground_truth'."
        )

    adj_manual_all = [_clone_peptide_entry(e) for e in manual_entries]
    adj_llm_all = [_clone_peptide_entry(e) for e in llm_entries]

    manual_by_id: dict[int, PeptideEntry] = {
        e.id: e for e in adj_manual_all if e.id is not None
    }
    llm_by_id: dict[int, PeptideEntry] = {
        e.id: e for e in adj_llm_all if e.id is not None
    }

    summary = AuditAdjustmentSummary(
        min_confidence=min_confidence,
        uncurated_llm_handling=uncurated_llm_handling,
    )

    def _find_manual_entry(audit: GoldenDisagreementAudit) -> Optional[PeptideEntry]:
        if audit.manual_entry_id is not None and audit.manual_entry_id in manual_by_id:
            return manual_by_id[audit.manual_entry_id]
        seq_upper = audit.sequence.upper()
        candidates = [
            e
            for e in adj_manual_all
            if e.pmid == audit.pmid and e.sequence.upper() == seq_upper
        ]
        if not candidates:
            return None
        if audit.field_name and audit.field_name != "entry" and audit.manual_value is not None:
            for c in candidates:
                val = getattr(c, audit.field_name, None)
                if val is not None and str(val) == str(audit.manual_value):
                    return c
        if audit.manual_value is not None:
            for c in candidates:
                if _format_audit_entry_summary(c) == audit.manual_value:
                    return c
        if len(candidates) == 1:
            return candidates[0]
        logger.warning(
            "Ambiguous audit manual entry lookup for pmid=%s seq=%s field=%s (%d candidates, manual_entry_id=%s); skipping.",
            audit.pmid,
            audit.sequence,
            audit.field_name,
            len(candidates),
            audit.manual_entry_id,
        )
        return None

    def _find_llm_entry(audit: GoldenDisagreementAudit) -> Optional[PeptideEntry]:
        if audit.llm_entry_id is not None and audit.llm_entry_id in llm_by_id:
            return llm_by_id[audit.llm_entry_id]
        seq_upper = audit.sequence.upper()
        candidates = [
            e
            for e in adj_llm_all
            if e.pmid == audit.pmid and e.sequence.upper() == seq_upper
        ]
        if not candidates:
            return None
        if audit.field_name and audit.field_name != "entry" and audit.llm_value is not None:
            for c in candidates:
                val = getattr(c, audit.field_name, None)
                if val is not None and str(val) == str(audit.llm_value):
                    return c
        if audit.llm_value is not None:
            for c in candidates:
                if _format_audit_entry_summary(c) == audit.llm_value:
                    return c
        if len(candidates) == 1:
            return candidates[0]
        logger.warning(
            "Ambiguous audit LLM entry lookup for pmid=%s seq=%s field=%s (%d candidates, llm_entry_id=%s); skipping.",
            audit.pmid,
            audit.sequence,
            audit.field_name,
            len(candidates),
            audit.llm_entry_id,
        )
        return None

    applied_field_keys: set[tuple[int, str]] = set()
    excluded_manual_obj_ids: set[int] = set()
    valid_uncurated_llm_obj_ids: set[int] = set()

    for audit in audits:
        verdict = _resolve_effective_verdict(
            audit,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
        )
        if verdict is None:
            continue

        a_type = _normalize_audit_type(audit.audit_type)

        if a_type == AuditType.FIELD_MISMATCH and verdict in {
            DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
            DisagreementVerdict.EQUIVALENT_NORMALIZATION,
        }:
            m_entry = _find_manual_entry(audit)
            if m_entry is None or not hasattr(m_entry, audit.field_name):
                continue
            dedup_key = (id(m_entry), audit.field_name)
            if dedup_key in applied_field_keys:
                continue
            l_entry = _find_llm_entry(audit)
            if (
                l_entry is not None
                and hasattr(l_entry, audit.field_name)
                and getattr(l_entry, audit.field_name) is not None
            ):
                new_val = getattr(l_entry, audit.field_name)
            elif audit.llm_value is not None:
                new_val = _parse_audit_field_value(audit.field_name, audit.llm_value)
            elif l_entry is not None and hasattr(l_entry, audit.field_name):
                new_val = getattr(l_entry, audit.field_name)
            else:
                continue
            setattr(m_entry, audit.field_name, new_val)
            applied_field_keys.add(dedup_key)
            if verdict == DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG:
                summary.field_fixes_applied += 1
            else:
                summary.equivalent_normalizations_applied += 1

        elif (
            a_type == AuditType.MANUAL_ONLY_ENTRY
            and verdict == DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED
        ):
            m_entry = _find_manual_entry(audit)
            if m_entry is not None and id(m_entry) not in excluded_manual_obj_ids:
                excluded_manual_obj_ids.add(id(m_entry))
                summary.erroneous_manual_excluded += 1

        elif (
            a_type == AuditType.LLM_ONLY_ENTRY
            and verdict == DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN
        ):
            l_entry = _find_llm_entry(audit)
            if l_entry is not None:
                valid_uncurated_llm_obj_ids.add(id(l_entry))

    adj_manual = [e for e in adj_manual_all if id(e) not in excluded_manual_obj_ids]

    # Match using the same preprocessing as compare_runs so newly-matched LLM entries are never dropped
    # and entries that only match after default assumptions stay paired.
    if synthetic_sampling:
        processed_llm = expand_entries_peptideminer_synthetic(
            adj_llm_all, config=synthetic_config
        )
    elif apply_assumptions:
        processed_llm = apply_default_assumptions(adj_llm_all)
    else:
        processed_llm = list(adj_llm_all)
    orig_id_by_processed = {
        id(processed_llm[i]): id(adj_llm_all[i]) for i in range(len(adj_llm_all))
    }

    covered_pmids = {e.pmid for e in adj_manual}
    m_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in adj_manual:
        if e.pmid in covered_pmids:
            m_by_ps[(e.pmid, e.sequence.upper())].append(e)
    l_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in processed_llm:
        if e.pmid in covered_pmids:
            l_by_ps[(e.pmid, e.sequence.upper())].append(e)

    unmatched_valid_uncurated_obj_ids: set[int] = set()
    for key in set(m_by_ps.keys()) | set(l_by_ps.keys()):
        _, _, ul = _match_entries_for_sequence(
            m_by_ps.get(key, []),
            l_by_ps.get(key, []),
            min_similarity=min_similarity,
        )
        for l_entry in ul:
            orig_id = orig_id_by_processed.get(id(l_entry))
            if orig_id is not None and orig_id in valid_uncurated_llm_obj_ids:
                unmatched_valid_uncurated_obj_ids.add(orig_id)

    # Also handle valid uncurated entries on PMIDs that became uncovered (e.g. all manual excluded)
    for l_entry in adj_llm_all:
        if l_entry.pmid not in covered_pmids and id(l_entry) in valid_uncurated_llm_obj_ids:
            unmatched_valid_uncurated_obj_ids.add(id(l_entry))

    def _promote_llm_to_manual(l_entry: PeptideEntry) -> PeptideEntry:
        promoted = _clone_peptide_entry(l_entry)
        promoted.id = None
        promoted.extraction_mode = ExtractionMode.MANUAL
        promoted.extraction_method = None
        promoted.run_identifier = (
            adj_manual_all[0].run_identifier if adj_manual_all else 0
        )
        return promoted

    if uncurated_llm_handling == "exclude_from_fp":
        adj_llm = [
            e for e in adj_llm_all if id(e) not in unmatched_valid_uncurated_obj_ids
        ]
        summary.valid_uncurated_llm_excluded_from_fp = len(
            unmatched_valid_uncurated_obj_ids
        )
        adj_manual_for_golden = adj_manual
        adj_manual_for_pm = adj_manual
        adj_llm_for_pm = adj_llm
    else:
        adj_llm = adj_llm_all
        promoted_entries = [
            _promote_llm_to_manual(e)
            for e in adj_llm_all
            if id(e) in unmatched_valid_uncurated_obj_ids
        ]
        summary.valid_uncurated_llm_promoted = len(promoted_entries)
        adj_manual_for_golden = adj_manual + promoted_entries
        adj_manual_for_pm = adj_manual_for_golden
        adj_llm_for_pm = adj_llm_all

    return adj_manual_for_golden, adj_llm, adj_manual_for_pm, adj_llm_for_pm, summary


def compute_audit_adjusted_benchmark(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    audits: Sequence[GoldenDisagreementAudit],
    *,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: Literal["exclude_from_fp", "promote_to_ground_truth"] = "exclude_from_fp",
    include_peptideminer_protocol: bool = True,
    min_similarity: float = 0.1,
    numerical_bounds: Optional[Mapping[str, tuple[float, float]]] = None,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    require_identity: bool = False,
) -> AuditAdjustedBenchmarkReport:
    """Compute raw vs audit-adjusted Golden & PeptideMiner benchmarks without mutating DB rows.

    Applies verified audit verdicts (respecting ``human_verdict`` override and
    ``min_confidence`` threshold) to in-memory clones of ``manual_entries`` and
    ``llm_entries``:
    - ``FIELD_MISMATCH`` with ``LLM_CORRECT_GOLDEN_WRONG`` or ``EQUIVALENT_NORMALIZATION``:
      updates the cloned manual entry's field to match the verified LLM ground-truth value
      before pairing and scoring.
    - ``MANUAL_ONLY_ENTRY`` with ``GOLDEN_WRONG_OR_UNSUPPORTED``: removes that erroneous
      golden row from the adjusted manual set.
    - ``LLM_ONLY_ENTRY`` with ``VALID_UNCURATED_IN_GOLDEN``: either excludes confirmed valid
      uncurated unmatched LLM predictions from the false-positive pool (``"exclude_from_fp"``)
      or promotes them into the adjusted manual ground truth (``"promote_to_ground_truth"``).
    """
    adj_manual_for_golden, adj_llm, adj_manual_for_pm, adj_llm_for_pm, summary = (
        apply_audit_adjustments_to_entries(
            manual_entries,
            llm_entries,
            audits,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            min_similarity=min_similarity,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )
    )

    raw_golden = compare_runs(
        manual_entries,
        llm_entries,
        min_similarity=min_similarity,
        apply_assumptions=apply_assumptions,
        synthetic_sampling=synthetic_sampling,
        synthetic_config=synthetic_config,
        require_identity=require_identity,
    )
    raw_peptideminer = (
        compare_runs_peptideminer(
            manual_entries,
            llm_entries,
            numerical_bounds=numerical_bounds,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )
        if include_peptideminer_protocol
        else None
    )

    adjusted_golden = compare_runs(
        adj_manual_for_golden,
        adj_llm,
        min_similarity=min_similarity,
        apply_assumptions=apply_assumptions,
        synthetic_sampling=synthetic_sampling,
        synthetic_config=synthetic_config,
        require_identity=require_identity,
    )

    adjusted_peptideminer: Optional[PeptideMinerBenchmarkReport] = None
    if include_peptideminer_protocol:
        adjusted_peptideminer = compare_runs_peptideminer(
            adj_manual_for_pm,
            adj_llm_for_pm,
            numerical_bounds=numerical_bounds,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )

    return AuditAdjustedBenchmarkReport(
        raw_golden=raw_golden,
        adjusted_golden=adjusted_golden,
        raw_peptideminer=raw_peptideminer,
        adjusted_peptideminer=adjusted_peptideminer,
        adjustment_summary=summary,
    )


def benchmark_run_with_audit(
    llm_run_identifier: int,
    *,
    audit_run_identifier: Optional[int] = None,
    manual_run_identifier: int = 0,
    pmids: Optional[Sequence[str]] = None,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: Literal["exclude_from_fp", "promote_to_ground_truth"] = "exclude_from_fp",
    include_peptideminer_protocol: bool = True,
    min_similarity: float = 0.1,
    numerical_bounds: Optional[Mapping[str, tuple[float, float]]] = None,
    apply_assumptions: bool = True,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    session: Optional[Session] = None,
) -> AuditAdjustedBenchmarkReport:
    """Load PeptideEntry & GoldenDisagreementAudit rows from DB and compute AuditAdjustedBenchmarkReport."""

    def _run(s: Session) -> AuditAdjustedBenchmarkReport:
        m_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == manual_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
        )
        l_stmt = select(PeptideEntry).where(
            PeptideEntry.run_identifier == llm_run_identifier,
            PeptideEntry.extraction_mode == ExtractionMode.LLM,
        )
        if pmids is not None:
            pmid_list = list(pmids)
            m_stmt = m_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]
            l_stmt = l_stmt.where(PeptideEntry.pmid.in_(pmid_list))  # type: ignore[union-attr]

        manual = s.exec(m_stmt).all()
        llm = s.exec(l_stmt).all()
        if pmids is None:
            manual = restrict_manual_to_llm_pmids(manual, llm)

        resolved_audit_id = audit_run_identifier
        if resolved_audit_id is None:
            latest_stmt = (
                select(GoldenDisagreementAudit.audit_run_identifier)
                .where(GoldenDisagreementAudit.llm_run_identifier == llm_run_identifier)
                .order_by(GoldenDisagreementAudit.audit_run_identifier.desc())  # type: ignore[attr-defined]
            )
            resolved_audit_id = s.exec(latest_stmt).first()

        audits: list[GoldenDisagreementAudit] = []
        if resolved_audit_id is not None:
            a_stmt = select(GoldenDisagreementAudit).where(
                GoldenDisagreementAudit.llm_run_identifier == llm_run_identifier,
                GoldenDisagreementAudit.audit_run_identifier == resolved_audit_id,
            )
            if pmids is not None:
                a_stmt = a_stmt.where(GoldenDisagreementAudit.pmid.in_(list(pmids)))  # type: ignore[union-attr]
            audits = list(s.exec(a_stmt).all())

        return compute_audit_adjusted_benchmark(
            manual,
            llm,
            audits,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            include_peptideminer_protocol=include_peptideminer_protocol,
            min_similarity=min_similarity,
            numerical_bounds=numerical_bounds,
            apply_assumptions=apply_assumptions,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
        )

    if session is not None:
        return _run(session)
    with get_session_context() as s:
        return _run(s)

