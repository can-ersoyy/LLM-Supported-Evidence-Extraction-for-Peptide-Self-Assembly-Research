"""Evidence-grounded disagreement auditor comparing LLM extractions against golden-dataset records.

Resolves LLM ``evidence_span`` tags back to verbatim source sentences or cropped table
images via ``parsers.py`` and invokes an independent Adjudicator LLM/VLM to distinguish:
- True LLM extraction errors (``golden_correct_llm_wrong`` / ``hallucinated_or_out_of_scope``)
- Suspected errors or omissions in the golden dataset (``llm_correct_golden_wrong`` / ``valid_uncurated_in_golden``)
- Surface-form synonyms needing normalizer aliases (``equivalent_normalization``)
- Ambiguous cases needing quick human review (``ambiguous_needs_human``)
"""

from __future__ import annotations

import base64
import csv
import json
import logging
import re
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import requests
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session, select

from peptide_extractor.db import (
    AuditType,
    DisagreementVerdict,
    ExtractionMode,
    GoldenDisagreementAudit,
    PaperMetadata,
    PeptideEntry,
    get_session_context,
    init_db,
)
from peptide_extractor.db.paper_content import (
    PaperContent,
    get_paper_contents,
    usable_contents,
)
from peptide_extractor.golden_benchmark import (
    _match_entries_for_sequence,
    _values_match_normalized,
)
from peptide_extractor.llm import LLMController
from peptide_extractor.parsers import (
    Node,
    ParagraphNode,
    RootNode,
    SectionNode,
    SentenceNode,
    TableNode,
    get_node_by_id,
    parse_document,
    to_llm_string,
)
from peptide_extractor.utils import retry_on_external_error

logger = logging.getLogger(__name__)

DEFAULT_AUDIT_FIELDS: tuple[str, ...] = (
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
)

TARGET_SCHEMA_CONVENTIONS = """
Target Database Schema Conventions (CRITICAL — read carefully before judging):
1. `sequence` contains ONLY uppercase 1-letter canonical amino acid codes (e.g. `FF`, `KLVFF`, `EF`). Non-canonical or stereochemical residue descriptors such as `ΔPhe` / `dehydrophenylalanine` / `D-Phe` map to `F`, `D-Ala` -> `A`, etc. N- and C-terminal modifications (`Fmoc`, `Boc`, `Nap` / `2-naphthaleneacetic acid`, `Octyl-NDI`, `Ferrocene`, `Amidation`, `Methyl ester`, `Hexadecylamide`, etc.) are intentionally separated into `n_terminal` and `c_terminal`. NEVER mark an entry as hallucinated just because `NapFFKK` is represented as `sequence="FFKK", n_terminal="2-naphthaleneacetic acid"` or `Glu-ΔPhe` as `sequence="EF"`.
2. `peptide_concentration` is strictly standardized to `mg/ml` (using molecular weight including N-/C-terminal caps, where `1 wt% = 10 mg/ml`). If the paper states `1 mg/mL` and the golden dataset recorded `30.68` (an mM value or wrong unit), `llm_correct_golden_wrong` is the right verdict.
3. `type="organogel"` is used for gels formed in organic solvents (toluene, chlorobenzene, hexane, chloroform, etc.) and `type="hydrogel"` is used for gels formed in water or aqueous buffers.
""".strip()

FIELD_ADJUDICATOR_SYSTEM_PROMPT = f"""
You are an impartial scientific curation adjudicator auditing a disagreement between:
- A manually curated golden-dataset record (from SAPDB / PeptideMiner)
- An LLM-extracted record

{TARGET_SCHEMA_CONVENTIONS}

You are given the paper metadata (title/abstract when available), field name, peptide sequence, both values, and the resolved source evidence (verbatim quote and/or table image) from the original paper.

Choose EXACTLY ONE verdict:
- `llm_correct_golden_wrong`: The paper evidence clearly supports the LLM value (under the target schema conventions above) and contradicts the golden-dataset value (e.g., typo, wrong unit such as mM instead of mg/ml, misclassified hydrogel vs organogel, or misread table cell in the curated DB).
- `golden_correct_llm_wrong`: The paper evidence clearly supports the golden-dataset value and the LLM extracted the wrong value.
- `equivalent_normalization`: Both values are scientifically equivalent ways of writing the same experimental condition (e.g., "EtOAc" vs "ethyl acetate", "H2O" vs "water", "RT" vs "25.0", "Nap" vs "2-naphthaleneacetic acid").
- `ambiguous_needs_human`: The provided evidence snippet does not contain enough information to conclusively determine which value is right.

Provide a confidence score in [0.0, 1.0] and a concise 1–2 sentence reason citing the exact evidence.
"""

UNMATCHED_ENTRY_ADJUDICATOR_SYSTEM_PROMPT = f"""
You are an impartial scientific curation adjudicator auditing an LLM-extracted peptide self-assembly entry that does NOT appear in the manually curated golden dataset (SAPDB / PeptideMiner).

{TARGET_SCHEMA_CONVENTIONS}

You are given the paper metadata (title/abstract when available), the LLM entry details, and the resolved source evidence (verbatim quote and/or table image) from the original paper.

Choose EXACTLY ONE verdict:
- `valid_uncurated_in_golden`: The paper genuinely reports an experimental test of this peptide under these conditions (accounting for canonical 1-letter sequence mapping and separate `n_terminal`/`c_terminal` caps), and the golden dataset simply omitted it.
- `hallucinated_or_out_of_scope`: The entry is hallucinated, misread, or refers only to cited prior literature rather than an experiment performed in this paper.
- `ambiguous_needs_human`: The provided evidence snippet does not conclusively confirm or refute the entry.

Provide a confidence score in [0.0, 1.0] and a concise 1–2 sentence reason citing the exact evidence.
"""

MANUAL_ONLY_ADJUDICATOR_SYSTEM_PROMPT = f"""
You are an impartial scientific curation adjudicator auditing a manually curated golden-dataset entry (from SAPDB / PeptideMiner) that had NO matching LLM-extracted entry.

{TARGET_SCHEMA_CONVENTIONS}

You are given the paper metadata (title/abstract), a document body/methods excerpt (when available), the unmatched golden-dataset entry, and a summary of the LLM entries (including close sequence variants and their resolved evidence) extracted from the same paper.

Your task is to determine whether the golden-dataset entry is a genuine experiment missed by the LLM, OR a golden-dataset curation error / sequence typo / unsubstantiated duplicate (e.g., golden sequence `VG` where the paper only tested `VE`, or `FA` where the paper only tested `FF`, or a cited/out-of-scope peptide).

Choose EXACTLY ONE verdict:
- `golden_wrong_or_unsupported`: Evidence from the paper/abstract/body and nearby LLM entries strongly indicates this golden-dataset row is a sequence typo, wrong condition/entry, or unsupported by the paper's actual experiments.
- `golden_correct_llm_missed`: The paper evidence confirms this peptide/condition was genuinely tested in the paper and the LLM failed to extract it.
- `ambiguous_needs_human`: The provided context does not contain enough information to conclusively determine whether the golden entry is erroneous or a true LLM miss.

Provide a confidence score in [0.0, 1.0] and a concise 1–2 sentence reason citing the exact evidence.
"""


class FieldAdjudicationVerdict(BaseModel):
    """Structured adjudicator output for a matched-pair field mismatch."""

    verdict: Literal[
        "llm_correct_golden_wrong",
        "golden_correct_llm_wrong",
        "equivalent_normalization",
        "ambiguous_needs_human",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class UnmatchedEntryAdjudicationVerdict(BaseModel):
    """Structured adjudicator output for an unmatched LLM-only entry."""

    verdict: Literal[
        "valid_uncurated_in_golden",
        "hallucinated_or_out_of_scope",
        "ambiguous_needs_human",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class ManualOnlyEntryAdjudicationVerdict(BaseModel):
    """Structured adjudicator output for an unmatched manual golden-only entry."""

    verdict: Literal[
        "golden_wrong_or_unsupported",
        "golden_correct_llm_missed",
        "ambiguous_needs_human",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


@dataclass
class DisagreementCandidate:
    """An unadjudicated disagreement between a golden record and an LLM record."""

    pmid: str
    paper_id: int | None
    sequence: str
    audit_type: AuditType
    field_name: str
    manual_entry: PeptideEntry | None
    llm_entry: PeptideEntry | None
    manual_value: str | None
    llm_value: str | None


@dataclass
class _PreparedAuditItem:
    """Resolved source evidence and metadata context prepared sequentially before adjudication."""

    cand: DisagreementCandidate
    pid: int | None
    tag: str | None
    quote: str
    img_bytes: bytes | None
    paper_context: str
    llm_summary_context: str | None
    resolution_note: str | None


_GLOBAL_CACHE_MAX_SIZE = 64
_GLOBAL_PARSED_TREE_CACHE: OrderedDict[tuple[int, str, str], Node] = OrderedDict()
_GLOBAL_LLM_TEXT_CACHE: OrderedDict[tuple[int, str, str], str] = OrderedDict()


_BRACKET_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_ROW_SUFFIX_RE = re.compile(r"^(.*)/row-(\d+)$")


def _parse_evidence_span(raw_span: str | None) -> dict[str, str]:
    if not raw_span:
        return {}
    try:
        parsed = json.loads(raw_span)
        if isinstance(parsed, dict):
            return {str(k): str(v).strip() for k, v in parsed.items() if v and str(v).strip()}
    except (ValueError, TypeError):
        pass
    return {}


def _extract_candidate_tags(raw_tag: str) -> list[str]:
    """Extract normalized node IDs from a raw evidence_span value.

    Handles single tags (`"[sec-1/p-2/s-3]"` or `"sec-1/p-2/s-3"`),
    comma/semicolon-separated tag lists (`"[sec-1/p-2/s-3], [sec-1/p-2/s-4]"`),
    and surrounding prose (`"Table 1 [sec-1/table-0]"`).
    """
    bracketed = [m.strip() for m in _BRACKET_TAG_RE.findall(raw_tag) if m.strip()]
    if bracketed:
        return bracketed
    parts = [p.strip().lstrip("[").rstrip("]").strip() for p in re.split(r"[,;]", raw_tag)]
    return [p for p in parts if p]


def _render_node_evidence(
    node: Node,
    *,
    highlight_row_idx: int | None = None,
) -> tuple[str, bytes | None]:
    """Render a resolved AST node into (text_quote, optional_image_bytes)."""
    image_bytes = getattr(node, "image_bytes", None)
    if isinstance(node, TableNode):
        parts: list[str] = []
        if node.caption:
            parts.append(f"Caption: {node.caption}")
        if node.columns:
            parts.append("Columns: " + " | ".join(str(c) for c in node.columns))
        if node.rows:
            if highlight_row_idx is not None and 0 <= highlight_row_idx < len(node.rows):
                start = max(0, highlight_row_idx - 2)
                end = min(len(node.rows), highlight_row_idx + 3)
                row_lines = []
                for idx in range(start, end):
                    marker = ">>> " if idx == highlight_row_idx else ""
                    row_lines.append(
                        f"{marker}[row-{idx}] " + " | ".join(str(c) for c in node.rows[idx])
                    )
                parts.append("\n".join(row_lines))
            else:
                row_preview = "\n".join(
                    f"[row-{idx}] " + " | ".join(str(c) for c in r)
                    for idx, r in enumerate(node.rows[:15])
                )
                parts.append(row_preview)
        if node.footnotes:
            fn_str = (
                node.footnotes
                if isinstance(node.footnotes, str)
                else " ".join(str(f) for f in node.footnotes)
            )
            if fn_str.strip():
                parts.append(f"Footnotes: {fn_str.strip()}")
        return "\n".join(parts).strip(), image_bytes

    quote_text = getattr(node, "content", None) or getattr(node, "caption", None) or ""
    if not quote_text.strip() and isinstance(node, ParagraphNode) and node.children:
        quote_text = " ".join(
            str(c.content).strip() for c in node.children if getattr(c, "content", None)
        )
    return quote_text.strip(), image_bytes


def _lookup_node_with_fallback(
    paper_tree: Node,
    raw_id: str,
) -> tuple[Node | None, int | None]:
    """Look up a node ID in ``paper_tree`` with `/row-N` and parent-path fallbacks."""
    clean_id = raw_id.strip().lstrip("[").rstrip("]").strip()
    if not clean_id:
        return None, None

    # 1. Handle TableNode row tags emitted by to_llm_string (`sec-X/table-Y/row-N`)
    row_match = _ROW_SUFFIX_RE.match(clean_id)
    if row_match:
        table_id = row_match.group(1)
        row_idx = int(row_match.group(2))
        table_node = get_node_by_id(paper_tree, table_id)
        if table_node is not None:
            return table_node, row_idx

    # 2. Exact match
    node = get_node_by_id(paper_tree, clean_id)
    if node is not None:
        return node, None

    # 3. Walk up parent path segments (e.g. `sec-1/p-2/s-9` -> `sec-1/p-2`)
    segments = clean_id.split("/")
    while len(segments) > 1:
        segments.pop()
        parent_id = "/".join(segments)
        parent = get_node_by_id(paper_tree, parent_id)
        if parent is not None:
            # Avoid falling back to a bare SectionNode heading with no body text
            if isinstance(parent, SectionNode):
                break
            return parent, None

    return None, None


def resolve_evidence_for_field(
    paper_tree: Node | None,
    evidence_span_json: str | None,
    field_name: str,
) -> tuple[str | None, str, bytes | None]:
    """Resolve an entry's evidence_span tag to (tag, text_quote, optional_image_bytes)."""
    span_map = _parse_evidence_span(evidence_span_json)
    ordered_raw_tags: list[str] = []
    for key in (field_name, "sequence", "type"):
        val = span_map.get(key)
        if val and val not in ordered_raw_tags:
            ordered_raw_tags.append(val)
    for val in span_map.values():
        if val and val not in ordered_raw_tags:
            ordered_raw_tags.append(val)

    primary_tag = ordered_raw_tags[0] if ordered_raw_tags else None
    if not ordered_raw_tags or paper_tree is None:
        return primary_tag, "", None

    for raw_tag in ordered_raw_tags:
        for candidate_id in _extract_candidate_tags(raw_tag):
            node, row_idx = _lookup_node_with_fallback(paper_tree, candidate_id)
            if node is None:
                continue
            quote_text, image_bytes = _render_node_evidence(
                node, highlight_row_idx=row_idx
            )
            if quote_text or image_bytes:
                resolved_tag = f"[{candidate_id}]"
                return resolved_tag, quote_text, image_bytes

    return primary_tag, "", None


def _format_entry_summary(entry: PeptideEntry) -> str:
    return (
        f"seq={entry.sequence}, type={entry.type}, "
        f"N={entry.n_terminal}, C={entry.c_terminal}, "
        f"solution={entry.solution or entry.solvent}, "
        f"ratio={entry.volume_ratio}, "
        f"T={entry.temperature}, pH={entry.ph}, "
        f"conc={entry.peptide_concentration}"
    )


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _format_paper_metadata_context(pm: PaperMetadata | None) -> str:
    if pm is None:
        return ""
    parts: list[str] = []
    if pm.title and pm.title.strip():
        parts.append(f"Title: {pm.title.strip()}")
    if pm.abstract and pm.abstract.strip():
        parts.append(f"Abstract: {pm.abstract.strip()}")
    return "\n".join(parts)


_AA_1TO3: dict[str, str] = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "Q": "Gln",
    "E": "Glu",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val",
}


def _fallback_text_search_quote(
    full_text: str,
    sequence: str,
    field_name: str,
    manual_val: str | None,
    llm_val: str | None,
    max_chars: int = 3000,
) -> str:
    """Search ``full_text`` for windows mentioning ``sequence`` (or 3-letter / field values)."""
    if not full_text or not full_text.strip() or max_chars <= 0:
        return ""

    lines = full_text.splitlines()
    seq_clean = re.sub(r"[^A-Za-z]", "", (sequence or "").strip()).upper()

    seq_boundary_re = (
        re.compile(rf"(?<![A-Za-z]){re.escape(seq_clean)}(?![A-Za-z])", re.IGNORECASE)
        if seq_clean
        else None
    )
    seq_upper_in_word_re = (
        re.compile(rf"(?<![a-z]){re.escape(seq_clean)}") if seq_clean else None
    )
    three_letter_re = None
    if len(seq_clean) >= 2 and all(ch in _AA_1TO3 for ch in seq_clean):
        three_pattern = r"[-–\s]?".join(_AA_1TO3[ch] for ch in seq_clean)
        three_letter_re = re.compile(three_pattern, re.IGNORECASE)

    val_terms: list[str] = []
    for raw_val in (manual_val, llm_val):
        if not raw_val:
            continue
        if field_name == "entry":
            for part in str(raw_val).split(","):
                if "=" in part:
                    _, v = part.split("=", 1)
                    v_clean = v.strip().lower()
                    if len(v_clean) >= 3 and v_clean not in {"none", "free", "null"}:
                        val_terms.append(v_clean)
        else:
            v_clean = str(raw_val).strip().lower()
            if len(v_clean) >= 2 and v_clean not in {"none", "free", "null"}:
                val_terms.append(v_clean)
    val_terms = list(dict.fromkeys(val_terms))

    scored: list[tuple[int, int]] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        score = 0
        if three_letter_re and three_letter_re.search(line):
            score += 12
        if seq_boundary_re and seq_boundary_re.search(line):
            score += 10
        elif seq_upper_in_word_re and seq_upper_in_word_re.search(line):
            score += 8
        elif len(seq_clean) >= 4 and seq_clean.lower() in line.lower():
            score += 6

        line_lower = line.lower()
        for term in val_terms:
            if term in line_lower:
                score += 2

        if score > 0:
            scored.append((score, idx))

    if not scored:
        cleaned = re.sub(r"\n{3,}", "\n\n", full_text).strip()
        return cleaned[:max_chars].rstrip()

    # Prioritize highest-scoring hits (and earlier lines on ties), building +/-2 line windows
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen_ranges: list[tuple[int, int]] = []
    total_est = 0
    for _, idx in scored:
        start = max(0, idx - 2)
        end = min(len(lines), idx + 3)
        window_text = "\n".join(lines[start:end]).strip()
        if not window_text:
            continue
        # Estimate incremental budget
        est_add = len(window_text) + (5 if chosen_ranges else 0)
        if chosen_ranges and total_est + est_add > max_chars:
            continue
        chosen_ranges.append((start, end))
        total_est += est_add
        if total_est >= max_chars:
            break

    # Merge overlapping or adjacent windows in document order
    chosen_ranges.sort()
    merged: list[tuple[int, int]] = []
    for start, end in chosen_ranges:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    snippets = ["\n".join(lines[s:e]).strip() for s, e in merged]
    combined = "\n...\n".join(s for s in snippets if s)
    if len(combined) > max_chars:
        return combined[:max_chars].rstrip()
    return combined


def _parse_pdf_with_pymupdf_fallback(raw: bytes | str | Path) -> RootNode | None:
    """Extract plain per-page text into a lightweight RootNode when GROBID is unavailable."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None

    doc = None
    try:
        if isinstance(raw, bytes):
            doc = fitz.open(stream=raw, filetype="pdf")
        else:
            doc = fitz.open(str(raw))

        root = RootNode("root", "")
        for page_idx, page in enumerate(doc, start=1):
            page_text = (page.get_text("text") or "").strip()
            if not page_text:
                continue
            sec_id = f"pdf-page-{page_idx}"
            sec = SectionNode(sec_id, f"Page {page_idx}", "root")
            chunks = [
                re.sub(r"[ \t]+", " ", chunk).strip()
                for chunk in re.split(r"\n\s*\n", page_text)
                if chunk.strip()
            ]
            if not chunks:
                chunks = [page_text]
            for p_idx, chunk in enumerate(chunks):
                p_id = f"{sec_id}/p-{p_idx}"
                p_node = ParagraphNode(p_id, chunk, sec_id)
                p_node.children.append(SentenceNode(f"{p_id}/s-0", chunk, p_id))
                sec.children.append(p_node)
            root.children.append(sec)
        return root if root.children else None
    except Exception:
        return None
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _extract_document_body_excerpt(tree: Node | None, max_chars: int = 2500) -> str:
    if tree is None:
        return ""
    text = to_llm_string(tree) if isinstance(tree, RootNode) else to_llm_string(tree)  # type: ignore[arg-type]
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "\n...[truncated]"


def _build_llm_entries_summary_for_pmid(
    pmid_llm_entries: Sequence[PeptideEntry],
    target_sequence: str,
    trees: Sequence[Node],
    *,
    max_entries: int = 8,
) -> str:
    if not pmid_llm_entries:
        return "(No LLM entries were extracted for this PMID.)"

    target_upper = target_sequence.upper()
    ranked = sorted(
        pmid_llm_entries,
        key=lambda e: (
            _levenshtein_distance(target_upper, e.sequence.upper()),
            abs(len(target_upper) - len(e.sequence)),
            e.sequence.upper(),
        ),
    )

    lines: list[str] = []
    for idx, l_entry in enumerate(ranked[:max_entries], start=1):
        line = f"{idx}. {_format_entry_summary(l_entry)}"
        snippet = ""
        tag = None
        for tree in trees:
            cand_tag, cand_quote, _ = resolve_evidence_for_field(
                tree, l_entry.evidence_span, "sequence"
            )
            if cand_quote:
                tag = cand_tag
                snippet = cand_quote.replace("\n", " ").strip()
                break
        if snippet:
            if len(snippet) > 260:
                snippet = snippet[:260].rstrip() + "..."
            line += f" | Evidence {tag or ''}: {snippet}"
        lines.append(line)

    if len(ranked) > max_entries:
        lines.append(f"... ({len(ranked) - max_entries} additional LLM entries omitted)")
    return "\n".join(lines)


def collect_disagreements(
    manual_entries: Sequence[PeptideEntry],
    llm_entries: Sequence[PeptideEntry],
    *,
    fields: Sequence[str] = DEFAULT_AUDIT_FIELDS,
    include_unmatched_llm: bool = True,
    include_unmatched_manual: bool = False,
    max_field_mismatches_per_pmid: int | None = 25,
    max_unmatched_per_pmid: int | None = 10,
    max_unmatched_manual_per_pmid: int | None = 15,
    min_similarity: float = 0.1,
) -> list[DisagreementCandidate]:
    """Collect field-level mismatches on matched pairs plus optional unmatched LLM/manual entries."""
    m_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in manual_entries:
        m_by_ps[(e.pmid, e.sequence.upper())].append(e)

    l_by_ps: dict[tuple[str, str], list[PeptideEntry]] = defaultdict(list)
    for e in llm_entries:
        l_by_ps[(e.pmid, e.sequence.upper())].append(e)

    field_counts: dict[str, int] = defaultdict(int)
    unmatched_counts: dict[str, int] = defaultdict(int)
    unmatched_manual_counts: dict[str, int] = defaultdict(int)
    candidates: list[DisagreementCandidate] = []

    for key in sorted(set(m_by_ps.keys()) | set(l_by_ps.keys())):
        pmid, seq = key
        pairs, unmatched_m, unmatched_l = _match_entries_for_sequence(
            m_by_ps.get(key, []),
            l_by_ps.get(key, []),
            min_similarity=min_similarity,
        )

        for m_entry, l_entry in pairs:
            for fname in fields:
                if (
                    max_field_mismatches_per_pmid is not None
                    and field_counts[pmid] >= max_field_mismatches_per_pmid
                ):
                    break
                mv = getattr(m_entry, fname, None)
                lv = getattr(l_entry, fname, None)
                m_ok = mv is not None and str(mv).strip() != ""
                l_ok = lv is not None and str(lv).strip() != ""
                if not (m_ok and l_ok):
                    continue
                _, norm_match = _values_match_normalized(fname, m_entry, l_entry)
                if not norm_match:
                    candidates.append(
                        DisagreementCandidate(
                            pmid=pmid,
                            paper_id=l_entry.paper_id or m_entry.paper_id,
                            sequence=seq,
                            audit_type=AuditType.FIELD_MISMATCH,
                            field_name=fname,
                            manual_entry=m_entry,
                            llm_entry=l_entry,
                            manual_value=str(mv),
                            llm_value=str(lv),
                        )
                    )
                    field_counts[pmid] += 1

        if include_unmatched_llm:
            for l_entry in unmatched_l:
                if (
                    max_unmatched_per_pmid is not None
                    and unmatched_counts[pmid] >= max_unmatched_per_pmid
                ):
                    break
                candidates.append(
                    DisagreementCandidate(
                        pmid=pmid,
                        paper_id=l_entry.paper_id,
                        sequence=seq,
                        audit_type=AuditType.LLM_ONLY_ENTRY,
                        field_name="entry",
                        manual_entry=None,
                        llm_entry=l_entry,
                        manual_value=None,
                        llm_value=_format_entry_summary(l_entry),
                    )
                )
                unmatched_counts[pmid] += 1

        if include_unmatched_manual:
            for m_entry in unmatched_m:
                if (
                    max_unmatched_manual_per_pmid is not None
                    and unmatched_manual_counts[pmid] >= max_unmatched_manual_per_pmid
                ):
                    break
                candidates.append(
                    DisagreementCandidate(
                        pmid=pmid,
                        paper_id=m_entry.paper_id,
                        sequence=seq,
                        audit_type=AuditType.MANUAL_ONLY_ENTRY,
                        field_name="entry",
                        manual_entry=m_entry,
                        llm_entry=None,
                        manual_value=_format_entry_summary(m_entry),
                        llm_value=None,
                    )
                )
                unmatched_manual_counts[pmid] += 1

    return candidates


def _build_adjudicator_payload(prompt_text: str, image_bytes: bytes | None) -> str | list[dict[str, Any]]:
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        return [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    return prompt_text


def adjudicate_candidate(
    candidate: DisagreementCandidate,
    *,
    evidence_tag: str | None,
    source_quote: str,
    image_bytes: bytes | None,
    field_adjudicator: LLMController,
    unmatched_adjudicator: LLMController,
    manual_only_adjudicator: LLMController | None = None,
    paper_context: str | None = None,
    llm_summary_context: str | None = None,
    resolution_note: str | None = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
) -> tuple[DisagreementVerdict, float | None, str]:
    """Run the independent Adjudicator LLM/VLM on a single disagreement candidate."""
    if candidate.audit_type == AuditType.MANUAL_ONLY_ENTRY:
        if manual_only_adjudicator is None:
            raise ValueError(
                "manual_only_adjudicator must be provided when adjudicating MANUAL_ONLY_ENTRY candidates."
            )
        if not source_quote and not image_bytes and not paper_context and not llm_summary_context:
            return (
                DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN,
                0.0,
                resolution_note
                or "No paper metadata, document text, or LLM summary context available for manual-only entry.",
            )
        sections = [f"PMID: {candidate.pmid}"]
        if paper_context:
            sections.append(f"Paper Metadata Context (Title & Abstract):\n{paper_context}")
        sections.append(f"Unmatched Golden Dataset (Manual) Entry: {candidate.manual_value}")
        if llm_summary_context:
            sections.append(f"LLM Entries Extracted on Same PMID:\n{llm_summary_context}")
        if source_quote:
            sections.append(f"Document Body/Methods Excerpt:\n{source_quote}")
        elif image_bytes:
            sections.append("Document Excerpt: (see attached image)")
        prompt_text = "\n\n".join(sections)
        payload = _build_adjudicator_payload(prompt_text, image_bytes)
        res_m: ManualOnlyEntryAdjudicationVerdict = retry_on_external_error(
            manual_only_adjudicator.extract_peptides,
            payload,
            stream=False,
            max_retries=max_retries,
            retry_delay=retry_delay,
            context=f"audit manual_only {candidate.pmid}/{candidate.sequence}",
        )
        return DisagreementVerdict(res_m.verdict), res_m.confidence, res_m.reason

    if not source_quote and not image_bytes:
        return (
            DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN,
            0.0,
            resolution_note
            or f"Could not resolve evidence tag '{evidence_tag}' in source document.",
        )

    meta_prefix = (
        f"Paper Metadata Context (Title & Abstract):\n{paper_context}\n\n"
        if paper_context
        else ""
    )

    if candidate.audit_type == AuditType.FIELD_MISMATCH:
        prompt_text = (
            f"{meta_prefix}"
            f"PMID: {candidate.pmid}\n"
            f"Peptide Sequence: {candidate.sequence}\n"
            f"Field: {candidate.field_name}\n"
            f"Golden Dataset (Manual) Value: {candidate.manual_value}\n"
            f"LLM Extracted Value: {candidate.llm_value}\n"
            f"Cited Evidence Tag: {evidence_tag or 'None'}\n"
            f"Resolved Source Evidence:\n{source_quote or '(see attached table/figure image)'}"
        )
        payload = _build_adjudicator_payload(prompt_text, image_bytes)
        res: FieldAdjudicationVerdict = retry_on_external_error(
            field_adjudicator.extract_peptides,
            payload,
            stream=False,
            max_retries=max_retries,
            retry_delay=retry_delay,
            context=f"audit field {candidate.pmid}/{candidate.sequence}.{candidate.field_name}",
        )
        return DisagreementVerdict(res.verdict), res.confidence, res.reason

    prompt_text = (
        f"{meta_prefix}"
        f"PMID: {candidate.pmid}\n"
        f"Unmatched LLM Entry: {candidate.llm_value}\n"
        f"Cited Evidence Tag: {evidence_tag or 'None'}\n"
        f"Resolved Source Evidence:\n{source_quote or '(see attached table/figure image)'}"
    )
    payload = _build_adjudicator_payload(prompt_text, image_bytes)
    res_u: UnmatchedEntryAdjudicationVerdict = retry_on_external_error(
        unmatched_adjudicator.extract_peptides,
        payload,
        stream=False,
        max_retries=max_retries,
        retry_delay=retry_delay,
        context=f"audit unmatched {candidate.pmid}/{candidate.sequence}",
    )
    return DisagreementVerdict(res_u.verdict), res_u.confidence, res_u.reason


def format_audit_report(audits: Sequence[GoldenDisagreementAudit]) -> str:
    """Format audited disagreements into a concise, human-reviewable Markdown report."""
    counts = Counter(a.verdict.value if hasattr(a.verdict, "value") else str(a.verdict) for a in audits)
    lines = [
        f"# Golden Dataset Disagreement Audit ({len(audits)} items)",
        "",
        "## Verdict Summary",
        "",
        "| Verdict | Count |",
        "| :--- | ---: |",
    ]
    for verdict in DisagreementVerdict:
        lines.append(f"| `{verdict.value}` | {counts.get(verdict.value, 0)} |")

    grouped: dict[str, list[GoldenDisagreementAudit]] = defaultdict(list)
    for a in audits:
        v_key = a.verdict.value if hasattr(a.verdict, "value") else str(a.verdict)
        grouped[v_key].append(a)

    for verdict in DisagreementVerdict:
        rows = grouped.get(verdict.value, [])
        if not rows:
            continue
        lines.extend(
            [
                "",
                f"## `{verdict.value}` ({len(rows)})",
                "",
                "| PMID | Seq | Field | Manual | LLM | Tag | Conf | Reason |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
            ]
        )
        for r in rows:
            conf_str = f"{r.confidence:.2f}" if r.confidence is not None else "-"
            reason_clean = (r.reason or "").replace("\n", " ").replace("|", "/")
            man_clean = (r.manual_value or "-").replace("\n", " ").replace("|", "/")
            llm_clean = (r.llm_value or "-").replace("\n", " ").replace("|", "/")
            lines.append(
                f"| {r.pmid} | `{r.sequence}` | `{r.field_name}` | {man_clean} | {llm_clean} | "
                f"`{r.evidence_tag or '-'}` | {conf_str} | {reason_clean} |"
            )

    return "\n".join(lines)


def export_audit_csv(audits: Sequence[GoldenDisagreementAudit], output_path: str | Path) -> Path:
    """Export audited disagreements to a CSV file for spreadsheet review."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "pmid",
        "paper_id",
        "manual_entry_id",
        "llm_entry_id",
        "sequence",
        "audit_type",
        "field_name",
        "manual_value",
        "llm_value",
        "evidence_tag",
        "source_quote",
        "verdict",
        "confidence",
        "reason",
        "adjudicator_provider",
        "adjudicator_model",
        "human_verdict",
        "human_notes",
        "llm_run_identifier",
        "audit_run_identifier",
    ]
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for a in audits:
            writer.writerow(
                {
                    "id": a.id,
                    "pmid": a.pmid,
                    "paper_id": a.paper_id,
                    "manual_entry_id": a.manual_entry_id,
                    "llm_entry_id": a.llm_entry_id,
                    "sequence": a.sequence,
                    "audit_type": a.audit_type.value if hasattr(a.audit_type, "value") else a.audit_type,
                    "field_name": a.field_name,
                    "manual_value": a.manual_value,
                    "llm_value": a.llm_value,
                    "evidence_tag": a.evidence_tag,
                    "source_quote": a.source_quote,
                    "verdict": a.verdict.value if hasattr(a.verdict, "value") else a.verdict,
                    "confidence": a.confidence,
                    "reason": a.reason,
                    "adjudicator_provider": a.adjudicator_provider,
                    "adjudicator_model": a.adjudicator_model,
                    "human_verdict": (
                        a.human_verdict.value
                        if a.human_verdict is not None and hasattr(a.human_verdict, "value")
                        else a.human_verdict
                    ),
                    "human_notes": a.human_notes,
                    "llm_run_identifier": a.llm_run_identifier,
                    "audit_run_identifier": a.audit_run_identifier,
                }
            )
    return target


_PDF_PREFERRED_METHODS = {"direct_pdf", "factored", "multimodal_blocks", "agentic"}


def _order_paper_contents(
    contents: Sequence[PaperContent],
    extraction_method: Any,
) -> list[PaperContent]:
    """Order available PaperContent rows by likely match for the run's extraction_method."""
    method_val = (
        extraction_method.value
        if hasattr(extraction_method, "value")
        else str(extraction_method or "").lower()
    )
    if method_val in _PDF_PREFERRED_METHODS:
        return sorted(contents, key=lambda pc: 0 if (pc.format or "").lower() == "pdf" else 1)
    return list(contents)


_OLLAMA_PROVIDERS = ("ollama", "langchain_ollama")


class AuditJudge(BaseModel):
    """The adjudicator: model, server and, for Ollama, sampling / loop-guard settings.

    Same knobs as the agentic pipeline's Ollama roles (``AgenticExtractionConfig.ollama_*``).
    Load one from YAML with :func:`load_judge` (``experiment audit --judge <file>``).
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = "google_genai"
    model_name: str = "gemini-3.5-flash-lite"
    base_url: str | None = None
    max_concurrency: int = Field(default=8, description="Parallel adjudication calls.")
    temperature: float | None = Field(
        default=None,
        description="None = 0.0. Small Ollama models need their vendor default (gemma: 1.0), "
        "greedy decoding makes them loop.",
    )
    # Ollama only
    top_k: int | None = None
    top_p: float | None = None
    think: bool | None = Field(default=None, description="False turns hidden reasoning off (faster).")
    num_ctx: int | None = None
    num_predict: int | None = None
    loop_guard: bool = Field(
        default=True,
        description="Stream Ollama calls, abort repetition loops, retry once with a new seed.",
    )
    fallback_provider: str | None = Field(
        default=None, description="Takes over a call the loop guard gave up on (not an Ollama model)."
    )
    fallback_model_name: str | None = None

    @property
    def is_ollama(self) -> bool:
        return self.provider.lower().strip() in _OLLAMA_PROVIDERS

    def model_kwargs(self) -> dict[str, Any]:
        """Extra ChatOllama options (empty for other providers)."""
        if not self.is_ollama:
            return {}
        kwargs: dict[str, Any] = {
            k: v
            for k, v in (("top_k", self.top_k), ("top_p", self.top_p), ("num_ctx", self.num_ctx),
                         ("num_predict", self.num_predict))
            if v is not None
        }
        if self.think is not None:
            kwargs["reasoning"] = self.think
        return kwargs

    def controller(self, *, structured_output: type[BaseModel], system_prompt: str) -> LLMController:
        loop_guard = self.is_ollama and self.loop_guard
        fallback = None
        if (
            loop_guard
            and self.fallback_provider
            and self.fallback_provider.lower().strip() not in _OLLAMA_PROVIDERS
        ):
            fallback = LLMController(
                stage=f"{structured_output.__name__}_fallback",
                provider=self.fallback_provider,
                model_name=self.fallback_model_name or "",
                structured_output=structured_output,
                system_prompt=system_prompt,
            )
        return LLMController(
            provider=self.provider,
            model_name=self.model_name,
            base_url=self.base_url,
            temperature=self.temperature if self.temperature is not None else 0.0,
            structured_output=structured_output,
            system_prompt=system_prompt,
            loop_guard=loop_guard,
            fallback=fallback,
            **self.model_kwargs(),
        )


def load_judge(path: str | Path) -> AuditJudge:
    """Read an :class:`AuditJudge` from a YAML file (unknown keys are an error)."""
    return AuditJudge.model_validate(yaml.safe_load(Path(path).read_text()) or {})


def audit_run_against_golden(
    llm_run_identifier: int,
    *,
    manual_run_identifier: int = 0,
    pmids: Sequence[str] | None = None,
    content_format: str | None = None,
    grobid_url: str | None = None,
    pdf_backend: str = "grobid",
    provider: str = "google_genai",
    model_name: str = "gemini-3.5-flash-lite",
    base_url: str | None = None,
    fields: Sequence[str] = DEFAULT_AUDIT_FIELDS,
    include_unmatched_llm: bool = True,
    include_unmatched_manual: bool = False,
    max_field_mismatches_per_pmid: int | None = 25,
    max_unmatched_per_pmid: int | None = 10,
    max_unmatched_manual_per_pmid: int | None = 15,
    min_similarity: float = 0.1,
    save: bool = True,
    audit_run_identifier: int | None = None,
    export_markdown_path: str | Path | None = None,
    export_csv_path: str | Path | None = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    max_concurrency: int = 8,
    judge: AuditJudge | None = None,
    session: Session | None = None,
) -> tuple[list[GoldenDisagreementAudit], str]:
    """Audit disagreements between an LLM run and golden manual entries against source papers.

    Resolves each entry's ``evidence_span`` tag via ``parsers.parse_document`` +
    ``get_node_by_id``, enriches prompts with ``PaperMetadata`` (title & abstract) and
    context for unmatched manual entries, runs an independent Adjudicator LLM/VLM,
    optionally persists ``GoldenDisagreementAudit`` rows to the database, and optionally
    exports Markdown/CSV reports.

    Args:
        content_format: Optional ``"pdf"`` or ``"xml"`` to force a specific ``PaperContent`` format.
            When ``None`` (default), automatically tries all available formats for each paper
            (preferring ``"pdf"`` for multimodal/factored/agentic runs and falling back to ``"xml"``).
        grobid_url: Optional GROBID server URL passed to ``parse_document`` when parsing PDFs.
        pdf_backend: PDF parsing backend passed to ``parse_document`` (default ``"grobid"``).
        include_unmatched_manual: Whether to also audit unmatched golden-dataset entries
            (``AuditType.MANUAL_ONLY_ENTRY``) to detect golden sequence typos or omissions.
        judge: Full adjudicator settings (e.g. a local Ollama model with sampling and loop guard).
            When given, it replaces ``provider`` / ``model_name`` / ``base_url`` / ``max_concurrency``.
    """
    resolved_audit_run_id = audit_run_identifier
    normalized_format = content_format.strip().lower() if content_format else None

    if judge is None:
        judge = AuditJudge(
            provider=provider, model_name=model_name, base_url=base_url, max_concurrency=max_concurrency
        )
    provider, model_name, max_concurrency = judge.provider, judge.model_name, judge.max_concurrency

    field_adjudicator = judge.controller(
        structured_output=FieldAdjudicationVerdict,
        system_prompt=FIELD_ADJUDICATOR_SYSTEM_PROMPT,
    )
    unmatched_adjudicator = judge.controller(
        structured_output=UnmatchedEntryAdjudicationVerdict,
        system_prompt=UNMATCHED_ENTRY_ADJUDICATOR_SYSTEM_PROMPT,
    )
    manual_only_adjudicator: LLMController | None = None
    if include_unmatched_manual:
        manual_only_adjudicator = judge.controller(
            structured_output=ManualOnlyEntryAdjudicationVerdict,
            system_prompt=MANUAL_ONLY_ADJUDICATOR_SYSTEM_PROMPT,
        )

    def _run(s: Session) -> tuple[list[GoldenDisagreementAudit], str]:
        nonlocal resolved_audit_run_id
        if resolved_audit_run_id is None:
            # Unix time, but always a new id: two audits in the same second must not share one.
            last = s.exec(
                select(GoldenDisagreementAudit.audit_run_identifier)
                .order_by(GoldenDisagreementAudit.audit_run_identifier.desc())  # type: ignore[attr-defined]
            ).first()
            resolved_audit_run_id = max(int(time.time()), (last or 0) + 1)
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

        manual_entries = s.exec(m_stmt).all()
        llm_entries = s.exec(l_stmt).all()

        candidates = collect_disagreements(
            manual_entries,
            llm_entries,
            fields=fields,
            include_unmatched_llm=include_unmatched_llm,
            include_unmatched_manual=include_unmatched_manual,
            max_field_mismatches_per_pmid=max_field_mismatches_per_pmid,
            max_unmatched_per_pmid=max_unmatched_per_pmid,
            max_unmatched_manual_per_pmid=max_unmatched_manual_per_pmid,
            min_similarity=min_similarity,
        )

        llm_entries_by_pmid: dict[str, list[PeptideEntry]] = defaultdict(list)
        run_extraction_method: Any = None
        for le in llm_entries:
            llm_entries_by_pmid[le.pmid].append(le)
            if run_extraction_method is None and le.extraction_method is not None:
                run_extraction_method = le.extraction_method

        # Caches to avoid redundant DB lookups, blob downloads, or GROBID calls
        pmid_to_meta: dict[str, PaperMetadata | None] = {}
        contents_by_paper: dict[int, list[PaperContent]] = {}
        # Maps PaperContent.id (or object id fallback) -> (parsed_tree, error_msg)
        parsed_cache: dict[int, tuple[Node | None, str | None]] = {}
        llm_text_cache: dict[int, str] = {}
        audits: list[GoldenDisagreementAudit] = []

        bind = s.get_bind()
        if bind is None:
            db_key = f"session:{id(s)}"
        else:
            url_str = str(bind.url)
            db_key = f"mem:{id(bind)}" if ":memory:" in url_str else url_str

        def _global_cache_key(pc: PaperContent) -> tuple[int, str, str] | None:
            if pc.id is None:
                return None
            fmt = (pc.format or "auto").lower()
            return (
                pc.id,
                fmt,
                f"{db_key}|{pdf_backend}|{grobid_url or ''}|{id(parse_document)}",
            )

        def _get_or_parse_tree(pc: PaperContent) -> tuple[Node | None, str | None]:
            cache_key = pc.id if pc.id is not None else id(pc)
            if cache_key in parsed_cache:
                return parsed_cache[cache_key]

            g_key = _global_cache_key(pc)
            if g_key is not None and g_key in _GLOBAL_PARSED_TREE_CACHE:
                _GLOBAL_PARSED_TREE_CACHE.move_to_end(g_key)
                parsed_cache[cache_key] = (_GLOBAL_PARSED_TREE_CACHE[g_key], None)
                return parsed_cache[cache_key]

            try:
                raw = pc.get_content()
                fmt = (pc.format or "auto").lower()
                try:
                    tree = parse_document(
                        raw,
                        format=fmt,
                        grobid_url=grobid_url,
                        backend=pdf_backend,
                        crop_pdf_tables=(fmt == "pdf"),
                        crop_pdf_images=(fmt == "pdf"),
                    )
                    parsed_cache[cache_key] = (tree, None)
                    if g_key is not None:
                        _GLOBAL_PARSED_TREE_CACHE[g_key] = tree
                        _GLOBAL_PARSED_TREE_CACHE.move_to_end(g_key)
                        while len(_GLOBAL_PARSED_TREE_CACHE) > _GLOBAL_CACHE_MAX_SIZE:
                            _GLOBAL_PARSED_TREE_CACHE.popitem(last=False)
                except (
                    ConnectionError,
                    ValueError,
                    RuntimeError,
                    OSError,
                    requests.RequestException,
                ) as parse_exc:
                    if fmt == "pdf":
                        fallback_tree = _parse_pdf_with_pymupdf_fallback(raw)
                        if fallback_tree is not None:
                            logger.warning(
                                f"PDF parse_document failed for PaperContent {pc.id} "
                                f"(paper {pc.paper_id}): {parse_exc}. Using PyMuPDF text fallback."
                            )
                            # Cache only per-run (not globally) so starting GROBID later works immediately
                            parsed_cache[cache_key] = (fallback_tree, None)
                            return parsed_cache[cache_key]
                    raise parse_exc
            except (
                ConnectionError,
                ValueError,
                RuntimeError,
                OSError,
                requests.RequestException,
            ) as e:
                err_msg = f"{pc.format or 'unknown'}: {e}"
                logger.warning(
                    f"Could not parse PaperContent {pc.id} for paper {pc.paper_id}: {e}"
                )
                parsed_cache[cache_key] = (None, err_msg)
            return parsed_cache[cache_key]

        def _get_or_build_llm_text(pc: PaperContent, tree: Node) -> str:
            cache_key = pc.id if pc.id is not None else id(pc)
            if cache_key in llm_text_cache:
                return llm_text_cache[cache_key]
            g_key = _global_cache_key(pc)
            if g_key is not None and g_key in _GLOBAL_PARSED_TREE_CACHE:
                if g_key in _GLOBAL_LLM_TEXT_CACHE:
                    _GLOBAL_LLM_TEXT_CACHE.move_to_end(g_key)
                    llm_text_cache[cache_key] = _GLOBAL_LLM_TEXT_CACHE[g_key]
                    return llm_text_cache[cache_key]
            text = to_llm_string(tree)  # type: ignore[arg-type]
            llm_text_cache[cache_key] = text
            if g_key is not None and g_key in _GLOBAL_PARSED_TREE_CACHE:
                _GLOBAL_LLM_TEXT_CACHE[g_key] = text
                _GLOBAL_LLM_TEXT_CACHE.move_to_end(g_key)
                while len(_GLOBAL_LLM_TEXT_CACHE) > _GLOBAL_CACHE_MAX_SIZE:
                    _GLOBAL_LLM_TEXT_CACHE.popitem(last=False)
            return text

        def _get_paper_meta(pmid_val: str, fallback_pid: int | None) -> PaperMetadata | None:
            if pmid_val in pmid_to_meta:
                return pmid_to_meta[pmid_val]
            pm = (
                s.exec(select(PaperMetadata).where(PaperMetadata.pmid == pmid_val)).first()
                if pmid_val
                else None
            )
            if pm is None and fallback_pid is not None:
                pm = s.get(PaperMetadata, fallback_pid)
            pmid_to_meta[pmid_val] = pm
            return pm

        prepared_items: list[_PreparedAuditItem] = []

        for cand in candidates:
            pm = _get_paper_meta(cand.pmid, cand.paper_id)
            pid = cand.paper_id if cand.paper_id is not None else (pm.id if pm is not None else None)
            paper_context = _format_paper_metadata_context(pm)

            tag: str | None = None
            quote = ""
            img_bytes: bytes | None = None
            resolution_note: str | None = None
            llm_summary_context: str | None = None
            parsed_trees: list[Node] = []

            if pid is None:
                if cand.llm_entry is not None:
                    tag, quote, img_bytes = resolve_evidence_for_field(
                        None, cand.llm_entry.evidence_span, cand.field_name
                    )
                resolution_note = f"No paper_id or PaperMetadata found for PMID {cand.pmid}."
            else:
                if pid not in contents_by_paper:
                    filters: dict[str, Any] = {"paper_id": pid}
                    if normalized_format is not None:
                        filters["format"] = normalized_format
                    contents_by_paper[pid] = usable_contents(
                        get_paper_contents(session=s, **filters)
                    )

                preferred_method = (
                    getattr(cand.llm_entry, "extraction_method", None)
                    if cand.llm_entry is not None
                    else run_extraction_method
                )
                pc_rows = _order_paper_contents(
                    contents_by_paper[pid],
                    preferred_method,
                )

                if not pc_rows:
                    if cand.llm_entry is not None:
                        tag, quote, img_bytes = resolve_evidence_for_field(
                            None, cand.llm_entry.evidence_span, cand.field_name
                        )
                    resolution_note = (
                        f"No PaperContent found in DB for paper_id={pid} "
                        f"(format={normalized_format or 'any'})."
                    )
                elif cand.audit_type == AuditType.MANUAL_ONLY_ENTRY:
                    parse_errors = []
                    for pc in pc_rows:
                        tree, err_msg = _get_or_parse_tree(pc)
                        if err_msg is not None:
                            parse_errors.append(err_msg)
                            continue
                        if tree is not None:
                            parsed_trees.append(tree)
                            if not quote:
                                raw_text = _get_or_build_llm_text(pc, tree)
                                cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
                                quote = (
                                    cleaned
                                    if len(cleaned) <= 2500
                                    else cleaned[:2500].rstrip() + "\n...[truncated]"
                                )
                    if parsed_trees:
                        tag = "[body_excerpt]"
                    elif parse_errors:
                        resolution_note = (
                            f"Failed to parse source document for paper_id={pid}: "
                            f"{'; '.join(parse_errors)}"
                        )
                else:
                    assert cand.llm_entry is not None
                    parse_errors = []
                    tried_formats: list[str] = []
                    parsed_pc_trees: list[tuple[PaperContent, Node]] = []
                    for pc in pc_rows:
                        tree, err_msg = _get_or_parse_tree(pc)
                        if err_msg is not None:
                            parse_errors.append(err_msg)
                            continue
                        if tree is not None:
                            parsed_pc_trees.append((pc, tree))
                        tried_formats.append(pc.format or "unknown")
                        cand_tag, cand_quote, cand_img = resolve_evidence_for_field(
                            tree, cand.llm_entry.evidence_span, cand.field_name
                        )
                        if tag is None and cand_tag is not None:
                            tag = cand_tag
                        if cand_quote or cand_img:
                            tag, quote, img_bytes = cand_tag, cand_quote, cand_img
                            break

                    if not quote and not img_bytes and tried_formats and parsed_pc_trees:
                        full_text_parts = [
                            text
                            for pc, tree in parsed_pc_trees
                            if (text := _get_or_build_llm_text(pc, tree)).strip()
                        ]
                        if full_text_parts:
                            quote = _fallback_text_search_quote(
                                "\n\n".join(full_text_parts),
                                cand.sequence,
                                cand.field_name,
                                cand.manual_value,
                                cand.llm_value,
                            )
                            if quote:
                                tag = tag or "[fulltext-search]"

                    if not quote and not img_bytes:
                        if not tried_formats and parse_errors:
                            tag, _, _ = resolve_evidence_for_field(
                                None, cand.llm_entry.evidence_span, cand.field_name
                            )
                            resolution_note = (
                                f"Failed to parse source document for paper_id={pid}: "
                                f"{'; '.join(parse_errors)}"
                            )
                        elif not tag:
                            resolution_note = "LLM entry has no evidence_span tags."
                        else:
                            resolution_note = (
                                f"Could not resolve evidence tag '{tag}' in parsed source document "
                                f"(tried formats: {', '.join(tried_formats)})."
                            )

            if cand.audit_type == AuditType.MANUAL_ONLY_ENTRY:
                llm_summary_context = _build_llm_entries_summary_for_pmid(
                    llm_entries_by_pmid.get(cand.pmid, []),
                    cand.sequence,
                    parsed_trees,
                )

            prepared_items.append(
                _PreparedAuditItem(
                    cand=cand,
                    pid=pid,
                    tag=tag,
                    quote=quote,
                    img_bytes=img_bytes,
                    paper_context=paper_context,
                    llm_summary_context=llm_summary_context,
                    resolution_note=resolution_note,
                )
            )

        def _adjudicate_item(
            item: _PreparedAuditItem,
        ) -> tuple[DisagreementVerdict, float | None, str]:
            try:
                return adjudicate_candidate(
                    item.cand,
                    evidence_tag=item.tag,
                    source_quote=item.quote,
                    image_bytes=item.img_bytes,
                    field_adjudicator=field_adjudicator,
                    unmatched_adjudicator=unmatched_adjudicator,
                    manual_only_adjudicator=manual_only_adjudicator,
                    paper_context=item.paper_context,
                    llm_summary_context=item.llm_summary_context,
                    resolution_note=item.resolution_note,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                )
            except Exception as exc:
                # One failed call must not discard the verdicts of all other (already paid) calls.
                logger.warning(
                    f"Adjudication failed for {item.cand.pmid}/{item.cand.sequence} "
                    f"({item.cand.audit_type}): {type(exc).__name__}: {str(exc)[:200]}"
                )
                return (
                    DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN,
                    0.0,
                    f"Adjudication call failed: {type(exc).__name__}: {str(exc)[:200]}",
                )

        if max_concurrency > 1 and len(prepared_items) > 1:
            with ThreadPoolExecutor(
                max_workers=min(max_concurrency, len(prepared_items))
            ) as executor:
                adjudication_results = list(executor.map(_adjudicate_item, prepared_items))
        else:
            adjudication_results = [_adjudicate_item(item) for item in prepared_items]

        for item, (verdict, confidence, reason) in zip(
            prepared_items, adjudication_results
        ):
            cand = item.cand
            audit_row = GoldenDisagreementAudit(
                pmid=cand.pmid,
                paper_id=item.pid,
                manual_entry_id=cand.manual_entry.id if cand.manual_entry else None,
                llm_entry_id=cand.llm_entry.id if cand.llm_entry else None,
                sequence=cand.sequence,
                audit_type=cand.audit_type,
                field_name=cand.field_name,
                manual_value=cand.manual_value,
                llm_value=cand.llm_value,
                evidence_tag=item.tag,
                source_quote=item.quote or None,
                verdict=verdict,
                confidence=confidence,
                reason=reason,
                adjudicator_provider=provider,
                adjudicator_model=model_name,
                llm_run_identifier=llm_run_identifier,
                audit_run_identifier=resolved_audit_run_id,
            )
            audits.append(audit_row)

        if save and audits:
            s.add_all(audits)
            s.commit()
            for row in audits:
                s.refresh(row)

        report_md = format_audit_report(audits)
        if export_markdown_path is not None:
            md_target = Path(export_markdown_path)
            md_target.parent.mkdir(parents=True, exist_ok=True)
            md_target.write_text(report_md, encoding="utf-8")
        if export_csv_path is not None:
            export_audit_csv(audits, export_csv_path)

        return audits, report_md

    if session is not None:
        return _run(session)
    init_db()
    with get_session_context() as s:
        return _run(s)
