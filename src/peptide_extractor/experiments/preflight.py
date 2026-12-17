"""Check, before any LLM call, that a corpus can be extracted and scored against the golden dataset.

Experiments need, for every PMID of the corpus: the paper in ``paper_metadata``, a full text in
``paper_content`` that can actually be read (local cache, or Azure if configured), and golden
(manual) ``peptide_entry`` rows to score against. A fresh install has none of these, because the
golden dataset lives in the private ``idp-data`` repository; without this check a run would start,
extract nothing and score 0 without saying why.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from sqlmodel import Session, select

from peptide_extractor.azure_storage import DEFAULT_CACHE_DIR, azure_configured, extract_blob_name
from peptide_extractor.db.paper_content import PaperContent
from peptide_extractor.db.paper_metadata import PaperMetadata
from peptide_extractor.db.peptide_entry import ExtractionMode, PeptideEntry


class GoldenDataMissing(RuntimeError):
    """The corpus cannot be benchmarked with the data in this database."""


_HOW_TO_FIX = """\
Experiments score extractions against the golden dataset. It is derived from third-party
databases (CPAD 2.0, SAPDB, PeptideMiner, ...) and not public: the CSV is in the private
`idp-data` repository (the `data/` submodule), the database with the golden papers is shared
by the maintainer.

  With access to idp-data:
      git submodule update --init
      uv run python data/sync_db.py pull        # shared database (needs the Azure settings in .env)

  Without access:
      Extraction itself does not need golden data. Run the pipeline on your own papers:
      uv run python -m peptide_extractor.cli run_pipeline --config default_config.yaml
      To benchmark, your database needs, for each corpus PMID, the paper, its full text and
      reference rows in `peptide_entry` (extraction_mode='manual', run_identifier=0)."""


def _short(pmids: Sequence[str], limit: int = 8) -> str:
    shown = ", ".join(pmids[:limit])
    return shown + (f", ... (+{len(pmids) - limit} more)" if len(pmids) > limit else "")


def find_golden_data_problems(session: Session, pmids: Sequence[str]) -> list[str]:
    """One line per kind of missing data (empty list = the corpus is ready)."""
    pmids = list(dict.fromkeys(pmids))
    papers = session.exec(
        select(PaperMetadata).where(PaperMetadata.pmid.in_(pmids))  # type: ignore[union-attr]
    ).all()
    paper_ids: dict[str, list[int]] = defaultdict(list)
    for p in papers:
        if p.pmid and p.id is not None:
            paper_ids[p.pmid].append(p.id)

    all_ids = [i for ids in paper_ids.values() for i in ids]
    contents = (
        session.exec(
            select(PaperContent).where(PaperContent.paper_id.in_(all_ids))  # type: ignore[union-attr]
        ).all()
        if all_ids
        else []
    )
    azure = azure_configured()
    readable: set[int] = set()
    has_content: set[int] = set()
    broken: set[int] = set()
    for c in contents:
        if not c.blob_url:
            continue
        if c.is_broken:
            broken.add(c.paper_id)
            continue
        has_content.add(c.paper_id)
        if azure or (DEFAULT_CACHE_DIR / extract_blob_name(c.blob_url)).exists():
            readable.add(c.paper_id)

    golden_pmids = set(
        session.exec(
            select(PeptideEntry.pmid).where(
                PeptideEntry.pmid.in_(pmids),  # type: ignore[union-attr]
                PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
            )
        ).all()
    )

    no_paper = [p for p in pmids if p not in paper_ids]
    no_text = [p for p in pmids if p in paper_ids and not has_content.intersection(paper_ids[p])]
    broken_only = [p for p in no_text if broken.intersection(paper_ids[p])]
    no_text = [p for p in no_text if p not in broken_only]
    unreadable = [
        p for p in pmids
        if has_content.intersection(paper_ids.get(p, [])) and not readable.intersection(paper_ids[p])
    ]
    no_golden = [p for p in pmids if p not in golden_pmids]

    n = len(pmids)
    problems = []
    if no_paper:
        problems.append(f"paper not in the database: {len(no_paper)}/{n} PMIDs ({_short(no_paper)})")
    if no_text:
        problems.append(f"no full text fetched: {len(no_text)}/{n} PMIDs ({_short(no_text)})")
    if broken_only:
        problems.append(
            f"full text marked broken (paper_content.is_broken), none usable: "
            f"{len(broken_only)}/{n} PMIDs ({_short(broken_only)})"
        )
    if unreadable:
        problems.append(
            f"full text neither in {DEFAULT_CACHE_DIR} nor reachable (Azure not configured): "
            f"{len(unreadable)}/{n} PMIDs ({_short(unreadable)})"
        )
    if no_golden:
        problems.append(f"no golden rows to score against: {len(no_golden)}/{n} PMIDs ({_short(no_golden)})")
    return problems


def check_golden_data(session: Session, pmids: Sequence[str], corpus: str) -> None:
    """Raise ``GoldenDataMissing`` with instructions if any corpus paper cannot be benchmarked."""
    problems = find_golden_data_problems(session, pmids)
    if problems:
        listed = "\n".join(f"  - {p}" for p in problems)
        raise GoldenDataMissing(
            f"Corpus '{corpus}' cannot be benchmarked with this database:\n{listed}\n\n{_HOW_TO_FIX}"
        )
