from peptide_extractor.golden_auditor import AuditJudge, audit_run_against_golden
from peptide_extractor.golden_benchmark import (
    AuditAdjustedBenchmarkReport,
    SyntheticSamplingConfig,
    benchmark_run_against_golden,
    benchmark_run_with_audit,
)
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Type, Union
from sqlmodel import SQLModel, select
from peptide_extractor.db.golden_disagreement_audit import GoldenDisagreementAudit
from peptide_extractor.visualization import (
    VisualizationOperation,
    VisualizationResult,
    visualize,
)
from peptide_extractor.logging_utils import (
    step_logger,
    log_long,
    is_file_logging_enabled,
    get_project_root,
    LOG_TO_FILE as _DEFAULT_LOG_TO_FILE,
)
from peptide_extractor.azure_storage import (
    DEFAULT_CACHE_DIR,
    build_blob_name,
    upload_pdf,
)
from peptide_extractor.db import PaperStatus
from peptide_extractor.experiments.runtime import live_call_count
from peptide_extractor.db import DatasetSubset
from peptide_extractor.schemas import RelevanceResult
from peptide_extractor.evaluation import evaluate_extraction
from peptide_extractor.db.peptide_entry import ExtractionMethod, ExtractionMode, PeptideEntry
from peptide_extractor.db import peptide_llm_entry_to_peptide_entry
from peptide_extractor.extraction import run_extraction
from peptide_extractor.parsers import (
    extraction_ready_blocks_from_pdf,
    extraction_ready_blocks_from_xml,
    extraction_ready_string_from_pdf,
    extraction_ready_string_from_xml,
    to_extraction_ready_blocks,
    to_extraction_ready_string,
)
from peptide_extractor.db.paper_content import get_paper_content_by_paper_id
from peptide_extractor.db import PaperContent
from peptide_extractor.utils import (
    doi_to_filename,
    normalize_database_dois,
    retry_on_external_error,
)
from peptide_extractor.relevance import screen_papers
from peptide_extractor.providers import NCBIProvider
from peptide_extractor.db import get_records
from peptide_extractor.db import PaperMetadata
from peptide_extractor.providers import OpenAlexProvider
import time
from peptide_extractor.providers import SemanticScholarProvider
from peptide_extractor.db import get_paper_metadatas
from sqlmodel import Session
from peptide_extractor.db import get_session_context, init_db

import logging
from peptide_extractor.logging_utils import (
    step_logger,
    is_file_logging_enabled,
    LOG_TO_FILE as _DEFAULT_LOG_TO_FILE,
)

logger = logging.getLogger(__name__)

# Set this variable to True (or pass log_to_file=True) to store logs in docs/logs/[step]/{run_identifier}.log
LOG_TO_FILE: bool = _DEFAULT_LOG_TO_FILE


def _is_logging_active(step: str, log_to_file: Optional[bool] = None) -> bool:
    if log_to_file is not None:
        return bool(log_to_file)
    if LOG_TO_FILE:
        return True
    return is_file_logging_enabled(step=step)


# maps peptide length to structure name or self-assembly keyword, includes open-access, english and non review article filters, only title and abstract
NCBI_SEARCH_QUERY_V1 = """((tetrapeptide[tiab] OR pentapeptide[tiab] OR hexapeptide[tiab] OR heptapeptide[tiab] OR octapeptide[tiab] OR nonapeptide[tiab] OR decapeptide[tiab] OR undecapeptide[tiab] OR dodecapeptide[tiab] OR tridecapeptide[tiab] OR tetradecapeptide[tiab] OR pentadecapeptide[tiab] OR hexadecapeptide[tiab] OR heptadecapeptide[tiab] OR octadecapeptide[tiab] OR nonadecapeptide[tiab] OR eicosapeptide[tiab] OR icosapeptide[tiab]) AND (nanostructure[tiab] OR nanotube[tiab] OR nanofiber[tiab] OR nanofibre[tiab] OR nanorod[tiab] OR hydrogel[tiab] OR nanosphere[tiab] OR nanoparticle[tiab] OR "self-assembly"[tiab])) AND (english[la]) AND ("free full text"[filter]) NOT (review[pt])"""
NCBI_SEARCH_QUERY_V2 = """peptide self-assembly"""

# this query on pmc returns 55k results (pmc only returns the first 10k per query)
NCBI_SEARCH_QUERY_V3_TEMPLATE_INTERVAL = """("peptid"[All Fields] OR "peptidal"[All Fields] OR "peptide s"[All Fields] OR "peptides"[Supplementary Concept] OR "peptides"[All Fields] OR "peptide"[All Fields] OR "peptides"[MeSH Terms] OR "peptidic"[All Fields]) AND "self-assembly"[All Fields] AND (open_access[Filter]) AND ({}:{}[pdat]) AND (pmc_public[Filter])"""
NCBI_SEARCH_QUERY_V3_TEMPLATE_YEAR = """("peptid"[All Fields] OR "peptidal"[All Fields] OR "peptide s"[All Fields] OR "peptides"[Supplementary Concept] OR "peptides"[All Fields] OR "peptide"[All Fields] OR "peptides"[MeSH Terms] OR "peptidic"[All Fields]) AND "self-assembly"[All Fields] AND (open_access[Filter]) AND ({}[pdat]) AND (pmc_public[Filter])"""
NCBI_SEARCH_QUERIES_V3 = [NCBI_SEARCH_QUERY_V3_TEMPLATE_INTERVAL.format("1900", "2009")]
NCBI_SEARCH_QUERIES_V3.extend(
    [NCBI_SEARCH_QUERY_V3_TEMPLATE_YEAR.format(year) for year in range(2010, 2028)]
)

SCOPUS_SEARCH_QUERY_V1 = """TITLE-ABS-KEY(tetrapeptide OR pentapeptide OR hexapeptide OR heptapeptide OR octapeptide OR nonapeptide OR decapeptide OR undecapeptide OR dodecapeptide OR tridecapeptide OR tetradecapeptide OR pentadecapeptide OR hexadecapeptide OR heptadecapeptide OR octadecapeptide OR nonadecapeptide OR eicosapeptide OR icosapeptide) AND TITLE-ABS-KEY(nanostructure OR nanotube OR nanofiber OR nanofibre OR nanorod OR hydrogel OR nanosphere OR nanoparticle OR "self-assembly") AND LANGUAGE(english) AND DOCTYPE(ar) AND OA(all)"""


def retrive_ncbi_by_query(
    ncbi_provider: NCBIProvider,
    query_list=[NCBI_SEARCH_QUERY_V1],
    save=True,
    db="pubmed",
    delete_raw_records=True,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    max_results: Optional[int] = None,
):
    """Wrapper method for doing query search on pubmed/pmc from ncbi provider.

    ``max_results`` limits the papers kept per query (None = every match)."""
    if run_identifier is None:
        run_identifier = int(time.time())

    with step_logger(
        "search",
        run_identifier,
        enabled=_is_logging_active("search", log_to_file),
    ):
        raw_records = []
        failed_queries = []
        for query in query_list:
            logger.info(f"Query: {query}")
            try:
                raw_records.extend(ncbi_provider.search_by_query(query, db=db, max_results=max_results))
            except Exception as e:
                # One failing query must not throw away the records of the others.
                failed_queries.append(query)
                logger.error(f"Search failed for query {query!r}: {e}")
        if failed_queries:
            logger.warning(
                f"{len(failed_queries)}/{len(query_list)} search queries failed: {failed_queries}"
            )
        ncbi_metadatas = ncbi_provider.parse_raw_search_records(raw_records)

        for metadata in ncbi_metadatas:
            metadata.run_identifier = run_identifier

        if save:
            init_db()
            with get_session_context() as session:
                session.add_all(ncbi_metadatas)
                session.commit()

            if (
                delete_raw_records
            ):  # cleanup since raw records are only needed before storing metadata
                init_db()
                with get_session_context() as session:
                    for record in raw_records:
                        session.delete(record)
                    session.commit()
            return run_identifier
        else:
            return ncbi_metadatas


def retrieve_scopus_by_query(
    scopus_provider,
    query=SCOPUS_SEARCH_QUERY_V1,
    save=True,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
):
    if run_identifier is None:
        run_identifier = int(time.time())

    with step_logger(
        "search",
        run_identifier,
        enabled=_is_logging_active("search", log_to_file),
    ):
        raw_records = scopus_provider.search_by_query(query)
        scopus_metadatas = scopus_provider.parse_raw_search_records(raw_records)

        for metadata in scopus_metadatas:
            metadata.run_identifier = run_identifier

        if save:
            init_db()
            with get_session_context() as session:
                session.add_all(scopus_metadatas)
                session.commit()
            return run_identifier
        else:
            return scopus_metadatas


def _paper_ids_with_dependents(s: Session) -> set:
    """IDs of papers referenced by content, relevance, extraction or audit rows.

    Deleting such a paper would orphan those rows (SQLite does not enforce the
    foreign keys), so the cleanup steps never delete them.
    """
    from peptide_extractor.db.paper_relevance import PaperRelevance

    referenced: set = set()
    for model in (PaperContent, PaperRelevance, PeptideEntry, GoldenDisagreementAudit):
        referenced.update(
            pid for pid in s.exec(select(model.paper_id).distinct()) if pid is not None
        )
    return referenced


def _is_protected_paper(paper: PaperMetadata, referenced_ids: set) -> bool:
    """Golden-benchmark papers and papers with dependent rows are never deleted by cleanups."""
    return (
        paper.dataset_subset == DatasetSubset.GOLDEN_BENCHMARK
        or paper.id in referenced_ids
    )


def deduplicate_by_doi(
    session: Optional[Session] = None, normalize: bool = True, remove_empty: bool = True
) -> int:
    """Remove papers with a duplicate DOI (and, with ``remove_empty``, papers without a DOI).

    Golden-benchmark papers and papers that already have content, relevance,
    extraction or audit rows are never deleted. Within a group of duplicates the
    protected paper (else the oldest row) is kept.
    Returns deleted count.
    """

    def _deduplicate(s: Session):
        papers = sorted(get_records(PaperMetadata, session=s), key=lambda p: p.id or 0)
        referenced_ids = _paper_ids_with_dependents(s)
        logger.info(f"Found {len(papers)} papers.")

        by_doi: Dict[str, List[PaperMetadata]] = {}
        to_delete: List[PaperMetadata] = []
        for paper in papers:
            if paper.doi is None:
                if remove_empty and not _is_protected_paper(paper, referenced_ids):
                    to_delete.append(paper)
                continue
            by_doi.setdefault(paper.doi, []).append(paper)

        kept_protected_duplicates = 0
        for group in by_doi.values():
            if len(group) < 2:
                continue
            protected = [p for p in group if _is_protected_paper(p, referenced_ids)]
            keep_ids = {p.id for p in protected} or {group[0].id}
            if len(protected) > 1:
                kept_protected_duplicates += len(protected) - 1
            to_delete.extend(p for p in group if p.id not in keep_ids)

        for paper in to_delete:
            s.delete(paper)
        s.commit()
        if kept_protected_duplicates:
            logger.warning(
                f"Kept {kept_protected_duplicates} duplicate-DOI paper(s) because they are golden "
                "or have content/relevance/extraction rows; merge them by hand if needed."
            )
        return len(to_delete)

    if session is not None:
        if normalize:
            normalize_database_dois(session)
        return _deduplicate(session)
    init_db()
    with get_session_context() as s:
        if normalize:
            normalize_database_dois(s)
        return _deduplicate(s)


def find_abstracts_by_doi(open_alex_api_key):
    init_db()
    non_abstract_metadas = get_paper_metadatas(abstract="") + get_paper_metadatas(
        abstract=None
    )
    found_abstract_count = 0
    failed_paper_ids = []

    semantic_scholar = SemanticScholarProvider()
    open_alex = OpenAlexProvider(api_key=open_alex_api_key)

    with get_session_context() as session:
        for metadata in non_abstract_metadas:
            if metadata.doi is None:
                logger.info(f"Skipping paper {metadata.id}: no DOI")
                continue
            try:
                abstract = semantic_scholar.get_abstract_by_doi(metadata.doi)

                logger.info(abstract)

                if abstract is not None:
                    found_abstract_count += 1
                    metadata.abstract = abstract
                    session.add(metadata)
                    session.commit()
                else:
                    try:
                        abstract = open_alex.get_abstract_by_doi(metadata.doi)
                        time.sleep(0.5)
                        if abstract is not None:
                            found_abstract_count += 1
                            metadata.abstract = abstract
                            session.add(metadata)
                            session.commit()
                        else:
                            failed_paper_ids.append(metadata.id)
                            logger.warning(
                                f"No abstract found for paper {metadata.id} ({metadata.doi})"
                            )
                    except Exception as e:
                        session.rollback()
                        failed_paper_ids.append(metadata.id)
                        logger.error(
                            f"Failed to retrieve abstract for paper {metadata.id} ({metadata.doi}): {e}"
                        )
                logger.info(f"Retrieved abstract for {metadata.doi}: {abstract}")
            except Exception as e:
                session.rollback()
                if "429" in str(e):
                    try:
                        abstract = open_alex.get_abstract_by_doi(metadata.doi)
                        time.sleep(0.5)
                        if abstract is not None:
                            found_abstract_count += 1
                            metadata.abstract = abstract
                            session.add(metadata)
                            session.commit()
                        else:
                            failed_paper_ids.append(metadata.id)
                        logger.info(
                            f"Retrieved abstract for {metadata.doi}: {abstract}"
                        )
                    except Exception as inner_e:
                        session.rollback()
                        failed_paper_ids.append(metadata.id)
                        logger.error(
                            f"Failed to retrieve abstract for paper {metadata.id} ({metadata.doi}): {inner_e}"
                        )
                else:
                    failed_paper_ids.append(metadata.id)
                    logger.error(
                        f"Failed to retrieve abstract for paper {metadata.id} ({metadata.doi}): {e}"
                    )

            time.sleep(1)

        logger.info(
            f"Retrieved {found_abstract_count} abstracts out of {len(non_abstract_metadas)}"
        )
        if failed_paper_ids:
            logger.warning(
                f"Abstract retrieval failed for {len(failed_paper_ids)} paper(s) with IDs: {failed_paper_ids}"
            )


def remove_empty_abstract_title_papers(session: Optional[Session] = None) -> int:
    """Delete papers whose abstract or title is empty/NULL. Returns removed count.

    Golden-benchmark papers and papers with dependent rows are kept.
    """

    def _remove(session: Session):
        empty_papers = {
            paper.id: paper
            for paper in (
                get_paper_metadatas(abstract="", session=session)
                + get_paper_metadatas(abstract=None, session=session)
                + get_paper_metadatas(title="", session=session)
                + get_paper_metadatas(title=None, session=session)
            )
        }
        referenced_ids = _paper_ids_with_dependents(session)

        deleted_count = 0
        for paper in empty_papers.values():
            if _is_protected_paper(paper, referenced_ids):
                continue
            session.delete(paper)
            deleted_count += 1
        session.commit()
        return deleted_count

    if session is not None:
        return _remove(session)
    init_db()
    with get_session_context() as s:
        return _remove(s)


def run_relevance_screening(
    model_name: str,
    provider: str,
    session: Optional[Session] = None,
    batch_size: Optional[int] = None,
    delay_seconds: float = 2.0,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    **kwargs,
) -> tuple[List[tuple[PaperMetadata, RelevanceResult]], List[int], int]:
    """Run abstract relevance screening on paper metadata records in the database.

    Evaluates papers using the relevance classifier, persisting PaperRelevance records
    and updating paper status to USABLE or DISCARD.

    Returns the succesful paper/relevance pairs, failed_paper_ids and a run_identifier
    """
    if run_identifier is None:
        run_identifier = int(time.time())

    def _run(session: Session):
        screened_results, failed_paper_ids = screen_papers(
            model_name=model_name,
            provider=provider,
            session=session,
            batch_size=batch_size,
            delay_seconds=delay_seconds,
            run_identifier=run_identifier,
            max_retries=max_retries,
            retry_delay=retry_delay,
            **kwargs,
        )
        return screened_results, failed_paper_ids, run_identifier

    with step_logger(
        "relevance",
        run_identifier,
        enabled=_is_logging_active("relevance", log_to_file),
    ):
        if session is not None:
            return _run(session)
        init_db()
        with get_session_context() as s:
            return _run(s)


def run_bulk_relevance_screening(
    model_name: str,
    provider: str,
    batch_size: Optional[int] = 10,
    delay_seconds: float = 2.0,
    session: Optional[Session] = None,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    **kwargs,
):
    """Run abstract relevance screening on paper metadata records in the database in bulk.

    Evaluates papers using the relevance classifier, persisting PaperRelevance records
    and updating paper status to USABLE or DISCARD.

    Returns the succesful paper/relevance pairs, failed_paper_ids and a run_identifier
    """
    from peptide_extractor.relevance import bulk_screen_papers

    if run_identifier is None:
        run_identifier = int(time.time())

    def _run(session: Session):
        screened_results, failed_paper_ids = bulk_screen_papers(
            model_name=model_name,
            provider=provider,
            session=session,
            batch_size=batch_size,
            delay_seconds=delay_seconds,
            run_identifier=run_identifier,
            max_retries=max_retries,
            retry_delay=retry_delay,
            **kwargs,
        )
        return screened_results, failed_paper_ids, run_identifier

    with step_logger(
        "relevance",
        run_identifier,
        enabled=_is_logging_active("relevance", log_to_file),
    ):
        if session is not None:
            return _run(session)
        init_db()
        with get_session_context() as s:
            return _run(s)


def fetch_paper_fulltexts(
    session: Optional[Session] = None,
    ncbi_provider: NCBIProvider = None,
    open_alex_provider: OpenAlexProvider = None,
    skip_existing_content: bool = True,
    content_format: str = "xml",
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    **kwargs,
):
    """Retrieve fulltexts according to db query"""
    if run_identifier is None:
        run_identifier = int(time.time())

    normalized_format = content_format.lower().strip()
    if normalized_format not in {"xml", "pdf"}:
        raise ValueError(
            f"Unsupported content_format '{content_format}'. Expected 'xml' or 'pdf'."
        )

    def _fetch(session: Session):
        papers_to_retrieve = get_paper_metadatas(**kwargs, session=session)
        log_long(logger, f"Fetching full texts for {len(papers_to_retrieve)} papers", papers_to_retrieve)

        success_count = 0
        fail_count = 0
        failed_paper_ids = []

        for paper in papers_to_retrieve:
            existing_content: Optional[PaperContent] = get_paper_content_by_paper_id(
                paper.id, session, format=normalized_format
            )

            if skip_existing_content and existing_content is not None:
                logger.info(f"Paper {paper.id} already has {normalized_format} content")
                continue

            paper_content: Optional[PaperContent] = None

            # normally it is better to batch retrieve from pubmed but for now just singular fetch
            if ncbi_provider is not None:
                try:
                    paper_contents, _, _ = retry_on_external_error(
                        ncbi_provider.fetch,
                        [paper],
                        format=normalized_format,
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        context=f"ncbi fetch ({normalized_format}) paper {paper.id}",
                    )
                    if paper_contents:
                        paper_content = paper_contents[0]
                except Exception as e:
                    logger.info(
                        f"Failed to retrieve {normalized_format} from NCBI for paper {paper.id} ({paper.doi}): {e}"
                    )

            if paper_content is None and open_alex_provider is not None:
                logger.info("Trying pdf retrieval via OpenAlex")
                try:
                    paper_content = retry_on_external_error(
                        open_alex_provider.fetch,
                        paper,
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        context=f"openalex fetch paper {paper.id}",
                    )
                except Exception as e:
                    logger.error(
                        f"Failed to retrieve fulltext for paper {paper.id} ({paper.doi}): {e}"
                    )

            if paper_content is not None:
                try:
                    paper_content.run_identifier = run_identifier
                    session.add(paper_content)
                    session.commit()
                    success_count += 1
                except Exception as e:
                    session.rollback()
                    fail_count += 1
                    failed_paper_ids.append(paper.id)
                    logger.error(
                        f"Failed to save fulltext for paper {paper.id} ({paper.doi}): {e}"
                    )
            else:
                fail_count += 1
                failed_paper_ids.append(paper.id)
                logger.error(
                    f"Failed to retrieve fulltext for paper {paper.id} ({paper.doi}): no content returned"
                )

            time.sleep(1)

        logger.info(f"Success: {success_count}, Fail: {fail_count}")
        if failed_paper_ids:
            logger.warning(
                f"Fulltext fetch failed for {len(failed_paper_ids)} paper(s) with IDs: {failed_paper_ids}"
            )
        return success_count, fail_count, run_identifier

    with step_logger(
        "fetch",
        run_identifier,
        enabled=_is_logging_active("fetch", log_to_file),
    ):
        if session is not None:
            return _fetch(session)
        init_db()
        with get_session_context() as s:
            return _fetch(s)


def ingest_manual_pdfs(
    pdf_dir: Union[str, Path],
    session: Optional[Session] = None,
    skip_existing_content: bool = True,
    cache_locally: bool = True,
    cache_dir: Optional[Path] = None,
    source: str = "manual",
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
) -> Dict[str, object]:
    """Upload manually downloaded PDFs to Azure Blob Storage and register PaperContent rows.

    Each ``<pmid>.pdf`` file in ``pdf_dir`` is matched against existing
    ``PaperMetadata.pmid`` records.
    """
    target_dir = Path(pdf_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {target_dir}")

    if run_identifier is None:
        run_identifier = int(time.time())

    def _ingest(s: Session) -> Dict[str, object]:
        pdf_files = sorted(
            p
            for p in target_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        )
        uploaded: List[int] = []
        skipped: List[int] = []
        unmatched: List[str] = []
        failed: List[str] = []

        for pdf_path in pdf_files:
            pmid = pdf_path.stem.strip()
            matches = get_paper_metadatas(session=s, pmid=pmid) if pmid else []
            paper = matches[0] if matches else None
            if paper is None or paper.id is None:
                logger.warning(
                    f"No matching PaperMetadata found for PMID '{pmid}' ('{pdf_path.name}')"
                )
                unmatched.append(pdf_path.name)
                continue

            existing_content = get_paper_content_by_paper_id(paper.id, s)
            if existing_content is not None and skip_existing_content:
                logger.info(
                    f"Skipping paper {paper.id} ({pdf_path.name}): content already exists"
                )
                skipped.append(paper.id)
                continue

            try:
                pdf_bytes = pdf_path.read_bytes()
                if not pdf_bytes:
                    raise ValueError(f"PDF file is empty: {pdf_path.name}")

                identifier = (
                    doi_to_filename(paper.doi) if paper.doi else f"paper_{paper.id}"
                )
                blob_url = upload_pdf(pdf_content=pdf_bytes, doi=identifier)

                if cache_locally:
                    target_cache_dir = cache_dir or DEFAULT_CACHE_DIR
                    blob_name = build_blob_name(
                        identifier=identifier, format="pdf", compress=False
                    )
                    cached_file = target_cache_dir / blob_name
                    cached_file.parent.mkdir(parents=True, exist_ok=True)
                    cached_file.write_bytes(pdf_bytes)

                if existing_content is not None:
                    existing_content.blob_url = blob_url
                    existing_content.format = "pdf"
                    existing_content.source = source
                    existing_content.run_identifier = run_identifier
                    s.add(existing_content)
                else:
                    s.add(
                        PaperContent(
                            paper_id=paper.id,
                            format="pdf",
                            source=source,
                            blob_url=blob_url,
                            run_identifier=run_identifier,
                        )
                    )

                s.commit()
                uploaded.append(paper.id)
                logger.info(
                    f"Ingested manual PDF '{pdf_path.name}' for paper {paper.id}"
                )
            except Exception as e:
                s.rollback()
                logger.error(
                    f"Failed to ingest '{pdf_path.name}' for paper {paper.id}: {e}"
                )
                failed.append(pdf_path.name)

        logger.info(
            f"Manual PDF ingestion completed - uploaded: {len(uploaded)}, skipped: {len(skipped)}, unmatched: {len(unmatched)}, failed: {len(failed)}"
        )
        if unmatched:
            logger.warning(f"Manual PDF ingestion unmatched files: {unmatched}")
        if failed:
            logger.warning(f"Manual PDF ingestion failed files: {failed}")

        return {
            "uploaded": uploaded,
            "skipped": skipped,
            "unmatched": unmatched,
            "failed": failed,
            "run_identifier": run_identifier,
        }

    with step_logger(
        "pdf_manual_upload",
        run_identifier,
        enabled=_is_logging_active("pdf_manual_upload", log_to_file),
    ):
        if session is not None:
            return _ingest(session)
        init_db()
        with get_session_context() as s:
            return _ingest(s)


def expected_extraction_method(
    agentic: bool = False,
    pass_pdf_directly: bool = False,
    tables_as_images: bool = False,
    images_as_images: bool = False,
    factored_extraction: bool = True,
) -> ExtractionMethod:
    """The ``extraction_method`` run_peptide_extraction records for these settings
    (direct PDF applies to PDF content, which pass_pdf_directly enforces)."""
    if agentic:
        return ExtractionMethod.AGENTIC
    if pass_pdf_directly:
        return ExtractionMethod.DIRECT_PDF
    if tables_as_images or images_as_images:
        return ExtractionMethod.FACTORED if factored_extraction else ExtractionMethod.MULTIMODAL_BLOCKS
    return ExtractionMethod.TEXT


def run_peptide_extraction(
    session: Optional[Session] = None,
    save: bool = True,
    provider: str = "google_genai",
    model_name: str = "gemma-4-31b-it",
    delay_seconds: float = 2.0,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    content_format: Optional[str] = None,
    pass_pdf_directly: bool = False,
    tables_as_images: bool = False,
    images_as_images: bool = False,
    table_image_layout: str = "interleaved",
    factored_extraction: bool = True,
    table_provider: Optional[str] = None,
    table_model_name: Optional[str] = None,
    agentic: bool = False,
    reviewer_provider: Optional[str] = None,
    reviewer_model_name: Optional[str] = None,
    max_refinement_rounds: int = 1,
    peptideminer_protocol: bool = False,
    hybrid_protocol: bool = False,
    agentic_config: Optional[Any] = None,
    audit_against_golden: bool = False,
    audit_provider: Optional[str] = None,
    audit_model_name: Optional[str] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    skip_extracted: bool = False,
    pdf_backend: str = "grobid",
    **kwargs,
) -> tuple[List[int], int]:
    """Run peptide extraction on the papers selected by ``kwargs`` (PaperMetadata filters,
    ``limit``/``offset``).

    ``skip_extracted``: leave out papers that already have LLM entries from the same ``model_name``
    and extraction method, before ``limit`` is applied, so re-running a config continues with the
    next papers instead of extracting the same ones again. A paper whose earlier extraction found
    no peptides has no entries and is therefore extracted again.
    """
    if run_identifier is None:
        run_identifier = int(time.time())

    resolved_format: Optional[str] = None
    if content_format is not None:
        resolved_format = content_format.lower().strip()
        if resolved_format not in {"xml", "pdf"}:
            raise ValueError(
                f"Unsupported content_format '{content_format}'. Expected 'xml' or 'pdf'."
            )
    if pass_pdf_directly:
        if resolved_format is not None and resolved_format != "pdf":
            raise ValueError(
                f"pass_pdf_directly=True requires content_format='pdf' (got '{content_format}')."
            )
        resolved_format = "pdf"

    agentic_kwargs: Dict[str, Any] = {}
    if agentic:
        agentic_kwargs = {
            "agentic": True,
            "reviewer_provider": reviewer_provider,
            "reviewer_model_name": reviewer_model_name,
            "max_refinement_rounds": max_refinement_rounds,
            "peptideminer_protocol": peptideminer_protocol,
            "hybrid_protocol": hybrid_protocol,
            "agentic_config": agentic_config,
        }

    def _run(session: Session):

        if skip_extracted:
            method = expected_extraction_method(
                agentic=agentic,
                pass_pdf_directly=pass_pdf_directly,
                tables_as_images=tables_as_images,
                images_as_images=images_as_images,
                factored_extraction=factored_extraction,
            )
            done = set(
                session.exec(
                    select(PeptideEntry.paper_id).where(
                        PeptideEntry.extraction_mode == ExtractionMode.LLM,
                        PeptideEntry.model == model_name,
                        PeptideEntry.extraction_method == method,
                    )
                ).all()
            )
            filters = {k: v for k, v in kwargs.items() if k not in ("limit", "offset")}
            candidates = get_paper_metadatas(session, **filters)
            remaining = [p for p in candidates if p.id not in done]
            offset = kwargs.get("offset") or 0
            limit = kwargs.get("limit")
            papers_to_extract = remaining[offset : offset + limit if limit is not None else None]
            logger.info(
                f"skip_extracted: {len(candidates) - len(remaining)} of {len(candidates)} selected papers "
                f"already have {method.value} entries from {model_name}; extracting {len(papers_to_extract)}"
            )
        else:
            papers_to_extract = get_paper_metadatas(session, **kwargs)
        failed_paper_ids = []

        for paper in papers_to_extract:
            live_calls_before = live_call_count()
            try:
                paper_content = get_paper_content_by_paper_id(
                    paper.id, session, format=resolved_format
                )

                if paper_content is None:
                    logger.info(
                        f"Skipping paper {paper.id}: no {resolved_format or ''} content".replace(
                            "  ", " "
                        )
                    )
                    continue

                paper_fulltext = paper_content.get_content()

                if paper_content.format == "pdf" and pass_pdf_directly:
                    extraction_method = ExtractionMethod.DIRECT_PDF
                    logger.info(
                        f"Passing raw PDF ({len(paper_fulltext)} bytes) directly to LLM for paper {paper.id}"
                    )
                    entries = run_extraction(
                        paper_fulltext,
                        provider,
                        model_name,
                        filename=f"paper_{paper.id}.pdf",
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        **agentic_kwargs,
                    ).entries
                elif tables_as_images or images_as_images:
                    extraction_method = (
                        ExtractionMethod.FACTORED
                        if factored_extraction
                        else ExtractionMethod.MULTIMODAL_BLOCKS
                    )
                    if paper_content.format == "pdf":
                        backend_kwargs = (
                            {"backend": pdf_backend} if pdf_backend != "grobid" else {}
                        )
                        extraction_payload = extraction_ready_blocks_from_pdf(
                            paper_fulltext,
                            layout=table_image_layout,
                            tables_as_images=tables_as_images,
                            images_as_images=images_as_images,
                            **backend_kwargs,
                        )
                    elif paper_content.format == "xml":
                        extraction_payload = extraction_ready_blocks_from_xml(
                            paper_fulltext,
                            layout=table_image_layout,
                            tables_as_images=tables_as_images,
                            images_as_images=images_as_images,
                        )
                    else:
                        extraction_payload = to_extraction_ready_blocks(
                            paper_fulltext,
                            layout=table_image_layout,
                            tables_as_images=tables_as_images,
                            images_as_images=images_as_images,
                        )
                    logger.info(
                        f"Extraction Ready Blocks ({len(extraction_payload)} blocks, layout={table_image_layout})"
                    )
                    entries = run_extraction(
                        extraction_payload,
                        provider,
                        model_name,
                        filename=f"paper_{paper.id}.{paper_content.format}",
                        factored=factored_extraction,
                        table_provider=table_provider,
                        table_model_name=table_model_name,
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        **agentic_kwargs,
                    ).entries
                else:
                    extraction_method = ExtractionMethod.TEXT
                    backend_kwargs = (
                        {"backend": pdf_backend} if pdf_backend != "grobid" else {}
                    )
                    if paper_content.format == "pdf":
                        extraction_ready_string = extraction_ready_string_from_pdf(
                            paper_fulltext,
                            **backend_kwargs,
                        )
                    elif paper_content.format == "xml":
                        extraction_ready_string = extraction_ready_string_from_xml(
                            paper_fulltext
                        )
                    else:
                        extraction_ready_string = to_extraction_ready_string(
                            paper_fulltext,
                            **backend_kwargs,
                        )
                    logger.info(f"Extraction Ready String: {len(extraction_ready_string)} characters")
                    logger.debug(f"Extraction Ready String: {extraction_ready_string}")
                    entries = run_extraction(
                        extraction_ready_string,
                        provider,
                        model_name,
                        filename=f"paper_{paper.id}.{paper_content.format}",
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        **agentic_kwargs,
                    ).entries

                if agentic:
                    extraction_method = ExtractionMethod.AGENTIC

                valid_entries = [
                    entry for entry in entries if entry.sequence and entry.sequence.strip()
                ]
                dropped_empty = len(entries) - len(valid_entries)
                if dropped_empty:
                    logger.warning(
                        f"Dropping {dropped_empty} entr{'y' if dropped_empty == 1 else 'ies'} "
                        f"with empty sequence for paper {paper.id} (PMID {paper.pmid})."
                    )

                db_entries = [
                    peptide_llm_entry_to_peptide_entry(
                        entry,
                        paper.id,
                        paper.pmid,
                        model=model_name,
                        run_identifier=run_identifier,
                        extraction_method=extraction_method,
                    )
                    for entry in valid_entries
                ]
                if save:
                    session.add_all(db_entries)
                    session.commit()
                live_calls = live_call_count()
                if live_calls is None or live_calls != live_calls_before:
                    # Rate-limit pause only when this paper actually called the API.
                    time.sleep(delay_seconds)
            except Exception as e:
                session.rollback()
                failed_paper_ids.append(paper.id)
                logger.exception(f"Failed to extract peptides for paper {paper.id}: {e}")

        if failed_paper_ids:
            logger.warning(
                f"Extraction failed for {len(failed_paper_ids)} paper(s) with IDs: {failed_paper_ids}"
            )
        else:
            logger.info("Extraction completed with 0 failed papers.")

        if audit_against_golden and save:
            extracted_pmids = [p.pmid for p in papers_to_extract if p.pmid]
            if extracted_pmids:
                try:
                    run_audit_adjusted_benchmark(
                        llm_run_identifier=run_identifier,
                        pmids=extracted_pmids,
                        provider=audit_provider or provider,
                        model_name=audit_model_name or model_name,
                        content_format=resolved_format,
                        max_retries=max_retries,
                        retry_delay=retry_delay,
                        log_to_file=log_to_file,
                        session=session,
                    )
                except Exception as e:
                    # The extracted entries are already committed; a failing audit must not hide that.
                    session.rollback()
                    logger.error(
                        f"Audit after extraction failed for run {run_identifier} "
                        f"(entries are saved; rerun the audit separately): {e}"
                    )

        return failed_paper_ids, run_identifier

    with step_logger(
        "extraction",
        run_identifier,
        enabled=_is_logging_active("extraction", log_to_file),
    ):
        if session is not None:
            return _run(session)
        init_db()
        with get_session_context() as s:
            return _run(s)


def run_evaluation(
    session: Optional[Session] = None,
    save: bool = True,
    run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    entry_run_identifier: Optional[int] = None,
    **kwargs,
):
    """Reference-free evaluation of PeptideEntry rows selected by ``kwargs``.

    ``run_identifier`` names this evaluation run; to evaluate the entries of one extraction
    run, pass that run's id as ``entry_run_identifier``.

    ``provider``/``model_name``/``base_url`` choose the groundedness judge; without
    them evaluate_extraction's default (gemini-3.5-flash-lite) is used.
    """
    if run_identifier is None:
        run_identifier = int(time.time())

    judge = None
    if provider is not None or model_name is not None:
        from peptide_extractor.evaluation import (
            GROUNDNESS_CHECK_SYSTEM_PROMPT,
            GroundnessVerdict,
        )
        from peptide_extractor.llm import LLMController

        judge = LLMController(
            provider=provider or "google_genai",
            model_name=model_name or "gemini-3.5-flash-lite",
            system_prompt=GROUNDNESS_CHECK_SYSTEM_PROMPT,
            structured_output=GroundnessVerdict,
            base_url=base_url,
        )

    def _evaluate(session: Session):
        from peptide_extractor.evaluation import prepare_fulltext_for_evaluation
        from peptide_extractor.parsers import add_sentences, parse_xml

        filters = dict(kwargs)
        if entry_run_identifier is not None:
            filters["run_identifier"] = entry_run_identifier
        extractions_to_evaluate = get_records(PeptideEntry, session=session, **filters)
        failed_entries = []
        # paper_id -> (fulltext, parsed tree); parsing (spaCy, GROBID for PDFs) once per paper
        paper_cache: Dict[int, tuple] = {}

        for extraction in extractions_to_evaluate:
            try:
                paper_for_extraction = extraction.paper_id
                if paper_for_extraction not in paper_cache:
                    paper_content = get_paper_content_by_paper_id(
                        paper_for_extraction, session
                    )
                    if paper_content is None:
                        raise ValueError(
                            f"No paper content found for peptide {extraction.id}"
                        )
                    text = prepare_fulltext_for_evaluation(paper_content.get_content())
                    paper_cache[paper_for_extraction] = (
                        text,
                        add_sentences(parse_xml(text)),
                    )
                paper_fulltext, paper_tree = paper_cache[paper_for_extraction]

                evaluation = retry_on_external_error(
                    evaluate_extraction,
                    extraction,
                    paper_fulltext,
                    model=judge,
                    paper_tree=paper_tree,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    context=f"evaluation peptide {extraction.id}",
                )
                evaluation.peptide_entry_id = extraction.id
                evaluation.run_identifier = run_identifier
                if save:
                    session.add(evaluation)
                    session.commit()
            except Exception as e:
                session.rollback()
                logger.error(
                    f"Failed to evaluate extraction for peptide {extraction.id}: {e}"
                )
                failed_entries.append(extraction.id)
            time.sleep(1)

        if failed_entries:
            logger.warning(
                f"Evaluation failed for {len(failed_entries)} peptide entry(ies) with IDs: {failed_entries}"
            )
        else:
            logger.info("Evaluation completed with 0 failed entries.")

        return failed_entries, run_identifier

    with step_logger(
        "evaluation",
        run_identifier,
        enabled=_is_logging_active("evaluation", log_to_file),
    ):
        if session is not None:
            return _evaluate(session)
        init_db()
        with get_session_context() as s:
            return _evaluate(s)


def run_visualization(
    operations: Union[
        VisualizationOperation,
        str,
        Sequence[Union[VisualizationOperation, str]],
    ],
    model: Union[Type[SQLModel], str],
    *,
    session: Optional[Session] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save: bool = True,
    show: bool = False,
    file_format: str = "png",
    dpi: int = 150,
    limit: Optional[int] = None,
    offset: int = 0,
    plot_kwargs: Optional[Dict[str, Any]] = None,
    viz_run_identifier: Optional[int] = None,
    log_to_file: Optional[bool] = None,
    **kwargs: Any,
) -> tuple[Dict[VisualizationOperation, VisualizationResult], int]:
    """Run visualization as a pipeline step for any supported DB model and filters."""
    if viz_run_identifier is None:
        viz_run_identifier = int(time.time())

    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else get_project_root() / "data" / "diagrams" / str(viz_run_identifier)
    )

    def _visualize(s: Session):
        results = visualize(
            operations=operations,
            model=model,
            session=s,
            limit=limit,
            offset=offset,
            output_dir=target_dir,
            save=save,
            show=show,
            file_format=file_format,
            dpi=dpi,
            plot_kwargs=plot_kwargs,
            **kwargs,
        )
        return results, viz_run_identifier

    with step_logger(
        "visualization",
        viz_run_identifier,
        enabled=_is_logging_active("visualization", log_to_file),
    ):
        if session is not None:
            return _visualize(session)
        init_db()
        with get_session_context() as s:
            return _visualize(s)


def run_audit_adjusted_benchmark(
    llm_run_identifier: int,
    *,
    manual_run_identifier: int = 0,
    audit_run_identifier: Optional[int] = None,
    pmids: Optional[Sequence[str]] = None,
    run_audit_if_missing: bool = True,
    force_reaudit: bool = False,
    include_unmatched_manual: bool = True,
    min_confidence: float = 0.8,
    prefer_human_verdict: bool = True,
    uncurated_llm_handling: Literal[
        "exclude_from_fp", "promote_to_ground_truth"
    ] = "exclude_from_fp",
    include_peptideminer_protocol: bool = True,
    min_similarity: float = 0.1,
    synthetic_sampling: bool = False,
    synthetic_config: Optional[SyntheticSamplingConfig] = None,
    content_format: Optional[str] = None,
    grobid_url: Optional[str] = None,
    pdf_backend: str = "grobid",
    provider: str = "google_genai",
    model_name: str = "gemini-3.5-flash-lite",
    base_url: Optional[str] = None,
    max_unmatched_per_pmid: Optional[int] = 10,
    export_audit_markdown_path: Optional[Union[str, Path]] = None,
    export_audit_csv_path: Optional[Union[str, Path]] = None,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    max_concurrency: int = 8,
    judge: Optional[AuditJudge] = None,
    log_to_file: Optional[bool] = None,
    session: Optional[Session] = None,
) -> AuditAdjustedBenchmarkReport:
    """Optionally audit disagreements against golden dataset and compute audit-adjusted metrics.

    Existing audits are reused only if they come from the same adjudicator model (``judge`` or
    ``model_name``); the latest such audit run is scored. Another judge makes a new audit run.
    """
    judge_model = judge.model_name if judge is not None else model_name

    def _run(s: Session) -> AuditAdjustedBenchmarkReport:
        resolved_audit_id = audit_run_identifier

        check_stmt = (
            select(GoldenDisagreementAudit.audit_run_identifier)
            .where(GoldenDisagreementAudit.llm_run_identifier == llm_run_identifier)
            .where(GoldenDisagreementAudit.adjudicator_model == judge_model)
            .order_by(GoldenDisagreementAudit.audit_run_identifier.desc())  # type: ignore[attr-defined]
        )
        if audit_run_identifier is not None:
            check_stmt = check_stmt.where(
                GoldenDisagreementAudit.audit_run_identifier == audit_run_identifier
            )
        if pmids is not None:
            check_stmt = check_stmt.where(
                GoldenDisagreementAudit.pmid.in_(list(pmids))  # type: ignore[union-attr]
            )
        existing_audit_id = s.exec(check_stmt).first()
        has_existing = existing_audit_id is not None
        if has_existing and not force_reaudit and resolved_audit_id is None:
            resolved_audit_id = existing_audit_id

        if force_reaudit or (run_audit_if_missing and not has_existing):
            audits, _ = audit_run_against_golden(
                llm_run_identifier=llm_run_identifier,
                manual_run_identifier=manual_run_identifier,
                pmids=pmids,
                content_format=content_format,
                grobid_url=grobid_url,
                pdf_backend=pdf_backend,
                provider=provider,
                model_name=model_name,
                base_url=base_url,
                include_unmatched_llm=True,
                include_unmatched_manual=include_unmatched_manual,
                max_unmatched_per_pmid=max_unmatched_per_pmid,
                min_similarity=min_similarity,
                save=True,
                audit_run_identifier=audit_run_identifier,
                export_markdown_path=export_audit_markdown_path,
                export_csv_path=export_audit_csv_path,
                max_retries=max_retries,
                retry_delay=retry_delay,
                max_concurrency=max_concurrency,
                judge=judge,
                session=s,
            )
            if audits and resolved_audit_id is None:
                resolved_audit_id = audits[0].audit_run_identifier

        report = benchmark_run_with_audit(
            llm_run_identifier=llm_run_identifier,
            audit_run_identifier=resolved_audit_id,
            manual_run_identifier=manual_run_identifier,
            pmids=pmids,
            min_confidence=min_confidence,
            prefer_human_verdict=prefer_human_verdict,
            uncurated_llm_handling=uncurated_llm_handling,
            include_peptideminer_protocol=include_peptideminer_protocol,
            min_similarity=min_similarity,
            synthetic_sampling=synthetic_sampling,
            synthetic_config=synthetic_config,
            session=s,
        )
        logger.info("\n" + report.format_report())
        return report

    with step_logger(
        "audit_benchmark",
        llm_run_identifier,
        enabled=_is_logging_active("audit_benchmark", log_to_file),
    ):
        if session is not None:
            return _run(session)
        init_db()
        with get_session_context() as s:
            return _run(s)


# Not removing this for development/testing purposes
if __name__ == "__main__":
    from peptide_extractor.env import load_env
    import os

    load_env()

    # Variable to enable storing logs in docs/logs/[step]/{run_identifier}.log
    # Set this to True to automatically store step logs in files.
    log_to_file = True
    LOG_TO_FILE = log_to_file

    log_level = logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )

    ncbi_api_key = os.getenv("NCBI_API_KEY")

    scopus_api_key = os.getenv("SCOPUS_API_KEY")

    open_alex_api_key = os.getenv("OPEN_ALEX_API_KEY")

    ncbi_provider = NCBIProvider(api_key=ncbi_api_key, batch_size=100)

    open_alex_provider = OpenAlexProvider(api_key=open_alex_api_key)

    # upload sapdb/peptideminer manually downloded pdfs to azure
    # result = ingest_manual_pdfs(
    #    pdf_dir="manual_pdfs",
    #    skip_existing_content=True,
    #    cache_locally=True,
    # )
    #
    # print(result)
    #
    ##
    # paper_content = get_paper_content_by_paper_id(9)
    # fulltext = to_extraction_ready_string(paper_content.get_content(), format="pdf")
    # print(fulltext)

    #

    # 1. Run query search

    # retrive_ncbi_by_query(ncbi_provider, db="pmc", query_list=NCBI_SEARCH_QUERIES_V3)

    # 2. Deduplicate by doi (+ normalize doi and remove empty)

    # removed = deduplicate_by_doi()

    # print(f"Removed {removed} papers with duplicate doi")

    # 3. Find abstracts by doi

    # find_abstracts_by_doi(open_alex_api_key)

    # 4. Remove papers with empty abstract or title

    # removed = remove_empty_abstract_title_papers()

    # print(f"Removed {removed} papers with empty abstract or title")

    # 5. Run relevance screening

    # start_time = time.time()
    ##
    ###
    ##
    #### doing relevance in batches
    # from peptide_extractor.scratchpad import papers_to_relevance_check
    ##
    # success, fails, identifier = run_bulk_relevance_screening(
    #    "llama3.2:3b",
    #    "ollama",
    #    delay_seconds=1,
    #    batch_size=1,
    #    id=papers_to_relevance_check,
    # )
    #
    ##
    #
    ###success, fails, identifier = run_bulk_relevance_screening("llama4:16x17b", "ollama", delay_seconds=1, batch_size=10, id=9533, limit=5000, offset=0)
    ##
    ##
    #
    ## success, fails, identifier = run_bulk_relevance_screening("gemini-3.5-flash-lite", "google", delay_seconds=4, batch_size=10, search_query=NCBI_SEARCH_QUERIES_V3, limit=5000, offset=5000)
    #
    ##
    ## success, fails, identifier = run_bulk_relevance_screening("gemini-3.1-flash-lite", "google", delay_seconds=4, batch_size=10, search_query=papers_with_relevance_conflict, limit=400, offset=0)
    #
    # end_time = time.time()
    ##
    # print(
    #   f"Relevance Success: {success}, Fails: {fails}, Identifier: {identifier}, Time: {end_time - start_time}"
    # )
    # exit(0)
    # 6. Fetch fulltexts

    # from peptide_extractor.scratchpad import papers_to_extract_2

    # 7. Run extraction

    # papers_with_content = [p.paper_id for p in get_records(PaperContent)]
    # papers_with_extraction = [p.paper_id for p in get_records(PeptideEntry)]
    # relevant_papers_without_extraction = [
    #    p.id
    #    for p in get_paper_metadatas(dataset_subset=DatasetSubset.SCRAPED)
    #    if p.id not in papers_with_extraction
    #    and p.id in papers_with_content
    #    and p.status == PaperStatus.USABLE
    # ]
    #

    ## print(len(papers_with_extraction))
    # print(len(relevant_papers_without_extraction))
    #
    # start_time = time.time()
    #
    # fails, identifier = run_peptide_extraction(
    #    provider="google",
    #    model_name="gemini-3.5-flash-lite",
    #    delay_seconds=4,
    #    id=sap_db,
    # )
    #
    # end_time = time.time()
    # print(
    #    f"Extraction failed for papers with IDs: {fails}, Identifier: {identifier}, Time: {end_time - start_time}"
    # )
    #
    ## 8. Run evaluation
    #
    # start_time = time.time()

    # fails, identifier = run_evaluation(run_identifier=123)

    # end_time = time.time()

    # print(f"Evaluation failed for papers with IDs: {fails}, Identifier: {identifier}, Time: {end_time - start_time}")

    # fails, identifier = run_peptide_extraction(
    #    save=True,
    #    provider="google_genai",
    #    model_name="gemini-3.5-flash-lite",
    #    pass_pdf_directly=True,
    #    id=9,
    # )
    # print(
    #    f"Extraction failed for papers with IDs: {fails}, Run identifier: {identifier}"
    # )

    # golden_papers_ids = [r.paper_id for r in get_records(PeptideEntry, run_identifier=0)]

    # print(f"Evaluation failed for papers with IDs: {fails}, Identifier: {identifier}, Time: {end_time - start_time}")

    # fails, identifier = run_peptide_extraction(
    #    save=True,
    #    provider="google_genai",
    #    model_name="gemini-3.5-flash-lite",
    #    pass_pdf_directly=True,
    #    id=9,
    # )
    # print(
    #    f"Extraction failed for papers with IDs: {fails}, Run identifier: {identifier}"
    # )

    # golden_papers_ids = [r.paper_id for r in get_records(PeptideEntry, run_identifier=0)]

    # Compare on 71/75 golden dataset papers

    # method: direct pdf
    # fails, identifier = run_peptide_extraction(
    #    provider="google",
    #    model_name="gemini-3.5-flash-lite",
    #    delay_seconds=4,
    #    tables_as_images=True,
    #    factored_extraction=True,
    #    pass_pdf_directly=True,
    #    # table_provider="ollama",
    #    # table_model_name="gemma4:26b",
    #    table_provider="google",
    #    table_model_name="gemini-3.5-flash-lite",
    #    content_format="pdf",
    #    id=subset,
    # )
    # print(f"Fails: {fails}, Run identifier: {identifier}")

    #from peptide_extractor.golden_benchmark import (
    #    DEV_BENCHMARK_PMIDS,
    #    benchmark_run_against_golden,
    #)
#
    ##
    #fails, identifier = run_peptide_extraction(
    #    provider="google",
    #    model_name="gemini-3.5-flash-lite",
    #    delay_seconds=4,
    #    # factored_extraction=True,
    #    agentic=True,
    #    tables_as_images=True,
    #    images_as_images=True,
    #    table_provider="google",
    #    table_model_name="gemini-3.5-flash-lite",
    #    max_refinement_rounds=2,
    #    pmid=DEV_BENCHMARK_PMIDS,
    #)
    #print(f"Fails: {fails}, Run identifier: {identifier}")
    #print(
    #    benchmark_run_against_golden(
    #        llm_run_identifier=identifier, pmids=DEV_BENCHMARK_PMIDS
    #    ).format_report()
    #)
#
    # audits, report_md = audit_run_against_golden(
    #    llm_run_identifier=1795688610,
    #    pmids=DEV_BENCHMARK_PMIDS,
    #    export_markdown_path="docs/audit_report_v3.md",
    #    export_csv_path="docs/audit_report_v3.csv",
    # )

    # res = ingest_manual_pdfs(
    #    pdf_dir="manual_pdfs",
    #    skip_existing_content=True,
    #    cache_locally=True,
    # )
    # print(res)

    # Direct PDF only (non-agentic) extraction on the 23 PeptideMiner test papers (already run -> 1795731217):
    # fails, identifier = run_peptide_extraction(
    #     provider="google",
    #     model_name="gemini-3.5-flash-lite",
    #     delay_seconds=4,
    #     pass_pdf_directly=True,
    #     agentic=False,
    #     content_format="pdf",
    #     max_retries=2,
    #     retry_delay=5.0,
    #     pmid=PEPTIDEMINER_TEST_PMIDS,
    # )
    # print(f"Fails: {fails}, Run identifier: {identifier}")

    # # 1. Run one new extraction on the 23 PeptideMiner test papers
    # if RUN_NEW_EXTRACTION:
    start_time = time.time()
    fails, new_run_id = run_peptide_extraction(
        provider="google",
        model_name="gemini-3.5-flash-lite",
        delay_seconds=4,
        agentic=True,
        hybrid_protocol=True,
        tables_as_images=True,
        images_as_images=True,
        table_provider="google",
        table_model_name="gemini-3.5-flash-lite",
        max_refinement_rounds=2,
        max_retries=2,
        retry_delay=5.0,
        pmid=[19705843],
    )
    print(
        f"\nNew extraction finished in {time.time() - start_time:.1f}s | "
        f"run_id={new_run_id} | failed_paper_ids={fails}"
    )
    #     benchmark_runs[new_run_id] = NEW_RUN_LABEL
    #     target_per_paper_run_id = new_run_id
    #
    # 2. Audit (only if missing in DB) & compute Audit-Adjusted benchmarks
    
    #adj_reports_exclude: dict[int, AuditAdjustedBenchmarkReport] = {}
    #
    #for run_id, run_label in benchmark_runs.items():
    #print(f"\n=== Audit-Adjusted Benchmark (exclude_from_fp): {run_label} ({run_id}) ===")
    adj_report = run_audit_adjusted_benchmark(
        llm_run_identifier=new_run_id,
        pmids=[19705843],
        include_unmatched_manual=True,
        max_retries=2,
        retry_delay=4.0,
        max_concurrency=8,
        uncurated_llm_handling="exclude_from_fp",
    )
    #adj_reports_exclude[run_id] = adj_report
    print(adj_report.format_report())

    from peptide_extractor.golden_benchmark import PEPTIDEMINER_TEST_PMIDS, diagnose_run_per_pmid

    _, per_pmid_table = diagnose_run_per_pmid(
        llm_run_identifier=new_run_id,
        pmids=[19705843],
        synthetic_sampling=False,
        apply_assumptions=True,
        apply_audit_adjustments=True,
    )
    
    print(f"\n=== Per-Paper Diagnostics (RAW) — Run 1796289257 ===")
    print(per_pmid_table)
