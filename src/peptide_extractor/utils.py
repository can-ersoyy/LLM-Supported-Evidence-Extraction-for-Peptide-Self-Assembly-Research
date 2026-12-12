from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

from sqlmodel import select
from sqlmodel import Session
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Callable, Optional, TypeVar
import requests

T = TypeVar("T")


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    """Clean and normalize a DOI string according to ISO 26324 standards.

    - Strips whitespace
    - Converts to lowercase
    - Removes 'https://doi.org/', 'http://dx.doi.org/', and 'doi:' prefixes
    """
    if not doi:
        return None
    cleaned = doi.strip().lower()
    cleaned = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", cleaned).strip()
    return cleaned if cleaned else None


def doi_to_filename(doi: Optional[str]) -> Optional[str]:
    """replaces / -> _ and . -> _ to make it a valid filename (for blob storage usage)"""
    clean_doi = normalize_doi(doi)  # first normalize just in case
    if not clean_doi:
        return None
    clean_doi = clean_doi.replace("/", "_").replace(".", "_")
    return clean_doi


def normalize_database_dois(session: Optional[Session] = None) -> int:
    """Normalizes all existing DOIs in the database to lowercase, prefix-free format."""
    from peptide_extractor.db.database import get_session_context
    from peptide_extractor.db.paper_metadata import PaperMetadata

    def _normalize(s: Session) -> int:
        papers = s.exec(
            select(PaperMetadata).where(PaperMetadata.doi.is_not(None))
        ).all()
        updated_count = 0
        for paper in papers:
            norm = normalize_doi(paper.doi)
            if norm != paper.doi:
                paper.doi = norm
                s.add(paper)
                updated_count += 1
        s.commit()
        return updated_count

    if session is not None:
        return _normalize(session)
    with get_session_context() as s:
        return _normalize(s)


def get_utc_now():
    return datetime.now(timezone.utc)


def get_pmcid_from_pmid(api_key: str, pmid: str) -> str | None:
    """Find corresponding PMCID for a given PMID using ELink."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    params = {
        "dbfrom": "pubmed",
        "db": "pmc",
        "linkname": "pubmed_pmc",  # Ensures NCBI only returns direct PMC article matches
        "id": pmid,
        "cmd": "neighbor",
        "retmode": "json",
        "tool": "evidence_extractor",
        "api_key": api_key,
    }

    try:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return None
    finally:
        time.sleep(0.1)

    try:
        linksets = data.get("linksets", [])
        if not linksets:
            return None

        for linksetdb in linksets[0].get("linksetdbs", []):
            if linksetdb.get("linkname") == "pubmed_pmc":
                links = linksetdb.get("links", [])
                if links:
                    pmc_numeric_id = str(links[0])
                    # Ensure standard "PMC" prefix if not already present
                    return (
                        pmc_numeric_id
                        if pmc_numeric_id.startswith("PMC")
                        else f"PMC{pmc_numeric_id}"
                    )
        return None
    except (KeyError, IndexError):
        return None


IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
IDCONV_MAX_IDS = 200  # the ID Converter accepts at most 200 IDs per request


def convert_pmc_to_pmid_batch(
    email: Optional[str], pmc_ids: list[str], api_key: Optional[str] = None
) -> dict[str, dict]:
    """Converts PMC IDs to PMIDs and DOIs using the NCBI ID Converter API.

    Returns ``{pmcid: {"pmid", "doi", "pmcid"}}`` for every requested ID; IDs the
    service does not know map to ``None`` values. Call with keyword arguments.
    """
    if isinstance(pmc_ids, str):
        raise TypeError("pmc_ids must be a list of IDs, not a string")
    if not pmc_ids:
        return {}

    formatted_ids = [
        f"PMC{i}" if not str(i).startswith("PMC") else str(i) for i in pmc_ids
    ]  # normally should already receive formatted but just in case

    results: dict[str, dict] = {
        pid: {"pmid": None, "doi": None, "pmcid": None} for pid in formatted_ids
    }

    for start in range(0, len(formatted_ids), IDCONV_MAX_IDS):
        chunk = formatted_ids[start : start + IDCONV_MAX_IDS]
        params = {
            "ids": ",".join(chunk),
            "format": "json",
            "tool": "evidence_extractor",
        }
        if email:
            params["email"] = email
        if api_key:
            params["api_key"] = api_key

        resp = requests.get(IDCONV_URL, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        time.sleep(0.1)

        for record in data.get("records", []):
            req_id = record.get("requested-id")
            if req_id in results:
                results[req_id] = {
                    key: (str(record[key]) if record.get(key) else None)
                    for key in ("pmid", "doi", "pmcid")
                }

    return results


def get_body_from_jats_xml(xml_text: str) -> str:
    """Extract and normalize the text content of the <body> tag from JATS XML text."""
    if not xml_text:
        return ""

    try:
        root = ET.fromstring(
            xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text
        )
        body = root.find(".//body")
        if body is not None:
            return " ".join(" ".join(body.itertext()).split())
        return ""
    except (ET.ParseError, Exception):
        logger.info("There is an error with the format of this xml string.")
        return ""


def to_uppercase(text: Optional[str]) -> Optional[str]:
    """Convert text to uppercase. Returns None if text is empty or None."""
    if not text:
        return None
    cleaned = text.strip()
    return cleaned.upper() if cleaned else None


def to_lowercase(text: Optional[str]) -> Optional[str]:
    """Convert text to lowercase. Returns None if text is empty or None."""
    if not text:
        return None
    cleaned = text.strip()
    return cleaned.lower() if cleaned else None


_TRANSIENT_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_ERROR_MARKERS = (
    "429",
    "rate limit",
    "ratelimit",
    "resource exhausted",
    "too many requests",
    "500",
    "502",
    "503",
    "504",
    "service unavailable",
    "temporarily unavailable",
    "overloaded",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "connection refused",
    "remote end closed",
)


def is_external_api_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a transient external/API error.

    Schema/validation errors (e.g. Pydantic ``ValidationError``), DB errors
    (``SQLAlchemyError``), and local programming/input errors (``ValueError``,
    ``TypeError``, ``KeyError``, etc.) return False so they are never retried.
    """
    from pydantic import ValidationError
    from sqlalchemy.exc import SQLAlchemyError

    non_retryable: tuple[type[BaseException], ...] = (
        ValidationError,
        SQLAlchemyError,
        TypeError,
        KeyError,
        AttributeError,
        FileNotFoundError,
        NotImplementedError,
    )
    try:
        from langchain_core.exceptions import OutputParserException

        non_retryable = non_retryable + (OutputParserException,)
    except ImportError:
        pass

    if isinstance(exc, requests.exceptions.RequestException):
        if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
            return exc.response.status_code in _TRANSIENT_HTTP_STATUS_CODES
        return True

    if isinstance(exc, non_retryable):
        return False

    if isinstance(exc, ValueError):
        return False

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    try:
        import httpx

        if isinstance(exc, httpx.HTTPError):
            if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                return exc.response.status_code in _TRANSIENT_HTTP_STATUS_CODES
            return True
    except ImportError:
        pass

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int):
        return status_code in _TRANSIENT_HTTP_STATUS_CODES

    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_ERROR_MARKERS)


def is_malformed_output_error(exc: BaseException) -> bool:
    """Return True if ``exc`` comes from a degenerate/unparseable LLM response.

    Such responses are sampling accidents (e.g. a runaway number with thousands of
    digits that trips Python's int-string limit), so re-sampling the same call can succeed.
    """
    from pydantic import ValidationError

    try:
        from langchain_core.exceptions import OutputParserException

        if isinstance(exc, OutputParserException):
            return True
    except ImportError:
        pass
    if isinstance(exc, ValidationError):
        return True
    return isinstance(exc, ValueError) and "integer string conversion" in str(exc)


def retry_on_external_error(
    fn: Callable[..., T],
    *args,
    max_retries: int = 0,
    retry_delay: float = 2.0,
    backoff_factor: float = 2.0,
    context: str = "",
    retry_malformed_output: bool = False,
    **kwargs,
) -> T:
    """Execute ``fn(*args, **kwargs)``, retrying on transient external API errors.

    With ``retry_malformed_output=True`` degenerate LLM responses
    (see :func:`is_malformed_output_error`) are re-sampled as well.
    """
    if max_retries <= 0:
        return fn(*args, **kwargs)

    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            malformed = retry_malformed_output and is_malformed_output_error(exc)
            if attempt >= max_retries or not (malformed or is_external_api_error(exc)):
                raise
            sleep_seconds = retry_delay * (backoff_factor**attempt)
            ctx_label = f" ({context})" if context else ""
            kind = "Malformed LLM output" if malformed else "External API error"
            logger.warning(
                f"{kind}{ctx_label} on attempt {attempt + 1}/{max_retries + 1}: "
                f"{str(exc)[:300]}. Retrying in {sleep_seconds:.1f}s..."
            )
            time.sleep(sleep_seconds)
            attempt += 1

