import logging

logger = logging.getLogger(__name__)
from peptide_extractor.utils import convert_pmc_to_pmid_batch
from peptide_extractor.db.raw_provider_record import save_raw_provider_record
from peptide_extractor.db.raw_provider_record import RawProviderRecord
from peptide_extractor.utils import doi_to_filename
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

import requests
import json
import os
import time

from peptide_extractor.azure_storage import upload_xml, upload_pdf
from peptide_extractor.db.paper_content import PaperContent
from peptide_extractor.db.paper_metadata import PaperMetadata, PaperStatus

import xml.etree.ElementTree as ET

# Seconds before an HTTP request is abandoned; without it a stalled server hangs the pipeline.
REQUEST_TIMEOUT = 60


def _blob_identifier(paper: PaperMetadata) -> str:
    """Blob file name for a paper: DOI, else PMCID, else row id.

    Never ``None``: a missing DOI used to crash the upload (or, with a literal
    ``None`` name, make papers overwrite each other's blob).
    """
    pmcid = str(paper.pmcid).strip() if paper.pmcid else ""
    if pmcid and not pmcid.upper().startswith("PMC"):
        pmcid = f"PMC{pmcid}"
    return doi_to_filename(paper.doi) or pmcid or f"paper_{paper.id}"


class BaseProvider(ABC):
    def __init__(self, api_key: Optional[str] = None, batch_size: int = 100):
        self.api_key = api_key
        self.batch_size = batch_size

    @abstractmethod
    def search_by_query(self, query: str, **kwargs) -> List[RawProviderRecord]:
        """Search provider using a text query string."""
        pass

    @abstractmethod
    def search_by_ids(self, id_list: List[str], **kwargs) -> List[RawProviderRecord]:
        """Search provider using a list of explicit IDs."""
        pass

    @abstractmethod
    def parse_raw_search_records(
        self, raw_records: List[RawProviderRecord]
    ) -> List[PaperMetadata]:
        """Parse a list of RawProviderRecords into PaperMetadata instances."""
        pass

    @abstractmethod
    def fetch(
        self, paper_metadatas: List[PaperMetadata], **kwargs
    ) -> List[PaperContent]:
        """Fetch full-text content for the given paper metadata instances."""
        pass


class NCBIProvider(BaseProvider):
    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    def __init__(self, api_key: Optional[str] = None, batch_size: int = 100):
        super().__init__(api_key, batch_size)

    def extract_match_count(self, response):
        obj = json.loads(response)
        return obj["esearchresult"]["count"]

    def extract_id_list(self, response):
        obj = json.loads(response)
        return obj["esearchresult"]["idlist"]

    def search_by_query(
        self, query: str, db="pubmed", max_results: Optional[int] = None
    ) -> List[RawProviderRecord]:
        """
        The usage of efetch here is to retrieve the abstract and title of the
        papers for metadata object before retrieving the fulltext. Hence db=pubmed

        ``max_results`` keeps only the first N matches (None = all of them; broad
        queries can match tens of thousands of papers).
        """

        results: list[RawProviderRecord] = []
        params = {
            "term": query,
            "retmax": 1,
            "db": db,
            "retmode": "json",
            "api_key": self.api_key,
        }

        # initial request to retrieve query match count
        try:
            response = requests.get(f"{self.BASE_URL}esearch.fcgi", params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
        except Exception as e:
            logger.info(f"Error: {e}")
            return []

        matches = int(self.extract_match_count(response.content))
        if max_results is not None and matches > max_results:
            logger.info(f"Query matches {matches} papers; keeping the first {max_results} (max_results)")
            matches = max_results
        time.sleep(0.1)

        for index_counter in range(0, matches, self.batch_size):
            try:
                params = {
                    "term": query,
                    "retmax": 1,
                    "db": db,
                    "retmode": "json",
                    "api_key": self.api_key,
                }

                params["retstart"] = index_counter
                params["retmax"] = min(self.batch_size, matches - index_counter)

                try:
                    response = requests.get(
                        f"{self.BASE_URL}esearch.fcgi", params=params, timeout=REQUEST_TIMEOUT
                    )
                    response.raise_for_status()
                    # logger.info(f"Response for batch {index_counter} retreived: {response.content}")
                except Exception as e:
                    logger.info(f"Error: {e}")
                    continue

                time.sleep(0.2)
                id_list = self.extract_id_list(response.content)
                logger.info(id_list)

                if not id_list:
                    continue

                if db == "pmc":
                    formatted_pmcids = [
                        f"PMC{i}" if not str(i).startswith("PMC") else str(i)
                        for i in id_list
                    ]
                    # since db is pmc, returned ids are pmc and need to be turned into pmid before using pubmed efetch
                    id_map = convert_pmc_to_pmid_batch(
                        email=os.getenv("NCBI_EMAIL"),
                        pmc_ids=formatted_pmcids,
                        api_key=self.api_key,
                    )

                    pmid_list = [
                        id_map[pid]["pmid"]
                        for pid in formatted_pmcids
                        if id_map.get(pid, {}).get("pmid")
                    ]

                    if not pmid_list:
                        continue

                    id_list = pmid_list

                params = {
                    "db": "pubmed",  # we always want to search here from pubmed since pmc returns fulltext and not only abstract
                    "retmode": "xml",
                    "api_key": self.api_key,
                    "id": ",".join(id_list),
                }

                try:
                    fetch_res = requests.get(
                        f"{self.BASE_URL}efetch.fcgi", params=params, timeout=REQUEST_TIMEOUT
                    )
                    fetch_res.raise_for_status()
                except Exception as e:
                    logger.info(f"Error: {e}")
                    continue

                time.sleep(0.2)
                root = ET.fromstring(fetch_res.content)

                for article_elem in root:
                    xml_str = ET.tostring(article_elem, encoding="unicode")
                    record = RawProviderRecord(
                        provider="ncbi", search_query=query, raw_data={"xml": xml_str}
                    )
                    # we need to save the record to the database as a backup for long tasks
                    save_raw_provider_record(record)
                    results.append(record)

            except Exception as e:
                logger.info(
                    f"Error processing batch {index_counter}: {e}. Skipping it."
                )
                continue

        return results

    def search_by_ids(
        self,
        id_list: List[str],
        db: str = "pubmed",
        search_query: str = "id_list_search",
    ) -> List[RawProviderRecord]:
        results: list[RawProviderRecord] = []
        num_records = len(id_list)

        for i in range(0, num_records, self.batch_size):
            batch = id_list[i : i + self.batch_size]
            cleaned_batch = [str(x).strip() for x in batch if str(x).strip()]
            if not cleaned_batch:
                continue

            params = {
                "db": db,
                "retmode": "xml",
                "api_key": self.api_key,
                "id": ",".join(cleaned_batch),
            }

            fetch_res = requests.get(f"{self.BASE_URL}efetch.fcgi", params=params, timeout=REQUEST_TIMEOUT)
            fetch_res.raise_for_status()
            time.sleep(0.2)

            root = ET.fromstring(fetch_res.content)
            for article_elem in root:
                xml_str = ET.tostring(article_elem, encoding="unicode")
                record = RawProviderRecord(
                    provider=db,
                    search_query=search_query,
                    raw_data={"xml": xml_str},
                )
                results.append(record)

        return results

    def _parse_xml(self, xml_content: str | ET.Element) -> dict:
        """Parse an article XML element or XML string to extract metadata, abstract, and IDs."""
        if isinstance(xml_content, str):
            elem = ET.fromstring(xml_content)
        else:
            elem = xml_content

        # 1. Title
        title_node = elem.find(".//MedlineCitation/Article/ArticleTitle")
        if title_node is None:
            # Explicit None checks: an Element without children is falsy, so `a or b` drops a found title.
            title_node = elem.find(".//ArticleTitle")
            if title_node is None:
                title_node = elem.find(".//title-group/article-title")
        title = "".join(title_node.itertext()).strip() if title_node is not None else ""
        title = " ".join(title.split())

        # 2. Abstract (supports structured abstracts with Label attributes and handles nested tags)
        abstract_nodes = (
            elem.findall(".//AbstractText")
            or elem.findall(".//abstract/p")
            or elem.findall(".//abstract/sec")
        )
        abstract_parts = []
        for node in abstract_nodes:
            label = node.get("Label")
            text = "".join(node.itertext()).strip()
            if label and text:
                abstract_parts.append(f"{label}: {text}")
            elif text:
                abstract_parts.append(text)
        abstract = "\n\n".join(abstract_parts)

        # 3. Identifiers
        id_map = {}
        for aid in elem.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = aid.get("IdType")
            if id_type and aid.text:
                id_map[id_type.lower()] = aid.text.strip()

        # PMC XML article-id fallback
        for aid in elem.findall(".//article-id"):
            id_type = aid.get("pub-id-type")
            if id_type and aid.text:
                id_map[id_type.lower()] = aid.text.strip()

        pmid = (
            elem.findtext(".//MedlineCitation/PMID")
            or id_map.get("pubmed")
            or id_map.get("pmid")
        )
        doi = id_map.get("doi")
        pmcid = id_map.get("pmc") or id_map.get("pmcid")
        if pmcid:
            pmcid = pmcid.replace("pmc-id:", "").replace(";", "").strip()
            if not pmcid.upper().startswith("PMC"):
                pmcid = f"PMC{pmcid}"

        return {
            "title": title,
            "abstract": abstract,
            "pmid": pmid.strip() if pmid else None,
            "doi": doi.strip() if doi else None,
            "pmcid": pmcid,
        }

    def parse_raw_search_records(
        self, raw_records: List[RawProviderRecord]
    ) -> List[PaperMetadata]:
        paper_metadatas: List[PaperMetadata] = []

        for raw_record in raw_records:
            if "xml" in raw_record.raw_data:
                parsed = self._parse_xml(raw_record.raw_data["xml"])
                doi = parsed.get("doi")
                pmid = parsed.get("pmid")
                pmcid = parsed.get("pmcid")
                title = parsed.get("title", "")
                abstract = parsed.get("abstract", "")
            else:
                raw_json = raw_record.raw_data
                id_map = {
                    item.get("idtype"): item.get("value")
                    for item in raw_json.get("articleids", [])
                    if "idtype" in item
                }
                doi = id_map.get("doi")
                pmid = id_map.get("pmid") or id_map.get("pubmed")
                pmcid = id_map.get("pmc") or id_map.get("pmcid")
                if pmcid:
                    pmcid = pmcid.replace("pmc-id:", "").replace(";", "").strip()
                    if not pmcid.upper().startswith("PMC"):
                        pmcid = f"PMC{pmcid}"
                title = raw_json.get("title", "")
                abstract = raw_json.get("abstract", "")

            # Determine open access status:
            # - If PMCID is present, full text is deposited in PMC and freely accessible.
            # - Alternatively, check if the record originated from an explicit free/open access search query.
            is_open_access = bool(pmcid) or any(
                term in (raw_record.search_query or "").lower()
                for term in ['"free full text"', '"open access"']
            )

            paper_metadata = PaperMetadata(
                doi=doi,
                pmid=pmid,
                pmcid=pmcid,
                title=title,
                abstract=abstract,
                status=PaperStatus.NOT_PROCESSED,
                is_open_access=is_open_access,
                search_query=raw_record.search_query,
                provider="ncbi",
            )

            paper_metadatas.append(paper_metadata)

        return paper_metadatas

    @staticmethod
    def _normalize_pmcid(pmcid: Optional[str]) -> Optional[str]:
        if not pmcid or not str(pmcid).strip():
            return None
        cleaned = str(pmcid).strip()
        if not cleaned.upper().startswith("PMC"):
            cleaned = f"PMC{cleaned}"
        return cleaned

    @staticmethod
    def _is_pdf_response(response: requests.Response) -> bool:
        content_type = str(response.headers.get("Content-Type", "")).lower()
        return bool(response.content) and (
            response.content.lstrip().startswith(b"%PDF")
            or "application/pdf" in content_type
        )

    def _download_pmc_pdf(self, pmcid: str) -> Optional[Tuple[bytes, str]]:
        """Attempt to download a PDF for a PMCID from PMC Open Data S3 or PMC web."""
        candidate_urls = [
            f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{pmcid}.1.pdf",
            f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/",
        ]
        headers = {
            "User-Agent": "peptide-extractor/1.0 (https://github.com/peptide-extractor)"
        }
        for url in candidate_urls:
            try:
                response = requests.get(url, headers=headers, timeout=30)
                time.sleep(0.2)
                if response.status_code == 200 and self._is_pdf_response(response):
                    return response.content, url
            except requests.RequestException as e:
                logger.debug(f"PDF fetch attempt failed for {pmcid} at {url}: {e}")
        return None

    def _fetch_pdfs(
        self, paper_metadatas: Sequence[PaperMetadata], db: str = "pmc"
    ) -> Tuple[List[PaperContent], List[int], List[int]]:
        succesful_paper_ids: list[int] = []
        paper_contents: List[PaperContent] = []

        for paper_metadata in paper_metadatas:
            pmcid = self._normalize_pmcid(paper_metadata.pmcid)
            if not pmcid:
                continue

            downloaded = self._download_pmc_pdf(pmcid)
            if not downloaded:
                logger.info(
                    f"Failed to download PDF from PMC for paper {paper_metadata.id} ({pmcid})"
                )
                continue

            pdf_bytes, pdf_url = downloaded
            blob_url = upload_pdf(
                pdf_content=pdf_bytes,
                doi=_blob_identifier(paper_metadata),
            )
            paper_content = PaperContent(
                paper_id=paper_metadata.id,
                paper=paper_metadata,
                blob_url=blob_url,
                pdf_url=pdf_url,
                format="pdf",
                source=db,
            )
            paper_contents.append(paper_content)
            succesful_paper_ids.append(paper_metadata.id)

        failed_paper_ids = [
            paper.id for paper in paper_metadatas if paper.id not in succesful_paper_ids
        ]
        return paper_contents, succesful_paper_ids, failed_paper_ids

    def fetch(
        self,
        paper_metadatas: Sequence[PaperMetadata],
        db="pmc",
        batch_size=10,
        format: str = "xml",
    ) -> Tuple[List[PaperContent], List[int], List[int]]:
        normalized_format = format.lower().strip()
        if normalized_format == "pdf":
            return self._fetch_pdfs(paper_metadatas, db=db)
        if normalized_format != "xml":
            raise ValueError(
                f"Unsupported format '{format}' for NCBIProvider.fetch. Expected 'xml' or 'pdf'."
            )

        num_records = len(paper_metadatas)
        pmcid_list = [paper.pmcid for paper in paper_metadatas]

        succesful_paper_ids: list[int] = []
        failed_paper_ids: list[int] = []
        paper_contents: List[PaperContent] = []

        for i in range(0, num_records, batch_size):
            batch_pmcids = pmcid_list[i : i + batch_size]
            valid_pmcids = [
                str(x).strip() for x in batch_pmcids if x and str(x).strip()
            ]
            if not valid_pmcids:
                continue

            params = {
                "db": db,
                "retmode": "xml",
                "api_key": self.api_key,
                "id": ",".join(valid_pmcids),
            }

            response = requests.get(f"{self.BASE_URL}efetch.fcgi", params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            time.sleep(0.2)

            root = ET.fromstring(response.content)
            logger.info("inside")

            for article_elem in root.findall("article"):
                body = article_elem.find("body")
                if body is not None:
                    pmcid_node = article_elem.find(
                        ".//front/article-meta/article-id[@pub-id-type='pmcid']"
                    )
                    pmcid_text = (
                        pmcid_node.text.strip()
                        if pmcid_node is not None and pmcid_node.text
                        else None
                    )
                    if pmcid_text and not pmcid_text.upper().startswith("PMC"):
                        pmcid_text = f"PMC{pmcid_text}"

                    paper_metadata = next(
                        (
                            p
                            for p in paper_metadatas[i : i + batch_size]
                            if p.pmcid == pmcid_text
                        ),
                        None,
                    )
                    if paper_metadata:
                        xml_str = ET.tostring(article_elem, encoding="unicode")
                        blob_url = upload_xml(
                            xml_content=xml_str,
                            doi=_blob_identifier(paper_metadata),
                            format="xml",
                        )
                        paper_content = PaperContent(
                            paper_id=paper_metadata.id,
                            paper=paper_metadata,
                            blob_url=blob_url,
                            format="xml",
                            source=db,
                        )
                        paper_contents.append(paper_content)
                        succesful_paper_ids.append(paper_metadata.id)

        failed_paper_ids = [
            paper.id for paper in paper_metadatas if paper.id not in succesful_paper_ids
        ]

        return paper_contents, succesful_paper_ids, failed_paper_ids


class ScopusProvider(BaseProvider):
    BASE_URL = "https://api.elsevier.com/content/search/scopus"

    def __init__(self, api_key: Optional[str] = None, batch_size: int = 25):
        super().__init__(api_key, batch_size)

    def search_by_query(self, query):

        results: List[RawProviderRecord] = []

        params = {
            "query": query,
            "apiKey": self.api_key,
            "contentType": "json",
            "start": 0,
            "count": self.batch_size,
        }

        response = requests.get(self.BASE_URL, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        time.sleep(0.2)

        data = response.json()
        count = data.get("search-results", {}).get("opensearch:totalResults", 0)

        for page_number in range(0, int(count), self.batch_size):
            logger.info(
                f"receving the {page_number}th to {page_number + self.batch_size} results"
            )
            params["start"] = page_number
            response = requests.get(self.BASE_URL, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            time.sleep(0.2)
            data = response.json()

            items = data.get("search-results", {}).get("entry", [])

            for item in items:
                results.append(
                    RawProviderRecord(
                        provider="scopus", search_query=query, raw_data=item
                    )
                )

        return results

    def search_by_ids():
        pass

    def parse_raw_search_records(
        self, raw_records: List[RawProviderRecord]
    ) -> List[PaperMetadata]:
        paper_metadatas = []

        for raw_record in raw_records:
            data = raw_record.raw_data

            doi = data.get("prism:doi", "")
            pmid = data.get("pubmed-id", "")
            title = data.get("dc:title", "")

            paper_metadata = PaperMetadata(
                doi=doi,
                pmid=pmid,
                pmcid=None,
                title=title,
                abstract="",
                status=PaperStatus.NOT_PROCESSED,
                is_open_access=True,
                search_query=raw_record.search_query,
                provider="scopus",
            )

            paper_metadatas.append(paper_metadata)

        return paper_metadatas

    def fetch():
        pass


class SemanticScholarProvider:
    """This is not a proper provider and is intended to be used for utility functions like finding abstracts of papers."""

    def __init__(self):
        pass

    def get_abstract_by_doi(self, doi: str) -> str | None:
        BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/DOI:"

        url = f"{BASE_URL}{doi}?fields=abstract"
        response = requests.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        data = response.json()
        abstract = data.get("abstract", None)
        return None if abstract == "None" or abstract == "" else abstract


class OpenAlexProvider:
    """This is not a proper provider and is intended to be used for utility functions like finding abstracts of papers."""

    BASE_URL = "https://api.openalex.org/works/"

    def __init__(self, api_key):
        self.api_key = api_key

    def reconstruct_abstract(self, inverted_index: dict[str, list[int]] | None) -> str:
        """
        Abstract is returned as an inverted index from open alex so we need this function
        to build it as a proper text.
        """
        if inverted_index is None:
            return ""
        tokens = [
            (pos, word)
            for word, positions in inverted_index.items()
            for pos in positions
        ]

        tokens.sort(key=lambda item: item[0])
        return " ".join(word for _, word in tokens)

    def get_abstract_by_doi(self, doi: str) -> str | None:
        url = f"{self.BASE_URL}https://doi.org/{doi}?select=abstract_inverted_index"

        params = {"api_key": self.api_key}
        response = requests.get(url, params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        abstract_list = data.get("abstract_inverted_index", {})

        abstract = self.reconstruct_abstract(abstract_list)
        return None if abstract == "None" or abstract == "" else abstract

    def fetch(
        self, paper_metadata: PaperMetadata, download_pdf: bool = True
    ) -> Optional[PaperContent]:
        if not paper_metadata.doi:
            logger.info(f"OpenAlex fetch skipped for paper {paper_metadata.id}: no DOI")
            return None

        url = f"{self.BASE_URL}https://doi.org/{paper_metadata.doi}"

        params = {"api_key": self.api_key}

        data = None
        try:
            response = requests.get(url, params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            logger.info(f"Failed to retrieve paper {paper_metadata.doi}: {e}")
            return None

        # OpenAlex returns `"primary_location": null` for some works.
        primary_location = (data or {}).get("primary_location") or {}
        pdf_url = primary_location.get("pdf_url")

        if not pdf_url:
            return None

        if download_pdf:
            pdf_content = None
            try:
                response = requests.get(pdf_url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                pdf_content = response.content
            except Exception as e:
                logger.info(f"Failed to retrieve pdf {pdf_url}: {e}")
                return None

            # Publishers often answer a pdf_url with an HTML landing page or captcha;
            # storing that as a PDF breaks GROBID parsing later in extraction.
            if not pdf_content or not pdf_content.lstrip().startswith(b"%PDF"):
                logger.info(
                    f"OpenAlex pdf_url for {paper_metadata.doi} did not return a PDF "
                    f"(content-type {response.headers.get('Content-Type')!r}); skipping"
                )
                return None

            blob_url = upload_pdf(
                pdf_content=pdf_content,
                doi=_blob_identifier(paper_metadata),
            )
            paper_content = PaperContent(
                pdf_url=pdf_url,
                blob_url=blob_url,
                paper=paper_metadata,
                paper_id=paper_metadata.id,
                format="pdf",
                source="openalex",
            )
            return paper_content

        return None


"""
class EuropePMCProvider(BaseProvider):

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/"

    def __init__(self, api_key: str | None = None, batch_size: int = 100):
        super().__init__(api_key, batch_size)

    def search(self):

        results: list[RawProviderRecord] = []

        params = {
            "format": "json",
            "pageSize": self.batch_size,
            "resultType": "lite"
        }

        for key, name in peptide_lengths_dict.items():
            cursor = "*"
            query = f'({name} AND "self-assembly" AND (HAS_FT:Y) AND (OPEN_ACCESS:y)) NOT (PUB_TYPE:"Review" OR PUB_TYPE:"review-article" OR PUB_TYPE:"Systematic Review")'
            params["query"] = query

            while cursor:
                params["cursorMark"] = cursor
                response = requests.get(f"{self.BASE_URL}search", params=params, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                time.sleep(0.2)

                data = response.json()
                items = data.get("resultList", {}).get("result", [])
                next_cursor = data.get("nextCursorMark")

                if not items:
                    break

                for item in items:
                    provider_id = str(item.get("id"))
                    self.peptide_id_dict[key].append(provider_id)

                    record = RawProviderRecord(
                        provider="europe_pmc",
                        provider_id=provider_id,
                        search_query=query,
                        raw_data=item
                    )
                    results.append(record)

                if not next_cursor or next_cursor == cursor:
                    break

                cursor = next_cursor

        logger.info(f"dedup count: {len(process_duplicates_by_field(results, 'provider_id'))}")

        return results
"""
