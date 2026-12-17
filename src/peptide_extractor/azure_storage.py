"""Paper file storage for peptide_extractor: Azure Blob Storage, or local files only.

Handles uploading and downloading of full-text scientific paper XMLs and PDFs,
transparently applying gzip compression to minimize bandwidth and storage costs.

Every file is also kept in a local cache (``data/cache/<format>/<name>``), which reads check
first. Azure is optional: without ``AZURE_STORAGE_CONNECTION_STRING`` uploads are written to
that local cache only and the stored "URL" is the relative blob name (e.g. ``xml/ncbi/PMC1.xml.gz``).
"""

import logging

logger = logging.getLogger(__name__)
import gzip
import os
from pathlib import Path
from typing import Optional, Union
from urllib.parse import unquote, urlparse

from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContentSettings
from peptide_extractor.env import load_env

load_env()

DEFAULT_CONTAINER_NAME = os.getenv("AZURE_STORAGE_CONTAINER", "papers")
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cache"


def get_blob_service_client(
    connection_string: Optional[str] = None,
) -> BlobServiceClient:
    """Create and return an Azure BlobServiceClient instance."""
    conn_str = connection_string or os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if not conn_str:
        raise ValueError(
            "Azure Storage connection string is missing. "
            "Please set the AZURE_STORAGE_CONNECTION_STRING environment variable."
        )
    return BlobServiceClient.from_connection_string(conn_str)


def azure_configured(connection_string: Optional[str] = None) -> bool:
    """True if an Azure connection string is available (else files are stored locally only)."""
    return bool(connection_string or os.getenv("AZURE_STORAGE_CONNECTION_STRING"))


def _write_local(blob_name: str, raw_bytes: bytes, cache_dir: Optional[Path] = None) -> Path:
    """Store uncompressed bytes under the cache path that download_file() reads first."""
    target = (cache_dir or DEFAULT_CACHE_DIR) / blob_name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw_bytes)
    return target


def extract_blob_name(
    blob_url_or_name: str, container_name: Optional[str] = None
) -> str:
    """Extract blob name from either a full URL or a relative blob name/path.

    Blob URLs are percent-encoded (``blob_client.url`` turns ``(`` into ``%28`` and ``:`` into
    ``%3A``), so the path of a URL is decoded back to the real blob name. Plain names are
    returned as stored.
    """
    cleaned = blob_url_or_name.strip()
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        parsed = urlparse(cleaned)
        path = unquote(parsed.path).lstrip("/")
        parts = path.split("/", 1)
        return parts[1] if len(parts) > 1 else parts[0]

    target_container = container_name or DEFAULT_CONTAINER_NAME
    cleaned = cleaned.lstrip("/")
    if target_container and cleaned.startswith(f"{target_container}/"):
        cleaned = cleaned[len(target_container) + 1 :]
    return cleaned


def parse_blob_url_or_name(
    blob_url_or_name: str, container_name: Optional[str] = None
) -> tuple[str, str]:
    """Parse container name and blob name from a URL or relative path.

    Returns:
        A tuple of (container_name, blob_name).
    """
    cleaned = blob_url_or_name.strip()
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        parsed = urlparse(cleaned)
        path = unquote(parsed.path).lstrip("/")
        parts = path.split("/", 1)
        if len(parts) > 1:
            detected_container = parts[0]
            blob_name = parts[1]
            return (container_name or detected_container), blob_name
        return (container_name or DEFAULT_CONTAINER_NAME), parts[0]

    blob_name = extract_blob_name(cleaned, container_name=container_name)
    return (container_name or DEFAULT_CONTAINER_NAME), blob_name


def build_blob_name(
    identifier: str,
    format: str = "xml",
    compress: bool = True,
) -> str:
    """Construct a structured blob path: {format}/{filename}."""
    clean_id = identifier.strip().lstrip("/")

    ext = f".{format}"
    gz_ext = f".{format}.gz"
    if clean_id.endswith(gz_ext) or clean_id.endswith(ext):
        filename = clean_id
    elif clean_id.endswith(".gz"):
        filename = clean_id
    else:
        filename = f"{clean_id}{gz_ext}" if compress else f"{clean_id}{ext}"

    return f"{format}/{filename}"


def upload_file(
    content: Union[str, bytes],
    filename_or_id: str,
    format: str = "xml",
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    compress: bool = True,
    content_type: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> str:
    """Upload content to Azure Blob Storage under {format}/{filename}.

    Without Azure (no ``client`` and no AZURE_STORAGE_CONNECTION_STRING) the content is written
    uncompressed to the local cache instead, and the relative blob name is returned.

    Args:
        content: Text string or raw bytes to upload.
        filename_or_id: File name or entity ID (e.g. 'PMC12345').
        format: Content format directory (e.g. 'xml', 'pdf').
        container_name: Target Azure container name (default: from env or 'paper-xmls').
        client: Optional existing BlobServiceClient.
        compress: Whether to gzip-compress (default True for text/xml).
        content_type: MIME type (auto-detected if None).
        cache_dir: Local storage directory when Azure is not configured (default: data/cache).

    Returns:
        The URL of the uploaded blob (local mode: the relative blob name).
    """
    blob_name = build_blob_name(
        identifier=filename_or_id,
        format=format,
        compress=compress,
    )
    if isinstance(content, str):
        raw_bytes = content.encode("utf-8")
    else:
        raw_bytes = content

    if client is None and not azure_configured():
        # Same layout as files downloaded from Azure: uncompressed bytes under the blob name.
        path = _write_local(blob_name, raw_bytes, cache_dir)
        logger.debug("Azure not configured; stored %s locally at %s", blob_name, path)
        return blob_name

    blob_client_service = client or get_blob_service_client()
    target_container = container_name

    container_client = blob_client_service.get_container_client(target_container)
    try:
        container_client.create_container()
    except ResourceExistsError:
        pass

    blob_client = container_client.get_blob_client(blob_name)

    if compress:
        data_to_upload = gzip.compress(raw_bytes)
        encoding = "gzip"
    else:
        data_to_upload = raw_bytes
        encoding = None

    mime_type = content_type or (
        "application/xml"
        if format == "xml"
        else ("application/pdf" if format == "pdf" else "application/octet-stream")
    )
    content_settings = ContentSettings(
        content_type=mime_type,
        content_encoding=encoding,
    )

    blob_client.upload_blob(
        data_to_upload,
        overwrite=True,
        content_settings=content_settings,
    )

    return blob_client.url


def upload_xml(
    xml_content: str,
    doi: str,
    format: str = "xml",
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    compress: bool = True,
) -> str:
    """Compress and upload a paper XML to Azure Blob Storage under {format}/{filename}.

    Args:
        xml_content: Raw XML string content.
        doi: DOI of the paper (e.g., '10.1186/1471-2164-15-123').
        format: Format category (default: 'xml').
        container_name: Target Azure container name (default: from env or 'paper-xmls').
        client: Optional existing BlobServiceClient.
        compress: Whether to compress with gzip before uploading (default: True).

    Returns:
        The URL of the uploaded blob.
    """
    return upload_file(
        content=xml_content,
        filename_or_id=doi,
        format=format,
        container_name=container_name,
        client=client,
        compress=compress,
        content_type="application/xml",
    )


def upload_pdf(
    pdf_content: bytes,
    doi: str,
    format: str = "pdf",
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    compress: bool = False,
    content_type: str = "application/pdf",
) -> str:
    """
    Uploads a PDF file to Azure Blob Storage.
    """
    if compress:
        raise ValueError("PDFs should not be compressed")

    return upload_file(
        content=pdf_content,
        filename_or_id=doi,
        format=format,
        container_name=container_name,
        client=client,
        compress=compress,
        content_type=content_type,
    )


def download_file(
    blob_url_or_name: str,
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> bytes:
    """Download raw bytes from Azure Blob Storage or local cache.

    Args:
        blob_url_or_name: The full blob URL or the relative blob name/path.
        container_name: Azure container name (default: from env or 'paper-xmls').
        client: Optional existing BlobServiceClient.
        use_cache: If True, reads from / writes to local disk cache.
        cache_dir: Local base directory for cache (default: data/).

    Returns:
        Raw downloaded bytes.
    """
    blob_name = extract_blob_name(blob_url_or_name, container_name=container_name)
    target_cache_dir = cache_dir or DEFAULT_CACHE_DIR

    # 1. Try reading from local cache if enabled
    if use_cache:
        cached_file = target_cache_dir / blob_name
        if cached_file.exists():
            logger.info("Reading file from cache!")
            return cached_file.read_bytes()

    if client is None and not azure_configured():
        raise FileNotFoundError(
            f"Paper file '{blob_name}' is not in the local cache ({target_cache_dir}) and Azure "
            "storage is not configured (AZURE_STORAGE_CONNECTION_STRING). Re-run fetch_fulltext "
            "for this paper or copy the file there."
        )

    # 2. Download from Azure Blob Storage
    blob_client_service = client or get_blob_service_client()
    target_container = container_name or DEFAULT_CONTAINER_NAME
    container_client = blob_client_service.get_container_client(target_container)
    blob_client = container_client.get_blob_client(blob_name)

    download_stream = blob_client.download_blob()
    downloaded_bytes = download_stream.readall()

    # 3. Write to local cache if enabled
    if use_cache:
        cached_file = target_cache_dir / blob_name
        cached_file.parent.mkdir(parents=True, exist_ok=True)
        cached_file.write_bytes(downloaded_bytes)

    return downloaded_bytes


def download_pdf(
    blob_url_or_name: str,
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> bytes:
    """Download raw PDF bytes from Azure Blob Storage or local cache."""
    return download_file(
        blob_url_or_name=blob_url_or_name,
        container_name=container_name,
        client=client,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )


def download_xml(
    blob_url_or_name: str,
    container_name: Optional[str] = DEFAULT_CONTAINER_NAME,
    client: Optional[BlobServiceClient] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
    decompress: bool = False,  # added this because of the decompress behaviour where gzip files automatically get decompressed so no need to do it again
) -> str:
    """Download and decompress a paper XML from Azure Blob Storage or local cache.

    Args:
        blob_url_or_name: The full blob URL or the relative blob name/path.
        container_name: Azure container name (default: from env or 'paper-xmls').
        client: Optional existing BlobServiceClient.
        use_cache: If True, reads from / writes to local disk cache.
        cache_dir: Local base directory for cache (default: data/).

    Returns:
        Decompressed XML string.
    """
    raw_data = download_file(
        blob_url_or_name=blob_url_or_name,
        container_name=container_name,
        client=client,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    if decompress:
        return gzip.decompress(raw_data).decode("utf-8")
    return raw_data.decode("utf-8")


def delete_blob(
    blob_url_or_name: str,
    container_name: Optional[str] = None,
    client: Optional[BlobServiceClient] = None,
    missing_ok: bool = True,
    delete_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> bool:
    """Delete a blob matching the given URL or blob path from Azure Blob Storage.

    Works generically with any blob URL (e.g.
    'https://paperstorage.blob.core.windows.net/papers/xml/ncbi/PMC2791716.xml.gz')
    or relative blob name/path. Also removes the locally cached file if present.

    Args:
        blob_url_or_name: The full blob URL or the relative blob name/path.
        container_name: Azure container name (default: extracted from URL or DEFAULT_CONTAINER_NAME).
        client: Optional existing BlobServiceClient.
        missing_ok: If True, do not raise ResourceNotFoundError if blob does not exist.
        delete_cache: If True, delete matching locally cached file if it exists.
        cache_dir: Local base directory for cache (default: data/).

    Returns:
        True if the blob was deleted from Azure (local mode: from the cache), False if it was not found.
    """
    target_container, blob_name = parse_blob_url_or_name(
        blob_url_or_name, container_name=container_name
    )

    if client is None and not azure_configured():
        cached_file = (cache_dir or DEFAULT_CACHE_DIR) / blob_name
        if cached_file.exists():
            cached_file.unlink()
            return True
        if not missing_ok:
            raise FileNotFoundError(f"Paper file '{blob_name}' not found in {cached_file.parent}")
        return False

    blob_client_service = client or get_blob_service_client()
    container_client = blob_client_service.get_container_client(target_container)
    blob_client = container_client.get_blob_client(blob_name)

    deleted = False
    try:
        blob_client.delete_blob(delete_snapshots="include")
        deleted = True
    except ResourceNotFoundError:
        if not missing_ok:
            raise
        deleted = False

    if delete_cache:
        target_cache_dir = cache_dir or DEFAULT_CACHE_DIR
        cached_file = target_cache_dir / blob_name
        if cached_file.exists():
            cached_file.unlink()

    return deleted
