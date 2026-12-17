from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Union
from sqlmodel import Column, Field, Relationship, SQLModel, Session, String

from peptide_extractor.db.database import get_records

if TYPE_CHECKING:
    from peptide_extractor.db.paper_metadata import PaperMetadata


class PaperContent(SQLModel, table=True):
    __tablename__: str = "paper_content"

    id: Optional[int] = Field(default=None, primary_key=True)
    paper_id: Optional[int] = Field(
        default=None, foreign_key="paper_metadata.id", index=True
    )

    source: Optional[str] = Field(default=None, description="Source of the content.")

    format: str
    blob_url: Optional[str] = Field(
        default=None,
        sa_column=Column(String, nullable=True),
        description="Azure Blob Storage URL or path to the full text content.",
    )
    pdf_url: Optional[str] = Field(
        default=None,
        description="PDF URL of the content. Should be thought of as a backup in case xml doesn't exist",
    )
    run_identifier: Optional[int] = Field(default=None, index=True)
    is_broken: Optional[bool] = Field(
        default=None,
        index=True,
        description="Result of an integrity check of the stored file: True if it is not a usable "
        "document (e.g. an HTML page or image saved as .pdf, truncated file), False if it passed, "
        "None if never checked.",
    )
    broken_reason: Optional[str] = Field(
        default=None,
        description="Why the content was marked broken (e.g. 'html page, not a PDF').",
    )

    paper: Optional["PaperMetadata"] = Relationship(back_populates="contents")

    def get_content(self, use_cache: bool = True) -> Union[str, bytes]:
        """Download and return the XML content (str) or PDF bytes from Azure Blob Storage or cache."""
        if not self.blob_url:
            raise ValueError(f"PaperContent {self.id} has no blob_url.")

        if self.format == "xml":
            from peptide_extractor.azure_storage import download_xml

            return download_xml(self.blob_url, use_cache=use_cache)
        elif self.format == "pdf":
            from peptide_extractor.azure_storage import download_pdf

            return download_pdf(self.blob_url, use_cache=use_cache)
        else:
            raise ValueError(f"Unsupported format: {self.format}")


def get_paper_contents(
    session: Optional[Session] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    **filters: Any,
) -> List[PaperContent]:
    """Retrieve PaperContent records filtered by arbitrary column values."""
    return get_records(
        PaperContent,
        session=session,
        limit=limit,
        offset=offset,
        **filters,
    )


def usable_contents(contents: Sequence[PaperContent]) -> List[PaperContent]:
    """Drop PaperContent rows marked broken (``is_broken=True``); unchecked rows are kept."""
    return [c for c in contents if not c.is_broken]


def get_paper_content_by_paper_id(
    paper_id: int,
    session: Optional[Session] = None,
    format: Optional[str] = None,
    include_broken: bool = False,
) -> Optional[PaperContent]:
    """Retrieve a PaperContent record by paper ID, optionally filtered by format.

    Rows marked ``is_broken=True`` are skipped unless ``include_broken`` is set, so a paper whose
    only content is broken counts as having no content (extraction skips it, fetching retries it).
    """
    filters: dict[str, Any] = {"paper_id": paper_id}
    if format is not None:
        filters["format"] = format
    records = get_records(PaperContent, session=session, **filters)
    if not include_broken:
        records = usable_contents(records)
    return records[0] if records else None
