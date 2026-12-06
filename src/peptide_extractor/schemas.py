from typing import Optional
from pydantic import BaseModel, Field
from typing_extensions import List


class RelevanceResult(BaseModel):
    detected_clues: Optional[List[str]] = Field(
        default_factory=list,
        description="Specific experimental techniques, peptide identities, or conditions mentioned in the abstract.",
    )
    explanation: Optional[str] = Field(
        description="Justification focusing on experimental conditions mentioned or hinted upon.",
    )
    is_relevant: Optional[bool] = Field(
        description="True if experimental data is potentially reported or hinted at in the fulltext.",
    )
    confidence: Optional[float] = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )


class PerPaperResult(BaseModel):
    paper_id: int = Field(
        description="Id of the paper (received with input) sent back to match the relevance result to paper."
    )
    relevance: RelevanceResult


class BulkRelevanceResults(BaseModel):
    results: List[PerPaperResult] = Field(
        description="List of relevance results for each paper."
    )


class PeptideSearchRequest(BaseModel):
    """Typed search filters aligned with the latest PeptideEntry / PeptideLLMEntry models."""

    sequence: Optional[str] = None
    min_length: Optional[int] = Field(default=None, ge=1)
    max_length: Optional[int] = Field(default=None, ge=1)
    morphology: Optional[str] = None
    chirality: Optional[str] = None
    n_terminal: Optional[str] = None
    c_terminal: Optional[str] = None
    ph_min: Optional[float] = None
    ph_max: Optional[float] = None
    temp_min: Optional[float] = None
    temp_max: Optional[float] = None
    conc_min: Optional[float] = None
    conc_max: Optional[float] = None
    incubation_min: Optional[float] = None
    incubation_max: Optional[float] = None
    solvent: Optional[str] = None
    volume_ratio: Optional[str] = None
    peptide_conjugate_mixture: Optional[str] = None
    conjugate_partner: Optional[str] = None
    linear_cyclic: Optional[str] = None
    detection_method: Optional[str] = None
    preparation_protocol: Optional[str] = None
    evidence_span: Optional[str] = None
    has_evidence_span: Optional[bool] = None
    pmid: Optional[str] = None
    paper_id: Optional[int] = None
    database: Optional[str] = None
    extraction_mode: Optional[str] = None
    model: Optional[str] = None
    run_identifier: Optional[int] = None
    limit: int = Field(default=200, ge=1, le=5000)
    offset: int = Field(default=0, ge=0)


class PaperSearchRequest(BaseModel):
    """Typed search filters aligned with PaperMetadata."""

    query: Optional[str] = None
    status: Optional[str] = None
    dataset_subset: Optional[str] = None
    provider: Optional[str] = None
    is_open_access: Optional[bool] = None
    source_databases: Optional[str] = None
    run_identifier: Optional[int] = None
    limit: int = Field(default=100, ge=1, le=5000)
    offset: int = Field(default=0, ge=0)


class ConditionPhaseRequest(BaseModel):
    """Typed filter payload for condition phase exploration."""

    sequence: Optional[str] = None
    morphology: Optional[str] = None
    chirality: Optional[str] = None
    linear_cyclic: Optional[str] = None
    extraction_mode: Optional[str] = None
    run_identifier: Optional[int] = None
    limit: int = Field(default=2000, ge=1, le=10000)


class TableFieldSchema(BaseModel):
    """Metadata describing a single field on a SQLModel table."""

    name: str
    field_type: str
    nullable: bool = True
    enum_values: List[str] = Field(default_factory=list)
    description: Optional[str] = None


class TableSchemaResponse(BaseModel):
    """Schema introspection response for a SQLModel table."""

    table: str
    model_name: str
    fields: List[TableFieldSchema] = Field(default_factory=list)

