"""SQLModel table registering one extraction run of an experiment (spec, code version, cost, metrics)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from sqlalchemy import Column, Text
from sqlmodel import DateTime, Field, SQLModel

from peptide_extractor.utils import get_utc_now


class ExtractionRunStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ExtractionRun(SQLModel, table=True):
    """One run (one repeat) of an experiment, keyed by the shared ``run_identifier``.

    ``run_identifier`` is the same id stored on ``PeptideEntry.run_identifier``. JSON payloads
    are stored as text to stay SQLite-friendly.
    """

    __tablename__: str = "extraction_run"

    run_identifier: int = Field(primary_key=True, sa_column_kwargs={"autoincrement": False})
    experiment_name: str = Field(index=True)
    spec_hash: str | None = Field(default=None, index=True)
    spec_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    repeat_index: int = 0
    corpus: str | None = Field(default=None, index=True)
    pmids_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))

    git_sha: str | None = None
    git_dirty: bool | None = None
    is_legacy: bool = False
    status: ExtractionRunStatus = Field(default=ExtractionRunStatus.RUNNING, index=True)

    started_at: datetime | None = Field(
        default_factory=get_utc_now, sa_type=DateTime(timezone=True)  # type: ignore
    )
    finished_at: datetime | None = Field(
        default=None, sa_type=DateTime(timezone=True)  # type: ignore
    )

    n_llm_calls: int | None = None
    n_cache_hits: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    usage_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))

    metrics_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    failed_paper_ids_json: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    notes: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
