"""Backend service layer and job runner for the Peptide Extractor UI & API."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
from sqlalchemy import func
from sqlmodel import select

from peptide_extractor.db import (
    DATABASE_URL,
    DatasetSubset,
    ExtractionEvaluation,
    ExtractionMode,
    PaperContent,
    PaperMetadata,
    PaperRelevance,
    PaperStatus,
    PeptideEntry,
    get_engine,
    get_records,
    get_session_context,
    init_db,
)
from peptide_extractor.db.database import DEFAULT_DB_PATH, _resolve_model
from peptide_extractor.env import load_env
from peptide_extractor.logging_utils import get_default_log_dir, get_project_root
import matplotlib

matplotlib.use("Agg")

from peptide_extractor.visualization import (
    VISUALIZATION_REGISTRY,
    VisualizationOperation,
)

load_env()

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class JobRecord:
    id: str
    name: str
    status: JobStatus = JobStatus.PENDING
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    result: Any = None
    error: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def append_log(self, line: str) -> None:
        with self._lock:
            self.logs.append(line)

    def to_dict(self, log_offset: int = 0) -> Dict[str, Any]:
        with self._lock:
            sliced_logs = self.logs[log_offset:]
            total_logs = len(self.logs)
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "logs": sliced_logs,
            "log_offset": log_offset,
            "total_logs": total_logs,
            "result": _serialize_value(self.result),
            "error": self.error,
        }


class _ThreadLogHandler(logging.Handler):
    """Logging handler that captures log records emitted by a specific thread."""

    def __init__(self, thread_id: int, job: JobRecord) -> None:
        super().__init__(level=logging.INFO)
        self.thread_id = thread_id
        self.job = job
        self.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread_id:
            return
        try:
            msg = self.format(record)
            self.job.append_log(msg)
        except Exception:
            self.handleError(record)


class JobManager:
    """In-memory background job runner with per-job log capture."""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job = JobRecord(id=job_id, name=name, status=JobStatus.PENDING)
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            tid = threading.get_ident()
            handler = _ThreadLogHandler(tid, job)
            root_logger = logging.getLogger()
            if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
                root_logger.setLevel(logging.INFO)
            root_logger.addHandler(handler)

            job.status = JobStatus.RUNNING
            job.started_at = datetime.now(timezone.utc).isoformat()
            job.append_log(f"[job:{job_id}] Started '{name}'")
            try:
                res = fn(*args, **kwargs)
                job.result = res
                job.status = JobStatus.COMPLETED
                job.append_log(f"[job:{job_id}] Completed successfully.")
            except Exception as exc:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = JobStatus.FAILED
                logger.exception(f"Job '{name}' failed: {exc}")
                job.append_log(f"[job:{job_id}] FAILED: {job.error}")
            finally:
                job.finished_at = datetime.now(timezone.utc).isoformat()
                root_logger.removeHandler(handler)

        thread = threading.Thread(target=_worker, name=f"job-{job_id}", daemon=True)
        thread.start()
        return job

    def submit_subprocess(
        self,
        name: str,
        cmd: Sequence[str],
        cwd: Optional[Path] = None,
    ) -> JobRecord:
        def _run_proc() -> Dict[str, Any]:
            target_cwd = str(cwd or get_project_root())
            logger.info(f"Running command: {' '.join(cmd)} (cwd={target_cwd})")
            proc = subprocess.Popen(
                list(cmd),
                cwd=target_cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                logger.info(line.rstrip("\n"))
            returncode = proc.wait()
            if returncode != 0:
                raise RuntimeError(f"Command exited with status {returncode}")
            return {"returncode": returncode, "command": list(cmd)}

        return self.submit(name, _run_proc)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return [
            {
                "id": j.id,
                "name": j.name,
                "status": j.status.value,
                "created_at": j.created_at,
                "started_at": j.started_at,
                "finished_at": j.finished_at,
                "total_logs": len(j.logs),
                "error": j.error,
            }
            for j in jobs
        ]

    def get_job(self, job_id: str, log_offset: int = 0) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return None
        return job.to_dict(log_offset=log_offset)


job_manager = JobManager()


def _serialize_value(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, datetime):
        return val.isoformat()
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_serialize_value(v) for v in val]
    if hasattr(val, "model_dump"):
        return _serialize_value(val.model_dump())
    return str(val)


def get_db_file_path() -> Optional[Path]:
    """Return the local SQLite database path if DATABASE_URL points to SQLite."""
    url = os.getenv("DATABASE_URL", DATABASE_URL)
    if url.startswith("sqlite:///"):
        raw = url.replace("sqlite:///", "", 1)
        if raw and raw != ":memory:":
            return Path(raw).resolve()
    return DEFAULT_DB_PATH.resolve()


def _get_target_engine(db_path: Optional[str] = None):
    if db_path:
        return get_engine(f"sqlite:///{Path(db_path).resolve()}")
    return None


def is_azure_db_configured() -> bool:
    """Return True if Azure DB download env vars are configured."""
    return bool(
        os.getenv("AZURE_DB_SAS_URL")
        or os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    )


def sync_db_from_azure(force: bool = False) -> Dict[str, Any]:
    """Download the SQLite database snapshot from Azure Blob Storage if needed.

    Matches data/sync_db.py conventions:
    - Container: AZURE_CONTAINER_NAME (or AZURE_STORAGE_CONTAINER, default 'db-backups')
    - Blob: AZURE_BLOB_NAME (or AZURE_DB_BLOB_NAME, default 'peptide-extractor.db.tar.gz')
    - Or direct HTTPS read-only SAS URL via AZURE_DB_SAS_URL.
    Automatically extracts .tar.gz archives or writes raw SQLite .db files.
    """
    import tarfile

    sas_url = os.getenv("AZURE_DB_SAS_URL")
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    if not sas_url and not conn_str:
        return {"status": "skipped", "reason": "Azure DB source not configured"}

    db_path = get_db_file_path()
    if db_path is None:
        raise ValueError("Azure DB snapshot sync requires a SQLite DATABASE_URL.")

    ttl = int(os.getenv("AZURE_DB_REFRESH_TTL_SECONDS", "3600"))
    if not force and db_path.exists() and db_path.stat().st_size > 0:
        age = time.time() - db_path.stat().st_mtime
        if ttl <= 0 or age < ttl:
            return {
                "status": "cached",
                "db_path": str(db_path),
                "age_seconds": round(age, 1),
            }

    if sas_url:
        resp = requests.get(sas_url, timeout=120)
        resp.raise_for_status()
        raw_bytes = resp.content
        source_desc = "AZURE_DB_SAS_URL"
        blob_name = sas_url.split("?", 1)[0].rsplit("/", 1)[-1]
    else:
        from peptide_extractor.azure_storage import get_blob_service_client

        container = (
            os.getenv("AZURE_CONTAINER_NAME")
            or os.getenv("AZURE_STORAGE_CONTAINER")
            or "db-backups"
        )
        blob_name = (
            os.getenv("AZURE_BLOB_NAME")
            or os.getenv("AZURE_DB_BLOB_NAME")
            or f"{db_path.name}.tar.gz"
        )
        service = get_blob_service_client(conn_str)
        blob_client = service.get_container_client(container).get_blob_client(
            blob_name
        )
        raw_bytes = blob_client.download_blob().readall()
        source_desc = f"{container}/{blob_name}"

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.azure_tmp")

    # Handle .tar.gz archives (sync_db.py format) or raw SQLite .db bytes
    is_gzip = raw_bytes[:2] == b"\x1f\x8b" or blob_name.endswith(".tar.gz")
    if is_gzip:
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "db.tar.gz"
            archive_path.write_bytes(raw_bytes)
            extract_dir = Path(tmpdir) / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=extract_dir)
            extracted = [p for p in extract_dir.rglob("*") if p.is_file()]
            if not extracted:
                raise ValueError(f"Archive from {source_desc} contains no files.")
            target_file = next(
                (p for p in extracted if p.name == db_path.name),
                extracted[0],
            )
            db_bytes = target_file.read_bytes()
    else:
        db_bytes = raw_bytes

    if not db_bytes.startswith(b"SQLite format 3\x00"):
        raise ValueError(
            f"Downloaded file from {source_desc} is not a valid SQLite 3 database."
        )

    tmp_path.write_bytes(db_bytes)
    os.replace(tmp_path, db_path)

    from peptide_extractor.db import database as db_mod

    db_mod.engine.dispose()

    return {
        "status": "downloaded",
        "source": source_desc,
        "db_path": str(db_path),
        "size_bytes": db_path.stat().st_size,
    }


def get_db_stats(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return summary counts across all database tables."""
    target_path = Path(db_path).resolve() if db_path else get_db_file_path()
    stats: Dict[str, Any] = {
        "database_url": (
            f"sqlite:///{target_path}"
            if db_path
            else os.getenv("DATABASE_URL", DATABASE_URL)
        ),
        "db_path": str(target_path) if target_path else None,
        "db_exists": bool(target_path and target_path.exists()),
        "db_size_bytes": (
            target_path.stat().st_size
            if target_path and target_path.exists()
            else 0
        ),
        "tables": {},
    }

    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    with get_session_context(db_engine=target_engine) as session:
        # PaperMetadata
        pm_total = session.exec(select(func.count()).select_from(PaperMetadata)).one()
        pm_status = {
            s.value: session.exec(
                select(func.count())
                .select_from(PaperMetadata)
                .where(PaperMetadata.status == s)
            ).one()
            for s in PaperStatus
        }
        pm_subset = {
            sub.value: session.exec(
                select(func.count())
                .select_from(PaperMetadata)
                .where(PaperMetadata.dataset_subset == sub)
            ).one()
            for sub in DatasetSubset
        }
        stats["tables"]["paper_metadata"] = {
            "total": pm_total,
            "by_status": pm_status,
            "by_subset": pm_subset,
        }

        # PaperContent
        pc_total = session.exec(select(func.count()).select_from(PaperContent)).one()
        pc_xml = session.exec(
            select(func.count())
            .select_from(PaperContent)
            .where(PaperContent.format == "xml")
        ).one()
        pc_pdf = session.exec(
            select(func.count())
            .select_from(PaperContent)
            .where(PaperContent.format == "pdf")
        ).one()
        stats["tables"]["paper_content"] = {
            "total": pc_total,
            "by_format": {"xml": pc_xml, "pdf": pc_pdf},
        }

        # PaperRelevance
        pr_total = session.exec(select(func.count()).select_from(PaperRelevance)).one()
        stats["tables"]["paper_relevance"] = {"total": pr_total}

        # PeptideEntry
        pe_total = session.exec(select(func.count()).select_from(PeptideEntry)).one()
        pe_mode = {
            m.value: session.exec(
                select(func.count())
                .select_from(PeptideEntry)
                .where(PeptideEntry.extraction_mode == m)
            ).one()
            for m in ExtractionMode
        }
        stats["tables"]["peptide_entry"] = {
            "total": pe_total,
            "by_extraction_mode": pe_mode,
        }

        # ExtractionEvaluation
        ee_total = session.exec(
            select(func.count()).select_from(ExtractionEvaluation)
        ).one()
        stats["tables"]["extraction_evaluation"] = {"total": ee_total}

        # RawProviderRecord
        from peptide_extractor.db.raw_provider_record import RawProviderRecord

        rp_total = session.exec(
            select(func.count()).select_from(RawProviderRecord)
        ).one()
        stats["tables"]["raw_provider_records"] = {"total": rp_total}

    return stats


def _unwrap_annotation(annotation: Any) -> Tuple[Any, bool]:
    """Unwrap Optional/Union annotations into (base_type, is_nullable)."""
    from typing import Union, get_args, get_origin

    origin = get_origin(annotation)
    if origin is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        nullable = len(args) < len(get_args(annotation))
        base = args[0] if args else str
        return base, nullable
    return annotation, False


def get_table_schema(table_name: str) -> Dict[str, Any]:
    """Return Pydantic/SQLModel field metadata for any registered DB table."""
    from peptide_extractor.db.peptide_entry import (
        PeptideAssemblyType,
        PeptideConjugateMixture,
        PeptideLinearity,
    )
    from peptide_extractor.schemas import TableFieldSchema, TableSchemaResponse

    model = _resolve_model(table_name)
    known_enums: Dict[str, List[str]] = {
        "type": [e.value for e in PeptideAssemblyType],
        "peptide_conjugate_mixture": [e.value for e in PeptideConjugateMixture],
        "linear_cyclic": [e.value for e in PeptideLinearity],
        "chirality": ["l", "d", "heterochiral", "racemic", "achiral"],
    }

    fields: List[TableFieldSchema] = []
    for fname, finfo in model.model_fields.items():
        base_type, nullable = _unwrap_annotation(finfo.annotation)
        enum_values: List[str] = []
        if isinstance(base_type, type) and issubclass(base_type, Enum):
            enum_values = [str(e.value) for e in base_type]
            ftype = "enum"
        elif fname in known_enums:
            enum_values = known_enums[fname]
            ftype = "enum"
        elif base_type is bool:
            ftype = "bool"
        elif base_type is int:
            ftype = "int"
        elif base_type is float:
            ftype = "float"
        elif base_type is datetime:
            ftype = "datetime"
        elif base_type is dict:
            ftype = "json"
        else:
            ftype = "str"

        fields.append(
            TableFieldSchema(
                name=fname,
                field_type=ftype,
                nullable=nullable or not finfo.is_required(),
                enum_values=enum_values,
                description=finfo.description,
            )
        )

    return TableSchemaResponse(
        table=table_name,
        model_name=model.__name__,
        fields=fields,
    ).model_dump()


def query_records(
    table_name: str,
    limit: int = 100,
    offset: int = 0,
    filters: Optional[Dict[str, Any]] = None,
    search_filters: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Query records from a DB table and serialize them for UI/API consumption."""
    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    model = _resolve_model(table_name)
    clean_filters: Dict[str, Any] = {}
    for k, v in (filters or {}).items():
        if v is None or v == "":
            continue
        if k in {"id", "paper_id", "run_identifier", "peptide_entry_id", "length"}:
            if isinstance(v, str):
                if "," in v:
                    clean_filters[k] = [int(x.strip()) for x in v.split(",") if x.strip()]
                else:
                    clean_filters[k] = int(v)
            else:
                clean_filters[k] = v
        else:
            clean_filters[k] = v

    with get_session_context(db_engine=target_engine) as session:
        if not search_filters:
            records = get_records(
                model,
                session=session,
                limit=limit,
                offset=offset,
                **clean_filters,
            )
        else:
            stmt = select(model)
            for col_name, value in clean_filters.items():
                if not hasattr(model, col_name):
                    raise ValueError(
                        f"Model '{model.__name__}' has no attribute or column '{col_name}'"
                    )
                col_attr = getattr(model, col_name)
                if value is None:
                    stmt = stmt.where(col_attr.is_(None))
                elif isinstance(value, (list, tuple, set)):
                    stmt = stmt.where(col_attr.in_(value))
                else:
                    stmt = stmt.where(col_attr == value)

            for col_name, value in search_filters.items():
                if value is None or value == "":
                    continue
                if not hasattr(model, col_name):
                    raise ValueError(
                        f"Model '{model.__name__}' has no attribute or column '{col_name}'"
                    )
                col_attr = getattr(model, col_name)
                finfo = model.model_fields.get(col_name)
                base_type, _ = (
                    _unwrap_annotation(finfo.annotation) if finfo else (str, True)
                )
                if base_type is bool:
                    if isinstance(value, str):
                        bval = value.strip().lower() in {"true", "1", "yes"}
                    else:
                        bval = bool(value)
                    stmt = stmt.where(col_attr == bval)
                elif base_type is int:
                    stmt = stmt.where(col_attr == int(value))
                elif base_type is float:
                    stmt = stmt.where(col_attr == float(value))
                elif isinstance(base_type, type) and issubclass(base_type, Enum):
                    stmt = stmt.where(col_attr == str(value).strip())
                else:
                    stmt = stmt.where(
                        func.lower(func.coalesce(col_attr, "")).contains(
                            str(value).strip().lower()
                        )
                    )

            if offset:
                stmt = stmt.offset(offset)
            if limit is not None:
                stmt = stmt.limit(limit)
            records = list(session.exec(stmt).all())

        rows = [_serialize_value(r.model_dump()) for r in records]
    return {
        "table": table_name,
        "count": len(rows),
        "limit": limit,
        "offset": offset,
        "rows": rows,
    }


def search_peptides(
    *,
    sequence: Optional[str] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    morphology: Optional[str] = None,
    chirality: Optional[str] = None,
    n_terminal: Optional[str] = None,
    c_terminal: Optional[str] = None,
    ph_min: Optional[float] = None,
    ph_max: Optional[float] = None,
    temp_min: Optional[float] = None,
    temp_max: Optional[float] = None,
    conc_min: Optional[float] = None,
    conc_max: Optional[float] = None,
    incubation_min: Optional[float] = None,
    incubation_max: Optional[float] = None,
    solvent: Optional[str] = None,
    volume_ratio: Optional[str] = None,
    peptide_conjugate_mixture: Optional[str] = None,
    conjugate_partner: Optional[str] = None,
    linear_cyclic: Optional[str] = None,
    detection_method: Optional[str] = None,
    preparation_protocol: Optional[str] = None,
    evidence_span: Optional[str] = None,
    has_evidence_span: Optional[bool] = None,
    pmid: Optional[str] = None,
    paper_id: Optional[int] = None,
    database: Optional[str] = None,
    extraction_mode: Optional[str] = None,
    model: Optional[str] = None,
    run_identifier: Optional[int] = None,
    limit: int = 200,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Search PeptideEntry records using all latest PeptideEntry / PeptideLLMEntry fields."""
    target_engine = _get_target_engine(db_path)
    init_db(target_engine)

    with get_session_context(db_engine=target_engine) as session:
        stmt = select(PeptideEntry)
        if sequence and sequence.strip():
            stmt = stmt.where(
                func.upper(PeptideEntry.sequence).contains(sequence.strip().upper())
            )
        if min_length is not None:
            stmt = stmt.where(PeptideEntry.length >= int(min_length))
        if max_length is not None:
            stmt = stmt.where(PeptideEntry.length <= int(max_length))
        if morphology and morphology.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.type) == morphology.strip().lower()
            )
        if chirality and chirality.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.chirality) == chirality.strip().lower()
            )
        if n_terminal and n_terminal.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.n_terminal).contains(n_terminal.strip().lower())
            )
        if c_terminal and c_terminal.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.c_terminal).contains(c_terminal.strip().lower())
            )
        if ph_min is not None:
            stmt = stmt.where(PeptideEntry.ph >= float(ph_min))
        if ph_max is not None:
            stmt = stmt.where(PeptideEntry.ph <= float(ph_max))
        if temp_min is not None:
            stmt = stmt.where(PeptideEntry.temperature >= float(temp_min))
        if temp_max is not None:
            stmt = stmt.where(PeptideEntry.temperature <= float(temp_max))
        if conc_min is not None:
            stmt = stmt.where(PeptideEntry.peptide_concentration >= float(conc_min))
        if conc_max is not None:
            stmt = stmt.where(PeptideEntry.peptide_concentration <= float(conc_max))
        if incubation_min is not None:
            stmt = stmt.where(PeptideEntry.incubation_period >= float(incubation_min))
        if incubation_max is not None:
            stmt = stmt.where(PeptideEntry.incubation_period <= float(incubation_max))
        if solvent and solvent.strip():
            needle = solvent.strip().lower()
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.solvent, "")).contains(needle)
                | func.lower(func.coalesce(PeptideEntry.solution, "")).contains(needle)
            )
        if volume_ratio and volume_ratio.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.volume_ratio, "")).contains(
                    volume_ratio.strip().lower()
                )
            )
        if peptide_conjugate_mixture and peptide_conjugate_mixture.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.peptide_conjugate_mixture)
                == peptide_conjugate_mixture.strip().lower()
            )
        if conjugate_partner and conjugate_partner.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.conjugate_partner, "")).contains(
                    conjugate_partner.strip().lower()
                )
            )
        if linear_cyclic and linear_cyclic.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.linear_cyclic) == linear_cyclic.strip().lower()
            )
        if detection_method and detection_method.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.detection_method, "")).contains(
                    detection_method.strip().lower()
                )
            )
        if preparation_protocol and preparation_protocol.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.preparation_protocol, "")).contains(
                    preparation_protocol.strip().lower()
                )
            )
        if has_evidence_span is True:
            stmt = stmt.where(
                PeptideEntry.evidence_span.is_not(None)  # type: ignore[union-attr]
                & (PeptideEntry.evidence_span != "")
            )
        elif has_evidence_span is False:
            stmt = stmt.where(
                PeptideEntry.evidence_span.is_(None)  # type: ignore[union-attr]
                | (PeptideEntry.evidence_span == "")
            )
        if evidence_span and evidence_span.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.evidence_span, "")).contains(
                    evidence_span.strip().lower()
                )
            )
        if pmid and pmid.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.pmid, "")).contains(
                    pmid.strip().lower()
                )
            )
        if paper_id is not None:
            stmt = stmt.where(PeptideEntry.paper_id == int(paper_id))
        if database and database.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.database, "")).contains(
                    database.strip().lower()
                )
            )
        if extraction_mode and extraction_mode.strip():
            stmt = stmt.where(PeptideEntry.extraction_mode == extraction_mode.strip())
        if model and model.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PeptideEntry.model, "")).contains(
                    model.strip().lower()
                )
            )
        if run_identifier is not None:
            stmt = stmt.where(PeptideEntry.run_identifier == int(run_identifier))

        if offset:
            stmt = stmt.offset(offset)
        if limit:
            stmt = stmt.limit(limit)

        entries = list(session.exec(stmt).all())

        paper_ids = {e.paper_id for e in entries if e.paper_id is not None}
        doi_by_paper: Dict[int, Optional[str]] = {}
        if paper_ids:
            papers = session.exec(
                select(PaperMetadata).where(PaperMetadata.id.in_(paper_ids))  # type: ignore[union-attr]
            ).all()
            doi_by_paper = {p.id: p.doi for p in papers if p.id is not None}

        rows: List[Dict[str, Any]] = []
        for entry in entries:
            row = _serialize_value(entry.model_dump())
            doi = doi_by_paper.get(entry.paper_id) if entry.paper_id is not None else None
            row["doi"] = doi
            row["doi_url"] = f"https://doi.org/{doi}" if doi else None
            row["pubmed_url"] = (
                f"https://pubmed.ncbi.nlm.nih.gov/{entry.pmid}/"
                if entry.pmid
                else None
            )
            rows.append(row)

    return {
        "count": len(rows),
        "limit": limit,
        "offset": offset,
        "rows": rows,
    }


def search_papers(
    query: Optional[str] = None,
    status: Optional[str] = None,
    dataset_subset: Optional[str] = None,
    provider: Optional[str] = None,
    is_open_access: Optional[bool] = None,
    source_databases: Optional[str] = None,
    run_identifier: Optional[int] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Search PaperMetadata by DB ID (e.g. '42' or 'id:42'), PMID, PMCID, DOI, title, or metadata fields."""
    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    exact_id: Optional[int] = None
    with get_session_context(db_engine=target_engine) as session:
        stmt = select(PaperMetadata)
        if query and query.strip():
            raw_q = query.strip()
            q = raw_q.lower()
            if q.startswith("id:") and q[3:].strip().isdigit():
                exact_id = int(q[3:].strip())
                stmt = stmt.where(PaperMetadata.id == exact_id)
            elif q.startswith("#") and q[1:].strip().isdigit():
                exact_id = int(q[1:].strip())
                stmt = stmt.where(PaperMetadata.id == exact_id)
            elif raw_q.isdigit():
                exact_id = int(raw_q)
                stmt = stmt.where(
                    (PaperMetadata.id == exact_id)
                    | func.lower(func.coalesce(PaperMetadata.pmid, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.pmcid, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.doi, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.title, "")).contains(q)
                )
            else:
                stmt = stmt.where(
                    func.lower(func.coalesce(PaperMetadata.pmid, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.pmcid, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.doi, "")).contains(q)
                    | func.lower(func.coalesce(PaperMetadata.title, "")).contains(q)
                )
        if status and status.strip():
            stmt = stmt.where(PaperMetadata.status == status.strip())
        if dataset_subset and dataset_subset.strip():
            stmt = stmt.where(PaperMetadata.dataset_subset == dataset_subset.strip())
        if provider and provider.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PaperMetadata.provider, "")).contains(
                    provider.strip().lower()
                )
            )
        if is_open_access is not None:
            stmt = stmt.where(PaperMetadata.is_open_access == bool(is_open_access))
        if source_databases and source_databases.strip():
            stmt = stmt.where(
                func.lower(func.coalesce(PaperMetadata.source_databases, "")).contains(
                    source_databases.strip().lower()
                )
            )
        if run_identifier is not None:
            stmt = stmt.where(PaperMetadata.run_identifier == int(run_identifier))
        if offset:
            stmt = stmt.offset(offset)
        stmt = stmt.limit(limit)
        papers = list(session.exec(stmt).all())
        if exact_id is not None:
            papers.sort(key=lambda p: 0 if p.id == exact_id else 1)
        rows = []
        for p in papers:
            d = _serialize_value(p.model_dump())
            d["pubmed_url"] = (
                f"https://pubmed.ncbi.nlm.nih.gov/{p.pmid}/" if p.pmid else None
            )
            d["doi_url"] = f"https://doi.org/{p.doi}" if p.doi else None
            rows.append(d)
    return {"count": len(rows), "rows": rows}


def get_paper_detail(
    paper_id: Optional[int] = None,
    pmid: Optional[str] = None,
    doi: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Fetch unified paper details: metadata, relevance, contents, peptides, evaluations."""
    import json

    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    with get_session_context(db_engine=target_engine) as session:
        paper: Optional[PaperMetadata] = None
        if paper_id is not None:
            paper = session.get(PaperMetadata, int(paper_id))
        elif pmid:
            paper = session.exec(
                select(PaperMetadata).where(PaperMetadata.pmid == pmid.strip())
            ).first()
        elif doi:
            paper = session.exec(
                select(PaperMetadata).where(
                    func.lower(PaperMetadata.doi) == doi.strip().lower()
                )
            ).first()

        if paper is None or paper.id is None:
            raise ValueError("Paper not found.")

        p_dict = _serialize_value(paper.model_dump())
        p_dict["pubmed_url"] = (
            f"https://pubmed.ncbi.nlm.nih.gov/{paper.pmid}/" if paper.pmid else None
        )
        p_dict["doi_url"] = f"https://doi.org/{paper.doi}" if paper.doi else None

        relevances = [
            _serialize_value(r.model_dump())
            for r in session.exec(
                select(PaperRelevance).where(PaperRelevance.paper_id == paper.id)
            ).all()
        ]
        contents = [
            {
                "id": c.id,
                "format": c.format,
                "source": c.source,
                "run_identifier": c.run_identifier,
            }
            for c in session.exec(
                select(PaperContent).where(PaperContent.paper_id == paper.id)
            ).all()
        ]

        entries = list(
            session.exec(
                select(PeptideEntry).where(PeptideEntry.paper_id == paper.id)
            ).all()
        )
        entry_dicts: List[Dict[str, Any]] = []
        entry_ids: List[int] = []
        for e in entries:
            ed = _serialize_value(e.model_dump())
            if isinstance(ed.get("evidence_span"), str):
                try:
                    ed["evidence_span_parsed"] = json.loads(ed["evidence_span"])
                except Exception:
                    pass
            entry_dicts.append(ed)
            if e.id is not None:
                entry_ids.append(e.id)

        evaluations: List[Dict[str, Any]] = []
        if entry_ids:
            evaluations = [
                _serialize_value(ev.model_dump())
                for ev in session.exec(
                    select(ExtractionEvaluation).where(
                        ExtractionEvaluation.peptide_entry_id.in_(entry_ids)  # type: ignore[union-attr]
                    )
                ).all()
            ]

    return {
        "paper": p_dict,
        "relevance": relevances,
        "contents": contents,
        "peptide_entries": entry_dicts,
        "evaluations": evaluations,
    }


def get_run_comparison(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Summarize PeptideEntry runs: counts, column completion %, and evaluation averages."""
    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    completion_cols = (
        "type",
        "n_terminal",
        "c_terminal",
        "temperature",
        "ph",
        "peptide_concentration",
        "solution",
        "solvent",
        "detection_method",
        "preparation_protocol",
        "evidence_span",
    )

    with get_session_context(db_engine=target_engine) as session:
        entries = list(session.exec(select(PeptideEntry)).all())
        evals = list(session.exec(select(ExtractionEvaluation)).all())

    eval_by_entry: Dict[int, List[ExtractionEvaluation]] = {}
    for ev in evals:
        if ev.peptide_entry_id is not None:
            eval_by_entry.setdefault(ev.peptide_entry_id, []).append(ev)

    groups: Dict[Tuple[Any, str, Optional[str]], List[PeptideEntry]] = {}
    for e in entries:
        mode_val = (
            e.extraction_mode.value
            if isinstance(e.extraction_mode, Enum)
            else str(e.extraction_mode)
        )
        key = (e.run_identifier, mode_val, e.model)
        groups.setdefault(key, []).append(e)

    rows: List[Dict[str, Any]] = []
    for (run_id, mode_val, model_name), group in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0] is None, kv[0][0] or 0, kv[0][1]),
        reverse=True,
    ):
        total = len(group)
        papers = {e.paper_id for e in group if e.paper_id is not None}
        filled = 0
        for e in group:
            for col in completion_cols:
                val = getattr(e, col, None)
                if val is not None and str(val).strip() != "":
                    filled += 1
        completion_pct = round(
            (filled / (total * len(completion_cols))) * 100, 1
        ) if total else 0.0

        g_rates: List[float] = []
        f_rates: List[float] = []
        c_rates: List[float] = []
        for e in group:
            if e.id is None:
                continue
            for ev in eval_by_entry.get(e.id, []):
                if ev.groundness_rate is not None:
                    g_rates.append(ev.groundness_rate)
                if ev.faithfulness_rate is not None:
                    f_rates.append(ev.faithfulness_rate)
                if ev.completeness_rate is not None:
                    c_rates.append(ev.completeness_rate)

        rows.append(
            {
                "run_identifier": run_id,
                "extraction_mode": mode_val,
                "model": model_name,
                "entries": total,
                "papers": len(papers),
                "avg_completion_pct": completion_pct,
                "evaluated_entries": len(g_rates),
                "avg_groundness": round(sum(g_rates) / len(g_rates), 3)
                if g_rates
                else None,
                "avg_faithfulness": round(sum(f_rates) / len(f_rates), 3)
                if f_rates
                else None,
                "avg_completeness": round(sum(c_rates) / len(c_rates), 3)
                if c_rates
                else None,
            }
        )

    return {"count": len(rows), "rows": rows}


def run_golden_benchmark(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run read-only golden dataset comparison for a given LLM run_identifier."""
    from peptide_extractor.golden_benchmark import benchmark_run_against_golden

    target_engine = _get_target_engine(db_path)
    init_db(target_engine)
    with get_session_context(db_engine=target_engine) as session:
        report = benchmark_run_against_golden(
            llm_run_identifier=int(llm_run_identifier),
            manual_run_identifier=int(manual_run_identifier),
            session=session,
        )

    return {
        "llm_run_identifier": int(llm_run_identifier),
        "manual_run_identifier": int(manual_run_identifier),
        "manual_pmids": report.manual_pmids,
        "llm_pmids": report.llm_pmids,
        "covered_pmids": report.covered_pmids,
        "sequence_recall": round(report.sequence_recall, 4),
        "sequence_precision": round(report.sequence_precision, 4),
        "sequence_f1": round(report.sequence_f1, 4),
        "assembling_condition_recall": round(report.assembling_condition_recall, 4),
        "condition_precision": round(report.condition_precision, 4),
        "formatted_report": report.format_report(),
    }


def get_overview_charts_data(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Return aggregated distributions for interactive overview charts."""
    from collections import Counter

    target_engine = _get_target_engine(db_path)
    init_db(target_engine)

    with get_session_context(db_engine=target_engine) as session:
        peptides = session.exec(
            select(PeptideEntry.type, PeptideEntry.length)
        ).all()
        relevances = session.exec(
            select(PaperRelevance.confidence, PaperRelevance.is_relevant)
        ).all()

    morph_counter: Counter[str] = Counter()
    len_counter: Counter[int] = Counter()
    for p_type, p_len in peptides:
        morph_counter[(p_type or "unspecified").strip().lower()] += 1
        if p_len is not None:
            len_counter[int(p_len)] += 1

    morphology_counts = [
        {"morphology": k, "count": v}
        for k, v in morph_counter.most_common()
    ]
    length_counts = [
        {"length": k, "count": v}
        for k, v in sorted(len_counter.items())
    ]

    conf_bins: Counter[tuple[float, str]] = Counter()
    for conf, is_rel in relevances:
        if conf is None:
            continue
        bucket = round(int(conf * 10) / 10.0, 1)
        label = "relevant" if is_rel else ("not_relevant" if is_rel is False else "unknown")
        conf_bins[(bucket, label)] += 1

    relevance_confidence = [
        {"confidence_bin": k[0], "outcome": k[1], "count": v}
        for k, v in sorted(conf_bins.items())
    ]

    return {
        "morphology_counts": morphology_counts,
        "length_counts": length_counts,
        "relevance_confidence": relevance_confidence,
    }


def get_condition_phase_data(
    *,
    sequence: Optional[str] = None,
    morphology: Optional[str] = None,
    chirality: Optional[str] = None,
    linear_cyclic: Optional[str] = None,
    extraction_mode: Optional[str] = None,
    run_identifier: Optional[int] = None,
    limit: int = 1000,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Return PeptideEntry rows with numeric experimental conditions for phase plotting."""
    target_engine = _get_target_engine(db_path)
    init_db(target_engine)

    with get_session_context(db_engine=target_engine) as session:
        stmt = select(PeptideEntry)
        if sequence and sequence.strip():
            stmt = stmt.where(
                func.upper(PeptideEntry.sequence).contains(sequence.strip().upper())
            )
        if morphology and morphology.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.type) == morphology.strip().lower()
            )
        if chirality and chirality.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.chirality) == chirality.strip().lower()
            )
        if linear_cyclic and linear_cyclic.strip():
            stmt = stmt.where(
                func.lower(PeptideEntry.linear_cyclic) == linear_cyclic.strip().lower()
            )
        if extraction_mode and extraction_mode.strip():
            stmt = stmt.where(PeptideEntry.extraction_mode == extraction_mode.strip())
        if run_identifier is not None:
            stmt = stmt.where(PeptideEntry.run_identifier == int(run_identifier))
        stmt = stmt.limit(limit)
        entries = list(session.exec(stmt).all())

    rows: List[Dict[str, Any]] = []
    for e in entries:
        if e.ph is None and e.temperature is None and e.peptide_concentration is None:
            continue
        rows.append(
            {
                "id": e.id,
                "paper_id": e.paper_id,
                "pmid": e.pmid,
                "sequence": e.sequence,
                "length": e.length,
                "morphology": (e.type or "unspecified").strip().lower(),
                "n_terminal": e.n_terminal,
                "c_terminal": e.c_terminal,
                "ph": e.ph,
                "temperature": e.temperature,
                "peptide_concentration": e.peptide_concentration,
                "solvent": e.solvent or e.solution,
                "extraction_mode": (
                    e.extraction_mode.value
                    if isinstance(e.extraction_mode, Enum)
                    else str(e.extraction_mode)
                ),
                "run_identifier": e.run_identifier,
            }
        )

    return {"count": len(rows), "rows": rows}


def get_golden_disagreements(
    llm_run_identifier: int,
    manual_run_identifier: int = 0,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare manual vs LLM entries on covered PMIDs and surface mismatches."""
    from collections import defaultdict
    from peptide_extractor.golden_benchmark import (
        normalize_c_terminal,
        normalize_n_terminal,
    )

    target_engine = _get_target_engine(db_path)
    init_db(target_engine)

    with get_session_context(db_engine=target_engine) as session:
        manual_rows = list(
            session.exec(
                select(PeptideEntry).where(
                    PeptideEntry.run_identifier == int(manual_run_identifier),
                    PeptideEntry.extraction_mode == ExtractionMode.MANUAL,
                )
            ).all()
        )
        llm_rows = list(
            session.exec(
                select(PeptideEntry).where(
                    PeptideEntry.run_identifier == int(llm_run_identifier),
                    PeptideEntry.extraction_mode == ExtractionMode.LLM,
                )
            ).all()
        )

    man_by_pmid: Dict[str, List[PeptideEntry]] = defaultdict(list)
    llm_by_pmid: Dict[str, List[PeptideEntry]] = defaultdict(list)
    for r in manual_rows:
        if r.pmid:
            man_by_pmid[r.pmid].append(r)
    for r in llm_rows:
        if r.pmid:
            llm_by_pmid[r.pmid].append(r)

    covered_pmids = sorted(set(man_by_pmid.keys()) & set(llm_by_pmid.keys()))
    sequence_gaps: List[Dict[str, Any]] = []
    morphology_mismatches: List[Dict[str, Any]] = []
    terminal_mismatches: List[Dict[str, Any]] = []

    for pmid in covered_pmids:
        m_entries = man_by_pmid[pmid]
        l_entries = llm_by_pmid[pmid]
        m_seqs = {e.sequence.strip().upper() for e in m_entries if e.sequence}
        l_seqs = {e.sequence.strip().upper() for e in l_entries if e.sequence}

        for seq in sorted(m_seqs - l_seqs):
            sequence_gaps.append({"pmid": pmid, "kind": "missed_by_llm", "sequence": seq})
        for seq in sorted(l_seqs - m_seqs):
            sequence_gaps.append({"pmid": pmid, "kind": "extra_in_llm", "sequence": seq})

        for seq in sorted(m_seqs & l_seqs):
            m_sub = [e for e in m_entries if e.sequence.strip().upper() == seq]
            l_sub = [e for e in l_entries if e.sequence.strip().upper() == seq]

            m_types = sorted({(e.type or "").strip().lower() for e in m_sub if e.type})
            l_types = sorted({(e.type or "").strip().lower() for e in l_sub if e.type})
            if m_types and l_types and not (set(m_types) & set(l_types)):
                morphology_mismatches.append(
                    {
                        "pmid": pmid,
                        "sequence": seq,
                        "manual_type": ", ".join(m_types),
                        "llm_type": ", ".join(l_types),
                    }
                )

            m_nterm = sorted({normalize_n_terminal(e.n_terminal) or "free" for e in m_sub})
            l_nterm = sorted({normalize_n_terminal(e.n_terminal) or "free" for e in l_sub})
            m_cterm = sorted({normalize_c_terminal(e.c_terminal) or "free" for e in m_sub})
            l_cterm = sorted({normalize_c_terminal(e.c_terminal) or "free" for e in l_sub})
            if not (set(m_nterm) & set(l_nterm)) or not (set(m_cterm) & set(l_cterm)):
                terminal_mismatches.append(
                    {
                        "pmid": pmid,
                        "sequence": seq,
                        "manual_n": ", ".join(m_nterm),
                        "llm_n": ", ".join(l_nterm),
                        "manual_c": ", ".join(m_cterm),
                        "llm_c": ", ".join(l_cterm),
                    }
                )

    return {
        "covered_pmids": len(covered_pmids),
        "sequence_gaps": sequence_gaps,
        "morphology_mismatches": morphology_mismatches,
        "terminal_mismatches": terminal_mismatches,
    }


def _parse_id_list(val: Any) -> Any:
    if val is None or val == "":
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, list):
        return [int(x) for x in val]
    if isinstance(val, str):
        parts = [int(x.strip()) for x in val.split(",") if x.strip()]
        if len(parts) == 1:
            return parts[0]
        return parts or None
    return val


def _build_filter_kwargs(params: Dict[str, Any]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if params.get("limit") not in (None, "", 0):
        kwargs["limit"] = int(params["limit"])
    if params.get("offset") not in (None, ""):
        off = int(params["offset"])
        if off > 0:
            kwargs["offset"] = off
    if params.get("status"):
        kwargs["status"] = params["status"]
    if params.get("dataset_subset"):
        kwargs["dataset_subset"] = params["dataset_subset"]
    if params.get("run_identifier") not in (None, ""):
        kwargs["run_identifier"] = int(params["run_identifier"])
    if params.get("paper_id") not in (None, ""):
        kwargs["paper_id"] = _parse_id_list(params["paper_id"])
    if params.get("id") not in (None, ""):
        parsed = _parse_id_list(params["id"])
        if parsed is not None:
            kwargs["id"] = parsed
    return kwargs


def _execute_step(step_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    step = step_name.strip().lower()
    run_id = params.get("run_identifier")
    run_identifier = int(run_id) if run_id not in (None, "") else int(time.time())
    log_to_file = bool(params.get("log_to_file", True))

    if step == "visualization":
        from peptide_extractor.logging_utils import step_logger
        from peptide_extractor.visualization import visualize

        filter_kwargs = _build_filter_kwargs(params)
        ops = params.get("operations") or []
        db_path = params.get("db_path")
        target_engine = _get_target_engine(db_path)
        session_id = params.get("session_id")
        if params.get("output_dir"):
            output_dir = Path(params["output_dir"])
        elif session_id:
            safe_sid = "".join(c for c in str(session_id) if c.isalnum() or c in "-_")
            output_dir = (
                get_project_root()
                / "data"
                / "diagrams"
                / "sessions"
                / safe_sid
                / str(run_identifier)
            )
        else:
            output_dir = get_project_root() / "data" / "diagrams" / str(run_identifier)
        limit = filter_kwargs.pop("limit", None)
        offset = filter_kwargs.pop("offset", 0)

        with step_logger("visualization", run_identifier, enabled=log_to_file):
            init_db(target_engine)
            with get_session_context(db_engine=target_engine) as session:
                results = visualize(
                    operations=ops,
                    model=params.get("model", "peptide_entry"),
                    session=session,
                    limit=limit,
                    offset=offset,
                    output_dir=output_dir,
                    save=bool(params.get("save", True)),
                    show=False,
                    file_format=params.get("file_format", "png"),
                    dpi=int(params.get("dpi", 150)),
                    **filter_kwargs,
                )
        return {
            "step": "visualization",
            "run_identifier": run_identifier,
            "diagrams": [
                {
                    "operation": op.value,
                    "record_count": res.record_count,
                    "output_path": str(res.output_path) if res.output_path else None,
                }
                for op, res in results.items()
            ],
        }

    from peptide_extractor.pipeline import (
        NCBI_SEARCH_QUERIES_V3,
        NCBI_SEARCH_QUERY_V1,
        NCBI_SEARCH_QUERY_V2,
        SCOPUS_SEARCH_QUERY_V1,
        deduplicate_by_doi,
        fetch_paper_fulltexts,
        find_abstracts_by_doi,
        remove_empty_abstract_title_papers,
        retrieve_scopus_by_query,
        retrive_ncbi_by_query,
        run_bulk_relevance_screening,
        run_evaluation,
        run_peptide_extraction,
    )
    from peptide_extractor.providers import (
        NCBIProvider,
        OpenAlexProvider,
        ScopusProvider,
    )

    ncbi_api_key = os.getenv("NCBI_API_KEY")
    open_alex_api_key = os.getenv("OPEN_ALEX_API_KEY")
    scopus_api_key = os.getenv("SCOPUS_API_KEY")

    if step == "search":
        source = params.get("source", "ncbi").lower()
        if source == "scopus":
            provider = ScopusProvider(api_key=scopus_api_key)
            query = params.get("query") or SCOPUS_SEARCH_QUERY_V1
            rid = retrieve_scopus_by_query(
                provider,
                query=query,
                save=bool(params.get("save", True)),
                run_identifier=run_identifier,
                log_to_file=log_to_file,
            )
            return {"step": "search", "source": "scopus", "run_identifier": rid}

        preset = params.get("preset", "custom")
        queries = params.get("queries") or []
        if preset == "V1":
            queries = [NCBI_SEARCH_QUERY_V1]
        elif preset == "V2":
            queries = [NCBI_SEARCH_QUERY_V2]
        elif preset == "V3":
            queries = list(NCBI_SEARCH_QUERIES_V3)
        elif isinstance(queries, str):
            queries = [q.strip() for q in queries.splitlines() if q.strip()]
        if not queries:
            queries = [NCBI_SEARCH_QUERY_V1]

        ncbi_provider = NCBIProvider(
            api_key=ncbi_api_key,
            batch_size=int(params.get("batch_size", 100)),
        )
        rid = retrive_ncbi_by_query(
            ncbi_provider,
            db=params.get("db", "pmc"),
            query_list=queries,
            save=bool(params.get("save", True)),
            run_identifier=run_identifier,
            log_to_file=log_to_file,
        )
        return {"step": "search", "source": "ncbi", "run_identifier": rid}

    if step == "deduplicate":
        removed = deduplicate_by_doi(
            normalize=bool(params.get("normalize", True)),
            remove_empty=bool(params.get("remove_empty", True)),
        )
        return {"step": "deduplicate", "removed_count": removed}

    if step == "find_abstracts":
        find_abstracts_by_doi(open_alex_api_key)
        return {"step": "find_abstracts", "status": "done"}

    if step == "clean_empty":
        removed = remove_empty_abstract_title_papers()
        return {"step": "clean_empty", "removed_count": removed}

    if step == "relevance":
        filter_kwargs = _build_filter_kwargs(params)
        success, fails, rid = run_bulk_relevance_screening(
            model_name=params.get("model_name", "gemini-3.5-flash-lite"),
            provider=params.get("provider", "google"),
            batch_size=int(params.get("batch_size", 10)),
            delay_seconds=float(params.get("delay_seconds", 2.0)),
            run_identifier=run_identifier,
            log_to_file=log_to_file,
            max_retries=int(params.get("max_retries", 0)),
            retry_delay=float(params.get("retry_delay", 2.0)),
            **filter_kwargs,
        )
        return {
            "step": "relevance",
            "success_count": len(success),
            "failed_ids": fails,
            "run_identifier": rid,
        }

    if step in {"fetch", "fetch_fulltext"}:
        filter_kwargs = _build_filter_kwargs(params)
        ncbi_provider = NCBIProvider(
            api_key=ncbi_api_key,
            batch_size=int(params.get("batch_size", 100)),
        )
        open_alex_provider = OpenAlexProvider(api_key=open_alex_api_key)
        success_count, fail_count, rid = fetch_paper_fulltexts(
            ncbi_provider=ncbi_provider,
            open_alex_provider=open_alex_provider,
            skip_existing_content=bool(params.get("skip_existing_content", True)),
            content_format=params.get("content_format", "xml"),
            run_identifier=run_identifier,
            log_to_file=log_to_file,
            max_retries=int(params.get("max_retries", 0)),
            retry_delay=float(params.get("retry_delay", 2.0)),
            **filter_kwargs,
        )
        return {
            "step": "fetch_fulltext",
            "success_count": success_count,
            "fail_count": fail_count,
            "run_identifier": rid,
        }

    if step == "extraction":
        filter_kwargs = _build_filter_kwargs(params)
        content_format = params.get("content_format") or None
        table_provider = params.get("table_provider") or None
        table_model_name = params.get("table_model_name") or None
        fails, rid = run_peptide_extraction(
            save=bool(params.get("save", True)),
            provider=params.get("provider", "google"),
            model_name=params.get("model_name", "gemini-3.5-flash-lite"),
            delay_seconds=float(params.get("delay_seconds", 2.0)),
            run_identifier=run_identifier,
            log_to_file=log_to_file,
            content_format=content_format,
            pass_pdf_directly=bool(params.get("pass_pdf_directly", False)),
            tables_as_images=bool(params.get("tables_as_images", False)),
            images_as_images=bool(params.get("images_as_images", False)),
            table_image_layout=params.get("table_image_layout", "interleaved"),
            factored_extraction=bool(params.get("factored_extraction", True)),
            table_provider=table_provider,
            table_model_name=table_model_name,
            max_retries=int(params.get("max_retries", 0)),
            retry_delay=float(params.get("retry_delay", 2.0)),
            **filter_kwargs,
        )
        return {
            "step": "extraction",
            "failed_paper_ids": fails,
            "run_identifier": rid,
        }

    if step == "evaluation":
        filter_kwargs = _build_filter_kwargs(params)
        fails, rid = run_evaluation(
            save=bool(params.get("save", True)),
            run_identifier=run_identifier,
            log_to_file=log_to_file,
            max_retries=int(params.get("max_retries", 0)),
            retry_delay=float(params.get("retry_delay", 2.0)),
            **filter_kwargs,
        )
        return {
            "step": "evaluation",
            "failed_entry_ids": fails,
            "run_identifier": rid,
        }

    raise ValueError(f"Unknown pipeline step: '{step_name}'")


def run_step_job(step_name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Submit a single pipeline step as a background job."""
    job = job_manager.submit(
        f"step:{step_name}",
        _execute_step,
        step_name,
        params or {},
    )
    return job.to_dict()


def _execute_config_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    steps = cfg.get("steps", [])
    global_log = bool(
        cfg.get("log_to_file", cfg.get("save_logs", cfg.get("file_logging", True)))
    )
    results: List[Dict[str, Any]] = []
    for step_name in steps:
        step_cfg = dict(cfg.get(step_name, {}) or {})
        kwargs_cfg = step_cfg.pop("kwargs", {}) or {}
        merged = {**step_cfg, **kwargs_cfg}
        merged.setdefault("log_to_file", global_log)
        if "batch_size" not in merged and "ncbi_batch_size" in cfg:
            merged["batch_size"] = cfg["ncbi_batch_size"]
        res = _execute_step(step_name, merged)
        results.append(res)
    return {"steps_executed": steps, "results": results}


def run_config_pipeline_job(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Submit a full YAML config pipeline run as a background job."""
    job = job_manager.submit("pipeline:config", _execute_config_pipeline, cfg)
    return job.to_dict()


def ingest_uploaded_pdfs_job(
    files: List[Tuple[str, bytes]],
    skip_existing_content: bool = True,
    cache_locally: bool = True,
    source: str = "manual",
) -> Dict[str, Any]:
    """Save uploaded PDFs to a temporary folder and run ingest_manual_pdfs."""
    if not files:
        raise ValueError("No PDF files provided.")

    def _run_ingest() -> Dict[str, Any]:
        from peptide_extractor.pipeline import ingest_manual_pdfs

        with tempfile.TemporaryDirectory(prefix="peptide_pdfs_") as tmpdir:
            tmp_path = Path(tmpdir)
            for filename, content in files:
                safe_name = Path(filename).name
                (tmp_path / safe_name).write_bytes(content)
            return ingest_manual_pdfs(
                pdf_dir=tmp_path,
                skip_existing_content=skip_existing_content,
                cache_locally=cache_locally,
                source=source,
                log_to_file=True,
            )

    job = job_manager.submit(
        f"pdf_ingest ({len(files)} files)",
        _run_ingest,
    )
    return job.to_dict()


def find_sync_db_scripts() -> List[str]:
    """Discover sync_db.py in common project locations."""
    root = get_project_root()
    candidates = [
        root / "sync_db.py",
        root / "data" / "sync_db.py",
        root / "scripts" / "sync_db.py",
        root / "src" / "peptide_extractor" / "sync_db.py",
    ]
    return [str(p) for p in candidates if p.is_file()]


def run_sync_db_job(
    script_path: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run sync_db.py as a background subprocess job."""
    root = get_project_root()
    target = Path(script_path) if script_path else None
    if target is None:
        found = find_sync_db_scripts()
        if not found:
            raise FileNotFoundError(
                "No sync_db.py script found in repo root, data/, or scripts/. "
                "Provide an explicit path or use the built-in DB Download/Upload tools."
            )
        target = Path(found[0])
    elif not target.is_absolute():
        target = (root / target).resolve()

    if not target.is_file():
        raise FileNotFoundError(f"sync_db script not found: {target}")

    cmd = [sys.executable, str(target), *(extra_args or [])]
    job = job_manager.submit_subprocess(f"sync_db:{target.name}", cmd, cwd=root)
    return job.to_dict()


def run_init_db() -> Dict[str, Any]:
    init_db()
    return {"status": "ok", "db_path": str(get_db_file_path())}


def run_alembic_upgrade_job() -> Dict[str, Any]:
    root = get_project_root()
    cmd = [sys.executable, "-m", "alembic", "upgrade", "head"]
    job = job_manager.submit_subprocess("alembic:upgrade_head", cmd, cwd=root)
    return job.to_dict()


def replace_db_file(raw_bytes: bytes) -> Dict[str, Any]:
    """Backup and replace the local SQLite database file."""
    db_path = get_db_file_path()
    if db_path is None:
        raise ValueError("Database replacement is only supported for SQLite databases.")
    if not raw_bytes.startswith(b"SQLite format 3\x00"):
        raise ValueError("Uploaded file does not appear to be a valid SQLite 3 database.")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: Optional[Path] = None
    if db_path.exists():
        backup_path = db_path.with_suffix(f".db.bak.{int(time.time())}")
        shutil.copy2(db_path, backup_path)

    tmp_path = db_path.with_suffix(".db.tmp")
    tmp_path.write_bytes(raw_bytes)
    os.replace(tmp_path, db_path)

    from peptide_extractor.db import database as db_mod

    db_mod.engine.dispose()

    return {
        "status": "replaced",
        "db_path": str(db_path),
        "backup_path": str(backup_path) if backup_path else None,
        "size_bytes": db_path.stat().st_size,
    }


def list_log_files() -> List[Dict[str, Any]]:
    """List persisted step log files in the log directory."""
    log_dir = get_default_log_dir()
    if not log_dir.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for path in sorted(log_dir.rglob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True):
        rel = path.relative_to(log_dir)
        step = rel.parts[0] if len(rel.parts) > 1 else "root"
        entries.append(
            {
                "step": step,
                "filename": path.name,
                "relative_path": str(rel),
                "size_bytes": path.stat().st_size,
                "modified_at": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )
    return entries


def read_log_file(step: str, filename: str, tail: int = 500) -> Dict[str, Any]:
    log_dir = get_default_log_dir().resolve()
    target = (log_dir / step / filename).resolve()
    if not str(target).startswith(str(log_dir)) or not target.is_file():
        raise FileNotFoundError(f"Log file not found: {step}/{filename}")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    if tail > 0:
        lines = lines[-tail:]
    return {"step": step, "filename": filename, "lines": lines}


def get_visualization_catalog() -> Dict[str, Any]:
    """Return available visualization operations and their supported DB models."""
    catalog: List[Dict[str, Any]] = []
    for op in VisualizationOperation:
        spec = VISUALIZATION_REGISTRY[op]
        catalog.append(
            {
                "operation": op.value,
                "models": [m.__tablename__ for m in spec.supported_models],
                "description": spec.description,
            }
        )
    return {"operations": catalog}


def list_visualizations(session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    diagrams_dir = get_project_root() / "data" / "diagrams"
    if session_id:
        safe_sid = "".join(c for c in str(session_id) if c.isalnum() or c in "-_")
        search_root = diagrams_dir / "sessions" / safe_sid
    else:
        search_root = diagrams_dir
    if not search_root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(
        search_root.rglob("*"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
            rel = path.relative_to(diagrams_dir)
            items.append(
                {
                    "relative_path": str(rel),
                    "filename": path.name,
                    "size_bytes": path.stat().st_size,
                    "modified_at": datetime.fromtimestamp(
                        path.stat().st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
    return items


def read_visualization_image(rel_path: str) -> bytes:
    diagrams_dir = (get_project_root() / "data" / "diagrams").resolve()
    target = (diagrams_dir / rel_path).resolve()
    if not str(target).startswith(str(diagrams_dir)) or not target.is_file():
        raise FileNotFoundError(f"Visualization not found: {rel_path}")
    return target.read_bytes()
