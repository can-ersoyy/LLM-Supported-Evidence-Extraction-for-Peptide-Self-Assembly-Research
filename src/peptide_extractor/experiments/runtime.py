"""Process-wide experiment runtime: LLM response cache + per-stage usage accounting.

`LLMController` consults :func:`current_runtime` on every call. Outside an experiment
(``activate_runtime`` not entered) it returns ``None`` and LLM calls behave exactly as before.

A module-level global (guarded by a lock) is used instead of a ``contextvars.ContextVar``
so worker threads (e.g. the golden auditor's ``ThreadPoolExecutor``) see the same runtime.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from pydantic import BaseModel


class CacheMode(str, Enum):
    """How the LLM response cache is used during a run."""

    READ_WRITE = "read_write"  # return hits, store misses (default)
    REFRESH = "refresh"  # ignore hits, overwrite with fresh responses
    OFF = "off"  # neither read nor write


# --------------------------------------------------------------------------------------
# Cache key
# --------------------------------------------------------------------------------------


def _normalize_for_hash(value: Any) -> Any:
    """Make message content JSON-serializable and compact (base64 payloads -> sha256)."""
    if isinstance(value, dict):
        return {k: _normalize_for_hash(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(v) for v in value]
    if isinstance(value, str) and len(value) > 4096:
        # Large strings are almost always base64 images/PDFs; hash them to keep keys cheap.
        return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
    if isinstance(value, bytes):
        return "sha256:" + hashlib.sha256(value).hexdigest()
    return value


def build_cache_key(
    *,
    provider: str,
    model_name: Optional[str],
    temperature: Optional[float],
    messages: list[Any],
    schema: Optional[type[BaseModel]],
    sample_index: int,
    model_options: Optional[dict[str, Any]] = None,
) -> str:
    """Content-addressed key: identical inputs -> identical key; any prompt edit -> new key.

    ``model_options`` (e.g. Ollama ``reasoning`` / ``num_predict``) only enter the key when
    non-empty, so keys of calls without extra options are unchanged.
    """
    serialized_messages = [
        {"role": type(m).__name__, "content": _normalize_for_hash(getattr(m, "content", m))}
        for m in messages
    ]
    payload = {
        "provider": (provider or "").lower().strip(),
        "model": model_name,
        "temperature": temperature,
        "messages": serialized_messages,
        "schema": schema.model_json_schema() if schema is not None else None,
        "sample_index": sample_index,
    }
    if model_options:
        payload["model_options"] = model_options
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# SQLite cache
# --------------------------------------------------------------------------------------


class LLMCache:
    """Tiny SQLite key-value store for structured LLM responses (thread-safe)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                usage TEXT,
                provider TEXT,
                model TEXT,
                stage TEXT,
                created_at REAL
            )"""
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS text_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
            "kind TEXT, created_at REAL)"
        )
        self._conn.commit()

    def get_text(self, key: str) -> Optional[str]:
        """Plain-text side cache (e.g. GROBID TEI XML), keyed like the LLM cache."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM text_cache WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def put_text(self, key: str, value: str, *, kind: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO text_cache VALUES (?, ?, ?, ?)", (key, value, kind, time.time())
            )
            self._conn.commit()

    def get(self, key: str) -> Optional[tuple[Any, dict[str, Any]]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value, usage FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), json.loads(row[1] or "{}")

    def put(
        self,
        key: str,
        value: Any,
        usage: dict[str, Any],
        *,
        provider: str = "",
        model: str = "",
        stage: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    json.dumps(value, default=str),
                    json.dumps(usage),
                    provider,
                    model,
                    stage,
                    time.time(),
                ),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --------------------------------------------------------------------------------------
# Usage accounting
# --------------------------------------------------------------------------------------


@dataclass
class StageUsage:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    models: list[str] = field(default_factory=list)


class UsageTracker:
    """Aggregates calls / tokens / latency per pipeline stage (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.stages: dict[str, StageUsage] = {}

    def record(
        self,
        stage: str,
        *,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_s: float = 0.0,
        cache_hit: bool = False,
    ) -> None:
        with self._lock:
            st = self.stages.setdefault(stage, StageUsage())
            st.calls += 1
            st.cache_hits += int(cache_hit)
            st.input_tokens += int(input_tokens or 0)
            st.output_tokens += int(output_tokens or 0)
            st.latency_s += float(latency_s or 0.0)
            if model and model not in st.models:
                st.models.append(model)

    def totals(self) -> StageUsage:
        total = StageUsage()
        with self._lock:
            for st in self.stages.values():
                total.calls += st.calls
                total.cache_hits += st.cache_hits
                total.input_tokens += st.input_tokens
                total.output_tokens += st.output_tokens
                total.latency_s += st.latency_s
        return total

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {k: asdict(v) for k, v in self.stages.items()}


# --------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------


@dataclass
class ExperimentRuntime:
    cache: Optional[LLMCache]
    cache_mode: CacheMode = CacheMode.READ_WRITE
    sample_index: int = 0
    usage: UsageTracker = field(default_factory=UsageTracker)


_RUNTIME: Optional[ExperimentRuntime] = None
_RUNTIME_LOCK = threading.Lock()


def current_runtime() -> Optional[ExperimentRuntime]:
    return _RUNTIME


@contextmanager
def activate_runtime(runtime: ExperimentRuntime) -> Iterator[ExperimentRuntime]:
    """Activate ``runtime`` for every LLMController call made inside the block."""
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is not None:
            raise RuntimeError("An experiment runtime is already active.")
        _RUNTIME = runtime
    try:
        yield runtime
    finally:
        with _RUNTIME_LOCK:
            _RUNTIME = None


def _extract_usage(raw_usage: Any) -> tuple[int, int]:
    """Read (input_tokens, output_tokens) from LangChain usage metadata dicts."""
    if not raw_usage:
        return 0, 0
    tin = tout = 0
    # UsageMetadataCallbackHandler.usage_metadata -> {model_name: {input_tokens, output_tokens, ...}}
    values = raw_usage.values() if all(isinstance(v, dict) for v in raw_usage.values()) else [raw_usage]
    for v in values:
        tin += int(v.get("input_tokens", 0) or 0)
        tout += int(v.get("output_tokens", 0) or 0)
    return tin, tout


def _serialize_result(res: Any) -> Optional[dict[str, Any]]:
    """Serialize a structured result for caching; returns None for uncacheable results."""
    if isinstance(res, BaseModel):
        return {"kind": "model", "data": res.model_dump(mode="json")}
    if isinstance(res, dict):
        return {"kind": "dict", "data": res}
    return None


def invoke_with_runtime(
    invoke: Callable[[Any], Any],
    *,
    stage: str,
    provider: str,
    model_name: Optional[str],
    temperature: Optional[float],
    messages: list[Any],
    schema: Optional[type[BaseModel]],
    callbacks: Optional[list[Any]] = None,
    model_options: Optional[dict[str, Any]] = None,
) -> Any:
    """Run ``invoke(config)`` through the active runtime's cache and usage tracker.

    Cache hits are returned as plain dicts; all ``LLMController`` methods already coerce
    dict results into ``structured_output`` instances.
    """
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    runtime = current_runtime()
    cbs = list(callbacks or [])

    if runtime is None:
        return invoke({"callbacks": cbs} if cbs else None)

    use_cache = (
        runtime.cache is not None and runtime.cache_mode != CacheMode.OFF and schema is not None
    )
    key = None
    if use_cache:
        key = build_cache_key(
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            messages=messages,
            schema=schema,
            sample_index=runtime.sample_index,
            model_options=model_options,
        )
        if runtime.cache_mode == CacheMode.READ_WRITE:
            hit = runtime.cache.get(key)  # type: ignore[union-attr]
            if hit is not None:
                value, usage = hit
                runtime.usage.record(
                    stage,
                    model=model_name or "",
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    latency_s=usage.get("latency_s", 0.0),
                    cache_hit=True,
                )
                return value["data"]

    usage_cb = UsageMetadataCallbackHandler()
    t0 = time.monotonic()
    res = invoke({"callbacks": cbs + [usage_cb]})
    latency = time.monotonic() - t0
    tin, tout = _extract_usage(usage_cb.usage_metadata)
    runtime.usage.record(
        stage, model=model_name or "", input_tokens=tin, output_tokens=tout, latency_s=latency
    )

    if use_cache and key is not None:
        serialized = _serialize_result(res)
        if serialized is not None:
            runtime.cache.put(  # type: ignore[union-attr]
                key,
                serialized,
                {"input_tokens": tin, "output_tokens": tout, "latency_s": latency},
                provider=provider,
                model=model_name or "",
                stage=stage,
            )
    return res


def cached_text(kind: str, key_parts: Any, compute: Callable[[], str]) -> str:
    """Cache a deterministic, slow, non-LLM text result (e.g. GROBID TEI) inside an experiment.

    Outside an experiment runtime, or with cache mode ``off``, this just calls ``compute()``.
    ``refresh`` recomputes and overwrites.
    """
    rt = current_runtime()
    if rt is None or rt.cache is None or rt.cache_mode == CacheMode.OFF:
        return compute()
    key = kind + ":" + hashlib.sha256(
        json.dumps(key_parts, sort_keys=True, default=str).encode()
    ).hexdigest()
    if rt.cache_mode == CacheMode.READ_WRITE:
        hit = rt.cache.get_text(key)
        if hit is not None:
            return hit
    value = compute()
    if isinstance(value, str):
        rt.cache.put_text(key, value, kind=kind)
    return value


def live_call_count() -> Optional[int]:
    """Number of LLM calls in the active runtime that were NOT cache hits (None outside a runtime)."""
    rt = current_runtime()
    if rt is None:
        return None
    t = rt.usage.totals()
    return t.calls - t.cache_hits

