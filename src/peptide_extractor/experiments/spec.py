"""Experiment spec: YAML file describing one extraction configuration + how to score it."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from peptide_extractor.experiments.runtime import CacheMode

# Fields that describe an experiment but do not change its output; excluded from spec_hash.
_DESCRIPTIVE_FIELDS = {"name", "hypothesis", "notes", "repeats", "base", "cache"}


class BenchmarkSettings(BaseModel):
    """How a run is scored. Scoring never calls an LLM unless ``audit`` is true."""

    model_config = ConfigDict(extra="forbid")

    apply_assumptions: bool = True
    synthetic_sampling: bool = False
    min_similarity: float = 0.1
    # Run the (LLM-based) golden disagreement audit right after extraction.
    # Existing audits in the DB are always reused for audit-adjusted metrics, at no cost.
    audit: bool = False
    audit_provider: str = "google_genai"
    audit_model_name: str = "gemini-3.5-flash-lite"


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    hypothesis: Optional[str] = None
    notes: Optional[str] = None
    base: Optional[str] = None
    corpus: str = "dev10"
    repeats: int = Field(default=1, ge=1, le=10)
    cache: CacheMode = CacheMode.READ_WRITE
    # Passed through to pipeline.run_peptide_extraction(); `agentic_config` may be a dict
    # of AgenticExtractionConfig fields.
    extraction: dict[str, Any] = Field(default_factory=dict)
    benchmark: BenchmarkSettings = Field(default_factory=BenchmarkSettings)

    source_path: Optional[str] = Field(default=None, exclude=True)

    def hashable_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        return {k: v for k, v in data.items() if k not in _DESCRIPTIVE_FIELDS}

    @property
    def spec_hash(self) -> str:
        raw = json.dumps(self.hashable_dict(), sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path, _seen: Optional[set[Path]] = None) -> dict[str, Any]:
    seen = set(_seen or ())
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular `base:` chain at {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text()) or {}
    base_name = raw.get("base")
    if not base_name:
        return raw
    base_path = path.parent / f"{base_name}.yaml"
    if not base_path.exists():
        raise FileNotFoundError(f"Base spec '{base_name}' not found at {base_path}")
    base_raw = _load_raw(base_path, seen)
    # Descriptive fields are never inherited.
    for k in ("name", "hypothesis", "notes"):
        base_raw.pop(k, None)
    return _deep_merge(base_raw, raw)


def load_spec(path: str | Path, overrides: Optional[dict[str, Any]] = None) -> ExperimentSpec:
    """Load a spec YAML, resolving ``base:`` inheritance (same directory) and applying overrides."""
    p = Path(path)
    raw = _load_raw(p)
    if overrides:
        raw = _deep_merge(raw, {k: v for k, v in overrides.items() if v is not None})
    raw.setdefault("name", p.stem)
    spec = ExperimentSpec(**raw)
    spec.source_path = str(p)
    return spec
