"""Experiment harness: specs, LLM response cache, run registry, scoring and comparison.

See docs/project_notes/experiment_harness.md.
"""

from peptide_extractor.experiments.runtime import (
    CacheMode,
    ExperimentRuntime,
    LLMCache,
    UsageTracker,
    activate_runtime,
    current_runtime,
)
from peptide_extractor.experiments.spec import BenchmarkSettings, ExperimentSpec, load_spec

__all__ = [
    "BenchmarkSettings",
    "CacheMode",
    "ExperimentRuntime",
    "ExperimentSpec",
    "LLMCache",
    "UsageTracker",
    "activate_runtime",
    "current_runtime",
    "load_spec",
]
