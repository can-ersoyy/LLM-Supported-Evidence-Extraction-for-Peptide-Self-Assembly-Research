"""Named PMID sets that experiment specs refer to via ``corpus: <name>``."""

from __future__ import annotations

from typing import Optional, Sequence

from peptide_extractor.golden_benchmark import DEV_BENCHMARK_PMIDS, PEPTIDEMINER_TEST_PMIDS

CORPORA: dict[str, tuple[str, ...]] = {
    # Fast iteration set (530 golden rows: 253 assembling / 277 none).
    "dev10": tuple(DEV_BENCHMARK_PMIDS),
    # Held-out PeptideMiner test set (Yang et al.), comparable with published GPT-3.5 baselines.
    "pm_test23": tuple(PEPTIDEMINER_TEST_PMIDS),
    # Two small dev papers that both contain assembling and `none` rows: end-to-end smoke check.
    "smoke2": ("25229206", "18052148"),
}


def resolve_corpus(name: str) -> tuple[str, ...]:
    """Return PMIDs for a named corpus, or parse an inline comma-separated PMID list."""
    if name in CORPORA:
        return CORPORA[name]
    if all(part.strip().isdigit() for part in name.split(",")):
        return tuple(part.strip() for part in name.split(","))
    raise KeyError(f"Unknown corpus '{name}'. Known: {', '.join(sorted(CORPORA))}")


def guess_corpus_name(pmids: Sequence[str]) -> Optional[str]:
    """Name of the known corpus equal to ``pmids`` (used when importing legacy runs)."""
    target = set(pmids)
    for name, members in CORPORA.items():
        if set(members) == target:
            return name
    return None
