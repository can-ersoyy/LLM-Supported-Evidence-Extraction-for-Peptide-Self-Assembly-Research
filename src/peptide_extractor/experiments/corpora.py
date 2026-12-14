"""Named PMID sets that experiment specs refer to via ``corpus: <name>``."""

from __future__ import annotations

from typing import Optional, Sequence

from peptide_extractor.golden_benchmark import DEV_BENCHMARK_PMIDS, PEPTIDEMINER_TEST_PMIDS

CORPORA: dict[str, tuple[str, ...]] = {
    # Fast iteration set (530 golden rows: 253 assembling / 277 none).
    "dev10": tuple(DEV_BENCHMARK_PMIDS),
    # Held-out PeptideMiner test set (Yang et al.), comparable with published GPT-3.5 baselines.
    "pm_test23": tuple(PEPTIDEMINER_TEST_PMIDS),
    # pm_test23 without the 3 papers it shares with dev10 (25068387, 25391268, 25694059): strictly held out.
    "pm_test20": tuple(p for p in PEPTIDEMINER_TEST_PMIDS if p not in set(DEV_BENCHMARK_PMIDS)),
    # Two small dev papers that both contain assembling and `none` rows: end-to-end smoke check.
    "smoke2": ("25229206", "18052148"),
    # Table-heavy (20460796: ~240-cell screening table) + figure-heavy (18052148): table/figure model swaps.
    "visual2": ("20460796", "18052148"),
    # Prose-heavy dev papers (most golden rows come from the text): scout/prose model swaps.
    "prose2": ("25694059", "28767108"),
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
