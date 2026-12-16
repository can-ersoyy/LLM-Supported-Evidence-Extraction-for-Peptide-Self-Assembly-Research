"""Where do the agentic pipeline's unmatched (false-positive) rows come from?

Reads the rows of finished runs and groups their `llm_only` rows, so precision work can start with
the biggest group instead of a guess. No LLM calls.

    uv run python experiments/scripts/fp_analysis.py gemini            # all repeats of an experiment
    uv run python experiments/scripts/fp_analysis.py gemini --corpus dev10

Groups (per repeat, then averaged):
  extra sequence      the sequence has no golden row in that paper at all (curator omission, or a
                      sequence we invented / mis-read)
  extra condition     the sequence exists in golden and every golden row of it is already matched:
                      one more condition for a peptide the curators did curate
  displaced           golden rows of that sequence are still unmatched: same peptide, conditions too
                      different to pair (wrong pH / temperature / solvent, or a duplicate of a matched row)
Each group is also split by evidence source (prose / table / figure) and by none vs assembling.
"""

from __future__ import annotations

import argparse
import collections
import csv
import statistics
from pathlib import Path

from sqlmodel import select

from peptide_extractor.db.database import get_session_context, init_db
from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus
from peptide_extractor.experiments.runner import run_output_dir


def classify(rows: list[dict]) -> list[dict]:
    """Tag every `llm_only` row with its group; returns those rows."""
    golden_seqs: set[tuple[str, str]] = set()
    unmatched_golden: collections.Counter = collections.Counter()
    for r in rows:
        if r["status"] in ("matched", "missed"):
            golden_seqs.add((r["pmid"], r["sequence"]))
        if r["status"] == "missed":
            unmatched_golden[(r["pmid"], r["sequence"])] += 1

    out = []
    for r in rows:
        if r["status"] != "llm_only":
            continue
        key = (r["pmid"], r["sequence"])
        if key not in golden_seqs:
            group = "extra sequence"
        elif unmatched_golden[key] > 0:
            group = "displaced"
        else:
            group = "extra condition"
        out.append({**r, "group": group})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--corpus", default=None, help="Only runs on this corpus.")
    args = ap.parse_args()

    init_db()
    with get_session_context() as s:
        stmt = (
            select(ExtractionRun)
            .where(ExtractionRun.experiment_name == args.experiment)
            .where(ExtractionRun.status == ExtractionRunStatus.DONE)
        )
        if args.corpus:
            stmt = stmt.where(ExtractionRun.corpus == args.corpus)
        runs = list(s.exec(stmt.order_by(ExtractionRun.repeat_index)).all())  # type: ignore[arg-type]
        if not runs:
            raise SystemExit(f"No finished runs for '{args.experiment}'.")
        paths = [(r.repeat_index, run_output_dir(r) / "rows.csv") for r in runs]

    per_repeat: list[list[dict]] = []
    totals: list[int] = []
    for rep, path in paths:
        if not path.exists():
            print(f"  (repeat {rep}: no rows.csv)")
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f))
        fps = classify(rows)
        per_repeat.append(fps)
        totals.append(sum(1 for r in rows if r["status"] == "llm_only"))
        n_llm = sum(1 for r in rows if r["status"] in ("matched", "llm_only"))
        n_match = sum(1 for r in rows if r["status"] == "matched")
        print(f"repeat {rep}: {n_llm} predicted rows, {n_match} matched, {len(fps)} unmatched "
              f"(precision {100 * n_match / n_llm:.1f}%)")

    if not per_repeat:
        raise SystemExit("No rows.csv found for any repeat.")

    def table(title: str, key) -> None:
        print(f"\n{title}")
        counts = [collections.Counter(key(r) for r in fps) for fps in per_repeat]
        keys = sorted({k for c in counts for k in c}, key=lambda k: -statistics.fmean(c[k] for c in counts))
        width = max(len(str(k)) for k in keys) + 2
        for k in keys:
            vals = [c[k] for c in counts]
            mean = statistics.fmean(vals)
            share = 100 * mean / statistics.fmean(totals) if any(totals) else 0
            spread = f"  ({'/'.join(map(str, vals))})" if len(vals) > 1 else ""
            print(f"  {str(k):<{width}} {mean:6.1f} rows  {share:5.1f}%{spread}")

    print(f"\nUnmatched rows per repeat: {'/'.join(map(str, totals))} "
          f"(mean {statistics.fmean(totals):.1f})")
    table("By group:", lambda r: r["group"])
    table("By evidence source:", lambda r: r["llm_source"] or "unknown")
    table("By group x source:", lambda r: f"{r['group']} / {r['llm_source'] or 'unknown'}")
    table("Assembling vs none:", lambda r: "none" if r["is_none"] == "True" else "assembling")
    table("Papers (top):", lambda r: r["pmid"])


if __name__ == "__main__":
    main()
