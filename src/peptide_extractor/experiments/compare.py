"""Leaderboard (`list`) and side-by-side comparison (`diff`) of experiments."""

from __future__ import annotations

import csv
import fnmatch
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from sqlmodel import Session, select

from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus
from peptide_extractor.experiments.runner import run_output_dir
from peptide_extractor.experiments.scoring import HEADLINE_METRICS

# Per-paper condition-F1 change counted as better/worse beyond this absolute delta.
PER_PAPER_DELTA = 0.02


@dataclass
class RunGroup:
    """All finished repeats selected by one selector (experiment name, run id, or name#repeat)."""

    label: str
    runs: list[ExtractionRun]

    @property
    def n(self) -> int:
        return len(self.runs)

    def metric_values(self, key: str) -> list[float]:
        vals = []
        for r in self.runs:
            v = json.loads(r.metrics_json or "{}").get(key)
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return vals

    def stat(self, key: str) -> Optional[tuple[float, float, float]]:
        vals = self.metric_values(key)
        if not vals:
            return None
        return statistics.fmean(vals), min(vals), max(vals)

    def cost_per_paper(self) -> Optional[float]:
        costs = []
        for r in self.runs:
            n = len(json.loads(r.pmids_json or "[]"))
            if r.cost_usd is not None and n:
                costs.append(r.cost_usd / n)
        return statistics.fmean(costs) if costs else None

    def tokens_per_paper(self) -> Optional[float]:
        vals = []
        for r in self.runs:
            n = len(json.loads(r.pmids_json or "[]"))
            if r.tokens_in is not None and n:
                vals.append(((r.tokens_in or 0) + (r.tokens_out or 0)) / n)
        return statistics.fmean(vals) if vals else None


def select_runs(session: Session, selector: str) -> RunGroup:
    """Resolve ``name`` (all done repeats), ``name#2`` (one repeat) or a numeric run id."""
    base = select(ExtractionRun).where(ExtractionRun.status == ExtractionRunStatus.DONE)
    if selector.isdigit():
        runs = list(session.exec(base.where(ExtractionRun.run_identifier == int(selector))).all())
    elif "#" in selector:
        name, rep = selector.split("#", 1)
        runs = list(
            session.exec(
                base.where(ExtractionRun.experiment_name == name, ExtractionRun.repeat_index == int(rep))
            ).all()
        )
    else:
        runs = list(session.exec(base.where(ExtractionRun.experiment_name == selector)).all())
    if not runs:
        raise KeyError(f"No finished runs match '{selector}'.")
    runs.sort(key=lambda r: r.run_identifier)
    return RunGroup(label=selector, runs=runs)


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------


def _pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{v * 100:.1f}"


def _fmt_stat(st: Optional[tuple[float, float, float]], n: int, as_pct: bool = True) -> str:
    if st is None:
        return "-"
    mean, lo, hi = st
    f = (lambda x: f"{x * 100:.1f}") if as_pct else (lambda x: f"{x:.3f}")
    return f(mean) if n == 1 else f"{f(mean)} ({f(lo)}–{f(hi)})"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)] if rows else [len(h) for h in headers]
    line = lambda cells: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))  # noqa: E731
    return "\n".join([line(headers), "  ".join("-" * w for w in widths)] + [line(r) for r in rows])


# --------------------------------------------------------------------------------------
# list
# --------------------------------------------------------------------------------------


_LIST_METRICS = ("sequence_f1", "assembling_recall", "none_recall", "condition_precision",
                 "condition_f1", "pm_avg_norm_accuracy", "recall_from_figure", "adj_condition_f1")


def format_leaderboard(
    session: Session, *, corpus: Optional[str] = None, name_glob: Optional[str] = None
) -> str:
    runs = session.exec(select(ExtractionRun).where(ExtractionRun.status == ExtractionRunStatus.DONE)).all()
    by_name: dict[str, list[ExtractionRun]] = defaultdict(list)
    for r in runs:
        if corpus and r.corpus != corpus:
            continue
        if name_glob and not fnmatch.fnmatch(r.experiment_name, name_glob):
            continue
        by_name[r.experiment_name].append(r)

    labels = {k: lbl for k, lbl, _ in HEADLINE_METRICS}
    headers = ["experiment", "n", "corpus", *[labels[k] for k in _LIST_METRICS], "$/paper", "first run"]
    rows = []
    for name, rs in sorted(by_name.items(), key=lambda kv: min(r.run_identifier for r in kv[1])):
        g = RunGroup(name, sorted(rs, key=lambda r: r.run_identifier))
        cpp = g.cost_per_paper()
        legacy = " (legacy)" if all(r.is_legacy for r in rs) else ""
        dirty = " *dirty" if any(r.git_dirty for r in rs) else ""
        rows.append(
            [
                name + legacy + dirty,
                str(g.n),
                ",".join(sorted({r.corpus or "?" for r in rs})),
                *[_fmt_stat(g.stat(k), len(g.metric_values(k))) for k in _LIST_METRICS],
                "-" if cpp is None else f"{cpp:.4f}",
                str(g.runs[0].run_identifier),
            ]
        )
    if not rows:
        return "No finished runs."
    return _table(headers, rows) + "\n\nValues in %; ranges are min–max over repeats."


# --------------------------------------------------------------------------------------
# diff
# --------------------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _match_rates(group: RunGroup) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Per golden row (manual_id): fraction of repeats in which it was matched + one row for display."""
    hits: Counter[str] = Counter()
    info: dict[str, dict[str, Any]] = {}
    for r in group.runs:
        for row in _read_csv(run_output_dir(r) / "rows.csv"):
            mid = row.get("manual_id")
            if not mid:
                continue
            info.setdefault(mid, row)
            if row.get("status") == "matched":
                hits[mid] += 1
                if row.get("llm_source"):
                    info[mid] = row  # prefer a matched row so the source is shown
    return {mid: hits[mid] / group.n for mid in info}, info


def _per_pmid_f1(group: RunGroup) -> dict[str, float]:
    vals: dict[str, list[float]] = defaultdict(list)
    for r in group.runs:
        for row in _read_csv(run_output_dir(r) / "per_pmid.csv"):
            try:
                vals[row["pmid"]].append(float(row["condition_f1"]))
            except (KeyError, ValueError):
                continue
    return {k: statistics.fmean(v) for k, v in vals.items() if v}


def format_diff(session: Session, sel_a: str, sel_b: str, *, show_rows: bool = False,
                pmid: Optional[str] = None, max_rows: int = 40) -> str:
    a, b = select_runs(session, sel_a), select_runs(session, sel_b)
    out: list[str] = []

    corp_a = {r.corpus for r in a.runs}
    corp_b = {r.corpus for r in b.runs}
    if corp_a != corp_b:
        out.append(f"WARNING: different corpora ({', '.join(sorted(map(str, corp_a)))} vs "
                   f"{', '.join(sorted(map(str, corp_b)))}); metrics are not directly comparable.\n")
    bench_a = {json.dumps(json.loads(r.spec_json or "{}").get("benchmark"), sort_keys=True) for r in a.runs}
    bench_b = {json.dumps(json.loads(r.spec_json or "{}").get("benchmark"), sort_keys=True) for r in b.runs}
    if bench_a != bench_b:
        out.append("WARNING: benchmark settings differ between the two sides.\n")
    for key, label in (
        ("scored_pmids", "scored_pmids"),
        ("covered_pmids", "covered_pmids"),
        ("adj_scored_pmids", "adj_scored_pmids"),
        ("audit_run_identifier", "audit_run_identifier"),
    ):
        va = sorted({json.loads(r.metrics_json or "{}").get(key) for r in a.runs if json.loads(r.metrics_json or "{}").get(key) is not None})
        vb = sorted({json.loads(r.metrics_json or "{}").get(key) for r in b.runs if json.loads(r.metrics_json or "{}").get(key) is not None})
        if va and vb and va != vb:
            out.append(f"WARNING: {label} differs ({va} vs {vb}).\n")
    for grp in (a, b):
        for r in grp.runs:
            m = json.loads(r.metrics_json or "{}")
            sp, cp, asp = m.get("scored_pmids"), m.get("covered_pmids"), m.get("adj_scored_pmids")
            if isinstance(sp, int) and isinstance(cp, int) and cp < sp:
                out.append(f"WARNING: {grp.label} run {r.run_identifier} covers {cp}/{sp} scored PMIDs.\n")
            if isinstance(sp, int) and isinstance(asp, int) and asp < sp:
                out.append(f"WARNING: {grp.label} run {r.run_identifier} has adj_scored_pmids={asp} < scored_pmids={sp}.\n")
            pm_nf = m.get("pm_num_fields_evaluated")
            if isinstance(pm_nf, int) and pm_nf < 4:
                out.append(f"WARNING: {grp.label} run {r.run_identifier} evaluates only {pm_nf}/4 PeptideMiner numeric fields.\n")

    headers = ["metric", f"{a.label} (n={a.n})", f"{b.label} (n={b.n})", "Δ", ""]
    rows = []
    for key, label, higher_better in HEADLINE_METRICS:
        sa, sb = a.stat(key), b.stat(key)
        na, nb = len(a.metric_values(key)), len(b.metric_values(key))
        if sa is None and sb is None:
            continue
        as_pct = "mae" not in key
        delta = note = ""
        if sa and sb:
            d = sb[0] - sa[0]
            delta = f"{d * 100:+.1f}" if as_pct else f"{d:+.3f}"
            spread = max(sa[2] - sa[1], sb[2] - sb[1])
            if (na > 1 or nb > 1) and abs(d) > 1e-9:
                if abs(d) <= spread:
                    note = "~noise"
                elif na > 1 and nb > 1:
                    note = "better" if (d > 0) == higher_better else "worse"
        rows.append([label, _fmt_stat(sa, na, as_pct), _fmt_stat(sb, nb, as_pct), delta, note])

    cpa, cpb = a.cost_per_paper(), b.cost_per_paper()
    tpa, tpb = a.tokens_per_paper(), b.tokens_per_paper()
    rows.append(["$/paper", "-" if cpa is None else f"{cpa:.4f}", "-" if cpb is None else f"{cpb:.4f}",
                 f"{(cpb / cpa - 1) * 100:+.0f}%" if (cpa and cpb) else "", ""])
    rows.append(["tokens/paper", "-" if tpa is None else f"{tpa:,.0f}", "-" if tpb is None else f"{tpb:,.0f}",
                 f"{(tpb / tpa - 1) * 100:+.0f}%" if (tpa and tpb) else "", ""])
    out.append(_table(headers, rows))
    out.append("Values in %; ranges are min–max over repeats; '~noise' = |Δ| within the larger range.")
    if a.n == 1 and b.n == 1:
        out.append(
            "Single run on each side: noise is unknown. Identical configs have differed by ~5 pts "
            "(V3 rerun); add repeats (`experiment run ... --start-repeat 1 --repeats 2`) before trusting small Δ."
        )

    # Per paper
    fa, fb = _per_pmid_f1(a), _per_pmid_f1(b)
    common = sorted(set(fa) & set(fb))
    if common:
        better = [p for p in common if fb[p] - fa[p] > PER_PAPER_DELTA]
        worse = [p for p in common if fa[p] - fb[p] > PER_PAPER_DELTA]
        out.append(
            f"\nPapers (condition F1, |Δ|>{PER_PAPER_DELTA * 100:.0f} pts): "
            f"better {len(better)} / worse {len(worse)} / same {len(common) - len(better) - len(worse)}"
        )
        prow = [[p, _pct(fa[p]), _pct(fb[p]), f"{(fb[p] - fa[p]) * 100:+.1f}"]
                for p in sorted(common, key=lambda p: fb[p] - fa[p])]
        out.append(_table(["pmid", "F1 A", "F1 B", "Δ"], prow))

    # Golden rows gained / lost
    ra, info_a = _match_rates(a)
    rb, info_b = _match_rates(b)
    gained, lost = [], []
    for mid in set(ra) | set(rb):
        d = rb.get(mid, 0.0) - ra.get(mid, 0.0)
        row = info_b.get(mid) or info_a.get(mid) or {}
        if pmid and row.get("pmid") != pmid:
            continue
        if d >= 0.5:
            gained.append((mid, row, info_b.get(mid, {}).get("llm_source") or "?"))
        elif d <= -0.5:
            lost.append((mid, row, info_a.get(mid, {}).get("llm_source") or "?"))

    def _summary(items: list[tuple[str, dict[str, Any], str]]) -> str:
        c = Counter(("none" if r.get("is_none") == "True" else "assembling", src) for _, r, src in items)
        return ", ".join(f"{n} {kind} via {src}" for (kind, src), n in c.most_common()) or "-"

    out.append(f"\nGolden rows gained ({len(gained)}): {_summary(gained)}")
    out.append(f"Golden rows lost   ({len(lost)}): {_summary(lost)}")
    if show_rows:
        for title, items in (("GAINED", gained), ("LOST", lost)):
            if not items:
                continue
            out.append(f"\n{title}:")
            prow = [[r.get("pmid", ""), r.get("sequence", ""), "none" if r.get("is_none") == "True" else r.get("manual_type", ""),
                     r.get("concentration", ""), r.get("ph", ""), r.get("solution", ""), src]
                    for _, r, src in sorted(items, key=lambda x: (x[1].get("pmid", ""), x[1].get("sequence", "")))[:max_rows]]
            out.append(_table(["pmid", "sequence", "type", "conc", "pH", "solution", "source"], prow))
            if len(items) > max_rows:
                out.append(f"... {len(items) - max_rows} more")
    return "\n".join(out)


def plot_selectors(session: Session, selectors: Sequence[str]) -> tuple[list[int], dict[int, str], list[str]]:
    """Run ids, labels and the union of PMIDs for plotting a set of selectors."""
    ids: list[int] = []
    labels: dict[int, str] = {}
    pmids: set[str] = set()
    for sel in selectors:
        g = select_runs(session, sel)
        for r in g.runs:
            ids.append(r.run_identifier)
            labels[r.run_identifier] = r.experiment_name if g.n == 1 else f"{r.experiment_name} #{r.repeat_index}"
            pmids.update(json.loads(r.pmids_json or "[]"))
    return ids, labels, sorted(pmids)
