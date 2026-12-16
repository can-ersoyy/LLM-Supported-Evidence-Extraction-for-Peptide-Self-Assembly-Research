"""pm_test20 benchmark: score the runs pinned in methods.yaml, plus the PeptideMiner baselines.

No LLM calls: reads the listed extraction_run rows (and the golden rows) from the DB. Diagrams for the
paper come later; the plots here are quick looks.

    uv run python experiments/benchmark_pm20/results.py      # writes to experiments/benchmark_pm20/results/

How repeats are combined: every listed run is a full, independent extraction, scored on its own on
pm_test20 (runs made on pm_test23 are rescored on the 20 papers); the table gives mean ± sample sd of
those per-run scores (F1 is averaged per run, not recomputed from mean P and R). PeptideMiner baselines
are their single published prediction set, scored with the same matcher.

Spread (pm20_spread.*): per method and metric, n, mean, sd, min, max, and a 95 % bootstrap CI that
resamples papers (with replacement) and recomputes each run's pooled metric from per-paper row
counts, averaged over runs. The CI therefore covers both which papers are in the test set and
run-to-run noise.

Audit-adjusted scores (Adj, adj_* columns) use the audits pinned in audits.yaml for AUDIT_JUDGE.

Outputs:
    pm20_results.csv / .md   one row per method (+ cost and time per paper), raw and audit-adjusted
    pm20_runs.csv            one row per run: every metric, raw and adj_*, with its audit run id
    pm20_per_paper.csv       one row per run and paper: row counts and per-paper scores (raw)
    pm20_audits.csv          every audit verdict of the pinned audits, pm_test20 papers only
    pm20_spread.csv / .md    mean, sd, min–max and bootstrap CI per method and metric
    pm20_paper_spread.md     per paper: matched rows across repeats, share of the run-to-run variance
    pm20_scores.png          Condition precision / recall / F1 per method (whiskers: ±1 sd)
    pm20_repeats.png         every repeat as a dot: stable vs noisy metrics
    pm20_cost.png            Condition F1 vs API cost per paper
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import yaml
from sqlmodel import select

from peptide_extractor.db.database import get_session_context, init_db
from peptide_extractor.db import GoldenDisagreementAudit
from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus
from peptide_extractor.experiments.corpora import CORPORA
from peptide_extractor.experiments.scoring import load_entries, score_entries, score_run
from peptide_extractor.experiments.spec import BenchmarkSettings
from peptide_extractor.golden_benchmark import load_peptideminer_paper_baselines

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
METHODS_FILE = HERE / "methods.yaml"
AUDITS_FILE = HERE / "audits.yaml"
AUDIT_JUDGE = "gemma4_local"  # judge (file stem in judges/) whose audits give the audit-adjusted scores
CORPUS = "pm_test20"  # pm_test23 without the 3 papers shared with dev10
PMIDS = CORPORA[CORPUS]
SETTINGS = BenchmarkSettings()  # same scoring as every spec (apply_assumptions, no synthetic sampling)
REPLAYED_CACHE_SHARE = 0.5  # a run with more cached calls than this replays an earlier run (warning)
N_BOOT = 2000


@dataclass
class Method:
    """One entry of methods.yaml: a method or pipeline version and its pinned runs."""

    id: str
    method: str
    model: str
    family: str  # colour: gemini | hybrid | local
    experiment: str
    run_ids: list[int]
    spec: str = ""
    git_sha: str = ""
    run_date: str = ""
    changes: str = ""
    dev10: str = ""


def load_audits(path: Path = AUDITS_FILE, judge: str = AUDIT_JUDGE) -> dict[int, int]:
    """run id -> audit run id for ``judge`` (from audits.yaml)."""
    data = yaml.safe_load(path.read_text()) or {}
    out: dict[int, int] = {}
    for a in data.get("audits") or []:
        if a.get("judge") == judge:
            if int(a["run_id"]) in out:
                raise ValueError(f"audits.yaml: two {judge} audits for run {a['run_id']}")
            out[int(a["run_id"])] = int(a["audit_run_id"])
    return out


def load_methods(path: Path = METHODS_FILE) -> list[Method]:
    """Methods in file order (= row order in the table and the figures, top to bottom)."""
    data = yaml.safe_load(path.read_text()) or {}
    fields = Method.__dataclass_fields__
    return [Method(**{k: str(v) if k in ("run_date",) else v for k, v in m.items() if k in fields})
            for m in data.get("methods") or []]


BASELINES = {
    "PeptideMiner Pretrained (GPT-3.5)": ("PeptideMiner (Yang et al.)", "GPT-3.5"),
    "PeptideMiner Fine-tuned (GPT-3.5)": ("PeptideMiner (Yang et al.)", "GPT-3.5 fine-tuned"),
}

# (key, column header, higher is better)
METRICS = [
    ("sequence_f1", "Seq F1"),
    ("assembling_recall", "Asm R"),
    ("none_recall", "None R"),
    ("condition_precision", "Cond P"),
    ("condition_recall", "Cond R"),
    ("condition_f1", "Cond F1"),
    ("pm_avg_norm_accuracy", "PM cat. acc"),
]
# Audit-adjusted (judge AUDIT_JUDGE, audits pinned in audits.yaml); "–" until a method is audited.
ADJ_METRICS = [
    ("adj_condition_precision", "Adj Cond P"),
    ("adj_condition_recall", "Adj Cond R"),
    ("adj_condition_f1", "Adj Cond F1"),
]


@dataclass
class Row:
    method: str
    model: str
    family: str
    experiment: str
    values: dict[str, list[float]] = field(default_factory=dict)  # metric -> one value per repeat
    run_ids: list[int] = field(default_factory=list)
    papers: list[dict[str, dict]] = field(default_factory=list)  # per repeat: pmid -> row counts
    audit_ids: list[Optional[int]] = field(default_factory=list)  # per repeat: pinned audit run
    run_metrics: list[dict] = field(default_factory=list)  # per repeat: every metric (raw + adj_*)
    per_pmid: list[list[dict]] = field(default_factory=list)  # per repeat: per-paper diagnostics

    @property
    def n(self) -> int:
        return len(self.run_ids) or 1

    def mean(self, key: str) -> Optional[float]:
        v = [x for x in self.values.get(key, []) if x is not None]
        return statistics.fmean(v) if v else None

    def sd(self, key: str) -> Optional[float]:
        v = [x for x in self.values.get(key, []) if x is not None]
        return statistics.stdev(v) if len(v) > 1 else None


def _add(row: Row, key: str, value: Optional[float]) -> None:
    row.values.setdefault(key, []).append(value)


COUNT_KEYS = ("manual_rows", "llm_rows", "matched_rows", "manual_none", "matched_none",
              "manual_assembling", "matched_assembling")


def _paper_counts(per_pmid: list[dict]) -> dict[str, dict]:
    return {d["pmid"]: {k: d[k] for k in COUNT_KEYS} for d in per_pmid}


def _pooled(counts: dict[str, dict], pmids) -> dict[str, Optional[float]]:
    """Pooled (micro) condition metrics over ``pmids``, recomputed from per-paper row counts."""
    tot = {k: sum(counts[p][k] for p in pmids if p in counts) for k in COUNT_KEYS}
    p = tot["matched_rows"] / tot["llm_rows"] if tot["llm_rows"] else 0.0
    r = tot["matched_rows"] / tot["manual_rows"] if tot["manual_rows"] else 0.0
    return {
        "condition_precision": p,
        "condition_recall": r,
        "condition_f1": 2 * p * r / (p + r) if p + r else 0.0,
        "none_recall": tot["matched_none"] / tot["manual_none"] if tot["manual_none"] else None,
        "assembling_recall": (
            tot["matched_assembling"] / tot["manual_assembling"] if tot["manual_assembling"] else None
        ),
    }


def collect() -> list[Row]:
    init_db()
    audits = load_audits()
    rows: list[Row] = []
    with get_session_context() as s:
        manual, _ = load_entries(s, -1, PMIDS)
        for label, entries in load_peptideminer_paper_baselines().items():
            method, model = BASELINES.get(label, (label, ""))
            row = Row(method, model, "baseline", label)
            entries = [e for e in entries if e.pmid in PMIDS]
            score = score_entries(manual, entries, SETTINGS)
            for k, v in score.metrics.items():
                _add(row, k, v)
            row.papers.append(_paper_counts(score.per_pmid))
            rows.append(row)

        for m in load_methods():
            row = Row(m.method, m.model, m.family, m.id)
            for rid in m.run_ids:
                r = s.get(ExtractionRun, rid)
                if r is None or r.status != ExtractionRunStatus.DONE:
                    raise ValueError(f"{m.id}: run {rid} is missing or not DONE")
                if r.experiment_name != m.experiment:
                    raise ValueError(f"{m.id}: run {rid} belongs to {r.experiment_name}, not {m.experiment}")
                missing = set(PMIDS) - set(json.loads(r.pmids_json or "[]"))
                if missing:
                    raise ValueError(f"{m.id}: run {rid} did not cover {sorted(missing)}")
                calls = r.n_llm_calls or 0
                if calls and (r.n_cache_hits or 0) / calls > REPLAYED_CACHE_SHARE:
                    print(f"  warning: {m.id} run {rid} was mostly served from the LLM cache (a replay)")
                row.run_ids.append(rid)
                audit_id = audits.get(rid)
                # rescored on CORPUS; audit-adjusted (adj_*) only with an audit pinned in audits.yaml
                score = score_run(s, rid, PMIDS, SETTINGS, use_existing_audits=audit_id is not None,
                                  audit_run_identifier=audit_id)
                row.audit_ids.append(audit_id)
                row.run_metrics.append(score.metrics)
                row.per_pmid.append(score.per_pmid)
                for k, v in score.metrics.items():
                    _add(row, k, v)
                # cost and time are only stored per run: averaged over the run's papers
                n_papers = len(json.loads(r.pmids_json or "[]")) or len(PMIDS)
                _add(row, "cost_per_paper", r.cost_usd / n_papers if r.cost_usd is not None else None)
                minutes = (
                    (r.finished_at - r.started_at).total_seconds() / 60 / n_papers
                    if r.finished_at and r.started_at
                    else None
                )
                _add(row, "minutes_per_paper", minutes)
                _add(row, "cached_share", (r.n_cache_hits or 0) / calls if calls else None)
                row.papers.append(_paper_counts(score.per_pmid))
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------------


def _pct(row: Row, key: str, with_sd: bool = True) -> str:
    m = row.mean(key)
    if m is None:
        return "–"
    sd = row.sd(key)
    return f"{100 * m:.1f}" + (f" ± {100 * sd:.1f}" if with_sd and sd is not None else "")


def _cost(row: Row) -> str:
    if row.family == "baseline":
        return "n/a"
    m = row.mean("cost_per_paper")
    return "–" if m is None else f"{m:.3f}"


def _minutes(row: Row) -> str:
    m = row.mean("minutes_per_paper")
    if row.family == "baseline" or m is None:
        return "n/a"
    cached = row.mean("cached_share") or 0
    return f"{m:.1f}" + ("*" if cached > 0.5 else "")


def write_table(rows: list[Row]) -> None:
    cols = METRICS + ADJ_METRICS
    headers = ["Method", "Model", "n"] + [h for _, h in cols] + ["$/paper", "min/paper"]
    table = [
        [r.method, r.model, str(r.n) if r.family != "baseline" else "–"]
        + [_pct(r, k) for k, _ in cols]
        + [_cost(r), _minutes(r)]
        for r in rows
    ]
    with (OUT / "pm20_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers + ["experiment", "run_ids"])
        for r, line in zip(rows, table):
            w.writerow(line + [r.experiment, " ".join(map(str, r.run_ids))])

    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(line) + " |" for line in table]
    note = (
        "\nValues in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). Scored on pm_test20 = pm_test23 without the 3 papers shared with dev10. "
        f"Adj = audit-adjusted with the {AUDIT_JUDGE} audits in audits.yaml. "
        "$/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, "
        "so the time is not a fresh-run time."
    )
    (OUT / "pm20_results.md").write_text("\n".join(md) + "\n" + note + "\n")
    print("\n".join(md) + note)


# --------------------------------------------------------------------------------------------
# Spread across repeats
# --------------------------------------------------------------------------------------------

# Metrics in the spread table; the pooled ones also get a bootstrap CI over papers.
SPREAD_METRICS = METRICS + ADJ_METRICS
BOOT_KEYS = {"condition_precision", "condition_recall", "condition_f1", "none_recall", "assembling_recall"}


def bootstrap_ci(row: Row, key: str, seed: int = 0) -> Optional[tuple[float, float]]:
    """95 % percentile CI: resample papers, recompute each run's pooled metric, average over runs."""
    if not row.papers:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(N_BOOT):
        sample = [rng.choice(PMIDS) for _ in PMIDS]
        vals = []
        for counts in row.papers:
            tot = {k: sum(counts[p][k] for p in sample if p in counts) for k in COUNT_KEYS}
            vals.append(_pooled_from_totals(tot)[key])
        vals = [v for v in vals if v is not None]
        if vals:
            stats.append(statistics.fmean(vals))
    if not stats:
        return None
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def _pooled_from_totals(tot: dict[str, int]) -> dict[str, Optional[float]]:
    # _pooled over a multiset of papers: pass pre-summed totals as one pseudo-paper.
    return _pooled({"_": tot}, ["_"])


def write_spread(rows: list[Row]) -> None:
    headers = ["Method", "Model", "Metric", "n", "mean", "sd", "min", "max", "95% CI (papers × repeats)"]
    lines = []
    for r in rows:
        for key, name in SPREAD_METRICS:
            v = [x for x in r.values.get(key, []) if x is not None]
            if not v:
                continue
            ci = bootstrap_ci(r, key) if key in BOOT_KEYS else None
            sd = r.sd(key)
            lines.append([
                r.method, r.model, name, str(len(v)),
                f"{100 * statistics.fmean(v):.1f}",
                "–" if sd is None else f"{100 * sd:.1f}",
                f"{100 * min(v):.1f}", f"{100 * max(v):.1f}",
                "–" if ci is None else f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f}",
            ])
    with (OUT / "pm20_spread.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(lines)
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(line) + " |" for line in lines]
    note = (
        "\nValues in %. n = runs listed in methods.yaml. sd = sample sd of the per-run "
        f"scores. CI: {N_BOOT} bootstrap resamples of the {len(PMIDS)} papers, each run's pooled metric "
        "recomputed from per-paper row counts and averaged over runs; it covers test-set sampling and "
        "run-to-run noise. Baselines are one fixed prediction set, so their CI is papers only."
    )
    (OUT / "pm20_spread.md").write_text("\n".join(md) + "\n" + note + "\n")
    print(f"  wrote {OUT / 'pm20_spread.md'}")


def write_paper_spread(rows: list[Row]) -> None:
    """Per paper, for methods with ≥ 2 repeats: which papers make the runs differ."""
    out = []
    for r in rows:
        if len(r.papers) < 2:
            continue
        per_paper = []
        for p in PMIDS:
            runs = [c[p] for c in r.papers if p in c]
            if not runs:
                continue
            matched = [c["matched_rows"] for c in runs]
            matched_none = [c["matched_none"] for c in runs]
            llm = [c["llm_rows"] for c in runs]
            per_paper.append((p, runs[0]["manual_rows"], runs[0]["manual_none"], matched, matched_none, llm))
        var = {p: statistics.pvariance(m) for p, _, _, m, _, _ in per_paper}
        total = sum(var.values()) or 1.0
        per_paper.sort(key=lambda t: -var[t[0]])
        out += [
            f"### {r.method}, {r.model} ({r.experiment}, n = {len(r.papers)})",
            "",
            "| PMID | gold rows | gold none | matched rows per repeat | matched none per repeat | "
            "predicted rows per repeat | share of variance |",
            "|---|---|---|---|---|---|---|",
        ]
        for p, n_man, n_none, m, mn, llm in per_paper:
            if var[p] == 0 and max(llm) - min(llm) == 0:
                continue
            out.append(
                f"| {p} | {n_man} | {n_none} | {' / '.join(map(str, m))} | {' / '.join(map(str, mn))} | "
                f"{' / '.join(map(str, llm))} | {100 * var[p] / total:.0f}% |"
            )
        out += ["", "Papers with identical results in every repeat are left out.", ""]
    if not out:
        return
    note = (
        "Share of variance: this paper's variance of matched rows across repeats over the sum of all "
        "papers' variances (covariance between papers ignored). Sorted by that share."
    )
    (OUT / "pm20_paper_spread.md").write_text("\n".join(out) + "\n" + note + "\n")
    print(f"  wrote {OUT / 'pm20_paper_spread.md'}")



# --------------------------------------------------------------------------------------------
# Quick-look plots
# --------------------------------------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3 (light)
GREY, GREY_LIGHT, GRID = "#9c9c9c", "#cfcfcf", "#e6e6e6"
INK, INK2 = "#191919", "#666666"
FAMILY_COLOR = {"gemini": BLUE, "hybrid": ORANGE, "local": AQUA, "baseline": GREY}
FAMILY_MARKER = {"gemini": "o", "hybrid": "s", "local": "D", "baseline": "^"}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GREY_LIGHT,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK,
        "legend.frameon": False,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _style(ax, grid_axis: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _label(r: Row) -> str:
    return f"{r.method}\n{r.model}"


def _save(fig, stem: str) -> None:
    if fig is None:
        return
    fig.savefig(OUT / f"{stem}.png")
    plt.close(fig)
    print(f"  wrote {OUT / stem}.png")


def plot_scores(rows: list[Row]):
    """Dot plot: one line per method, precision / recall / F1 with sd whiskers."""
    series = [
        ("condition_precision", "Precision", BLUE, "o", 0.22),
        ("condition_recall", "Recall", ORANGE, "s", 0.0),
        ("condition_f1", "F1", AQUA, "D", -0.22),
    ]
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(rows) + 0.9))
    ys = list(range(len(rows)))[::-1]
    for key, name, color, marker, dy in series:
        xs = [100 * (r.mean(key) or 0) for r in rows]
        errs = [100 * (r.sd(key) or 0) for r in rows]
        ax.errorbar(
            xs, [y + dy for y in ys], xerr=errs, fmt=marker, color=color, ms=4.5, elinewidth=1,
            capsize=0, markeredgecolor="white", markeredgewidth=0.6, label=name, zorder=3,
        )
    for r, y in zip(rows, ys):  # direct label: F1 only
        f1 = 100 * (r.mean("condition_f1") or 0)
        right = max(100 * ((r.mean(k) or 0) + (r.sd(k) or 0)) for k, *_ in series)
        ax.text(right + 2, y - 0.22, f"{f1:.1f}", va="center", fontsize=7, color=INK)
    n_base = sum(r.family == "baseline" for r in rows)
    if 0 < n_base < len(rows):
        ax.axhline(ys[n_base - 1] - 0.5, color=GREY_LIGHT, linewidth=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([_label(r) for r in rows], fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Condition-level score (%)")
    _style(ax, "x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.0)
    return fig


def plot_repeats(rows: list[Row]):
    """One panel per metric, one dot per repeat: which metrics are stable and which are not."""
    keys = [("sequence_f1", "Seq F1"), ("assembling_recall", "Asm R"), ("none_recall", "None R"),
            ("condition_f1", "Cond F1")]
    ours = [r for r in rows if r.family != "baseline" and r.run_ids]
    if not ours:
        return None
    fig, axes = plt.subplots(1, len(keys), figsize=(7.5, 0.45 * len(ours) + 1.0), sharey=True)
    ys = list(range(len(ours)))[::-1]
    for ax, (key, name) in zip(axes, keys):
        for r, y in zip(ours, ys):
            v = [100 * x for x in r.values.get(key, []) if x is not None]
            jitter = [y + 0.12 * (i - (len(v) - 1) / 2) / max(len(v), 1) for i in range(len(v))]
            ax.scatter(v, jitter, s=14, color=FAMILY_COLOR[r.family], alpha=0.75,
                       edgecolors="white", linewidths=0.5, zorder=3)
            if v:
                ax.plot([statistics.fmean(v)] * 2, [y - 0.25, y + 0.25], color=INK, linewidth=1, zorder=4)
        for b in rows:
            if b.family == "baseline" and "fine-tuned" in b.model:
                ax.axvline(100 * (b.mean(key) or 0), color=GREY, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_title(name, fontsize=8, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75])
        ax.set_ylim(-0.6, len(ours) - 0.4)
        _style(ax, "x")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([_label(r) for r in ours], fontsize=6.5)
    fig.subplots_adjust(wspace=0.12)
    fig.text(0.5, -0.08, "Score (%): dots = repeats, bar = mean, dashed = PeptideMiner fine-tuned",
             ha="center", fontsize=7, color=INK2)
    return fig


def plot_cost(rows: list[Row]):
    """Condition F1 vs API cost per paper; published baselines (no cost) as reference lines."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ours = [r for r in rows if r.family != "baseline" and r.mean("cost_per_paper") is not None]
    for r in ours:
        x, y = r.mean("cost_per_paper") * 100, 100 * r.mean("condition_f1")  # cents
        ax.errorbar(
            x, y, xerr=(r.sd("cost_per_paper") or 0) * 100, yerr=100 * (r.sd("condition_f1") or 0),
            fmt=FAMILY_MARKER[r.family], color=FAMILY_COLOR[r.family], ms=5, elinewidth=1, capsize=0,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3,
        )
        ax.annotate(
            f"{r.method}\n{r.model}", (x, y), xytext=(5, -2), textcoords="offset points",
            fontsize=6, color=INK, va="top",
        )
    for r in rows:
        if r.family == "baseline":
            y = 100 * (r.mean("condition_f1") or 0)
            ax.axhline(y, color=GREY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
            ax.text(0.99, y + 0.8, f"{r.model} (PeptideMiner)", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=6, color=INK2)
    xmax = max([r.mean("cost_per_paper") * 100 for r in ours] + [1.0])
    ax.set_xlim(-0.05 * xmax, xmax * 1.6)
    ax.set_ylim(0, 100)
    ax.set_xlabel("API cost per paper (US cents)")
    ax.set_ylabel("Condition F1 (%)")
    _style(ax, "y")
    return fig


# --------------------------------------------------------------------------------------------
# Data exports (for the paper diagrams: no DB needed afterwards)
# --------------------------------------------------------------------------------------------


def _write_rows(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for d in rows:
        keys += [k for k in d if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path}")


def write_exports(rows: list[Row]) -> None:
    """pm20_runs.csv (every metric per run, raw + adj_*), pm20_per_paper.csv, pm20_audits.csv."""
    runs, papers = [], []
    for r in rows:
        if r.family == "baseline":
            continue
        for rid, aid, metrics, per_pmid in zip(r.run_ids, r.audit_ids, r.run_metrics, r.per_pmid):
            base = {"method_id": r.experiment, "method": r.method, "model": r.model, "run_id": rid,
                    "audit_run_id": aid, "audit_judge": AUDIT_JUDGE if aid else None}
            runs.append({**base, **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}})
            papers += [{**base, **d} for d in per_pmid]
    _write_rows(OUT / "pm20_runs.csv", runs)
    _write_rows(OUT / "pm20_per_paper.csv", papers)

    method_of = {rid: r for r in rows for rid in r.run_ids}
    audit_rows = []
    with get_session_context() as s:
        for rid, aid in load_audits().items():
            if rid not in method_of:
                continue
            for a in s.exec(
                select(GoldenDisagreementAudit)
                .where(GoldenDisagreementAudit.llm_run_identifier == rid)
                .where(GoldenDisagreementAudit.audit_run_identifier == aid)
                .where(GoldenDisagreementAudit.pmid.in_(list(PMIDS)))  # type: ignore[union-attr]
                .order_by(GoldenDisagreementAudit.id)  # type: ignore[arg-type]
            ).all():
                audit_rows.append({
                    "method_id": method_of[rid].experiment, "run_id": rid, "audit_run_id": aid,
                    "judge": AUDIT_JUDGE, "adjudicator_model": a.adjudicator_model, "pmid": a.pmid,
                    "sequence": a.sequence, "audit_type": a.audit_type.value, "field_name": a.field_name,
                    "manual_value": a.manual_value, "llm_value": a.llm_value, "evidence_tag": a.evidence_tag,
                    "verdict": a.verdict.value, "confidence": a.confidence, "reason": a.reason,
                    "human_verdict": a.human_verdict.value if a.human_verdict else None,
                    "manual_entry_id": a.manual_entry_id, "llm_entry_id": a.llm_entry_id,
                })
    if audit_rows:
        _write_rows(OUT / "pm20_audits.csv", audit_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    write_table(rows)
    write_spread(rows)
    write_paper_spread(rows)
    write_exports(rows)
    _save(plot_scores(rows), "pm20_scores")
    _save(plot_repeats(rows), "pm20_repeats")
    _save(plot_cost(rows), "pm20_cost")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
