"""Working results on the PeptideMiner test set (pm_test23): summary table + quick-look plots.

Not paper-ready output: for looking at results after each step of experiments/paper/README.md.
No LLM calls: reads the extraction_run table (and the golden rows) from the DB. Configs without
runs yet are skipped.

    uv run python experiments/paper/results.py            # writes to experiments/paper/results/

How repeats are combined: every repeat is a full, independent extraction of all 23 papers, scored on
its own; the table gives mean ± sample sd of those per-run scores (F1 is averaged per run, not
recomputed from mean P and R). PeptideMiner baselines are their single published prediction set,
scored with the same matcher.

Replayed repeats: a repeat whose LLM calls came mostly from the cache (> 50 %) replays an earlier run
instead of sampling a new one. When a config also has fresh repeats, replayed ones are left out of
every statistic (listed in the notes) so they don't count the same sample twice.

Spread (pm23_spread.*): per config and metric, n, mean, sd, min, max, and a 95 % bootstrap CI that
resamples papers (with replacement) and recomputes each run's pooled metric from per-paper row
counts, averaged over runs. The CI therefore covers both which papers are in the test set and
run-to-run noise. Sensitivity metrics drop the papers in SENSITIVITY_DROP (one figure there holds
40 of the 109 golden `none` rows and drives most of the none-recall spread).

Outputs:
    pm23_results.csv / .md   one row per config (+ Condition F1 on pm_test20, cost and time per paper)
    pm23_spread.csv / .md    mean, sd, min–max and bootstrap CI per config and metric
    pm23_paper_spread.md     per paper: matched rows across repeats, share of the run-to-run variance
    pm23_scores.png          Condition precision / recall / F1 per config (whiskers: ±1 sd)
    pm23_repeats.png         every repeat as a dot: stable vs noisy metrics
    pm23_cost.png            Condition F1 vs API cost per paper
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sqlmodel import select  # noqa: E402

from peptide_extractor.db.database import get_session_context, init_db  # noqa: E402
from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus  # noqa: E402
from peptide_extractor.experiments.corpora import CORPORA  # noqa: E402
from peptide_extractor.experiments.scoring import load_entries, score_entries, score_run  # noqa: E402
from peptide_extractor.experiments.spec import BenchmarkSettings  # noqa: E402
from peptide_extractor.golden_benchmark import load_peptideminer_paper_baselines  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
CORPUS = "pm_test23"
PMIDS = CORPORA[CORPUS]
PMIDS_20 = CORPORA["pm_test20"]
SETTINGS = BenchmarkSettings()  # same scoring as every spec (apply_assumptions, no synthetic sampling)
REPLAYED_CACHE_SHARE = 0.5  # repeats with more cached calls than this replay an earlier run
SENSITIVITY_DROP = ("25391268",)  # FF phase-diagram paper: 40 of the 109 golden none rows
N_BOOT = 2000


@dataclass
class Config:
    experiments: tuple[str, ...]  # first name with finished runs is used
    method: str
    model: str
    family: str  # colour: gemini | hybrid | local | baseline


# Order = row order in the table and the figures (top to bottom).
CONFIGS = [
    Config(("pm23_text",), "Single pass, text only", "Gemini 3.5 Flash-Lite", "gemini"),
    Config(("pm23_visual",), "Single pass, text + images", "Gemini 3.5 Flash-Lite", "gemini"),
    Config(("pm23_agentic_v0",), "Agentic, first version", "Gemini 3.5 Flash-Lite", "gemini"),
    # Until pm23_agentic has run, use the single earlier run of the same preset.
    Config(("pm23_agentic", "gemini@pm_test23"), "Agentic, latest", "Gemini 3.5 Flash-Lite", "gemini"),
    Config(("pm23_hybrid_gemma",), "Agentic, latest", "Gemini (text) + gemma4 26B (visual)", "hybrid"),
    Config(("pm23_local_gemma",), "Agentic, latest", "gemma4 26B (local)", "local"),
]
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


@dataclass
class Row:
    method: str
    model: str
    family: str
    experiment: str
    values: dict[str, list[float]] = field(default_factory=dict)  # metric -> one value per repeat
    run_ids: list[int] = field(default_factory=list)
    papers: list[dict[str, dict]] = field(default_factory=list)  # per repeat: pmid -> row counts
    replayed_run_ids: list[int] = field(default_factory=list)  # left out of all statistics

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


def _add_sensitivity(row: Row, counts: dict[str, dict]) -> None:
    kept = [p for p in PMIDS if p not in SENSITIVITY_DROP]
    pooled = _pooled(counts, kept)
    _add(row, "condition_f1_sens", pooled["condition_f1"])
    _add(row, "none_recall_sens", pooled["none_recall"])


def collect() -> list[Row]:
    init_db()
    rows: list[Row] = []
    with get_session_context() as s:
        manual, _ = load_entries(s, -1, PMIDS)
        manual_20 = [m for m in manual if m.pmid in PMIDS_20]
        for label, entries in load_peptideminer_paper_baselines().items():
            method, model = BASELINES.get(label, (label, ""))
            row = Row(method, model, "baseline", label)
            entries = [e for e in entries if e.pmid in PMIDS]
            score = score_entries(manual, entries, SETTINGS)
            for k, v in score.metrics.items():
                _add(row, k, v)
            row.papers.append(_paper_counts(score.per_pmid))
            _add_sensitivity(row, row.papers[-1])
            f1_20 = score_entries(manual_20, [e for e in entries if e.pmid in PMIDS_20], SETTINGS)
            _add(row, "condition_f1_pm20", f1_20.metrics["condition_f1"])
            rows.append(row)

        for cfg in CONFIGS:
            for name in cfg.experiments:
                runs = s.exec(
                    select(ExtractionRun)
                    .where(ExtractionRun.experiment_name == name)
                    .where(ExtractionRun.status == ExtractionRunStatus.DONE)
                    .order_by(ExtractionRun.repeat_index)  # type: ignore[arg-type]
                ).all()
                if runs:
                    break
            else:
                print(f"  (no runs yet: {cfg.experiments[0]})")
                continue
            row = Row(cfg.method, cfg.model, cfg.family, name)

            def replayed(r: ExtractionRun) -> bool:
                return bool(r.n_llm_calls) and (r.n_cache_hits or 0) / r.n_llm_calls > REPLAYED_CACHE_SHARE

            if any(not replayed(r) for r in runs):
                row.replayed_run_ids = [r.run_identifier for r in runs if replayed(r)]
                runs = [r for r in runs if not replayed(r)]
            for r in runs:
                row.run_ids.append(r.run_identifier)
                for k, v in json.loads(r.metrics_json or "{}").items():
                    _add(row, k, v)
                n_papers = len(json.loads(r.pmids_json or "[]")) or len(PMIDS)
                _add(row, "cost_per_paper", r.cost_usd / n_papers if r.cost_usd is not None else None)
                minutes = (
                    (r.finished_at - r.started_at).total_seconds() / 60 / n_papers
                    if r.finished_at and r.started_at
                    else None
                )
                _add(row, "minutes_per_paper", minutes)
                calls = r.n_llm_calls or 0
                _add(row, "cached_share", (r.n_cache_hits or 0) / calls if calls else None)
                _add(row, "condition_f1_pm20", score_run(s, r.run_identifier, PMIDS_20, SETTINGS).metrics["condition_f1"])
                row.papers.append(_paper_counts(score_run(s, r.run_identifier, PMIDS, SETTINGS).per_pmid))
                _add_sensitivity(row, row.papers[-1])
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
    headers = ["Method", "Model", "n"] + [h for _, h in METRICS] + ["Cond F1 (pm20)", "$/paper", "min/paper"]
    table = [
        [r.method, r.model, str(r.n) if r.family != "baseline" else "–"]
        + [_pct(r, k) for k, _ in METRICS]
        + [_pct(r, "condition_f1_pm20"), _cost(r), _minutes(r)]
        for r in rows
    ]
    with (OUT / "pm23_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers + ["experiment", "run_ids"])
        for r, line in zip(rows, table):
            w.writerow(line + [r.experiment, " ".join(map(str, r.run_ids))])

    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(line) + " |" for line in table]
    note = (
        "\nValues in %: mean ± sample sd over n independent runs, each scored on its own (F1 averaged per run). pm20 = pm_test23 without the 3 papers shared with dev10. "
        "$/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, "
        "so the time is not a fresh-run time."
    )
    for r in rows:
        if r.replayed_run_ids:
            note += (
                f" {r.experiment}: replayed repeat(s) {', '.join(map(str, r.replayed_run_ids))} "
                "(served from the cache) left out."
            )
    (OUT / "pm23_results.md").write_text("\n".join(md) + "\n" + note + "\n")
    print("\n".join(md) + note)


# --------------------------------------------------------------------------------------------
# Spread across repeats
# --------------------------------------------------------------------------------------------

# Metrics in the spread table; the pooled ones also get a bootstrap CI over papers.
SPREAD_METRICS = METRICS + [
    ("condition_f1_pm20", "Cond F1 (pm20)"),
    ("condition_f1_sens", f"Cond F1 (w/o {', '.join(SENSITIVITY_DROP)})"),
    ("none_recall_sens", f"None R (w/o {', '.join(SENSITIVITY_DROP)})"),
]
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
    with (OUT / "pm23_spread.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(lines)
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    md += ["| " + " | ".join(line) + " |" for line in lines]
    note = (
        "\nValues in %. n = fresh repeats (replayed repeats left out). sd = sample sd of the per-run "
        f"scores. CI: {N_BOOT} bootstrap resamples of the {len(PMIDS)} papers, each run's pooled metric "
        "recomputed from per-paper row counts and averaged over runs; it covers test-set sampling and "
        "run-to-run noise. Baselines are one fixed prediction set, so their CI is papers only. "
        f"w/o {', '.join(SENSITIVITY_DROP)}: same runs without that paper."
    )
    (OUT / "pm23_spread.md").write_text("\n".join(md) + "\n" + note + "\n")
    print(f"  wrote {OUT / 'pm23_spread.md'}")


def write_paper_spread(rows: list[Row]) -> None:
    """Per paper, for configs with ≥ 2 repeats: which papers make the runs differ."""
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
    (OUT / "pm23_paper_spread.md").write_text("\n".join(out) + "\n" + note + "\n")
    print(f"  wrote {OUT / 'pm23_paper_spread.md'}")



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
    fig.savefig(OUT / f"{stem}.png")
    plt.close(fig)
    print(f"  wrote {OUT / stem}.png")


def plot_scores(rows: list[Row]) -> None:
    """Dot plot: one line per config, precision / recall / F1 with sd whiskers."""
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
    _save(fig, "pm23_scores")


def plot_repeats(rows: list[Row]) -> None:
    """One panel per metric, one dot per repeat: which metrics are stable and which are not."""
    keys = [("sequence_f1", "Seq F1"), ("assembling_recall", "Asm R"), ("none_recall", "None R"),
            ("condition_f1", "Cond F1")]
    ours = [r for r in rows if r.family != "baseline" and r.run_ids]
    if not ours:
        return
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
    _save(fig, "pm23_repeats")


def plot_cost(rows: list[Row]) -> None:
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
    _save(fig, "pm23_cost")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    write_table(rows)
    write_spread(rows)
    write_paper_spread(rows)
    plot_scores(rows)
    plot_repeats(rows)
    plot_cost(rows)


if __name__ == "__main__":
    main()
