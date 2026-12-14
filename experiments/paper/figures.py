"""Paper results on the PeptideMiner test set (pm_test23): table + figures from registered runs.

No LLM calls: reads the extraction_run table (and the golden rows) from the DB. Configs without runs
yet are skipped, so this can be re-run after every step of experiments/paper/README.md.

    uv run python experiments/paper/figures.py            # writes to docs/paper/figures/

Outputs:
    pm23_results.csv / .md / .tex   one row per config: mean ± sd over repeats (+ pm_test20 Condition F1)
    fig_pm23_scores.pdf/.png        Condition precision / recall / F1 per config (dot plot)
    fig_pm23_cost.pdf/.png          Condition F1 vs API cost per paper
"""

from __future__ import annotations

import csv
import json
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
OUT = ROOT / "docs" / "paper" / "figures"
CORPUS = "pm_test23"
PMIDS = CORPORA[CORPUS]
PMIDS_20 = CORPORA["pm_test20"]
SETTINGS = BenchmarkSettings()  # same scoring as every spec (apply_assumptions, no synthetic sampling)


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
            for k, v in score_entries(manual, entries, SETTINGS).metrics.items():
                _add(row, k, v)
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
        "\nValues in %, mean ± sd over n repeats. pm20 = pm_test23 without the 3 papers shared with dev10. "
        "$/paper = Gemini API cost (local GPU time not priced). * = most calls served from the LLM cache, "
        "so the time is not a fresh-run time."
    )
    (OUT / "pm23_results.md").write_text("\n".join(md) + "\n" + note + "\n")
    print("\n".join(md) + note)

    tex_cols = ["Method", "Model"] + [h for _, h in METRICS] + ["\\$/paper"]
    lines = [
        "% Generated by experiments/paper/figures.py -- do not edit by hand.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Extraction on the 23 PeptideMiner test papers (mean $\\pm$ sd over repeats, \\%).}",
        "\\label{tab:pm23}",
        "\\begin{tabular}{ll" + "r" * (len(tex_cols) - 2) + "}",
        "\\toprule",
        " & ".join(tex_cols) + " \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(rows):
        if i > 0 and rows[i - 1].family == "baseline" and r.family != "baseline":
            lines.append("\\midrule")
        cells = [r.method, r.model] + [_pct(r, k).replace("±", "$\\pm$") for k, _ in METRICS] + [_cost(r)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (OUT / "pm23_results.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------
# Figures (IEEE single column: 3.5 in wide, 8 pt text)
# --------------------------------------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3 (light)
GREY, GREY_LIGHT, GRID = "#9c9c9c", "#cfcfcf", "#e6e6e6"
INK, INK2 = "#191919", "#666666"
FAMILY_COLOR = {"gemini": BLUE, "hybrid": ORANGE, "local": AQUA, "baseline": GREY}
FAMILY_MARKER = {"gemini": "o", "hybrid": "s", "local": "D", "baseline": "^"}

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "serif",
        "axes.edgecolor": GREY_LIGHT,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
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
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {OUT / stem}.pdf/.png")


def plot_scores(rows: list[Row]) -> None:
    """Dot plot: one line per config, precision / recall / F1 with sd whiskers."""
    series = [
        ("condition_precision", "Precision", BLUE, "o", 0.22),
        ("condition_recall", "Recall", ORANGE, "s", 0.0),
        ("condition_f1", "F1", AQUA, "D", -0.22),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 0.42 * len(rows) + 0.7))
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
    _save(fig, "fig_pm23_scores")


def plot_cost(rows: list[Row]) -> None:
    """Condition F1 vs API cost per paper; published baselines (no cost) as reference lines."""
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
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
    _save(fig, "fig_pm23_cost")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    write_table(rows)
    plot_scores(rows)
    plot_cost(rows)


if __name__ == "__main__":
    main()
