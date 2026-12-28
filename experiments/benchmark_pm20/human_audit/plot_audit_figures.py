"""Generate publication-ready figures for:
  1. PeptideMiner vs. our pipeline: Precision-Recall frontier & modality recall breakdown
  2. Blind human audit calibration (n=100): judge vs. human agreement & verdict precision
  3. Disagreement anatomy: what golden-DB mismatches actually are (human ground truth)
  4. Audit-adjustment sensitivity: Raw vs. Consensus vs. Luna vs. Gemma on agentic_v3_hybrid_gemma

Saves PNGs (300 DPI) to experiments/benchmark_pm20/human_audit/figures/.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.disable(logging.WARNING)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[2] / "data" / "experiments" / "human_audit"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PM_RUNS = HERE.parent / "results" / "pm20_runs.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
})

C_BASE = "#6b7280"
C_SINGLE = "#2563eb"
C_GEM = "#0d9488"
C_HYB = "#d97706"
C_LOC = "#7c3aed"
C_OK = "#16a34a"
C_BAD = "#dc2626"
C_AMB = "#94a3b8"


def cohen_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return float("nan")
    cats = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fig1_pr_and_modality() -> Path:
    runs = pd.read_csv(PM_RUNS)
    grp = runs.groupby("method_id").agg(
        p_mean=("condition_precision", "mean"),
        p_sd=("condition_precision", "std"),
        r_mean=("condition_recall", "mean"),
        r_sd=("condition_recall", "std"),
        prose=("recall_from_prose", "mean"),
        table=("recall_from_table", "mean"),
        figure=("recall_from_figure", "mean"),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Iso-F1 contours on Panel A
    xs = np.linspace(0.01, 0.85, 200)
    for f1 in [0.2, 0.3, 0.4, 0.5, 0.6]:
        ys = (f1 * xs) / (2 * xs - f1)
        mask = (ys >= 0) & (ys <= 0.65)
        ax1.plot(xs[mask] * 100, ys[mask] * 100, color="#cbd5e1", lw=1.0, ls="--", zorder=0)
        # label near top/right edge
        if f1 in (0.2, 0.3, 0.4, 0.5, 0.6):
            idx_candidates = np.where((ys <= 0.58) & (ys >= 0.1) & (xs <= 0.80))[0]
            if len(idx_candidates):
                i = idx_candidates[-1]
                ax1.text(xs[i] * 100 - 0.5, ys[i] * 100 + 1.0, f"F1={int(f1*100)}%", fontsize=8, color="#64748b", ha="right")

    # PeptideMiner baselines (from pm20_results.csv)
    baselines = [
        ("PeptideMiner\n(GPT-3.5)", 2.6, 9.6, C_BASE, "s", (4, -18)),
        ("PeptideMiner FT\n(GPT-3.5)", 26.8, 34.7, C_BASE, "s", (-4, -28)),
    ]
    for label, rx, py, col, mk, offset in baselines:
        ax1.scatter(rx, py, s=110, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=4)
        ax1.annotate(label, (rx, py), xytext=offset, textcoords="offset points", fontsize=8.2, color="#374151",
                     ha="center" if rx > 10 else "left", fontweight="bold" if "FT" in label else "normal")

    meta = {
        "single_text": ("Single (text)", C_SINGLE, "o", (-10, -18)),
        "single_visual": ("Single (visual)", C_SINGLE, "D", (0, 10)),
        "agentic_v0": ("Agentic v0", C_GEM, "o", (-8, -16)),
        "agentic_v1": ("Agentic v1", C_GEM, "o", (-18, 9)),
        "agentic_v3": ("Agentic v3", C_GEM, "o", (8, -16)),
        "agentic_v3_luna": ("v3 (luna)", C_HYB, "o", (6, -16)),
        "agentic_v3_hybrid": ("v3 (hybrid)", C_HYB, "*", (0, 11)),
        "agentic_v3_hybrid_gemma": ("v3 (GPT+Gemma)", C_LOC, "^", (0, -20)),
    }
    for mid, (label, col, mk, offset) in meta.items():
        if mid not in grp.index:
            continue
        r = grp.loc[mid]
        sz = 230 if mk == "*" else 105
        ax1.errorbar(r["r_mean"] * 100, r["p_mean"] * 100,
                     xerr=r["r_sd"] * 100, yerr=r["p_sd"] * 100,
                     fmt="none", ecolor=col, alpha=0.5, capsize=3, zorder=3)
        ax1.scatter(r["r_mean"] * 100, r["p_mean"] * 100, s=sz, color=col, marker=mk,
                    edgecolor="white", linewidth=1.1, zorder=5)
        ax1.annotate(label, (r["r_mean"] * 100, r["p_mean"] * 100),
                     xytext=offset, textcoords="offset points", fontsize=8.3,
                     color="#111827", ha="center",
                     fontweight="bold" if mid in ("agentic_v3_hybrid", "agentic_v3_hybrid_gemma", "single_visual") else "normal")

    # Arrow from PeptideMiner FT to Agentic v3 hybrid
    ax1.annotate(
        "2.45× true rows\n(same precision)",
        xy=(64.0, 33.8), xytext=(39.0, 17.0),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.6, connectionstyle="arc3,rad=0.18"),
        fontsize=8.3, color="#b45309", fontweight="bold", ha="center",
    )

    ax1.set_xlim(0, 78)
    ax1.set_ylim(0, 58)
    ax1.set_xlabel("Condition Recall (%)")
    ax1.set_ylabel("Condition Precision (%)")
    ax1.set_title("A. Precision–Recall Frontier on pm_test20")

    # Panel B: Evidence-source recall breakdown
    order = [
        ("single_text", "Single (text)"),
        ("single_visual", "Single (visual)"),
        ("agentic_v0", "Agentic v0"),
        ("agentic_v1", "Agentic v1"),
        ("agentic_v3", "Agentic v3"),
        ("agentic_v3_luna", "v3 (luna)"),
        ("agentic_v3_hybrid", "v3 (hybrid)"),
        ("agentic_v3_hybrid_gemma", "v3 (GPT+Gemma)"),
    ]
    labels = [lbl for _, lbl in order]
    prose = np.array([grp.loc[k, "prose"] * 100 for k, _ in order])
    table = np.array([grp.loc[k, "table"] * 100 for k, _ in order])
    figure = np.array([grp.loc[k, "figure"] * 100 for k, _ in order])
    y = np.arange(len(order))

    ax2.barh(y, prose, color="#3b82f6", label="Prose")
    ax2.barh(y, table, left=prose, color="#f59e0b", label="Table")
    ax2.barh(y, figure, left=prose + table, color="#10b981", label="Figure (new modality)")
    for i, (pr, tb, fg) in enumerate(zip(prose, table, figure)):
        tot = pr + tb + fg
        if fg >= 8:
            ax2.text(pr + tb + fg / 2, i, f"{fg:.0f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        ax2.text(tot + 1.0, i, f"{tot:.1f}%", va="center", ha="left", fontsize=8.3, color="#1f2937", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_xlim(0, 80)
    ax2.set_xlabel("Ground-Truth Condition Recall (%)")
    ax2.set_title("B. Recall Breakdown by Evidence Source")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(axis="y", visible=False)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig1_peptideminer_pr_frontier.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_judge_validation() -> Path:
    key = pd.read_csv(DATA_DIR / "human_audit_key.csv")
    ann = pd.DataFrame(json.loads((HERE / "human_audit_completed.json").read_text()))
    m = pd.merge(key, ann[["sample_id", "human_verdict", "human_notes"]], on="sample_id")
    m["consensus"] = np.where(m["verdict_gemma"] == m["verdict_luna"], m["verdict_luna"], "disagree")
    dec = m[m["human_verdict"] != "ambiguous_needs_human"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Judge vs Human Agreement
    metrics = ["Raw Acc\n(n=100)", "Pop-Weighted\nAcc (n=100)", "Decidable Acc\n(n=48)", "Cohen's κ\n(decidable ×100)"]
    judges = [
        ("gemma4:26b", "verdict_gemma", "#0d9488", m, dec),
        ("gpt-6-luna", "verdict_luna", "#2563eb", m, dec),
        ("Consensus", "consensus", "#d97706", m[m["consensus"] != "disagree"], dec[dec["consensus"] != "disagree"]),
    ]
    x = np.arange(len(metrics))
    w = 0.26
    for i, (lbl, col, color, mall, mdec) in enumerate(judges):
        raw = (mall[col] == mall["human_verdict"]).mean() * 100
        pw = np.average((mall[col] == mall["human_verdict"]).astype(float), weights=mall["sample_weight"]) * 100
        da = (mdec[col] == mdec["human_verdict"]).mean() * 100
        dk = cohen_kappa(mdec[col].tolist(), mdec["human_verdict"].tolist()) * 100
        vals = [raw, pw, da, dk]
        bars = ax1.bar(x + (i - 1) * w, vals, w, label=lbl, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}" if i < 3 else f"{v:.1f}",
                     ha="center", va="bottom", fontsize=7.6, color="#1f2937")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("A. Judge vs. Blind Human Agreement")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax1.grid(axis="x", visible=False)

    # Panel B: Verdict Precision on Decidable Subset
    vlist = [
        ("llm_correct_golden_wrong", "LLM right,\nGolden wrong"),
        ("valid_uncurated_in_golden", "Real\n(uncurated)"),
        ("hallucinated_or_out_of_scope", "Hallucinated /\nInvalid"),
        ("golden_correct_llm_wrong", "Golden right,\nLLM wrong"),
    ]
    xv = np.arange(len(vlist))
    for i, (lbl, col, color) in enumerate([("gemma4:26b", "verdict_gemma", "#0d9488"),
                                           ("gpt-6-luna", "verdict_luna", "#2563eb"),
                                           ("Consensus", "consensus", "#d97706")]):
        vals, labels_k = [], []
        for vc, _ in vlist:
            sub = dec[dec[col] == vc]
            if len(sub) == 0:
                vals.append(0.0)
                labels_k.append("0/0")
            else:
                k = int((sub["human_verdict"] == vc).sum())
                vals.append(100.0 * k / len(sub))
                labels_k.append(f"{k}/{len(sub)}")
        bars = ax2.bar(xv + (i - 1) * w, vals, w, label=lbl, color=color, edgecolor="white")
        for b, v, lk in zip(bars, vals, labels_k):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, lk, ha="center", va="bottom", fontsize=7.5, color="#374151")

    ax2.set_xticks(xv)
    ax2.set_xticklabels([v[1] for v in vlist], fontsize=8.8)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Precision vs. Human (%)")
    ax2.set_title("B. Actionable Verdict Precision (Decidable Items, n=48)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(axis="x", visible=False)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig2_audit_judge_validation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_disagreement_anatomy() -> Path:
    key = pd.read_csv(DATA_DIR / "human_audit_key.csv")
    ann = pd.DataFrame(json.loads((HERE / "human_audit_completed.json").read_text()))
    m = pd.merge(key, ann[["sample_id", "human_verdict", "human_notes"]], on="sample_id")
    m["human_notes"] = m["human_notes"].fillna("").astype(str)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Human verdict distribution by audit_type
    types = ["manual_only_entry", "llm_only_entry", "field_mismatch"]
    tlabels = ["Manual-only\n(n=19)", "LLM-only\n(n=41)", "Field mismatch\n(n=40)"]
    cats = [
        ("llm_correct_golden_wrong", "LLM right, Golden wrong", "#16a34a"),
        ("valid_uncurated_in_golden", "Real (uncurated in Golden)", "#0d9488"),
        ("golden_correct_llm_wrong", "Golden right, LLM wrong", "#dc2626"),
        ("hallucinated_or_out_of_scope", "Hallucinated / Invalid", "#f97316"),
        ("ambiguous_needs_human", "Ambiguous / Truncated", "#94a3b8"),
    ]
    left = np.zeros(len(types))
    y = np.arange(len(types))
    for vc, vlbl, col in cats:
        counts = np.array([int(((m["audit_type"] == t) & (m["human_verdict"] == vc)).sum()) for t in types])
        ax1.barh(y, counts, left=left, color=col, edgecolor="white", label=vlbl)
        for i, c in enumerate(counts):
            if c >= 3:
                ax1.text(left[i] + c / 2, i, str(c), va="center", ha="center", color="white", fontsize=9, fontweight="bold")
        left += counts

    ax1.set_yticks(y)
    ax1.set_yticklabels(tlabels, fontsize=9.5)
    ax1.set_xlabel("Number of Blindly Reviewed Items")
    ax1.set_title("A. Human Ground-Truth Verdicts (n=100)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=8.5)
    ax1.grid(axis="y", visible=False)

    # Panel B: Why 52/100 were marked ambiguous
    amb = m[m["human_verdict"] == "ambiguous_needs_human"]

    def cat_note(row):
        n = row["human_notes"].lower()
        if "truncat" in n: return "Truncated excerpt\n(all manual-only)"
        if "expert" in n: return "Needs domain expert"
        if "both wrong" in n or "wrong" in n: return "Both values wrong"
        if "both" in n: return "Both valid /\nmulti-condition pairing"
        if any(k in n for k in ["not mentioned", "not enough", "no enough", "not clear", "too much", "some fields", "somewhat"]):
            return "Insufficient / noisy snippet"
        return "Other / no note"

    cc = Counter(amb.apply(cat_note, axis=1))
    items_sorted = sorted(cc.items(), key=lambda kv: kv[1])
    lbls_b = [k for k, _ in items_sorted]
    vals_b = [v for _, v in items_sorted]
    colors_b = ["#cbd5e1" if "Other" in k else ("#ef4444" if "Truncated" in k else "#64748b") for k in lbls_b]
    bars = ax2.barh(np.arange(len(lbls_b)), vals_b, color=colors_b, edgecolor="white")
    for b, v in zip(bars, vals_b):
        ax2.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v} ({100*v/len(amb):.0f}%)", va="center", fontsize=8.8, color="#1f2937")
    ax2.set_yticks(np.arange(len(lbls_b)))
    ax2.set_yticklabels(lbls_b, fontsize=9)
    ax2.set_xlim(0, 25)
    ax2.set_xlabel("Count of Ambiguous Items")
    ax2.set_title("B. Reasons for Ambiguity (n=52 / 100)")
    ax2.grid(axis="y", visible=False)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "fig3_human_disagreement_breakdown.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_sensitivity() -> Path:
    # Exact values computed on agentic_v3_hybrid_gemma (3 repeats on pm_test20)
    metrics = ["Seq R", "Asm R", "None R", "Cond P", "Cond R", "Cond F1"]
    data = {
        "Raw (unadjusted)":        ([92.9, 85.3, 30.4, 32.3, 65.8, 43.2], [1.2, 2.6, 1.4, 3.1, 1.7, 2.3], "#6b7280"),
        "Consensus (both judges)": ([99.2, 87.4, 30.4, 39.1, 66.8, 49.3], [1.3, 2.6, 1.4, 2.4, 1.7, 1.6], "#d97706"),
        "gpt-6-luna only":         ([99.2, 87.4, 30.6, 44.7, 67.0, 53.6], [1.3, 2.6, 1.5, 3.3, 1.5, 2.1], "#2563eb"),
        "gemma4:26b only":         ([99.2, 88.6, 36.9, 43.7, 72.0, 54.4], [1.3, 1.8, 2.2, 2.4, 2.7, 1.0], "#0d9488"),
    }

    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    x = np.arange(len(metrics))
    w = 0.20
    for i, (lbl, (means, sds, col)) in enumerate(data.items()):
        bars = ax.bar(x + (i - 1.5) * w, means, w, yerr=sds, capsize=2.5,
                      label=lbl, color=col, edgecolor="white", error_kw=dict(ecolor="#374151", lw=0.9))
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1f2937")

    # Highlight the None R inflation by gemma4:26b
    ax.annotate("Gemma inflates\nNone R (+6.5 pp)",
                xy=(2 + 1.5 * w, 42.5), xytext=(2 + 1.5 * w, 58.0),
                arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.2),
                fontsize=8, color="#0f766e", fontweight="bold", ha="center")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%) — mean ± sd, n=3 repeats")
    ax.set_title("Audit-Adjustment Sensitivity: Agentic v3 (GPT + Gemma) on pm_test20")
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax.grid(axis="x", visible=False)

    plt.tight_layout()
    out = FIG_DIR / "fig4_sensitivity_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        fig1_pr_and_modality(),
        fig2_judge_validation(),
        fig3_disagreement_anatomy(),
        fig4_sensitivity(),
    ]
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
