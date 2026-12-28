"""Score a completed blind human audit against gemma4:26b, gpt-6-luna, and consensus.

Usage:
    uv run python experiments/benchmark_pm20/human_audit/score_human_audit.py path/to/human_audit_completed.json
    uv run python experiments/benchmark_pm20/human_audit/score_human_audit.py path/to/human_audit_completed.csv --write-db
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY_CSV = HERE.parents[2] / "data" / "experiments" / "human_audit" / "human_audit_key.csv"


def cohen_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    if n == 0:
        return float("nan")
    cats = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def load_annotations(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(data)
    return pd.read_csv(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations", type=Path, help="Exported JSON or CSV from review.html")
    ap.add_argument("--write-db", action="store_true", help="Also write human_verdict/human_notes to SQLite DB")
    args = ap.parse_args()

    key_df = pd.read_csv(KEY_CSV)
    ann_df = load_annotations(args.annotations)
    ann_df["human_verdict"] = ann_df["human_verdict"].fillna("").astype(str).str.strip()
    ann_df["human_notes"] = ann_df.get("human_notes", "").fillna("").astype(str)

    m = pd.merge(key_df, ann_df[["sample_id", "human_verdict", "human_notes"]], on="sample_id", how="inner")
    m = m[m["human_verdict"] != ""].copy()
    print(f"Annotated items scored: {len(m)} / {len(key_df)}")
    if m.empty:
        raise SystemExit("No human_verdict values found.")

    m["consensus"] = np.where(m["verdict_gemma"] == m["verdict_luna"], m["verdict_luna"], "disagree")

    print("\n=== Judge vs. Human Agreement (Unweighted on Stratified Sample) ===")
    rows = []
    for judge_col, label in [("verdict_gemma", "gemma4:26b"), ("verdict_luna", "gpt-6-luna")]:
        acc = (m[judge_col] == m["human_verdict"]).mean()
        kap = cohen_kappa(m[judge_col].tolist(), m["human_verdict"].tolist())
        # Stratified-population-weighted accuracy (inverse-probability weights)
        w_acc = np.average((m[judge_col] == m["human_verdict"]).astype(float), weights=m["sample_weight"])
        rows.append((label, len(m), acc, w_acc, kap))
        print(f"  {label:14s} | Raw acc: {acc*100:5.1f}% | Pop-weighted acc: {w_acc*100:5.1f}% | Cohen κ: {kap:.3f}")

    con = m[m["consensus"] != "disagree"]
    if len(con):
        c_acc = (con["consensus"] == con["human_verdict"]).mean()
        c_kap = cohen_kappa(con["consensus"].tolist(), con["human_verdict"].tolist())
        c_w = np.average((con["consensus"] == con["human_verdict"]).astype(float), weights=con["sample_weight"])
        cov = len(con) / len(m)
        print(f"  {'consensus':14s} | Raw acc: {c_acc*100:5.1f}% | Pop-weighted acc: {c_w*100:5.1f}% | Cohen κ: {c_kap:.3f} (cov {cov*100:.1f}%, n={len(con)})")

    print("\n=== Agreement by Disagreement Type ===")
    for at, sub in m.groupby("audit_type"):
        print(f"\n--- {at} (n={len(sub)}) ---")
        for col, lbl in [("verdict_gemma", "gemma4:26b"), ("verdict_luna", "gpt-6-luna")]:
            acc = (sub[col] == sub["human_verdict"]).mean()
            kap = cohen_kappa(sub[col].tolist(), sub["human_verdict"].tolist())
            print(f"  {lbl:14s}: acc={acc*100:5.1f}%  κ={kap:.3f}")
        csub = sub[sub["consensus"] != "disagree"]
        if len(csub):
            cacc = (csub["consensus"] == csub["human_verdict"]).mean()
            ckap = cohen_kappa(csub["consensus"].tolist(), csub["human_verdict"].tolist())
            print(f"  {'consensus':14s}: acc={cacc*100:5.1f}%  κ={ckap:.3f}  (n={len(csub)}/{len(sub)})")

    print("\n=== Precision of Each Actionable Verdict (\"When judge says X, how often does human agree?\") ===")
    actionable = [
        "llm_correct_golden_wrong",
        "golden_correct_llm_wrong",
        "valid_uncurated_in_golden",
        "hallucinated_or_out_of_scope",
        "golden_wrong_or_unsupported",
        "golden_correct_llm_missed",
    ]
    md_lines = [
        "| Verdict | gemma4:26b precision (n) | gpt-6-luna precision (n) | Consensus precision (n) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for v in actionable:
        parts = []
        for col in ["verdict_gemma", "verdict_luna", "consensus"]:
            pred = m[m[col] == v]
            if len(pred) == 0:
                parts.append("– (0)")
            else:
                p = (pred["human_verdict"] == v).mean()
                parts.append(f"{p*100:.1f}% ({len(pred)})")
        line = f"| `{v}` | {parts[0]} | {parts[1]} | {parts[2]} |"
        md_lines.append(line)
        print("  " + line)

    out_md = HERE / "human_audit_report.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved Markdown summary table to {out_md}")

    if args.write_db:
        from peptide_extractor.db import DisagreementVerdict, GoldenDisagreementAudit
        from peptide_extractor.db.database import get_session_context, init_db
        init_db()
        updated = 0
        with get_session_context() as s:
            for _, r in m.iterrows():
                hv = DisagreementVerdict(r["human_verdict"])
                hn = r["human_notes"] or None
                for id_col in ("id_gemma", "id_luna"):
                    row = s.get(GoldenDisagreementAudit, int(r[id_col]))
                    if row is not None:
                        row.human_verdict = hv
                        row.human_notes = hn
                        s.add(row)
                        updated += 1
            s.commit()
        print(f"Updated {updated} GoldenDisagreementAudit rows in DB with human_verdict.")


if __name__ == "__main__":
    main()
