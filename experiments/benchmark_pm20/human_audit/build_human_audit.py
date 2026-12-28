"""Build a stratified, BLIND human calibration sample comparing gemma4:26b vs gpt-6-luna audits.

Generates under experiments/benchmark_pm20/human_audit/:
  - review.html            Self-contained offline single-card review UI (no judge verdicts shown)
  - human_audit_blind.csv  Spreadsheet backup (blind)
  - human_audit_key.csv    Separate judge key (keep closed until review is finished!)

Usage:
    uv run python experiments/benchmark_pm20/human_audit/build_human_audit.py
"""

from __future__ import annotations

import csv
import html
import json
import random
from pathlib import Path

import pandas as pd
from sqlmodel import select

from peptide_extractor.db import GoldenDisagreementAudit
from peptide_extractor.db.database import get_session_context, init_db

OUT_DIR = Path(__file__).resolve().parents[3] / "data" / "experiments" / "human_audit"
RUN_IDS = [1798016248, 1798018622, 1798020937]  # agentic_v3_hybrid_gemma
SEED = 42


def _val(x) -> str:
    return x.value if hasattr(x, "value") else ("" if x is None else str(x))


def _assign_stratum(row: pd.Series) -> str:
    at = row["audit_type"]
    g = row["verdict_gemma"]
    l = row["verdict_luna"]
    if at == "field_mismatch":
        if g == "llm_correct_golden_wrong" and l == "llm_correct_golden_wrong":
            return "fm_both_llm_correct"
        if g == "golden_correct_llm_wrong" or l == "golden_correct_llm_wrong":
            return "fm_any_golden_correct"
        if g == "ambiguous_needs_human" and l == "ambiguous_needs_human":
            return "fm_both_ambiguous"
        return "fm_other_split"
    if at == "llm_only_entry":
        if g == "valid_uncurated_in_golden" and l == "valid_uncurated_in_golden":
            return "lo_both_valid"
        if g == "hallucinated_or_out_of_scope" and l == "hallucinated_or_out_of_scope":
            return "lo_both_hallucinated"
        if g == "hallucinated_or_out_of_scope" and l == "valid_uncurated_in_golden":
            return "lo_gemma_halluc_luna_valid"
        if l == "ambiguous_needs_human":
            return "lo_luna_ambiguous"
        return "lo_other_split"
    # manual_only_entry
    if g == "golden_wrong_or_unsupported" and l == "golden_wrong_or_unsupported":
        return "mo_both_golden_wrong"
    if g == "golden_wrong_or_unsupported" and l == "golden_correct_llm_missed":
        return "mo_gemma_wrong_luna_missed"
    if g == "golden_correct_llm_missed" and l == "golden_correct_llm_missed":
        return "mo_both_missed"
    return "mo_other"


# Target sample sizes per stratum (balanced for precision estimation + disagreement analysis)
TARGETS: dict[str, int] = {
    # field_mismatch (~34)
    "fm_both_llm_correct": 10,
    "fm_any_golden_correct": 10,
    "fm_both_ambiguous": 6,
    "fm_other_split": 8,
    # llm_only_entry (~36)
    "lo_both_valid": 10,
    "lo_both_hallucinated": 10,
    "lo_gemma_halluc_luna_valid": 10,
    "lo_luna_ambiguous": 6,
    # manual_only_entry (~20)
    "mo_both_golden_wrong": 6,
    "mo_gemma_wrong_luna_missed": 6,
    "mo_both_missed": 6,
    "mo_other": 4,
}


def build_html(items: list[dict]) -> str:
    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blind Human Audit Review (pm_test20)</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --card: #ffffff;
    --text: #1c1f24;
    --muted: #5f6672;
    --border: #e0e4ea;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --ok: #16a34a;
    --warn: #d97706;
    --bad: #dc2626;
    --amb: #6b7280;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.45;
  }}
  .wrap {{ max-width: 900px; margin: 0 auto; padding: 20px 18px 60px; }}
  header {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }}
  h1 {{ font-size: 19px; margin: 0; font-weight: 700; }}
  .sub {{ font-size: 12.5px; color: var(--muted); }}
  .toolbar {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  button, select {{
    font: inherit; font-size: 13px; padding: 6px 12px; border-radius: 7px;
    border: 1px solid var(--border); background: #fff; color: var(--text); cursor: pointer;
  }}
  button:hover {{ background: #f0f2f5; }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  button.primary:hover {{ filter: brightness(0.95); }}
  .progress-wrap {{ background: #e5e9f0; border-radius: 999px; height: 8px; overflow: hidden; margin-bottom: 16px; }}
  .progress-bar {{ height: 100%; background: var(--ok); width: 0%; transition: width .2s ease; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }}
  .meta {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-bottom: 14px; font-size: 13px;
  }}
  .pill {{
    display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 12px;
    background: var(--accent-soft); color: var(--accent);
  }}
  .pill.fm {{ background: #eef2ff; color: #4338ca; }}
  .pill.lo {{ background: #fef3c7; color: #b45309; }}
  .pill.mo {{ background: #fee2e2; color: #b91c1c; }}
  .pill.tag {{ background: #f3f4f6; color: #374151; font-weight: 500; font-family: ui-monospace, monospace; }}
  .meta a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
  .meta a:hover {{ text-decoration: underline; }}
  .compare {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px;
  }}
  @media (max-width: 640px) {{ .compare {{ grid-template-columns: 1fr; }} }}
  .box {{
    border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: #fafbfc;
  }}
  .box.single {{ grid-column: 1 / -1; }}
  .box-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); font-weight: 700; margin-bottom: 4px; }}
  .box-val {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13.5px; word-break: break-word; white-space: pre-wrap; }}
  .quote-box {{
    border: 1px solid var(--border); border-left: 4px solid var(--accent);
    background: #fcfdff; border-radius: 6px; padding: 12px 14px; margin-bottom: 16px;
    max-height: 280px; overflow-y: auto; white-space: pre-wrap; font-size: 13.2px;
  }}
  .verdicts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-bottom: 12px; }}
  @media (max-width: 640px) {{ .verdicts {{ grid-template-columns: 1fr; }} }}
  .vbtn {{
    text-align: left; padding: 10px 12px; border-radius: 9px; border: 2px solid var(--border);
    background: #fff; transition: all .12s ease; display: flex; gap: 10px; align-items: flex-start;
  }}
  .vbtn:hover {{ border-color: #9ca3af; background: #f9fafb; }}
  .vbtn.active {{ border-color: var(--accent); background: var(--accent-soft); }}
  .vbtn .key {{
    flex: 0 0 auto; width: 22px; height: 22px; border-radius: 5px; background: #eef0f4;
    color: #374151; font-weight: 700; font-size: 12px; display: inline-flex; align-items: center; justify-content: center;
  }}
  .vbtn.active .key {{ background: var(--accent); color: #fff; }}
  .vbtn .vtitle {{ font-weight: 600; font-size: 13.5px; }}
  .vbtn .vdesc {{ font-size: 11.8px; color: var(--muted); margin-top: 2px; }}
  textarea {{
    width: 100%; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
    font: inherit; font-size: 13px; resize: vertical; min-height: 46px; margin-bottom: 12px;
  }}
  .nav {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
  .hint {{ font-size: 11.8px; color: var(--muted); margin-top: 10px; text-align: center; }}
  .schema-tip {{
    background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; padding: 8px 12px;
    font-size: 12px; color: #475569; margin-bottom: 14px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Blind Human Audit Review</h1>
      <div class="sub"><span id="counter">0 / 0</span> annotated · Auto-saved locally in your browser · No judge verdicts shown</div>
    </div>
    <div class="toolbar">
      <select id="filter" onchange="applyFilter()">
        <option value="all">All items</option>
        <option value="todo">Unanswered only</option>
        <option value="field_mismatch">Field mismatches</option>
        <option value="llm_only_entry">LLM-only entries</option>
        <option value="manual_only_entry">Manual-only entries</option>
      </select>
      <button onclick="exportCSV()">Export CSV</button>
      <button class="primary" onclick="exportJSON()">Export JSON</button>
    </div>
  </header>

  <div class="progress-wrap"><div class="progress-bar" id="pbar"></div></div>

  <div class="schema-tip">
    <strong>Schema reminders:</strong> Sequences are uppercase 1-letter codes (D-Phe / ΔPhe → <code>F</code>; caps like Fmoc/Nap/Boc go in <code>n_terminal</code>/<code>c_terminal</code>). Concentrations are standardized to <code>mg/ml</code> (1 wt% = 10 mg/ml). Organic-solvent gels = <code>organogel</code>; aqueous gels = <code>hydrogel</code>.
  </div>

  <div class="card" id="card"></div>

  <div class="hint">
    Keyboard: <strong>1–4</strong> pick verdict &amp; auto-advance · <strong>← / →</strong> prev/next · <strong>N</strong> focus note · <strong>U</strong> jump to next unanswered
  </div>
</div>

<script>
const ITEMS = {data_json};
const STORE_KEY = "peptide_human_audit_v1";

const OPTIONS = {{
  field_mismatch: [
    ["llm_correct_golden_wrong", "LLM right, Golden wrong", "Evidence supports the LLM value (incl. unit/cap convention)."],
    ["golden_correct_llm_wrong", "Golden right, LLM wrong", "Evidence supports the golden-dataset value."],
    ["equivalent_normalization", "Equivalent", "Both values mean the same thing (alias/rounding/synonym)."],
    ["ambiguous_needs_human", "Cannot tell / Ambiguous", "Snippet lacks enough info to decide."],
  ],
  llm_only_entry: [
    ["valid_uncurated_in_golden", "Real (uncurated)", "Experiment is actually in the paper; golden missed it."],
    ["hallucinated_or_out_of_scope", "Hallucinated / Invalid", "Wrong, misread, or only cited prior work."],
    ["ambiguous_needs_human", "Cannot tell / Ambiguous", "Snippet does not clearly confirm or refute it."],
  ],
  manual_only_entry: [
    ["golden_correct_llm_missed", "Real (LLM missed)", "Paper really tested this peptide/condition."],
    ["golden_wrong_or_unsupported", "Golden wrong / Unsupported", "Typo, wrong entry, or not supported by the paper."],
    ["ambiguous_needs_human", "Cannot tell / Ambiguous", "Context is not enough to decide."],
  ],
}};

let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch {{ state = {{}}; }}

let filtered = [...ITEMS];
let idx = 0;

function save() {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); updateProgress(); }}
function esc(s) {{
  return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}
function updateProgress() {{
  const done = ITEMS.filter(it => state[it.sample_id]?.verdict).length;
  document.getElementById("counter").textContent = `${{done}} / ${{ITEMS.length}}`;
  document.getElementById("pbar").style.width = `${{ITEMS.length ? (100 * done / ITEMS.length) : 0}}%`;
}}
function applyFilter() {{
  const f = document.getElementById("filter").value;
  if (f === "all") filtered = [...ITEMS];
  else if (f === "todo") filtered = ITEMS.filter(it => !state[it.sample_id]?.verdict);
  else filtered = ITEMS.filter(it => it.audit_type === f);
  idx = 0;
  render();
}}
function pick(v, autoAdvance = true) {{
  const it = filtered[idx];
  if (!it) return;
  state[it.sample_id] = {{ ...(state[it.sample_id] || {{}}), verdict: v, ts: new Date().toISOString() }};
  save();
  if (autoAdvance && idx < filtered.length - 1) {{
    setTimeout(() => {{ idx++; render(); }}, 120);
  }} else {{
    render();
  }}
}}
function updateNote(val) {{
  const it = filtered[idx];
  if (!it) return;
  state[it.sample_id] = {{ ...(state[it.sample_id] || {{}}), note: val }};
  save();
}}
function jumpUnanswered() {{
  const next = filtered.findIndex((it, i) => i > idx && !state[it.sample_id]?.verdict);
  if (next >= 0) {{ idx = next; render(); return; }}
  const any = filtered.findIndex(it => !state[it.sample_id]?.verdict);
  if (any >= 0) {{ idx = any; render(); }}
}}
function render() {{
  updateProgress();
  const card = document.getElementById("card");
  if (!filtered.length) {{
    card.innerHTML = `<p style="text-align:center;color:var(--muted);padding:30px 0;">No items match this filter. Change filter or click Export.</p>`;
    return;
  }}
  const it = filtered[idx];
  const cur = state[it.sample_id] || {{}};
  const opts = OPTIONS[it.audit_type];
  const pillCls = it.audit_type === "field_mismatch" ? "fm" : (it.audit_type === "llm_only_entry" ? "lo" : "mo");
  const typeLabel = it.audit_type.replace(/_/g, " ");

  let compareHtml = "";
  if (it.audit_type === "field_mismatch") {{
    compareHtml = `
      <div class="box"><div class="box-label">Golden (Manual) — ${{esc(it.field_name)}}</div><div class="box-val">${{esc(it.manual_value)}}</div></div>
      <div class="box"><div class="box-label">LLM Extracted — ${{esc(it.field_name)}}</div><div class="box-val">${{esc(it.llm_value)}}</div></div>`;
  }} else if (it.audit_type === "llm_only_entry") {{
    compareHtml = `<div class="box single"><div class="box-label">Unmatched LLM Entry (not in Golden DB)</div><div class="box-val">${{esc(it.llm_value)}}</div></div>`;
  }} else {{
    compareHtml = `<div class="box single"><div class="box-label">Unmatched Golden Entry (missed by LLM)</div><div class="box-val">${{esc(it.manual_value)}}</div></div>`;
  }}

  const vHtml = opts.map(([code, title, desc], i) => `
    <button class="vbtn ${{cur.verdict === code ? "active" : ""}}" onclick="pick('${{code}}', true)">
      <span class="key">${{i + 1}}</span>
      <span><div class="vtitle">${{esc(title)}}</div><div class="vdesc">${{esc(desc)}}</div></span>
    </button>`).join("");

  card.innerHTML = `
    <div class="meta">
      <strong>#${{idx + 1}} of ${{filtered.length}}</strong>
      <span class="pill ${{pillCls}}">${{esc(typeLabel)}}</span>
      <span><strong>Seq:</strong> <code>${{esc(it.sequence)}}</code></span>
      <span><strong>Field:</strong> <code>${{esc(it.field_name)}}</code></span>
      <span><strong>PMID:</strong> <a href="https://pubmed.ncbi.nlm.nih.gov/${{esc(it.pmid)}}/" target="_blank" rel="noopener">${{esc(it.pmid)}} ↗</a></span>
      ${{it.evidence_tag ? `<span class="pill tag">${{esc(it.evidence_tag)}}</span>` : ""}}
    </div>
    <div class="compare">${{compareHtml}}</div>
    <div class="box-label">Resolved Source Evidence</div>
    <div class="quote-box">${{esc(it.source_quote || "(no quote resolved)")}}</div>
    <div class="verdicts">${{vHtml}}</div>
    <textarea id="noteBox" placeholder="Optional note (N to focus)..." oninput="updateNote(this.value)">${{esc(cur.note || "")}}</textarea>
    <div class="nav">
      <button onclick="if(idx>0){{idx--;render();}}" ${{idx === 0 ? "disabled" : ""}}>← Previous</button>
      <button onclick="jumpUnanswered()">Next unanswered (U)</button>
      <button onclick="if(idx<filtered.length-1){{idx++;render();}}" ${{idx === filtered.length - 1 ? "disabled" : ""}}>Next →</button>
    </div>`;
}}

function download(name, text, mime) {{
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {{ type: mime }}));
  a.download = name; a.click();
}}
function exportJSON() {{
  const out = ITEMS.map(it => ({{
    sample_id: it.sample_id,
    pmid: it.pmid,
    sequence: it.sequence,
    audit_type: it.audit_type,
    field_name: it.field_name,
    human_verdict: state[it.sample_id]?.verdict || "",
    human_notes: state[it.sample_id]?.note || "",
  }}));
  download("human_audit_completed.json", JSON.stringify(out, null, 2), "application/json");
}}
function exportCSV() {{
  const cols = ["sample_id", "pmid", "sequence", "audit_type", "field_name", "human_verdict", "human_notes"];
  const escCsv = v => `"${{String(v ?? "").replace(/"/g, '""')}}"`;
  const lines = [cols.join(",")];
  for (const it of ITEMS) {{
    const s = state[it.sample_id] || {{}};
    lines.push([it.sample_id, it.pmid, it.sequence, it.audit_type, it.field_name, s.verdict || "", s.note || ""].map(escCsv).join(","));
  }}
  download("human_audit_completed.csv", lines.join("\\n"), "text/csv");
}}

document.addEventListener("keydown", e => {{
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "textarea" || tag === "input" || tag === "select") {{
    if (e.key === "Escape") e.target.blur();
    return;
  }}
  const it = filtered[idx];
  if (!it) return;
  const opts = OPTIONS[it.audit_type];
  if (["1","2","3","4"].includes(e.key)) {{
    const i = parseInt(e.key, 10) - 1;
    if (opts[i]) pick(opts[i][0], true);
  }} else if (e.key === "ArrowLeft" && idx > 0) {{
    idx--; render();
  }} else if (e.key === "ArrowRight" && idx < filtered.length - 1) {{
    idx++; render();
  }} else if (e.key.toLowerCase() === "n") {{
    e.preventDefault(); document.getElementById("noteBox")?.focus();
  }} else if (e.key.toLowerCase() === "u") {{
    jumpUnanswered();
  }}
}});

render();
</script>
</body>
</html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    with get_session_context() as s:
        rows = s.exec(
            select(GoldenDisagreementAudit).where(
                GoldenDisagreementAudit.llm_run_identifier.in_(RUN_IDS)
            )
        ).all()

    df = pd.DataFrame([r.model_dump() for r in rows])
    df["audit_type"] = df["audit_type"].apply(_val)
    df["verdict"] = df["verdict"].apply(_val)
    df["manual_entry_id"] = df["manual_entry_id"].fillna(-1).astype(int)
    df["llm_entry_id"] = df["llm_entry_id"].fillna(-1).astype(int)

    key = [
        "llm_run_identifier", "pmid", "sequence", "audit_type",
        "field_name", "manual_entry_id", "llm_entry_id",
    ]
    g = df[df["adjudicator_model"] == "gemma4:26b"]
    l = df[df["adjudicator_model"] == "gpt-6-luna"]
    m = pd.merge(
        g[key + ["id", "manual_value", "llm_value", "evidence_tag", "source_quote", "verdict", "confidence", "reason"]],
        l[key + ["id", "verdict", "confidence", "reason"]],
        on=key,
        suffixes=("_gemma", "_luna"),
    )

    # Deduplicate identical disagreement content across the 3 repeats
    dedup_key = ["pmid", "sequence", "audit_type", "field_name", "manual_value", "llm_value"]
    m["has_quote"] = m["source_quote"].fillna("").str.strip().str.len() > 20
    m = (
        m.sort_values(["has_quote", "pmid"], ascending=[False, True])
        .drop_duplicates(subset=dedup_key)
        .reset_index(drop=True)
    )
    m["stratum"] = m.apply(_assign_stratum, axis=1)

    pop_counts = m["stratum"].value_counts().to_dict()
    rng = random.Random(SEED)
    picked_parts = []
    for stratum, target in TARGETS.items():
        sub = m[m["stratum"] == stratum]
        if len(sub) == 0:
            continue
        take = min(target, len(sub))
        idxs = list(sub.index)
        rng.shuffle(idxs)
        picked_parts.append(m.loc[idxs[:take]])

    sample = pd.concat(picked_parts, ignore_index=True)
    # Shuffle order so the human reviewer sees types mixed blindly without anchoring
    sample = sample.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sample["sample_id"] = [f"H{i+1:03d}" for i in range(len(sample))]
    sample["stratum_pop_n"] = sample["stratum"].map(pop_counts)
    sample_counts = sample["stratum"].value_counts().to_dict()
    sample["stratum_sample_n"] = sample["stratum"].map(sample_counts)
    sample["sample_weight"] = sample["stratum_pop_n"] / sample["stratum_sample_n"]

    blind_cols = [
        "sample_id", "pmid", "sequence", "audit_type", "field_name",
        "manual_value", "llm_value", "evidence_tag", "source_quote",
    ]
    blind_df = sample[blind_cols].copy()
    blind_df["human_verdict"] = ""
    blind_df["human_notes"] = ""
    blind_csv = OUT_DIR / "human_audit_blind.csv"
    blind_df.to_csv(blind_csv, index=False)

    key_cols = [
        "sample_id", "stratum", "stratum_pop_n", "stratum_sample_n", "sample_weight",
        "llm_run_identifier", "id_gemma", "id_luna",
        "pmid", "sequence", "audit_type", "field_name",
        "manual_value", "llm_value",
        "verdict_gemma", "confidence_gemma", "reason_gemma",
        "verdict_luna", "confidence_luna", "reason_luna",
    ]
    key_csv = OUT_DIR / "human_audit_key.csv"
    sample[key_cols].to_csv(key_csv, index=False)

    items = [
        {
            "sample_id": r["sample_id"],
            "pmid": str(r["pmid"]),
            "sequence": str(r["sequence"]),
            "audit_type": str(r["audit_type"]),
            "field_name": str(r["field_name"]),
            "manual_value": "" if pd.isna(r["manual_value"]) else str(r["manual_value"]),
            "llm_value": "" if pd.isna(r["llm_value"]) else str(r["llm_value"]),
            "evidence_tag": "" if pd.isna(r["evidence_tag"]) else str(r["evidence_tag"]),
            "source_quote": "" if pd.isna(r["source_quote"]) else str(r["source_quote"]),
        }
        for _, r in sample.iterrows()
    ]
    review_html = OUT_DIR / "review.html"
    review_html.write_text(build_html(items), encoding="utf-8")

    print(f"Unique pool: {len(m)} | Blind sample built: {len(sample)} items (seed={SEED})")
    print("\nBy audit_type:")
    print(sample["audit_type"].value_counts().to_string())
    print("\nBy stratum (sample / population):")
    for st in sorted(sample["stratum"].unique()):
        print(f"  {st:30s} {sample_counts[st]:2d} / {pop_counts[st]:3d}")
    print(f"\nWrote:\n  {review_html}\n  {blind_csv}\n  {key_csv}")


if __name__ == "__main__":
    main()
