# Blind Human Audit Calibration Report (`pm_test20`, n = 100)

Evaluated on a reproducible, stratified **100-item blind sample** (`H001`–`H100`) drawn from the **744 unique deduplicated disagreements** across the 3 `agentic_v3_hybrid_gemma` runs (`1798016248`, `1798018622`, `1798020937`). Both judges' verdicts were hidden during review (`review.html`). All 100 human judgments and notes were written back to `GoldenDisagreementAudit` (200 DB rows updated across `gemma4:26b` and `gpt-6-luna`).

---

## 1. Overall Judge vs. Human Agreement (n = 100)

| Judge | Raw Acc | Pop-Weighted Acc | Cohen's κ | Coverage |
| :--- | :---: | :---: | :---: | :---: |
| **`gpt-6-luna`** | **43.0%** | **55.4%** | 0.275 | 100% (100/100) |
| **`gemma4:26b`** | 33.0% | 27.4% | 0.227 | 100% (100/100) |
| **Consensus** (`gemma = luna`) | 41.1% | 42.5% | **0.285** | 56.0% (56/100) |

### By Disagreement Type

| Disagreement Type | n | `gemma4:26b` (acc / κ) | `gpt-6-luna` (acc / κ) | Consensus (acc / κ, n) |
| :--- | :---: | :---: | :---: | :---: |
| **`field_mismatch`** | 40 | 47.5% / 0.221 | 47.5% / 0.167 | **57.1% / 0.281** (21/40) |
| **`llm_only_entry`** | 41 | 34.1% / −0.012 | **48.8% / 0.194** | 42.3% / 0.042 (26/41) |
| **`manual_only_entry`** | 19 | 0.0% / 0.000 | 21.1% / 0.000 | 0.0% / 0.000 (9/19) |

---

## 2. Decidable Subset (`human != ambiguous_needs_human`, n = 48)

| Judge | Accuracy (n) | Cohen's κ |
| :--- | :---: | :---: |
| **`gemma4:26b`** | 58.3% (28/48) | 0.419 |
| **`gpt-6-luna`** | 50.0% (24/48) | 0.331 |
| **Consensus** (`gemma = luna`) | **60.0% (18/30)** | **0.425** |

### Precision of Actionable Verdicts

| Verdict | All Items (n = 100): gemma / luna / cons | Decidable Items (n = 48): gemma / luna / cons |
| :--- | :---: | :---: |
| **`llm_correct_golden_wrong`** | 52.0% (25) / 50.0% (14) / **53.8% (13)** | 86.7% (13/15) / 77.8% (7/9) / **87.5% (7/8)** |
| **`golden_correct_llm_wrong`** | 20.0% (5) / 10.0% (10) / 0.0% (2) | 50.0% (1/2) / 25.0% (1/4) / – (0) |
| **`valid_uncurated_in_golden`** | 42.9% (14) / **47.8% (23)** / 46.2% (13) | 54.5% (6/11) / **61.1% (11/18)** / 60.0% (6/10) |
| **`hallucinated_or_out_of_scope`** | 30.8% (26) / **41.7% (12)** / **41.7% (12)** | 44.4% (8/18) / **50.0% (5/10)** / **50.0% (5/10)** |
| **`golden_wrong_or_unsupported`** | 0.0% (10) / 0.0% (3) / 0.0% (3) | – *(all 19 truncated)* |
| **`golden_correct_llm_missed`** | 0.0% (9) / 0.0% (12) / 0.0% (6) | – *(all 19 truncated)* |

---

## 3. Human Ground-Truth Distribution (What the Disagreements Actually Are)

| Disagreement Type | `llm_correct_golden_wrong` | `golden_correct_llm_wrong` | `valid_uncurated_in_golden` | `hallucinated_or_out_of_scope` | `ambiguous_needs_human` | Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`field_mismatch`** | **15** (83% of decidable) | 3 (17% of decidable) | – | – | 22 | 40 |
| **`llm_only_entry`** | – | – | **17** (57% of decidable) | 13 (43% of decidable) | 11 | 41 |
| **`manual_only_entry`** | – | – | – | – | 19 *(100% truncated)* | 19 |
| **Total** | **15** | **3** | **17** | **13** | **52** | **100** |

### Why 52 / 100 Were Marked `ambiguous_needs_human`
- **19** — Truncated `[body_excerpt]` (all 19 `manual_only_entry`, capped at 2,500 chars by `golden_auditor.py`)
- **8** — Needs domain expert (chemistry specialist)
- **8** — Insufficient or noisy evidence snippet (missing target field)
- **6** — Both values wrong (neither golden DB nor LLM matched the paper)
- **4** — Both valid / multi-condition pairing artifact (1-to-1 matcher paired two distinct rows)
- **7** — Other / no note

---

## 4. Paper Recommendations (What to Report & What NOT to Apply)

1. **Keep raw golden-dataset scores as the primary headline table.** Report audit-adjusted scores in a separate *Sensitivity / Golden-Dataset Error Analysis* section — never as a replacement for raw scores.
2. **Do NOT apply `manual_only_entry` (`golden_wrong_or_unsupported`) adjustments automatically.** All 19 sampled items were truncated at 2,500 chars, so neither judge nor human could verify them blindly. Excluding them removes the implausible `100.0%` `adj_sequence_recall` artifact.
3. **Report `field_mismatch` consensus corrections (`87.5%` decidable precision) and `llm_only_entry` consensus corrections (`60.0%` decidable precision) as calibrated upper bounds**, clearly citing the `n = 100` blind human check and the `gemma4:26b` vs. `gpt-6-luna` inter-judge κ.
4. **Highlight the core empirical finding from the human review itself:**
   - Among decidable `field_mismatch` items, **83% (15/18)** were genuine golden-dataset / unit-convention errors (`llm_correct_golden_wrong`).
   - Among decidable `llm_only_entry` items, **57% (17/30)** were real, uncurated experiments omitted from the golden dataset (`valid_uncurated_in_golden`).
5. **Drop `gemma4:26b` as a standalone judge:** its population-weighted agreement with human review was **27.4%** (vs. **55.4%** for `gpt-6-luna`), and it scored **κ = −0.012** on `llm_only_entry`.
