# Benchmarking, Evaluation Metrics & Diagrams (`benchmarks.md`)

This document is the technical reference for all benchmarking and evaluation methodologies in `peptide_extractor`, their exact mathematical definitions, normalization and matching rules, and the diagrams used to visualize them.

All reference-based benchmark engines live in `src/peptide_extractor/golden_benchmark.py`, reference-free evaluation lives in `src/peptide_extractor/evaluation.py`, evidence-grounded disagreement auditing lives in `src/peptide_extractor/golden_auditor.py` (see [golden_auditor.md](golden_auditor.md)), and all charts are rendered by `src/peptide_extractor/visualization.py` (see [providers_and_data.md](providers_and_data.md#3-visualization-framework-visualizationpy) and [architecture.md](architecture.md)).

---

## 1. Benchmark & Evaluation Taxonomy

`peptide_extractor` uses **five complementary evaluation modes**, each answering a distinct question about extraction quality:

| # | Benchmark / Evaluation Type | Primary Module & Entry Point | Matching Paradigm | Reference Required? | Main Diagrams |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Strict 1-to-1 Golden Benchmark** | `golden_benchmark.py`<br>`benchmark_run_against_golden()` | Greedy 1-to-1 bipartite matching per `(pmid, sequence)` | Yes (`ExtractionMode.MANUAL`) | `golden_benchmark_summary` |
| **2** | **PeptideMiner Paper Protocol** | `golden_benchmark.py`<br>`benchmark_run_peptideminer_vs_paper()` | Prediction-driven many-to-one matching per `pmid` | Yes (`MANUAL` + paper baselines) | `peptideminer_categorical_accuracy`<br>`peptideminer_numerical_mae` |
| **3** | **Per-Paper Diagnostics** | `golden_benchmark.py`<br>`diagnose_run_per_pmid()` | Per-PMID 1-to-1 + PeptideMiner with Micro / Macro / Median | Yes (`MANUAL`) | `per_paper_categorical_grid`<br>`per_paper_recall_grid`<br>`per_paper_numerical_mae_grid`<br>`per_paper_benchmark_breakdown` |
| **4** | **Audit-Adjusted Benchmarking** | `golden_benchmark.py` & `pipeline.py`<br>`benchmark_run_with_audit()` / `run_audit_adjusted_benchmark()` | Re-runs (1), (2), and (3) on audit-corrected in-memory clones | Yes (`MANUAL` + `GoldenDisagreementAudit`) | All combined charts (`overlay_audit_adjustments=True`) & per-paper grids (`apply_audit_adjustments=True`) |
| **5** | **Reference-Free Evaluation** | `evaluation.py`<br>`evaluate_extraction()` | Direct full-text / AST evidence verification | No (works on scraped papers) | `evaluation_boxplot`<br>`evaluation_summary_range`<br>`evaluation_distribution` |

### End-to-End Evaluation Flow

```mermaid
flowchart TD
    DB[("PeptideEntry DB\nMANUAL (run_id=0) vs LLM")] --> PRE["Optional Preprocessing\napply_default_assumptions()\nexpand_entries_peptideminer_synthetic()"]
    AUD[("GoldenDisagreementAudit DB\n(from golden_auditor.py)")] --> ADJ["apply_audit_adjustments_to_entries()\nIn-memory clones only"]
    PRE --> ADJ
    PRE -->|"Raw"| B1["1. Strict 1-to-1 Benchmark\ncompare_runs()"]
    PRE -->|"Raw"| B2["2. PeptideMiner Protocol\ncompare_runs_peptideminer()"]
    PRE -->|"Raw"| B3["3. Per-Paper Diagnostics\ncompare_runs_per_pmid()"]
    ADJ -->|"Audit-Adjusted"| B1
    ADJ -->|"Audit-Adjusted"| B2
    ADJ -->|"Audit-Adjusted"| B3
    B1 & B2 & B3 --> VIZ["visualization.py\nCombined Raw vs. Adj & Per-Paper Grids"]

    DB_LLM[("PeptideEntry (LLM)")] --> RF["5. Reference-Free Evaluation\nevaluate_extraction()"]
    PC[("PaperContent (XML)")] --> RF
    RF --> EE[("ExtractionEvaluation DB")] --> VIZ_RF["evaluation_boxplot / range / distribution"]
```

### Standard Benchmark Corpora

- **`DEV_BENCHMARK_PMIDS` (10 papers)**: Rapid development/iteration subset (`20460796`, `28589640`, `29303206`, `18052148`, `25391268`, `28767108`, `25068387`, `25229206`, `25694059`, `18358051`).
- **`PEPTIDEMINER_TEST_PMIDS` (23 papers, 316 manual rows)**: Exact held-out test set from `lamm-mit/PeptideMiner/data/testset.jsonl` (Yang et al., *arXiv:2411.05421v1*), enabling direct comparison against the published **Pretrained GPT-3.5** (60 predictions) and **Fine-tuned GPT-3.5** (175 predictions) baselines stored in `data/literature/peptideminer/paper_baselines.json` (`load_peptideminer_paper_baselines()`).

---

## 2. Pre-Scoring Preprocessing & Field Normalization

Before metrics are computed in `compare_runs()`, `compare_runs_peptideminer()`, and `compare_runs_per_pmid()`, LLM entries pass through optional in-memory preprocessing (database rows are never mutated).

### 2.1 Default Biochemical Assumptions (`apply_default_assumptions`)

Enabled by default (`apply_assumptions=True`). Fills omitted fields on in-memory clones to match standard curation conventions (PeptideMiner Principle 4):

| Field | Default Rule When Omitted |
| :--- | :--- |
| `temperature` | `25.0` °C (ambient/room temperature) |
| `ph` | Estimated via `estimate_ph_from_solution(solution, solvent)`:<br>• `PBS` / `Tris` / `HEPES` $\rightarrow 7.4$<br>• `NaOH` / `KOH` / `NH4OH` $\rightarrow 11.0$<br>• `HCl` / `TFA` $\rightarrow 2.0$<br>• `acetic acid` / `GdL` $\rightarrow 4.0$<br>• `Methanol` + `Water` $\rightarrow 8.3$ (Yang et al., p. 9, Ref. 65)<br>• Any other non-empty solvent $\rightarrow 7.0$ |
| `n_terminal`, `c_terminal` | `"Free"` |
| `volume_ratio` | `"1"` when `solution` is a single neat solvent (`_is_single_neat_solvent`) |

### 2.2 Optional PeptideMiner Synthetic Expansion (`expand_entries_peptideminer_synthetic`)

Disabled by default (`synthetic_sampling=False`), configured via `SyntheticSamplingConfig`. Mirrors Yang et al. (Methods, p. 9):

1. **Uniform Range Sampling** (`range_sample_points = 6` across `ph`, `temperature`, `peptide_concentration`): For any group sharing `(pmid, sequence, phase, N/C-termini, solvent_tokens, volume_ratio, other_numerics)` with $\ge 2$ distinct values spanning $[\text{low}, \text{high}]$, generates $N$ evenly spaced points:
   $$x_i = \text{low} + i \cdot \frac{\text{high} - \text{low}}{N - 1}, \quad i \in \{0, 1, \dots, N - 1\}$$
2. **Critical Phase-Transition Bracketing** (`bracket_field = "peptide_concentration"`): Around the anchor concentration $c_0$ (either minimum per assembling group via `bracket_mode="min_per_group"` or all assembling rows via `"all_assembling"`), generates:
   - Assembling rows at $c \in \{1.1\,c_0,\; 1.2\,c_0\}$ (preserving morphology `type`).
   - Non-assembling rows (`type = "none"`) at $c \in \{0.8\,c_0,\; 0.9\,c_0\}$.

### 2.3 Canonical Field Normalization Rules

Used by both `_values_match_normalized()` (1-to-1 benchmark) and `_peptideminer_categorical_match()` (PeptideMiner protocol):

| Field | Normalization / Match Rule |
| :--- | :--- |
| `sequence` | Uppercase trimmed string equality (`str.strip().upper()`). |
| `type` (phase) | Mapped to 10 canonical classes via `_PHASE_ALIASES`: `hydrogel` (incl. *gel*), `organogel`, `fiber` (*fibril*, *nanofiber*, *filament*), `tube` (*nanotube*, *microtube*), `nanosphere` (*sphere*, *microsphere*), `ribbon` (*nanoribbon*, *tape*, *belt*), `vesicle` (*nanovesicle*), `particle` (*nanoparticle*, *microparticle*), `amyloid`, and `none` (*no assembly*, *solution*, *soluble*, *clear solution*). |
| `n_terminal` | `"free"` aliases (`free`, `nh2`, `h2n`, `h`, `-h`, `unmodified`, `none`); chemical aliases & regex patterns (`ac`/`acetyl` $\to$ `acetylation`, `fmoc`, `boc`/`t-boc`, `cbz`/`z`, `nap`/`naphthalene`, `ferrocene`/`fc`, `chlorination`). |
| `c_terminal` | `"free"` aliases (`free`, `cooh`, `oh`, `-oh`, `unmodified`, `none`); chemical aliases (`nh2`/`conh2`/`amide` $\to$ `amidation`, `ome`/`och3` $\to$ `methyl ester`, `oet` $\to$ `ethyl ester`, `obn`/`obzl` $\to$ `benzylation`, `n-hexadecylamine`). |
| `conjugate_partner` | Null tokens (`none`, `nan`, `np`, `n/a`, `-`) $\to$ `None`; regex normalization for `ndi`, `naphthalene` (including `"Napthalene"` typo), `ferrocene`, `peg`. |
| `solution` / `solvent` | Extracted into canonical solvent token sets via `_SOLVENT_ALIASES` (e.g., `HFIP`/`HFP` $\to$ `hfp`, `TFE`, `DMSO`, `DMF`, `PBS`, `PB`, `H2O`/water/aqueous $\to$ `h2o`, `DCM`, `THF`, `MeCN`, `MeOH`, `EtOH`, `IPA`, `CHCl3`, `Tris`, `HEPES`, etc.). Matches if token sets are equal on `solution` alone or on `(solution, solvent)` combined. |
| `volume_ratio` | Strips whitespace; maps `100`, `100/0`, `100:0`, `1/0` $\to$ `"1"`. Order-invariant flip match allowed (`a/b` matches `b/a`). For numeric MAE (`parse_volume_ratio_float`), converts `a/b` or `a:b` to $\frac{a}{a + b} \in [0, 1]$, `"1"` to $1.0$, and percentages $(1, 100]$ to $v / 100$. |
| `detection_method` | Canonicalized via `_DETECTION_PATTERNS` (`tem`, `cryo-em`, `sem`, `afm`, `confocal`, `cd`, `ftir`, `tht`, `nmr`, `xrd`/`saxs`/`waxs`, `dls`, `uv-vis`, `fluorescence`, `rheology`, `congo red`, `ms`, `raman`, `turbidity`, `vial inversion`). Normalized match is **subset containment**: $D_{\text{manual}} \subseteq D_{\text{llm}}$ (so extracting additional valid methods from the paper is not penalized). |
| Numeric fields (1-to-1) | Tolerance-based normalized match:<br>• `ph`: $\lvert m - l \rvert \le 0.25$<br>• `temperature`: $\lvert m - l \rvert \le 2.0\text{ }^\circ\text{C}$<br>• `peptide_concentration`, `incubation_period`: $\lvert m - l \rvert \le \max(0.05,\; 0.05\,\lvert m \rvert)$ |

---

## 3. Benchmark Type 1: Strict 1-to-1 Golden Dataset Benchmark

Implemented in `compare_runs()` and `benchmark_run_against_golden()`, returning a `GoldenBenchmarkReport`.

Let $P_M$ be the set of manual PMIDs of the test set (the corpus, e.g. `dev10` / `pm_test23`) and $P_L$ the set of PMIDs the LLM run produced output for. **Every paper in $P_M$ is scored**: a paper with a failed or empty extraction ($p \notin P_L$) counts all its manual rows as missed, because producing nothing is an extraction failure, not a gap in the benchmark. (Reports still show $|P_M \cap P_L|$ as "with LLM output".) Only when no PMID list is given (`pmids=None`, plots) is $P_M$ restricted to $P_L$ via `restrict_manual_to_llm_pmids`. For readability below, $P_{\text{cov}} := P_M$. Let $M_{\text{cov}}$ be all manual entries on $P_{\text{cov}}$, partitioned into assembling rows $M_{\text{asm}}$ (`type != "none"`) and non-assembling rows $M_{\text{none}}$ (`type == "none"`). Let $L$ be the LLM entries evaluated.

### 3.1 Sequence-Level Metrics

Define the unique `(pmid, sequence.upper())` sets on the scored papers:

$$S_M = \{(e.\text{pmid},\; \text{upper}(e.\text{sequence})) \mid e \in M_{\text{cov}}\}, \qquad S_L = \{(e.\text{pmid},\; \text{upper}(e.\text{sequence})) \mid e \in L,\; e.\text{pmid} \in P_{\text{cov}}\}$$

$$\text{Sequence Recall} = \frac{|S_M \cap S_L|}{|S_M|}, \qquad \text{Sequence Precision} = \frac{|S_M \cap S_L|}{|S_L|}$$

$$\text{Sequence F1} = \frac{2 \cdot \text{Sequence Precision} \cdot \text{Sequence Recall}}{\text{Sequence Precision} + \text{Sequence Recall}}$$

### 3.2 Condition-Level Greedy 1-to-1 Matching (`_match_entries_for_sequence`)

For each `(pmid, sequence)` key, manual rows $M_k$ and LLM rows $L_k$ are paired 1-to-1:

1. **Phase-polarity gate**: Non-assembling (`type == "none"`) entries are **never** paired with assembling entries.
2. **Condition Similarity Score** (`condition_similarity(m, l)`): Weighted average across all 6 condition attributes that are non-null in both $m$ and $l$:

$$s(m, l) = \frac{\sum_{f \in \mathcal{F}_{\text{both}}(m, l)} w_f \cdot \sigma_f(m, l)}{\sum_{f \in \mathcal{F}_{\text{both}}(m, l)} w_f} \in [0, 1]$$

| Attribute $f$ | Weight $w_f$ | Agreement Function $\sigma_f(m, l)$ |
| :--- | :---: | :--- |
| `type` | $2.0$ | $\mathbb{1}[\text{lower}(m.\text{type}) = \text{lower}(l.\text{type})]$ |
| `solution` / `solvent` | $2.0$ | $\max\!\left(\frac{\lvert T_{\text{sol}}(m) \cap T_{\text{sol}}(l) \rvert}{\lvert T_{\text{sol}}(m) \cup T_{\text{sol}}(l) \rvert},\; \frac{\lvert T_{\text{all}}(m) \cap T_{\text{all}}(l) \rvert}{\lvert T_{\text{all}}(m) \cup T_{\text{all}}(l) \rvert}\right)$ |
| `volume_ratio` | $1.5$ | $\mathbb{1}[\text{norm}(m) = \text{norm}(l) \lor \text{flip}(\text{norm}(m)) = \text{norm}(l)]$ |
| `ph` | $1.5$ | $\mathbb{1}[\lvert m.\text{ph} - l.\text{ph} \rvert \le 0.25]$ |
| `temperature` | $1.0$ | $\mathbb{1}[\lvert m.T - l.T \rvert \le 2.0]$ |
| `peptide_concentration` | $1.5$ | $\mathbb{1}[\lvert m.c - l.c \rvert \le \max(0.05,\; 0.05\,\lvert m.c \rvert)]$ |

3. **Greedy Assignment**: Candidate pairs with $s(m, l) \ge \tau_{\text{sim}}$ (default $\tau_{\text{sim}} = 0.1$) are sorted in descending order of $s(m, l)$ and greedily matched without replacement, yielding matched pairs $\mathcal{P}$ (split into $\mathcal{P}_{\text{asm}}$ and $\mathcal{P}_{\text{none}}$), unmatched manual rows, and unmatched LLM rows.

### 3.3 Condition-Level Metrics

$$\text{Assembling Condition Recall} = \frac{|\mathcal{P}_{\text{asm}}|}{|M_{\text{asm}}|}, \qquad \text{None Condition Recall} = \frac{|\mathcal{P}_{\text{none}}|}{|M_{\text{none}}|}$$

$$\text{Condition Precision} = \frac{|\mathcal{P}|}{|L|}$$

*(In per-paper diagnostics `PmidDiagnostic`, overall Condition Recall and Condition F1 are also computed:)*

$$\text{Condition Recall} = \frac{|\mathcal{P}|}{|M_{\text{cov}}|}, \qquad \text{Condition F1} = \frac{2 \cdot \text{Condition Precision} \cdot \text{Condition Recall}}{\text{Condition Precision} + \text{Condition Recall}}$$

### 3.4 Matched-Pair Field Accuracy (`FieldMatchStats`)

Evaluated over 12 experimental fields (`type`, `n_terminal`, `c_terminal`, `temperature`, `ph`, `peptide_concentration`, `solution`, `volume_ratio`, `incubation_period`, `peptide_conjugate_mixture`, `linear_cyclic`, `detection_method`) on matched pairs $(m, l) \in \mathcal{P}$:

$$\text{Field Coverage}_f = \frac{N_{\text{both}}(f)}{N_{\text{manual}}(f)}, \qquad \text{Exact Acc}_f = \frac{N_{\text{exact}}(f)}{N_{\text{both}}(f)}, \qquad \text{Norm Acc}_f = \frac{N_{\text{norm}}(f)}{N_{\text{both}}(f)}$$

where $N_{\text{both}}(f)$ is the number of matched pairs where both $m$ and $l$ have non-null values for field $f$.

---

## 4. Benchmark Type 2: PeptideMiner Paper Evaluation Protocol

Implemented in `compare_runs_peptideminer()`, `benchmark_run_peptideminer()`, and `benchmark_run_peptideminer_vs_paper()`, returning a `PeptideMinerBenchmarkReport`.

This protocol mirrors **Yang et al. (*arXiv:2411.05421v1*, Methods p. 10, Fig. 4c & Fig. 4d)** so our pipeline can be compared directly against the published Pretrained GPT-3.5 and Fine-tuned GPT-3.5 baselines on the same 23 held-out test papers.

### 4.1 Prediction-Driven Many-to-One Matching (`_find_best_peptideminer_match`)

Unlike Strict 1-to-1 matching, evaluation is **prediction-driven**: for every LLM prediction $l$ on a paper $p \in P_M \cap P_L$ (a paper without predictions contributes nothing to this protocol by construction), we select a single best ground-truth row $m^* \in M_p$ (with replacement across predictions):

1. **Direct Match Filter**: Find $D(l) = \{m \in M_p \mid \text{upper}(m.\text{seq}) = \text{upper}(l.\text{seq}) \land \text{lower}(m.\text{type}) = \text{lower}(l.\text{type})\}$.
   - If $|D(l)| = 1$: return that unique row.
   - If $|D(l)| > 1$: pick $\arg\max_{m \in D(l)} A(m, l; \text{include\_seq\_phase}=\text{False})$.
2. **Fallback**: If $D(l) = \emptyset$, pick $\arg\max_{m \in M_p} A(m, l; \text{include\_seq\_phase}=\text{True})$.

The alignment score $A(m, l)$ combines null-aligned categorical matches and min-max normalized numerical closeness:

$$A(m, l) = \underbrace{2\,\mathbb{1}[\text{seq}] + 2\,\mathbb{1}[\text{phase}]}_{\text{only if fallback}} + \sum_{c \in \mathcal{C} \setminus \{\text{seq}, \text{phase}\}} \mathbb{1}[\text{norm\_match}_c(m, l)] + \sum_{k \in \mathcal{N}_{\text{both}}(m, l)} \left(1 - \min\!\left(1,\; \frac{|m_k - l_k|}{U_k - L_k}\right)\right)$$

> [!NOTE]
> Because PeptideMiner matching is **prediction-driven (many-to-one)**, it measures **extraction accuracy per predicted entry** rather than document-level recall. A model that extracts fewer rows accurately can score high on PeptideMiner Categorical Accuracy while scoring lower on Strict 1-to-1 Assembling Recall—which is why both protocols are always reported side by side.

### 4.2 Categorical Feature Accuracy (Fig. 4c Style)

Evaluated across **7 categorical fields** $\mathcal{C}$:
`sequence`, `phase` (`type`), `n_terminal`, `c_terminal`, `category` (`peptide_conjugate_mixture`), `conjugate_partner`, and `solution`.
*(PeptideMiner's `non-terminal modification` and `thermal process` are omitted as they are not part of `PeptideEntry`.)*

Following Yang et al. (Methods, p. 10), categorical scoring is **null-aligned**:
- Both manual and predicted values null/empty $\implies$ **Correct (`True`)**
- Exactly one null/empty $\implies$ **Incorrect (`False`)**
- Both non-null $\implies$ evaluated by exact equality and canonical normalized equality.

For each categorical field $c \in \mathcal{C}$ over $N_{\text{eval}}$ evaluated LLM predictions:

$$\text{Exact Acc}_c = \frac{1}{N_{\text{eval}}} \sum_{i=1}^{N_{\text{eval}}} \mathbb{1}[\text{exact}_c(m_i^*, l_i)], \qquad \text{Norm Acc}_c = \frac{1}{N_{\text{eval}}} \sum_{i=1}^{N_{\text{eval}}} \mathbb{1}[\text{norm}_c(m_i^*, l_i)]$$

$$\text{NonNull Acc}_c = \frac{\sum_{i=1}^{N_{\text{eval}}} \mathbb{1}[\text{both\_nonnull}_c(m_i^*, l_i) \land \text{norm}_c(m_i^*, l_i)]}{\sum_{i=1}^{N_{\text{eval}}} \mathbb{1}[\text{both\_nonnull}_c(m_i^*, l_i)]}$$

$$\text{Avg Exact Acc} = \frac{1}{|\mathcal{C}|} \sum_{c \in \mathcal{C}} \text{Exact Acc}_c, \qquad \text{Avg Norm Acc} = \frac{1}{|\mathcal{C}|} \sum_{c \in \mathcal{C}} \text{Norm Acc}_c$$

### 4.3 Numerical Feature MAE & Normalized MAE (Fig. 4d Style)

Evaluated across **4 numerical fields** $\mathcal{N}$: `ph`, `temperature`, `concentration` (`peptide_concentration`), and `solvent_ratio` (`volume_ratio`, converted via `parse_volume_ratio_float`).

Following Yang et al. (Fig. 4d), missing predictions are **excluded**: let $\mathcal{E}_k = \{i \in \{1, \dots, N_{\text{eval}}\} \mid m_{i,k}^* \neq \text{null} \land l_{i,k} \neq \text{null}\}$. For each $i \in \mathcal{E}_k$, the raw absolute error and $[0, 1]$ min-max normalized error are:

$$e_{i,k} = |l_{i,k} - m_{i,k}^*|, \qquad \tilde{e}_{i,k} = \frac{|l_{i,k} - m_{i,k}^*|}{U_k - L_k}$$

$$\text{Raw MAE}_k = \frac{1}{|\mathcal{E}_k|} \sum_{i \in \mathcal{E}_k} e_{i,k}, \qquad \text{Normalized MAE}_k = \frac{1}{|\mathcal{E}_k|} \sum_{i \in \mathcal{E}_k} \tilde{e}_{i,k}$$

$$\text{MedAE}_k = \operatorname{median}_{i \in \mathcal{E}_k}(e_{i,k}), \qquad \text{MaxAE}_k = \max_{i \in \mathcal{E}_k}(e_{i,k})$$

Across all numerical fields with $|\mathcal{E}_k| > 0$ ($\mathcal{N}_{\text{valid}}$), the summary **Mean Numerical Normalized MAE** shown in legends and per-paper grids is:

$$\text{Mean Norm MAE} = \frac{1}{|\mathcal{N}_{\text{valid}}|} \sum_{k \in \mathcal{N}_{\text{valid}}} \text{Normalized MAE}_k$$

**Min-Max Normalization Bounds** (`PEPTIDEMINER_NUMERICAL_BOUNDS`, spanning all 1,017 PeptideMiner manual entries, matching Yang et al. Fig. 2b & Fig. 4d):

| Numerical Field | Lower Bound $L_k$ | Upper Bound $U_k$ | Span $(U_k - L_k)$ | Units |
| :--- | :---: | :---: | :---: | :--- |
| `ph` | $3.0$ | $12.0$ | $9.0$ | pH units |
| `temperature` | $-80.0$ | $200.0$ | $280.0$ | °C |
| `peptide_concentration` | $0.005$ | $144.0$ | $143.995$ | mg/mL |
| `volume_ratio` | $0.01$ | $1.0$ | $0.99$ | volume fraction $[0, 1]$ |

---

## 5. Benchmark Type 3: Per-Paper Diagnostics & Aggregation Modes

Implemented in `compare_runs_per_pmid()` and `diagnose_run_per_pmid()`, returning a list of `PmidDiagnostic` objects plus a formatted summary table (`format_per_pmid_diagnostics()`).

### Why Micro vs. Macro vs. Median Matters

Scientific curation benchmarks have heavily skewed row counts per paper—for example, in the 23-paper PeptideMiner test set, the top 4 high-throughput screening papers account for a large fraction of all rows. A single difficult screening table can pull down row-weighted Micro scores even when median per-paper performance is very high. To make this transparent, every per-paper table and grid reports three aggregations across the $K$ papers with ground-truth rows:

1. **MICRO (Row-Weighted Aggregate)**: Pools all numerator and denominator counts across all papers before dividing (equivalent to corpus-level `GoldenBenchmarkReport` / `PeptideMinerBenchmarkReport`):
   $$\text{Micro } R_{\text{cond}} = \frac{\sum_{p=1}^{K} |\mathcal{P}_p|}{\sum_{p=1}^{K} |M_p|}, \qquad \text{Micro } P_{\text{cond}} = \frac{\sum_{p=1}^{K} |\mathcal{P}_p|}{\sum_{p=1}^{K} |L_p|}, \qquad \text{Micro } F_1 = \frac{2 \cdot \text{Micro } P \cdot \text{Micro } R}{\text{Micro } P + \text{Micro } R}$$
   For PeptideMiner categorical accuracy in `per_paper_benchmark_breakdown`, Micro is LLM-row-weighted:
   $$\text{Micro PM-Acc} = \frac{\sum_{p=1}^{K} |L_p| \cdot \text{PM-Acc}_p}{\sum_{p=1}^{K} |L_p|}$$

2. **MACRO (Per-Paper Unweighted Mean)**: Weights every paper equally regardless of how many rows it contains:
   $$\text{Macro}(M) = \frac{1}{|\mathcal{V}|} \sum_{p \in \mathcal{V}} M_p$$
   where $\mathcal{V}$ excludes papers where the metric's denominator is zero (e.g., papers with 0 `none` rows are excluded from Macro/Median `none_recall`).

3. **MEDIAN (Per-Paper Median)**: Robust central tendency across papers:
   $$\text{Median}(M) = \operatorname{median}_{p \in \mathcal{V}}(M_p)$$

---

## 6. Benchmark Type 4: Audit-Adjusted Benchmarking

Implemented in `apply_audit_adjustments_to_entries()`, `compute_audit_adjusted_benchmark()`, `benchmark_run_with_audit()`, and `pipeline.run_audit_adjusted_benchmark()`, returning an `AuditAdjustedBenchmarkReport`.

### Motivation

Automated benchmarking against `MANUAL` entries treats the curated database (`SAPDB` / `PeptideMiner`) as infallible. In practice, disagreements fall into three distinct categories:
1. Genuine LLM extraction errors.
2. Normalization synonyms missed by string rules or transcription errors in the manual golden dataset.
3. Valid experimental conditions reported in the paper that human curators omitted from the golden dataset.

`golden_auditor.py` resolves each disagreement back to the paper's AST quote or cropped table/figure image and adjudicates it with an independent LLM/VLM (see [golden_auditor.md](golden_auditor.md)). The audit-adjusted benchmark engine then re-scores both **Strict 1-to-1** and **PeptideMiner** protocols side-by-side (`Raw` vs. `Audit-Adj` vs. `Delta`) on **in-memory clones** without mutating the database.

### Verdict Filtering (`_resolve_effective_verdict`)

For each `GoldenDisagreementAudit` record $a$:
- If `prefer_human_verdict=True` and `a.human_verdict` is set, use `a.human_verdict` unconditionally.
- Otherwise, accept `a.verdict` only if `a.confidence >= min_confidence` (default `0.8`); lower-confidence verdicts are ignored (conservative fallback to raw golden truth).

### In-Memory Adjustments Applied

| `AuditType` | Actionable `DisagreementVerdict` | Effect on Adjusted In-Memory Sets |
| :--- | :--- | :--- |
| `FIELD_MISMATCH` | `LLM_CORRECT_GOLDEN_WRONG`<br>`EQUIVALENT_NORMALIZATION` | Patches the cloned manual entry's field to the verified LLM value **before** re-matching and scoring. |
| `MANUAL_ONLY_ENTRY` | `GOLDEN_WRONG_OR_UNSUPPORTED` | Removes the unsupported manual row from the adjusted ground-truth set $M_{\text{adj}}$. |
| `LLM_ONLY_ENTRY` | `VALID_UNCURATED_IN_GOLDEN` | Controlled by `uncurated_llm_handling`:<br>• **`"exclude_from_fp"` (default)**: After re-matching (so newly matched rows are never dropped), removes remaining unmatched valid-uncurated LLM rows from $L_{\text{adj}}$ for the 1-to-1 benchmark (improving Precision without artificially inflating Recall), while **promoting** them into $M_{\text{adj}}^{\text{PM}}$ for PeptideMiner scoring so valid rows match themselves instead of a wrong manual row.<br>• **`"promote_to_ground_truth"`**: Promotes unmatched valid-uncurated LLM rows into $M_{\text{adj}}$ for both 1-to-1 and PeptideMiner benchmarks. |
| Any | `GOLDEN_CORRECT_LLM_WRONG`<br>`HALLUCINATED_OR_OUT_OF_SCOPE`<br>`GOLDEN_CORRECT_LLM_MISSED`<br>`AMBIGUOUS_NEEDS_HUMAN` | No adjustment (penalty remains unchanged). |

---

## 7. Benchmark Type 5: Reference-Free Extraction Evaluation

Implemented in `src/peptide_extractor/evaluation.py` (`evaluate_extraction()`) and persisted to `ExtractionEvaluation` (`src/peptide_extractor/db/extraction_evaluation.py`). Used on scraped/unlabeled papers where no golden ground truth exists.

### 7.1 Completeness Rate

Measures how many schema fields are populated on a `PeptideEntry`:

$$\text{Completeness Rate} = \min\!\left(1.0,\; \frac{N_{\text{present}}}{N_{\text{possible}}}\right)$$

- $N_{\text{possible}} = 16$ for pure peptides (`peptide_conjugate_mixture == PEPTIDE`), or $17$ for conjugates/mixtures (adds `conjugate_partner`).
- $N_{\text{present}}$ counts non-null fields across:
  - `EVIDENCE_SPAN_FIELDS` (11 fields: `sequence`, `type`, `n_terminal`, `c_terminal`, `temperature`, `ph`, `peptide_concentration`, `solution`, `solvent`, `incubation_period`, `chirality`, plus `conjugate_partner` if non-pure)
  - `VERBATIM_FIELDS` (`preparation_protocol`)
  - `DEFAULT_STRUCTURAL_FIELDS` (`linear_cyclic`, `peptide_conjugate_mixture`, `volume_ratio`)

### 7.2 Groundness Rate

Measures what fraction of extracted checkable fields are verifiably supported by the paper's full text:

$$\text{Groundness Rate} = \begin{cases} 0.0 & \text{if } \texttt{evidence\_span} = \emptyset \text{ or } |\mathcal{F}_{\text{check}}| = 0 \\[6pt] \min\!\left(1.0,\; \dfrac{|\mathcal{F}_{\text{grounded}} \cap \mathcal{F}_{\text{check}}|}{|\mathcal{F}_{\text{check}}|}\right) & \text{otherwise} \end{cases}$$

Fields in $\mathcal{F}_{\text{check}}$ are verified by three specialized mechanisms:
1. **Citation-Grounded Fields (`EVIDENCE_SPAN_FIELDS` + conditional `conjugate_partner`)**: Parses the paper XML into a sentence-level AST (`parse_xml` $\to$ `add_sentences`), resolves each field's `evidence_span` location tag via `get_node_by_id()`, and passes `(field, extracted_value, quote_text)` tuples to an LLM verification judge (`groundness_check_llm`, default Ollama `deepseek-r1:8b`) returning per-field boolean verdicts.
2. **Verbatim Fields (`preparation_protocol`)**: Checked directly against the full text via `groundness_check()` (exact substring match or `rapidfuzz.fuzz.partial_ratio >= 90.0`).
3. **Detection Methods (`detection_method`)**: Split on commas into individual techniques $\{d_1, \dots, d_m\}$; marked grounded if at least $80\%$ are found in the full text:
   $$\frac{1}{m}\sum_{j=1}^{m} \mathbb{1}[\text{groundness\_check}(d_j, \text{fulltext})] \ge 0.8$$

> [!NOTE]
> `ExtractionEvaluation` also defines a `faithfulness_rate` column (included in `DEFAULT_EVALUATION_METRICS` for plotting), though per-field faithfulness scoring is currently disabled in `evaluate_extraction()` in favor of the unified LLM groundness judge and the multimodal `golden_auditor.py`.

---

## 8. Benchmark Diagrams & How to Read Them

All benchmark visualizations are registered in `VISUALIZATION_REGISTRY` (`src/peptide_extractor/visualization.py`) and invoked via `visualize()` or `pipeline.run_visualization()`.

### 8.1 Combined Raw vs. Audit-Adjusted Diagrams (Main Presentation Figures)

These three figures compare multiple extraction runs (and, for PeptideMiner charts, the published GPT-3.5 baselines) on a single canvas. When `overlay_audit_adjustments=True`, each bar encodes **both** Raw and Audit-Adjusted performance simultaneously.

#### 1. `peptideminer_categorical_accuracy` (PeptideMiner Fig. 4c Style)
- **Metrics shown**: Per-field `normalized_accuracy` (or `exact_accuracy` if `use_normalized=False`) in `%` across all 7 PeptideMiner categorical columns (`sequence`, `phase`, `n_terminal`, `c_terminal`, `category`, `conjugate_partner`, `solution`). The legend shows each model's overall **Average Categorical Accuracy** (`raw X% → adj Y%`).
- **How to read the overlay**:
  - **Solid bar**: Raw accuracy (inside white label if $\ge 20\%$).
  - **Translucent hatched cap (`///`)**: Audit-adjusted accuracy gain ($\Delta > 0.4\%$), with the bold top label showing the audit-adjusted accuracy.
  - **Horizontal black bar**: Rare case where audit adjustment lowers accuracy ($\Delta < -0.4\%$).

#### 2. `peptideminer_numerical_mae` (PeptideMiner Fig. 4d Style)
- **Metrics shown**: `[0, 1]`-Normalized MAE (default `normalized=True`) or Raw MAE across `ph`, `temperature`, `concentration`, and `solvent_ratio`. **Lower is better.**
- **Two rendering modes**:
  - **Standard (`overlay_audit_adjustments=False`)**: **Violin plot** (`cut=0`, `inner="quartile"`) showing the full distribution of per-entry errors $\tilde{e}_{i,k}$ for each model and numerical field (directly matching Yang et al. Fig. 4d).
  - **Overlay (`overlay_audit_adjustments=True`)**: **Grouped bar chart** of Mean Normalized MAE where the **solid lower bar** is the Audit-Adjusted MAE, the **translucent hatched upper cap (`///`)** represents the error removed by auditing (up to the Raw MAE at the top), and the legend shows `Mean Norm MAE` across all 4 fields (`raw X → adj Y`).

#### 3. `golden_benchmark_summary` (Strict 1-to-1 Summary)
- **Metrics shown**: Grouped bar chart of the **6 core 1-to-1 `GoldenBenchmarkReport` metrics** in `%`:
  1. `Sequence Recall`
  2. `Sequence Precision`
  3. `Sequence F1`
  4. `Assembling Recall`
  5. `None Recall`
  6. `Condition Precision`
- **How to read the overlay**: Same convention as `peptideminer_categorical_accuracy`—solid bar = Raw score, hatched cap = Audit-Adjusted gain.

---

### 8.2 Per-Paper Diagnostic Grids (Exposing Outlier Skew)

Generated in both **Raw** (`apply_audit_adjustments=False`) and **Audit-Adjusted** (`apply_audit_adjustments=True`) variants. In single-run mode, bars are traffic-light color-coded and overlaid with two horizontal reference lines:
- **Red dashed line (`--`)**: **Micro Average** (row-weighted corpus score).
- **Blue dotted line (`:`)**: **Per-Paper Median**.

When the blue dotted line sits well above the red dashed line (or below it for MAE), it visually proves that a few large papers on the left are pulling down the Micro average.

#### 4. `per_paper_categorical_grid`
- **Layout**: Small-multiples grid with **7 categorical column panels** + **1 final panel (`LLM Rows / Paper`)** highlighting the share of rows contributed by the top 4 papers.
- **X-axis ordering**: Papers sorted descending by **LLM row count** (the exact weight of PeptideMiner Micro categorical accuracy).
- **Color thresholds (single-run)**: Green $\ge 80\%$, Orange $50\text{--}79\%$, Red $< 50\%$.

#### 5. `per_paper_recall_grid`
- **Layout**: **2×3 grid**: `Sequence Recall`, `Sequence Precision`, `Assembling Recall`, `None Recall`, `Condition Precision`, and `Manual Rows / Paper` (top-4 share annotated).
- **X-axis ordering**: Papers sorted descending by **Manual row count** (the exact weight of 1-to-1 Micro Recall).
- **Special handling**: Papers with a zero denominator for a panel (e.g., `manual_none == 0` in `None Recall`) are plotted as empty/gray (`NaN`) and excluded from the Per-Paper Median.
- **Color thresholds (single-run)**: Green $\ge 80\%$, Orange $50\text{--}79\%$, Red $< 50\%$.

#### 6. `per_paper_numerical_mae_grid`
- **Layout**: **2×3 grid**: `pH Norm MAE`, `Temperature Norm MAE`, `Concentration Norm MAE`, `Solvent Ratio Norm MAE`, `Mean Numerical Norm MAE` (mean of available fields per paper), and `LLM Rows / Paper`.
- **X-axis ordering**: Papers sorted descending by **LLM row count**.
- **Color thresholds (single-run, lower = better)**: Green $\le 0.05$ (good), Orange $0.05\text{--}0.20$, Red $> 0.20$ (outlier).
- **Zero-error visibility**: Evaluated papers with exact `0.000` error render a tiny `0.008` green bar so true zero-error papers are visually distinct from unevaluated (`N/A`) papers.

---

### 8.3 Heatmap, Reference-Free & Corpus Descriptive Diagrams

| `VisualizationOperation` | DB Model | Description & Metric Definitions |
| :--- | :--- | :--- |
| `per_paper_benchmark_breakdown` | `PeptideEntry` | 2-panel figure: **Left**: `RdYlGn` heatmap of per-PMID scores across runs for any chosen `metric` (`condition_f1`, `condition_recall`, `condition_precision`, `assembling_recall`, `sequence_f1`, `pm_avg_categorical_accuracy`), with `MICRO`, `MACRO`, and `MEDIAN` summary rows separated by a thick divider at the bottom. **Right**: Horizontal bar chart of manual row counts and % share per paper aligned to the same y-axis. |
| `evaluation_boxplot` | `ExtractionEvaluation` | Boxplot of reference-free `groundness_rate`, `faithfulness_rate`, and `completeness_rate` (grouped by `run_identifier` when multiple runs are queried). |
| `evaluation_summary_range` | `ExtractionEvaluation` | Min–max vertical range bars with mean markers (`Avg: X.XX`) per reference-free evaluation metric. |
| `evaluation_distribution` | `ExtractionEvaluation` | Dodged histogram of reference-free evaluation metric rates across entries. |
| `peptide_run_comparison` | `PeptideEntry` | 3-panel run comparison: (1) Total Extracted Entries, (2) Unique Papers, and (3) Mean Field Completion $\% = \frac{1}{\lvert \mathcal{C}_{\text{comp}} \rvert}\sum_{c \in \mathcal{C}_{\text{comp}}} \text{Completion}_c$ across the 19 `DEFAULT_PEPTIDE_COMPLETION_COLUMNS`. |
| `peptide_column_completion` | `PeptideEntry` | Horizontal bar chart of per-column non-null percentage $\text{Completion}_c = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[x_{i,c} \neq \text{null}] \times 100\%$ (optionally grouped by `group_by`, e.g. `run_identifier`). |
| `peptide_length_distribution`<br>`extractions_per_paper`<br>`peptide_morphology_distribution` | `PeptideEntry` | Corpus distribution charts for sequence residue length, extracted entries per `pmid`/`paper_id`, and `type` morphology class counts. |
| `relevance_confidence_hist`<br>`relevance_outcome_counts`<br>`paper_status_counts` | `PaperRelevance` /<br>`PaperMetadata` | Pipeline funnel & screening diagnostics: confidence score histogram split by `is_relevant`, relevant vs. discarded counts, and lifecycle `PaperStatus` counts by `dataset_subset`. |

---

## 9. Usage Examples

### 9.1 Running Strict 1-to-1 & PeptideMiner Benchmarks

```python
from peptide_extractor.golden_benchmark import (
    PEPTIDEMINER_TEST_PMIDS,
    benchmark_run_against_golden,
    benchmark_run_peptideminer_vs_paper,
    diagnose_run_per_pmid,
)

# 1. Strict 1-to-1 golden benchmark
golden_rep = benchmark_run_against_golden(
    llm_run_identifier=1796289257,
    pmids=PEPTIDEMINER_TEST_PMIDS,
)
print(golden_rep.format_report())

# 2. PeptideMiner protocol vs. Pretrained & Fine-tuned GPT-3.5 paper baselines
pm_reports, pm_table = benchmark_run_peptideminer_vs_paper(
    llm_run_identifier=1796289257,
    pmids=PEPTIDEMINER_TEST_PMIDS,
)
print(pm_table)

# 3. Per-paper Micro / Macro / Median diagnostics
diags, per_pmid_table = diagnose_run_per_pmid(
    llm_run_identifier=1796289257,
    pmids=PEPTIDEMINER_TEST_PMIDS,
    apply_audit_adjustments=True,
)
print(per_pmid_table)
```

### 9.2 Running Audit-Adjusted Benchmarks

```python
from peptide_extractor.golden_benchmark import PEPTIDEMINER_TEST_PMIDS
from peptide_extractor.pipeline import run_audit_adjusted_benchmark

adj_report = run_audit_adjusted_benchmark(
    llm_run_identifier=1796289257,
    pmids=PEPTIDEMINER_TEST_PMIDS,
    include_unmatched_manual=True,
    min_confidence=0.8,
    uncurated_llm_handling="exclude_from_fp",
)
print(adj_report.format_report())
```

### 9.3 Generating Presentation Diagrams

```python
from peptide_extractor.golden_benchmark import PEPTIDEMINER_TEST_PMIDS
from peptide_extractor.pipeline import run_visualization

# Combined Raw vs. Audit-Adjusted charts (hatched overlay)
run_visualization(
    operations=[
        "peptideminer_categorical_accuracy",
        "peptideminer_numerical_mae",
        "golden_benchmark_summary",
    ],
    model="peptide_entry",
    run_identifier=[0, 1795731217, 1796289257],
    pmid=list(PEPTIDEMINER_TEST_PMIDS),
    plot_kwargs={
        "overlay_audit_adjustments": True,
        "include_paper_baselines": True,
        "run_labels": {
            1795731217: "Direct PDF",
            1796289257: "Agentic Hybrid",
        },
    },
)

# Per-Paper Diagnostic Grids (Audit-Adjusted)
run_visualization(
    operations=[
        "per_paper_categorical_grid",
        "per_paper_recall_grid",
        "per_paper_numerical_mae_grid",
    ],
    model="peptide_entry",
    run_identifier=[0, 1796289257],
    pmid=list(PEPTIDEMINER_TEST_PMIDS),
    plot_kwargs={
        "apply_audit_adjustments": True,
        "run_labels": {1796289257: "Agentic Hybrid"},
    },
)
```
