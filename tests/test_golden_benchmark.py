import json

import pytest

from peptide_extractor.db import ExtractionMode, PeptideEntry
from peptide_extractor.golden_benchmark import (
    PEPTIDEMINER_NUMERICAL_BOUNDS,
    PEPTIDEMINER_PAPER_BASELINES_PATH,
    PEPTIDEMINER_TEST_PMIDS,
    SyntheticSamplingConfig,
    compare_runs,
    compare_runs_peptideminer,
    expand_entries_peptideminer_synthetic,
    extract_detection_tokens,
    extract_solvent_tokens,
    format_peptideminer_comparison,
    load_peptideminer_paper_baselines,
    normalize_c_terminal,
    normalize_conjugate_partner,
    normalize_n_terminal,
    normalize_phase,
    normalize_volume_ratio,
    parse_volume_ratio_float,
)


def _entry(**kwargs) -> PeptideEntry:
    defaults = dict(
        pmid="12345",
        sequence="FF",
        length=2,
        extraction_mode=ExtractionMode.MANUAL,
    )
    defaults.update(kwargs)
    return PeptideEntry(**defaults)


def test_terminal_normalization():
    assert normalize_n_terminal("Free") == "free"
    assert normalize_n_terminal("NH2") == "free"
    assert normalize_n_terminal("H") == "free"
    assert normalize_n_terminal("Ac") == "acetylation"

    assert normalize_c_terminal("Free") == "free"
    assert normalize_c_terminal("COOH") == "free"
    assert normalize_c_terminal("NH2") == "amidation"
    assert normalize_c_terminal("OMe") == "methyl ester"


def test_solvent_and_volume_ratio_normalization():
    assert extract_solvent_tokens("HFP/H2O", "Aqueous dispersion") == {"hfp", "h2o"}
    assert extract_solvent_tokens("water", "1,1,1,3,3,3-hexafluoro-2-propanol") == {"hfp", "h2o"}
    assert normalize_volume_ratio("100") == "1"
    assert normalize_volume_ratio(" 5 / 95 ") == "5/95"


def test_detection_tokens():
    m_tokens = extract_detection_tokens("NMR spectroscopy")
    l_tokens = extract_detection_tokens("CPMAS NMR,Confocal fluorescence microscopy,TEM")
    assert m_tokens == {"nmr"}
    assert m_tokens.issubset(l_tokens)


def test_compare_runs_condition_alignment():
    manual = [
        _entry(
            type="hydrogel",
            n_terminal="Free",
            c_terminal="Free",
            solution="HFP/H2O",
            volume_ratio="5/95",
            ph=7.0,
            detection_method="Transmission Electron Microscopy (TEM), FTIR",
        ),
        _entry(
            type="none",
            n_terminal="Free",
            c_terminal="Free",
            solution="Chloroform",
            volume_ratio="1",
            ph=7.0,
        ),
    ]
    llm = [
        _entry(
            extraction_mode=ExtractionMode.LLM,
            type="hydrogel",
            n_terminal="NH2",
            c_terminal="COOH",
            solution="water",
            solvent="hexafluoro-2-propanol",
            volume_ratio="95/5",
            ph=7.1,
            detection_method="TEM,FT-IR,CD",
        )
    ]

    report = compare_runs(manual, llm)
    assert report.covered_pmids == 1
    assert report.sequence_recall == 1.0
    assert report.sequence_precision == 1.0
    assert report.sequence_f1 == 1.0
    assert report.matched_condition_pairs == 1
    assert report.matched_assembling_pairs == 1
    assert report.matched_none_pairs == 0
    assert report.assembling_condition_recall == 1.0
    assert report.none_condition_recall == 0.0
    assert report.condition_precision == 1.0
    assert report.unmatched_manual_rows == 1
    assert report.field_stats["n_terminal"].normalized_match == 1
    assert report.field_stats["c_terminal"].normalized_match == 1
    assert report.field_stats["solution"].normalized_match == 1
    assert report.field_stats["volume_ratio"].normalized_match == 1
    assert report.field_stats["detection_method"].normalized_match == 1
    assert "PMIDs scored: 1 (with LLM output: 1" in report.format_report()


def test_none_and_assembling_entries_cannot_match():
    manual = [
        _entry(
            type="none",
            solution="H2O",
            ph=7.0,
            temperature=25.0,
        ),
    ]
    llm = [
        _entry(
            extraction_mode=ExtractionMode.LLM,
            type="fiber",
            solution="H2O",
            ph=7.0,
            temperature=25.0,
        ),
    ]

    report = compare_runs(manual, llm)
    assert report.matched_condition_pairs == 0
    assert report.matched_none_pairs == 0
    assert report.matched_assembling_pairs == 0
    assert report.none_condition_recall == 0.0
    assert report.condition_precision == 0.0
    assert report.unmatched_manual_rows == 1
    assert report.unmatched_llm_rows == 1


def test_similarity_threshold_blocks_unrelated_entries():
    manual = [
        _entry(
            type="hydrogel",
            solution="H2O",
            ph=7.0,
        ),
    ]
    llm = [
        _entry(
            extraction_mode=ExtractionMode.LLM,
            type="fiber",
            solution="DMSO",
            ph=3.0,
        ),
    ]

    report = compare_runs(manual, llm)
    assert report.matched_condition_pairs == 0
    assert report.unmatched_manual_rows == 1
    assert report.unmatched_llm_rows == 1

    report_no_threshold = compare_runs(manual, llm, min_similarity=0.0)
    assert report_no_threshold.matched_condition_pairs == 1


def test_peptideminer_test_pmids_and_volume_ratio_float():
    assert len(PEPTIDEMINER_TEST_PMIDS) == 23
    assert len(set(PEPTIDEMINER_TEST_PMIDS)) == 23
    assert parse_volume_ratio_float("1") == pytest.approx(1.0)
    assert parse_volume_ratio_float("100") == pytest.approx(1.0)
    assert parse_volume_ratio_float("5/95") == pytest.approx(0.05)
    assert parse_volume_ratio_float("50:50") == pytest.approx(0.5)
    assert parse_volume_ratio_float("0.2") == pytest.approx(0.2)
    assert parse_volume_ratio_float(None) is None
    assert parse_volume_ratio_float("invalid") is None


def test_compare_runs_peptideminer_protocol():
    manual = [
        _entry(
            pmid="18070345",
            sequence="FF",
            type="hydrogel",
            n_terminal="Fmoc",
            c_terminal="Free",
            peptide_conjugate_mixture="peptide",
            conjugate_partner=None,
            solution="DMSO/PBS",
            volume_ratio="5/95",
            ph=7.0,
            temperature=37.0,
            peptide_concentration=5.0,
        ),
        _entry(
            pmid="18070345",
            sequence="FF",
            type="hydrogel",
            n_terminal="Fmoc",
            c_terminal="Free",
            peptide_conjugate_mixture="peptide",
            conjugate_partner=None,
            solution="DMSO/PBS",
            volume_ratio="10/90",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=10.0,
        ),
        _entry(
            pmid="18070345",
            sequence="FFK",
            type="tube",
            n_terminal="Acetylation",
            c_terminal="Amidation",
            peptide_conjugate_mixture="peptide",
            conjugate_partner=None,
            solution="HFP/H2O",
            volume_ratio="5/95",
            ph=5.5,
            temperature=25.0,
            peptide_concentration=1.0,
        ),
    ]

    llm = [
        # Direct match on (FF, hydrogel); tie-broken to 2nd manual row (temp=25, conc=10, vr=10/90)
        _entry(
            pmid="18070345",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="hydrogel",
            n_terminal="Fmoc",
            c_terminal="COOH",
            peptide_conjugate_mixture="peptide",
            conjugate_partner=None,
            solution="DMSO/PBS",
            volume_ratio="10/90",
            ph=7.5,
            temperature=25.0,
            peptide_concentration=12.0,
        ),
        # No direct (sequence, phase) match: phase is 'fiber' instead of 'tube',
        # should fall back to FFK row; missing temperature should be excluded from MAE.
        _entry(
            pmid="18070345",
            extraction_mode=ExtractionMode.LLM,
            sequence="FFK",
            type="fiber",
            n_terminal="Ac",
            c_terminal="NH2",
            peptide_conjugate_mixture="peptide",
            conjugate_partner=None,
            solution="H2O",  # missing HFP -> False under full solution alignment
            volume_ratio="1",
            ph=5.5,
            temperature=None,
            peptide_concentration=2.0,
        ),
    ]

    report = compare_runs_peptideminer(manual, llm, apply_assumptions=False)
    assert report.covered_pmids == 1
    assert report.manual_rows_scored == 3
    assert report.llm_rows_evaluated == 2

    # Categorical: sequence 2/2, phase 1/2, n_terminal norm 2/2, c_terminal norm 2/2,
    # category 2/2, conjugate_partner 2/2 (both null), solution 1/2
    assert report.categorical_stats["sequence"].normalized_accuracy == pytest.approx(1.0)
    assert report.categorical_stats["phase"].normalized_accuracy == pytest.approx(0.5)
    assert report.categorical_stats["n_terminal"].normalized_accuracy == pytest.approx(1.0)
    assert report.categorical_stats["c_terminal"].normalized_accuracy == pytest.approx(1.0)
    assert report.categorical_stats["category"].normalized_accuracy == pytest.approx(1.0)
    assert report.categorical_stats["conjugate_partner"].normalized_accuracy == pytest.approx(1.0)
    assert report.categorical_stats["conjugate_partner"].both_nonnull == 0
    assert report.categorical_stats["solution"].normalized_accuracy == pytest.approx(0.5)

    # Numerical MAE:
    # ph: |7.5-7.0|=0.5 and |5.5-5.5|=0.0 -> raw MAE = 0.25
    assert report.numerical_stats["ph"].evaluated == 2
    assert report.numerical_stats["ph"].raw_mae == pytest.approx(0.25)
    ph_lo, ph_hi = PEPTIDEMINER_NUMERICAL_BOUNDS["ph"]
    assert report.numerical_stats["ph"].normalized_mae == pytest.approx(
        0.25 / (ph_hi - ph_lo)
    )
    # temperature: only 1st pred has temp (25 vs 25 -> 0.0); 2nd pred is None -> excluded
    assert report.numerical_stats["temperature"].evaluated == 1
    assert report.numerical_stats["temperature"].manual_nonnull == 2
    assert report.numerical_stats["temperature"].raw_mae == pytest.approx(0.0)
    # concentration: |12-10|=2.0 and |2-1|=1.0 -> raw MAE = 1.5
    assert report.numerical_stats["concentration"].raw_mae == pytest.approx(1.5)
    # solvent_ratio: |0.1-0.1|=0.0 and |1.0-0.05|=0.95 -> raw MAE = 0.475
    assert report.numerical_stats["solvent_ratio"].raw_mae == pytest.approx(0.475)

    formatted = report.format_report()
    assert "Avg Categorical Accuracy" in formatted
    assert "NormMAE" in formatted
    assert "solvent_ratio" in formatted
    assert len(report.numerical_stats["ph"].normalized_errors) == 2
    assert len(report.numerical_stats["temperature"].raw_errors) == 1


def test_load_peptideminer_paper_baselines(tmp_path):
    assert load_peptideminer_paper_baselines(tmp_path / "missing.json") == {}

    baselines_file = tmp_path / "paper_baselines.json"
    baselines_file.write_text(
        json.dumps(
            {
                "baselines": {
                    "PeptideMiner Pretrained (GPT-3.5)": [
                        {
                            "pmid": 18070345,
                            "sequence": "FF",
                            "type": "hydrogel",
                            "n_terminal": "Fmoc",
                            "c_terminal": "Free",
                            "peptide_conjugate_mixture": "peptide",
                            "conjugate_partner": None,
                            "solution": "DMSO/PBS",
                            "volume_ratio": "5/95",
                            "ph": 7.0,
                            "temperature": 37.0,
                            "peptide_concentration": 5.0,
                        }
                    ],
                    "PeptideMiner Fine-tuned (GPT-3.5)": [
                        {
                            "pmid": "18070345",
                            "sequence": "KLVFF",
                            "length": 5,
                            "type": "fiber",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    baselines = load_peptideminer_paper_baselines(baselines_file)
    assert set(baselines.keys()) == {
        "PeptideMiner Pretrained (GPT-3.5)",
        "PeptideMiner Fine-tuned (GPT-3.5)",
    }

    pretrained = baselines["PeptideMiner Pretrained (GPT-3.5)"]
    assert len(pretrained) == 1
    assert pretrained[0].pmid == "18070345"
    assert pretrained[0].sequence == "FF"
    assert pretrained[0].length == 2
    assert pretrained[0].type == "hydrogel"
    assert pretrained[0].n_terminal == "Fmoc"
    assert pretrained[0].c_terminal == "Free"
    assert pretrained[0].solution == "DMSO/PBS"
    assert pretrained[0].volume_ratio == "5/95"
    assert pretrained[0].ph == 7.0
    assert pretrained[0].temperature == 37.0
    assert pretrained[0].peptide_concentration == 5.0
    assert pretrained[0].extraction_mode == ExtractionMode.LLM
    assert pretrained[0].model == "PeptideMiner Pretrained (GPT-3.5)"

    finetuned = baselines["PeptideMiner Fine-tuned (GPT-3.5)"]
    assert len(finetuned) == 1
    assert finetuned[0].sequence == "KLVFF"
    assert finetuned[0].length == 5
    assert finetuned[0].extraction_mode == ExtractionMode.LLM
    assert finetuned[0].model == "PeptideMiner Fine-tuned (GPT-3.5)"


@pytest.mark.skipif(
    not PEPTIDEMINER_PAPER_BASELINES_PATH.exists(),
    reason="data/ submodule not checked out (paper_baselines.json missing)",
)
def test_load_peptideminer_paper_baselines_data_submodule():
    baselines = load_peptideminer_paper_baselines()
    assert "PeptideMiner Pretrained (GPT-3.5)" in baselines
    assert "PeptideMiner Fine-tuned (GPT-3.5)" in baselines
    assert len(baselines["PeptideMiner Pretrained (GPT-3.5)"]) == 60
    assert len(baselines["PeptideMiner Fine-tuned (GPT-3.5)"]) == 175
    for entries in baselines.values():
        assert {e.pmid for e in entries} == set(PEPTIDEMINER_TEST_PMIDS)


def test_format_peptideminer_comparison():
    manual = [
        _entry(
            pmid="18070345",
            sequence="FF",
            type="hydrogel",
            n_terminal="Fmoc",
            c_terminal="Free",
            peptide_conjugate_mixture="peptide",
            solution="DMSO/PBS",
            volume_ratio="5/95",
            ph=7.0,
            temperature=37.0,
            peptide_concentration=5.0,
        )
    ]
    llm_a = [
        _entry(
            pmid="18070345",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="hydrogel",
            n_terminal="Fmoc",
            c_terminal="Free",
            peptide_conjugate_mixture="peptide",
            solution="DMSO/PBS",
            volume_ratio="5/95",
            ph=7.0,
            temperature=37.0,
            peptide_concentration=5.0,
        )
    ]
    llm_b = [
        _entry(
            pmid="18070345",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="fiber",
            n_terminal="Boc",
            c_terminal="Free",
            peptide_conjugate_mixture="peptide",
            solution="H2O",
            volume_ratio="1",
            ph=6.0,
            temperature=25.0,
            peptide_concentration=10.0,
        )
    ]
    table = format_peptideminer_comparison(
        {
            "Model A": compare_runs_peptideminer(manual, llm_a),
            "Model B": compare_runs_peptideminer(manual, llm_b),
        }
    )
    assert "Model A" in table
    assert "Model B" in table
    assert "Avg Categorical Acc" in table
    assert "ph NormMAE (Raw)" in table


def test_extended_peptideminer_normalizers():
    # N-terminal: PeptideMiner 'Napthalene' typo + derivatives + Ferrocene
    assert normalize_n_terminal("Napthalene") == "naphthalene"
    assert normalize_n_terminal("Naphthalene derivative") == "naphthalene"
    assert normalize_n_terminal("2-naphthaleneacetic acid") == "naphthalene"
    assert normalize_n_terminal("6-bromo-2-naphthylmethoxycarbonyl") == "naphthalene"
    assert normalize_n_terminal("Nap") == "naphthalene"
    assert normalize_n_terminal("Fc") == "ferrocene"

    # C-terminal: PeptideMiner 'Methoxy' == 'OMe' == 'Methyl ester'
    assert normalize_c_terminal("Methoxy") == "methyl ester"
    assert normalize_c_terminal("OCH2Ph") == "benzylation"

    # Conjugate partner: 'Napthalene' typo, naphthols, and NDI
    assert normalize_conjugate_partner("Napthalene") == "naphthalene"
    assert normalize_conjugate_partner("6-cyano-2-naphthol") == "naphthalene"
    assert (
        normalize_conjugate_partner("NDI : 1,4,5,8-naphthalenetetracarboxylic acid diimide")
        == "ndi"
    )
    assert normalize_conjugate_partner("Octyl-NDI") == "ndi"

    # Phase synonyms
    assert normalize_phase("nanofibers") == "fiber"
    assert normalize_phase("liquid solution") == "none"
    assert normalize_phase("hydrogels") == "hydrogel"
    assert normalize_phase("nanovesicles") == "vesicle"

    # Solvents: PB, TFE, isopropanol, EtOAc
    assert extract_solvent_tokens("PB") == {"pb"}
    assert extract_solvent_tokens("sodium phosphate buffer") == {"pb"}
    assert extract_solvent_tokens("TFE/H2O") == {"tfe", "h2o"}
    assert extract_solvent_tokens("2-propanol") == {"isopropanol"}
    assert extract_solvent_tokens("EtOAc") == {"ethyl acetate"}


def test_expand_entries_peptideminer_synthetic_range_and_bracketing():
    # Two endpoints spanning pH 3.0 -> 4.0 at conc=8.0 mg/ml should:
    # 1) Uniformly sample 6 pH points: 3.0, 3.2, 3.4, 3.6, 3.8, 4.0 (4 new points)
    # 2) Bracket each anchor concentration (8.0) with 1.1x/1.2x (hydrogel) and 0.8x/0.9x (none)
    # 3) Apply defaults (temperature=25.0, n_terminal/c_terminal='Free', volume_ratio='1')
    raw_entries = [
        _entry(
            id=101,
            pmid="22129632",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="hydrogel",
            solution="H2O",
            ph=3.0,
            peptide_concentration=8.0,
        ),
        _entry(
            id=102,
            pmid="22129632",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="hydrogel",
            solution="H2O",
            ph=4.0,
            peptide_concentration=8.0,
        ),
    ]

    expanded = expand_entries_peptideminer_synthetic(raw_entries)

    # Original entries must not be mutated
    assert raw_entries[0].temperature is None
    assert raw_entries[0].n_terminal is None

    # Defaults applied on clones
    assert all(e.temperature == 25.0 for e in expanded)
    assert all(e.n_terminal == "Free" for e in expanded)
    assert all(e.c_terminal == "Free" for e in expanded)
    assert all(e.volume_ratio == "1" for e in expanded)

    # Uniform 6-point pH grid present at conc=8.0
    phs_at_base_conc = sorted(
        {
            e.ph
            for e in expanded
            if e.type == "hydrogel" and e.peptide_concentration == 8.0
        }
    )
    assert phs_at_base_conc == [3.0, 3.2, 3.4, 3.6, 3.8, 4.0]

    # Critical bracketing around conc=8.0: 8.8 & 9.6 (hydrogel), 6.4 & 7.2 (none)
    asm_concs_ph3 = sorted(
        {e.peptide_concentration for e in expanded if e.type == "hydrogel" and e.ph == 3.0}
    )
    none_concs_ph3 = sorted(
        {e.peptide_concentration for e in expanded if e.type == "none" and e.ph == 3.0}
    )
    assert asm_concs_ph3 == [8.0, 8.8, 9.6]
    assert none_concs_ph3 == [6.4, 7.2]

    # Newly synthesized entries have id=None
    synth_only = [e for e in expanded if e.id is None]
    assert len(synth_only) == len(expanded) - 2


def test_compare_runs_and_peptideminer_with_synthetic_sampling():
    # Manual ground truth mirrors PeptideMiner critical-value bracketing around 0.55 mg/ml
    manual = [
        _entry(
            pmid="28994295",
            sequence="FF",
            type="tube",
            n_terminal="Free",
            c_terminal="Free",
            solution="H2O",
            volume_ratio="1",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=0.605,  # 1.1x
        ),
        _entry(
            pmid="28994295",
            sequence="FF",
            type="tube",
            n_terminal="Free",
            c_terminal="Free",
            solution="H2O",
            volume_ratio="1",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=0.66,  # 1.2x
        ),
        _entry(
            pmid="28994295",
            sequence="FF",
            type="none",
            n_terminal="Free",
            c_terminal="Free",
            solution="H2O",
            volume_ratio="1",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=0.495,  # 0.9x
        ),
        _entry(
            pmid="28994295",
            sequence="FF",
            type="none",
            n_terminal="Free",
            c_terminal="Free",
            solution="H2O",
            volume_ratio="1",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=0.44,  # 0.8x
        ),
    ]
    # LLM extracted the single reported critical concentration (0.55 mg/ml)
    llm = [
        _entry(
            pmid="28994295",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="tube",
            solution="H2O",
            peptide_concentration=0.55,
        )
    ]

    rep_raw = compare_runs(manual, llm, synthetic_sampling=False)
    assert rep_raw.assembling_condition_recall == 0.5
    assert rep_raw.none_condition_recall == 0.0

    rep_syn = compare_runs(manual, llm, synthetic_sampling=True)
    assert rep_syn.assembling_condition_recall == 1.0
    assert rep_syn.none_condition_recall == 1.0
    assert rep_syn.matched_condition_pairs == 4

    pm_no_assumptions = compare_runs_peptideminer(
        manual, llm, apply_assumptions=False, synthetic_sampling=False
    )
    pm_default = compare_runs_peptideminer(manual, llm, synthetic_sampling=False)
    pm_syn = compare_runs_peptideminer(manual, llm, synthetic_sampling=True)
    assert pm_default.llm_rows_evaluated == 1
    assert pm_syn.llm_rows_evaluated == 5
    # Defaults filled Free termini & pH=7.0 & T=25.0 by default, boosting categorical accuracy
    assert (
        pm_default.average_categorical_normalized_accuracy
        > pm_no_assumptions.average_categorical_normalized_accuracy
    )
    assert pm_default.average_categorical_normalized_accuracy == pytest.approx(1.0)
    assert pm_syn.average_categorical_normalized_accuracy == pytest.approx(1.0)


def test_benchmark_applies_default_assumptions_by_default_without_mutating_inputs():
    manual = [
        _entry(
            pmid="28994295",
            sequence="FF",
            type="hydrogel",
            n_terminal="Free",
            c_terminal="Free",
            solution="H2O",
            volume_ratio="1",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=2.0,
        )
    ]
    llm = [
        _entry(
            pmid="28994295",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="hydrogel",
            n_terminal=None,
            c_terminal=None,
            solution="water",
            solvent=None,
            volume_ratio=None,
            ph=None,
            temperature=None,
            peptide_concentration=2.0,
        )
    ]

    rep = compare_runs(manual, llm)
    assert rep.field_stats["ph"].both_nonnull == 1
    assert rep.field_stats["ph"].normalized_match == 1
    assert rep.field_stats["temperature"].both_nonnull == 1
    assert rep.field_stats["temperature"].normalized_match == 1
    assert rep.field_stats["n_terminal"].normalized_match == 1
    assert rep.field_stats["c_terminal"].normalized_match == 1
    assert rep.field_stats["volume_ratio"].normalized_match == 1

    pm = compare_runs_peptideminer(manual, llm)
    assert pm.numerical_stats["ph"].evaluated == 1
    assert pm.numerical_stats["ph"].raw_mae == pytest.approx(0.0)
    assert pm.numerical_stats["temperature"].evaluated == 1
    assert pm.numerical_stats["temperature"].raw_mae == pytest.approx(0.0)

    # Original input objects must remain untouched
    assert llm[0].ph is None
    assert llm[0].temperature is None
    assert llm[0].n_terminal is None
    assert llm[0].c_terminal is None
    assert llm[0].volume_ratio is None


def test_synthetic_sampling_config_disable_flags():
    raw = [
        _entry(
            pmid="1",
            extraction_mode=ExtractionMode.LLM,
            sequence="FF",
            type="fiber",
            solution="PBS",
            peptide_concentration=2.0,
        )
    ]
    cfg = SyntheticSamplingConfig(
        enable_range_sampling=False,
        enable_critical_bracketing=False,
        apply_peptideminer_defaults=True,
    )
    expanded = expand_entries_peptideminer_synthetic(raw, config=cfg)
    assert len(expanded) == 1
    assert expanded[0].ph == 7.4
    assert expanded[0].temperature == 25.0
    assert expanded[0].n_terminal == "Free"
    assert expanded[0].c_terminal == "Free"




def test_paper_without_llm_output_counts_as_missed():
    """Every paper of the test set is scored; an empty/failed extraction is a recall loss."""
    from peptide_extractor.golden_benchmark import restrict_manual_to_llm_pmids

    manual = [
        _entry(pmid="1", sequence="FF", type="fiber"),
        _entry(pmid="2", sequence="KLVFF", type="fiber"),
        _entry(pmid="2", sequence="KLVFF", type="none"),
    ]
    llm = [_entry(pmid="1", sequence="FF", type="fiber", extraction_mode=ExtractionMode.LLM)]

    report = compare_runs(manual, llm, apply_assumptions=False)
    assert report.manual_pmids == 2
    assert report.covered_pmids == 1
    assert report.manual_rows_scored == 3
    assert report.matched_condition_pairs == 1
    assert report.sequence_recall == 0.5
    assert report.condition_precision == 1.0

    # Without an explicit test set the comparison is limited to papers the run covered.
    scoped = restrict_manual_to_llm_pmids(manual, llm)
    assert compare_runs(scoped, llm, apply_assumptions=False).manual_rows_scored == 1


def test_condition_precision_ignores_unscored_pmid_llm_rows():
    manual = [_entry(pmid="A", sequence="KLVFF", type="fiber", ph=7.0)]
    llm = [
        _entry(pmid="A", sequence="KLVFF", type="fiber", ph=7.0, extraction_mode=ExtractionMode.LLM),
        _entry(pmid="B", sequence="GGGG", type="none", ph=7.0, extraction_mode=ExtractionMode.LLM),
    ]
    report = compare_runs(manual, llm, apply_assumptions=False)
    assert report.manual_pmids == 1
    assert report.llm_rows_total == 1
    assert report.llm_none_rows == 0
    assert report.condition_precision == 1.0


def test_phase_normalization_used_in_matching():
    manual = [
        _entry(pmid="A", sequence="KLVFF", type="fiber", ph=7.0),
        _entry(pmid="A", sequence="GGGG", type="none", ph=7.0),
    ]
    llm = [
        _entry(pmid="A", sequence="KLVFF", type="nanofiber", ph=7.0, extraction_mode=ExtractionMode.LLM),
        _entry(pmid="A", sequence="GGGG", type="no assembly", ph=7.0, extraction_mode=ExtractionMode.LLM),
    ]
    report = compare_runs(manual, llm, apply_assumptions=False)
    assert report.matched_assembling_pairs == 1
    assert report.matched_none_pairs == 1
    assert report.condition_precision == 1.0

    pm = compare_runs_peptideminer(manual, llm[:1], apply_assumptions=False)
    assert pm.categorical_stats["phase"].normalized_accuracy == 1.0


def test_volume_ratio_separators_fractions_and_nonnull_tokens():
    manual = [
        _entry(pmid="A", sequence="KLVFF", type="fiber", volume_ratio="10/90", solution="PBS"),
        _entry(pmid="A", sequence="AAAA", type="fiber", volume_ratio="50/50", solution="H2O"),
        _entry(pmid="A", sequence="GGGG", type="fiber", volume_ratio="100%", solution="np"),
    ]
    llm = [
        _entry(pmid="A", sequence="KLVFF", type="fiber", volume_ratio="10:90", solution="PBS", extraction_mode=ExtractionMode.LLM),
        _entry(pmid="A", sequence="AAAA", type="fiber", volume_ratio="1/1", solution="H2O", extraction_mode=ExtractionMode.LLM),
        _entry(pmid="A", sequence="GGGG", type="fiber", volume_ratio="1", solution="N/A", extraction_mode=ExtractionMode.LLM),
    ]
    report = compare_runs(manual, llm, apply_assumptions=False)
    assert report.field_stats["volume_ratio"].normalized_match == 3
    assert report.field_stats["solution"].both_nonnull == 2
    assert normalize_volume_ratio("100%") == "1"


def test_strict_identity_match_blocks_terminal_and_conjugate_mismatches():
    manual = [
        _entry(pmid="A", sequence="FF", type="fiber", n_terminal="Fmoc", c_terminal="Free", peptide_conjugate_mixture="conjugate", ph=7.0),
        _entry(pmid="A", sequence="KLVFF", type="fiber", n_terminal="Free", c_terminal="Amidation", linear_cyclic="linear", ph=7.0),
    ]
    llm = [
        _entry(pmid="A", sequence="FF", type="fiber", n_terminal="Free", c_terminal="Free", peptide_conjugate_mixture="peptide", ph=7.0, extraction_mode=ExtractionMode.LLM),
        _entry(pmid="A", sequence="KLVFF", type="fiber", n_terminal="NH2", c_terminal="NH2", linear_cyclic="linear", ph=7.0, extraction_mode=ExtractionMode.LLM),
    ]
    loose = compare_runs(manual, llm, apply_assumptions=False)
    strict = compare_runs(manual, llm, apply_assumptions=False, require_identity=True)
    assert loose.matched_condition_pairs == 2
    assert strict.matched_condition_pairs == 1


def test_peptideminer_nonnull_accuracy_and_clamped_mae():
    manual = [
        _entry(pmid="A", sequence="FF", type="fiber", ph=7.0, peptide_concentration=1.0, conjugate_partner=None),
        _entry(pmid="A", sequence="GG", type="fiber", ph=7.0, peptide_concentration=1.0, conjugate_partner=None),
    ]
    llm = [
        _entry(pmid="A", sequence="FF", type="fiber", ph=7.0, peptide_concentration=1000.0, conjugate_partner=None, extraction_mode=ExtractionMode.LLM),
    ]
    rep = compare_runs_peptideminer(manual, llm, apply_assumptions=False)
    # conjugate_partner is both-null (included in normalized_accuracy, excluded from nonnull_accuracy)
    assert rep.categorical_stats["conjugate_partner"].both_nonnull == 0
    assert rep.average_categorical_nonnull_accuracy == pytest.approx(1.0)
    # Unclamped concentration error exceeds 1.0; clamped error caps at 1.0.
    conc = rep.numerical_stats["concentration"]
    assert conc.normalized_mae > 1.0
    assert conc.clamped_normalized_mae == pytest.approx(1.0)
