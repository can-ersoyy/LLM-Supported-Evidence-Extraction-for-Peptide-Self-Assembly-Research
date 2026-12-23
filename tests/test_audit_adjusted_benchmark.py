"""Unit and integration tests for Audit-Adjusted Benchmark & pipeline integration."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from peptide_extractor import pipeline
from peptide_extractor.db import (
    AuditType,
    DisagreementVerdict,
    ExtractionMethod,
    ExtractionMode,
    GoldenDisagreementAudit,
    PaperContent,
    PaperMetadata,
    PeptideEntry,
)
from peptide_extractor.db.peptide_entry import (
    EvidenceSpan,
    PeptideAssemblyType,
    PeptideExtractionResult,
    PeptideLLMEntry,
)
from peptide_extractor.golden_auditor import (
    AuditJudge,
    FieldAdjudicationVerdict,
    ManualOnlyEntryAdjudicationVerdict,
    UnmatchedEntryAdjudicationVerdict,
)
from peptide_extractor.golden_benchmark import (
    AuditAdjustedBenchmarkReport,
    benchmark_run_with_audit,
    compute_audit_adjusted_benchmark,
)


def _entry(**kwargs) -> PeptideEntry:
    defaults = dict(
        pmid="21833387",
        sequence="FF",
        length=2,
        type="hydrogel",
        n_terminal="Fmoc",
        c_terminal="Free",
        peptide_conjugate_mixture="peptide",
        solution="PBS",
        volume_ratio="1",
        ph=7.0,
        temperature=25.0,
        peptide_concentration=1.0,
        extraction_mode=ExtractionMode.MANUAL,
        run_identifier=0,
    )
    defaults.update(kwargs)
    return PeptideEntry(**defaults)


def _audit(**kwargs) -> GoldenDisagreementAudit:
    defaults = dict(
        pmid="21833387",
        sequence="FF",
        audit_type=AuditType.FIELD_MISMATCH,
        field_name="peptide_concentration",
        verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
        confidence=0.95,
        llm_run_identifier=42,
        audit_run_identifier=100,
    )
    defaults.update(kwargs)
    return GoldenDisagreementAudit(**defaults)


def test_compute_audit_adjusted_benchmark_exclude_from_fp_and_promote_modes():
    # Golden entries:
    # 1) FF in toluene (golden mislabeled as 'hydrogel' + wrong conc 30.68 mM instead of 1.0 mg/ml)
    # 2) KLVFF in PBS (golden has 'Nap' N-terminal typo 'Free', equivalent to '2-naphthaleneacetic acid')
    # 3) VG typo in golden (no real experiment; paper actually tested VE)
    # 4) AAAA genuine missed entry
    manual = [
        _entry(
            id=1,
            pmid="21833387",
            sequence="FF",
            type="hydrogel",  # golden error -> actually organogel
            solution="toluene",
            peptide_concentration=30.68,  # golden error (mM) -> actually 1.0 mg/ml
        ),
        _entry(
            id=2,
            pmid="21833387",
            sequence="KLVFF",
            length=5,
            type="fiber",
            n_terminal="Nap",
            solution="PBS",
            peptide_concentration=2.0,
        ),
        _entry(
            id=3,
            pmid="21833387",
            sequence="VG",  # golden sequence typo -> should be excluded
            type="hydrogel",
            solution="H2O",
        ),
        _entry(
            id=4,
            pmid="21833387",
            sequence="AAAA",
            length=4,
            type="none",
            solution="H2O",
        ),
    ]

    # LLM entries:
    # 10) FF organogel in toluene at 1.0 mg/ml (matches id=1)
    # 11) KLVFF fiber with n_terminal='2-naphthaleneacetic acid' (equivalent normalization to 'Nap')
    # 12) VE hydrogel (valid uncurated experiment in paper!)
    # 13) GGGG hallucinated entry (remains FP)
    llm = [
        _entry(
            id=10,
            pmid="21833387",
            sequence="FF",
            type="organogel",
            solution="toluene",
            peptide_concentration=1.0,
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        ),
        _entry(
            id=11,
            pmid="21833387",
            sequence="KLVFF",
            length=5,
            type="fiber",
            n_terminal="2-naphthaleneacetic acid",
            solution="PBS",
            peptide_concentration=2.0,
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        ),
        _entry(
            id=12,
            pmid="21833387",
            sequence="VE",
            type="hydrogel",
            solution="H2O",
            peptide_concentration=5.0,
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        ),
        _entry(
            id=13,
            pmid="21833387",
            sequence="GGGG",
            length=4,
            type="fiber",
            solution="H2O",
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        ),
    ]

    audits = [
        _audit(
            manual_entry_id=1,
            llm_entry_id=10,
            sequence="FF",
            audit_type=AuditType.FIELD_MISMATCH,
            field_name="type",
            manual_value="hydrogel",
            llm_value="organogel",
            verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
            confidence=0.96,
        ),
        _audit(
            manual_entry_id=1,
            llm_entry_id=10,
            sequence="FF",
            audit_type=AuditType.FIELD_MISMATCH,
            field_name="peptide_concentration",
            manual_value="30.68",
            llm_value="1.0",
            verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
            confidence=0.95,
        ),
        _audit(
            manual_entry_id=2,
            llm_entry_id=11,
            sequence="KLVFF",
            audit_type=AuditType.FIELD_MISMATCH,
            field_name="n_terminal",
            manual_value="Nap",
            llm_value="2-naphthaleneacetic acid",
            verdict=DisagreementVerdict.EQUIVALENT_NORMALIZATION,
            confidence=0.92,
        ),
        _audit(
            manual_entry_id=3,
            llm_entry_id=None,
            sequence="VG",
            audit_type=AuditType.MANUAL_ONLY_ENTRY,
            field_name="entry",
            manual_value="seq=VG, type=hydrogel",
            llm_value=None,
            verdict=DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED,
            confidence=0.94,
        ),
        _audit(
            manual_entry_id=4,
            llm_entry_id=None,
            sequence="AAAA",
            audit_type=AuditType.MANUAL_ONLY_ENTRY,
            field_name="entry",
            manual_value="seq=AAAA, type=none",
            llm_value=None,
            verdict=DisagreementVerdict.GOLDEN_CORRECT_LLM_MISSED,
            confidence=0.91,
        ),
        _audit(
            manual_entry_id=None,
            llm_entry_id=12,
            sequence="VE",
            audit_type=AuditType.LLM_ONLY_ENTRY,
            field_name="entry",
            manual_value=None,
            llm_value="seq=VE, type=hydrogel",
            verdict=DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN,
            confidence=0.93,
        ),
        _audit(
            manual_entry_id=None,
            llm_entry_id=13,
            sequence="GGGG",
            audit_type=AuditType.LLM_ONLY_ENTRY,
            field_name="entry",
            manual_value=None,
            llm_value="seq=GGGG, type=fiber",
            verdict=DisagreementVerdict.HALLUCINATED_OR_OUT_OF_SCOPE,
            confidence=0.90,
        ),
    ]

    # Mode 1: exclude_from_fp (default, conservative)
    rep_excl = compute_audit_adjusted_benchmark(manual, llm, audits)
    assert isinstance(rep_excl, AuditAdjustedBenchmarkReport)
    assert rep_excl.adjustment_summary.field_fixes_applied == 2
    assert rep_excl.adjustment_summary.equivalent_normalizations_applied == 1
    assert rep_excl.adjustment_summary.erroneous_manual_excluded == 1
    assert rep_excl.adjustment_summary.valid_uncurated_llm_excluded_from_fp == 1
    assert rep_excl.adjustment_summary.valid_uncurated_llm_promoted == 0

    # Ensure original input objects were NEVER mutated
    assert manual[0].type == "hydrogel"
    assert manual[0].peptide_concentration == 30.68

    # Raw vs Adjusted Golden metrics:
    # Raw: manual seqs={FF, KLVFF, VG, AAAA} (4), llm seqs={FF, KLVFF, VE, GGGG} (4), overlap=2 -> R=50%, P=50%
    assert rep_excl.raw_golden.sequence_recall == pytest.approx(0.5)
    assert rep_excl.raw_golden.sequence_precision == pytest.approx(0.5)
    assert rep_excl.raw_golden.assembling_condition_recall == pytest.approx(2 / 3)
    assert rep_excl.raw_golden.condition_precision == pytest.approx(2 / 4)

    # Adjusted (exclude_from_fp):
    # VG removed -> manual seqs={FF, KLVFF, AAAA} (3), assembling manual=2 (FF, KLVFF)
    # VE removed from LLM FP pool -> llm seqs={FF, KLVFF, GGGG} (3), llm rows=3, overlap=2
    # Sequence R = 2/3, Sequence P = 2/3, Assembling Condition R = 2/2 = 100%, Condition P = 2/3
    assert rep_excl.adjusted_golden.sequence_recall == pytest.approx(2 / 3)
    assert rep_excl.adjusted_golden.sequence_precision == pytest.approx(2 / 3)
    assert rep_excl.adjusted_golden.assembling_condition_recall == pytest.approx(1.0)
    assert rep_excl.adjusted_golden.condition_precision == pytest.approx(2 / 3)

    # Per-field accuracy improved for type (50% -> 100%) and peptide_concentration (50% -> 100%)
    assert rep_excl.raw_golden.field_stats["type"].normalized_match == 1
    assert rep_excl.adjusted_golden.field_stats["type"].normalized_match == 2
    assert rep_excl.raw_golden.field_stats["peptide_concentration"].normalized_match == 1
    assert rep_excl.adjusted_golden.field_stats["peptide_concentration"].normalized_match == 2

    # PeptideMiner protocol improvements:
    # Raw: VE aligned to unrelated row; FF conc err |1 - 30.68| = 29.68 -> huge RawMAE
    assert rep_excl.raw_peptideminer is not None
    assert rep_excl.adjusted_peptideminer is not None
    assert (
        rep_excl.adjusted_peptideminer.average_categorical_normalized_accuracy
        > rep_excl.raw_peptideminer.average_categorical_normalized_accuracy
    )
    assert (
        rep_excl.adjusted_peptideminer.numerical_stats["concentration"].raw_mae
        < rep_excl.raw_peptideminer.numerical_stats["concentration"].raw_mae
    )
    assert rep_excl.adjusted_peptideminer.numerical_stats["concentration"].raw_mae == pytest.approx(0.0)

    # Mode 2: promote_to_ground_truth
    rep_prom = compute_audit_adjusted_benchmark(
        manual, llm, audits, uncurated_llm_handling="promote_to_ground_truth"
    )
    assert rep_prom.adjustment_summary.valid_uncurated_llm_promoted == 1
    assert rep_prom.adjustment_summary.valid_uncurated_llm_excluded_from_fp == 0
    # Manual seqs: {FF, KLVFF, AAAA, VE} (4), LLM seqs: {FF, KLVFF, VE, GGGG} (4), overlap=3 -> R=75%, P=75%
    assert rep_prom.adjusted_golden.sequence_recall == pytest.approx(3 / 4)
    assert rep_prom.adjusted_golden.sequence_precision == pytest.approx(3 / 4)
    assert rep_prom.adjusted_golden.assembling_condition_recall == pytest.approx(3 / 3)
    assert rep_prom.adjusted_golden.condition_precision == pytest.approx(3 / 4)

    # Formatting check
    formatted = rep_excl.format_report()
    assert "Audit-Adjusted Benchmark Report" in formatted
    assert "Assembling Condition R" in formatted
    assert "PeptideMiner Protocol (Raw vs Audit-Adjusted)" in formatted
    assert "concentration NormMAE (Raw)" in formatted


def test_audit_adjustment_rescues_unpaired_entry_and_never_drops_matched_llm():
    # Manual FF has wrong type='none' while LLM FF has type='hydrogel', blocking pairing initially!
    # Plus LLM FF is also marked VALID_UNCURATED_IN_GOLDEN in an older/stale audit row.
    # After the FIELD_MISMATCH fix sets manual.type = 'hydrogel', FF pairs cleanly and must NOT be dropped!
    manual = [_entry(id=1, sequence="FF", type="none", solution="H2O")]
    llm = [
        _entry(
            id=10,
            sequence="FF",
            type="hydrogel",
            solution="H2O",
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        )
    ]
    audits = [
        _audit(
            manual_entry_id=1,
            llm_entry_id=10,
            sequence="FF",
            audit_type=AuditType.FIELD_MISMATCH,
            field_name="type",
            manual_value="none",
            llm_value="hydrogel",
            verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
            confidence=0.95,
        ),
        _audit(
            manual_entry_id=None,
            llm_entry_id=10,
            sequence="FF",
            audit_type=AuditType.LLM_ONLY_ENTRY,
            field_name="entry",
            llm_value="seq=FF, type=hydrogel",
            verdict=DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN,
            confidence=0.95,
        ),
    ]

    rep = compute_audit_adjusted_benchmark(manual, llm, audits)
    assert rep.raw_golden.matched_condition_pairs == 0
    assert rep.adjusted_golden.matched_condition_pairs == 1
    assert rep.adjusted_golden.llm_rows_total == 1
    assert rep.adjustment_summary.valid_uncurated_llm_excluded_from_fp == 0


def test_human_verdict_override_and_min_confidence_filtering():
    manual = [_entry(id=1, sequence="FF", ph=7.4)]
    llm = [
        _entry(
            id=10,
            sequence="FF",
            ph=7.0,
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        )
    ]

    # Low-confidence LLM verdict (0.5 < 0.8) without human override is ignored
    low_conf_audit = _audit(
        manual_entry_id=1,
        llm_entry_id=10,
        field_name="ph",
        manual_value="7.4",
        llm_value="7.0",
        verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
        confidence=0.50,
        human_verdict=None,
    )
    rep_ignored = compute_audit_adjusted_benchmark(
        manual, llm, [low_conf_audit], min_confidence=0.8
    )
    assert rep_ignored.adjustment_summary.field_fixes_applied == 0
    assert rep_ignored.adjusted_golden.field_stats["ph"].normalized_match == 0

    # Human verdict overrides low confidence and applies fix
    human_override_audit = _audit(
        manual_entry_id=1,
        llm_entry_id=10,
        field_name="ph",
        manual_value="7.4",
        llm_value="7.0",
        verdict=DisagreementVerdict.GOLDEN_CORRECT_LLM_WRONG,
        confidence=0.20,
        human_verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
    )
    rep_human = compute_audit_adjusted_benchmark(
        manual, llm, [human_override_audit], min_confidence=0.8, prefer_human_verdict=True
    )
    assert rep_human.adjustment_summary.field_fixes_applied == 1
    assert rep_human.adjusted_golden.field_stats["ph"].normalized_match == 1

    # When prefer_human_verdict=False, falls back to LLM verdict & min_confidence check
    rep_no_human = compute_audit_adjusted_benchmark(
        manual, llm, [human_override_audit], min_confidence=0.8, prefer_human_verdict=False
    )
    assert rep_no_human.adjustment_summary.field_fixes_applied == 0


def test_benchmark_run_with_audit_selects_latest_audit_run_from_db():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        m1 = _entry(pmid="22005767", sequence="FF", ph=7.4, run_identifier=0)
        m2 = _entry(pmid="22005767", sequence="FA", run_identifier=0)
        l1 = _entry(
            pmid="22005767",
            sequence="FF",
            ph=7.0,
            extraction_mode=ExtractionMode.LLM,
            run_identifier=55,
        )
        session.add_all([m1, m2, l1])
        session.commit()
        session.refresh(m1)
        session.refresh(m2)
        session.refresh(l1)

        # Older audit run (100): only marked ph ambiguous
        session.add(
            _audit(
                pmid="22005767",
                manual_entry_id=m1.id,
                llm_entry_id=l1.id,
                sequence="FF",
                audit_type=AuditType.FIELD_MISMATCH,
                field_name="ph",
                manual_value="7.4",
                llm_value="7.0",
                verdict=DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN,
                confidence=0.5,
                llm_run_identifier=55,
                audit_run_identifier=100,
            )
        )
        # Newer audit run (200): fixed ph + marked FA typo
        session.add_all(
            [
                _audit(
                    pmid="22005767",
                    manual_entry_id=m1.id,
                    llm_entry_id=l1.id,
                    sequence="FF",
                    audit_type=AuditType.FIELD_MISMATCH,
                    field_name="ph",
                    manual_value="7.4",
                    llm_value="7.0",
                    verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
                    confidence=0.95,
                    llm_run_identifier=55,
                    audit_run_identifier=200,
                ),
                _audit(
                    pmid="22005767",
                    manual_entry_id=m2.id,
                    llm_entry_id=None,
                    sequence="FA",
                    audit_type=AuditType.MANUAL_ONLY_ENTRY,
                    field_name="entry",
                    manual_value="seq=FA",
                    verdict=DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED,
                    confidence=0.93,
                    llm_run_identifier=55,
                    audit_run_identifier=200,
                ),
            ]
        )
        session.commit()

        # Default audit_run_identifier=None selects latest (200)
        rep_latest = benchmark_run_with_audit(55, pmids=["22005767"], session=session)
        assert rep_latest.adjustment_summary.field_fixes_applied == 1
        assert rep_latest.adjustment_summary.erroneous_manual_excluded == 1
        assert rep_latest.adjusted_golden.sequence_recall == pytest.approx(1.0)
        assert rep_latest.adjusted_golden.field_stats["ph"].normalized_match == 1

        # Explicit older audit_run_identifier=100 applies no fixes
        rep_old = benchmark_run_with_audit(
            55, audit_run_identifier=100, pmids=["22005767"], session=session
        )
        assert rep_old.adjustment_summary.field_fixes_applied == 0
        assert rep_old.adjusted_golden.sequence_recall == pytest.approx(0.5)


def test_pipeline_run_audit_adjusted_benchmark_and_agentic_extraction_method():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    sample_xml = (
        "<article><body><sec><title>Results</title>"
        "<p>FF formed a hydrogel in PBS at 1.0 mg/ml and 25 C.</p>"
        "</sec></body></article>"
    )

    def _mock_audit_ctrl(*args, **kwargs):
        schema_cls = kwargs.get("structured_output")
        ctrl = MagicMock()
        if schema_cls is FieldAdjudicationVerdict:
            ctrl.extract_peptides.return_value = FieldAdjudicationVerdict(
                verdict="llm_correct_golden_wrong",
                confidence=0.95,
                reason="Paper reports 1.0 mg/ml.",
            )
        elif schema_cls is ManualOnlyEntryAdjudicationVerdict:
            ctrl.extract_peptides.return_value = ManualOnlyEntryAdjudicationVerdict(
                verdict="golden_wrong_or_unsupported",
                confidence=0.95,
                reason="FA is a typo for FF.",
            )
        else:
            ctrl.extract_peptides.return_value = UnmatchedEntryAdjudicationVerdict(
                verdict="valid_uncurated_in_golden",
                confidence=0.90,
                reason="Valid.",
            )
        return ctrl

    with Session(engine) as session:
        paper = PaperMetadata(
            title="FF Hydrogel Study",
            abstract="FF self-assembly in PBS.",
            pmid="22005767",
            doi="10.1000/test.pipeline",
            is_open_access=True,
        )
        session.add(paper)
        session.commit()
        session.refresh(paper)

        session.add(
            PaperContent(
                paper_id=paper.id,
                format="xml",
                source="pmc",
                blob_url="https://example.invalid/22005767.xml",
            )
        )
        session.add_all(
            [
                _entry(
                    paper_id=paper.id,
                    pmid="22005767",
                    sequence="FF",
                    peptide_concentration=3.2,
                    run_identifier=0,
                ),
                _entry(
                    paper_id=paper.id,
                    pmid="22005767",
                    sequence="FA",
                    run_identifier=0,
                ),
            ]
        )
        session.commit()

        fake_extraction = PeptideExtractionResult(
            entries=[
                PeptideLLMEntry(
                    sequence="FF",
                    type=PeptideAssemblyType.HYDROGEL,
                    n_terminal="Fmoc",
                    c_terminal="Free",
                    solution="PBS",
                    volume_ratio=[1],
                    ph=7.0,
                    temperature=25.0,
                    peptide_concentration=1.0,
                    evidence_span=EvidenceSpan(
                        sequence="[sec-0/p-0/s-0]",
                        peptide_concentration="[sec-0/p-0/s-0]",
                    ),
                )
            ]
        )

        with (
            patch.object(PaperContent, "get_content", return_value=sample_xml),
            patch.object(pipeline, "run_extraction", return_value=fake_extraction),
            patch(
                "peptide_extractor.golden_auditor.LLMController",
                side_effect=_mock_audit_ctrl,
            ) as mock_ctrl_cls,
        ):
            failed_ids, run_id = pipeline.run_peptide_extraction(
                session=session,
                save=True,
                agentic=True,
                delay_seconds=0.0,
                log_to_file=False,
                pmid="22005767",
            )
            assert failed_ids == []

            saved_llm = session.exec(
                select(PeptideEntry).where(PeptideEntry.run_identifier == run_id)
            ).all()
            assert len(saved_llm) == 1
            assert saved_llm[0].extraction_method == ExtractionMethod.AGENTIC

            # First call creates audits (including MANUAL_ONLY_ENTRY for FA)
            report = pipeline.run_audit_adjusted_benchmark(
                run_id,
                pmids=["22005767"],
                log_to_file=False,
                session=session,
            )
            assert report.adjustment_summary.field_fixes_applied == 1
            assert report.adjustment_summary.erroneous_manual_excluded == 1
            assert report.adjusted_golden.sequence_recall == pytest.approx(1.0)
            assert report.adjusted_golden.assembling_condition_recall == pytest.approx(1.0)
            call_count_after_first = mock_ctrl_cls.call_count
            assert call_count_after_first > 0

            # Second call reuses existing DB audits without re-running adjudicator LLM
            report_cached = pipeline.run_audit_adjusted_benchmark(
                run_id,
                pmids=["22005767"],
                log_to_file=False,
                session=session,
            )
            assert mock_ctrl_cls.call_count == call_count_after_first
            assert report_cached.adjusted_golden.sequence_recall == pytest.approx(1.0)

            # Another judge does not reuse the first judge's audits: a new audit run is made
            gemma = AuditJudge(provider="ollama", model_name="gemma4:26b", temperature=1.0, think=False)
            report_gemma = pipeline.run_audit_adjusted_benchmark(
                run_id,
                pmids=["22005767"],
                judge=gemma,
                log_to_file=False,
                session=session,
            )
            assert mock_ctrl_cls.call_count > call_count_after_first
            assert report_gemma.adjusted_golden.sequence_recall == pytest.approx(1.0)
            judged = session.exec(
                select(GoldenDisagreementAudit).where(GoldenDisagreementAudit.llm_run_identifier == run_id)
            ).all()
            assert {a.adjudicator_model for a in judged} == {"gemini-3.5-flash-lite", "gemma4:26b"}
            assert len({a.audit_run_identifier for a in judged}) == 2
            gemma_kwargs = mock_ctrl_cls.call_args.kwargs
            assert gemma_kwargs["temperature"] == 1.0 and gemma_kwargs["reasoning"] is False
            assert gemma_kwargs["loop_guard"] is True


def test_audit_exclude_from_fp_does_not_self_match_in_pm_and_filters_dropped_pmid():
    manual = [
        _entry(id=1, pmid="A", sequence="KLVFF", type="fiber", ph=7.0),
        _entry(id=2, pmid="B", sequence="GGGG", type="fiber", ph=7.0),
    ]
    llm = [
        _entry(id=10, pmid="A", sequence="KLVFF", type="fiber", ph=5.0, extraction_mode=ExtractionMode.LLM, run_identifier=1),
        _entry(id=11, pmid="A", sequence="AAAA", type="hydrogel", ph=9.0, extraction_mode=ExtractionMode.LLM, run_identifier=1),
        _entry(id=12, pmid="B", sequence="GGGG", type="fiber", ph=7.0, extraction_mode=ExtractionMode.LLM, run_identifier=1),
        _entry(id=13, pmid="B", sequence="WWWW", type="fiber", ph=7.0, extraction_mode=ExtractionMode.LLM, run_identifier=1),
    ]
    audits = [
        _audit(
            pmid="A",
            sequence="AAAA",
            manual_entry_id=None,
            llm_entry_id=11,
            audit_type=AuditType.LLM_ONLY_ENTRY,
            field_name="entry",
            verdict=DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN,
            confidence=0.95,
        ),
        _audit(
            pmid="B",
            sequence="GGGG",
            manual_entry_id=2,
            llm_entry_id=None,
            audit_type=AuditType.MANUAL_ONLY_ENTRY,
            field_name="entry",
            verdict=DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED,
            confidence=0.95,
        ),
    ]
    rep = compute_audit_adjusted_benchmark(manual, llm, audits, apply_assumptions=False)
    assert rep.adjusted_golden.manual_pmids == 1
    assert rep.adjusted_golden.llm_rows_total == 1
    assert rep.adjusted_golden.condition_precision == pytest.approx(1.0)
    # Row 11 is excluded from adj_llm_for_pm rather than promoted as a self-match,
    # leaving only row 10 on PMID A (|5.0 - 7.0| / (12.0 - 3.0) = 2/9).
    assert rep.adjusted_peptideminer is not None
    assert rep.adjusted_peptideminer.manual_rows_scored == 1
    assert rep.adjusted_peptideminer.numerical_stats["ph"].evaluated == 1
    assert rep.adjusted_peptideminer.numerical_stats["ph"].normalized_mae == pytest.approx(2.0 / 9.0)


def test_audit_field_fix_uses_audit_value_when_raw_llm_is_none_and_skips_ambiguous():
    manual = [
        _entry(id=1, pmid="A", sequence="KLVFF", type="fiber", solution="PBS", ph=5.0),
        _entry(id=2, pmid="A", sequence="FF", type="fiber", ph=7.0),
        _entry(id=3, pmid="A", sequence="FF", type="hydrogel", ph=6.0),
    ]
    llm = [
        _entry(id=10, pmid="A", sequence="KLVFF", type="fiber", solution="PBS", ph=None, extraction_mode=ExtractionMode.LLM, run_identifier=1),
    ]
    audits = [
        _audit(
            pmid="A",
            sequence="KLVFF",
            manual_entry_id=1,
            llm_entry_id=10,
            audit_type=AuditType.FIELD_MISMATCH,
            field_name="ph",
            manual_value="5.0",
            llm_value="7.4",
            verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
            confidence=0.95,
        ),
        _audit(
            pmid="A",
            sequence="FF",
            manual_entry_id=999,
            llm_entry_id=None,
            audit_type=AuditType.MANUAL_ONLY_ENTRY,
            field_name="entry",
            manual_value="unmatched summary",
            verdict=DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED,
            confidence=0.95,
        ),
    ]
    rep = compute_audit_adjusted_benchmark(manual, llm, audits, apply_assumptions=True)
    # Field fix must preserve 7.4 from audit.llm_value instead of copying raw None.
    assert rep.adjusted_golden.field_stats["ph"].normalized_match == 1
    # Ambiguous FF exclusion (2 candidates, unmatched ID/value) must be skipped, not drop FF id=2.
    assert rep.adjustment_summary.erroneous_manual_excluded == 0
    assert rep.adjusted_golden.manual_rows_scored == 3
