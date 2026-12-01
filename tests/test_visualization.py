import matplotlib.pyplot as plt
import pytest
import yaml
from click.testing import CliRunner
from matplotlib.figure import Figure
from sqlmodel import Session, SQLModel, create_engine

from peptide_extractor.cli import cli
from peptide_extractor.db import (
    AuditType,
    DatasetSubset,
    DisagreementVerdict,
    ExtractionEvaluation,
    ExtractionMode,
    GoldenDisagreementAudit,
    PaperMetadata,
    PaperRelevance,
    PaperStatus,
    PeptideEntry,
    get_records,
)
from peptide_extractor.pipeline import run_visualization
from peptide_extractor.visualization import (
    VisualizationCompatibilityError,
    VisualizationOperation,
    _build_peptideminer_reports_from_df,
    _df_to_peptide_entries,
    get_supported_operations,
    records_to_dataframe,
    validate_operations_for_model,
    visualize,
)


@pytest.fixture
def viz_session():
    """In-memory SQLite database seeded with multi-run records for all models."""
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}
    )
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        p1 = PaperMetadata(
            id=1,
            title="Paper 1",
            abstract="Abstract 1",
            pmid="1001",
            status=PaperStatus.USABLE,
            is_open_access=True,
            dataset_subset=DatasetSubset.SCRAPED,
            run_identifier=10,
        )
        p2 = PaperMetadata(
            id=2,
            title="Paper 2",
            abstract="Abstract 2",
            pmid="1002",
            status=PaperStatus.DISCARD,
            is_open_access=False,
            dataset_subset=DatasetSubset.GOLDEN_BENCHMARK,
            run_identifier=10,
        )
        p3 = PaperMetadata(
            id=3,
            title="Paper 3",
            abstract="Abstract 3",
            pmid="1003",
            status=PaperStatus.NOT_PROCESSED,
            is_open_access=True,
            dataset_subset=DatasetSubset.SCRAPED,
            run_identifier=20,
        )
        session.add_all([p1, p2, p3])

        e1 = PeptideEntry(
            id=1,
            paper_id=1,
            sequence="FF",
            length=2,
            type="nanotube",
            n_terminal="Fmoc",
            c_terminal="Free",
            ph=7.0,
            pmid="1001",
            extraction_mode=ExtractionMode.LLM,
            model="gemini-3.5-flash-lite",
            run_identifier=100,
        )
        e2 = PeptideEntry(
            id=2,
            paper_id=1,
            sequence="KLVFF",
            length=5,
            type="fiber",
            n_terminal="Acetylation",
            pmid="1001",
            extraction_mode=ExtractionMode.LLM,
            model="gemini-3.5-flash-lite",
            run_identifier=100,
        )
        e3 = PeptideEntry(
            id=3,
            paper_id=2,
            sequence="FKFEFKFE",
            length=8,
            type="hydrogel",
            ph=7.4,
            temperature=25.0,
            pmid="1002",
            extraction_mode=ExtractionMode.LLM,
            model="gemma-4-31b-it",
            run_identifier=200,
        )
        m1 = PeptideEntry(
            id=4,
            paper_id=1,
            sequence="FF",
            length=2,
            type="tube",
            n_terminal="Fmoc",
            c_terminal="Free",
            ph=7.0,
            temperature=25.0,
            peptide_concentration=5.0,
            solution="H2O",
            volume_ratio="1",
            pmid="1001",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        session.add_all([e1, e2, e3, m1])

        ev1 = ExtractionEvaluation(
            id=1,
            peptide_entry_id=1,
            groundness_rate=0.9,
            faithfulness_rate=0.95,
            completeness_rate=0.8,
            run_identifier=300,
        )
        ev2 = ExtractionEvaluation(
            id=2,
            peptide_entry_id=2,
            groundness_rate=0.75,
            faithfulness_rate=0.85,
            completeness_rate=0.7,
            run_identifier=300,
        )
        ev3 = ExtractionEvaluation(
            id=3,
            peptide_entry_id=3,
            groundness_rate=0.88,
            faithfulness_rate=0.92,
            completeness_rate=0.65,
            run_identifier=301,
        )
        session.add_all([ev1, ev2, ev3])

        r1 = PaperRelevance(
            id=1,
            paper_id=1,
            is_relevant=True,
            confidence=0.95,
            provider="google_genai",
            model_name="gemma-4-31b-it",
            run_identifier=400,
        )
        r2 = PaperRelevance(
            id=2,
            paper_id=2,
            is_relevant=False,
            confidence=0.85,
            provider="google_genai",
            model_name="gemma-4-31b-it",
            run_identifier=400,
        )
        r3 = PaperRelevance(
            id=3,
            paper_id=3,
            is_relevant=True,
            confidence=0.72,
            provider="ollama",
            model_name="llama4",
            run_identifier=401,
        )
        session.add_all([r1, r2, r3])
        session.commit()

        yield session

    plt.close("all")


def test_get_records_supports_extraction_evaluation(viz_session):
    evals = get_records("extraction_evaluation", session=viz_session, run_identifier=300)
    assert len(evals) == 2
    assert all(isinstance(ev, ExtractionEvaluation) for ev in evals)


def test_get_supported_operations():
    all_ops = get_supported_operations()
    assert len(all_ops) == len(VisualizationOperation)

    peptide_ops = get_supported_operations(PeptideEntry)
    assert VisualizationOperation.PEPTIDE_COLUMN_COMPLETION in peptide_ops
    assert VisualizationOperation.EVALUATION_BOXPLOT not in peptide_ops

    eval_ops = get_supported_operations("extraction_evaluation")
    assert VisualizationOperation.EVALUATION_BOXPLOT in eval_ops
    assert VisualizationOperation.RELEVANCE_CONFIDENCE_HIST not in eval_ops


def test_incompatible_operation_raises_error(viz_session, tmp_path):
    with pytest.raises(VisualizationCompatibilityError):
        visualize(
            operations=[VisualizationOperation.EVALUATION_BOXPLOT],
            model=PeptideEntry,
            session=viz_session,
            output_dir=tmp_path,
            run_identifier=100,
        )

    with pytest.raises(VisualizationCompatibilityError):
        visualize(
            operations=["peptide_length_distribution"],
            model="paper_relevance",
            session=viz_session,
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError):
        validate_operations_for_model(["non_existent_op"], PeptideEntry)


def test_mismatched_records_and_model_raises_error(viz_session, tmp_path):
    peptides = get_records(PeptideEntry, session=viz_session)
    with pytest.raises(VisualizationCompatibilityError):
        visualize(
            operations=["evaluation_boxplot"],
            model=ExtractionEvaluation,
            records=peptides,
            output_dir=tmp_path,
        )


def test_visualize_peptide_entries_multi_run(viz_session, tmp_path):
    ops = [
        VisualizationOperation.PEPTIDE_COLUMN_COMPLETION,
        VisualizationOperation.PEPTIDE_LENGTH_DISTRIBUTION,
        VisualizationOperation.EXTRACTIONS_PER_PAPER,
        VisualizationOperation.PEPTIDE_MORPHOLOGY_DISTRIBUTION,
        VisualizationOperation.PEPTIDE_RUN_COMPARISON,
    ]
    results = visualize(
        operations=ops,
        model="peptide_entry",
        session=viz_session,
        output_dir=tmp_path,
        save=True,
        run_identifier=[100, 200],
    )

    assert set(results.keys()) == set(ops)
    for op, res in results.items():
        assert res.record_count == 3
        assert isinstance(res.figure, Figure)
        assert res.output_path is not None and res.output_path.exists()


def test_visualize_extraction_evaluation(viz_session, tmp_path):
    ops = [
        "evaluation_boxplot",
        "evaluation_summary_range",
        "evaluation_distribution",
    ]
    results = visualize(
        operations=ops,
        model=ExtractionEvaluation,
        session=viz_session,
        output_dir=tmp_path,
        run_identifier=[300, 301],
    )

    assert len(results) == 3
    for res in results.values():
        assert res.record_count == 3
        assert res.output_path is not None and res.output_path.exists()


def test_visualize_paper_relevance_and_metadata(viz_session, tmp_path):
    rel_results = visualize(
        operations=["relevance_confidence_hist", "relevance_outcome_counts"],
        model=PaperRelevance,
        session=viz_session,
        output_dir=tmp_path / "rel",
        run_identifier=[400, 401],
    )
    assert len(rel_results) == 2
    assert all(r.record_count == 3 and r.output_path.exists() for r in rel_results.values())

    meta_results = visualize(
        operations=[VisualizationOperation.PAPER_STATUS_COUNTS],
        model=PaperMetadata,
        session=viz_session,
        output_dir=tmp_path / "meta",
    )
    assert len(meta_results) == 1
    assert meta_results[VisualizationOperation.PAPER_STATUS_COUNTS].record_count == 3
    assert meta_results[VisualizationOperation.PAPER_STATUS_COUNTS].output_path.exists()


def test_visualize_empty_query_returns_empty_dict(viz_session, tmp_path):
    results = visualize(
        operations=["peptide_length_distribution"],
        model=PeptideEntry,
        session=viz_session,
        output_dir=tmp_path,
        run_identifier=999999,
    )
    assert results == {}


def test_run_visualization_pipeline_step(viz_session, tmp_path):
    results, viz_id = run_visualization(
        operations=["peptide_column_completion", "peptide_run_comparison"],
        model="peptide_entry",
        session=viz_session,
        output_dir=tmp_path,
        viz_run_identifier=777,
        log_to_file=False,
        run_identifier=[100, 200],
    )
    assert viz_id == 777
    assert len(results) == 2
    for res in results.values():
        assert res.output_path is not None and res.output_path.exists()


def test_cli_run_pipeline_visualization_step(viz_session, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "peptide_extractor.pipeline.get_session_context",
        lambda *args, **kwargs: _session_ctx(viz_session),
    )
    monkeypatch.setattr("peptide_extractor.pipeline.init_db", lambda *args, **kwargs: None)

    cfg_path = tmp_path / "viz_config.yaml"
    out_dir = tmp_path / "diagrams"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "steps": ["visualization"],
                "visualization": {
                    "run_identifier": 888,
                    "model": "peptide_entry",
                    "operations": ["peptide_column_completion"],
                    "output_dir": str(out_dir),
                    "kwargs": {"run_identifier": [100, 200]},
                },
            }
        )
    )

    runner = CliRunner()
    res = runner.invoke(cli, ["run_pipeline", "-c", str(cfg_path), "--no-log-to-file"])
    assert res.exit_code == 0, res.output
    assert (out_dir / "peptide_column_completion.png").exists()


def test_visualize_peptideminer_benchmark_plots(viz_session, tmp_path):
    ops = [
        VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY,
        VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE,
    ]
    results = visualize(
        operations=ops,
        model=PeptideEntry,
        session=viz_session,
        output_dir=tmp_path,
        save=True,
        plot_kwargs={"include_paper_baselines": False},
        run_identifier=[0, 100],
    )
    assert set(results.keys()) == set(ops)
    for op, res in results.items():
        assert isinstance(res.figure, Figure)
        assert res.output_path is not None and res.output_path.exists()


def test_df_to_peptide_entries_preserves_id(viz_session):
    entries = get_records(PeptideEntry, session=viz_session, run_identifier=[0, 100])
    df = records_to_dataframe(entries)
    reconstructed = _df_to_peptide_entries(df)
    ids_orig = sorted(e.id for e in entries)
    ids_rec = sorted(e.id for e in reconstructed)
    assert ids_orig == ids_rec
    assert all(eid is not None for eid in ids_rec)


def test_visualize_audit_adjusted_plots_with_db_and_audits_by_run(viz_session, tmp_path):
    # Add an older audit run (900) and a newer audit run (901) for run 100,
    # fixing manual id=4 type ('tube' -> 'nanotube' matching llm id=1)
    # and confirming llm id=2 (KLVFF) is valid uncurated.
    older_audit = GoldenDisagreementAudit(
        pmid="1001",
        paper_id=1,
        manual_entry_id=4,
        llm_entry_id=1,
        sequence="FF",
        audit_type=AuditType.FIELD_MISMATCH,
        field_name="type",
        manual_value="tube",
        llm_value="nanotube",
        verdict=DisagreementVerdict.GOLDEN_CORRECT_LLM_WRONG,
        confidence=0.95,
        llm_run_identifier=100,
        audit_run_identifier=900,
    )
    latest_fix = GoldenDisagreementAudit(
        pmid="1001",
        paper_id=1,
        manual_entry_id=4,
        llm_entry_id=1,
        sequence="FF",
        audit_type=AuditType.FIELD_MISMATCH,
        field_name="type",
        manual_value="tube",
        llm_value="nanotube",
        verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
        confidence=0.95,
        llm_run_identifier=100,
        audit_run_identifier=901,
    )
    latest_uncurated = GoldenDisagreementAudit(
        pmid="1001",
        paper_id=1,
        manual_entry_id=None,
        llm_entry_id=2,
        sequence="KLVFF",
        audit_type=AuditType.LLM_ONLY_ENTRY,
        field_name="entry",
        manual_value=None,
        llm_value="seq=KLVFF",
        verdict=DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN,
        confidence=0.92,
        llm_run_identifier=100,
        audit_run_identifier=901,
    )
    # Audit on a PMID not in manual should be ignored by PMID filtering
    other_pmid_audit = GoldenDisagreementAudit(
        pmid="9999",
        paper_id=1,
        manual_entry_id=4,
        llm_entry_id=1,
        sequence="FF",
        audit_type=AuditType.FIELD_MISMATCH,
        field_name="type",
        manual_value="tube",
        llm_value="nanotube",
        verdict=DisagreementVerdict.GOLDEN_CORRECT_LLM_WRONG,
        confidence=0.99,
        llm_run_identifier=100,
        audit_run_identifier=901,
    )
    viz_session.add_all([older_audit, latest_fix, latest_uncurated, other_pmid_audit])
    viz_session.commit()

    # Verify _build_peptideminer_reports_from_df loads latest audit_run_identifier=901 from DB
    # and appends " (Adj)" when run_labels is not given, while falling back cleanly for run 200.
    entries = get_records(PeptideEntry, session=viz_session, run_identifier=[0, 100, 200])
    df = records_to_dataframe(entries)
    raw_reports = _build_peptideminer_reports_from_df(
        df, include_paper_baselines=False, apply_audit_adjustments=False
    )
    adj_reports = _build_peptideminer_reports_from_df(
        df,
        include_paper_baselines=False,
        apply_audit_adjustments=True,
        session=viz_session,
    )
    assert "gemini-3.5-flash-lite (run 100) (Adj)" in adj_reports
    assert "gemma-4-31b-it (run 200)" in adj_reports  # no audits -> graceful fallback
    assert (
        adj_reports["gemini-3.5-flash-lite (run 100) (Adj)"].categorical_stats["phase"].normalized_accuracy
        > raw_reports["gemini-3.5-flash-lite (run 100)"].categorical_stats["phase"].normalized_accuracy
    )

    # Custom run_labels should be preserved verbatim without adding " (Adj)"
    adj_custom = _build_peptideminer_reports_from_df(
        df,
        include_paper_baselines=False,
        run_labels={100: "Ours Standard"},
        apply_audit_adjustments=True,
        audits_by_run={100: [latest_fix, latest_uncurated]},
    )
    assert "Ours Standard" in adj_custom

    ops = [
        VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY,
        VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE,
        VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY,
    ]
    results = visualize(
        operations=ops,
        model=PeptideEntry,
        session=viz_session,
        output_dir=tmp_path / "adj_db",
        save=True,
        plot_kwargs={
            "include_paper_baselines": False,
            "run_labels": {100: "Ours Standard"},
            "apply_audit_adjustments": True,
        },
        run_identifier=[0, 100],
    )
    assert set(results.keys()) == set(ops)
    for op, res in results.items():
        assert isinstance(res.figure, Figure)
        assert res.output_path is not None and res.output_path.exists()
        title_text = res.figure.axes[0].get_title()
        assert "(Audit-Adjusted)" in title_text

    summary_ax = results[VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY].figure.axes[0]
    tick_labels = [t.get_text() for t in summary_ax.get_xticklabels()]
    assert tick_labels == [
        "Sequence Recall",
        "Sequence Precision",
        "Sequence F1",
        "Assembling Recall",
        "None Recall",
        "Condition Precision",
    ]
    assert summary_ax.get_ylim() == (0.0, 110.0)


def test_per_paper_benchmark_breakdown_and_csv(viz_session, tmp_path):
    """Per-paper breakdown supports raw + audit-adjusted plots and reproducible CSV export."""
    from peptide_extractor.db import (
        AuditType,
        DisagreementVerdict,
        ExtractionMode,
        GoldenDisagreementAudit,
    )
    from peptide_extractor.golden_benchmark import diagnose_run_per_pmid

    # Seed two papers: one easy (1 row), one harder (2 rows)
    m1 = PeptideEntry(
        pmid="9000001",
        sequence="KLVFF",
        length=5,
        type="fiber",
        n_terminal="Free",
        c_terminal="Free",
        solution="H2O",
        extraction_mode=ExtractionMode.MANUAL,
        run_identifier=0,
    )
    m2 = PeptideEntry(
        pmid="9000002",
        sequence="FF",
        length=2,
        type="hydrogel",
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="PBS",
        extraction_mode=ExtractionMode.MANUAL,
        run_identifier=0,
    )
    m3 = PeptideEntry(
        pmid="9000002",
        sequence="VV",
        length=2,
        type="none",
        n_terminal="Free",
        c_terminal="Free",
        solution="PBS",
        extraction_mode=ExtractionMode.MANUAL,
        run_identifier=0,
    )
    l1 = PeptideEntry(
        pmid="9000001",
        sequence="KLVFF",
        length=5,
        type="fiber",
        n_terminal="Free",
        c_terminal="Free",
        solution="H2O",
        extraction_mode=ExtractionMode.LLM,
        run_identifier=500,
    )
    l2 = PeptideEntry(
        pmid="9000002",
        sequence="FF",
        length=2,
        type="fiber",  # disagrees with manual hydrogel
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="PBS",
        extraction_mode=ExtractionMode.LLM,
        run_identifier=500,
    )
    viz_session.add_all([m1, m2, m3, l1, l2])
    viz_session.commit()

    audit = GoldenDisagreementAudit(
        pmid="9000002",
        manual_entry_id=m2.id,
        llm_entry_id=l2.id,
        sequence="FF",
        audit_type=AuditType.FIELD_MISMATCH,
        field_name="type",
        manual_value="hydrogel",
        llm_value="fiber",
        verdict=DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG,
        confidence=0.95,
        llm_run_identifier=500,
        audit_run_identifier=1,
    )
    viz_session.add(audit)
    viz_session.commit()

    csv_path = tmp_path / "per_paper.csv"
    diags, table = diagnose_run_per_pmid(
        llm_run_identifier=500,
        pmids=["9000001", "9000002"],
        apply_audit_adjustments=True,
        export_csv_path=csv_path,
        session=viz_session,
    )
    assert len(diags) == 2
    assert csv_path.exists()
    assert "MICRO" in table and "MACRO" in table and "MEDIAN" in table

    results = visualize(
        operations=[VisualizationOperation.PER_PAPER_BENCHMARK_BREAKDOWN],
        model=PeptideEntry,
        session=viz_session,
        output_dir=tmp_path / "per_paper_viz",
        save=True,
        plot_kwargs={
            "run_labels": {500: "Test Run"},
            "apply_audit_adjustments": True,
            "metric": "condition_f1",
        },
        run_identifier=[0, 500],
        pmid=["9000001", "9000002"],
    )
    res = results[VisualizationOperation.PER_PAPER_BENCHMARK_BREAKDOWN]
    assert isinstance(res.figure, Figure)
    assert res.output_path is not None and res.output_path.exists()

    # Also test combined raw + audit-adjusted overlays and all 3 per-paper grid operations
    combined = visualize(
        operations=[
            VisualizationOperation.PEPTIDEMINER_CATEGORICAL_ACCURACY,
            VisualizationOperation.PEPTIDEMINER_NUMERICAL_MAE,
            VisualizationOperation.GOLDEN_BENCHMARK_SUMMARY,
            VisualizationOperation.PER_PAPER_CATEGORICAL_GRID,
            VisualizationOperation.PER_PAPER_RECALL_GRID,
            VisualizationOperation.PER_PAPER_NUMERICAL_MAE_GRID,
        ],
        model=PeptideEntry,
        session=viz_session,
        output_dir=tmp_path / "combined_viz",
        save=True,
        plot_kwargs={
            "include_paper_baselines": False,
            "run_labels": {500: "Test Run"},
            "overlay_audit_adjustments": True,
            "apply_audit_adjustments": True,
        },
        run_identifier=[0, 500],
        pmid=["9000001", "9000002"],
    )
    for op_res in combined.values():
        assert isinstance(op_res.figure, Figure)
        assert op_res.output_path is not None and op_res.output_path.exists()


from contextlib import contextmanager


@contextmanager
def _session_ctx(session):
    yield session
