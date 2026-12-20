"""Unit and integration tests for the multi-agent peptide extraction package."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from sqlmodel import Session, SQLModel, create_engine, select

from peptide_extractor.agentic import (
    AgenticExtractionConfig,
    EntityRegistryResult,
    ExtractionOrchestrator,
    FieldUpdate,
    PeptideAlias,
    RefinerPatchResult,
    ReviewerFeedback,
    ReviewIssue,
    apply_refiner_patch,
    canonicalize_solution,
    convert_concentration_to_mg_ml,
    estimate_peptide_mw,
    extract_paper_detection_methods,
    normalize_terminal_cap,
    sanitize_and_validate_entries,
    split_sequence_and_caps,
)
from peptide_extractor.db import (
    PaperContent,
    PaperMetadata,
    PeptideEntry,
)
from peptide_extractor.db.peptide_entry import (
    EvidenceSpan,
    PeptideAssemblyType,
    PeptideConjugateMixture,
    PeptideExtractionResult,
    PeptideLinearity,
    PeptideLLMEntry,
)
from peptide_extractor.extraction import (
    CompactTableCondition,
    CompactTableRow,
    SharedExperimentalConditions,
    TableExtractionResult,
    run_extraction,
)
from peptide_extractor.pipeline import run_peptide_extraction

# ---------------------------------------------------------------------------
# 1. Deterministic Chemistry Sandbox Tests
# ---------------------------------------------------------------------------


def test_split_sequence_and_caps_handles_three_letter_caps_and_cyclics():
    seq, n_cap, c_cap, lin, mod = split_sequence_and_caps("Fmoc-Phe-Phe-NH2")
    assert seq == "FF"
    assert n_cap == "Fmoc"
    assert c_cap == "Amidation"
    assert lin is None
    assert mod is True

    seq2, n2, c2, lin2, mod2 = split_sequence_and_caps("Boc-Ser-Val-Gly-OCH2Ph")
    assert seq2 == "SVG"
    assert n2 == "Boc"
    assert c2 == "Benzylation"
    assert lin2 is None
    assert mod2 is True

    seq3, n3, c3, lin3, mod3 = split_sequence_and_caps("cyclo(K-L-K-L)")
    assert seq3 == "KLKL"
    assert n3 is None
    assert c3 is None
    assert lin3 == PeptideLinearity.CYCLIC
    assert mod3 is True


def test_mw_and_concentration_conversion():
    mw_ff = estimate_peptide_mw("FF")
    assert mw_ff is not None
    # Phe-Phe average MW ~ 312.37 Da
    assert 311.0 < mw_ff < 314.0

    assert convert_concentration_to_mg_ml(1.0, "wt%", "FF") == 10.0
    mg_ml = convert_concentration_to_mg_ml(10.0, "mM", "FF")
    assert mg_ml is not None
    assert abs(mg_ml - (10.0 * mw_ff / 1000.0)) < 0.01


def test_sanitize_resolves_aliases_validates_ranges_and_deduplicates():
    aliases = [
        PeptideAlias(
            label="1a",
            sequence="KLVFF",
            n_terminal="Acetylation",
            c_terminal="Amidation",
            linear_cyclic=PeptideLinearity.LINEAR,
            chirality="l",
        )
    ]
    raw_entries = [
        # Uses alias "1a" without caps
        PeptideLLMEntry(
            sequence="1a",
            type=PeptideAssemblyType.FIBER,
            solution="PBS",
            ph=7.4,
            temperature=25.0,
            evidence_span=EvidenceSpan(sequence="[sec-1/table-0]"),
        ),
        # Duplicate from prose with extra concentration & detection_method
        PeptideLLMEntry(
            sequence="Ac-KLVFF-NH2",
            type=PeptideAssemblyType.FIBER,
            solution="PBS",
            ph=7.4,
            temperature=25.0,
            peptide_concentration=2.0,
            detection_method=["TEM"],
            evidence_span=EvidenceSpan(
                sequence="[sec-1/p-2/s-1]",
                peptide_concentration="[sec-1/p-2/s-1]",
            ),
        ),
        # Invalid physical range entry
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            ph=18.5,
            temperature=500.0,
            peptide_concentration=-2.0,
        ),
    ]

    cleaned, report = sanitize_and_validate_entries(raw_entries, aliases=aliases)

    # First two entries merge into one via subsumption (same resolved KLVFF, caps, PBS, pH 7.4,
    # temp 25.0; second entry adds concentration=2.0 and detection_method=['TEM']).
    assert len(cleaned) == 2
    assert report.duplicates_merged == 1
    assert cleaned[0].sequence == "KLVFF"
    assert cleaned[0].n_terminal == "Acetylation"
    assert cleaned[0].c_terminal == "Amidation"
    assert cleaned[0].peptide_concentration == 2.0
    assert cleaned[0].detection_method == ["TEM"]
    assert cleaned[1].sequence == "FF"

    # Physical errors detected on entry 2
    assert report.has_errors is True
    error_fields = {i.field for i in report.issues if i.severity == "error"}
    assert {"ph", "temperature", "peptide_concentration"}.issubset(error_fields)


def test_sanitize_merges_exact_cross_pass_duplicates():
    e1 = PeptideLLMEntry(
        sequence="FF",
        type=PeptideAssemblyType.HYDROGEL,
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="DMSO/H2O",
        temperature=25.0,
        ph=7.0,
        evidence_span=EvidenceSpan(sequence="[sec-1/table-0]"),
    )
    e2 = PeptideLLMEntry(
        sequence="Fmoc-Phe-Phe-OH",
        type=PeptideAssemblyType.HYDROGEL,
        solution="DMSO/H2O",
        temperature=25.0,
        ph=7.0,
        detection_method=["TEM", "CD"],
        evidence_span=EvidenceSpan(sequence="[sec-1/p-1/s-1]", ph="[sec-1/p-1/s-1]"),
    )
    cleaned, report = sanitize_and_validate_entries([e1, e2])
    assert len(cleaned) == 1
    assert report.duplicates_merged == 1
    assert cleaned[0].detection_method == ["TEM", "CD"]
    assert cleaned[0].evidence_span is not None
    assert cleaned[0].evidence_span.ph == "[sec-1/p-1/s-1]"


# ---------------------------------------------------------------------------
# 2. Orchestrator Workflow Tests (Mocked LLMController)
# ---------------------------------------------------------------------------


def _make_mock_controller_router(responses_by_schema: dict):
    """Return a fake LLMController factory dispatching responses by structured_output class."""
    call_counts: dict[type, int] = {}

    def _factory(*args, **kwargs):
        schema_cls = kwargs.get("structured_output")
        ctrl = MagicMock()

        def _extract_peptides(payload, **call_kwargs):
            idx = call_counts.get(schema_cls, 0)
            call_counts[schema_cls] = idx + 1
            seq = responses_by_schema[schema_cls]
            return seq[min(idx, len(seq) - 1)]

        ctrl.extract_peptides.side_effect = _extract_peptides
        return ctrl

    return _factory, call_counts


def test_orchestrator_happy_path_approves_without_refiner():
    scout_res = EntityRegistryResult(
        peptides=[
            PeptideAlias(
                label="Fmoc-FF",
                sequence="FF",
                n_terminal="Fmoc",
                c_terminal="Free",
                linear_cyclic=PeptideLinearity.LINEAR,
            )
        ],
        shared_conditions=SharedExperimentalConditions(
            temperature=25.0,
            detection_method=["TEM"],
        ),
    )
    prose_res = PeptideExtractionResult(
        entries=[
            PeptideLLMEntry(
                sequence="Fmoc-FF",
                type=PeptideAssemblyType.HYDROGEL,
                temperature=25.0,
                solution="DMSO/H2O",
                evidence_span=EvidenceSpan(sequence="[sec-1/p-0/s-0]"),
            )
        ]
    )
    review_res = ReviewerFeedback(
        approved=True,
        trust_score=0.95,
        issues=[],
        missing_sequences=[],
    )

    factory, counts = _make_mock_controller_router(
        {
            EntityRegistryResult: [scout_res],
            PeptideExtractionResult: [prose_res],
            ReviewerFeedback: [review_res],
        }
    )

    with patch("peptide_extractor.agentic.agents.LLMController", side_effect=factory):
        cfg = AgenticExtractionConfig(
            provider="ollama",
            model_name="qwen3:8b",
            reviewer_provider="ollama",
            reviewer_model_name="deepseek-r1:8b",
            max_refinement_rounds=2,
        )
        orchestrator = ExtractionOrchestrator(cfg)
        trace = orchestrator.run_with_trace("[sec-1/p-0/s-0] Fmoc-FF forms a hydrogel at 25 C.")

    assert trace.refinement_rounds_executed == 0
    assert len(trace.review_history) == 1
    assert trace.final_entry_count == 1
    assert trace.result.entries[0].sequence == "FF"
    assert trace.result.entries[0].n_terminal == "Fmoc"
    # PeptideExtractionResult called only once (ProseExtractor), NOT Refiner
    assert counts[PeptideExtractionResult] == 1


def test_orchestrator_triggers_refiner_on_reviewer_rejection():
    scout_res = EntityRegistryResult(
        peptides=[
            PeptideAlias(label="P1", sequence="KLVFF", n_terminal="Acetylation", c_terminal="Amidation"),
            PeptideAlias(label="P2", sequence="VQIVYK", n_terminal="Acetylation", c_terminal="Amidation"),
        ],
        shared_conditions=SharedExperimentalConditions(temperature=37.0, ph=7.4),
    )
    initial_prose_res = PeptideExtractionResult(
        entries=[
            PeptideLLMEntry(
                sequence="P1",
                type=PeptideAssemblyType.FIBER,
                temperature=37.0,
                ph=7.4,
            )
        ]
    )
    refine_patch = RefinerPatchResult(
        update_fields=[FieldUpdate(entry_index=0, field="solution", value="PBS")],
        add_entries=[
            PeptideLLMEntry(
                sequence="VQIVYK",
                n_terminal="Acetylation",
                c_terminal="Amidation",
                type=PeptideAssemblyType.AMYLOID,
                solution="PBS",
                temperature=37.0,
                ph=7.4,
            )
        ],
    )
    review_round_0 = ReviewerFeedback(
        approved=False,
        trust_score=0.55,
        issues=[
            ReviewIssue(
                entry_index=None,
                field="missing_row",
                reason="Peptide P2 (VQIVYK) was omitted.",
                suggested_fix="Add VQIVYK forming amyloid fibrils at 37 C, pH 7.4.",
            )
        ],
        missing_sequences=["VQIVYK"],
        revision_instructions="Add missing entry for VQIVYK and set solution=PBS on entry 0.",
    )
    review_round_1 = ReviewerFeedback(
        approved=True,
        trust_score=0.96,
        issues=[],
        missing_sequences=[],
    )

    factory, counts = _make_mock_controller_router(
        {
            EntityRegistryResult: [scout_res],
            PeptideExtractionResult: [initial_prose_res],
            RefinerPatchResult: [refine_patch],
            ReviewerFeedback: [review_round_0, review_round_1],
        }
    )

    with patch("peptide_extractor.agentic.agents.LLMController", side_effect=factory):
        cfg = AgenticExtractionConfig(max_refinement_rounds=2, min_trust_score=0.8)
        trace = ExtractionOrchestrator(cfg).run_with_trace(
            "[sec-1/p-0/s-0] P1 (Ac-KLVFF-NH2) forms fibers and P2 (Ac-VQIVYK-NH2) forms amyloid in PBS at 37 C, pH 7.4."
        )

    assert trace.refinement_rounds_executed == 1
    assert len(trace.review_history) == 2
    assert trace.final_entry_count == 2
    assert {e.sequence for e in trace.result.entries} == {"KLVFF", "VQIVYK"}
    assert all(e.solution == "PBS" for e in trace.result.entries)
    assert counts[PeptideExtractionResult] == 1
    assert counts[RefinerPatchResult] == 1


def test_patch_refiner_preserves_large_screening_tables_over_80_rows():
    """Ensure patch-based refinement never drops untouched rows on 120+ row tables."""
    entries = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.ORGANOGEL,
            solution=f"solvent_{i}",
            temperature=25.0,
        )
        for i in range(120)
    ]
    patch_res = RefinerPatchResult(
        update_fields=[FieldUpdate(entry_index=0, field="c_terminal", value="Amidation")],
        add_entries=[
            PeptideLLMEntry(
                sequence="KLVFF",
                type=PeptideAssemblyType.HYDROGEL,
                solution="PBS",
            )
        ],
        delete_indices=[119],
    )
    patched = apply_refiner_patch(entries, patch_res)
    assert len(patched) == 120  # 120 - 1 deleted + 1 added
    assert patched[0].c_terminal == "Amidation"
    assert patched[-1].sequence == "KLVFF"


def test_sandbox_unifies_solvent_sets_neat_ratio_defaults_structural_and_scans_methods():
    raw = [
        PeptideLLMEntry(
            sequence="SVG",
            type=PeptideAssemblyType.ORGANOGEL,
            solvent="toluene",  # solution intentionally left None
            detection_method=["TEM"],
        )
    ]
    paper_text = (
        "Gelation was assessed by the inverted vial test (vial inversion). "
        "Morphology was characterized by TEM, FE-SEM, FT-IR spectroscopy, and rheology."
    )
    cleaned, _ = sanitize_and_validate_entries(raw, source_text=paper_text)
    assert len(cleaned) == 1
    e = cleaned[0]
    assert e.solution == "toluene"
    assert e.volume_ratio == [1]
    assert e.linear_cyclic == PeptideLinearity.LINEAR
    assert e.peptide_conjugate_mixture == PeptideConjugateMixture.PEPTIDE
    assert set(e.detection_method or []) >= {"TEM", "SEM", "FTIR", "Rheology", "Vial Inversion"}
    assert "Vial Inversion" in extract_paper_detection_methods(paper_text)


def test_orchestrator_handles_multimodal_table_blocks():
    scout_res = EntityRegistryResult(
        peptides=[
            PeptideAlias(
                label="1a",
                sequence="SVG",
                n_terminal="Boc",
                c_terminal="Benzylation",
                linear_cyclic=PeptideLinearity.LINEAR,
            )
        ],
        shared_conditions=SharedExperimentalConditions(
            temperature=25.0,
            incubation_period=1440,
            detection_method=["vial inversion", "TEM"],
            evidence_span=EvidenceSpan(temperature="[sec-1/p-0/s-0]"),
        ),
    )
    prose_res = PeptideExtractionResult(entries=[])
    table_res = TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence="1a",
                conditions=[
                    CompactTableCondition(solution="toluene", type=PeptideAssemblyType.ORGANOGEL),
                    CompactTableCondition(solution="water", type=PeptideAssemblyType.NONE),
                ],
            )
        ]
    )
    review_res = ReviewerFeedback(approved=True, trust_score=0.92)

    factory, counts = _make_mock_controller_router(
        {
            EntityRegistryResult: [scout_res],
            PeptideExtractionResult: [prose_res],
            TableExtractionResult: [table_res],
            ReviewerFeedback: [review_res],
        }
    )

    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-1/p-0/s-0] Gelation was tested at 25 C for 24 h.\n"
                "[sec-1/table-0] Table 1. Gelation screen\n"
                ">>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]

    with patch("peptide_extractor.agentic.agents.LLMController", side_effect=factory):
        res = run_extraction(blocks, agentic=True)

    assert len(res.entries) == 2
    assert all(e.sequence == "SVG" for e in res.entries)
    assert all(e.n_terminal == "Boc" and e.c_terminal == "Benzylation" for e in res.entries)
    assert all(e.temperature == 25.0 and e.incubation_period == 1440 for e in res.entries)
    assert {e.type for e in res.entries} == {
        PeptideAssemblyType.ORGANOGEL,
        PeptideAssemblyType.NONE,
    }
    assert counts[TableExtractionResult] == 1


# ---------------------------------------------------------------------------
# 3. Pipeline Wrapper Integration Test
# ---------------------------------------------------------------------------


def test_run_peptide_extraction_wrapper_with_agentic_mode():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    sample_xml = """<article><body>
    <sec><title>Results</title>
    <p>Fmoc-FF formed a transparent hydrogel in DMSO/H2O at 25 C and pH 7.0.</p>
    </sec></body></article>"""

    scout_res = EntityRegistryResult(
        peptides=[PeptideAlias(label="Fmoc-FF", sequence="FF", n_terminal="Fmoc", c_terminal="Free")],
        shared_conditions=SharedExperimentalConditions(temperature=25.0, ph=7.0),
    )
    prose_res = PeptideExtractionResult(
        entries=[
            PeptideLLMEntry(
                sequence="Fmoc-FF",
                type=PeptideAssemblyType.HYDROGEL,
                temperature=25.0,
                ph=7.0,
                solution="DMSO/H2O",
                peptide_conjugate_mixture=PeptideConjugateMixture.PEPTIDE,
                linear_cyclic=PeptideLinearity.LINEAR,
                evidence_span=EvidenceSpan(sequence="[sec-0/p-0/s-0]"),
            )
        ]
    )
    review_res = ReviewerFeedback(approved=True, trust_score=0.94)

    factory, _ = _make_mock_controller_router(
        {
            EntityRegistryResult: [scout_res],
            PeptideExtractionResult: [prose_res],
            ReviewerFeedback: [review_res],
        }
    )

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Fmoc-FF Hydrogel",
            abstract="Short peptide hydrogel.",
            pmid="99999999",
            doi="10.1000/test.agentic",
            is_open_access=True,
        )
        session.add(paper)
        session.commit()
        session.refresh(paper)

        content = PaperContent(
            paper_id=paper.id,
            format="xml",
            source="pmc",
            blob_url="https://example.invalid/paper_1.xml",
        )
        session.add(content)
        session.commit()

        with (
            patch("peptide_extractor.agentic.agents.LLMController", side_effect=factory),
            patch.object(PaperContent, "get_content", return_value=sample_xml),
        ):
            failed_ids, run_id = run_peptide_extraction(
                session=session,
                save=True,
                provider="ollama",
                model_name="qwen3:8b",
                agentic=True,
                reviewer_provider="ollama",
                reviewer_model_name="deepseek-r1:8b",
                delay_seconds=0.0,
                log_to_file=False,
            )

        assert failed_ids == []
        saved = session.exec(
            select(PeptideEntry).where(PeptideEntry.run_identifier == run_id)
        ).all()
        assert len(saved) == 1
        assert saved[0].sequence == "FF"
        assert saved[0].n_terminal == "Fmoc"
        assert saved[0].c_terminal == "Free"
        assert saved[0].type == "hydrogel"


def test_sandbox_converts_molar_concentration_canonicalizes_solvents_terminals_and_rt():
    raw = [
        PeptideLLMEntry(
            sequence="FF",
            n_terminal="Ac",
            c_terminal="NH2",
            type=PeptideAssemblyType.HYDROGEL,
            solution="HFIP/water",
            peptide_concentration=10.0,
            peptide_concentration_unit="mM",
        ),
        PeptideLLMEntry(
            sequence="SVG",
            n_terminal="boc",
            c_terminal="cooh",
            type=PeptideAssemblyType.ORGANOGEL,
            solution="CH2Cl2",
            temperature=37.0,
            peptide_concentration=0.5,
            peptide_concentration_unit="wt%",
        ),
    ]
    cleaned, report = sanitize_and_validate_entries(raw, default_room_temperature=True)
    assert len(cleaned) == 2

    e0, e1 = cleaned[0], cleaned[1]
    assert e0.n_terminal == "Acetylation"
    assert e0.c_terminal == "Amidation"
    assert e0.solution == "HFP/H2O"
    assert e0.temperature == 25.0  # default RT applied
    assert e0.peptide_concentration_unit == "mg/ml"
    mw_ac_ff_nh2 = estimate_peptide_mw("FF", n_terminal="Acetylation", c_terminal="Amidation")
    assert mw_ac_ff_nh2 is not None
    assert abs(e0.peptide_concentration - (10.0 * mw_ac_ff_nh2 / 1000.0)) < 0.01

    assert e1.n_terminal == "Boc"
    assert e1.c_terminal == "Free"
    assert e1.solution == "Dichloromethane"
    assert e1.temperature == 37.0  # explicit temp preserved
    assert e1.peptide_concentration == 5.0  # 0.5 wt% -> 5.0 mg/ml
    assert report.auto_fixes_applied >= 4

    assert canonicalize_solution("EtOAc") == "Ethyl acetate"
    assert canonicalize_solution("Cl-C6H5") == "Chlorobenzene"
    assert normalize_terminal_cap("H2N", is_n_term=True) == "Free"
    assert normalize_terminal_cap("OMe", is_n_term=False) == "Methyl ester"


# ---------------------------------------------------------------------------
# 5. PDF Figure Cropping & FigureExtractorAgent Tests
# ---------------------------------------------------------------------------


def test_split_blocks_for_visual_extraction_separates_tables_and_figures():
    from peptide_extractor.extraction import _split_blocks_for_visual_extraction

    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-1] Results\n"
                "[sec-1/table-0] Table 1. Gelation screening.\n"
                "\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<\n"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TABLE0"}},
        {
            "type": "text",
            "text": (
                "[sec-1/fig-0] Figure 1. Phase diagram of Boc-FF in ethanol/water.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-1/fig-0] <<<\n"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,FIG0"}},
        {
            "type": "text",
            "text": "=== APPENDIX FIGURE IMAGE: [sec-2/fig-1] ===\nCaption: Scheme 1. Structures.\n",
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,FIG1"}},
    ]

    prose, table_items, figure_items = _split_blocks_for_visual_extraction(blocks)
    assert "Results" in prose
    assert len(table_items) == 1
    assert table_items[0][0] == "sec-1/table-0"
    assert "Table 1" in table_items[0][1]

    assert len(figure_items) == 2
    assert figure_items[0][0] == "sec-1/fig-0"
    assert "Phase diagram" in figure_items[0][1]
    assert figure_items[1][0] == "sec-2/fig-1"
    assert "Scheme 1" in figure_items[1][1]


def test_crop_figures_from_pdf_expands_caption_only_grobid_box():
    import fitz

    from peptide_extractor.parsers import ImageNode, RootNode
    from peptide_extractor.table_renderer import crop_figures_from_pdf

    # Build a synthetic 1-page PDF with a vector plot box above a thin caption
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    # Vector plot graphic from y=100..260
    page.draw_rect(fitz.Rect(80, 100, 520, 260), color=(0, 0, 1), fill=(0.9, 0.9, 1))
    # Thin caption below at y=280..300 (height=20 < 90)
    page.insert_text((80, 295), "Figure 1. Phase diagram of Boc-FF.", fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()

    root = RootNode("", "", None)
    fig = ImageNode(
        id="fig-0",
        content="Figure 1. Phase diagram of Boc-FF.",
        parent_id="",
        caption="Figure 1. Phase diagram of Boc-FF.",
        coords="1,80,280,440,20",  # caption-only GROBID box!
    )
    root.children.append(fig)

    count = crop_figures_from_pdf(root, pdf_bytes, dpi=72)
    assert count == 1
    assert fig.image_bytes is not None

    from io import BytesIO
    from PIL import Image

    cropped = Image.open(BytesIO(fig.image_bytes))
    # Expanded box must cover the vector graphic above (y=100..300 -> height >= 190 px at 72 dpi)
    assert cropped.height >= 190


def test_orchestrator_runs_figure_extractor_and_attaches_schemes_to_scout():
    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-0/fig-0] Scheme 1. Chemical structures of peptide amphiphiles 1-2.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-0/fig-0] <<<\n"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,SCHEME"}},
        {
            "type": "text",
            "text": (
                "[sec-1/table-0] Table 1. Summary.\n"
                "\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<\n"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TABLE"}},
        {
            "type": "text",
            "text": (
                "[sec-1/fig-1] Figure 1. Phase diagram of Boc-FF in ethanol/water.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-1/fig-1] <<<\n"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,PHASE"}},
    ]

    registry = EntityRegistryResult(
        peptides=[
            PeptideAlias(
                label="Boc-FF",
                sequence="FF",
                n_terminal="Boc",
                c_terminal="Free",
            )
        ],
        shared_conditions=SharedExperimentalConditions(temperature=25.0),
    )

    scout_mock = MagicMock()
    scout_mock.run.return_value = registry

    prose_mock = MagicMock()
    prose_mock.run.return_value = PeptideExtractionResult(entries=[])

    table_mock = MagicMock()
    table_mock.run.return_value = TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence="FF",
                n_terminal="Boc",
                c_terminal="Free",
                conditions=[
                    CompactTableCondition(
                        type=PeptideAssemblyType.TUBE,
                        solution="Ethanol/H2O",
                        volume_ratio=[10, 90],
                        peptide_concentration=2.0,
                    )
                ],
            )
        ]
    )

    figure_mock = MagicMock()
    # Scheme 1 is skipped before FigureExtractorAgent; only the phase-diagram figure runs
    figure_mock.run.side_effect = [
        TableExtractionResult(
            rows=[
                CompactTableRow(
                    sequence="FF",
                    n_terminal="Boc",
                    c_terminal="Free",
                    conditions=[
                        CompactTableCondition(
                            type=PeptideAssemblyType.NANOSPHERE,
                            solution="Ethanol/H2O",
                            volume_ratio=[50, 50],
                            peptide_concentration=4.0,
                        ),
                        CompactTableCondition(
                            type=PeptideAssemblyType.NONE,
                            solution="Ethanol/H2O",
                            volume_ratio=[80, 20],
                            peptide_concentration=0.5,
                        ),
                    ],
                )
            ]
        ),
    ]

    cfg = AgenticExtractionConfig(enable_reviewer=False)
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=table_mock),
        patch("peptide_extractor.agentic.orchestrator.FigureExtractorAgent", return_value=figure_mock),
    ):
        trace = ExtractionOrchestrator(cfg).run_with_trace(blocks, filename="paper_44.pdf")

    # Scheme 1 was attached to EntityScoutAgent
    scout_kwargs = scout_mock.run.call_args.kwargs
    assert scout_kwargs["scheme_images"] is not None
    assert len(scout_kwargs["scheme_images"]) == 1
    assert scout_kwargs["scheme_images"][0][0] == "sec-0/fig-0"

    # TableExtractorAgent ran ONLY on the table, FigureExtractorAgent skipped Scheme 1
    assert table_mock.run.call_count == 1
    assert figure_mock.run.call_count == 1
    assert figure_mock.run.call_args.kwargs["figure_id"] == "sec-1/fig-1"
    assert trace.figures_processed == 1

    # Final entries include 1 table row + 2 figure phase-diagram rows
    assert trace.final_entry_count == 3
    fig_entries = [
        e for e in trace.result.entries if e.evidence_span and e.evidence_span.sequence == "[sec-1/fig-1]"
    ]
    assert len(fig_entries) == 2
    assert {e.type for e in fig_entries} == {
        PeptideAssemblyType.NANOSPHERE,
        PeptideAssemblyType.NONE,
    }


def test_merge_table_does_not_bleed_shared_solvent_when_cell_overrides_solution():
    from peptide_extractor.extraction import merge_table_result_with_shared

    shared = SharedExperimentalConditions(solvent="toluene", temperature=25.0)
    table_res = TableExtractionResult(
        table_defaults=SharedExperimentalConditions(peptide_concentration=100.0),
        rows=[
            CompactTableRow(
                sequence="AAA",
                conditions=[
                    CompactTableCondition(
                        type=PeptideAssemblyType.NONE,
                        solution="Chloroform",
                    )
                ],
            )
        ],
    )
    merged = merge_table_result_with_shared(table_res, shared, "table-0")
    assert len(merged) == 1
    assert merged[0].solution == "Chloroform"
    assert merged[0].solvent is None
    assert merged[0].peptide_concentration == 100.0


def test_dehydrophenylalanine_and_t_butyloxycarbonyl_normalization():
    seq, n_cap, c_cap, _, _ = split_sequence_and_caps("H-Glu-ΔPhe-OH")
    assert seq == "EF"
    assert n_cap == "Free"
    assert c_cap == "Free"
    assert normalize_terminal_cap("t-butyloxycarbonyl", is_n_term=True) == "Boc"


def test_crop_figures_from_pdf_caption_fallback_when_coords_missing():
    import fitz
    from io import BytesIO
    from PIL import Image

    from peptide_extractor.parsers import ImageNode, RootNode
    from peptide_extractor.table_renderer import crop_figures_from_pdf

    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(fitz.Rect(60, 80, 540, 420), color=(0, 0, 1), fill=(0.9, 0.9, 1))
    page.insert_text((60, 450), "Figure 1 | Phase diagram of Boc-FF in ethanol/water.", fontsize=10)
    pdf_bytes = doc.tobytes()
    doc.close()

    root = RootNode("", "", None)
    fig = ImageNode(
        id="fig-0",
        content="Figure 1 | Phase diagram of Boc-FF in ethanol/water.",
        parent_id="",
        caption="Figure 1 | Phase diagram of Boc-FF in ethanol/water.",
        coords=None,  # GROBID omitted coords completely
    )
    root.children.append(fig)

    count = crop_figures_from_pdf(root, pdf_bytes, dpi=72)
    assert count == 1
    assert fig.image_bytes is not None
    cropped = Image.open(BytesIO(fig.image_bytes))
    assert cropped.height >= 350


def test_peptideminer_protocol_opt_in_prompt_and_ph_estimation():
    from peptide_extractor.agentic.agents import (
        PEPTIDEMINER_PROTOCOL_PROMPT_ADDENDUM,
        PROSE_EXTRACTOR_SYSTEM_PROMPT,
        _with_peptideminer_addendum,
    )
    from peptide_extractor.agentic.chemistry_sandbox import (
        estimate_ph_from_solution,
        sanitize_and_validate_entries,
    )

    # 1. Default config leaves prompts untouched
    default_cfg = AgenticExtractionConfig()
    assert default_cfg.peptideminer_protocol is False
    assert (
        _with_peptideminer_addendum(PROSE_EXTRACTOR_SYSTEM_PROMPT, default_cfg)
        == PROSE_EXTRACTOR_SYSTEM_PROMPT
    )

    # 2. Opt-in config appends PeptideMiner protocol addendum
    pm_cfg = AgenticExtractionConfig(peptideminer_protocol=True)
    pm_prompt = _with_peptideminer_addendum(PROSE_EXTRACTOR_SYSTEM_PROMPT, pm_cfg)
    assert pm_prompt.endswith(PEPTIDEMINER_PROTOCOL_PROMPT_ADDENDUM)
    assert "UNIFORM RANGE SAMPLING" in pm_prompt
    assert "1.1x, 1.2x" in pm_prompt

    # 3. Solvent-based pH estimation (Principle 4)
    assert estimate_ph_from_solution("DMSO/PBS") == 7.4
    assert estimate_ph_from_solution("Methanol/H2O") == 8.3
    assert estimate_ph_from_solution("H2O") == 7.0
    assert estimate_ph_from_solution("acetic acid") == 4.0
    assert estimate_ph_from_solution("NaOH/H2O") == 11.0
    assert estimate_ph_from_solution(None) is None

    # 4. Sandbox respects opt-in estimate_solvent_ph without affecting default behavior
    raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            solution="Methanol/H2O",
            ph=None,
            temperature=None,
        )
    ]
    cleaned_default, _ = sanitize_and_validate_entries(
        raw, default_room_temperature=False, estimate_solvent_ph=False
    )
    assert cleaned_default[0].ph is None
    assert cleaned_default[0].temperature is None

    cleaned_pm, _ = sanitize_and_validate_entries(
        raw, default_room_temperature=True, estimate_solvent_ph=True
    )
    assert cleaned_pm[0].ph == 8.3
    assert cleaned_pm[0].temperature == 25.0

    # 5. All assumptions are enabled by default in both config and sandbox
    default_cfg = AgenticExtractionConfig()
    assert default_cfg.default_room_temperature is True
    assert default_cfg.estimate_solvent_ph is True
    assert default_cfg.strict_terminal_and_conjugate_hygiene is True

    water_raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            solution="water",
            solvent=None,
            ph=None,
            temperature=None,
            n_terminal=None,
            c_terminal=None,
        )
    ]
    cleaned_auto, _ = sanitize_and_validate_entries(water_raw)
    assert cleaned_auto[0].ph == 7.0
    assert cleaned_auto[0].temperature == 25.0
    assert cleaned_auto[0].n_terminal == "Free"
    assert cleaned_auto[0].c_terminal == "Free"
    assert cleaned_auto[0].volume_ratio == [1]


def test_hybrid_protocol_prompt_and_deterministic_hygiene():
    from peptide_extractor.agentic.agents import (
        HYBRID_PROTOCOL_PROMPT_ADDENDUM,
        PROSE_EXTRACTOR_SYSTEM_PROMPT,
        _with_peptideminer_addendum,
    )
    from peptide_extractor.agentic.chemistry_sandbox import sanitize_and_validate_entries

    cfg = AgenticExtractionConfig(hybrid_protocol=True)
    prompt = _with_peptideminer_addendum(PROSE_EXTRACTOR_SYSTEM_PROMPT, cfg)
    assert prompt.endswith(HYBRID_PROTOCOL_PROMPT_ADDENDUM)
    assert "Do NOT synthetically sample ranges" in prompt
    assert "leave `ph: null`" in prompt

    raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            n_terminal=None,
            c_terminal=None,
            peptide_conjugate_mixture=PeptideConjugateMixture.CONJUGATE,
            conjugate_partner="Fmoc",
            solution="H2O",
            ph=None,
            temperature=None,
        )
    ]
    cleaned, _ = sanitize_and_validate_entries(
        raw,
        default_room_temperature=True,
        estimate_solvent_ph=False,
        strict_terminal_and_conjugate_hygiene=True,
    )
    assert cleaned[0].n_terminal == "Free"
    assert cleaned[0].c_terminal == "Free"
    assert cleaned[0].conjugate_partner is None
    assert cleaned[0].peptide_conjugate_mixture == PeptideConjugateMixture.PEPTIDE
    assert cleaned[0].ph is None
    assert cleaned[0].temperature == 25.0


# ---------------------------------------------------------------------------
# 6. Multimodal Stage 4, Sequential Stage 2, & Sandbox Enhancements Tests
# ---------------------------------------------------------------------------


def test_reviewer_and_refiner_receive_multimodal_visual_items():
    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-1/p-0/s-0] Hydrogelation tested.\n"
                "[sec-1/table-0] Table 1. Screening matrix.\n"
                "\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TBL"}},
        {
            "type": "text",
            "text": (
                "[sec-1/fig-0] Figure 1. Phase diagram.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-1/fig-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,FIG"}},
    ]

    scout_res = EntityRegistryResult(
        peptides=[PeptideAlias(label="FF", sequence="FF", n_terminal="Fmoc", c_terminal="Free")]
    )
    table_res = TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence="FF",
                conditions=[CompactTableCondition(type=PeptideAssemblyType.HYDROGEL, solution="H2O")],
            )
        ]
    )
    fig_res = TableExtractionResult(rows=[])
    prose_res = PeptideExtractionResult(entries=[])

    review_round_0 = ReviewerFeedback(
        approved=False,
        trust_score=0.6,
        issues=[
            ReviewIssue(
                entry_index=0,
                field="solution",
                reason="Table shows DMSO/H2O",
                suggested_fix="Set solution to DMSO/H2O",
            )
        ],
        revision_instructions="Fix solution on entry 0.",
    )
    review_round_1 = ReviewerFeedback(approved=True, trust_score=0.95)
    patch_res = RefinerPatchResult(
        update_fields=[FieldUpdate(entry_index=0, field="solution", value="DMSO/H2O")]
    )

    captured_payloads: dict[type, list] = {}

    def _factory(*args, **kwargs):
        schema_cls = kwargs.get("structured_output")
        ctrl = MagicMock()

        def _extract(payload, **call_kwargs):
            captured_payloads.setdefault(schema_cls, []).append(payload)
            if schema_cls is EntityRegistryResult:
                return scout_res
            if schema_cls is TableExtractionResult:
                # First call is table, second call is figure
                return table_res if len(captured_payloads[TableExtractionResult]) == 1 else fig_res
            if schema_cls is PeptideExtractionResult:
                return prose_res
            if schema_cls is ReviewerFeedback:
                idx = len(captured_payloads[ReviewerFeedback]) - 1
                return review_round_0 if idx == 0 else review_round_1
            if schema_cls is RefinerPatchResult:
                return patch_res
            raise AssertionError(f"Unexpected schema {schema_cls}")

        ctrl.extract_peptides.side_effect = _extract
        return ctrl

    with patch("peptide_extractor.agentic.agents.LLMController", side_effect=_factory):
        cfg = AgenticExtractionConfig(
            attach_visuals_to_reviewer=True,
            attach_visuals_to_refiner=True,
            max_refinement_rounds=1,
        )
        trace = ExtractionOrchestrator(cfg).run_with_trace(blocks, filename="vis.pdf")

    assert trace.refinement_rounds_executed == 1
    assert trace.result.entries[0].solution == "DMSO/H2O"

    # Reviewer received multimodal list with both Table and Figure images
    reviewer_payload = captured_payloads[ReviewerFeedback][0]
    assert isinstance(reviewer_payload, list)
    rev_img_urls = [b["image_url"]["url"] for b in reviewer_payload if b.get("type") == "image_url"]
    assert rev_img_urls == ["data:image/png;base64,TBL", "data:image/png;base64,FIG"]
    assert "Table Image [sec-1/table-0]" in reviewer_payload[1]["text"]
    assert "Figure Image [sec-1/fig-0]" in reviewer_payload[3]["text"]

    # Refiner also received multimodal list with both images
    refiner_payload = captured_payloads[RefinerPatchResult][0]
    assert isinstance(refiner_payload, list)
    ref_img_urls = [b["image_url"]["url"] for b in refiner_payload if b.get("type") == "image_url"]
    assert ref_img_urls == ["data:image/png;base64,TBL", "data:image/png;base64,FIG"]


def test_stage2_runs_tables_and_figures_before_prose_and_passes_summary():
    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-1/p-0/s-0] Additional assay at 5 mg/ml.\n"
                "[sec-1/table-0] Table 1.\n"
                "\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TBL"}},
        {
            "type": "text",
            "text": (
                "[sec-1/fig-0] Figure 1. Phase diagram.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-1/fig-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,FIG"}},
    ]

    call_order: list[str] = []
    captured_prose_kwargs: dict = {}

    scout_mock = MagicMock()
    scout_mock.run.return_value = EntityRegistryResult(
        peptides=[PeptideAlias(label="FF", sequence="FF", n_terminal="Fmoc", c_terminal="Free")]
    )

    def _table_run(**kwargs):
        call_order.append("table")
        return TableExtractionResult(
            rows=[
                CompactTableRow(
                    sequence="FF",
                    conditions=[
                        CompactTableCondition(
                            type=PeptideAssemblyType.ORGANOGEL,
                            solution="toluene",
                            peptide_concentration=10.0,
                        )
                    ],
                )
            ]
        )

    def _fig_run(**kwargs):
        call_order.append("figure")
        return TableExtractionResult(
            rows=[
                CompactTableRow(
                    sequence="FF",
                    conditions=[
                        CompactTableCondition(
                            type=PeptideAssemblyType.NANOSPHERE,
                            solution="Ethanol/H2O",
                            volume_ratio=[50, 50],
                        )
                    ],
                )
            ]
        )

    def _prose_run(*args, **kwargs):
        call_order.append("prose")
        captured_prose_kwargs.update(kwargs)
        return PeptideExtractionResult(entries=[])

    table_mock = MagicMock()
    table_mock.run.side_effect = _table_run
    figure_mock = MagicMock()
    figure_mock.run.side_effect = _fig_run
    prose_mock = MagicMock()
    prose_mock.run.side_effect = _prose_run

    cfg = AgenticExtractionConfig(enable_reviewer=False)
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=table_mock),
        patch("peptide_extractor.agentic.orchestrator.FigureExtractorAgent", return_value=figure_mock),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
    ):
        ExtractionOrchestrator(cfg).run_with_trace(blocks)

    assert call_order == ["table", "figure", "prose"]
    assert captured_prose_kwargs["tables_extracted_separately"] is True
    assert "visual_entries_summary" not in captured_prose_kwargs


def test_sandbox_deduplicates_redundant_solvent_equal_to_solution():
    e_fig = PeptideLLMEntry(
        sequence="F",
        type=PeptideAssemblyType.HYDROGEL,
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="H2O",
        solvent="H2O",
        volume_ratio=[1],
        temperature=25.0,
        peptide_concentration=5.0,
        detection_method=["TEM"],
        evidence_span=EvidenceSpan(sequence="[fig-0]"),
    )
    e_prose = PeptideLLMEntry(
        sequence="F",
        type=PeptideAssemblyType.HYDROGEL,
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="H2O",
        solvent=None,
        volume_ratio=[1],
        temperature=25.0,
        peptide_concentration=5.0,
        detection_method=["Rheology"],
        preparation_protocol="Dissolved in DMSO and diluted in water.",
        evidence_span=EvidenceSpan(sequence="[sec-1/p-0/s-1]", solution="[sec-1/p-0/s-2]"),
    )
    cleaned, report = sanitize_and_validate_entries(
        [e_fig, e_prose], estimate_solvent_ph=False
    )
    assert len(cleaned) == 1
    assert report.duplicates_merged == 1
    assert cleaned[0].preparation_protocol == "Dissolved in DMSO and diluted in water."
    assert set(cleaned[0].detection_method or []) == {"TEM", "Rheology"}


def test_sandbox_subsumes_underspecified_figure_entry_into_prose_entries():
    # Single richer prose entry subsumes barebones figure entry and preserves figure metadata
    fig_entry = PeptideLLMEntry(
        sequence="FG",
        type=PeptideAssemblyType.HYDROGEL,
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="H2O",
        volume_ratio=[1],
        temperature=25.0,
        ph=None,
        peptide_concentration=5.0,
        incubation_period=1440,
        detection_method=["Vial Inversion"],
        evidence_span=EvidenceSpan(sequence="[fig-0]", incubation_period="[fig-0]"),
    )
    prose_entry = PeptideLLMEntry(
        sequence="FG",
        type=PeptideAssemblyType.HYDROGEL,
        n_terminal="Fmoc",
        c_terminal="Free",
        solution="H2O",
        volume_ratio=[1],
        temperature=25.0,
        ph=6.5,
        peptide_concentration=5.0,
        detection_method=["TEM"],
        evidence_span=EvidenceSpan(sequence="[sec-2/p-1/s-2]", ph="[sec-2/p-1/s-2]"),
    )
    cleaned, report = sanitize_and_validate_entries(
        [fig_entry, prose_entry], estimate_solvent_ph=False
    )
    assert len(cleaned) == 1
    assert report.duplicates_merged == 1
    assert cleaned[0].ph == 6.5
    assert cleaned[0].incubation_period == 1440
    assert set(cleaned[0].detection_method or []) == {"TEM", "Vial Inversion"}

    # Multiple richer prose entries (pH 4.0 and 6.5) drop underspecified pH=None figure entry
    # without merging distinct pH entries or distinct assembly types
    prose_ph4 = prose_entry.model_copy(update={"ph": 4.0})
    prose_none = prose_entry.model_copy(update={"ph": 8.0, "type": PeptideAssemblyType.NONE})
    cleaned2, report2 = sanitize_and_validate_entries(
        [fig_entry, prose_ph4, prose_entry, prose_none], estimate_solvent_ph=False
    )
    assert len(cleaned2) == 3
    assert report2.duplicates_merged == 1
    assert sorted((e.ph, e.type.value) for e in cleaned2) == [
        (4.0, "hydrogel"),
        (6.5, "hydrogel"),
        (8.0, "none"),
    ]


def test_prose_extractor_does_not_inject_do_not_duplicate_suppression():
    from peptide_extractor.agentic.agents import ProseExtractorAgent

    captured_inputs: list[str] = []
    mock_controller = MagicMock()

    def _fake_extract(prompt_text, **kwargs):
        captured_inputs.append(prompt_text)
        return PeptideExtractionResult(entries=[])

    mock_controller.extract_peptides.side_effect = _fake_extract
    cfg = AgenticExtractionConfig()
    with patch("peptide_extractor.agentic.agents.LLMController", return_value=mock_controller):
        agent = ProseExtractorAgent(cfg)
        agent.run(
            "[sec-1/p-0/s-0] Fmoc-FG forms a hydrogel up to pH 6.5.",
            tables_extracted_separately=True,
            visual_entries_summary="Sequence Counts (1 total): FG: 1",
        )

    assert len(captured_inputs) == 1
    assert "Already Extracted Table/Figure Entries" not in captured_inputs[0]
    assert "downstream deduplication" in captured_inputs[0].lower()


def test_sandbox_canonicalizes_ultra_pure_water_and_dmso_cosolvent():
    raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            n_terminal="Fmoc",
            c_terminal="Free",
            solution="ultra pure water",
            solvent="DMSO",
            peptide_concentration=5.0,
        ),
        PeptideLLMEntry(
            sequence="FG",
            type=PeptideAssemblyType.HYDROGEL,
            n_terminal="Fmoc",
            c_terminal="Free",
            solution="DMSO/ultrapure water",
            peptide_concentration=5.0,
        ),
    ]
    cleaned, _ = sanitize_and_validate_entries(raw, estimate_solvent_ph=False)
    assert cleaned[0].solution == "DMSO/H2O"
    assert cleaned[1].solution == "DMSO/H2O"


def test_sandbox_flags_missing_registered_alias_as_error():
    aliases = [
        PeptideAlias(label="1a", sequence="FF", n_terminal="Fmoc", c_terminal="Free"),
        PeptideAlias(label="1b", sequence="Ac-KLVFF-NH2"),
    ]
    entries = [
        PeptideLLMEntry(
            sequence="FF",
            n_terminal="Fmoc",
            c_terminal="Free",
            type=PeptideAssemblyType.HYDROGEL,
            solution="H2O",
        )
    ]
    _, report = sanitize_and_validate_entries(entries, aliases=aliases)
    assert report.has_errors is True
    missing_issues = [
        i for i in report.issues if i.severity == "error" and i.field == "sequence" and not i.auto_fixed
    ]
    assert len(missing_issues) == 1
    assert "1b" in missing_issues[0].message
    assert "KLVFF" in missing_issues[0].message


def test_sandbox_merges_cosolvent_and_dispersion_medium_without_bogus_ratio():
    raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.HYDROGEL,
            solution="water",
            solvent="DMSO",
            volume_ratio=[1],
        ),
        PeptideLLMEntry(
            sequence="KLVFF",
            type=PeptideAssemblyType.FIBER,
            solution="DMSO",
            solvent="water",
        ),
        PeptideLLMEntry(
            sequence="VQIVYK",
            type=PeptideAssemblyType.HYDROGEL,
            solution="H2O",
            solvent="H2O + NaCl",
        ),
    ]
    cleaned, _ = sanitize_and_validate_entries(raw)
    assert cleaned[0].solution == "DMSO/H2O"
    assert cleaned[0].volume_ratio is None
    assert cleaned[1].solution == "DMSO/H2O"
    assert cleaned[1].volume_ratio is None
    # Aqueous salt additive is NOT falsely merged as a binary solvent
    assert cleaned[2].solution == "H2O"
    assert cleaned[2].solvent == "H2O + NaCl"
    assert cleaned[2].volume_ratio == [1]


def test_normalize_mixture_brings_mixtures_into_curated_form():
    from peptide_extractor.agentic.chemistry_sandbox import normalize_mixture

    # Hyphen/“and” mixtures, water last, ratio to percent and reordered with the components
    assert normalize_mixture("water-ethanol", [1, 9]) == ("Ethanol/H2O", [90, 10], True)
    assert normalize_mixture("water and ethanol mixture", [1, 9])[:2] == ("Ethanol/H2O", [90, 10])
    assert normalize_mixture("acetonitrile-H2O", [1, 1])[:2] == ("Acetonitrile/H2O", [50, 50])
    # Neat solvent written as 100 %
    assert normalize_mixture("Methanol", [100])[:2] == ("Methanol", [1])
    # Single organic solvent with a binary ratio -> aqueous co-solvent
    assert normalize_mixture("Methanol", [50, 50])[:2] == ("Methanol/H2O", [50, 50])
    # Already curated / not a mixture: untouched
    assert normalize_mixture("DMSO/H2O", [5, 95]) == ("DMSO/H2O", [5, 95], False)
    assert normalize_mixture("H2O", [1]) == ("H2O", [1], False)
    assert normalize_mixture("tert-butanol", [1])[2] is False
    assert normalize_mixture("H2O + NaCl", [1])[2] is False
    # Non-integer percentages still sum to 100
    sol, ratio, _ = normalize_mixture("DMSO/H2O", [1, 2])
    assert sol == "DMSO/H2O" and sum(ratio) == 100 and ratio == [33, 67]


def test_sandbox_normalizes_hyphenated_water_mixture():
    raw = [
        PeptideLLMEntry(
            sequence="FF",
            type=PeptideAssemblyType.FIBER,
            solution="water-ethanol",
            volume_ratio=[1, 9],
        )
    ]
    cleaned, report = sanitize_and_validate_entries(raw, estimate_solvent_ph=False)
    assert cleaned[0].solution == "Ethanol/H2O"
    assert cleaned[0].volume_ratio == [90, 10]


def _table_with(seqs: list[str], cells_per_row: int) -> TableExtractionResult:
    return TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence=s,
                conditions=[CompactTableCondition(solution=f"S{i}") for i in range(cells_per_row)],
            )
            for s in seqs
        ]
    )


def test_split_large_table_rereads_big_tables_in_parts_and_keeps_better_result():
    from peptide_extractor.agentic.orchestrator import _split_large_table

    first = _table_with(["AAG", "GGG"], 40)  # 80 cells, rows missing
    agent = MagicMock()
    agent.run.side_effect = [_table_with(["AAG", "GGG"], 40), _table_with(["VVV", "AAA"], 40)]
    out = _split_large_table(agent, first, 2, 60, table_id="table-0")
    assert [r.sequence for r in out.rows] == ["AAG", "GGG", "VVV", "AAA"]
    assert agent.run.call_count == 2
    assert "part 2 of 2" in agent.run.call_args.kwargs["instruction"]

    # Small table or splitting disabled: no extra calls
    agent.reset_mock()
    small = _table_with(["AAG"], 10)
    assert _split_large_table(agent, small, 2, 60, table_id="t") is small
    assert _split_large_table(agent, first, 1, 60, table_id="t") is first
    agent.run.assert_not_called()

    # Split that finds fewer cells than the first pass is discarded
    agent.run.side_effect = [_table_with(["AAG"], 10), _table_with(["GGG"], 10)]
    assert _split_large_table(agent, first, 2, 60, table_id="t") is first


def test_expanded_mw_residues_and_caps():
    # Ornithine (O) and Norleucine (X)
    mw_ox = estimate_peptide_mw("OX")
    assert mw_ox is not None
    assert abs(mw_ox - (114.1472 + 113.1594 + 18.0153)) < 0.01

    # Terminal cap alias normalization inside estimate_peptide_mw
    mw_ac_short = estimate_peptide_mw("FF", n_terminal="Ac", c_terminal="NH2")
    mw_ac_canon = estimate_peptide_mw("FF", n_terminal="Acetylation", c_terminal="Amidation")
    assert mw_ac_short == mw_ac_canon

    # Expanded N/C caps
    mw_nap = estimate_peptide_mw("FF", n_terminal="2-naphthaleneacetic acid")
    mw_nap_short = estimate_peptide_mw("FF", n_terminal="Nap")
    assert mw_nap == mw_nap_short
    assert mw_nap > estimate_peptide_mw("FF") + 168.0

    mw_palm = estimate_peptide_mw("FF", n_terminal="palmitoyl", c_terminal="hexadecylamide")
    assert mw_palm is not None
    assert abs(mw_palm - (estimate_peptide_mw("FF") + 238.4088 + 222.4130)) < 0.01
    assert normalize_terminal_cap("2-naphthaleneacetic acid", is_n_term=True) == "Nap"
    assert normalize_terminal_cap("naphthalene", is_n_term=True) == "Nap"


def test_is_pure_scheme_figure_keeps_multipanel_phase_diagrams():
    from peptide_extractor.agentic.orchestrator import _is_pure_scheme_figure

    assert _is_pure_scheme_figure("Scheme 1. Chemical structures of peptide amphiphiles 1-2.")
    assert _is_pure_scheme_figure("Figure 1. Chemical structure of Boc-FF.")
    assert not _is_pure_scheme_figure(
        "Figure 1. (a) Chemical structure of Boc-FF. (b) Phase diagram in ethanol/water."
    )
    assert not _is_pure_scheme_figure(
        "Figure 2. Molecular structure and hydrogelation / TEM micrographs."
    )


def test_extract_table_context_retrieves_document_wide_cross_refs():
    from peptide_extractor.agentic.orchestrator import _extract_table_context

    prose = "\n".join(
        [
            "[sec-1/p-0] All peptides were dissolved in DMSO at 5% v/v and diluted into water (Table 1).",
            "[sec-1/p-1] Table 10 summarizes unrelated computational data.",
            *[f"[sec-2/p-{i}] Filler sentence {i}." for i in range(15)],
            "[sec-3/table-0] Table 1. Gelation summary.",
            "[sec-3/p-20] Note: values in parentheses indicate MGC in mg/ml.",
            "[sec-4/p-0] As shown in Fig. 2, Boc-FF forms spheres at 50/50 ethanol/water.",
        ]
    )
    tbl_ctx = _extract_table_context(prose, "table-0", "Table 1. Gelation summary.")
    assert "dissolved in DMSO at 5% v/v" in tbl_ctx
    assert "values in parentheses indicate MGC" in tbl_ctx
    assert "Table 10 summarizes" not in tbl_ctx

    fig_ctx = _extract_table_context(prose, "fig-2", "Figure 2. Phase diagram.")
    assert "Boc-FF forms spheres at 50/50 ethanol/water" in fig_ctx


def test_figure_derender_includes_registry_and_context():
    from peptide_extractor.agentic.agents import FigureExtractorAgent
    from peptide_extractor.agentic.schemas import FigureTranscription

    captured: list = []
    mock_ctrl = MagicMock()

    def _fake_extract(blocks, **kwargs):
        captured.append(blocks)
        return FigureTranscription(figure_kind="phase_diagram", points=[])

    mock_ctrl.extract_peptides.side_effect = _fake_extract
    cfg = AgenticExtractionConfig(figure_derender=True)
    registry = EntityRegistryResult(
        peptides=[PeptideAlias(label="1a", sequence="FF", n_terminal="Boc", c_terminal="Free")]
    )
    with patch("peptide_extractor.agentic.agents.LLMController", return_value=mock_ctrl):
        agent = FigureExtractorAgent(cfg)
        agent.derender(
            figure_id="fig-1",
            caption_text="Figure 1. Phase diagram.",
            image_block={"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}},
            registry=registry,
            figure_context="Peptide 1a was tested in Ethanol/H2O mixtures.",
        )

    assert len(captured) == 1
    prompt_text = captured[0][0]["text"]
    assert "1a" in prompt_text
    assert "Boc" in prompt_text
    assert "Ethanol/H2O mixtures" in prompt_text




def test_split_blocks_preserves_multiline_figure_caption():
    from peptide_extractor.extraction import _split_blocks_for_visual_extraction

    multiline_caption = (
        "[sec-0/fig-0] Figure 1 | Morphological characterization of Boc-FF self-assembly.\n"
        "(a) Phase diagram based on experiments using 96-well plates in which an isotropic\n"
        "solution forms first spheres (yellow) and then tubes (red) as water/ethanol ratios\n"
        "and Boc-FF concentration are varied.\n"
        "(b) Schematic depiction of the phase transition.\n"
        "(c) Schematic molecular structure of Boc-FF.\n"
        "(d-f) Micrographs collected at 2, 40 and 60 min in 10% ethanol/water.\n"
        "\t>>> [FIGURE IMAGE ATTACHED: sec-0/fig-0] <<<\n"
    )
    img_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    blocks = [{"type": "text", "text": multiline_caption}, img_block]

    _, tables, figures = _split_blocks_for_visual_extraction(blocks)
    assert len(tables) == 0
    assert len(figures) == 1
    fid, caption, img = figures[0]
    assert fid == "sec-0/fig-0"
    assert img == img_block
    assert "Phase diagram based on experiments using 96-well plates" in caption
    assert "(d-f) Micrographs collected at 2, 40 and 60 min" in caption


def test_figure_extractor_agent_includes_labeled_caption_and_all_figure_guidance():
    from peptide_extractor.agentic.agents import FigureExtractorAgent

    cfg = AgenticExtractionConfig(provider="google_genai", model_name="gemini-3.5-flash-lite")
    with patch("peptide_extractor.agentic.agents.LLMController") as mock_ctrl_cls:
        mock_ctrl = MagicMock()
        mock_ctrl.extract_peptides.return_value = TableExtractionResult(rows=[])
        mock_ctrl_cls.return_value = mock_ctrl

        agent = FigureExtractorAgent(cfg)
        img_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
        agent.run(
            figure_id="sec-0/fig-0",
            caption_text="Figure 1 | SEM images of Fmoc-FWK at pH 5, 7, 11, 11.2, 11.8, and 12.",
            image_block=img_block,
            figure_context="Hydrogels formed from pH 5 to 12.",
        )

    # Verify system prompt covers all experimental figure types (curves, micrographs, phase diagrams)
    sys_prompt = mock_ctrl_cls.call_args.kwargs["system_prompt"]
    assert "Phase-Boundary & Critical-Concentration Curves" in sys_prompt
    assert "Every row needs an assembly outcome" in sys_prompt
    assert "Micrographs" in sys_prompt

    # Verify user payload clearly labels Figure Caption and includes full caption text
    passed_blocks = mock_ctrl.extract_peptides.call_args.args[0]
    prompt_text = passed_blocks[0]["text"]
    assert "Figure location ID: [sec-0/fig-0]" in prompt_text
    assert "Figure Caption:\nFigure 1 | SEM images of Fmoc-FWK at pH 5, 7, 11, 11.2, 11.8, and 12." in prompt_text
    assert "Surrounding Figure Discussion / Legend from Paper:\nHydrogels formed from pH 5 to 12." in prompt_text
    assert passed_blocks[1] == img_block



def test_failing_figure_call_skips_only_that_figure():
    """A degenerate/unparseable figure response must not discard the paper's other entries."""
    blocks = [
        {
            "type": "text",
            "text": (
                "[sec-1/table-0] Table 1.\n"
                "\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<\n"
                "[sec-1/fig-0] Figure 1. Phase diagram.\n"
                "\t>>> [FIGURE IMAGE ATTACHED: sec-1/fig-0] <<<"
            ),
        },
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TBL"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,FIG"}},
    ]
    scout_mock = MagicMock()
    scout_mock.run.return_value = EntityRegistryResult(
        peptides=[PeptideAlias(label="FF", sequence="FF", n_terminal="Fmoc", c_terminal="Free")]
    )
    table_mock = MagicMock()
    table_mock.run.return_value = TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence="FF",
                conditions=[
                    CompactTableCondition(
                        type=PeptideAssemblyType.ORGANOGEL, solution="toluene", peptide_concentration=10.0
                    )
                ],
            )
        ]
    )
    figure_mock = MagicMock()
    figure_mock.run.side_effect = ValueError("Exceeds the limit (4300) for integer string conversion")
    prose_mock = MagicMock()
    prose_mock.run.return_value = PeptideExtractionResult(entries=[])

    cfg = AgenticExtractionConfig(enable_reviewer=False)
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=table_mock),
        patch("peptide_extractor.agentic.orchestrator.FigureExtractorAgent", return_value=figure_mock),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
    ):
        trace = ExtractionOrchestrator(cfg).run_with_trace(blocks)

    assert figure_mock.run.called
    assert prose_mock.run.called
    assert any(e.type == PeptideAssemblyType.ORGANOGEL for e in trace.result.entries)


def _gleaning_fixture(glean_side_effect):
    blocks = [
        {"type": "text", "text": "[sec-1/table-0] Table 1.\n\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,TBL"}},
    ]
    scout_mock = MagicMock()
    scout_mock.run.return_value = EntityRegistryResult(peptides=[])

    def _row(seq):
        return CompactTableRow(
            sequence=seq,
            conditions=[CompactTableCondition(type=PeptideAssemblyType.ORGANOGEL, solution="toluene")],
        )

    table_mock = MagicMock()
    table_mock.run.return_value = TableExtractionResult(rows=[_row("FF")])
    table_mock.glean.side_effect = glean_side_effect(_row)
    prose_mock = MagicMock()
    prose_mock.run.return_value = PeptideExtractionResult(entries=[])
    return blocks, scout_mock, table_mock, prose_mock


def _run_gleaning(rounds, glean_side_effect):
    blocks, scout_mock, table_mock, prose_mock = _gleaning_fixture(glean_side_effect)
    cfg = AgenticExtractionConfig(enable_reviewer=False, table_gleaning_rounds=rounds)
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=table_mock),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
    ):
        trace = ExtractionOrchestrator(cfg).run_with_trace(blocks)
    return {e.sequence for e in trace.result.entries}, table_mock


def test_table_gleaning_adds_missing_rows_and_stops_when_empty():
    seqs, table_mock = _run_gleaning(
        3, lambda row: [TableExtractionResult(rows=[row("KLVFF")]), TableExtractionResult(rows=[])]
    )
    assert seqs == {"FF", "KLVFF"}
    assert table_mock.glean.call_count == 2  # third round skipped after an empty result
    first_prev = table_mock.glean.call_args_list[0].args[0]
    assert [r.sequence for r in first_prev.rows] == ["FF"]


def test_table_gleaning_off_by_default():
    seqs, table_mock = _run_gleaning(0, lambda row: [TableExtractionResult(rows=[row("KLVFF")])])
    assert seqs == {"FF"}
    assert not table_mock.glean.called


def test_table_agent_glean_prompt_lists_extracted_rows():
    from peptide_extractor.agentic.agents import TableExtractorAgent

    with patch("peptide_extractor.agentic.agents.LLMController") as ctrl_cls:
        ctrl_cls.return_value.extract_peptides.return_value = TableExtractionResult(rows=[])
        agent = TableExtractorAgent(AgenticExtractionConfig())
        prev = TableExtractionResult(
            rows=[CompactTableRow(sequence="FF", conditions=[CompactTableCondition(solution="toluene")])]
        )
        agent.run("t-0", "Table 1.", {"type": "image_url", "image_url": {"url": "x"}})
        default_text = ctrl_cls.return_value.extract_peptides.call_args.args[0][0]["text"]
        agent.glean(prev, "t-0", "Table 1.", {"type": "image_url", "image_url": {"url": "x"}})
        glean_text = ctrl_cls.return_value.extract_peptides.call_args.args[0][0]["text"]
    assert "Extract EVERY row and EVERY tested cell" in default_text
    assert "-FF-" in glean_text and "MISSING" in glean_text
    assert "Extract EVERY row and EVERY tested cell" not in glean_text
    assert ctrl_cls.call_args.kwargs["stage"] == "table_glean"


def test_multi_panel_figure_crop_extends_to_top_panels():
    import fitz

    from peptide_extractor.table_renderer import (
        _caption_is_multi_panel,
        _extend_multi_panel_figure_top,
    )

    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    body = " ".join(["Body text paragraph describing results of the experiments."] * 12)
    page.insert_textbox(fitz.Rect(40, 40, 560, 140), body, fontsize=9)
    page.draw_rect(fitz.Rect(60, 170, 300, 330), color=(0, 0, 0), fill=(0.8, 0.2, 0.2))  # panel (a)
    page.insert_text((120, 165), "Water ratio (%)", fontsize=8)  # axis title (label text)
    page.draw_rect(fitz.Rect(60, 400, 540, 520), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))  # panel (h)

    # GROBID-style box covering only panel (h) + caption
    x0, y0, x1, y1 = _extend_multi_panel_figure_top(page, 40, 392, 560, 600)
    assert y0 < 165 and y0 >= 140  # includes panel (a) and its axis title, stops at body text
    assert x0 <= 40 and x1 >= 560 and y1 == 600
    doc.close()

    assert _caption_is_multi_panel("Figure 1 | (a) Phase diagram ... (h) Bright field images")
    assert not _caption_is_multi_panel("Figure 1. Variation of the gel-to-sol temperature.")


def test_parallel_visual_calls_keep_input_order():
    import time as _time

    blocks = [
        {"type": "text", "text": "[sec-1/table-0] Table 1.\n\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,T0"}},
        {"type": "text", "text": "[sec-1/table-1] Table 2.\n\t>>> [TABLE IMAGE ATTACHED: sec-1/table-1] <<<"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,T1"}},
    ]
    scout_mock = MagicMock()
    scout_mock.run.return_value = EntityRegistryResult(peptides=[])

    def slow_first(table_id, **kwargs):
        if table_id.endswith("table-0"):
            _time.sleep(0.2)  # finishes last; must still come first
        seq = "FFFF" if table_id.endswith("table-0") else "KLVFF"
        return TableExtractionResult(
            rows=[CompactTableRow(sequence=seq, conditions=[CompactTableCondition(solution="water")])]
        )

    table_mock = MagicMock()
    table_mock.run.side_effect = slow_first
    prose_mock = MagicMock()
    prose_mock.run.return_value = PeptideExtractionResult(entries=[])
    cfg = AgenticExtractionConfig(enable_reviewer=False, max_parallel_visual_calls=4)
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=table_mock),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
    ):
        trace = ExtractionOrchestrator(cfg).run_with_trace(blocks)
    assert table_mock.run.call_count == 2
    assert [e.sequence for e in trace.result.entries] == ["FFFF", "KLVFF"]


def test_figure_transcription_prompt_suffix():
    from peptide_extractor.agentic.agents import format_figure_transcription
    from peptide_extractor.agentic.schemas import FigureDataPoint, FigureTranscription

    assert format_figure_transcription(None) == ""
    assert format_figure_transcription(FigureTranscription(figure_kind="micrograph")) == ""
    t = FigureTranscription(
        figure_kind="grid_or_well_plate",
        x_axis="Water ratio (%)",
        y_axis="Boc-FF concentration (g/l)",
        legend=["red: spheres", "uncoloured: clear solution"],
        points=[
            FigureDataPoint(x="90", y="0.2", state="spheres"),
            FigureDataPoint(x="10", y="0.2", state="uncoloured: clear solution"),
        ],
    )
    out = format_figure_transcription(t)
    assert "2 point(s)" in out and "x=10; y=0.2 -> uncoloured: clear solution" in out
    assert 'type: "none"' in out


def test_role_llm_kwargs_route_table_and_figure_to_own_endpoint():
    from peptide_extractor.agentic.agents import _role_llm_kwargs
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig

    cfg = AgenticExtractionConfig(
        provider="google",
        model_name="gemini-3.5-flash-lite",
        table_provider="ollama",
        table_model_name="qwen3-vl:8b",
        table_base_url="http://gpu-box:11434",
        ollama_num_predict=16000,
        ollama_think=False,
    )
    table = _role_llm_kwargs(cfg, "table")
    figure = _role_llm_kwargs(cfg, "figure")
    # Figure calls inherit the table model + endpoint when no figure override is set.
    for kw in (table, figure):
        assert kw["provider"] == "ollama"
        assert kw["model_name"] == "qwen3-vl:8b"
        assert kw["base_url"] == "http://gpu-box:11434"
        assert kw["num_predict"] == 16000
        assert kw["reasoning"] is False
        assert "num_ctx" not in kw

    plain = _role_llm_kwargs(AgenticExtractionConfig(provider="google", model_name="m"), "figure")
    assert plain == {"provider": "google", "model_name": "m", "base_url": None}


def test_visual_controller_guards_ollama_and_falls_back_to_main_model(monkeypatch):
    from peptide_extractor.agentic.agents import FigureExtractorAgent, TableExtractorAgent
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    cfg = AgenticExtractionConfig(
        provider="google",
        model_name="gemini-3.5-flash-lite",
        table_provider="ollama",
        table_model_name="gemma4:26b",
        table_base_url="http://localhost:11435",
        ollama_temperature=1.0,
        ollama_top_k=64,
        ollama_top_p=0.95,
    )
    table = TableExtractorAgent(cfg).controller
    figure = FigureExtractorAgent(cfg).controller
    for ctrl, stage in ((table, "table"), (figure, "figure")):
        assert ctrl.loop_guard is True and ctrl.temperature == 1.0
        assert ctrl.model_options["top_k"] == 64 and ctrl.model_options["loop_guard"] == 1
        assert ctrl.fallback.model_name == "gemini-3.5-flash-lite"
        assert ctrl.fallback.stage == f"{stage}_fallback" and ctrl.fallback.fallback is None

    plain = TableExtractorAgent(AgenticExtractionConfig(provider="google", model_name="m")).controller
    assert plain.loop_guard is False and plain.fallback is None and plain.temperature == 0.0
    assert plain.model_options == {}


def test_fully_local_config_guards_scout_and_prose_with_explicit_fallback(monkeypatch):
    from peptide_extractor.agentic.agents import EntityScoutAgent, ProseExtractorAgent, TableExtractorAgent
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    local = dict(provider="ollama", model_name="gemma4:26b", base_url="http://localhost:11435",
                 ollama_temperature=1.0, ollama_think=False)
    cfg = AgenticExtractionConfig(**local, fallback_provider="google", fallback_model_name="gemini-3.5-flash-lite")
    for agent, stage in ((EntityScoutAgent, "scout"), (ProseExtractorAgent, "prose"), (TableExtractorAgent, "table")):
        ctrl = agent(cfg).controller
        assert ctrl.provider == "ollama" and ctrl.loop_guard is True and ctrl.temperature == 1.0
        assert ctrl.model_options["reasoning"] is False
        assert ctrl.fallback.provider == "google" and ctrl.fallback.stage == f"{stage}_fallback"

    # Without an explicit non-Ollama fallback there is nothing to fall back to.
    no_fb = EntityScoutAgent(AgenticExtractionConfig(**local)).controller
    assert no_fb.loop_guard is True and no_fb.fallback is None

    # Scout-only: scout on Ollama (own endpoint), prose stays on the paper-wide Gemini model.
    scout_only = AgenticExtractionConfig(provider="google", model_name="gemini-3.5-flash-lite",
                                         scout_provider="ollama", scout_model_name="gemma4:26b",
                                         scout_base_url="http://localhost:11435")
    assert EntityScoutAgent(scout_only).controller.fallback.provider == "google"
    assert ProseExtractorAgent(scout_only).controller.loop_guard is False


def test_prose_split_per_peptide_makes_one_focused_call_per_group(monkeypatch):
    from peptide_extractor.agentic.agents import ProseExtractorAgent
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig
    from peptide_extractor.db.peptide_entry import PeptideExtractionResult, PeptideLLMEntry

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    registry = EntityRegistryResult(
        peptides=[PeptideAlias(label=f"P{i}", sequence=seq) for i, seq in enumerate(["KLVFF", "VQIVYK", "FFH"])]
    )

    def run(per_call):
        agent = ProseExtractorAgent(AgenticExtractionConfig(prose_peptides_per_call=per_call, max_parallel_visual_calls=1))
        prompts: list[str] = []

        def fake_extract(text, **kwargs):
            prompts.append(text)
            return PeptideExtractionResult(entries=[PeptideLLMEntry(sequence=f"C{len(prompts)}")])

        agent.controller.extract_peptides = fake_extract
        res = agent.run("Some paper text.", registry=registry, tables_extracted_separately=True)
        return prompts, [e.sequence for e in res.entries]

    # Default: one call for the whole paper, no focus note.
    prompts, seqs = run(None)
    assert len(prompts) == 1 and "FOCUS FOR THIS CALL" not in prompts[0] and seqs == ["C1"]

    # Per peptide: 3 calls, each sharing the same prefix and naming only its own peptide.
    prompts, seqs = run(1)
    assert len(prompts) == 3 and seqs == ["C1", "C2", "C3"]
    prefix = prompts[0].split("FOCUS FOR THIS CALL")[0]
    for p, label in zip(prompts, ("P0", "P1", "P2")):
        assert p.startswith(prefix)
        focus = p.split("FOCUS FOR THIS CALL")[1]
        assert f"label='{label}'" in focus and all(f"label='{o}'" not in focus for o in {"P0", "P1", "P2"} - {label})

    # Groups of two: 2 calls.
    assert len(run(2)[0]) == 2


def test_compact_prose_unrolls_to_grounded_entries_and_groundless_variant():
    from peptide_extractor.extraction import (
        CompactProseCondition,
        CompactProseResult,
        CompactProseResultNoEvidence,
        CompactProseRow,
        compact_prose_to_entries,
    )

    res = CompactProseResult(rows=[CompactProseRow(
        sequence="FFH", n_terminal="Fc", evidence="[sec-1/p-0/s-1]", detection_method=["SEM"],
        conditions=[
            CompactProseCondition(solution="H2O", ph=7.0, type="hydrogel", evidence="[sec-3/p-2/s-4]"),
            CompactProseCondition(solution="PBS", temperature=60.0),  # no own tag -> row tag
        ],
    )])
    entries = compact_prose_to_entries(res)
    assert [(e.sequence, e.solution, e.detection_method) for e in entries] == [
        ("FFH", "H2O", ["SEM"]), ("FFH", "PBS", ["SEM"])]
    ev0, ev1 = entries[0].evidence_span, entries[1].evidence_span
    assert ev0.sequence == ev0.n_terminal == "[sec-1/p-0/s-1]"
    assert ev0.ph == ev0.solution == ev0.type == "[sec-3/p-2/s-4]"
    assert ev1.temperature == ev1.solution == "[sec-1/p-0/s-1]" and ev1.ph is None

    # Groundless: same rows without any tag fields; entries carry no evidence.
    bare = CompactProseResultNoEvidence.model_validate(
        {"rows": [{"sequence": "FFH", "conditions": [{"solution": "H2O", "ph": 7.0}]}]})
    assert "evidence" not in str(CompactProseResultNoEvidence.model_json_schema())
    (entry,) = compact_prose_to_entries(bare)
    assert entry.ph == 7.0 and entry.evidence_span is None


def test_prose_agent_picks_compact_schema_and_converts(monkeypatch):
    from peptide_extractor.agentic.agents import ProseExtractorAgent
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig
    from peptide_extractor.db.peptide_entry import PeptideExtractionResult
    from peptide_extractor.extraction import CompactProseResult, CompactProseResultNoEvidence

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    assert ProseExtractorAgent(AgenticExtractionConfig()).controller.structured_output is PeptideExtractionResult
    for grounding, schema in ((True, CompactProseResult), (False, CompactProseResultNoEvidence)):
        agent = ProseExtractorAgent(AgenticExtractionConfig(prose_compact_output=True, prose_grounding=grounding))
        assert agent.controller.structured_output is schema
        prompts = []

        def fake(text, **kw):
            prompts.append(text)
            return schema.model_validate({"rows": [{"sequence": "KLVFF", "conditions": [{"ph": 7.0}, {"ph": 3.0}]}]})

        agent.controller.extract_peptides = fake
        out = agent.run("text", registry=None)
        assert isinstance(out, PeptideExtractionResult) and [e.ph for e in out.entries] == [7.0, 3.0]
        assert "OUTPUT FORMAT" in prompts[0]
        assert ("Do NOT output any location tags" in prompts[0]) is (not grounding)


def test_compact_prose_merges_condition_fragments_only_when_compatible():
    from peptide_extractor.extraction import (
        CompactProseCondition as C,
        CompactProseResult,
        CompactProseRow,
        compact_prose_to_entries,
    )

    row = CompactProseRow(sequence="FWK", n_terminal="Fmoc", evidence="[sec-1/p-0/s-1]", conditions=[
        # Seen with gemma4 on 25694059: one experiment split over two sentences.
        C(solution="acetonitrile/H2O", volume_ratio=[1, 1], ph=11.5, evidence="[sec-1/p-1/s-1]"),
        C(type="hydrogel", peptide_concentration=7.0, peptide_concentration_unit="mg/ml", ph=11.5,
          evidence="[sec-1/p-1/s-3]"),
        C(type="none", ph=10.0, evidence="[sec-2/p-2/s-5]"),     # conflicts on pH -> separate
        C(type="hydrogel", evidence="[sec-2/p-8/s-3]"),         # contained in the full gel -> merged
        C(type="ribbon", evidence="[sec-2/p-8/s-4]"),           # contained in nothing -> separate
        C(temperature=70.0, evidence="[sec-2/p-9/s-1]"),        # contained in nothing -> separate
        C(type="none", ph=10.0, evidence="[sec-2/p-2/s-6]"),     # exact duplicate values -> merged
    ])
    res = CompactProseResult(rows=[row])

    assert len(compact_prose_to_entries(res)) == 7  # off by default
    merged = compact_prose_to_entries(res, merge_fragments=True)
    assert [(e.type.value if e.type else None, e.ph) for e in merged] == [
        ("hydrogel", 11.5), ("none", 10.0), ("ribbon", None), (None, None)]
    gel = merged[0]
    assert (gel.solution, gel.peptide_concentration) == ("acetonitrile/H2O", 7.0)
    # Each field keeps the tag of the fragment it came from.
    assert gel.evidence_span.solution == "[sec-1/p-1/s-1]"
    assert gel.evidence_span.type == gel.evidence_span.peptide_concentration == "[sec-1/p-1/s-3]"
    assert gel.evidence_span.n_terminal == "[sec-1/p-0/s-1]"


def test_compact_prose_drop_vague_keeps_only_outcome_plus_condition():
    from peptide_extractor.extraction import (
        CompactProseCondition as C,
        CompactProseResult,
        CompactProseRow,
        compact_prose_to_entries,
    )

    res = CompactProseResult(rows=[
        CompactProseRow(sequence="FWK", conditions=[
            C(type="fiber", ph=5.0), C(ph=7.0), C(type="tube"), C(temperature=70.0),
        ]),
        # Nothing concrete: the peptide is kept with its most complete condition.
        CompactProseRow(sequence="FFH", conditions=[C(type="vesicle"), C(type="vesicle", temperature=25.0)]),
    ])
    assert len(compact_prose_to_entries(res)) == 6
    kept = compact_prose_to_entries(res, drop_vague=True)
    assert [(e.sequence, e.type.value, e.ph, e.temperature) for e in kept] == [
        ("FWK", "fiber", 5.0, None), ("FFH", "vesicle", None, 25.0)]


def test_prose_series_expands_by_position_and_agent_uses_series_schema(monkeypatch):
    from peptide_extractor.agentic.agents import ProseExtractorAgent
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig
    from peptide_extractor.extraction import CompactProseSeriesResult, compact_prose_to_entries

    res = CompactProseSeriesResult.model_validate({"rows": [{
        "sequence": "FWK", "conditions": [{"type": "hydrogel", "ph": 11.5}],
        "series": [
            {"parameter": "ph", "values": ["5", "pH 7.0", "x"], "outcomes": ["fiber", "ribbon", "tube"],
             "fixed": {"solution": "acetonitrile/H2O", "peptide_concentration": 7.0}, "evidence": "[sec-2/p-3/s-1]"},
            {"parameter": "volume_ratio", "values": ["7:3", "1/9"], "outcomes": ["vesicle"]},
        ],
    }]})
    entries = compact_prose_to_entries(res)
    got = [(e.type.value if e.type else None, e.ph, e.volume_ratio, e.solution) for e in entries]
    assert got == [
        ("hydrogel", 11.5, None, None),
        ("fiber", 5.0, None, "acetonitrile/H2O"),
        ("ribbon", 7.0, None, "acetonitrile/H2O"),          # unreadable value 'x' is skipped
        ("vesicle", None, [7, 3], None),
        (None, None, [1, 9], None),                          # no outcome for the 2nd value
    ]
    assert entries[1].evidence_span.ph == entries[1].evidence_span.type == "[sec-2/p-3/s-1]"

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = ProseExtractorAgent(AgenticExtractionConfig(prose_compact_output=True, prose_series=True))
    assert agent.controller.structured_output is CompactProseSeriesResult
    prompts = []
    agent.controller.extract_peptides = lambda text, **kw: prompts.append(text) or res
    assert len(agent.run("text").entries) == 5 and "`series` item" in prompts[0]


def test_ollama_role_options_override_sampling_per_role():
    from peptide_extractor.agentic.agents import _role_llm_kwargs
    from peptide_extractor.agentic.schemas import AgenticExtractionConfig

    cfg = AgenticExtractionConfig(
        provider="ollama", model_name="qwen-8b", table_model_name="gemma4:26b",
        ollama_temperature=0.7, ollama_top_k=20, ollama_top_p=0.8, ollama_think=False,
        ollama_role_options={"table": {"temperature": 1.0, "top_k": 64, "top_p": 0.95}},
    )
    prose, table, figure = (_role_llm_kwargs(cfg, r) for r in ("prose", "table", "figure"))
    assert (prose["model_name"], prose["temperature"], prose["top_k"]) == ("qwen-8b", 0.7, 20)
    assert (table["model_name"], table["temperature"], table["top_k"], table["top_p"]) == ("gemma4:26b", 1.0, 64, 0.95)
    assert figure["temperature"] == 1.0 and figure["model_name"] == "gemma4:26b"  # falls back to table
    assert prose["reasoning"] is False and table["reasoning"] is False
