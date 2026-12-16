"""Unit and integration tests for GoldenDisagreementAudit and golden_auditor.py."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from sqlmodel import Session, SQLModel, create_engine, select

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
from peptide_extractor.golden_auditor import (
    FIELD_ADJUDICATOR_SYSTEM_PROMPT,
    MANUAL_ONLY_ADJUDICATOR_SYSTEM_PROMPT,
    UNMATCHED_ENTRY_ADJUDICATOR_SYSTEM_PROMPT,
    FieldAdjudicationVerdict,
    ManualOnlyEntryAdjudicationVerdict,
    UnmatchedEntryAdjudicationVerdict,
    _fallback_text_search_quote,
    audit_run_against_golden,
    collect_disagreements,
    format_audit_report,
    resolve_evidence_for_field,
)
from peptide_extractor.parsers import parse_document


def _make_entry(**kwargs) -> PeptideEntry:
    defaults = {
        "sequence": "FF",
        "length": 2,
        "pmid": "12345678",
        "type": "hydrogel",
        "n_terminal": "Fmoc",
        "c_terminal": "Free",
        "temperature": 25.0,
        "ph": 7.0,
        "solution": "DMSO/H2O",
        "volume_ratio": "5/95",
        "extraction_mode": ExtractionMode.MANUAL,
        "run_identifier": 0,
    }
    defaults.update(kwargs)
    return PeptideEntry(**defaults)


def test_collect_disagreements_finds_field_mismatches_and_unmatched_llm_entries():
    manual = [
        _make_entry(id=1, sequence="FF", ph=7.4, solution="PBS"),
    ]
    llm = [
        # Matched to FF, but pH disagrees (7.0 vs 7.4 -> outside 0.25 tol)
        _make_entry(
            id=10,
            sequence="FF",
            ph=7.0,
            solution="PBS",
            extraction_mode=ExtractionMode.LLM,
            run_identifier=99,
        ),
        # Unmatched LLM-only sequence
        _make_entry(
            id=11,
            sequence="KLVFF",
            length=5,
            type="fiber",
            solution="H2O",
            extraction_mode=ExtractionMode.LLM,
            run_identifier=99,
        ),
    ]

    candidates = collect_disagreements(manual, llm, include_unmatched_llm=True)
    field_cands = [c for c in candidates if c.audit_type == AuditType.FIELD_MISMATCH]
    unmatched_cands = [c for c in candidates if c.audit_type == AuditType.LLM_ONLY_ENTRY]

    assert len(field_cands) == 1
    assert field_cands[0].field_name == "ph"
    assert field_cands[0].manual_value == "7.4"
    assert field_cands[0].llm_value == "7.0"

    assert len(unmatched_cands) == 1
    assert unmatched_cands[0].sequence == "KLVFF"
    assert unmatched_cands[0].manual_entry is None


def test_resolve_evidence_for_field_retrieves_exact_sentence_quote():
    xml = (
        "<article><body><sec><title>Methods</title>"
        "<p>Fmoc-FF was dissolved at pH 7.0 and incubated at 25 C.</p>"
        "</sec></body></article>"
    )
    tree = parse_document(xml, format="xml")
    ev_json = json.dumps({"ph": "[sec-0/p-0/s-0]", "sequence": "[sec-0/p-0/s-0]"})

    tag, quote, img = resolve_evidence_for_field(tree, ev_json, "ph")
    assert tag == "[sec-0/p-0/s-0]"
    assert "pH 7.0" in quote
    assert img is None


def test_audit_run_against_golden_persists_db_rows_and_exports_reports(tmp_path):
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    sample_xml = (
        "<article><body><sec><title>Results</title>"
        "<p>Fmoc-FF formed a hydrogel in PBS at pH 7.0 and 25 C.</p>"
        "<p>Control peptide KLVFF also formed nanofibers in water.</p>"
        "</sec></body></article>"
    )

    def _mock_controller_factory(*args, **kwargs):
        schema_cls = kwargs.get("structured_output")
        ctrl = MagicMock()
        if schema_cls is FieldAdjudicationVerdict:
            ctrl.extract_peptides.return_value = FieldAdjudicationVerdict(
                verdict="llm_correct_golden_wrong",
                confidence=0.95,
                reason="Source sentence explicitly states pH 7.0, not 7.4.",
            )
        else:
            ctrl.extract_peptides.return_value = UnmatchedEntryAdjudicationVerdict(
                verdict="valid_uncurated_in_golden",
                confidence=0.92,
                reason="Source text explicitly reports KLVFF nanofibers in water.",
            )
        return ctrl

    md_path = tmp_path / "audit_report.md"
    csv_path = tmp_path / "audit_report.csv"

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Fmoc-FF and KLVFF",
            abstract="Peptide self-assembly.",
            pmid="88888888",
            doi="10.1000/test.audit",
            is_open_access=True,
        )
        session.add(paper)
        session.commit()
        session.refresh(paper)

        content = PaperContent(
            paper_id=paper.id,
            format="xml",
            source="pmc",
            blob_url="https://example.invalid/paper_88888888.xml",
        )
        session.add(content)

        m_entry = _make_entry(
            paper_id=paper.id,
            pmid="88888888",
            sequence="FF",
            ph=7.4,
            solution="PBS",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        l_entry_match = _make_entry(
            paper_id=paper.id,
            pmid="88888888",
            sequence="FF",
            ph=7.0,
            solution="PBS",
            evidence_span=json.dumps({"ph": "[sec-0/p-0/s-0]", "sequence": "[sec-0/p-0/s-0]"}),
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        )
        l_entry_extra = _make_entry(
            paper_id=paper.id,
            pmid="88888888",
            sequence="KLVFF",
            length=5,
            type="fiber",
            solution="water",
            evidence_span=json.dumps({"sequence": "[sec-0/p-1/s-0]", "type": "[sec-0/p-1/s-0]"}),
            extraction_mode=ExtractionMode.LLM,
            run_identifier=42,
        )
        session.add_all([m_entry, l_entry_match, l_entry_extra])
        session.commit()

        with (
            patch(
                "peptide_extractor.golden_auditor.LLMController",
                side_effect=_mock_controller_factory,
            ),
            patch.object(PaperContent, "get_content", return_value=sample_xml),
        ):
            audits, md_report = audit_run_against_golden(
                llm_run_identifier=42,
                manual_run_identifier=0,
                pmids=["88888888"],
                save=True,
                audit_run_identifier=1001,
                export_markdown_path=md_path,
                export_csv_path=csv_path,
                session=session,
            )

        assert len(audits) == 2
        saved = session.exec(
            select(GoldenDisagreementAudit).where(
                GoldenDisagreementAudit.audit_run_identifier == 1001
            )
        ).all()
        assert len(saved) == 2

        by_type = {row.audit_type: row for row in saved}
        assert by_type[AuditType.FIELD_MISMATCH].verdict == DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG
        assert by_type[AuditType.FIELD_MISMATCH].manual_entry_id == m_entry.id
        assert by_type[AuditType.FIELD_MISMATCH].llm_entry_id == l_entry_match.id
        assert "pH 7.0" in (by_type[AuditType.FIELD_MISMATCH].source_quote or "")

        assert by_type[AuditType.LLM_ONLY_ENTRY].verdict == DisagreementVerdict.VALID_UNCURATED_IN_GOLDEN
        assert by_type[AuditType.LLM_ONLY_ENTRY].manual_entry_id is None
        assert by_type[AuditType.LLM_ONLY_ENTRY].llm_entry_id == l_entry_extra.id

        assert md_path.exists()
        assert csv_path.exists()
        assert "llm_correct_golden_wrong" in md_report
        assert "valid_uncurated_in_golden" in format_audit_report(saved)


def test_resolve_evidence_handles_table_row_tags_and_string_footnotes():
    from peptide_extractor.parsers import RootNode, SectionNode, TableNode

    root = RootNode("root", "")
    sec = SectionNode("sec-0", "Results", "root")
    tbl = TableNode(
        id="sec-0/table-0",
        content="Table 1. Assembly outcomes",
        parent_id="sec-0",
        caption="Table 1. Assembly outcomes",
        columns=["Peptide", "Solvent", "Result"],
        rows=[
            ["FF", "PBS", "hydrogel"],
            ["KLVFF", "H2O", "fiber"],
        ],
        footnotes="All experiments run at 25 C.",
    )
    sec.children.append(tbl)
    root.children.append(sec)

    ev_json = json.dumps({"type": "[sec-0/table-0/row-1]"})
    tag, quote, img = resolve_evidence_for_field(root, ev_json, "type")
    assert tag == "[sec-0/table-0/row-1]"
    assert ">>> [row-1] KLVFF | H2O | fiber" in quote
    assert "Footnotes: All experiments run at 25 C." in quote
    assert img is None


def test_resolve_evidence_handles_multitag_whitespace_and_parent_fallback():
    xml = (
        "<article><body><sec><title>Methods</title>"
        "<p>Fmoc-FF was dissolved at pH 7.0 and incubated at 25 C.</p>"
        "</sec></body></article>"
    )
    tree = parse_document(xml, format="xml")

    # Whitespace + multiple comma-separated tags
    ev_multi = json.dumps({"ph": " [sec-0/p-0/s-0], [sec-0/p-0/s-1] "})
    tag, quote, _ = resolve_evidence_for_field(tree, ev_multi, "ph")
    assert tag == "[sec-0/p-0/s-0]"
    assert "pH 7.0" in quote

    # Out-of-range sentence index falls back to parent ParagraphNode
    ev_oob = json.dumps({"ph": "[sec-0/p-0/s-99]"})
    tag_fb, quote_fb, _ = resolve_evidence_for_field(tree, ev_oob, "ph")
    assert tag_fb == "[sec-0/p-0/s-99]"
    assert "pH 7.0" in quote_fb


def test_audit_run_falls_back_across_multiple_paper_content_formats_and_reports_parse_errors():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    xml_without_match = (
        "<article><body><sec><title>Intro</title>"
        "<p>Short intro paragraph only.</p>"
        "</sec></body></article>"
    )
    pdf_tei_with_match = (
        "<article><body>"
        "<sec><title>Intro</title><p>Intro.</p></sec>"
        "<sec><title>Results</title>"
        "<p>Peptide FF formed a hydrogel at pH 7.0.</p>"
        "</sec></body></article>"
    )
    pdf_tree = parse_document(pdf_tei_with_match, format="xml")

    def _mock_ctrl(*args, **kwargs):
        ctrl = MagicMock()
        ctrl.extract_peptides.return_value = FieldAdjudicationVerdict(
            verdict="llm_correct_golden_wrong",
            confidence=0.9,
            reason="PDF tree states pH 7.0.",
        )
        return ctrl

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Multi-format test",
            abstract="Abstract.",
            pmid="77777777",
            doi="10.1000/test.multiformat",
            is_open_access=True,
        )
        session.add(paper)
        session.commit()
        session.refresh(paper)

        # Paper has XML first, PDF second; LLM tag `[sec-1/p-0/s-0]` only exists in PDF tree
        pc_xml = PaperContent(
            paper_id=paper.id,
            format="xml",
            source="pmc",
            blob_url="https://example.invalid/77777777.xml",
        )
        pc_pdf = PaperContent(
            paper_id=paper.id,
            format="pdf",
            source="pmc",
            blob_url="https://example.invalid/77777777.pdf",
        )
        session.add_all([pc_xml, pc_pdf])

        m_entry = _make_entry(
            paper_id=paper.id,
            pmid="77777777",
            sequence="FF",
            ph=7.4,
            solution="PBS",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        l_entry = _make_entry(
            paper_id=paper.id,
            pmid="77777777",
            sequence="FF",
            ph=7.0,
            solution="PBS",
            evidence_span=json.dumps({"ph": "[sec-1/p-0/s-0]"}),
            extraction_mode=ExtractionMode.LLM,
            run_identifier=55,
        )
        session.add_all([m_entry, l_entry])
        session.commit()

        def _fake_get_content(self, use_cache=True):
            return xml_without_match if self.format == "xml" else b"%PDF-1.4 fake"

        real_parse_document = parse_document

        def _fake_parse_document(raw, format="auto", **kwargs):
            if format == "pdf":
                return pdf_tree
            return real_parse_document(raw, format=format, **kwargs)

        with (
            patch("peptide_extractor.golden_auditor.LLMController", side_effect=_mock_ctrl),
            patch.object(PaperContent, "get_content", _fake_get_content),
            patch("peptide_extractor.golden_auditor.parse_document", side_effect=_fake_parse_document),
        ):
            audits, _ = audit_run_against_golden(
                llm_run_identifier=55,
                manual_run_identifier=0,
                pmids=["77777777"],
                save=False,
                session=session,
            )

        assert len(audits) == 1
        assert audits[0].verdict == DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG
        assert "pH 7.0" in (audits[0].source_quote or "")

        # Now verify clear diagnostic when content_format='pdf' and GROBID fails
        with (
            patch("peptide_extractor.golden_auditor.LLMController", side_effect=_mock_ctrl),
            patch.object(PaperContent, "get_content", _fake_get_content),
            patch(
                "peptide_extractor.golden_auditor.parse_document",
                side_effect=RuntimeError("GROBID service unreachable at http://localhost:8070"),
            ),
        ):
            audits_err, _ = audit_run_against_golden(
                llm_run_identifier=55,
                manual_run_identifier=0,
                pmids=["77777777"],
                content_format="pdf",
                save=False,
                session=session,
            )

        assert len(audits_err) == 1
        assert audits_err[0].verdict == DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN
        assert "GROBID service unreachable" in (audits_err[0].reason or "")


def test_schema_aware_adjudicator_prompts_document_conventions():
    for prompt in (
        FIELD_ADJUDICATOR_SYSTEM_PROMPT,
        UNMATCHED_ENTRY_ADJUDICATOR_SYSTEM_PROMPT,
        MANUAL_ONLY_ADJUDICATOR_SYSTEM_PROMPT,
    ):
        assert "n_terminal" in prompt and "c_terminal" in prompt
        assert "mg/ml" in prompt
        assert "organogel" in prompt and "hydrogel" in prompt
        assert "NapFFKK" in prompt


def test_collect_disagreements_and_audit_manual_only_entries_with_context_enrichment():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    sample_xml = (
        "<article><body><sec><title>Results</title>"
        "<p>Dipeptide VE (Val-Glu) formed a hydrogel in PBS at pH 7.0.</p>"
        "<p>Tripeptide KLV also formed fibers at 25 C.</p>"
        "</sec></body></article>"
    )

    captured_prompts: dict[str, list[str]] = {
        "field": [],
        "llm_only": [],
        "manual_only": [],
    }

    def _mock_controller_factory(*args, **kwargs):
        schema_cls = kwargs.get("structured_output")
        ctrl = MagicMock()

        def _extract(payload, **call_kw):
            text = payload if isinstance(payload, str) else payload[0]["text"]
            if schema_cls is FieldAdjudicationVerdict:
                captured_prompts["field"].append(text)
                return FieldAdjudicationVerdict(
                    verdict="llm_correct_golden_wrong",
                    confidence=0.95,
                    reason="Paper states 1 mg/ml.",
                )
            if schema_cls is ManualOnlyEntryAdjudicationVerdict:
                captured_prompts["manual_only"].append(text)
                if "seq=VG" in text:
                    return ManualOnlyEntryAdjudicationVerdict(
                        verdict="golden_wrong_or_unsupported",
                        confidence=0.96,
                        reason="Paper tests VE, not VG; VG is a golden sequence typo.",
                    )
                return ManualOnlyEntryAdjudicationVerdict(
                    verdict="golden_correct_llm_missed",
                    confidence=0.90,
                    reason="Paper explicitly reports KLV fibers.",
                )
            captured_prompts["llm_only"].append(text)
            return UnmatchedEntryAdjudicationVerdict(
                verdict="valid_uncurated_in_golden",
                confidence=0.91,
                reason="VE is explicitly reported.",
            )

        ctrl.extract_peptides.side_effect = _extract
        return ctrl

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Self-Assembly of VE and KLV Peptides",
            abstract="We studied dipeptide VE hydrogelation and tripeptide KLV fibers.",
            pmid="21833387",
            doi="10.1000/test.manualonly",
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
                blob_url="https://example.invalid/21833387.xml",
            )
        )

        # Manual has a sequence typo VG (no LLM match) and a genuine missed peptide KLV
        m_typo = _make_entry(
            paper_id=paper.id,
            pmid="21833387",
            sequence="VG",
            type="hydrogel",
            solution="PBS",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        m_missed = _make_entry(
            paper_id=paper.id,
            pmid="21833387",
            sequence="KLV",
            length=3,
            type="fiber",
            solution="H2O",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        # LLM correctly extracted VE instead of VG
        l_ve = _make_entry(
            paper_id=paper.id,
            pmid="21833387",
            sequence="VE",
            type="hydrogel",
            solution="PBS",
            evidence_span=json.dumps({"sequence": "[sec-0/p-0/s-0]"}),
            extraction_mode=ExtractionMode.LLM,
            run_identifier=77,
        )
        session.add_all([m_typo, m_missed, l_ve])
        session.commit()

        # Default collect_disagreements leaves include_unmatched_manual=False
        default_cands = collect_disagreements([m_typo, m_missed], [l_ve])
        assert all(c.audit_type != AuditType.MANUAL_ONLY_ENTRY for c in default_cands)

        # Opt-in include_unmatched_manual=True collects both MANUAL_ONLY_ENTRY rows
        all_cands = collect_disagreements(
            [m_typo, m_missed], [l_ve], include_unmatched_manual=True
        )
        manual_only_cands = [
            c for c in all_cands if c.audit_type == AuditType.MANUAL_ONLY_ENTRY
        ]
        assert len(manual_only_cands) == 2
        assert all(c.llm_entry is None for c in manual_only_cands)

        with (
            patch(
                "peptide_extractor.golden_auditor.LLMController",
                side_effect=_mock_controller_factory,
            ),
            patch.object(PaperContent, "get_content", return_value=sample_xml),
        ):
            audits, _ = audit_run_against_golden(
                llm_run_identifier=77,
                manual_run_identifier=0,
                pmids=["21833387"],
                include_unmatched_manual=True,
                save=True,
                audit_run_identifier=2002,
                session=session,
            )

        assert len(audits) == 3
        manual_audits = {
            a.sequence: a
            for a in audits
            if a.audit_type == AuditType.MANUAL_ONLY_ENTRY
        }
        assert manual_audits["VG"].verdict == DisagreementVerdict.GOLDEN_WRONG_OR_UNSUPPORTED
        assert manual_audits["VG"].manual_entry_id == m_typo.id
        assert manual_audits["VG"].llm_entry_id is None
        assert manual_audits["KLV"].verdict == DisagreementVerdict.GOLDEN_CORRECT_LLM_MISSED

        # Verify PaperMetadata title/abstract + body excerpt + LLM VE summary were injected
        assert any(
            "Self-Assembly of VE and KLV Peptides" in p
            and "Dipeptide VE (Val-Glu)" in p
            and "seq=VE" in p
            for p in captured_prompts["manual_only"]
        )
        assert any(
            "Self-Assembly of VE and KLV Peptides" in p
            for p in captured_prompts["llm_only"]
        )


def test_fallback_text_search_quote_matches_sequence_three_letter_and_fallback():
    doc_text = (
        "Introduction: Self-assembling peptides are versatile.\n"
        "Buffers were prepared with standard salts.\n"
        "Experimental section:\n"
        "Fmoc-Phe-Phe was dissolved in PBS at pH 7.0 to form a hydrogel.\n"
        "Control experiments used buffer alone.\n"
        "Unrelated paragraph at the end.\n"
    )
    # Matches 3-letter Phe-Phe for sequence FF
    quote = _fallback_text_search_quote(doc_text, "FF", "ph", "7.4", "7.0", max_chars=250)
    assert "Phe-Phe" in quote
    assert "pH 7.0" in quote
    assert len(quote) <= 250

    # When nothing matches, falls back to first max_chars of full_text
    fb = _fallback_text_search_quote(
        "Alpha beta gamma delta epsilon.", "ZZZZZ", "ph", "9.9", "8.8", max_chars=15
    )
    assert fb == "Alpha beta gamm"


def test_audit_direct_pdf_without_evidence_span_and_pymupdf_grobid_fallback():
    import fitz

    # Create valid in-memory PDF bytes containing experimental text
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Results\nFmoc-FF formed a stable hydrogel in PBS at pH 7.0 and 25 C.\n",
    )
    valid_pdf_bytes = doc.tobytes()
    doc.close()

    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    captured_prompts: list[str] = []

    def _mock_ctrl(*args, **kwargs):
        ctrl = MagicMock()

        def _extract(payload, **call_kw):
            text = payload if isinstance(payload, str) else payload[0]["text"]
            captured_prompts.append(text)
            return FieldAdjudicationVerdict(
                verdict="llm_correct_golden_wrong",
                confidence=0.94,
                reason="PyMuPDF fallback text confirms pH 7.0.",
            )

        ctrl.extract_peptides.side_effect = _extract
        return ctrl

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Direct PDF Peptide Paper",
            abstract="Study of Fmoc-FF hydrogel.",
            pmid="66666666",
            doi="10.1000/test.directpdf",
            is_open_access=True,
        )
        session.add(paper)
        session.commit()
        session.refresh(paper)

        pc_pdf = PaperContent(
            paper_id=paper.id,
            format="pdf",
            source="manual",
            blob_url="https://example.invalid/66666666.pdf",
        )
        session.add(pc_pdf)

        m_entry = _make_entry(
            paper_id=paper.id,
            pmid="66666666",
            sequence="FF",
            ph=7.4,
            solution="PBS",
            extraction_mode=ExtractionMode.MANUAL,
            run_identifier=0,
        )
        l_entry = _make_entry(
            paper_id=paper.id,
            pmid="66666666",
            sequence="FF",
            ph=7.0,
            solution="PBS",
            evidence_span=None,  # Direct PDF mode does not emit bracketed tags
            extraction_mode=ExtractionMode.LLM,
            extraction_method=ExtractionMethod.DIRECT_PDF,
            run_identifier=88,
        )
        session.add_all([m_entry, l_entry])
        session.commit()

        # Simulate GROBID offline (ConnectionError) on valid PDF bytes
        with (
            patch("peptide_extractor.golden_auditor.LLMController", side_effect=_mock_ctrl),
            patch.object(PaperContent, "get_content", return_value=valid_pdf_bytes),
            patch(
                "peptide_extractor.golden_auditor.parse_document",
                side_effect=ConnectionError("GROBID service not reachable"),
            ),
        ):
            audits, _ = audit_run_against_golden(
                llm_run_identifier=88,
                manual_run_identifier=0,
                pmids=["66666666"],
                save=False,
                session=session,
            )

        assert len(audits) == 1
        assert audits[0].verdict == DisagreementVerdict.LLM_CORRECT_GOLDEN_WRONG
        assert audits[0].evidence_tag == "[fulltext-search]"
        assert "pH 7.0" in (audits[0].source_quote or "")
        assert len(captured_prompts) == 1
        assert "[pdf-page-1" in captured_prompts[0]

        # Invalid PDF bytes when GROBID fails should still report parse error clearly
        with (
            patch("peptide_extractor.golden_auditor.LLMController", side_effect=_mock_ctrl),
            patch.object(PaperContent, "get_content", return_value=b"%PDF-1.4 corrupt"),
            patch(
                "peptide_extractor.golden_auditor.parse_document",
                side_effect=ConnectionError("GROBID service not reachable"),
            ),
        ):
            audits_bad, _ = audit_run_against_golden(
                llm_run_identifier=88,
                manual_run_identifier=0,
                pmids=["66666666"],
                save=False,
                session=session,
            )

        assert len(audits_bad) == 1
        assert audits_bad[0].verdict == DisagreementVerdict.AMBIGUOUS_NEEDS_HUMAN
        assert "GROBID service not reachable" in (audits_bad[0].reason or "")


def test_global_parsed_cache_reused_across_runs_and_parallel_adjudication_preserves_order():
    import time
    from peptide_extractor import golden_auditor

    golden_auditor._GLOBAL_PARSED_TREE_CACHE.clear()
    golden_auditor._GLOBAL_LLM_TEXT_CACHE.clear()

    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)

    sample_xml = (
        "<article><body><sec><title>Results</title>"
        "<p>FF formed a hydrogel at pH 7.0. KLVFF formed fibers at pH 6.5. VE formed a gel at 37 C.</p>"
        "</sec></body></article>"
    )
    real_parse_document = parse_document
    real_to_llm_string = golden_auditor.to_llm_string
    parse_calls = 0
    llm_str_calls = 0

    def _counting_parse(raw, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse_document(raw, **kwargs)

    def _counting_to_llm_string(tree):
        nonlocal llm_str_calls
        llm_str_calls += 1
        return real_to_llm_string(tree)

    def _mock_ctrl(*args, **kwargs):
        ctrl = MagicMock()

        def _extract(payload, **call_kw):
            text = payload if isinstance(payload, str) else payload[0]["text"]
            # Reverse sleep timing to exercise out-of-order completion under ThreadPoolExecutor
            if "Peptide Sequence: FF" in text:
                time.sleep(0.03)
            return FieldAdjudicationVerdict(
                verdict="llm_correct_golden_wrong",
                confidence=0.91,
                reason="Verified against cached paper text.",
            )

        ctrl.extract_peptides.side_effect = _extract
        return ctrl

    with Session(engine) as session:
        paper = PaperMetadata(
            title="Cache & Concurrency Paper",
            abstract="Peptide assembly.",
            pmid="55555555",
            doi="10.1000/test.cache",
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
                blob_url="https://example.invalid/55555555.xml",
            )
        )

        # Two manual entries & two LLM runs (run 101 and run 102) without evidence_span
        m1 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="FF", ph=7.4, run_identifier=0)
        m2 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="KLVFF", length=5, type="fiber", ph=7.4, run_identifier=0)
        l1_r1 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="FF", ph=7.0, extraction_mode=ExtractionMode.LLM, run_identifier=101)
        l2_r1 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="KLVFF", length=5, type="fiber", ph=6.5, extraction_mode=ExtractionMode.LLM, run_identifier=101)
        l1_r2 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="FF", ph=7.0, extraction_mode=ExtractionMode.LLM, run_identifier=102)
        l2_r2 = _make_entry(paper_id=paper.id, pmid="55555555", sequence="KLVFF", length=5, type="fiber", ph=6.5, extraction_mode=ExtractionMode.LLM, run_identifier=102)
        session.add_all([m1, m2, l1_r1, l2_r1, l1_r2, l2_r2])
        session.commit()

        with (
            patch("peptide_extractor.golden_auditor.LLMController", side_effect=_mock_ctrl),
            patch.object(PaperContent, "get_content", return_value=sample_xml),
            patch("peptide_extractor.golden_auditor.parse_document", side_effect=_counting_parse),
            patch("peptide_extractor.golden_auditor.to_llm_string", side_effect=_counting_to_llm_string),
        ):
            audits_r1, _ = audit_run_against_golden(
                llm_run_identifier=101,
                manual_run_identifier=0,
                pmids=["55555555"],
                max_concurrency=4,
                save=False,
                session=session,
            )
            audits_r2, _ = audit_run_against_golden(
                llm_run_identifier=102,
                manual_run_identifier=0,
                pmids=["55555555"],
                max_concurrency=4,
                save=False,
                session=session,
            )

        assert parse_calls == 1
        assert llm_str_calls == 1
        assert [a.sequence for a in audits_r1] == ["FF", "KLVFF"]
        assert [a.sequence for a in audits_r2] == ["FF", "KLVFF"]




def test_audit_judge_ollama_settings_and_yaml(tmp_path):
    from peptide_extractor.experiments.runner import EXPERIMENTS_DIR
    from peptide_extractor.golden_auditor import AuditJudge, load_judge

    # every judge file in the repo loads (unknown keys fail)
    files = list((EXPERIMENTS_DIR / "benchmark_pm20" / "judges").glob("*.yaml"))
    assert files
    judges = {f.stem: load_judge(f) for f in files}
    gemma = judges["gemma4_local"]
    assert gemma.is_ollama and gemma.max_concurrency == 1  # server holds one gemma4 instance
    assert gemma.model_kwargs() == {"top_k": 64, "top_p": 0.95, "num_ctx": 32768, "num_predict": 4096,
                                    "reasoning": False}
    assert judges["gemini_flash_lite"].model_kwargs() == {}

    bad = tmp_path / "bad.yaml"
    bad.write_text("provider: ollama\nmodel: gemma4:26b\n")
    with pytest.raises(Exception, match="model"):
        load_judge(bad)

    with patch("peptide_extractor.golden_auditor.LLMController") as ctrl:
        gemma.controller(structured_output=FieldAdjudicationVerdict, system_prompt="x")
    main_kwargs = ctrl.call_args_list[-1].kwargs
    fallback_kwargs = ctrl.call_args_list[0].kwargs
    assert main_kwargs["provider"] == "ollama" and main_kwargs["temperature"] == 1.0
    assert main_kwargs["loop_guard"] is True and main_kwargs["fallback"] is not None
    assert fallback_kwargs["provider"] == "google" and fallback_kwargs["model_name"] == "gemini-3.5-flash-lite"

    with patch("peptide_extractor.golden_auditor.LLMController") as ctrl:
        AuditJudge().controller(structured_output=FieldAdjudicationVerdict, system_prompt="x")
    assert ctrl.call_count == 1
    assert ctrl.call_args.kwargs["loop_guard"] is False and ctrl.call_args.kwargs["fallback"] is None
    assert ctrl.call_args.kwargs["temperature"] == 0.0
