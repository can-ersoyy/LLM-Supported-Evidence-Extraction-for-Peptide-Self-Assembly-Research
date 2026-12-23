"""Regression tests for failure modes that used to break or corrupt whole pipeline steps."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import click
import pytest
import yaml
from sqlmodel import Session, SQLModel, create_engine, select

from peptide_extractor.agentic import (
    AgenticExtractionConfig,
    EntityRegistryResult,
    ExtractionOrchestrator,
)
from peptide_extractor.extraction import (
    CompactTableCondition,
    CompactTableRow,
    TableExtractionResult,
)
from peptide_extractor.db.paper_content import PaperContent
from peptide_extractor.db.paper_metadata import DatasetSubset, PaperMetadata, PaperStatus
from peptide_extractor.db.paper_relevance import PaperRelevance
from peptide_extractor.db.peptide_entry import PeptideAssemblyType, PeptideExtractionResult
from peptide_extractor.pipeline import deduplicate_by_doi, remove_empty_abstract_title_papers
from peptide_extractor.providers import NCBIProvider, OpenAlexProvider
from peptide_extractor.relevance import bulk_screen_papers
from peptide_extractor.schemas import BulkRelevanceResults


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _paper(title="T", doi=None, abstract="A", subset=DatasetSubset.SCRAPED, **kw):
    return PaperMetadata(title=title, doi=doi, abstract=abstract, dataset_subset=subset, is_open_access=True, **kw)


# --------------------------------------------------------------------------- DB cleanups


def test_deduplicate_keeps_golden_and_papers_with_dependent_rows(session):
    scraped_first = _paper("scraped first", doi="10.1/x")
    golden_dup = _paper("golden", doi="10.1/x", subset=DatasetSubset.GOLDEN_BENCHMARK)
    with_content = _paper("has content", doi="10.1/y")
    plain_first = _paper("plain", doi="10.1/y")
    golden_no_doi = _paper("golden without doi", subset=DatasetSubset.GOLDEN_BENCHMARK)
    scraped_no_doi = _paper("scraped without doi")
    session.add_all([scraped_first, plain_first, golden_dup, with_content, golden_no_doi, scraped_no_doi])
    session.commit()
    session.add(PaperContent(paper_id=with_content.id, format="xml", blob_url="xml/y.xml.gz"))
    session.commit()

    deleted = deduplicate_by_doi(session=session)

    titles = {p.title for p in session.exec(select(PaperMetadata)).all()}
    assert titles == {"golden", "has content", "golden without doi"}
    assert deleted == 3


def test_deduplicate_keeps_oldest_when_none_is_protected(session):
    session.add_all([_paper("old", doi="10.1/z"), _paper("new", doi="10.1/z")])
    session.commit()
    assert deduplicate_by_doi(session=session) == 1
    assert [p.title for p in session.exec(select(PaperMetadata)).all()] == ["old"]


def test_remove_empty_skips_golden_and_referenced_and_handles_null(session):
    empty_scraped = _paper("empty", abstract="")
    null_scraped = _paper("null", abstract=None)
    golden = _paper("golden", abstract="", subset=DatasetSubset.GOLDEN_BENCHMARK)
    screened = _paper("screened", abstract="")
    both_empty = _paper("", abstract="")
    session.add_all([empty_scraped, null_scraped, golden, screened, both_empty])
    session.commit()
    session.add(PaperRelevance(paper_id=screened.id, is_relevant=True, confidence=0.9, provider="p", model_name="m"))
    session.commit()

    removed = remove_empty_abstract_title_papers(session=session)

    assert removed == 3  # empty, null, both_empty (counted once)
    assert {p.title for p in session.exec(select(PaperMetadata)).all()} == {"golden", "screened"}


# --------------------------------------------------------------------------- relevance


def _bulk_result(*pairs):
    return BulkRelevanceResults.model_validate(
        {
            "results": [
                {
                    "paper_id": pid,
                    "relevance": {
                        "detected_clues": [],
                        "explanation": "x",
                        "is_relevant": rel,
                        "confidence": 0.9,
                    },
                }
                for pid, rel in pairs
            ]
        }
    )


def test_bulk_relevance_ignores_foreign_ids_and_keeps_golden_status(session):
    scraped = _paper("scraped", status=PaperStatus.NOT_PROCESSED)
    golden = _paper("golden", status=PaperStatus.USABLE, subset=DatasetSubset.GOLDEN_BENCHMARK)
    outsider = _paper("not in batch", status=PaperStatus.USABLE)
    session.add_all([scraped, golden, outsider])
    session.commit()

    classifier = MagicMock()
    classifier.bulk_classify_paper.return_value = _bulk_result(
        (scraped.id, False), (golden.id, False), (outsider.id, False)
    )
    results, failed = bulk_screen_papers(
        batch_size=10,
        classifier=classifier,
        session=session,
        delay_seconds=0,
        id=[scraped.id, golden.id],
    )

    assert failed == []
    assert {pid for pid, _ in results} == {scraped.id, golden.id}
    session.refresh(scraped), session.refresh(golden), session.refresh(outsider)
    assert scraped.status == PaperStatus.DISCARD
    assert golden.status == PaperStatus.USABLE  # verdict recorded, curated status kept
    assert outsider.status == PaperStatus.USABLE  # hallucinated ID did not touch it
    assert len(session.exec(select(PaperRelevance)).all()) == 2


def test_bulk_relevance_batch_size_none_does_not_crash(session):
    session.add(_paper("p", status=PaperStatus.NOT_PROCESSED))
    session.commit()
    classifier = MagicMock()
    classifier.bulk_classify_paper.return_value = _bulk_result()
    _, failed = bulk_screen_papers(batch_size=None, classifier=classifier, session=session, delay_seconds=0)
    assert len(failed) == 1  # omitted by the model -> failed, but no TypeError


# --------------------------------------------------------------------------- retrieval


def test_pmc_search_converts_pmcids_with_keyword_arguments():
    provider = NCBIProvider(api_key="key", batch_size=2)

    def fake_get(url, params=None, timeout=None, **_):
        assert timeout is not None
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "esearch" in url:
            resp.content = json.dumps({"esearchresult": {"count": "2", "idlist": ["111", "222"]}}).encode()
        else:
            resp.content = b"<PubmedArticleSet><PubmedArticle/></PubmedArticleSet>"
        return resp

    with (
        patch("peptide_extractor.providers.requests.get", side_effect=fake_get),
        patch("peptide_extractor.providers.time.sleep"),
        patch("peptide_extractor.providers.save_raw_provider_record"),
        patch(
            "peptide_extractor.providers.convert_pmc_to_pmid_batch",
            return_value={"PMC111": {"pmid": "9"}, "PMC222": {"pmid": None}},
        ) as conv,
    ):
        records = provider.search_by_query("q", db="pmc")

    kwargs = conv.call_args.kwargs
    assert kwargs["pmc_ids"] == ["PMC111", "PMC222"]
    assert kwargs["api_key"] == "key"
    assert len(records) == 1


def test_parse_xml_title_fallback_finds_text_only_title():
    provider = NCBIProvider()
    parsed = provider._parse_xml("<Article><ArticleTitle>Plain title</ArticleTitle></Article>")
    assert parsed["title"] == "Plain title"


def _resp(content=b"", json_data=None, content_type="application/pdf"):
    r = MagicMock()
    r.raise_for_status.return_value = None
    r.content = content
    r.headers = {"Content-Type": content_type}
    r.json.return_value = json_data
    return r


@pytest.mark.parametrize(
    "work, pdf_response",
    [
        ({"primary_location": None}, None),
        ({"primary_location": {"pdf_url": "https://x/p.pdf"}}, _resp(b"<html>login</html>", content_type="text/html")),
    ],
)
def test_openalex_fetch_returns_none_for_missing_location_or_non_pdf(work, pdf_response):
    provider = OpenAlexProvider(api_key=None)
    paper = _paper(doi="10.1/abc", id=5)
    responses = [_resp(json_data=work)] + ([pdf_response] if pdf_response else [])
    with (
        patch("peptide_extractor.providers.requests.get", side_effect=responses),
        patch("peptide_extractor.providers.upload_pdf") as upload,
    ):
        assert provider.fetch(paper) is None
    upload.assert_not_called()


def test_openalex_fetch_without_doi_is_skipped():
    with patch("peptide_extractor.providers.requests.get") as get:
        assert OpenAlexProvider(api_key=None).fetch(_paper(doi=None, id=1)) is None
    get.assert_not_called()


def test_xml_fetch_uses_pmcid_when_doi_missing():
    provider = NCBIProvider(api_key="k")
    paper = _paper(doi=None, id=7, pmcid="PMC77")
    xml = (
        b"<pmc-articleset><article><front><article-meta>"
        b"<article-id pub-id-type='pmcid'>PMC77</article-id></article-meta></front>"
        b"<body><p>x</p></body></article></pmc-articleset>"
    )
    with (
        patch("peptide_extractor.providers.requests.get", return_value=_resp(xml)),
        patch("peptide_extractor.providers.time.sleep"),
        patch("peptide_extractor.providers.upload_xml", return_value="url") as upload,
    ):
        contents, ok, _ = provider.fetch([paper])
    assert ok == [7]
    assert upload.call_args.kwargs["doi"] == "PMC77"


# --------------------------------------------------------------------------- agentic extraction

_TABLE_BLOCKS = [
    {"type": "text", "text": "[sec-1/table-0] Table 1.\n\t>>> [TABLE IMAGE ATTACHED: sec-1/table-0] <<<"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,TBL"}},
]


def _table_mock():
    table_mock = MagicMock()
    table_mock.run.return_value = TableExtractionResult(
        rows=[
            CompactTableRow(
                sequence="FF",
                conditions=[CompactTableCondition(type=PeptideAssemblyType.ORGANOGEL, solution="toluene")],
            )
        ]
    )
    return table_mock


def _run_orchestrator(scout_mock, prose_mock, blocks=_TABLE_BLOCKS, **cfg):
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout_mock),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=_table_mock()),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose_mock),
    ):
        return ExtractionOrchestrator(AgenticExtractionConfig(enable_reviewer=False, **cfg)).run_with_trace(blocks)


def test_scout_and_prose_failures_keep_table_entries():
    scout = MagicMock()
    scout.run.side_effect = RuntimeError("503 overloaded")
    prose = MagicMock()
    prose.run.side_effect = RuntimeError("loop")

    trace = _run_orchestrator(scout, prose)

    assert [e.sequence for e in trace.result.entries] == ["FF"]
    assert [err.split(":")[0] for err in trace.stage_errors] == ["entity_scout", "prose"]


def test_prose_failure_without_any_other_entries_fails_the_paper():
    scout = MagicMock()
    scout.run.return_value = EntityRegistryResult(peptides=[])
    prose = MagicMock()
    prose.run.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        _run_orchestrator(scout, prose, blocks=[{"type": "text", "text": "Only prose."}])


def test_reviewer_failure_keeps_entries():
    scout = MagicMock()
    scout.run.return_value = EntityRegistryResult(peptides=[])
    prose = MagicMock()
    prose.run.return_value = PeptideExtractionResult(entries=[])
    reviewer = MagicMock()
    reviewer.run.side_effect = RuntimeError("reviewer down")
    with (
        patch("peptide_extractor.agentic.orchestrator.EntityScoutAgent", return_value=scout),
        patch("peptide_extractor.agentic.orchestrator.TableExtractorAgent", return_value=_table_mock()),
        patch("peptide_extractor.agentic.orchestrator.ProseExtractorAgent", return_value=prose),
        patch("peptide_extractor.agentic.orchestrator.ReviewerAgent", return_value=reviewer),
    ):
        trace = ExtractionOrchestrator(AgenticExtractionConfig(enable_reviewer=True)).run_with_trace(
            [{"type": "text", "text": "Some prose."}] + _TABLE_BLOCKS
        )
    assert [e.sequence for e in trace.result.entries] == ["FF"]
    assert trace.stage_errors and trace.stage_errors[0].startswith("reviewer_round_0")


# --------------------------------------------------------------------------- CLI config


def test_cli_rejects_unknown_steps(tmp_path):
    from peptide_extractor.cli import load_config

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"steps": ["extraction", "relevence"]}))
    with pytest.raises(click.UsageError, match="relevence"):
        load_config(cfg)


def test_cli_default_selectors():
    from peptide_extractor.cli import _PAPER_SELECTORS, _section, _with_default_selector

    assert _with_default_selector({}, _PAPER_SELECTORS, {"status": "x"}, "s") == {"status": "x"}
    assert _with_default_selector({"id": [1]}, _PAPER_SELECTORS, {"status": "x"}, "s") == {"id": [1]}
    assert _with_default_selector({"limit": 3}, _PAPER_SELECTORS, {"status": "x"}, "s") == {"limit": 3, "status": "x"}
    assert _section({"relevance": None}, "relevance") == {}


# --------------------------------------------------------------------------- second pass


def test_agentic_config_rejects_misspelled_options():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AgenticExtractionConfig(table_split_part=2)


def test_grobid_busy_503_is_retryable_connection_error():
    from peptide_extractor.parsers import GrobidClient

    busy = MagicMock(status_code=503, text="busy")
    with patch("peptide_extractor.parsers.requests.post", return_value=busy):
        with pytest.raises(ConnectionError):
            GrobidClient(base_url="http://g").process_fulltext_document(b"%PDF-1.4")


def test_evaluation_converts_pdf_bytes_to_tei():
    from peptide_extractor.evaluation import prepare_fulltext_for_evaluation

    with patch("peptide_extractor.parsers.pdf_to_tei_xml", return_value="<TEI/>") as conv:
        assert prepare_fulltext_for_evaluation(b"%PDF-1.7 ...") == "<TEI/>"
    conv.assert_called_once()
    assert prepare_fulltext_for_evaluation("<article/>") == "<article/>"
    assert prepare_fulltext_for_evaluation(b"<article/>") == "<article/>"


def test_unreachable_ollama_falls_back_to_other_model():
    import httpx

    from peptide_extractor.llm import LLMController
    from peptide_extractor.schemas import RelevanceResult

    fallback = MagicMock()
    fallback.model_name = "gemini"
    fallback._invoke.return_value = "fallback answer"
    ctrl = LLMController(
        provider="ollama",
        model_name="gemma4:26b",
        structured_output=RelevanceResult,
        llm=MagicMock(),
        loop_guard=True,
        fallback=fallback,
    )
    with patch.object(ctrl, "_guarded_ollama_call", side_effect=httpx.ConnectError("refused")):
        assert ctrl._invoke([]) == "fallback answer"

    # Other errors (e.g. a bad request) are not hidden behind the fallback.
    with patch.object(ctrl, "_guarded_ollama_call", side_effect=ValueError("bad")):
        with pytest.raises(ValueError):
            ctrl._invoke([])


def test_run_peptide_extraction_drops_empty_sequence_entries(session):
    from peptide_extractor.db.peptide_entry import PeptideEntry, PeptideLLMEntry
    from peptide_extractor.pipeline import run_peptide_extraction

    paper = _paper("P", doi="10.1/seq", pmid="99999999", status=PaperStatus.USABLE)
    session.add(paper)
    session.commit()
    session.add(PaperContent(paper_id=paper.id, format="xml", blob_url="xml/p.xml.gz"))
    session.commit()

    fake_result = PeptideExtractionResult(
        entries=[
            PeptideLLMEntry(sequence="FF", type=PeptideAssemblyType.TUBE),
            PeptideLLMEntry(sequence="", type=PeptideAssemblyType.NONE),
            PeptideLLMEntry(sequence="   ", type=PeptideAssemblyType.FIBER),
            PeptideLLMEntry(sequence="KLVFF", type=PeptideAssemblyType.FIBER),
        ]
    )

    with (
        patch.object(PaperContent, "get_content", return_value="<article/>"),
        patch("peptide_extractor.pipeline.extraction_ready_string_from_xml", return_value="FF KLVFF"),
        patch("peptide_extractor.pipeline.run_extraction", return_value=fake_result),
    ):
        failed_ids, run_id = run_peptide_extraction(
            session=session,
            id=paper.id,
            provider="openai",
            model_name="gpt-6-luna",
            save=True,
            delay_seconds=0,
            log_to_file=False,
        )

    assert failed_ids == []
    saved = session.exec(select(PeptideEntry).where(PeptideEntry.run_identifier == run_id)).all()
    assert [e.sequence for e in saved] == ["FF", "KLVFF"]
