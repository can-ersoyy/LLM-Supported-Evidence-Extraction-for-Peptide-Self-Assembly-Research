"""Tests for the experiment harness (cache, runtime, spec, scoring, run registry, comparison)."""

import json
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel
from sqlmodel import Session, SQLModel, create_engine

from peptide_extractor.db import ExtractionMode, PeptideEntry
from peptide_extractor.db.extraction_run import ExtractionRun, ExtractionRunStatus
from peptide_extractor.experiments import runner as runner_mod
from peptide_extractor.experiments.compare import format_diff, format_leaderboard
from peptide_extractor.experiments.corpora import guess_corpus_name, resolve_corpus
from peptide_extractor.experiments.runtime import (
    CacheMode,
    ExperimentRuntime,
    LLMCache,
    UsageTracker,
    activate_runtime,
    build_cache_key,
    current_runtime,
    invoke_with_runtime,
)
from peptide_extractor.experiments.scoring import classify_source, score_entries
from peptide_extractor.experiments.spec import BenchmarkSettings, load_spec
from peptide_extractor.golden_benchmark import compare_runs, match_golden_rows
from peptide_extractor.llm import LLMController


class _Out(BaseModel):
    value: int


def _msgs(text="hello", image="A" * 5000):
    return [
        SystemMessage(content="system prompt"),
        HumanMessage(content=[{"type": "text", "text": text}, {"type": "image_url", "image_url": image}]),
    ]


def _key(**kw):
    base = dict(provider="google", model_name="m", temperature=0.0, messages=_msgs(),
                schema=_Out, sample_index=0)
    base.update(kw)
    return build_cache_key(**base)


# --------------------------------------------------------------------------------------
# Cache key & cache
# --------------------------------------------------------------------------------------


def test_cache_key_is_content_addressed():
    assert _key() == _key()
    assert _key(messages=_msgs(text="changed prompt")) != _key()
    assert _key(messages=_msgs(image="B" * 5000)) != _key()
    assert _key(sample_index=1) != _key()
    assert _key(model_name="other") != _key()


def test_cache_key_model_options_only_count_when_set():
    # No options / empty options -> same key as before the field existed (old cache stays valid).
    assert _key(model_options=None) == _key() == _key(model_options={})
    assert _key(model_options={"reasoning": False}) != _key()
    assert _key(model_options={"reasoning": False}) != _key(model_options={"reasoning": True})


def test_llm_cache_roundtrip(tmp_path):
    cache = LLMCache(tmp_path / "c.sqlite")
    assert cache.get("k") is None
    cache.put("k", {"kind": "dict", "data": {"value": 1}}, {"input_tokens": 3})
    value, usage = cache.get("k")
    assert value["data"] == {"value": 1} and usage["input_tokens"] == 3
    assert len(cache) == 1
    cache.close()


def _invoke_counter(result):
    calls = []

    def invoke(config):
        calls.append(config)
        return result

    return invoke, calls


def _run_invoke(invoke, messages=None):
    return invoke_with_runtime(
        invoke, stage="figure", provider="google", model_name="m", temperature=0.0,
        messages=messages or _msgs(), schema=_Out,
    )


def test_invoke_without_runtime_passes_through():
    invoke, calls = _invoke_counter(_Out(value=1))
    assert current_runtime() is None
    assert _run_invoke(invoke) == _Out(value=1)
    assert calls == [None]


def test_invoke_cache_hit_miss_refresh_and_usage(tmp_path):
    cache = LLMCache(tmp_path / "c.sqlite")
    invoke, calls = _invoke_counter(_Out(value=7))

    rt = ExperimentRuntime(cache=cache, usage=UsageTracker())
    with activate_runtime(rt):
        assert _run_invoke(invoke) == _Out(value=7)  # miss -> real call
        assert _run_invoke(invoke) == {"value": 7}  # hit -> cached dict
    assert len(calls) == 1
    stage = rt.usage.to_dict()["figure"]
    assert stage["calls"] == 2 and stage["cache_hits"] == 1

    # A different repeat (sample_index) is a different sample -> miss.
    with activate_runtime(ExperimentRuntime(cache=cache, sample_index=1)):
        _run_invoke(invoke)
    assert len(calls) == 2

    # REFRESH ignores hits; OFF never touches the cache.
    with activate_runtime(ExperimentRuntime(cache=cache, cache_mode=CacheMode.REFRESH)):
        _run_invoke(invoke)
    with activate_runtime(ExperimentRuntime(cache=cache, cache_mode=CacheMode.OFF)):
        _run_invoke(invoke)
    assert len(calls) == 4
    cache.close()


def test_runtime_cannot_nest(tmp_path):
    with activate_runtime(ExperimentRuntime(cache=None)):
        with pytest.raises(RuntimeError):
            with activate_runtime(ExperimentRuntime(cache=None)):
                pass
    assert current_runtime() is None


def _controller(stage="figure"):
    ctrl = LLMController.__new__(LLMController)
    ctrl.provider = "google"
    ctrl.model_name = "m"
    ctrl.temperature = 0.0
    ctrl.system_prompt = "sys"
    ctrl.structured_output = _Out
    ctrl.stream = False
    ctrl.stage = stage
    ctrl.structured_llm = MagicMock()
    ctrl.structured_llm.invoke.return_value = {"value": 3}
    return ctrl


def test_llm_controller_unchanged_outside_runtime():
    ctrl = _controller()
    assert ctrl.extract_peptides("text", stream=False) == _Out(value=3)
    args, kwargs = ctrl.structured_llm.invoke.call_args
    assert len(args) == 1 and kwargs == {}


def test_llm_controller_uses_cache_inside_runtime(tmp_path):
    ctrl = _controller()
    cache = LLMCache(tmp_path / "c.sqlite")
    rt = ExperimentRuntime(cache=cache)
    with activate_runtime(rt):
        assert ctrl.extract_peptides("text", stream=False) == _Out(value=3)
        assert ctrl.extract_peptides("text", stream=False) == _Out(value=3)
        ctrl.extract_peptides("other text", stream=False)
    assert ctrl.structured_llm.invoke.call_count == 2
    assert rt.usage.to_dict()["figure"]["cache_hits"] == 1
    cache.close()


# --------------------------------------------------------------------------------------
# Spec & corpora
# --------------------------------------------------------------------------------------


def test_spec_inheritance_and_hash(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "name: base\nhypothesis: h\nrepeats: 3\nextraction:\n  model_name: m\n  agentic: true\n"
        "  agentic_config:\n    enable_reviewer: true\n    max_refinement_rounds: 2\n"
    )
    (tmp_path / "child.yaml").write_text(
        "name: child\nbase: base\nextraction:\n  agentic_config:\n    enable_reviewer: false\n"
    )
    base = load_spec(tmp_path / "base.yaml")
    child = load_spec(tmp_path / "child.yaml")
    assert child.repeats == 3 and child.hypothesis is None
    assert child.extraction["agentic_config"] == {"enable_reviewer": False, "max_refinement_rounds": 2}
    assert child.spec_hash != base.spec_hash

    # Descriptive fields do not change the hash; scoring settings do.
    (tmp_path / "renamed.yaml").write_text(
        (tmp_path / "base.yaml").read_text().replace("name: base", "name: renamed").replace("repeats: 3", "repeats: 1")
    )
    assert load_spec(tmp_path / "renamed.yaml").spec_hash == base.spec_hash
    assert load_spec(tmp_path / "base.yaml", {"corpus": "smoke2"}).spec_hash != base.spec_hash


def test_spec_base_found_in_other_subfolder(tmp_path):
    root = tmp_path / "experiments"
    (root / "presets").mkdir(parents=True)
    (root / "history" / "a").mkdir(parents=True)
    (root / "presets" / "ref.yaml").write_text("name: ref\nextraction:\n  model_name: m\n")
    (root / "history" / "a" / "child.yaml").write_text(
        "name: child\nbase: ref\nextraction:\n  agentic: true\n"
    )
    (root / "history" / "a" / "rel.yaml").write_text("name: rel\nbase: ../../presets/ref\n")
    child = load_spec(root / "history" / "a" / "child.yaml")
    assert child.extraction == {"model_name": "m", "agentic": True}
    assert load_spec(root / "history" / "a" / "rel.yaml").extraction == {"model_name": "m"}

    (root / "history" / "ref.yaml").write_text("name: ref2\n")  # same file name twice
    with pytest.raises(ValueError, match="ambiguous"):
        load_spec(root / "history" / "a" / "child.yaml")
    with pytest.raises(FileNotFoundError):
        (root / "history" / "a" / "missing.yaml").write_text("name: x\nbase: nope\n")
        load_spec(root / "history" / "a" / "missing.yaml")


def test_repo_specs_all_load():
    """Every spec under experiments/ resolves its base chain (catches moved/renamed bases)."""
    from peptide_extractor.experiments.runner import EXPERIMENTS_DIR

    specs = [p for p in EXPERIMENTS_DIR.rglob("*.yaml") if p.name not in {"prices.yaml", "legacy_runs.yaml", "methods.yaml", "audits.yaml"} and "judges" not in p.parts]
    assert specs
    for p in specs:
        load_spec(p)


def test_spec_rejects_unknown_fields(tmp_path):
    (tmp_path / "bad.yaml").write_text("name: x\nbenchmark:\n  typo_field: 1\n")
    with pytest.raises(Exception):
        load_spec(tmp_path / "bad.yaml")


def test_corpora():
    assert len(resolve_corpus("dev10")) == 10
    assert resolve_corpus("1,2") == ("1", "2")
    assert guess_corpus_name(list(resolve_corpus("smoke2"))) == "smoke2"
    with pytest.raises(KeyError):
        resolve_corpus("nope")


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def _entry(**kwargs) -> PeptideEntry:
    defaults = dict(pmid="1", sequence="FFKK", length=4, extraction_mode=ExtractionMode.MANUAL)
    defaults.update(kwargs)
    return PeptideEntry(**defaults)


def test_classify_source():
    assert classify_source(json.dumps({"type": "[fig-2]", "sequence": "[table-0]"})) == "figure"
    assert classify_source(json.dumps({"sequence": "[table-0]"})) == "table"
    assert classify_source(json.dumps({"ph": "[sec-1/p-0/s-2]"})) == "prose"
    assert classify_source(json.dumps({"type": "stable hydrogel at pH 7"})) == "unknown"
    assert classify_source(json.dumps({"type": "configured at RT"})) == "unknown"
    assert classify_source(json.dumps({"type": "abstract"})) == "prose"
    assert classify_source(None) == "unknown"


def _golden_fixture():
    manual = [
        _entry(id=1, type="fiber", peptide_concentration=1.0, solution="H2O"),
        _entry(id=2, type="none", peptide_concentration=0.1, solution="H2O"),
        _entry(id=3, sequence="AAAA", type="hydrogel", peptide_concentration=5.0, solution="PBS"),
    ]
    llm = [
        _entry(id=10, type="fiber", peptide_concentration=1.0, solution="H2O",
               extraction_mode=ExtractionMode.LLM, evidence_span=json.dumps({"type": "[table-0]"})),
        _entry(id=11, type="none", peptide_concentration=0.1, solution="H2O",
               extraction_mode=ExtractionMode.LLM, evidence_span=json.dumps({"type": "[fig-1]"})),
        _entry(id=12, sequence="WWWW", type="tube", extraction_mode=ExtractionMode.LLM),
    ]
    return manual, llm


def test_match_golden_rows_agrees_with_compare_runs():
    manual, llm = _golden_fixture()
    rep = compare_runs(manual, llm)
    match = match_golden_rows(manual, llm)
    assert len(match.pairs) == rep.matched_condition_pairs == 2
    assert len(match.unmatched_manual) == rep.unmatched_manual_rows == 1


def test_score_entries_rows_and_sources():
    manual, llm = _golden_fixture()
    score = score_entries(manual, llm, BenchmarkSettings())
    by_status = {}
    for r in score.rows:
        by_status.setdefault(r["status"], []).append(r)
    assert {r["manual_id"] for r in by_status["matched"]} == {1, 2}
    assert [r["manual_id"] for r in by_status["missed"]] == [3]
    assert [r["llm_id"] for r in by_status["llm_only"]] == [12]
    m = score.metrics
    assert m["recall_from_table"] == pytest.approx(1 / 3)
    assert m["recall_from_figure"] == pytest.approx(1 / 3)
    assert m["precision_figure"] == 1.0
    assert m["none_recall"] == 1.0 and m["assembling_recall"] == 0.5
    assert len(score.per_pmid) == 1


# --------------------------------------------------------------------------------------
# Registry, leaderboard, diff
# --------------------------------------------------------------------------------------


@pytest.fixture
def session(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'db.sqlite'}")
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr(runner_mod, "OUTPUT_ROOT", tmp_path / "out")
    with Session(engine) as s:
        yield s


def _register(session, name, rid, rep, metrics, rows):
    run = ExtractionRun(
        run_identifier=rid, experiment_name=name, repeat_index=rep, corpus="dev10",
        pmids_json=json.dumps(["1", "2"]), status=ExtractionRunStatus.DONE,
        spec_json=json.dumps({"benchmark": BenchmarkSettings().model_dump()}),
        metrics_json=json.dumps(metrics), tokens_in=1000, tokens_out=100, cost_usd=0.02,
    )
    session.add(run)
    session.commit()
    out = runner_mod.run_output_dir(run)
    runner_mod._write_csv(out / "rows.csv", rows)
    runner_mod._write_csv(out / "per_pmid.csv", [{"pmid": "1", "condition_f1": metrics["condition_f1"]}])


def _rows(matched_ids):
    return [
        {"manual_id": mid, "pmid": "1", "sequence": "FF", "status": "matched" if mid in matched_ids else "missed",
         "is_none": mid == 2, "llm_source": "figure" if mid in matched_ids else ""}
        for mid in (1, 2)
    ]


def test_leaderboard_and_diff(session):
    _register(session, "base", 100, 0, {"condition_f1": 0.50, "none_recall": 0.40}, _rows({1}))
    _register(session, "base", 101, 1, {"condition_f1": 0.54, "none_recall": 0.42}, _rows({1}))
    _register(session, "new", 200, 0, {"condition_f1": 0.53, "none_recall": 0.80}, _rows({1, 2}))
    _register(session, "new", 201, 1, {"condition_f1": 0.55, "none_recall": 0.78}, _rows({1, 2}))

    board = format_leaderboard(session)
    assert "base" in board and "new" in board and "52.0 (50.0–54.0)" in board

    diff = format_diff(session, "base", "new", show_rows=True)
    lines = {ln.split("  ")[0]: ln for ln in diff.splitlines()}
    assert "~noise" in lines["Condition F1"]
    assert "better" in lines["None R"]
    assert "Golden rows gained (1): 1 none via figure" in diff
    assert "Golden rows lost   (0)" in diff

    csv_path = runner_mod.export_results_csv(session, runner_mod.OUTPUT_ROOT / "results.csv")
    csv_lines = csv_path.read_text().strip().splitlines()
    assert len(csv_lines) == 5
    assert "scored_pmids" in csv_lines[0] and "adj_scored_pmids" in csv_lines[0]


def test_diff_warns_on_scope_mismatch_and_uses_nonnull_repeat_count(session):
    _register(session, "tight", 100, 0, {"condition_f1": 0.50, "adj_condition_f1": 0.60, "scored_pmids": 10, "covered_pmids": 10, "adj_scored_pmids": 10}, _rows({1}))
    _register(session, "tight", 101, 1, {"condition_f1": 0.51, "scored_pmids": 10, "covered_pmids": 10}, _rows({1}))
    _register(session, "single", 200, 0, {"condition_f1": 0.55, "adj_condition_f1": 0.70, "scored_pmids": 10, "covered_pmids": 9, "adj_scored_pmids": 8}, _rows({1, 2}))

    board = format_leaderboard(session)
    # Only 1 of 2 repeats of "tight" has adj_condition_f1, so no fake (60.0–60.0) range.
    assert "60.0–60.0" not in board

    diff = format_diff(session, "tight", "single")
    assert "WARNING: covered_pmids differs" in diff
    assert "WARNING: adj_scored_pmids differs" in diff
    assert "covers 9/10 scored PMIDs" in diff
    assert "adj_scored_pmids=8 < scored_pmids=10" in diff
    # Comparing n=2 vs n=1 should not claim "better" beyond noise.
    f1_line = next(ln for ln in diff.splitlines() if ln.startswith("Condition F1"))
    assert "better" not in f1_line and "worse" not in f1_line


def test_score_entries_companion_metrics_and_partial_pm_warning(session):
    manual = [
        _entry(id=1, pmid="1", sequence="FF", type="fiber", n_terminal="Fmoc", detection_method="TEM"),
        _entry(id=2, pmid="2", sequence="GG", type="fiber", detection_method="TEM"),
    ]
    llm = [
        _entry(
            id=10, pmid="1", sequence="FF", type="fiber", n_terminal="Free",
            peptide_concentration=1000.0, detection_method="TEM, SEM, AFM, CD",
            extraction_mode=ExtractionMode.LLM,
        ),
    ]
    score = score_entries(manual, llm, BenchmarkSettings(apply_assumptions=False))
    m = score.metrics
    assert m["condition_f1"] == pytest.approx(2 / 3)
    assert m["strict_condition_f1"] == 0.0
    assert m["pm_covered_ratio"] == pytest.approx(0.5)
    assert m["pm_num_fields_evaluated"] == 0
    assert m["field_norm_acc_detection_method"] == 1.0
    assert m["field_jaccard_detection_method"] == pytest.approx(0.25)

    _register(session, "partial_pm", 300, 0, {"condition_f1": 0.5, "pm_num_fields_evaluated": 2}, _rows({1}))
    _register(session, "full_pm", 400, 0, {"condition_f1": 0.5, "pm_num_fields_evaluated": 4}, _rows({1}))
    diff = format_diff(session, "partial_pm", "full_pm")
    assert "evaluates only 2/4 PeptideMiner numeric fields" in diff


def test_estimate_cost():
    usage = {"figure": {"calls": 2, "input_tokens": 1_000_000, "output_tokens": 500_000, "models": ["m"]}}
    assert runner_mod.estimate_cost(usage, {"m": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}) == 2.0
    assert runner_mod.estimate_cost(usage, {}) is None


def test_cached_text_only_inside_runtime(tmp_path):
    from peptide_extractor.experiments.runtime import (
        CacheMode,
        ExperimentRuntime,
        LLMCache,
        activate_runtime,
        cached_text,
        live_call_count,
    )

    calls = []

    def compute():
        calls.append(1)
        return "<TEI/>"

    assert cached_text("grobid_tei", {"pdf": "a"}, compute) == "<TEI/>"
    assert live_call_count() is None
    cache = LLMCache(tmp_path / "c.sqlite")
    with activate_runtime(ExperimentRuntime(cache=cache)):
        cached_text("grobid_tei", {"pdf": "a"}, compute)
        cached_text("grobid_tei", {"pdf": "a"}, compute)
        assert live_call_count() == 0
    with activate_runtime(ExperimentRuntime(cache=cache, cache_mode=CacheMode.REFRESH)):
        cached_text("grobid_tei", {"pdf": "a"}, compute)
    assert len(calls) == 3  # outside, first miss, refresh; the second read was a hit


# --------------------------------------------------------------------------------------
# Preflight: golden data available?
# --------------------------------------------------------------------------------------


def test_golden_preflight(session, tmp_path, monkeypatch):
    from peptide_extractor.db.paper_content import PaperContent
    from peptide_extractor.db.paper_metadata import DatasetSubset, PaperMetadata, PaperStatus
    from peptide_extractor.experiments import preflight
    from peptide_extractor.experiments.preflight import GoldenDataMissing, check_golden_data

    monkeypatch.setattr(preflight, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(preflight, "azure_configured", lambda: False)

    # Empty database (fresh install): every PMID is reported, with instructions.
    with pytest.raises(GoldenDataMissing) as err:
        check_golden_data(session, ["11", "22"], "smoke2")
    msg = str(err.value)
    assert "paper not in the database: 2/2 PMIDs (11, 22)" in msg
    assert "no golden rows to score against: 2/2" in msg
    assert "git submodule update --init" in msg and "run_pipeline" in msg

    for i, pmid in ((1, "11"), (2, "22")):
        session.add(PaperMetadata(id=i, pmid=pmid, title=f"P{i}", is_open_access=True, status=PaperStatus.USABLE,
                                  dataset_subset=DatasetSubset.GOLDEN_BENCHMARK))
        session.add(_entry(pmid=pmid, paper_id=i))
    session.add(PaperContent(paper_id=1, format="xml", source="pmc",
                             blob_url="https://acct.blob.core.windows.net/papers/xml/ncbi/PMC1.xml.gz"))
    session.commit()

    problems = preflight.find_golden_data_problems(session, ["11", "22"])
    assert problems == [
        "no full text fetched: 1/2 PMIDs (22)",
        f"full text neither in {tmp_path / 'cache'} nor reachable (Azure not configured): 1/2 PMIDs (11)",
    ]

    # Paper 1's file in the local cache, paper 2 fetched as a local-only blob name: ready.
    (tmp_path / "cache" / "xml" / "ncbi").mkdir(parents=True)
    (tmp_path / "cache" / "xml" / "ncbi" / "PMC1.xml.gz").write_text("<a/>")
    (tmp_path / "cache" / "xml" / "ncbi" / "PMC2.xml.gz").write_text("<a/>")
    session.add(PaperContent(paper_id=2, format="xml", source="pmc", blob_url="xml/ncbi/PMC2.xml.gz"))
    session.commit()
    check_golden_data(session, ["11", "22"], "smoke2")  # no exception

    # A paper whose only full text is marked broken is reported as such.
    session.add(PaperMetadata(id=3, pmid="33", title="P3", is_open_access=True, status=PaperStatus.USABLE,
                              dataset_subset=DatasetSubset.GOLDEN_BENCHMARK))
    session.add(_entry(pmid="33", paper_id=3))
    session.add(PaperContent(paper_id=3, format="pdf", source="openalex", blob_url="pdf/p3.pdf",
                             is_broken=True, broken_reason="html page, not a PDF"))
    session.commit()
    assert preflight.find_golden_data_problems(session, ["11", "22", "33"]) == [
        "full text marked broken (paper_content.is_broken), none usable: 1/3 PMIDs (33)",
    ]


def test_cost_by_phase_splits_extraction_and_audit():
    """Audit stages are recorded as 'audit:<stage>' and must be priced separately."""
    from peptide_extractor.experiments.runner import cost_by_phase

    prices = {"m": {"input_per_mtok": 1.0, "output_per_mtok": 10.0}}
    usage = {
        "extract": {"calls": 2, "models": ["m"], "input_tokens": 1_000_000, "output_tokens": 0},
        "audit:adjudicate": {"calls": 5, "models": ["m"], "input_tokens": 0, "output_tokens": 100_000},
    }
    out = cost_by_phase(usage, prices)
    assert out["extraction"] == pytest.approx(1.0)
    assert out["audit"] == pytest.approx(1.0)
    # A run that was never audited reports no audit cost at all.
    assert cost_by_phase({"extract": usage["extract"]}, prices)["audit"] is None


def test_audit_pmids_subset():
    run = ["3", "1", "2"]
    assert runner_mod.audit_pmids(run, None) == ["3", "1", "2"]
    assert runner_mod.audit_pmids(run, ["2", "3"]) == ["3", "2"]
    assert runner_mod.audit_pmids(None, ["2", "1"]) == ["1", "2"]
    with pytest.raises(ValueError, match="9"):
        runner_mod.audit_pmids(run, ["1", "9"])


def test_audit_cli_corpus_limits_papers(session, monkeypatch):
    import contextlib

    from click.testing import CliRunner

    from peptide_extractor.experiments import cli as exp_cli
    from peptide_extractor.experiments.corpora import CORPORA

    _register(session, "base", 100, 0, {"condition_f1": 0.5}, _rows({1}))
    monkeypatch.setattr("peptide_extractor.db.database.init_db", lambda: None)
    monkeypatch.setattr("peptide_extractor.db.database.get_session_context",
                        lambda: contextlib.nullcontext(session))
    calls = []
    monkeypatch.setattr(runner_mod, "audit_run", lambda rid, **kw: calls.append((rid, kw)))
    res = CliRunner().invoke(exp_cli.experiment, ["audit", "base", "--corpus", "pm_test20", "--max-unmatched", "0"])
    assert res.exit_code == 0, res.output
    assert calls == [(100, calls[0][1])]
    assert calls[0][1]["pmids"] == CORPORA["pm_test20"]
    assert calls[0][1]["max_unmatched_per_pmid"] is None
