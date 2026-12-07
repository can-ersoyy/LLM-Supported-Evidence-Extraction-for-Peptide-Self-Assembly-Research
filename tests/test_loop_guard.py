"""Loop detection on streamed Ollama output + LLMController retry / fallback behaviour."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from pydantic import BaseModel

from peptide_extractor.llm import LLMController
from peptide_extractor.loop_guard import LLMLoopError, count_distinct_sequences, find_repetition_loop


class _Points(BaseModel):
    points: list[dict]


# --------------------------------------------------------------------------------------
# find_repetition_loop
# --------------------------------------------------------------------------------------


def test_detects_counting_loop_seen_with_gemma4():
    # Observed on 18052148 fig-1 (figure_derender): empty points with an incrementing state.
    text = '{"points": [' + ", ".join(f'{{"state": "{i}", "x": "", "y": ""}}' for i in range(1, 60))
    assert find_repetition_loop(text) is not None


def test_detects_identical_repetition_and_whitespace():
    assert find_repetition_loop('{"rows": [' + '{"sequence": "FF", "type": "fiber"}, ' * 10)
    assert find_repetition_loop('{"rows": [' + "\n " * 300)


def test_real_table_output_is_not_a_loop():
    solvents = ["Hexane", "EtOAc", "CHCl3", "CH2Cl2", "Acetone", "CH3CN", "EtOH", "MeOH", "Toluene"]
    rows = [
        {"sequence": seq, "conditions": [{"solution": s, "type": t} for s in solvents for t in ("none",)]}
        for seq in ("SAA", "FAA", "QAA", "SVG", "FVG", "QVG")
    ]
    assert find_repetition_loop(json.dumps({"rows": rows})) is None


def test_short_numeric_series_is_not_a_loop():
    # A plotted series where only the numbers change stays below the 40x counter rule.
    pts = ", ".join(f'{{"x": "{i * 0.5}", "y": "{20 + i}", "state": "gel"}}' for i in range(30))
    assert find_repetition_loop('{"points": [' + pts) is None


# --------------------------------------------------------------------------------------
# LLMController guarded Ollama call
# --------------------------------------------------------------------------------------


class _FakeOllama:
    """Stands in for ChatOllama: streams scripted outputs, one per seed."""

    def __init__(self, outputs_by_seed: dict[int, str], seed: int | None = None, log: list | None = None):
        self.outputs_by_seed = outputs_by_seed
        self.seed = seed
        self.model = "fake-vl"
        self.log = log if log is not None else []

    def with_structured_output(self, *args, **kwargs):
        return self

    def model_copy(self, update):
        return _FakeOllama(self.outputs_by_seed, update.get("seed"), self.log)

    def stream(self, messages, config=None, format=None):
        self.log.append(self.seed)
        assert format == _Points.model_json_schema()
        text = self.outputs_by_seed[self.seed or 0]
        for i in range(0, len(text), 50):
            yield AIMessageChunk(content=text[i : i + 50])


_LOOP = '{"points": [' + ", ".join(f'{{"state": "{i}", "x": "", "y": ""}}' for i in range(1, 400)) + "]}"
_GOOD = '{"points": [{"x": "1", "y": "2"}]}'


def _controller(outputs, fallback=None, log=None):
    return LLMController(
        provider="ollama",
        model_name="fake-vl",
        llm=_FakeOllama(outputs, log=log),
        structured_output=_Points,
        loop_guard=True,
        fallback=fallback,
    )


def test_clean_output_is_parsed_without_retry():
    log: list = []
    res = _controller({0: _GOOD}, log=log)._invoke([HumanMessage(content="x")])
    assert res == _Points(points=[{"x": "1", "y": "2"}]) and log == [None]


def test_loop_is_retried_with_new_seed():
    log: list = []
    res = _controller({0: _LOOP, 1001: _GOOD}, log=log)._invoke([HumanMessage(content="x")])
    assert res.points == [{"x": "1", "y": "2"}]
    assert log == [None, 1001]


def test_second_loop_falls_back_or_raises():
    class _Fallback:
        model_name = "gemini"

        def _invoke(self, messages, callbacks=None):
            return _Points(points=[{"from": "fallback"}])

    res = _controller({0: _LOOP, 1001: _LOOP}, fallback=_Fallback())._invoke([HumanMessage(content="x")])
    assert res.points == [{"from": "fallback"}]

    with pytest.raises(LLMLoopError):
        _controller({0: _LOOP, 1001: _LOOP})._invoke([HumanMessage(content="x")])


def test_detects_repeated_long_prose_entry():
    # Observed on 28767108 prose (gemma4): one ~570-char entry repeated until num_predict.
    entry = (
        '{"sequence": "FFH", "n_terminal": "Free", "c_terminal": "Free", "peptide_concentration": null, '
        '"solution": "phosphate buffer/ethyl acetate", "volume_ratio": [7, 3], "detection_method": ["CLSM", "SEM"], '
        '"preparation_protocol": null, "evidence_span": {"sequence": "[sec-3/p-2/s-4]", "n_terminal": "[sec-3/p-2/s-4]", '
        '"c_terminal": "[sec-3/p-2/s-4]", "solution": "[sec-3/p-2/s-4]", "incubation_period": "[sec-3/p-2/s-4]", "conjugate_partner": "[sec-3/p-2/s-4]"}}'
    )
    assert len(entry) > 400
    assert find_repetition_loop('{"entries": [' + ", ".join([entry] * 10)) is not None


# --------------------------------------------------------------------------------------
# Truncated retry after a loop (20460796 table, dev10 07.12.2026: 26 peptides -> 1 on retry)
# --------------------------------------------------------------------------------------

_SEQS = ["AAA", "AAG", "AGA", "AGG", "AVA", "GAA", "GGA", "GVG"]
_LOOP_AFTER_SEQS = (
    '{"points": ['
    + ", ".join(f'{{"sequence": "{s}", "type": "none"}}' for s in _SEQS)
    + ", "
    + ", ".join('{"sequence": "GVG", "type": "none"}' for _ in range(20))
)


def _seq_points(seqs):
    return json.dumps({"points": [{"sequence": s, "type": "none"} for s in seqs]})


class _TaggedFallback:
    model_name = "gemini"

    def _invoke(self, messages, callbacks=None):
        return _Points(points=[{"from": "fallback"}])


def test_count_distinct_sequences_on_truncated_text():
    assert count_distinct_sequences(_LOOP_AFTER_SEQS) == len(_SEQS)
    assert count_distinct_sequences('{"rows": [{"sequence": "ff"}, {"sequence": "FF"}, {"sequence": ""}') == 1


def test_truncated_retry_after_loop_goes_to_fallback():
    assert find_repetition_loop(_LOOP_AFTER_SEQS) is not None
    outputs = {0: _LOOP_AFTER_SEQS, 1001: _seq_points(["GGG"])}
    res = _controller(outputs, fallback=_TaggedFallback())._invoke([HumanMessage(content="x")])
    assert res.points == [{"from": "fallback"}]
    with pytest.raises(LLMLoopError, match="retry after loop returned 1 sequences"):
        _controller(outputs)._invoke([HumanMessage(content="x")])


def test_complete_retry_after_loop_is_kept():
    outputs = {0: _LOOP_AFTER_SEQS, 1001: _seq_points(_SEQS[:5])}
    res = _controller(outputs, fallback=_TaggedFallback())._invoke([HumanMessage(content="x")])
    assert [p["sequence"] for p in res.points] == _SEQS[:5]
