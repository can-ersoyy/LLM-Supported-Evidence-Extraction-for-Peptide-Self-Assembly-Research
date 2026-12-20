"""OpenAI provider: offline tests (httpx MockTransport, fake key, no network)."""

import json

import httpx
import openai
import pytest

from peptide_extractor.agentic.agents import _role_controller
from peptide_extractor.agentic.schemas import AgenticExtractionConfig
from peptide_extractor.db.peptide_entry import PeptideExtractionResult
from peptide_extractor.evaluation import GroundnessVerdict
from peptide_extractor.experiments.runtime import (
    ExperimentRuntime,
    LLMCache,
    UsageTracker,
    activate_runtime,
    build_cache_key,
)
from peptide_extractor.extraction import TableExtractionResult
from peptide_extractor.llm import (
    LLMController,
    get_chat_model,
    is_unsupported_sampling_error,
    openai_rejects_sampling,
    openai_strict_compatible,
    openai_structured_method,
)
from peptide_extractor.schemas import RelevanceResult

RELEVANT = {"detected_clues": ["TEM"], "explanation": "fibres", "is_relevant": True, "confidence": 0.9}


def _completion(content=None, tool_calls=None, prompt_tokens=11, completion_tokens=7):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-test",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop", "logprobs": None}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class FakeOpenAI:
    """Records request bodies and answers from a queue of (status, json) responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _controller(fake: FakeOpenAI, schema=RelevanceResult, model="gpt-test", **kwargs) -> LLMController:
    return LLMController(
        provider="openai",
        model_name=model,
        api_key="sk-test",
        structured_output=schema,
        system_prompt="sys",
        http_client=fake.client(),
        max_retries=0,
        **kwargs,
    )


# ---------------------------------------------------------------- provider selection


@pytest.mark.parametrize("provider", ["openai", "OpenAI", "open_ai", " open-ai "])
def test_get_chat_model_openai_aliases(provider):
    from langchain_openai import ChatOpenAI

    llm = get_chat_model(provider=provider, model_name="gpt-test", api_key="sk-test")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-test"
    assert llm.temperature == 0.0


def test_get_chat_model_openai_reads_env_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", " sk-env ")
    llm = get_chat_model(provider="openai", model_name="gpt-test")
    assert llm.openai_api_key.get_secret_value() == "sk-env"


def test_get_chat_model_openai_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_chat_model(provider="openai", model_name="gpt-test")


def test_get_chat_model_openai_ignores_base_url():
    """A per-role base_url inherited from an Ollama table config must not redirect OpenAI."""
    llm = get_chat_model(
        provider="openai", model_name="gpt-test", api_key="sk-test", base_url="http://localhost:11435"
    )
    assert "11435" not in str(llm.openai_api_base or "")


def test_agentic_role_on_openai_rest_on_google(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GOOGLE_API_KEY", "g-test")
    config = AgenticExtractionConfig(
        provider="google_genai", model_name="gemini-x", figure_provider="openai", figure_model_name="gpt-test"
    )
    figure = _role_controller(
        config, "figure", stage="figure", structured_output=TableExtractionResult, system_prompt="s"
    )
    table = _role_controller(
        config, "table", stage="table", structured_output=TableExtractionResult, system_prompt="s"
    )
    assert type(figure.llm).__name__ == "ChatOpenAI" and figure.model_name == "gpt-test"
    assert type(table.llm).__name__ == "ChatGoogleGenerativeAI"
    assert not figure._uses_loop_guard() and figure.fallback is None


# ---------------------------------------------------------------- structured output


def test_extraction_schemas_are_strict_compatible():
    for schema in (RelevanceResult, PeptideExtractionResult, TableExtractionResult):
        assert openai_strict_compatible(schema), schema.__name__
        assert openai_structured_method(schema) == "json_schema"
    # Free-form dict fields are rejected by strict mode -> function calling.
    assert not openai_strict_compatible(GroundnessVerdict)
    assert openai_structured_method(GroundnessVerdict) == "function_calling"


def test_structured_output_uses_strict_json_schema_and_records_usage(tmp_path):
    fake = FakeOpenAI((200, _completion(json.dumps(RELEVANT))))
    controller = _controller(fake)
    rt = ExperimentRuntime(cache=LLMCache(tmp_path / "c.sqlite"), usage=UsageTracker())
    with activate_runtime(rt):
        res = controller.classify_paper("T", "A")
        # Second call is a cache hit: no further request.
        again = controller.classify_paper("T", "A")

    assert isinstance(res, RelevanceResult) and res.is_relevant
    assert again.is_relevant
    assert len(fake.requests) == 1
    body = fake.requests[0]
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert body["temperature"] == 0.0
    stage = rt.usage.stages["RelevanceResult"]
    assert (stage.calls, stage.cache_hits, stage.input_tokens, stage.output_tokens) == (2, 1, 22, 14)
    assert stage.models == ["gpt-test"]


def test_non_strict_schema_uses_function_calling():
    args = json.dumps({"field_verdict": {"sequence": True}})
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "GroundnessVerdict", "arguments": args}}
    fake = FakeOpenAI((200, _completion(None, tool_calls=[tool_call])))
    controller = _controller(fake, schema=GroundnessVerdict)
    res = controller.evaluate_groundness([("sequence", "KLVFF", "KLVFF forms fibres")])
    assert res.field_verdict == {"sequence": True}
    body = fake.requests[0]
    assert "response_format" not in body
    assert body["tool_choice"]["function"]["name"] == "GroundnessVerdict"
    assert "strict" not in body["tools"][0]["function"]


def test_cache_key_separates_openai_from_gemini():
    common = {"model_name": "m", "temperature": 0.0, "messages": [], "schema": RelevanceResult, "sample_index": 0}
    assert build_cache_key(provider="openai", **common) != build_cache_key(provider="google_genai", **common)
    assert build_cache_key(provider="openai", **{**common, "model_name": "a"}) != build_cache_key(
        provider="openai", **{**common, "model_name": "b"}
    )


# ---------------------------------------------------------------- multimodal


def test_image_blocks_reach_openai_as_data_urls():
    from peptide_extractor.parsers import ImageNode, _node_image_block

    node = ImageNode(id="fig-1", content="", parent_id=None, image_bytes=b"\x89PNG fake")
    blocks = [{"type": "text", "text": "Figure 1"}, _node_image_block(node)]
    fake = FakeOpenAI((200, _completion(json.dumps({"entries": []}))))
    controller = _controller(fake, schema=PeptideExtractionResult)
    controller.extract_peptides(blocks, stream=False)

    user = fake.requests[0]["messages"][-1]
    assert user["role"] == "user"
    image = [part for part in user["content"] if part["type"] == "image_url"]
    assert image and image[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_pdf_bytes_reach_openai_as_file_part():
    fake = FakeOpenAI((200, _completion(json.dumps({"entries": []}))))
    controller = _controller(fake, schema=PeptideExtractionResult)
    controller.extract_peptides(b"%PDF-1.4 fake", stream=False, filename="p.pdf")
    parts = fake.requests[0]["messages"][-1]["content"]
    files = [part for part in parts if part["type"] == "file"]
    assert files and files[0]["file"]["file_data"].startswith("data:application/pdf;base64,")
    assert files[0]["file"]["filename"] == "p.pdf"


# ---------------------------------------------------------------- sampling params


@pytest.mark.parametrize(
    "model,params,rejects",
    [
        ("gpt-test", {}, False),
        ("gpt-4.1-mini", {}, False),
        ("o3-mini", {}, True),
        ("o4-mini", {}, True),
        ("gpt-5-mini", {}, True),
        ("gpt-6-luna", {}, True),
        ("gpt-5-chat-latest", {}, False),
        ("gpt-6-chat", {}, False),
        ("gpt-5-mini", {"reasoning_effort": "none"}, False),
    ],
)
def test_openai_rejects_sampling(model, params, rejects):
    assert openai_rejects_sampling(model, params) is rejects


def test_reasoning_model_gets_no_temperature():
    llm = get_chat_model(provider="openai", model_name="o3-mini", api_key="sk-test", temperature=0.0, top_p=0.5)
    assert llm.temperature is None and llm.top_p is None


def test_temperature_none_is_not_sent():
    fake = FakeOpenAI((200, _completion(json.dumps(RELEVANT))))
    _controller(fake, temperature=None).classify_paper("T", "A")
    assert "temperature" not in fake.requests[0]


def test_rejected_temperature_is_dropped_and_retried():
    error = {
        "error": {
            "message": "Unsupported value: 'temperature' does not support 0.0 with this model. "
            "Only the default (1) value is supported.",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": "unsupported_value",
        }
    }
    fake = FakeOpenAI((400, error), (200, _completion(json.dumps(RELEVANT))))
    controller = _controller(fake, model="future-reasoner")
    res = controller.classify_paper("T", "A")
    assert res.is_relevant
    assert fake.requests[0]["temperature"] == 0.0
    assert "temperature" not in fake.requests[1]
    assert fake.requests[1]["response_format"]["json_schema"]["strict"] is True


def test_other_bad_requests_are_not_retried():
    error = {"error": {"message": "Invalid schema", "type": "invalid_request_error", "param": None, "code": None}}
    fake = FakeOpenAI((400, error))
    with pytest.raises(openai.BadRequestError):
        _controller(fake).classify_paper("T", "A")
    assert len(fake.requests) == 1


def test_is_unsupported_sampling_error():
    assert is_unsupported_sampling_error(Exception("Unsupported parameter: 'top_p' is not supported"))
    assert not is_unsupported_sampling_error(Exception("Rate limit exceeded"))


def test_parallel_calls_all_retry_after_rejected_temperature():
    """All concurrent threads hitting 400 on an unknown model must retry once sampling is dropped."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(3)
    lock = threading.Lock()
    requests: list[dict] = []
    error = {
        "error": {
            "message": "Unsupported value: 'temperature' does not support 0.0 with this model. "
            "Only the default (1) value is supported.",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": "unsupported_value",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with lock:
            requests.append(body)
        if "temperature" in body:
            # Force all 3 threads to send temperature=0.0 before any thread drops it.
            barrier.wait(timeout=5)
            return httpx.Response(400, json=error)
        return httpx.Response(200, json=_completion(json.dumps(RELEVANT)))

    controller = LLMController(
        provider="openai",
        model_name="future-reasoner",
        api_key="sk-test",
        structured_output=RelevanceResult,
        system_prompt="sys",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda i: controller.classify_paper(f"T{i}", "A"), range(3)))

    assert len(results) == 3 and all(r.is_relevant for r in results)
    assert sum("temperature" in r for r in requests) == 3
    assert sum("temperature" not in r for r in requests) == 3
