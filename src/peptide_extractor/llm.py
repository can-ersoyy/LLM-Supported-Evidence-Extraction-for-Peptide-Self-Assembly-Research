import base64
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from peptide_extractor.db.paper_metadata import PaperMetadata
from peptide_extractor.env import load_env
from peptide_extractor.logging_utils import log_long
from peptide_extractor.loop_guard import (
    MIN_SEQUENCES_FOR_SHRINK_CHECK,
    RETRY_MIN_KEEP,
    LLMLoopError,
    count_distinct_sequences,
    find_repetition_loop,
)

logger = logging.getLogger(__name__)


class _DropGoogleAFCNotice(logging.Filter):
    """The google-genai SDK warns about automatic function calling on every structured-output
    call ("Direct use of automatic function calling ..."); it is not actionable here."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "automatic function calling" not in record.getMessage()


logging.getLogger("google_genai.models").addFilter(_DropGoogleAFCNotice())

load_env()


class StreamingTokenPrinter(BaseCallbackHandler):
    """Streams LLM tokens to stdout as they are generated."""

    def on_llm_start(self, *args, **kwargs) -> None:
        logger.info("\n--- [Streaming Tokens] ---")

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        sys.stdout.write(token)
        sys.stdout.flush()

    def on_llm_end(self, *args, **kwargs) -> None:
        logger.info("\n--- [End of Stream] ---\n")


def get_chat_model(
    provider: str = "google_genai",
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Instantiate a provider-agnostic LangChain BaseChatModel."""
    provider_clean = provider.lower().strip()

    if provider_clean in ("google_genai", "google", "google-genai"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        target_model = model_name
        resolved_key = (
            api_key
            or os.getenv("GOOGLE_AI_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if not resolved_key:
            raise ValueError("Google API Key not found.")
        clean_key = resolved_key.strip()
        os.environ["GOOGLE_API_KEY"] = clean_key
        return ChatGoogleGenerativeAI(
            model=target_model,
            temperature=temperature,
            google_api_key=clean_key,
            **kwargs,
        )

    elif provider_clean in ("ollama", "langchain_ollama"):
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            from langchain_community.chat_models import ChatOllama

        target_model = model_name
        return ChatOllama(
            base_url=base_url,
            model=target_model,
            temperature=temperature,
            **{"num_ctx": 32000, "num_predict": 5000, **kwargs},
        )

    elif provider_clean in ("open_router", "openrouter", "open-router"):
        try:
            from langchain_openrouter import ChatOpenRouter
        except ImportError:
            raise ImportError("OpenRouter LangChain package not installed.")

        resolved_key = (
            api_key
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPEN_ROUTER_API_KEY")
        )
        if not resolved_key:
            raise ValueError("OpenRouter API key not found.")
        clean_key = resolved_key.strip()
        os.environ["OPENROUTER_API_KEY"] = clean_key
        return ChatOpenRouter(
            model=model_name,
            temperature=temperature,
            openrouter_api_key=clean_key,
            **kwargs,
        )

    raise ValueError(f"Unsupported LLM provider '{provider}'.")


def _is_connection_failure(exc: BaseException) -> bool:
    """True if the model server could not be reached at all (not a slow or bad answer)."""
    try:
        import httpx

        if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)):
            return True
    except ImportError:
        pass
    return isinstance(exc, ConnectionError)


class LLMController:
    """Simple controller managing LangChain models and task methods."""

    def __init__(
        self,
        provider: str = "google_genai",
        model_name: str = "gemini-3.5-flash-lite",
        structured_output: Optional[Type[BaseModel]] = None,
        system_prompt: Optional[str] = None,
        llm: Optional[BaseChatModel] = None,
        temperature: float = 0.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,  # used for remote llm connection via ollama
        stream: bool = False,
        stage: Optional[str] = None,
        loop_guard: bool = False,
        loop_retries: int = 1,
        fallback: Optional["LLMController"] = None,
        **kwargs: Any,
    ):
        self.provider = provider
        # Ollama + structured output only: stream, abort on repetition loops, retry with a new
        # seed ``loop_retries`` times, then hand the call to ``fallback`` (if given).
        self.loop_guard = loop_guard
        self.loop_retries = loop_retries
        self.fallback = fallback
        self.temperature = temperature
        # Label used for per-stage usage accounting in experiment runs.
        self.stage = stage or (
            structured_output.__name__ if structured_output is not None else "llm"
        )
        self.system_prompt = system_prompt
        self.structured_output = structured_output
        self.model_name = model_name or (
            getattr(llm, "model_name", None) or getattr(llm, "model", None)
        )

        self.llm = llm or get_chat_model(
            provider=provider,
            model_name=self.model_name,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )
        self.stream = stream
        # Extra model parameters (e.g. Ollama reasoning/num_predict) change outputs -> part of cache key.
        self.model_options = dict(kwargs)
        if self._uses_loop_guard():
            self.model_options["loop_guard"] = self.loop_retries
            # v2: truncated retries go to the fallback; new key so pre-fix cached retries are not reused.
            self.model_options["loop_guard_retry_check"] = RETRY_MIN_KEEP

        if self.structured_output and provider != "ollama":
            try:
                self.structured_llm = self.llm.with_structured_output(
                    self.structured_output, method="json_mode"
                )
            except Exception:
                self.structured_llm = self.llm.with_structured_output(
                    self.structured_output
                )
        elif self.structured_output and provider == "ollama":
            try:
                self.structured_llm = self.llm.with_structured_output(
                    self.structured_output, method="json_schema"
                )
            except Exception:
                self.structured_llm = self.llm.with_structured_output(
                    self.structured_output
                )
        else:
            self.structured_llm = self.llm

    def _uses_loop_guard(self) -> bool:
        return (
            getattr(self, "loop_guard", False)
            and self.structured_output is not None
            and (self.provider or "").lower().strip() in ("ollama", "langchain_ollama")
        )

    def _guarded_ollama_call(self, messages: List[BaseMessage], config: Optional[dict]) -> Any:
        """Stream a schema-constrained Ollama call; abort + re-seed when the output loops."""
        from peptide_extractor.experiments.runtime import current_runtime

        schema = self.structured_output.model_json_schema()  # type: ignore[union-attr]
        base_seed = getattr(self.llm, "seed", None) or 0
        attempts = 1 + max(0, self.loop_retries)
        last_reason = ""
        looped_sequences = 0  # most distinct sequences seen in an aborted (looping) attempt
        for attempt in range(attempts):
            llm = self.llm if attempt == 0 else self.llm.model_copy(update={"seed": base_seed + 1000 * attempt + 1})
            text, checked = "", 0
            loop_reason = None
            for chunk in llm.stream(messages, config=config, format=schema):
                piece = chunk.content if isinstance(chunk.content, str) else ""
                text += piece
                if len(text) - checked >= 256:
                    checked = len(text)
                    loop_reason = find_repetition_loop(text)
                    if loop_reason:
                        break
            if loop_reason is None:
                found = count_distinct_sequences(text)
                if looped_sequences >= MIN_SEQUENCES_FOR_SHRINK_CHECK and found < looped_sequences * RETRY_MIN_KEEP:
                    # A re-seeded retry that stops early (e.g. 1 of 26 table peptides) parses fine
                    # but loses most of the content: treat it like a loop so the fallback runs.
                    raise LLMLoopError(
                        f"{self.stage}: retry after loop returned {found} sequences, "
                        f"looping attempt already had {looped_sequences}"
                    )
                return self.structured_output.model_validate_json(text)  # type: ignore[union-attr]
            looped_sequences = max(looped_sequences, count_distinct_sequences(text))
            last_reason = loop_reason
            logger.warning(
                f"[loop guard] {self.stage} ({self.model_name}) aborted after {len(text)} chars "
                f"(attempt {attempt + 1}/{attempts}): {loop_reason}"
            )
            rt = current_runtime()
            if rt is not None:
                rt.usage.record(f"{self.stage}_loop", model=self.model_name or "")
        raise LLMLoopError(f"{self.stage}: output kept looping ({last_reason})")

    def _invoke(self, messages: List[BaseMessage], callbacks: Optional[list] = None) -> Any:
        """Invoke the model; inside an experiment run, go through the cache + usage tracker."""
        if self._uses_loop_guard():
            try:
                return self._invoke_once(
                    messages, callbacks, lambda config: self._guarded_ollama_call(messages, config)
                )
            except Exception as exc:
                if self.fallback is None or not (
                    isinstance(exc, LLMLoopError) or _is_connection_failure(exc)
                ):
                    raise
                # Loops, and an unreachable Ollama server (dropped tunnel, crashed server),
                # go to the fallback model instead of failing every remaining paper.
                logger.warning(
                    f"[loop guard] {type(exc).__name__}: {str(exc)[:200]} -> falling back to "
                    f"{self.fallback.model_name}"
                )
                return self.fallback._invoke(messages, callbacks)
        return self._invoke_once(
            messages,
            callbacks,
            lambda config: (
                self.structured_llm.invoke(messages, config=config)
                if config is not None
                else self.structured_llm.invoke(messages)
            ),
        )

    def _invoke_once(self, messages: List[BaseMessage], callbacks: Optional[list], call: Any) -> Any:
        from peptide_extractor.experiments.runtime import (
            current_runtime,
            invoke_with_runtime,
        )

        if current_runtime() is None:
            return call({"callbacks": callbacks} if callbacks else None)

        return invoke_with_runtime(
            call,
            stage=self.stage,
            provider=self.provider,
            model_name=self.model_name,
            temperature=self.temperature,
            messages=messages,
            schema=self.structured_output,
            callbacks=callbacks,
            model_options=getattr(self, "model_options", None),
        )

    def classify_paper(
        self,
        title: Union[str, PaperMetadata],
        abstract: Optional[str] = None,
    ) -> Any:
        """Classify relevance of a paper by title and abstract or PaperMetadata."""
        if isinstance(title, PaperMetadata):
            paper_title = title.title or ""
            abstract_text = title.abstract or "No abstract provided."
        else:
            paper_title = title
            abstract_text = (
                abstract if abstract and abstract.strip() else "No abstract provided."
            )

        user_content = (
            f"Here is the title and abstract of a paper:\n\n"
            f"Title: {paper_title}\n\n"
            f"Abstract: {abstract_text}"
        )

        messages: List[BaseMessage] = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))
        messages.append(HumanMessage(content=user_content))

        res = self._invoke(messages)
        if isinstance(res, dict) and self.structured_output:
            return self.structured_output(**res)
        return res

    def bulk_classify_paper(
        self, id_title_abstract_pairs: List[Tuple[int, str, str]], stream: bool = True
    ):

        prompt_strings = ""
        for id, title, abstract in id_title_abstract_pairs:
            prompt_strings += "-------------------------------------\n"
            prompt_strings += f"ID: {id}\n"
            prompt_strings += f"Title: {title}\n"
            prompt_strings += f"Abstract: {abstract}\n"
            prompt_strings += "-------------------------------------\n"

        user_content: str = (
            f"Here are title and abstracts of {len(id_title_abstract_pairs)} papers. Work on each pair of title/abstract seperately.",
            prompt_strings,
        )

        messages: List[BaseMessage] = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))
        messages.append(HumanMessage(content=user_content))

        should_stream = self.stream if stream is None else stream

        if should_stream:
            callbacks = [StreamingTokenPrinter()]
            res = self._invoke(messages, callbacks=callbacks)
            log_long(logger, "LLM output", res)
        else:
            res = self._invoke(messages)
            log_long(logger, "LLM output", res)

        if isinstance(res, dict) and self.structured_output:
            return self.structured_output(**res)
        return res

    def extract_peptides(
        self,
        paper_content: Union[str, bytes, Path, List[Dict[str, Any]]],
        stream: Optional[bool] = None,
        filename: str = "paper.pdf",
    ) -> Any:
        """Run extraction on paper text, multimodal content blocks, or raw PDF bytes/Path."""
        if isinstance(paper_content, Path):
            filename = paper_content.name
            paper_content = paper_content.read_bytes()

        messages: List[BaseMessage] = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))

        if isinstance(paper_content, bytes):
            provider_clean = (self.provider or "").lower().strip()
            if provider_clean in ("ollama", "langchain_ollama"):
                raise ValueError(
                    f"Direct PDF input is not supported by provider '{self.provider}'. "
                    "Use 'google_genai' or 'open_router', or pass extracted text instead."
                )
            encoded_pdf = base64.b64encode(paper_content).decode("utf-8")
            messages.append(
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Extract all experimental peptide self-assembly information from the attached PDF document.",
                        },
                        {
                            "type": "file",
                            "base64": encoded_pdf,
                            "mime_type": "application/pdf",
                            "filename": filename,
                        },
                    ]
                )
            )
        elif isinstance(paper_content, list):
            if not paper_content:
                raise ValueError("paper_content blocks list cannot be empty.")
            messages.append(HumanMessage(content=paper_content))
        else:
            messages.append(HumanMessage(content=f"Fulltext:\n\n{paper_content}"))

        should_stream = self.stream if stream is None else stream

        if should_stream:
            callbacks = [StreamingTokenPrinter()]
            res = self._invoke(messages, callbacks=callbacks)
        else:
            res = self._invoke(messages)

        log_long(logger, "LLM output", res)
        if isinstance(res, dict) and self.structured_output:
            return self.structured_output(**res)
        return res

    def evaluate_faithfullness(self, field_value: str, evidence: str) -> bool:
        """Evaluate if the field value is faithful to the evidence."""
        messages: List[BaseMessage] = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))
        messages.append(
            HumanMessage(content=f"Field value: {field_value}\n\nEvidence: {evidence}")
        )

        res = self._invoke(messages)
        if isinstance(res, dict) and self.structured_output:
            return self.structured_output(**res)
        return res

    def evaluate_groundness(self, field_value_quote_list: list) -> bool:
        """Evaluate if the field value is grounded in the original text."""
        messages: List[BaseMessage] = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))
        messages.append(
            HumanMessage(
                content=f"""Following is a list of three item tuples (field, value, quote). Check if the value for each tuple is grounded in the corresponding quote. Return a list of booleans indicating whether each value is grounded.
        {field_value_quote_list}
        """
            )
        )

        res = self._invoke(messages)
        if isinstance(res, dict) and self.structured_output:
            return self.structured_output(**res)
        return res
