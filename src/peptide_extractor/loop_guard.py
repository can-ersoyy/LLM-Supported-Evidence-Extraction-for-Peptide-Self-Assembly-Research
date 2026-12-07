"""Detect degenerate repetition loops in streamed LLM output.

Small local models (Ollama gemma4 / qwen3-vl) under JSON-schema-constrained decoding sometimes
fall into emitting the same list item forever, often with an incrementing counter, e.g.
``{"state": "1", "x": "", "y": ""}, {"state": "2", "x": "", "y": ""}, ...`` until ``num_predict``.
:func:`find_repetition_loop` spots that on the growing text so the call can be aborted early.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIGITS = re.compile(r"\d+")
_SEQUENCE_VALUE = re.compile(r'"sequence"\s*:\s*"([^"]*)"')

# A retry after a loop must keep at least this share of the distinct sequences the looping
# attempt had already written; checked only when the looping attempt had enough of them.
RETRY_MIN_KEEP = 0.5
MIN_SEQUENCES_FOR_SHRINK_CHECK = 4


def count_distinct_sequences(text: str) -> int:
    """Distinct ``"sequence"`` values in (possibly truncated) JSON text."""
    return len({m.strip().upper() for m in _SEQUENCE_VALUE.findall(text) if m.strip()})


class LLMLoopError(RuntimeError):
    """Raised when a streamed response was aborted because it degenerated into a loop."""


@dataclass(frozen=True)
class LoopGuardLimits:
    min_period: int = 12  # shortest repeating unit (chars) that counts
    max_period: int = 2000  # longest repeating unit checked (a whole prose entry is ~600 chars)
    exact_repeats: int = 8  # identical unit N times in a row -> loop
    normalized_repeats: int = 40  # same unit up to numbers (counters) N times in a row -> loop
    max_trailing_whitespace: int = 400  # whitespace-only tail of this length -> loop


def _repeats_at_end(text: str, period: int, needed: int) -> bool:
    if len(text) < period * needed:
        return False
    unit = text[-period:]
    for k in range(2, needed + 1):
        if text[-k * period : -(k - 1) * period] != unit:
            return False
    return True


def find_repetition_loop(text: str, limits: LoopGuardLimits = LoopGuardLimits()) -> str | None:
    """Return a short description of the loop at the end of ``text``, or None.

    Two rules: an identical unit repeated ``exact_repeats`` times, or a unit that is identical
    once all digit runs are replaced by ``0`` repeated ``normalized_repeats`` times (catches
    counting loops; long enough that real data series with only numbers changing rarely hit it,
    and a false positive only costs a fallback call).
    """
    tail = text[-limits.max_trailing_whitespace :]
    if len(tail) == limits.max_trailing_whitespace and not tail.strip():
        return f"{len(tail)}+ chars of trailing whitespace"

    for period in range(limits.min_period, limits.max_period + 1):
        if _repeats_at_end(text, period, limits.exact_repeats):
            return f"identical {period}-char unit x{limits.exact_repeats}: {text[-period:][:80]!r}"

    window = text[-limits.max_period * limits.normalized_repeats :]
    normalized = _DIGITS.sub("0", window)
    for period in range(limits.min_period, limits.max_period + 1):
        if _repeats_at_end(normalized, period, limits.normalized_repeats):
            return (
                f"{period}-char unit (numbers ignored) x{limits.normalized_repeats}: "
                f"{normalized[-period:][:80]!r}"
            )
    return None
