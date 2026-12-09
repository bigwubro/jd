"""Backward-compatible Stage3 import path for answer-status helpers."""

from scripts.answer_status import (  # noqa: F401
    ANSWERED,
    ANSWER_STATUSES,
    EMPTY,
    PARTIAL_ANSWER,
    REFUSED,
    classify_answer_status,
    is_empty_response,
)
