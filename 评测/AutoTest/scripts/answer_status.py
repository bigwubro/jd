"""Deterministic answer-status classification shared by reporting scripts."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

ANSWERED = "answered"
PARTIAL_ANSWER = "partial_answer"
REFUSED = "refused"
EMPTY = "empty"
ANSWER_STATUSES = (ANSWERED, PARTIAL_ANSWER, REFUSED, EMPTY)

_EMPTY_VALUES = {"", "none", "nan", "[]", "null"}
_REFUSAL_RE = re.compile(
    r"(?:无法(?:回答|确定|判断|提供|得出)|不能(?:回答|确定|判断|提供)|不可回答|"
    r"信息不足|资料不足|依据不足|没有足够(?:的)?(?:信息|资料|依据)|"
    r"(?:上下文|文档|资料)(?:中)?(?:未|没有|不)(?:包含|提供|提及|说明|明确|找到)|"
    r"未(?:找到|检索到|提供).{0,12}(?:信息|资料|依据|内容)|"
    r"超出.{0,12}(?:范围|能力)|拒绝回答|"
    r"i\s+do\s+not\s+know|i\s+don't\s+know|i\s+can(?:not|'t)\s+answer|"
    r"unable\s+to\s+(?:answer|determine)|insufficient\s+information|"
    r"not\s+enough\s+information)",
    flags=re.IGNORECASE,
)
_NON_ANSWER_RE = re.compile(
    r"(?:抱歉|很遗憾|请(?:提供|补充|确认)|建议(?:提供|补充|查阅|咨询)|"
    r"如需.{0,12}(?:请|提供|补充)|谢谢(?:理解)?)",
    flags=re.IGNORECASE,
)


def is_empty_response(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, (str, bytes, bytearray)):
        try:
            if pd.isna(value):
                return True
        except (TypeError, ValueError):
            pass
    return str(value).strip().casefold() in _EMPTY_VALUES


def classify_answer_status(value: Any) -> str:
    if is_empty_response(value):
        return EMPTY
    text = str(value).strip()
    if _REFUSAL_RE.search(text) is None:
        return ANSWERED
    for segment in (
        part.strip() for part in re.split(r"[。！？；;\n]+", text) if part.strip()
    ):
        if _REFUSAL_RE.search(segment) or _NON_ANSWER_RE.search(segment):
            continue
        if len(re.sub(r"[\W_]+", "", segment)) >= 6:
            return PARTIAL_ANSWER
    return REFUSED
