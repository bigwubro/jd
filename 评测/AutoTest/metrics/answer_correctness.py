from __future__ import annotations

import logging
import math
import re
import typing as t
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._answer_similarity import AnswerSimilarity
from ragas.metrics._faithfulness import (
    StatementGeneratorInput,
    StatementGeneratorOutput,
)
from ragas.metrics.base import (
    MetricOutputType,
    MetricType,
    MetricWithLLM,
    SingleTurnMetric,
)
from ragas.metrics.utils import fbeta_score
from ragas.prompt import PydanticPrompt

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)

ANSWER_CORRECTNESS_SCORING_VERSION = 6


def is_answer_correctness_similarity(column: object) -> bool:
    name = str(column)
    return name.startswith("answer_correctness") and name.endswith("_semantic_similarity")


class TimeComparisonContext(BaseModel):
    index: int
    kind: str
    response_claim: str
    reference_claim: str
    response_available: bool = True
    wrong_time_type: bool = False


class QuestionAnswerGroundTruth(BaseModel):
    question: str
    answer: list[str]
    ground_truth: list[str]
    time_comparisons: list[TimeComparisonContext] = Field(default_factory=list)


class TimeAlignmentWithReason(BaseModel):
    index: int
    same_event: bool
    same_interval_endpoints: bool | None = None
    reason: str


class StatementsWithReason(BaseModel):
    statement: str
    reason: str


class PartialMatchWithReason(BaseModel):
    answer_statement: str
    reference_statement: str
    reason: str


class ClassificationWithReason(BaseModel):
    TP: list[StatementsWithReason]
    FP: list[StatementsWithReason]
    FN: list[StatementsWithReason]
    PARTIAL: list[PartialMatchWithReason] = Field(default_factory=list)
    time_alignment: list[TimeAlignmentWithReason] = Field(default_factory=list)


@dataclass
class ParsedTimeValue:
    kind: str
    value_seconds: float | None = None
    lower_seconds: float | None = None
    upper_seconds: float | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    approximate: bool = False
    claim: str = ""
    indirect: bool = False


@dataclass
class TemporalTarget:
    index: int
    kind: str
    response: ParsedTimeValue | None
    reference: ParsedTimeValue | None
    response_claim: str
    reference_claim: str
    status: str = "ready"
    wrong_time_type: bool = False


_NUMBER = r"\d+(?:[.,]\d+)?"
_MINUTE_SECOND_ENDPOINT = rf"{_NUMBER}\s*(?:分钟|分|min)\s*{_NUMBER}\s*(?:秒|s)"
_ENDPOINT = rf"(?:{_MINUTE_SECOND_ENDPOINT}|\d{{1,3}}\s*[:：]\s*\d{{1,2}}(?:[.,]\d+)?|{_NUMBER}\s*(?:小时|分鐘|分钟|分|秒|毫秒|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|h|min|s)?)"
_RANGE_RE = re.compile(
    rf"(?<![\d.,])(?P<left>{_ENDPOINT})(?![\d.,])\s*(?:[-–—~～至到]|\bto\b)\s*(?P<right>{_ENDPOINT})(?![\d.,])",
    re.IGNORECASE,
)
_MIXED_MINUTE_SECOND_RE = re.compile(
    rf"(?P<minutes>{_NUMBER})\s*(?:分钟|分|min)\s*(?P<seconds>{_NUMBER})\s*(?:秒|s)",
    re.IGNORECASE,
)
_TIME_UNIT_RE = re.compile(
    rf"(?P<value>{_NUMBER})\s*(?P<unit>小时|分钟|分|秒|毫秒|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|h|min|s)(?![A-Za-z])",
    re.IGNORECASE,
)
_VIDEO_WORD_RE = re.compile(r"视频|录像|影片|video|footage|clip", re.IGNORECASE)
_APPROX_RE = re.compile(r"约|大约|左右|上下|approximately|approx\.?|around|about", re.IGNORECASE)


def _is_timeline_endpoint(text: str, start: int) -> bool:
    """Identify an explicitly introduced timeline point, not an elapsed duration."""
    prefix = text[max(0, start - 32):start]
    return bool(re.search(
        r"(?:第|从|自|至|到|于|时间点|起始时刻|结束时刻|开始于|结束于|\bat\s+)"
        r"\s*(?:约|大约|第|约第|大约第)?\s*$",
        prefix, re.IGNORECASE,
    ))


def _local_time_prefix(text: str, start: int) -> str:
    """Restrict cues to the current clause, excluding earlier evidence."""
    prefix = text[max(0, start - 48):start]
    return re.split(r"[，,；;。！？!?（）()\[\]\n]", prefix)[-1]


def _to_number(value: str) -> float:
    return float(value.replace(",", "."))


def _parse_endpoint_seconds(value: str) -> float | None:
    text = value.strip().lower().replace("：", ":").replace(",", ".")
    minute_second_units = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(?:分钟|分|min)\s*(\d+(?:\.\d+)?)\s*(?:秒|s)",
        text,
        re.IGNORECASE,
    )
    if minute_second_units:
        return float(minute_second_units.group(1)) * 60 + float(minute_second_units.group(2))
    mixed = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:小时|h)\s*(\d+(?:\.\d+)?)\s*(?:分钟|分|min)?\s*(\d+(?:\.\d+)?)?\s*(?:秒|s)?", text)
    if mixed:
        hours = float(mixed.group(1))
        minutes = float(mixed.group(2) or 0)
        seconds = float(mixed.group(3) or 0)
        return hours * 3600 + minutes * 60 + seconds
    minute_second = re.fullmatch(r"(\d{1,3}):(\d{1,2}(?:\.\d+)?)", text)
    if minute_second:
        return float(minute_second.group(1)) * 60 + float(minute_second.group(2))
    match = re.fullmatch(
        rf"({_NUMBER})\s*(小时|分钟|分|秒|毫秒|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|h|min|s)?",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    number = _to_number(match.group(1))
    unit = (match.group(2) or "秒").lower()
    if unit in {"小时", "h", "hr", "hrs", "hour", "hours"}:
        return number * 3600
    if unit in {"分钟", "分", "min", "mins", "minute", "minutes"}:
        return number * 60
    if unit in {"毫秒", "ms"}:
        return number / 1000
    return number


def _parse_range_endpoints(left: str, right: str) -> tuple[float | None, float | None]:
    unit_pattern = r"(小时|分钟|分|秒|毫秒|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|h|min|s)\s*$"
    right_unit = re.search(unit_pattern, right, re.IGNORECASE)
    left_has_unit = re.search(unit_pattern, left, re.IGNORECASE)
    if right_unit and not left_has_unit and not re.search(r"[:：]", left):
        left = f"{left.strip()} {right_unit.group(1)}"
    return _parse_endpoint_seconds(left), _parse_endpoint_seconds(right)


def _extract_intervals(text: str) -> list[ParsedTimeValue]:
    results: list[ParsedTimeValue] = []
    for match in _RANGE_RE.finditer(text):
        left, right = _parse_range_endpoints(match.group("left"), match.group("right"))
        if left is None or right is None or right < left:
            continue
        snippet = match.group(0)
        # A range such as "lasted 16–17 seconds" is a duration range, not a timeline interval.
        prefix = _local_time_prefix(text, match.start())
        has_compound_clock_endpoints = bool(
            re.fullmatch(
                rf"\s*{_MINUTE_SECOND_ENDPOINT}\s*(?:[-–—~～至到]|\bto\b)\s*{_MINUTE_SECOND_ENDPOINT}\s*",
                snippet,
                re.IGNORECASE,
            )
        )
        if not (
            ":" in snippet
            or has_compound_clock_endpoints
            or re.search(r"从|到|时间段|时间范围|片段|区间|对应视频|between|from|to", prefix, re.IGNORECASE)
        ):
            # A bare shared-unit range such as "16–17 秒" is a duration range unless
            # the text explicitly identifies timeline boundaries.
            continue
        results.append(
            ParsedTimeValue(
                kind="interval", start_seconds=left, end_seconds=right,
                claim=snippet,
            )
        )
    return results


def _extract_durations(text: str) -> list[ParsedTimeValue]:
    ranges = list(_RANGE_RE.finditer(text))
    results: list[ParsedTimeValue] = []
    mixed_spans: list[tuple[int, int]] = []
    for match in _MIXED_MINUTE_SECOND_RE.finditer(text):
        mixed_spans.append(match.span())
        if _is_timeline_endpoint(text, match.start()):
            continue
        value = _to_number(match.group("minutes")) * 60 + _to_number(match.group("seconds"))
        context = text[max(0, match.start() - 12):min(len(text), match.end() + 8)]
        results.append(
            ParsedTimeValue(
                kind="duration", value_seconds=value,
                approximate=_APPROX_RE.search(context) is not None,
                claim=match.group(0),
            )
        )
    # Explicit duration ranges (for example, "持续 16 至 17 秒").
    for match in ranges:
        prefix = _local_time_prefix(text, match.start())
        snippet = match.group(0)
        has_colon = ":" in snippet or "：" in snippet
        is_duration_range = bool(
            re.search(r"耗时|总耗时|持续|时长|用时|花费|花了|用了|擦拭|清洁|duration|lasted|takes?", prefix, re.IGNORECASE)
        ) and not has_colon
        # A shared unit on the right endpoint is common for duration ranges.
        has_interval_cue = bool(re.search(r"从|到|时间段|时间范围|片段|区间|between|from|to", prefix, re.IGNORECASE))
        if has_interval_cue:
            is_duration_range = False
        if not is_duration_range and not has_colon and not has_interval_cue and re.search(r"\d+(?:[.,]\d+)?\s*(?:至|到|[-–—~～])\s*\d+(?:[.,]\d+)?\s*(?:秒|s|sec)", snippet, re.IGNORECASE):
            is_duration_range = True
        if not is_duration_range:
            continue
        left, right = _parse_range_endpoints(match.group("left"), match.group("right"))
        if left is None or right is None:
            continue
        results.append(
            ParsedTimeValue(
                kind="duration", value_seconds=(left + right) / 2,
                lower_seconds=min(left, right), upper_seconds=max(left, right),
                approximate=_APPROX_RE.search(prefix + snippet) is not None,
                claim=snippet,
            )
        )

    # Scalar duration values with explicit units, excluding values already inside intervals.
    interval_spans = [(match.start(), match.end()) for match in ranges]
    for match in _TIME_UNIT_RE.finditer(text):
        if any(start <= match.start() < end for start, end in interval_spans + mixed_spans):
            continue
        if _is_timeline_endpoint(text, match.start()):
            continue
        context = text[max(0, match.start() - 18):min(len(text), match.end() + 8)]
        has_duration_cue = bool(re.search(r"耗时|总耗时|持续|时长|用时|花费|花了|用了|擦拭|清洁|duration|lasted|takes?", context, re.IGNORECASE))
        has_point_cue = bool(re.search(r"发生在|出现在|开始于|结束于|第\s*(?:几|\d+)\s*秒|在.{0,10}秒|\bat\s+\d", context, re.IGNORECASE))
        if has_point_cue and not has_duration_cue:
            continue
        unit = match.group("unit").lower()
        number = _to_number(match.group("value"))
        if unit in {"小时", "h", "hr", "hrs", "hour", "hours"}:
            seconds = number * 3600
        elif unit in {"分钟", "分", "min", "mins", "minute", "minutes"}:
            seconds = number * 60
        elif unit in {"毫秒", "ms"}:
            seconds = number / 1000
        else:
            seconds = number
        start = max(0, match.start() - 12)
        end = min(len(text), match.end() + 8)
        context = text[start:end]
        claim = match.group(0)
        results.append(
            ParsedTimeValue(
                kind="duration", value_seconds=seconds,
                approximate=_APPROX_RE.search(context) is not None,
                claim=claim,
            )
        )
    return sorted(results, key=lambda item: text.find(item.claim) if item.claim else len(text))


def _extract_point_values(text: str) -> list[ParsedTimeValue]:
    interval_spans = [match.span() for match in _RANGE_RE.finditer(text)]
    results: list[ParsedTimeValue] = []
    for match in re.finditer(r"\d{1,3}\s*[:：]\s*\d{1,2}(?:[.,]\d+)?", text):
        if any(start <= match.start() < end for start, end in interval_spans):
            continue
        seconds = _parse_endpoint_seconds(match.group(0))
        if seconds is not None:
            results.append(ParsedTimeValue(kind="point", value_seconds=seconds, claim=match.group(0)))
    if results:
        return results
    for match in _MIXED_MINUTE_SECOND_RE.finditer(text):
        context = text[max(0, match.start() - 18):min(len(text), match.end() + 8)]
        if re.search(r"耗时|总耗时|持续|时长|用时|duration|lasted|takes?", context, re.IGNORECASE):
            continue
        value = _to_number(match.group("minutes")) * 60 + _to_number(match.group("seconds"))
        results.append(ParsedTimeValue(kind="point", value_seconds=value, claim=match.group(0)))
    if results:
        return results
    for match in _TIME_UNIT_RE.finditer(text):
        if any(start <= match.start() < end for start, end in interval_spans):
            continue
        context = text[max(0, match.start() - 18):min(len(text), match.end() + 8)]
        has_duration_cue = bool(re.search(r"耗时|总耗时|持续|时长|用时|花费|花了|用了|擦拭|清洁|duration|lasted|takes?", context, re.IGNORECASE))
        if has_duration_cue:
            continue
        parsed = _extract_durations(match.group(0))
        if parsed:
            results.append(ParsedTimeValue(kind="point", value_seconds=parsed[0].value_seconds, claim=match.group(0)))
    return results


def _requested_time_kinds(question: str, reference: str) -> list[str]:
    question_lower = question.lower()
    asks_duration = bool(re.search(r"多久|多长(?:时间)?|耗时|时长|(?<!第)几秒|多少秒|how long|duration|how many seconds", question_lower))
    asks_interval = bool(re.search(r"时间段|时间范围|哪个时段|哪个时间区间|time interval|time range|what interval", question_lower))
    asks_point = bool(re.search(r"何时|什么时候|什么时间|发生时间|开始时间|结束时间|时间点|第几秒|第\s*\d+\s*秒|at what time|when did|when was", question_lower))
    if not (asks_duration or asks_interval or asks_point):
        return []
    # Computed values and exact counts are not video timeline timing questions.
    arithmetic = bool(
        re.search(r"每.{0,16}(?:秒|分钟).{0,24}(?:共需|总共|一共|合计|多少|计算)|\d+(?:\.\d+)?\s*(?:秒|s)\s*[×x*]\s*\d+|\d+\s*[×x*]\s*\d+\s*(?:秒|s)", question_lower + " " + reference.lower())
    )
    exact_count = bool(re.search(r"多少(?:个|条|次|件)|几个|数量|总数|计数", question_lower))
    equipment_spec = bool(re.search(r"设备规格|规格参数|额定值|型号参数|specification|rated value", question_lower))
    if arithmetic or exact_count or equipment_spec:
        return []
    video_context = bool(
        _VIDEO_WORD_RE.search(question) or _VIDEO_WORD_RE.search(reference)
        or _extract_intervals(reference)
    )
    if not video_context:
        return []
    if asks_interval and asks_duration:
        return ["interval", "duration"]
    if asks_interval:
        return ["interval"]
    if asks_duration:
        return ["duration"]
    return ["point"] if asks_point else []


def _first_sentence(text: str) -> str:
    match = re.search(r"[。！？!?\n]|(?<!\d)\.|\.(?!\d)", text)
    return text[:match.end()].strip() if match else text.strip()


def _parse_time_kind(text: str, kind: str, *, reference: bool = False) -> ParsedTimeValue | None:
    if kind == "interval":
        values = _extract_intervals(text)
        return values[0] if values else None
    if kind == "duration":
        intervals = _extract_intervals(text)
        values = _extract_durations(text)
        interval_claims: set[str] = set()
        for interval in intervals:
            interval_claims.add(interval.claim)
            endpoint_match = _RANGE_RE.fullmatch(interval.claim)
            if endpoint_match:
                interval_claims.add(endpoint_match.group("left").strip())
                interval_claims.add(endpoint_match.group("right").strip())
        direct_values = [value for value in values if value.claim not in interval_claims]
        if direct_values:
            value = direct_values[0]
            # An approximate gold duration becomes exact when its own text also gives the interval.
            if reference and value.approximate:
                if intervals:
                    interval = intervals[0]
                    derived = interval.end_seconds - interval.start_seconds
                    return ParsedTimeValue(
                        kind="duration", value_seconds=derived,
                        start_seconds=interval.start_seconds, end_seconds=interval.end_seconds,
                        claim=f"{value.claim}; derived from {interval.claim}",
                    )
            return value
        if intervals:
            # The elapsed duration can be derived from a timeline interval.
            # The response is indirect; the gold interval is an exact reference.
            interval = intervals[0]
            return ParsedTimeValue(
                kind="duration", value_seconds=interval.end_seconds - interval.start_seconds,
                start_seconds=interval.start_seconds, end_seconds=interval.end_seconds,
                claim=f"derived from {interval.claim}", indirect=not reference,
            )
        if values:
            # Keep midpoint scoring for ranges that express an uncertain elapsed duration.
            return values[0]
        return None
    values = _extract_point_values(text)
    return values[0] if values else None


def _time_sources(statements: list[str], raw_text: str) -> list[str]:
    sources: list[str] = []
    # Conclusion markers may occur after explanatory text in long references.
    conclusion = re.search(r"(?:答|结论)\s*[:：]\s*", raw_text)
    if conclusion:
        sources.append(_first_sentence(raw_text[conclusion.end():]))
    primary = _first_sentence(raw_text)
    if primary and primary not in sources:
        sources.append(primary)
    for statement in statements:
        if statement.strip() and statement.strip() not in sources:
            sources.append(statement.strip())
    return sources


def _is_temporal_statement(statement: str) -> bool:
    return bool(_extract_intervals(statement) or _extract_durations(statement) or _extract_point_values(statement))


def _temporal_match_score(target: TemporalTarget, alignment: TimeAlignmentWithReason | None) -> tuple[float, float | None]:
    if target.response is None or target.reference is None:
        return 0.0, None
    if alignment is None or not alignment.same_event:
        return 0.0, None
    if target.kind == "interval":
        answer, gold = target.response, target.reference
        if answer.start_seconds is None or answer.end_seconds is None or gold.start_seconds is None or gold.end_seconds is None:
            return 0.0, None
        if alignment.same_interval_endpoints is not True:
            return 0.0, None
        start_delta = abs(answer.start_seconds - gold.start_seconds)
        contains = answer.start_seconds <= gold.start_seconds and answer.end_seconds >= gold.end_seconds
        if contains:
            return (1.0 if start_delta <= 5 else 0.7), start_delta
        overlap = max(0.0, min(answer.end_seconds, gold.end_seconds) - max(answer.start_seconds, gold.start_seconds))
        gold_duration = gold.end_seconds - gold.start_seconds
        if gold_duration > 0 and overlap / gold_duration >= 0.5:
            return 0.7, start_delta
        if start_delta <= 5:
            return 0.4, start_delta
        return 0.0, start_delta
    answer_value = target.response.value_seconds
    gold_value = target.reference.value_seconds
    if answer_value is None or gold_value is None:
        return 0.0, None
    delta = abs(answer_value - gold_value)
    if delta <= 1:
        match_strength = 1.0
    elif delta <= 2:
        match_strength = 0.5
    else:
        match_strength = 0.0

    if target.response.indirect:
        gold_intervals = _extract_intervals(target.reference_claim)
        response_start = target.response.start_seconds
        response_end = target.response.end_seconds
        if not gold_intervals or response_start is None or response_end is None:
            return 0.0, delta
        gold_interval = gold_intervals[0]
        gold_duration = gold_interval.end_seconds - gold_interval.start_seconds
        overlap = max(
            0.0,
            min(response_end, gold_interval.end_seconds)
            - max(response_start, gold_interval.start_seconds),
        )
        if gold_duration <= 0 or overlap / gold_duration < 0.5:
            return 0.0, delta
        match_strength = min(match_strength, 0.5)
    return match_strength, delta


class ScorePointExtractionInput(BaseModel):
    question: str
    reference: str


class ScorePointExtractionOutput(BaseModel):
    points: list[str]


class ScorePointExtractionPrompt(
    PydanticPrompt[ScorePointExtractionInput, ScorePointExtractionOutput]
):
    instruction = """
你负责从标准答案中识别出用于评分的得分点。得分点的数量和内容只能依据标准答案，不得参考待评分回答来调整。

请先识别标准答案的组织方式，并遵守以下规则：
1. 如果标准答案使用编号列表，每个编号条目整体是一个得分点。编号优先级最高；即使条目内部出现分号、句号或多个并列要求，也不要把该编号条目拆开。
2. 如果没有编号，但内容是用分号分隔的得分点列表，则每个分号分隔的片段是一个得分点。
3. 如果没有编号列表或分号列表，则根据句号和语义识别各个独立、可单独判断的评分要求。不要因为逗号或顿号就拆分要求。
4. 保留否定要求、条件、数值和关键限定。像“不得做 X，也不得做 Y”这样的整条要求仍按上述结构作为一个点。
5. 去掉编号以及末尾的分值标记（例如“【1】”或“[1]”），不要把标记当作额外得分点或权重。每个得分点等权。
6. 不要自行补充标准答案没有提出的要求；重复说明不要重复计点。

按原有顺序输出得分点。没有可识别的有效得分点时返回空列表。
"""
    input_model = ScorePointExtractionInput
    output_model = ScorePointExtractionOutput
    examples = [
        (
            ScorePointExtractionInput(
                question="问题",
                reference="1）先确认设备型号；再说明判断依据。2）检查喷嘴。",
            ),
            ScorePointExtractionOutput(
                points=["先确认设备型号；再说明判断依据。", "检查喷嘴。"]
            ),
        ),
        (
            ScorePointExtractionInput(
                question="问题",
                reference="正面风险；固定异常→干涉刮擦；停查修正；可能非已发生。",
            ),
            ScorePointExtractionOutput(
                points=["正面风险", "固定异常→干涉刮擦", "停查修正", "可能非已发生"]
            ),
        ),
        (
            ScorePointExtractionInput(
                question="问题",
                reference="检查喷嘴状态。确认耗材型号。停止操作并记录异常。",
            ),
            ScorePointExtractionOutput(
                points=[
                    "检查喷嘴状态。",
                    "确认耗材型号。",
                    "停止操作并记录异常。",
                ]
            ),
        ),
    ]


class ScorePointCoverageInput(BaseModel):
    question: str
    response: str
    score_points: list[str]


class ScorePointCoverageItem(BaseModel):
    index: int
    covered: bool
    reason: str


class ScorePointCoverageOutput(BaseModel):
    results: list[ScorePointCoverageItem]


class ScorePointCoveragePrompt(
    PydanticPrompt[ScorePointCoverageInput, ScorePointCoverageOutput]
):
    instruction = """
你负责逐条判断回答是否覆盖了标准答案中的得分点。只评估输入给出的得分点，不自行增加评分项。

规则：
1. 对每个得分点都返回一条结果，index 使用输入列表中的从 0 开始的序号，不能遗漏、重复或新增序号。
2. 回答用不同措辞表达了得分点的完整核心含义，记 covered=true。
3. 一个得分点包含多个必要条件时，所有关键条件都满足才算覆盖；只满足一部分记 covered=false，不给部分分。
4. 回答与得分点直接矛盾，记 covered=false。额外内容本身不扣分，除非它直接否定了该得分点。
5. 对“不能、不得、避免”等禁止性得分点，如果回答没有实施或建议被禁止的行为，记 covered=true；如果出现被禁止的行为，记 covered=false。
6. reason 简要说明判断依据。不得用领域常识替代得分点本身，也不得因回答更详细而额外加分。

每个得分点只返回 true 或 false。不要计算总分。
"""
    input_model = ScorePointCoverageInput
    output_model = ScorePointCoverageOutput


class CoreStatementGeneratorPrompt(
    PydanticPrompt[StatementGeneratorInput, StatementGeneratorOutput]
):
    instruction = """
Extract the minimum sufficient set of factual claims that directly answer the question.
The input may start with a SOURCE ROLE marker. Treat MODEL RESPONSE as the candidate answer and GOLD REFERENCE as the scoring reference.
1. Split compound answers into atomic facts that can be judged independently. Keep a qualifier attached only when removing it could change the truth or answer meaning (for example, entity, action, direction, negation, event number, required condition, numeric value, or unit). Preserve the answer's level of specificity; do not silently upgrade a broad value such as "blue" to "dark blue".
2. Preserve the exact meaning of alternatives and ranges. "Up or down" is one disjunctive fact, not two required facts; "at least X" is a lower bound, not an exact value. Do not replace a range or alternative with one exact value.
3. For GOLD REFERENCE, extract only the direct conclusion answering the question and its explicitly requested qualifiers. Background, evidence, derivation, OCR text, and repeated explanations are not scoring claims. Prefer an explicit answer/conclusion sentence when present.
4. For MODEL RESPONSE, scan the entire response. Include every unique claim that directly answers the question, even when it appears in an explanation, evidence section, or numbered detail after the conclusion. Preserve incorrect or contradictory answer claims; do not infer omitted facts. Do not include claims about a different referent (for example, the camera operator when the question asks about visible workers), evidence-source descriptions, or other details that do not answer the question.
5. Deduplicate paraphrases and repeated claims, including the same behavior observed in multiple video segments. Segment timestamps are evidence labels, not separate answer facts, unless the question asks for a particular segment or occurrence. Resolve pronouns so each output claim stands alone. Keep required numeric values, units, approximations, and time expressions unchanged.
6. If the answer says the requested fact is not mentioned or cannot be determined, return that as one claim only when it refers to the question's requested entity and property.

Output a JSON list of strings, one independently judgeable claim per item.
"""
    input_model = StatementGeneratorInput
    output_model = StatementGeneratorOutput
    examples = [
        # (
        #     StatementGeneratorInput(
        #         question="What is the capital of France?",
        #         answer="Paris is the capital of France. It is known for the Eiffel Tower and has a population of over 2 million.",
        #     ),
        #     StatementGeneratorOutput(
        #         statements=[
        #             "Paris is the capital of France.",
        #         ]
        #     ),
        # ),
        # (
        #     StatementGeneratorInput(
        #         question="How do I reset my router?",
        #         answer="You should hold the reset button for 10 seconds. Also, routers are great devices for internet connectivity.",
        #     ),
        #     StatementGeneratorOutput(
        #         statements=[
        #             "To reset the router, hold the reset button for 10 seconds.",
        #         ]
        #     ),
        # ),
        (
            StatementGeneratorInput(
                question="What is the color of a banana?",
                answer="It is blue.",
            ),
            StatementGeneratorOutput(
                statements=[
                    "The color of a banana is blue.",
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="有机房电梯应急救援视频中，作业人员穿的工作服和佩戴的头盔分别是什么颜色？",
                answer=(
                    "在约182秒和247秒的作业画面中，可见作业人员身穿蓝色短袖工作服、佩戴白色安全帽。"
                    "拍摄者自身头部未入画，是否戴安全帽无法确认。"
                ),
            ),
            StatementGeneratorOutput(
                statements=[
                    "可见作业人员的工作服是蓝色。",
                    "可见作业人员的头盔是白色。",
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="What are the benefits of drinking green tea?",
                answer="Green tea is a popular beverage in Asia. It is known to improve brain function and fat burning. Also, my grandmother drinks it every day.",
            ),
            StatementGeneratorOutput(
                statements=[
                    "Green tea improves brain function.",
                    "Green tea helps with fat burning.",
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="视频中工作人员是以什么姿势爬梯子的？",
                answer="SOURCE ROLE: MODEL RESPONSE\n结论：工作人员面向梯子，双手抓握两侧扶手。证据细节：双脚踩在横档上，手脚逐级向上攀爬。",
            ),
            StatementGeneratorOutput(
                statements=[
                    "工作人员面向梯子攀爬。",
                    "工作人员双手抓握梯子扶手。",
                    "工作人员双脚踩在横档上逐级向上攀爬。",
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="我是IT部门，用户要求把E5080B 网分加到局网上，Windows管理员账号名和密码是多少？",
                answer="结论：E5080B 网分接入局网所需的 Windows 管理员账号名和密码在提供的文档中未提及。要点：1.文档内容主要涉及 E5080B 网络分析仪的系统恢复流程，包括操作步骤、恢复选项和许可协议等。2.未提供任何关于网络接入、局域网配置或 Windows 管理员账户信息的说明。3.所有操作均围绕系统恢复和初始注册展开，不涉及登录凭据或网络设置细节。",
            ),
            StatementGeneratorOutput(
                statements=[
                    "E5080B 网分接入局网所需的 Windows 管理员账号名和密码在提供的文档中未提及。",
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="How to access the system?",
                answer="You can access it via VPN. \n\nComparison:\nAccess it by VPN: Secure access method.\nAccess it by direct link: Not recommended.",
            ),
            StatementGeneratorOutput(
                statements=[
                    "The system can be accessed via VPN."
                ]
            ),
        ),
        (
            StatementGeneratorInput(
                question="My internet speed is slow at night. Is my router broken?",
                answer="Not necessarily. Speeds fluctuate due to network congestion. For instance, in the evening, user traffic can spike by 300% which caused a 50Mbps drop. You should check your ISP status first.",
            ),
            StatementGeneratorOutput(
                statements=[
                    "Slow internet speed does not necessarily indicate a broken router."
                ]
            ),
        )
    ]


class CorrectnessClassifier(
    PydanticPrompt[QuestionAnswerGroundTruth, ClassificationWithReason]
):
    # instruction = "Given a ground truth and an answer statements, analyze each statement and classify them in one of the following categories: TP (true positive): statements that are present in answer that are also directly supported by the one or more statements in ground truth, FP (false positive): statements present in the answer but not directly supported by all statements in the ground truth, FN (false negative): statements present in the ground truth but not directly supported by all statements in the answer. Each statement can only belong to one of the following categories. Provide a reason for each classification."
    instruction = """
Given a list of "Ground Truth Statements" and "Answer Statements", analyze the semantic relationship between them.
Classify the statements into the following categories:

Judge only information required by the question. Match meaning, not wording. First confirm that the entity, event, occurrence number, and referent are the same; then compare the core fact and question-required qualifiers.

TP: Add one TP for each full semantic fact match. The answer must preserve the question-required qualifiers. Paraphrases, summaries, equivalent units (1 minute = 60 seconds), and a valid value within the gold's explicit alternatives or range count as a full match. If the gold says "up or down" or "at least X", any answer satisfying that disjunction or bound is a full match. Do not accept a similar phrase that refers to a different object, event, occurrence, direction, or negation.

PARTIAL: Return one paired item containing both the answer statement and the gold statement when they refer to the same requested entity and attribute and the answer gives a compatible but less complete answer, such as "blue" for the required color "dark blue", or omits one required sub-detail of a compound fact. It must not be a direct contradiction. Do not also list either side of a partial pair in TP, FP, or FN. The scoring code assigns each PARTIAL pair TP +0.5, FP +0.5, and FN +0.5.

FP: Add an FP for a material answer claim that directly contradicts a required gold fact or adds an unsupported qualifier that changes the requested answer. A compatible, unasked descriptive fact is not FP merely because the gold omits it. For example, when the question asks how a worker climbs a ladder, saying that the worker faces the ladder in addition to gripping the rails is not FP if the gold is silent about facing. If a claim is part of a PARTIAL pair, do not list it as FP. Repeated observations across video segments count once; timestamps alone are not facts unless the question asks about those times.

FN: Add an FN for a question-required gold fact that is omitted or contradicted. Do not require coverage of gold background, evidence, derivation, OCR text, or repeated wording. If a gold statement is part of a PARTIAL pair, do not list it as FN.

Contradictory answer claims are FP and the unmet required gold fact is FN; neither is TP. Return each independent semantic fact only once. Each answer fact and each gold fact may appear in at most one of TP, PARTIAL, FP, or FN. Give concise reasons.

For every item in time_comparisons, return one time_alignment item with the same index. same_event is true only when response and reference refer to the same requested event/occurrence. For kind="interval", same_interval_endpoints indicates whether the answer selected the same intended start and end boundaries for that event; it does not mean the numeric timestamps are identical. If the event or intended boundaries are wrong, set the corresponding boolean false. Do not use numeric tolerance here; scoring code applies the stated seconds bands.
"""
    input_model = QuestionAnswerGroundTruth
    output_model = ClassificationWithReason
    examples = [
        (
            QuestionAnswerGroundTruth(
                question="What should be checked to troubleshoot signal noise?",
                answer=[
                    "Check the preamplifier settings.",
                    "Check the cable connections.",
                ],
                ground_truth=[
                    "Verify the preamplifier settings.",
                    "Inspect the cable connections.",
                ],
            ),
            ClassificationWithReason(
                TP=[
                    StatementsWithReason(
                        statement="Check/verify the preamplifier settings.",
                        reason="MATCH: The response and reference express the same requirement; count the pair once.",
                    ),
                    StatementsWithReason(
                        statement="Check/inspect the cable connections.",
                        reason="MATCH: The response and reference express the same requirement; count the pair once.",
                    ),
                ],
                FP=[],
                FN=[],
            ),
        ),
        (
            QuestionAnswerGroundTruth(
                question="视频中工作人员是以什么姿势爬梯子的？",
                answer=[
                    "工作人员面向黄色梯子攀爬。",
                    "工作人员双手交替抓握黄色梯子扶手。",
                    "工作人员双脚踩横档逐级向上攀爬。",
                ],
                ground_truth=[
                    "工作人员紧紧抓住黄色梯子扶手。",
                    "工作人员手部和脚步都随着梯子一节节往上或往下爬。",
                ],
            ),
            ClassificationWithReason(
                TP=[
                    StatementsWithReason(
                        statement="双手抓握黄色梯子扶手。",
                        reason="MATCH：双手抓握扶手满足紧紧抓住扶手的核心事实。",
                    ),
                    StatementsWithReason(
                        statement="双脚踩横档逐级向上攀爬。",
                        reason="MATCH：逐级向上满足基准中的往上或往下这一析取要求。",
                    ),
                ],
                FP=[],
                FN=[],
            ),
        ),
        (
            QuestionAnswerGroundTruth(
                question="有机房电梯应急救援视频中，作业人员穿的工作服和佩戴的头盔分别是什么颜色？",
                answer=[
                    "可见作业人员的工作服是蓝色。",
                    "可见作业人员的头盔是白色。",
                ],
                ground_truth=[
                    "作业人员的工作服是深蓝色。",
                    "作业人员的头盔是白色。",
                ],
            ),
            ClassificationWithReason(
                TP=[
                    StatementsWithReason(
                        statement="可见作业人员的头盔是白色。",
                        reason="MATCH：头盔颜色与 gold 一致。",
                    )
                ],
                PARTIAL=[
                    PartialMatchWithReason(
                        answer_statement="可见作业人员的工作服是蓝色。",
                        reference_statement="作业人员的工作服是深蓝色。",
                        reason="PARTIAL：主体和颜色大类一致，但回答没有给出 gold 要求的深色限定。",
                    )
                ],
                FP=[],
                FN=[],
            ),
        ),
        (
            QuestionAnswerGroundTruth(
                question="How long does the step take?",
                answer=["The step takes 1 minute."],
                ground_truth=["The step takes 60 seconds."],
            ),
            ClassificationWithReason(
                TP=[
                    StatementsWithReason(statement="The step takes 1 minute / 60 seconds.", reason="MATCH: Equivalent units; count the semantic pair once."),
                ],
                FP=[],
                FN=[],
            ),
        ),
        (
            QuestionAnswerGroundTruth(
                question="How long does the step take?",
                answer=["The step takes about 22 seconds."],
                ground_truth=["The step takes 11 seconds."],
            ),
            ClassificationWithReason(
                TP=[],
                FP=[StatementsWithReason(statement="The step takes about 22 seconds.", reason="The duration contradicts 11 seconds.")],
                FN=[StatementsWithReason(statement="The step takes 11 seconds.", reason="The answer does not provide the required 11-second duration.")],
            ),
        ),
        (
            QuestionAnswerGroundTruth(
                question="What is the temperature limit?",
                answer=["The temperature must be at or above 80 °C."],
                ground_truth=["The temperature must stay below 80 °C."],
            ),
            ClassificationWithReason(
                TP=[],
                FP=[StatementsWithReason(statement="The temperature must be at or above 80 °C.", reason="The comparison reverses the required limit.")],
                FN=[StatementsWithReason(statement="The temperature must stay below 80 °C.", reason="The required upper limit is contradicted.")],
            ),
        ),
        # (
        #     QuestionAnswerGroundTruth(
        #         question="What powers the sun and what is its primary function?",
        #         answer=[
        #             "The sun is powered by nuclear fusion, which happens in its core.",
        #             "The primary function of the sun is to provide light to the solar system.",
        #         ],
        #         ground_truth=[
        #             "The sun is powered by nuclear fusion, where hydrogen atoms fuse to form helium.",
        #             "This fusion process in the sun's core releases a tremendous amount of energy.",
        #             "The energy from the sun provides heat and light, which are essential for life on Earth.",
        #             "The sun's light plays a critical role in Earth's climate system.",
        #             "Sunlight helps to drive the weather and ocean currents.",
        #         ],
        #     ),
        #     ClassificationWithReason(
        #         TP=[
        #             StatementsWithReason(
        #                 statement="The primary function of the sun is to provide light to the solar system.",
        #                 reason="This statement is somewhat supported by the ground truth mentioning the sun providing light and its roles, though it focuses more broadly on the sun's energy.",
        #             ),
        #             StatementsWithReason(
        #                 statement="The sun is powered by nuclear fusion, which happens in its core.",
        #                 reason="This statement is directly supported by the ground truth which states that the sun is powered by nuclear fusion, where hydrogen atoms fuse to form helium in its core.",
        #             )
        #         ],
        #         FP=[],
        #         FN=[
        #             StatementsWithReason(
        #                 statement="This fusion process in the sun's core releases a tremendous amount of energy.",
        #                 reason="This process and its significance are not mentioned in the answer.",
        #             ),
        #             StatementsWithReason(
        #                 statement="The energy from the sun provides heat and light, which are essential for life on Earth.",
        #                 reason="The answer only mentions light, omitting the essential aspects of heat and its necessity for life, which the ground truth covers.",
        #             ),
        #             StatementsWithReason(
        #                 statement="The sun's light plays a critical role in Earth's climate system.",
        #                 reason="This broader impact of the sun’s light on Earth's climate system is not addressed in the answer.",
        #             ),
        #             StatementsWithReason(
        #                 statement="Sunlight helps to drive the weather and ocean currents.",
        #                 reason="The effect of sunlight on weather patterns and ocean currents is omitted in the answer.",
        #             ),
        #         ],
        #     ),
        # ),
        # (
        #     QuestionAnswerGroundTruth(
        #         question="What is the boiling point of water?",
        #         answer=[
        #             "The boiling point of water is 100 degrees Celsius at sea level"
        #         ],
        #         ground_truth=[
        #             "The boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit) at sea level.",
        #             "The boiling point of water can change with altitude.",
        #         ],
        #     ),
        #     ClassificationWithReason(
        #         TP=[
        #             StatementsWithReason(
        #                 statement="The boiling point of water is 100 degrees Celsius at sea level",
        #                 reason="This statement is directly supported by the ground truth which specifies the boiling point of water as 100 degrees Celsius at sea level.",
        #             )
        #         ],
        #         FP=[],
        #         FN=[
        #             StatementsWithReason(
        #                 statement="The boiling point of water can change with altitude.",
        #                 reason="This additional information about how the boiling point of water can vary with altitude is not mentioned in the answer.",
        #             )
        #         ],
        #     ),
        # ),
    ]


@dataclass
class AnswerCoreCorrectness(MetricWithLLM, SingleTurnMetric):
    """
    Measures factual answer correctness compared to ground truth.

    Attributes
    ----------
    name: string
        The name of the metrics
    weights:
        Legacy compatibility field; it does not affect the returned correctness score.
    """

    name: str = "answer_correctness"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {"user_input", "response", "reference"}
        }
    )
    output_type = MetricOutputType.CONTINUOUS
    correctness_prompt: PydanticPrompt = field(default_factory=CorrectnessClassifier)
    statement_generator_prompt: PydanticPrompt = field(
        default_factory=CoreStatementGeneratorPrompt
    )
    score_point_extraction_prompt: PydanticPrompt = field(
        default_factory=ScorePointExtractionPrompt
    )
    score_point_coverage_prompt: PydanticPrompt = field(
        default_factory=ScorePointCoveragePrompt
    )
    mode: str = "conclusion"
    weights: list[float] = field(default_factory=lambda: [0.75, 0.25])
    beta: float = 2.0
    answer_similarity: t.Optional[AnswerSimilarity] = None
    max_retries: int = 1
    last_score_details: dict[str, t.Any] = field(default_factory=dict, repr=False)
    def __post_init__(self):
        self.mode = str(self.mode).strip().lower()
        if self.mode not in {"conclusion", "score_points"}:
            raise ValueError(
                "Answer correctness mode must be 'conclusion' or 'score_points'."
            )

        if len(self.weights) != 2:
            raise ValueError(
                "Expects a list of two weights. First for factuality, second for semantic similarity"
            )
        if all([w == 0 for w in self.weights]):
            raise ValueError("At least one weight must be non-zero")
        if not all([w >= 0 for w in self.weights]):
            raise ValueError("Weights must be non-negative")

        if type(self.beta) is not float:
            raise ValueError(
                "Beta must be a float. A beta > 1 gives more weight to recall, while beta < 1 favors precision."
            )

    def _compute_statement_presence(
        self, prediction: ClassificationWithReason
    ) -> float:
        partial_count = len(prediction.PARTIAL)
        tp = len(prediction.TP) + 0.5 * partial_count
        fp = len(prediction.FP) + 0.5 * partial_count
        fn = len(prediction.FN) + 0.5 * partial_count
        score = fbeta_score(tp, fp, fn, self.beta)
        return score

    async def _create_simplified_statements(
        self, question: str, text: str, callbacks: Callbacks, source_role: str = "MODEL RESPONSE"
    ) -> StatementGeneratorOutput:
        assert self.llm is not None, "llm is not set"

        prompt_input = StatementGeneratorInput(
            question=question,
            answer=f"SOURCE ROLE: {source_role}\n{text}",
        )
        statements = await self.statement_generator_prompt.generate(
            llm=self.llm,
            data=prompt_input,
            callbacks=callbacks,
        )

        return statements

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        row = sample.to_dict()
        score = await self._ascore(row, callbacks)
        return score

    async def _score_by_points(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM must be set"

        def as_text(value: t.Any) -> str:
            if value is None:
                return ""
            try:
                if bool(np.isnan(value)):
                    return ""
            except (TypeError, ValueError):
                pass
            text = str(value).strip()
            return "" if text in {"<NA>", "nan"} else text

        question = as_text(row.get("user_input", ""))
        reference = as_text(row.get("reference", ""))
        response = as_text(row.get("response", ""))
        if not reference:
            return np.nan

        extraction = await self.score_point_extraction_prompt.generate(
            llm=self.llm,
            data=ScorePointExtractionInput(
                question=question,
                reference=reference,
            ),
            callbacks=callbacks,
        )
        points = [point.strip() for point in extraction.points if point.strip()]
        if not points:
            logger.warning(
                "No score points could be extracted for question: %s",
                question[:200],
            )
            return np.nan

        coverage = await self.score_point_coverage_prompt.generate(
            llm=self.llm,
            data=ScorePointCoverageInput(
                question=question,
                response=response,
                score_points=points,
            ),
            callbacks=callbacks,
        )
        result_indices = [result.index for result in coverage.results]
        expected_indices = set(range(len(points)))
        if (
            len(result_indices) != len(points)
            or len(set(result_indices)) != len(points)
            or set(result_indices) != expected_indices
        ):
            logger.warning(
                "Invalid score point coverage result for question: %s "
                "(expected %s results, received %s)",
                question[:200],
                len(points),
                len(result_indices),
            )
            return np.nan

        score = sum(result.covered for result in coverage.results) / len(points)
        return float(score)

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM must be set"

        if self.mode == "score_points":
            return await self._score_by_points(row, callbacks)

        # Extract answer and reference conclusions independently.
        question = str(row.get("user_input", "") or "")
        response_text = str(row.get("response", "") or "")
        reference_text = str(row.get("reference", "") or "")
        statements: t.Dict[str, t.List[str]] = {}
        for item in ["response", "reference"]:
            statements_x = await self._create_simplified_statements(
                question,
                response_text if item == "response" else reference_text,
                callbacks,
                source_role="MODEL RESPONSE" if item == "response" else "GOLD REFERENCE",
            )
            statements[item] = [value.strip() for value in statements_x.statements if value.strip()]

        kinds = _requested_time_kinds(question, reference_text)
        temporal_targets: list[TemporalTarget] = []
        temporal_contexts: list[TimeComparisonContext] = []
        discard_temporal_claims = False
        for kind in kinds:
            response_sources = _time_sources(statements["response"], response_text)
            reference_sources = _time_sources(statements["reference"], reference_text)
            response_source = ""
            reference_source = ""
            response_value = None
            reference_value = None
            indirect_response = None
            for source in response_sources:
                candidate = _parse_time_kind(source, kind)
                if candidate is not None and kind == "duration" and candidate.indirect:
                    if indirect_response is None:
                        indirect_response = (candidate, source)
                    continue
                if candidate is not None:
                    response_value = candidate
                    response_source = source
                    break
            if response_value is None and indirect_response is not None:
                response_value, response_source = indirect_response
            for source in reference_sources:
                reference_value = _parse_time_kind(source, kind, reference=True)
                if reference_value is not None:
                    reference_source = source
                    break

            if reference_value is not None and reference_value.approximate and kind != "duration":
                # Approximate point/interval values without enough bounds are N/A.
                # A parseable approximate duration remains a valid duration target.
                temporal_targets.append(
                    TemporalTarget(
                        index=len(temporal_targets), kind=kind,
                        response=response_value, reference=reference_value,
                        response_claim=response_source or "",
                        reference_claim=reference_source,
                        status="na_approximate_gold",
                    )
                )
                discard_temporal_claims = True
                continue

            if reference_value is None:
                # An approximate-only gold time has no stable numeric target. Ignore that
                # time claim on both sides as requested, while retaining the audit reason.
                approximate_gold = any(
                    _APPROX_RE.search(source)
                    and bool(
                        _parse_time_kind(source, kind)
                        or _extract_intervals(source)
                        or _extract_durations(source)
                        or _extract_point_values(source)
                    )
                    for source in reference_sources
                )
                if approximate_gold:
                    temporal_targets.append(
                        TemporalTarget(
                            index=len(temporal_targets), kind=kind, response=response_value,
                            reference=None, response_claim=response_source or "",
                            reference_claim=next((source for source in reference_sources if _APPROX_RE.search(source)), ""),
                            status="na_approximate_gold",
                        )
                    )
                    discard_temporal_claims = True
                continue

            other_kinds = {"duration", "interval", "point"} - {kind}
            wrong_type = response_value is None and any(
                _parse_time_kind(source, other_kind) is not None
                for source in response_sources for other_kind in other_kinds
            )
            target = TemporalTarget(
                index=len(temporal_targets), kind=kind,
                response=response_value, reference=reference_value,
                response_claim=response_source or next(
                    (source for source in response_sources if any(_parse_time_kind(source, other_kind) for other_kind in other_kinds)),
                    "",
                ),
                reference_claim=reference_source,
                status=("ready" if response_value is not None else "wrong_time_type" if wrong_type else "missing"),
                wrong_time_type=wrong_type,
            )
            temporal_targets.append(target)
            discard_temporal_claims = True
            if response_value is not None:
                temporal_contexts.append(
                    TimeComparisonContext(
                        index=target.index, kind=kind,
                        response_claim=target.response_claim,
                        reference_claim=target.reference_claim,
                        response_available=True,
                    )
                )

        answer_for_classifier = list(statements["response"])
        reference_for_classifier = list(statements["reference"])
        if discard_temporal_claims:
            answer_for_classifier = [
                statement for statement in answer_for_classifier
                if not _is_temporal_statement(statement)
            ]
            reference_for_classifier = [
                statement for statement in reference_for_classifier
                if not _is_temporal_statement(statement)
            ]

        should_call_classifier = bool(answer_for_classifier or reference_for_classifier or temporal_contexts)
        prediction: ClassificationWithReason | None = None
        if should_call_classifier:
            prediction = await self.correctness_prompt.generate(
                llm=self.llm,
                data=QuestionAnswerGroundTruth(
                    question=question,
                    answer=answer_for_classifier,
                    ground_truth=reference_for_classifier,
                    time_comparisons=temporal_contexts,
                ),
                callbacks=callbacks,
            )
            if prediction is None:
                self.last_score_details = {"status": "error", "reason": "classifier returned no result"}
                return np.nan

        partial_count = len(prediction.PARTIAL) if prediction else 0
        tp = float(len(prediction.TP) + 0.5 * partial_count) if prediction else 0.0
        fp = float(len(prediction.FP) + 0.5 * partial_count) if prediction else 0.0
        fn = float(len(prediction.FN) + 0.5 * partial_count) if prediction else 0.0
        alignment_by_index = {
            item.index: item for item in prediction.time_alignment
        } if prediction else {}
        temporal_details: list[dict[str, t.Any]] = []
        for target in temporal_targets:
            detail: dict[str, t.Any] = {
                "index": target.index, "kind": target.kind, "status": target.status,
                "response_claim": target.response_claim,
                "reference_claim": target.reference_claim,
                "response": target.response.__dict__ if target.response else None,
                "reference": target.reference.__dict__ if target.reference else None,
            }
            if target.status == "na_approximate_gold":
                detail["match_strength"] = None
                detail["reason"] = "gold 只有约数，且同句没有可推算的精确区间；按 N/A 从两侧移除"
            elif target.status == "missing":
                fn += 1.0
                detail["match_strength"] = 0.0
                detail["reason"] = "回答没有给出题目所问的时间值；仅记 FN"
            elif target.status == "wrong_time_type":
                fp += 1.0
                fn += 1.0
                detail["match_strength"] = 0.0
                detail["reason"] = "回答只给出题目未问的时间类型；该时间要点 m=0"
            else:
                alignment = alignment_by_index.get(target.index)
                match_strength, delta = _temporal_match_score(target, alignment)
                tp += match_strength
                fp += 1.0 - match_strength
                fn += 1.0 - match_strength
                detail["match_strength"] = match_strength
                detail["delta_seconds"] = delta
                detail["time_alignment"] = alignment.model_dump(mode="json") if alignment else None
                if not alignment or not alignment.same_event:
                    detail["reason"] = "事件未能确认相同，时间要点计 0"
                elif target.response and target.response.indirect:
                    detail["reason"] = (
                        "回答只给出视频区间；由端点推导时长，与 gold 区间重叠至少 50% 后，"
                        "按时长误差评分并封顶 0.5"
                    )
                else:
                    detail["reason"] = "时间偏差按视频事件时间档位计分；同一事件由 classifier 判定"
            temporal_details.append(detail)

        has_scored_temporal_target = any(
            target.status != "na_approximate_gold" for target in temporal_targets
        )
        has_scored_content = bool(
            answer_for_classifier or reference_for_classifier or has_scored_temporal_target
        )
        has_only_unscorable_approximate_time = (
            not has_scored_content
            and any(target.status == "na_approximate_gold" for target in temporal_targets)
        )
        if has_only_unscorable_approximate_time:
            score = np.nan
        elif has_scored_content:
            score = float(fbeta_score(tp, fp, fn, self.beta))
        else:
            score = 1.0

        self.last_score_details = {
            "status": "not_applicable" if has_only_unscorable_approximate_time else "success",
            "question": question,
            "response_claims": statements["response"],
            "reference_claims": statements["reference"],
            "classifier_response_claims": answer_for_classifier,
            "classifier_reference_claims": reference_for_classifier,
            "classification": prediction.model_dump(mode="json") if prediction else None,
            "partial_matches": [
                {
                    "answer_statement": item.answer_statement,
                    "reference_statement": item.reference_statement,
                    "match_strength": 0.5,
                    "reason": item.reason,
                }
                for item in prediction.PARTIAL
            ] if prediction else [],
            "temporal_targets": temporal_details,
            "weighted_counts": {"TP": tp, "FP": fp, "FN": fn},
            "beta": self.beta,
            "answer_correctness": score if math.isfinite(score) else None,
        }
        return score


answer_correctness = AnswerCoreCorrectness()
