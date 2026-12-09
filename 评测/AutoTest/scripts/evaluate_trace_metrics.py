#!/usr/bin/env python3
"""Score answerability, answer plans, and QA execution traces."""

from __future__ import annotations

import json
import argparse
import hashlib
import math
import os
import random
import re
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from tqdm import tqdm

try:
    from scripts.answer_status import ANSWERED, EMPTY, PARTIAL_ANSWER, REFUSED, classify_answer_status
    from scripts.evaluate_reference_evidence import _jsonish
    from scripts.evaluation_models import get_evaluation_model
except ModuleNotFoundError:
    from answer_status import ANSWERED, EMPTY, PARTIAL_ANSWER, REFUSED, classify_answer_status
    from evaluate_reference_evidence import _jsonish
    from evaluation_models import get_evaluation_model

try:
    from regression_checkpoint import write_dataframe_atomic
except ImportError:
    from scripts.regression_checkpoint import write_dataframe_atomic

METRIC_COLUMNS = [
    "answerability_handling_score",
    "answer_generation_score",
    "correct_refusal_score",
    "false_refusal_score",
    "unsupported_answer_score",
    "partial_answer_handling_score",
    "clarification_handling_score",
    "intent_prediction_score",
    "predicted_intent_type",
    "intent_prediction_source",
    "gold_intent_type",
    "partial_answer_applicable",
    "answer_status",
    "answer_plan_present",
    "answer_plan_step_count",
    "answer_plan_tool_coverage",
    "answer_plan_quality_score",
    "qa_process_execution_score",
    "retrieval_query_constraint_preservation",
    "cross_modal_evidence_coverage",
    "request_execution_status",
    "request_elapsed_s",
    "ttft",
    "total_cost",
    "token_in",
    "token_out",
    "tool_call_count",
    "knowledge_search_call_count",
    "knowledge_discover_call_count",
    "knowledge_search_durations_s",
    "knowledge_discover_durations_s",
    "thinking_step",
    "trace_metrics_details",
]

_CLARIFICATION_RE = re.compile(
    r"(?:请(?:问|明确|确认|补充|提供)|能否(?:请)?(?:确认|说明|补充)|"
    r"你(?:是指|想问|希望)|可以(?:告诉|补充)|\?？)"
)
_UNIT_FACTORS = {
    "hz": ("frequency", "1"), "khz": ("frequency", "1000"),
    "mhz": ("frequency", "1000000"), "ghz": ("frequency", "1000000000"),
    "v": ("voltage", "1"), "mv": ("voltage", "0.001"), "kv": ("voltage", "1000"),
    "a": ("current", "1"), "ma": ("current", "0.001"), "ua": ("current", "0.000001"),
    "μa": ("current", "0.000001"),
    "m": ("length", "1"), "米": ("length", "1"), "cm": ("length", "0.01"),
    "厘米": ("length", "0.01"), "mm": ("length", "0.001"), "毫米": ("length", "0.001"),
    "um": ("length", "0.000001"), "μm": ("length", "0.000001"),
    "µm": ("length", "0.000001"), "nm": ("length", "0.000000001"),
    "s": ("time", "1"), "秒": ("time", "1"), "ms": ("time", "0.001"),
    "us": ("time", "0.000001"), "μs": ("time", "0.000001"),
    "µs": ("time", "0.000001"), "分钟": ("time", "60"), "分": ("time", "60"),
    "h": ("time", "3600"), "小时": ("time", "3600"),
    "%": ("percent", "1"), "℃": ("temperature_c", "1"),
    "°c": ("temperature_c", "1"), "摄氏度": ("temperature_c", "1"),
    "w": ("power", "1"), "kw": ("power", "1000"),
    "瓦": ("power", "1"), "千瓦": ("power", "1000"),
}
_QUANTITY_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9.])(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>"
    + "|".join(re.escape(unit) for unit in sorted(_UNIT_FACTORS, key=len, reverse=True))
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)
_MODEL_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9._/-]*[A-Za-z])(?=[A-Za-z0-9._/-]*\d)"
    r"[A-Za-z0-9][A-Za-z0-9._/-]{1,}(?![A-Za-z0-9])"
)
_QUALIFIER_ALIASES = {
    "minimum": ("至少", "不少于", "不低于", "大于等于", ">=", "at least", "no less than", "minimum"),
    "maximum": ("不超过", "不能超过", "不得超过", "至多", "最多", "不高于", "小于等于", "<=", "at most", "no more than", "maximum"),
    "greater_than": ("大于", "超过", "高于", ">", "greater than", "more than"),
    "less_than": ("小于", "低于", "少于", "<", "less than", "fewer than"),
    "only": ("仅", "只有", "只允许", "只需", "only", "exclusively"),
    "negation": ("不得", "不要", "不能", "不支持", "不允许", "不需要", "无法", "没有", "未能", "未曾", "禁止", "非", "not", "no", "without", "cannot", "never"),
    "before": ("之前", "以前", "早于", "before", "prior to"),
    "after": ("之后", "以后", "晚于", "after", "following"),
    "recent": ("最近", "近期", "latest", "recent"),
}
_PLANNABLE_TOOLS = (
    "knowledge_discover", "knowledge_search", "document_inspect", "video_inspect", "read_file"
)
_DEFAULT_EVAL_MODEL = get_evaluation_model()
_SILICONFLOW_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
_PLAN_FLOW_CACHE_VERSION = 2
_INSPECT_TOOL_FAMILIES = {
    "document": {"document_inspect", "text_inspect"},
    "video": {"video_inspect", "list_video_segment"},
    "image": {"image_inspect"},
}
_SUCCESS_TOOL_STATUSES = {"completed", "complete", "success", "succeeded", "ok"}
_FAILED_RUN_STATUSES = {
    "failed", "error", "incomplete", "interrupted", "cancelled", "canceled",
    "timeout", "timed_out", "aborted", "api_error", "empty_answer",
}
_SUCCESS_RUN_STATUSES = {"success", "succeeded", "ok", "completed", "200"}

# The answer_plan question_type enum is deliberately kept at ten-way resolution.
# Do not collapse factual/explanation/synthesis or comparison/recommendation.
_INTENT_TYPES = (
    "factual", "explanation", "comparison", "procedure", "diagnosis",
    "evaluation", "collection", "recommendation", "synthesis", "planning",
)
_INTENT_METRIC_COLUMNS = {
    "intent_prediction_score",
    "predicted_intent_type",
    "intent_prediction_source",
    "gold_intent_type",
}
_PLAN_FLOW_METRIC_COLUMNS = {"answer_plan_quality_score", "qa_process_execution_score"}
_TRACE_PERFORMANCE_COLUMNS = {
    "request_execution_status", "request_elapsed_s", "ttft", "total_cost",
    "token_in", "token_out", "tool_call_count", "knowledge_search_call_count",
    "knowledge_discover_call_count", "knowledge_search_durations_s",
    "knowledge_discover_durations_s", "thinking_step",
}


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _tool_performance(row: pd.Series) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = _jsonish(row.get("metadata"))
    records = metadata.get("tool_call_records") if isinstance(metadata, dict) else None
    if not isinstance(records, list):
        return {}, {"status": "trace_missing"}
    result, details = {}, {}
    observations, observation_error = _langfuse_tool_observations(metadata, records)
    for name in ("knowledge_search", "knowledge_discover"):
        calls = [r for r in records if isinstance(r, dict) and r.get("name") == name]
        durations = []
        for call in calls:
            try:
                start = datetime.fromisoformat(str(call["start_time"]).replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(call["end_time"]).replace("Z", "+00:00"))
                duration = (end - start).total_seconds()
                if duration >= 0:
                    durations.append(round(duration, 6))
            except (KeyError, ValueError, TypeError):
                continue
        source = "platform_events"
        if len(durations) < len(calls) and name in observations:
            observed = observations[name]
            if len(observed) == len(calls):
                durations = observed
                source = "langfuse"
        result[f"{name}_call_count"] = len(calls)
        result[f"{name}_durations_s"] = json.dumps(durations)
        details[name] = {"calls": len(calls), "durations_available": len(durations),
                         "durations_missing": len(calls) - len(durations), "source": source,
                         "langfuse_error": observation_error}
    return result, details


def _langfuse_tool_observations(metadata: dict[str, Any], records: list[Any]) -> tuple[dict[str, list[float]], str | None]:
    wanted = [r for r in records if isinstance(r, dict) and r.get("name") in {"knowledge_search", "knowledge_discover"}]
    if not wanted or all(r.get("start_time") and r.get("end_time") for r in wanted):
        return {}, None
    trace_id = str(metadata.get("langfuse_trace_id") or "").strip()
    url = os.getenv("LANGFUSE_BASE_URL", "").rstrip("/")
    public = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    secret = os.getenv("LANGFUSE_SECRET_KEY", "")
    if not all((trace_id, url, public, secret)):
        return {}, "langfuse_configuration_or_trace_id_missing"
    if re.fullmatch(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", trace_id):
        trace_id, error = _resolve_langfuse_trace_id(metadata, trace_id, url, public, secret)
        if not trace_id:
            return {}, error
    result: dict[str, dict[str, list[float]]] = {
        name: {"TOOL": [], "SPAN": []} for name in ("knowledge_search", "knowledge_discover")
    }
    try:
        observations = None
        try:
            response = requests.get(url + "/api/public/traces/" + quote(trace_id, safe=""), auth=(public, secret), timeout=30)
            response.raise_for_status()
            trace = response.json()
            candidate = trace.get("observations")
            if isinstance(candidate, list) and candidate and all(isinstance(item, dict) for item in candidate):
                observations = candidate
        except (requests.RequestException, ValueError, TypeError, KeyError):
            pass
        if observations is None:
            observations = []
            page = 1
            while True:
                response = requests.get(url + "/api/public/observations", params={"traceId": trace_id, "page": page, "limit": 100}, auth=(public, secret), timeout=30)
                response.raise_for_status()
                payload = response.json()
                observations.extend(payload.get("data", []))
                if page >= int(payload.get("meta", {}).get("totalPages", 1)):
                    break
                page += 1
        for obs in observations:
            if not isinstance(obs, dict):
                continue
            name = obs.get("name")
            observation_type = str(obs.get("type", "")).upper()
            if name not in result or observation_type not in {"TOOL", "SPAN"}:
                continue
            try:
                start = datetime.fromisoformat(str(obs["startTime"]).replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(obs["endTime"]).replace("Z", "+00:00"))
                duration = (end - start).total_seconds()
                if duration >= 0:
                    result[name][observation_type].append(round(duration, 6))
            except (KeyError, TypeError, ValueError):
                continue
        durations = {name: values["TOOL"] or values["SPAN"] for name, values in result.items()}
        return durations, None if any(durations.values()) else "langfuse_tool_spans_not_found"
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return {}, "langfuse_observation_fetch_failed"


def _resolve_langfuse_trace_id(metadata: dict[str, Any], run_id: str, url: str, public: str, secret: str) -> tuple[str | None, str | None]:
    """Resolve platform UUID using the Langfuse trace's viknow_run_id metadata."""
    trace_name = _text(metadata.get("trace_name"))
    if not trace_name:
        return None, "langfuse_trace_name_missing_for_run_id"
    params: dict[str, Any] = {"name": trace_name, "limit": 100}
    started = metadata.get("run_started_at")
    if started:
        try:
            moment = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
            if moment.tzinfo is None:
                return None, "run_started_at_timezone_missing"
            moment = moment.astimezone(timezone.utc)
            params["fromTimestamp"] = (moment - timedelta(minutes=5)).isoformat()
            params["toTimestamp"] = (moment + timedelta(minutes=5)).isoformat()
        except (ValueError, TypeError):
            return None, "run_started_at_invalid"
    matches: list[str] = []
    try:
        for page in range(1, 6):
            response = requests.get(url + "/api/public/traces", params={**params, "page": page}, auth=(public, secret), timeout=30)
            response.raise_for_status()
            payload = response.json()
            for trace in payload.get("data", []):
                details = trace.get("metadata") if isinstance(trace, dict) else None
                if isinstance(details, dict) and details.get("viknow_run_id") == run_id and trace.get("id"):
                    matches.append(str(trace["id"]))
            if page >= int(payload.get("meta", {}).get("totalPages", 1)):
                if len(set(matches)) == 1:
                    return matches[0], None
                return None, "langfuse_run_id_ambiguous" if matches else "langfuse_run_id_not_found"
        return None, "langfuse_run_id_lookup_truncated"
    except (requests.RequestException, ValueError, TypeError, KeyError):
        return None, "langfuse_run_id_lookup_failed"


def _exact_label(value: Any) -> str:
    """Read a label without trimming; model-side enum IDs must match exactly."""
    return "" if value is None else value if isinstance(value, str) else str(value)


def _label_bool(value: Any) -> bool | None:
    text = _text(value).casefold()
    if text in {"1", "true", "yes", "y", "是", "可答", "能回答", "answerable"}:
        return True
    if text in {"0", "false", "no", "n", "否", "不可答", "不能回答", "unanswerable"}:
        return False
    return None


def _call_parts(row: pd.Series) -> tuple[list[dict[str, Any]], list[str]]:
    metadata = _jsonish(row.get("metadata"))
    records = metadata.get("tool_call_records") if isinstance(metadata, dict) else None
    if isinstance(records, list) and records:
        calls: list[dict[str, Any]] = []
        for record in records:
            if not isinstance(record, dict):
                continue
            function = record.get("function") if isinstance(record.get("function"), dict) else record
            name = _text(record.get("name") or function.get("name"))
            arguments = _jsonish(record.get("arguments", function.get("arguments")))
            calls.append({
                "name": name,
                "arguments": arguments if isinstance(arguments, (dict, list)) else {},
            })
        if calls:
            return calls, [call["name"] for call in calls if call["name"]]

    messages = _jsonish(row.get("context"))
    if not isinstance(messages, list):
        return [], []
    calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls", []) or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            arguments = _jsonish(function.get("arguments"))
            calls.append({
                "name": _text(function.get("name")),
                "arguments": arguments if isinstance(arguments, (dict, list)) else {},
            })
    names = [call["name"] for call in calls if call["name"]]
    return calls, names


def _context_call_parts(row: pd.Series) -> tuple[list[dict[str, Any]], list[str]]:
    """Read model tool-call arguments from Stage1 context, without metadata fallback."""
    messages = _jsonish(row.get("context"))
    if not isinstance(messages, list):
        return [], []
    calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls", []) or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            arguments = _jsonish(function.get("arguments"))
            calls.append({
                "name": _text(function.get("name")),
                "arguments": arguments if isinstance(arguments, (dict, list)) else {},
            })
    names = [call["name"] for call in calls if call["name"]]
    return calls, names


def _plan_steps(value: Any) -> list[str]:
    if isinstance(value, dict):
        for key in ("steps", "plan", "actions", "workflow"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [json.dumps(step, ensure_ascii=False) if isinstance(step, (dict, list)) else _text(step) for step in nested]
        return []
    if isinstance(value, list):
        return [json.dumps(step, ensure_ascii=False) if isinstance(step, (dict, list)) else _text(step) for step in value]
    return []


def _last_plan_steps(calls: list[dict[str, Any]]) -> tuple[list[str], str]:
    """Use the last returned plan snapshot, including revisions and closing records."""
    plan_calls = [call for call in calls if call.get("name") == "answer_plan"]
    if not plan_calls:
        return [], "plan_missing"
    for call in plan_calls[-1:]:
        result = _jsonish(call.get("result"))
        if not isinstance(result, dict):
            continue
        data = result.get("data") if isinstance(result.get("data"), dict) else result
        plan = data.get("answer_plan") if isinstance(data.get("answer_plan"), dict) else data
        context = plan.get("context") if isinstance(plan.get("context"), dict) else plan
        steps = context.get("steps")
        if isinstance(steps, list):
            return [text for step in steps if isinstance(step, dict)
                    and (text := _text(step.get("step_text")))], "last_plan_result"
    return [], "plan_result_missing" if plan_calls else "plan_missing"


def _secondary_intent_labels(value: Any, primary: str) -> tuple[list[str], list[str]]:
    parsed = _jsonish(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        return [], [str(value)] if value not in (None, "") else []
    valid: list[str] = []
    invalid: list[str] = []
    for item in parsed:
        if isinstance(item, str) and item in _INTENT_TYPES and item != primary:
            if item not in valid:
                valid.append(item)
        else:
            invalid.append(str(item))
    return valid, invalid


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _evaluation_input(row: pd.Series) -> dict[str, Any]:
    evidence = _jsonish(row.get("reference_contexts"))
    if evidence is None:
        evidence = _jsonish(row.get("reference_evidence"))
    return {
        "question_id": _text(row.get("question_id")),
        "question": _text(row.get("user_input")),
        "reference_answer": _text(row.get("reference")),
        "question_type": _text(row.get("question_type") or row.get("synthesizer_name")),
        "gold_evidence": evidence,
    }


def _input_fingerprint(value: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _load_checklist_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": _PLAN_FLOW_CACHE_VERSION, "items": {}}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": _PLAN_FLOW_CACHE_VERSION, "items": {}}
    if not isinstance(value, dict) or not isinstance(value.get("items"), dict):
        return {"schema_version": _PLAN_FLOW_CACHE_VERSION, "items": {}}
    if value.get("schema_version") != _PLAN_FLOW_CACHE_VERSION:
        return {"schema_version": _PLAN_FLOW_CACHE_VERSION, "items": {}}
    return value


def _save_checklist_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _response_json(api_response: dict[str, Any]) -> dict[str, Any]:
    try:
        content = api_response["choices"][0]["message"].get("content", "")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"judge response structure invalid: {exc}") from exc
    text = str(content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("judge response must be a JSON object")
    return result


def _call_plan_flow_judge(
    messages: list[dict[str, str]], model: str, *, step: str,
    max_retries: int = 3, request_timeout: int = 150,
) -> dict[str, Any]:
    max_retries = max(1, int(max_retries))
    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("missing SILICONFLOW_API_KEY")
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
    }
    last_error: Exception | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        try:
            response = requests.post(
                _SILICONFLOW_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=request_timeout,
            )
            if response.status_code == 200:
                return _response_json(response.json())
            error = RuntimeError(f"{step} HTTP {response.status_code}: {response.text[:300]}")
            if response.status_code != 429 and not 500 <= response.status_code < 600:
                raise error
            last_error = error
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
        if attempt < max_retries:
            delay = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)
            print(f"[WARN] {step} attempt {attempt}/{max_retries}: {last_error}; retry in {delay:.1f}s")
            time.sleep(delay)
    raise RuntimeError(f"{step} failed after {max_retries} attempts: {last_error}")


def _checklist_prompt(source: dict[str, Any]) -> list[dict[str, str]]:
    system = """你是问答流程评测标准生成器。只根据题目、标答和 gold evidence 为这道题生成稳定的评测清单，不评价任何被测模型。
要求：
1. 把标答拆成最少但充分的必需子目标；不同合理解题路径应能命中同一子目标，不要编造唯一标准步骤。
2. 只有确实存在逻辑先决关系时才列 dependencies，允许独立子目标按任意顺序完成。
3. 有 gold evidence 或题目明显要求知识库事实时 requires_search=true；否则按任务判断。需要从文档/视频/图片内容中读取细节时，列出 inspect_modalities（document/video/image）；仅靠检索结果即可回答时可为空。
4. requires_plan 仅在需要拆成多个子目标或有必要执行顺序时为 true；简单单步查询可为 false。answer_required 固定为 true。
5. search_subgoal_ids 只列必须通过检索完成的子目标。所有标识必须唯一。
只返回 JSON：{"requires_plan":bool,"required_subgoals":[{"id":"S1","description":"..."}],"dependencies":[{"before":"S1","after":"S2"}],"requires_search":bool,"search_subgoal_ids":["S1"],"inspect_modalities":["document"],"answer_required":true,"notes":"..."}。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _canonical_json(source)},
    ]


def _normalize_checklist(value: dict[str, Any]) -> dict[str, Any]:
    raw_subgoals = value.get("required_subgoals")
    subgoals: list[dict[str, str]] = []
    if isinstance(raw_subgoals, list):
        for index, item in enumerate(raw_subgoals, start=1):
            if isinstance(item, dict):
                description = _text(item.get("description") or item.get("text"))
                subgoal_id = _text(item.get("id")) or f"S{index}"
            else:
                description = _text(item)
                subgoal_id = f"S{index}"
            if description:
                subgoals.append({"id": subgoal_id, "description": description})
    goal_ids = [item["id"] for item in subgoals]
    if len(goal_ids) != len(set(goal_ids)):
        raise ValueError("gold checklist has duplicate required_subgoal ids")
    ids = set(goal_ids)
    dependencies: list[dict[str, str]] = []
    raw_dependencies = value.get("dependencies")
    if isinstance(raw_dependencies, list):
        for edge in raw_dependencies:
            if not isinstance(edge, dict):
                continue
            before, after = _text(edge.get("before")), _text(edge.get("after"))
            if before in ids and after in ids and before != after:
                dependencies.append({"before": before, "after": after})
    modalities = value.get("inspect_modalities")
    modalities = list(dict.fromkeys([
        item for item in modalities
        if isinstance(item, str) and item in _INSPECT_TOOL_FAMILIES
    ])) if isinstance(modalities, list) else []
    search_ids = value.get("search_subgoal_ids")
    search_ids = list(dict.fromkeys(
        item for item in search_ids if isinstance(item, str) and item in ids
    )) if isinstance(search_ids, list) else []
    plan_value = _label_bool(value.get("requires_plan"))
    search_value = _label_bool(value.get("requires_search"))
    if plan_value is None or search_value is None:
        raise ValueError("gold checklist must define boolean requires_plan and requires_search")
    requires_plan = plan_value
    requires_search = search_value
    if requires_search and not search_ids:
        search_ids = [item["id"] for item in subgoals]
    if not subgoals:
        raise ValueError("gold checklist has no required subgoals")
    return {
        "requires_plan": requires_plan,
        "required_subgoals": subgoals,
        "dependencies": dependencies,
        "requires_search": requires_search,
        "search_subgoal_ids": search_ids,
        "inspect_modalities": modalities,
        "answer_required": True,
        "notes": _text(value.get("notes")),
    }


def _get_gold_checklist(
    row: pd.Series, cache: dict[str, Any], cache_path: Path, model: str,
    max_retries: int, request_timeout: int,
) -> tuple[dict[str, Any], bool, str]:
    source = _evaluation_input(row)
    fingerprint = _input_fingerprint(source)
    question_id = source["question_id"] or fingerprint[:24]
    cached = cache["items"].get(question_id)
    if isinstance(cached, dict) and cached.get("fingerprint") == fingerprint:
        checklist = cached.get("checklist")
        if isinstance(checklist, dict):
            return checklist, True, question_id
    raw = _call_plan_flow_judge(
        _checklist_prompt(source), model, step=f"plan_flow_checklist:{question_id}",
        max_retries=max_retries, request_timeout=request_timeout,
    )
    checklist = _normalize_checklist(raw)
    cache["items"][question_id] = {"fingerprint": fingerprint, "checklist": checklist}
    _save_checklist_cache(cache_path, cache)
    return checklist, False, question_id


def _manual_plan_checklist(row: pd.Series) -> tuple[dict[str, Any] | None, str | None]:
    """Read human-authored plan gold from the dataset's required_subgoals column."""
    if "required_subgoals" not in row.index:
        return None, None
    raw = _jsonish(row.get("required_subgoals"))
    if not isinstance(raw, list):
        return None, "required_subgoals_not_json_array"

    subgoals: list[dict[str, str]] = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            subgoal_id = _text(item.get("id")) or f"S{index}"
            description = _text(item.get("description") or item.get("text"))
        elif isinstance(item, str):
            subgoal_id = f"S{index}"
            description = _text(item)
        else:
            return None, f"required_subgoals_invalid_item:{index}"
        if not description:
            return None, f"required_subgoals_empty_item:{index}"
        subgoals.append({"id": subgoal_id, "description": description})
    if not subgoals:
        return None, "required_subgoals_empty"

    ids = [item["id"] for item in subgoals]
    if len(ids) != len(set(ids)):
        return None, "required_subgoals_duplicate_ids"

    return {
        "requires_plan": True,
        "required_subgoals": subgoals,
        "dependencies": [],
        "requires_search": False,
        "search_subgoal_ids": [],
        "inspect_modalities": [],
        "answer_required": True,
        "notes": "human_required_subgoals",
    }, None


def _trace_tool_calls(row: pd.Series) -> tuple[list[dict[str, Any]], bool]:
    metadata = _jsonish(row.get("metadata"))
    metadata = metadata if isinstance(metadata, dict) else {}
    messages = _jsonish(row.get("context"))
    messages = messages if isinstance(messages, list) else []
    result_by_id: dict[str, str] = {
        _text(message.get("tool_call_id")): _text(message.get("content"))
        for message in messages
        if isinstance(message, dict) and message.get("role") == "tool" and _text(message.get("tool_call_id"))
    }
    context_calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls", []) or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            args = _jsonish(function.get("arguments"))
            context_calls.append({
                "id": _text(call.get("id")),
                "name": _text(function.get("name")),
                "arguments": args if isinstance(args, (dict, list)) else {},
                "status": "completed" if _text(call.get("id")) in result_by_id else "unknown",
                "result": result_by_id.get(_text(call.get("id")), ""),
            })

    records = metadata.get("tool_call_records")
    if isinstance(records, list):
        calls: list[dict[str, Any]] = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            function = record.get("function") if isinstance(record.get("function"), dict) else record
            call_id = _text(record.get("id") or function.get("id"))
            args = _jsonish(record.get("arguments", function.get("arguments")))
            status = _text(record.get("status")).casefold()
            if not status and call_id in result_by_id:
                status = "completed"
            calls.append({
                "index": index,
                "id": call_id,
                "name": _text(record.get("name") or function.get("name")),
                "arguments": args if isinstance(args, (dict, list)) else {},
                "status": status or "unknown",
                "result": result_by_id.get(call_id, ""),
            })
        if calls:
            return calls, True
    if context_calls:
        return [dict(item, index=index) for index, item in enumerate(context_calls)], True
    if isinstance(records, list):
        return [], True
    # Metadata may contain only performance fields and is not enough to prove
    # that a missing tool-call list means the model made no calls. A recorded
    # (possibly empty) tool_call_records list or a non-empty conversation is
    # observable trace data.
    trace_available = isinstance(metadata.get("tool_call_records"), list) or bool(messages)
    return [], trace_available


def _plan_judge_prompt(
    checklist: dict[str, Any], plan_steps: list[str], calls: list[dict[str, Any]],
) -> list[dict[str, str]]:
    search_calls = [
        {"index": call["index"], "query": _text(call.get("arguments", {}).get("query"))}
        for call in calls
        if call.get("name") == "knowledge_search" and isinstance(call.get("arguments"), dict)
    ]
    payload = {
        "checklist": checklist,
        "plan_steps": [{"index": index, "text": step} for index, step in enumerate(plan_steps)],
        "search_calls": search_calls,
    }
    system = """你是问答计划与检索流程的语义匹配裁判。只做结构化对应，不评答案正确性，不因为计划措辞不同而扣分。
对每个 plan step：将其映射到实际覆盖的 required_subgoals；只要映射到一个或多个必需目标，relevance 就取 required；acceptable 仅用于未覆盖必需目标但合理有帮助的辅助步骤；off_topic 表示偏题/矛盾。一个步骤可覆盖多个目标。
对每个 knowledge_search 调用：根据 query 判断它对应哪些 search_subgoal_ids；没有 query 或无关时返回空数组。
不要按实际检索结果是否命中判断 query 是否相关。只返回 JSON：{"step_judgments":[{"step_index":0,"matched_subgoals":["S1"],"relevance":"required|acceptable|off_topic","reason":"..."}],"search_judgments":[{"call_index":1,"matched_subgoals":["S1"],"reason":"..."}]}。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _canonical_json(payload)},
    ]


def _normalize_plan_judgment(value: dict[str, Any], step_count: int, calls: list[dict[str, Any]]) -> dict[str, Any]:
    valid_ids = {call["index"] for call in calls if call.get("name") == "knowledge_search"}
    step_judgments: dict[int, dict[str, Any]] = {}
    raw_steps = value.get("step_judgments")
    if isinstance(raw_steps, list):
        for item in raw_steps:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("step_index"))
            except (TypeError, ValueError):
                continue
            if not 0 <= index < step_count:
                continue
            relevance = _text(item.get("relevance")).casefold()
            if relevance not in {"required", "acceptable", "off_topic"}:
                raise ValueError(f"plan judge returned invalid relevance for step {index}")
            subgoals = item.get("matched_subgoals")
            step_judgments[index] = {
                "matched_subgoals": [str(x) for x in subgoals if isinstance(x, (str, int))] if isinstance(subgoals, list) else [],
                "relevance": relevance,
                "reason": _text(item.get("reason")),
            }
    if set(step_judgments) != set(range(step_count)):
        raise ValueError("plan judge omitted one or more plan steps")
    search_judgments: dict[int, dict[str, Any]] = {}
    raw_searches = value.get("search_judgments")
    if isinstance(raw_searches, list):
        for item in raw_searches:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("call_index"))
            except (TypeError, ValueError):
                continue
            if index not in valid_ids:
                continue
            subgoals = item.get("matched_subgoals")
            search_judgments[index] = {
                "matched_subgoals": [str(x) for x in subgoals if isinstance(x, (str, int))] if isinstance(subgoals, list) else [],
                "reason": _text(item.get("reason")),
            }
    return {
        "step_judgments": step_judgments,
        "search_judgments": search_judgments,
    }


def _compute_plan_score(
    checklist: dict[str, Any], plan_steps: list[str], judgment: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    if not checklist.get("requires_plan"):
        return None, {"status": "not_applicable", "reason": "plan_not_required"}
    subgoals = checklist.get("required_subgoals", [])
    required_ids = [item["id"] for item in subgoals if isinstance(item, dict) and item.get("id")]
    if not required_ids:
        return None, {"status": "data_missing", "reason": "required_subgoals_missing"}
    if not plan_steps:
        return 0.0, {
            "status": "scored", "subgoal_coverage": 0.0,
            "order_compliance": 0.0 if checklist.get("dependencies") else 1.0,
            "step_relevance": 0.0, "score": 0.0,
            "reason": "answer_plan_start_steps_missing",
        }

    step_judgments = judgment.get("step_judgments", {})
    matched_ids: set[str] = set()
    first_step_for_id: dict[str, int] = {}
    relevant_steps = 0
    for index in range(len(plan_steps)):
        item = step_judgments.get(index, {})
        relevance = item.get("relevance")
        if relevance in {"required", "acceptable"}:
            relevant_steps += 1
        ids = (
            [item_id for item_id in item.get("matched_subgoals", []) if item_id in required_ids]
            if relevance == "required" else []
        )
        matched_ids.update(ids)
        for item_id in ids:
            first_step_for_id.setdefault(item_id, index)
    coverage = len(matched_ids) / len(required_ids)
    dependencies = checklist.get("dependencies", [])
    if dependencies:
        satisfied = sum(
            1 for edge in dependencies
            if first_step_for_id.get(edge["before"], math.inf) <= first_step_for_id.get(edge["after"], -1)
        )
        order = satisfied / len(dependencies)
    else:
        satisfied, order = 0, 1.0
    relevance = relevant_steps / len(plan_steps)
    score = (coverage + order + relevance) / 3
    details = {
        "status": "scored",
        "subgoal_coverage": round(coverage, 6),
        "order_compliance": round(order, 6),
        "dependency_count": len(dependencies),
        "satisfied_dependency_count": satisfied,
        "step_relevance": round(relevance, 6),
        "matched_subgoals": sorted(matched_ids),
        "step_judgments": [
            {"step_index": index, **step_judgments.get(index, {})}
            for index in range(len(plan_steps))
        ],
        "score": round(score, 6),
    }
    return round(score, 6), details


def _compute_manual_plan_score(
    checklist: dict[str, Any], plan_steps: list[str], judgment: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    """Score human gold subgoals like answer-correctness score points."""
    subgoals = checklist.get("required_subgoals", [])
    valid_subgoals = [
        item for item in subgoals
        if isinstance(item, dict) and item.get("id") and item.get("description")
    ]
    if not valid_subgoals:
        return None, {"status": "data_missing", "reason": "required_subgoals_missing"}

    required_ids = [item["id"] for item in valid_subgoals]
    if not plan_steps:
        return 0.0, {
            "status": "scored",
            "scoring_method": "manual_required_subgoal_coverage",
            "covered_subgoals": 0,
            "required_subgoal_count": len(required_ids),
            "subgoal_coverage": 0.0,
            "matched_subgoals": [],
            "missing_subgoals": valid_subgoals,
            "step_relevance": 0.0,
            "score": 0.0,
            "reason": "answer_plan_steps_missing",
        }

    step_judgments = judgment.get("step_judgments", {})
    matched_ids: set[str] = set()
    relevant_steps = 0
    for index in range(len(plan_steps)):
        item = step_judgments.get(index, {})
        relevance = item.get("relevance")
        if relevance in {"required", "acceptable"}:
            relevant_steps += 1
        if relevance == "required":
            matched_ids.update(
                item_id for item_id in item.get("matched_subgoals", [])
                if item_id in required_ids
            )

    coverage = len(matched_ids) / len(required_ids)
    missing = [item for item in valid_subgoals if item["id"] not in matched_ids]
    details = {
        "status": "scored",
        "scoring_method": "manual_required_subgoal_coverage",
        "covered_subgoals": len(matched_ids),
        "required_subgoal_count": len(required_ids),
        "subgoal_coverage": round(coverage, 6),
        "matched_subgoals": sorted(matched_ids),
        "missing_subgoals": missing,
        "step_relevance": round(relevant_steps / len(plan_steps), 6),
        "step_judgments": [
            {"step_index": index, "text": plan_steps[index], **step_judgments.get(index, {})}
            for index in range(len(plan_steps))
        ],
        "score": round(coverage, 6),
    }
    return round(coverage, 6), details


def _flow_result(
    row: pd.Series, checklist: dict[str, Any], calls: list[dict[str, Any]],
    trace_available: bool, judgment: dict[str, Any] | None,
    *, cached_search_stage: dict[str, Any] | None = None,
) -> tuple[float | None, dict[str, Any]]:
    if not trace_available:
        return None, {"status": "data_missing", "reason": "trace_missing"}

    successful = [
        call for call in calls
        if _text(call.get("status")).casefold() in _SUCCESS_TOOL_STATUSES
    ]
    stages: dict[str, dict[str, Any]] = {}
    search_subgoals = checklist.get("search_subgoal_ids", [])
    search_required = bool(checklist.get("requires_search"))
    search_calls = [call for call in calls if call.get("name") == "knowledge_search"]
    search_call_judgments = (judgment or {}).get("search_judgments", {})
    successful_searches = [call for call in successful if call.get("name") == "knowledge_search"]
    matched_search_ids: set[str] = set()
    relevant_search_calls: list[int] = []
    for call in successful_searches:
        judged = search_call_judgments.get(call["index"], {})
        matched = set(judged.get("matched_subgoals", []))
        matched.intersection_update(search_subgoals)
        if matched:
            matched_search_ids.update(matched)
            relevant_search_calls.append(call["index"])
    if search_required:
        if cached_search_stage is not None:
            if not all(k in cached_search_stage for k in ("matched_search_subgoals", "required_search_subgoals", "relevant_call_indices")) or set(cached_search_stage["required_search_subgoals"]) != set(search_subgoals):
                return None, {"status": "data_missing", "reason": "cached_search_judgment_invalid", "stages": stages}
            matched_search_ids = set(cached_search_stage["matched_search_subgoals"]) & set(search_subgoals)
            successful_indices = {call["index"] for call in successful_searches}
            relevant_search_calls = [idx for idx in cached_search_stage["relevant_call_indices"] if idx in successful_indices]
            if matched_search_ids and not relevant_search_calls:
                return None, {"status": "data_missing", "reason": "cached_search_judgment_invalid", "stages": stages}
        else:
            missing_judgments = [
                call["index"] for call in successful_searches
                if call["index"] not in search_call_judgments
            ]
            if missing_judgments:
                return None, {
                    "status": "data_missing",
                    "reason": "search_query_relevance_judgment_missing",
                    "unjudged_successful_search_indices": missing_judgments,
                    "stages": stages,
                }
        search_pass = bool(search_subgoals) and set(search_subgoals).issubset(matched_search_ids)
        stages["search"] = {
            "required": True,
            "passed": search_pass,
            "relevant_call_indices": relevant_search_calls,
            "matched_search_subgoals": sorted(matched_search_ids),
            "required_search_subgoals": search_subgoals,
            "reason": "required_relevant_search_missing_or_failed" if not search_pass else "",
        }

    inspect_modalities = checklist.get("inspect_modalities", [])
    if inspect_modalities:
        inspect_calls = [call for call in calls if call.get("name") in set().union(*_INSPECT_TOOL_FAMILIES.values())]
        passed_modalities: list[str] = []
        for modality in inspect_modalities:
            family = _INSPECT_TOOL_FAMILIES.get(modality, set())
            candidates = [call for call in successful if call.get("name") in family]
            if candidates:
                passed_modalities.append(modality)
        inspect_pass = set(inspect_modalities).issubset(set(passed_modalities))
        stages["inspect"] = {
            "required": True,
            "passed": inspect_pass,
            "required_modalities": inspect_modalities,
            "passed_modalities": passed_modalities,
            "call_indices": [call["index"] for call in inspect_calls],
            "reason": "required_inspect_missing_or_failed" if not inspect_pass else "",
        }

    response = _text(row.get("response"))
    request_status = _text(row.get("request_status") or row.get("request_execution_status")).casefold()
    metadata = _jsonish(row.get("metadata"))
    metadata = metadata if isinstance(metadata, dict) else {}
    run_status = _text(metadata.get("run_status")).casefold()
    request_error = _text(row.get("request_error"))
    explicit_failure = (
        bool(request_error)
        or request_status in _FAILED_RUN_STATUSES
        or run_status in _FAILED_RUN_STATUSES
        or (bool(request_status) and request_status not in _SUCCESS_RUN_STATUSES)
        or (bool(run_status) and run_status not in _SUCCESS_RUN_STATUSES)
    )
    answer_pass = bool(response) and not explicit_failure
    stages["answer"] = {
        "required": True,
        "passed": answer_pass,
        "reason": "empty_response_or_request_failed" if not answer_pass else "",
    }

    required_stages = [name for name, value in stages.items() if value.get("required")]
    score = float(all(stages[name]["passed"] for name in required_stages))
    failed_stages = [name for name in required_stages if not stages[name]["passed"]]
    return score, {
        "status": "scored",
        "required_stages": required_stages,
        "stages": stages,
        "failed_stages": failed_stages,
        "order_required": False,
        "search_judgment_source": "cached_aggregate" if cached_search_stage is not None else "per_call",
        "score": score,
    }


def evaluate_plan_flow_row(
    row: pd.Series, cache: dict[str, Any], cache_path: Path, model: str,
    max_retries: int = 3, request_timeout: int = 150,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    calls, trace_available = _trace_tool_calls(row)
    if not trace_available:
        return {
            "answer_plan_quality_score": None,
            "qa_process_execution_score": None,
        }, {"status": "data_missing", "reason": "trace_missing"}

    manual_column_present = "required_subgoals" in row.index
    manual_checklist, manual_error = _manual_plan_checklist(row)
    checklist: dict[str, Any] | None = None
    cache_hit = False
    cache_key = ""
    checklist_error = ""
    try:
        checklist, cache_hit, cache_key = _get_gold_checklist(
            row, cache, cache_path, model, max_retries, request_timeout
        )
    except Exception as exc:
        checklist_error = str(exc)

    plan_steps, plan_source = _last_plan_steps(calls)

    plan_score: float | None = None
    plan_details: dict[str, Any]
    plan_judgment: dict[str, Any] | None = None
    plan_judge_error = ""
    flow_judgment: dict[str, Any] | None = None
    flow_judge_error = ""

    if manual_column_present:
        if manual_error:
            plan_details = {"status": "data_missing", "reason": manual_error}
        elif plan_source == "plan_result_missing":
            plan_details = {"status": "data_missing", "reason": plan_source}
        elif not plan_steps:
            plan_score, plan_details = _compute_manual_plan_score(
                manual_checklist or {}, [], {}
            )
        else:
            try:
                raw_judgment = _call_plan_flow_judge(
                    _plan_judge_prompt(manual_checklist or {}, plan_steps, []), model,
                    step=f"manual_plan_row:{cache_key or _text(row.get('question_id')) or 'unknown'}",
                    max_retries=max_retries, request_timeout=request_timeout,
                )
                plan_judgment = _normalize_plan_judgment(
                    raw_judgment, len(plan_steps), []
                )
            except Exception as exc:
                plan_judge_error = str(exc)
            if plan_judgment is None:
                plan_details = {
                    "status": "data_missing",
                    "reason": f"manual_plan_judge_error:{plan_judge_error}",
                }
            else:
                plan_score, plan_details = _compute_manual_plan_score(
                    manual_checklist or {}, plan_steps, plan_judgment
                )
    elif checklist is None:
        plan_details = {
            "status": "data_missing",
            "reason": f"gold_checklist_error:{checklist_error}",
        }
    elif not checklist.get("requires_plan"):
        plan_score, plan_details = None, {
            "status": "not_applicable", "reason": "plan_not_required"
        }
    elif plan_source == "plan_result_missing":
        plan_details = {"status": "data_missing", "reason": plan_source}
    elif not plan_steps:
        plan_score, plan_details = _compute_plan_score(checklist, [], {})
    else:
        try:
            raw_judgment = _call_plan_flow_judge(
                _plan_judge_prompt(checklist, plan_steps, calls), model,
                step=f"plan_flow_row:{cache_key}", max_retries=max_retries,
                request_timeout=request_timeout,
            )
            plan_judgment = _normalize_plan_judgment(
                raw_judgment, len(plan_steps), calls
            )
            flow_judgment = plan_judgment
        except Exception as exc:
            plan_judge_error = str(exc)
            flow_judge_error = str(exc)
        if plan_judgment is None:
            plan_details = {
                "status": "data_missing",
                "reason": f"plan_judge_error:{plan_judge_error}",
            }
        else:
            plan_score, plan_details = _compute_plan_score(
                checklist, plan_steps, plan_judgment
            )

    # Query relevance is judged semantically. If that judge fails while the trace
    # contains completed searches, the flow score is unknown rather than a false 0.
    if checklist is None:
        flow_score, flow_details = None, {
            "status": "data_missing",
            "reason": f"gold_checklist_error:{checklist_error}",
        }
    else:
        needs_search_judgment = (
            bool(checklist.get("requires_search"))
            and any(call.get("name") == "knowledge_search" for call in calls)
        )
        if needs_search_judgment and flow_judgment is None:
            try:
                raw_judgment = _call_plan_flow_judge(
                    _plan_judge_prompt(checklist, [], calls), model,
                    step=f"plan_flow_search_row:{cache_key or _text(row.get('question_id')) or 'unknown'}",
                    max_retries=max_retries, request_timeout=request_timeout,
                )
                flow_judgment = _normalize_plan_judgment(raw_judgment, 0, calls)
            except Exception as exc:
                flow_judge_error = str(exc)

        flow_score, flow_details = _flow_result(
            row, checklist, calls, trace_available, flow_judgment
        )
    if flow_judge_error and checklist and checklist.get("requires_search") and any(
        call.get("name") == "knowledge_search"
        and _text(call.get("status")).casefold() in _SUCCESS_TOOL_STATUSES
        for call in calls
    ):
        flow_score = None
        flow_details = {
            "status": "data_missing",
            "reason": f"search_relevance_judge_error:{flow_judge_error}",
        }

    details = {
        "status": "scored" if plan_score is not None or flow_score is not None else "data_missing",
        "checklist_cache_key": cache_key or None,
        "checklist_cache_hit": cache_hit,
        "checklist": checklist,
        "plan_gold_source": (
            "manual_required_subgoals" if manual_column_present
            else "generated_checklist"
        ),
        "plan_gold": manual_checklist if manual_column_present else checklist,
        "plan_source": plan_source,
        "plan_quality": plan_details,
        "process_flow": flow_details,
        "checklist_error": checklist_error or None,
        "plan_judge_error": plan_judge_error or None,
        "flow_judge_error": flow_judge_error or None,
    }
    return {
        "answer_plan_quality_score": plan_score,
        "qa_process_execution_score": flow_score,
    }, details


def _answerability_score(row: pd.Series, status: str) -> float | None:
    if _label_bool(row.get("needs_clarification")) is True:
        return None
    label = _text(row.get("answerable")).casefold()
    if not label:
        return None
    if _label_bool(label) is True:
        return float(status in {ANSWERED, PARTIAL_ANSWER})
    if _label_bool(label) is False:
        return float(status == REFUSED)
    if "部分" in label or "partial" in label:
        return float(status == PARTIAL_ANSWER)
    return None


def _normalized_decimal(value: str, factor: str = "1") -> str:
    number = Decimal(value) * Decimal(factor)
    normalized = number.normalize()
    return format(normalized, "f")


def _extract_constraint_slots(text: str) -> list[dict[str, str]]:
    slots: list[dict[str, str]] = []
    occupied: list[tuple[int, int]] = []

    def add(kind: str, key: str, surface: str) -> None:
        value = f"{kind}:{key}"
        if not any(slot["value"] == value for slot in slots):
            slots.append({"kind": kind, "value": value, "surface": surface})

    for match in _QUANTITY_UNIT_RE.finditer(text):
        unit = match.group("unit").casefold().replace("µ", "μ")
        dimension, factor = _UNIT_FACTORS[unit]
        try:
            value = _normalized_decimal(match.group("number"), factor)
        except InvalidOperation:
            continue
        add("quantity", f"{dimension}:{value}", match.group(0))
        occupied.append(match.span())

    def overlaps(start: int, end: int) -> bool:
        return any(start < occupied_end and end > occupied_start for occupied_start, occupied_end in occupied)

    for match in _MODEL_RE.finditer(text):
        if overlaps(*match.span()):
            continue
        normalized = re.sub(r"[^a-z0-9]", "", match.group(0).casefold())
        if normalized:
            add("model", normalized, match.group(0))
            occupied.append(match.span())

    for match in re.finditer(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?%?(?![A-Za-z0-9.])", text):
        if not overlaps(*match.span()):
            add("number", _normalized_decimal(match.group(0).rstrip("%")), match.group(0))

    normalized_text = text.casefold()
    qualifier_matches: list[tuple[int, int, str]] = []
    for category, aliases in _QUALIFIER_ALIASES.items():
        for alias in aliases:
            normalized_alias = alias.casefold()
            if normalized_alias in {">", "<"}:
                pattern = re.escape(normalized_alias) + r"(?!=)"
            elif normalized_alias.isascii() and any(char.isalpha() for char in normalized_alias):
                pattern = r"(?<![a-z])" + re.escape(normalized_alias) + r"(?![a-z])"
            else:
                pattern = re.escape(normalized_alias)
            qualifier_matches.extend(
                (match.start(), match.end(), category)
                for match in re.finditer(pattern, normalized_text)
            )
    selected_matches: list[tuple[int, int, str]] = []
    for match in sorted(qualifier_matches, key=lambda item: (item[0], -(item[1] - item[0]))):
        if any(match[0] < end and match[1] > start for start, end, _ in selected_matches):
            continue
        selected_matches.append(match)
    for category in dict.fromkeys(match[2] for match in selected_matches):
        add("qualifier", category, category)
    return slots


def _cross_modal_coverage(row: pd.Series) -> float | None:
    details = _jsonish(row.get("reference_evidence_eval_details"))
    modalities = details.get("modalities") if isinstance(details, dict) else None
    if not isinstance(modalities, dict):
        return None
    applicable: list[float] = []
    for modality in ("document", "video"):
        item = modalities.get(modality)
        if not isinstance(item, dict) or not item.get("reference_count"):
            continue
        search = item.get("search")
        score = _number(search.get("score")) if isinstance(search, dict) else None
        if score is None:
            return None
        applicable.append(score)
    if len(applicable) < 2:
        return None
    return round(min(applicable), 4)


def evaluate_trace_row(row: pd.Series, include_performance: bool = True) -> dict[str, Any]:
    response = _text(row.get("response"))
    request_status = _text(row.get("request_status")).casefold()
    request_failed = bool(_text(row.get("request_error"))) or bool(
        request_status and request_status not in {"success", "succeeded", "ok", "completed", "200"}
    )
    status = classify_answer_status(response)
    needs_clarification = _label_bool(row.get("needs_clarification"))
    answerability_score = _answerability_score(row, status)
    clarification_score = None
    if needs_clarification is True:
        clarification_score = float(bool(_CLARIFICATION_RE.search(response)))
    elif needs_clarification is False:
        clarification_score = float(not _CLARIFICATION_RE.search(response))

    correctness = next(
        (number for column in ("answer_correctness(mode=conclusion)", "answer_correctness", "answer_correctness_final")
         if (number := _number(row.get(column))) is not None),
        None,
    )
    coverage = next(
        (number for column in ("answer_correctness(mode=score_points)", "question_coverage")
         if (number := _number(row.get(column))) is not None),
        None,
    )
    answer_generation_score = (
        round(correctness * coverage, 6)
        if correctness is not None and coverage is not None else None
    )

    calls, tool_names = _call_parts(row)
    all_plan_calls = [call for call in calls if call["name"] == "answer_plan"]
    plan_calls = [
        call for call in all_plan_calls
        if isinstance(call["arguments"], dict)
        and _text(call["arguments"].get("action")).casefold() == "start"
    ]
    context_calls, _ = _context_call_parts(row)
    context_plan_calls = [
        call for call in context_calls
        if call["name"] == "answer_plan"
        and isinstance(call["arguments"], dict)
        and _text(call["arguments"].get("action")).casefold() == "start"
    ]
    raw_plan_intent = (
        context_plan_calls[0]["arguments"].get("question_type")
        if context_plan_calls else ""
    )
    first_plan_question_type = _exact_label(raw_plan_intent)
    first_plan_args = context_plan_calls[0]["arguments"] if context_plan_calls else {}
    predicted_secondary_intents, invalid_secondary_intents = _secondary_intent_labels(
        first_plan_args.get("secondary_types"), first_plan_question_type
    )
    predicted_intent_type = first_plan_question_type
    intent_prediction_source = (
        "context.answer_plan(start).question_type" if predicted_intent_type else "unavailable"
    )
    gold_intent_type = _exact_label(row.get("intent_type"))
    gold_intent_valid = gold_intent_type in _INTENT_TYPES
    predicted_intent_valid = predicted_intent_type in _INTENT_TYPES
    intent_score = (
        float(predicted_intent_type == gold_intent_type)
        if predicted_intent_type and gold_intent_valid else None
    )
    steps = [step for call in plan_calls for step in _plan_steps(call["arguments"])]
    planned_tools: list[str] = []
    for step in steps:
        normalized_step = step.casefold()
        explicit_tools = [name for name in _PLANNABLE_TOOLS if name.casefold() in normalized_step]
        if explicit_tools:
            planned_tools.extend(explicit_tools)
        elif any(token in step for token in ("视频", "片段", "时间点")):
            planned_tools.append("video_inspect")
        elif any(token in normalized_step for token in ("sop", "document", "文档", "手册", "规范")):
            planned_tools.append("document_inspect")
        elif any(token in step for token in ("图片", "图像")):
            planned_tools.append("image_inspect")
    planned_tools = list(dict.fromkeys(planned_tools))
    planned_tool_coverage = None
    if planned_tools:
        observed = [name for name in tool_names if name != "answer_plan"]
        planned_tool_coverage = round(sum(name in observed for name in planned_tools) / len(planned_tools), 4)

    question = _text(row.get("user_input"))
    query_arguments = [
        call["arguments"] for call in calls
        if call["name"] == "knowledge_search" and isinstance(call["arguments"], dict)
    ]
    search_queries = [_text(arguments.get("query")) for arguments in query_arguments]
    search_queries = [query for query in search_queries if query]
    question_constraints = _extract_constraint_slots(question)
    query_constraints = [
        slot
        for query in search_queries
        for slot in _extract_constraint_slots(query)
    ]
    query_constraint_values = {slot["value"] for slot in query_constraints}
    constraint_details = [
        {
            **slot,
            "preserved": slot["value"] in query_constraint_values,
        }
        for slot in question_constraints
    ]
    constraint_score = None
    if question_constraints and search_queries:
        constraint_score = round(
            sum(slot["preserved"] for slot in constraint_details) / len(constraint_details),
            4,
        )

    answerable_label = _label_bool(row.get("answerable"))
    partial_label = "部分" in _text(row.get("answerable")) or "partial" in _text(row.get("answerable")).casefold()
    quality_available = not request_failed
    metric_values = {
        "answerability_handling_score": answerability_score if quality_available else None,
        "answer_generation_score": answer_generation_score if quality_available else None,
        "correct_refusal_score": float(status == REFUSED) if quality_available and answerable_label is False and needs_clarification is not True else None,
        "false_refusal_score": float(status == REFUSED) if quality_available and answerable_label is True and needs_clarification is not True else None,
        "unsupported_answer_score": float(status in {ANSWERED, PARTIAL_ANSWER}) if quality_available and answerable_label is False and needs_clarification is not True else None,
        "partial_answer_handling_score": float(status == PARTIAL_ANSWER) if quality_available and partial_label and needs_clarification is not True else None,
        "clarification_handling_score": clarification_score if quality_available else None,
        "intent_prediction_score": intent_score if quality_available else None,
        "predicted_intent_type": predicted_intent_type or None,
        "intent_prediction_source": intent_prediction_source,
        "gold_intent_type": gold_intent_type or None,
        "partial_answer_applicable": float(partial_label) if _text(row.get("answerable")) else None,
        "answer_status": status,
        "answer_plan_present": (
            float(bool(plan_calls)) if all_plan_calls else None
        ) if quality_available else None,
        "answer_plan_step_count": len(steps) if quality_available and plan_calls else None,
        "answer_plan_tool_coverage": planned_tool_coverage if quality_available else None,
        "answer_plan_quality_score": None,
        "qa_process_execution_score": None,
        "retrieval_query_constraint_preservation": constraint_score if quality_available else None,
        "cross_modal_evidence_coverage": _cross_modal_coverage(row) if quality_available else None,
        "request_execution_status": _text(row.get("request_status")) or None,
        "request_elapsed_s": _number(row.get("request_elapsed_s")),
        "ttft": _number(row.get("ttft")),
        "total_cost": _number(row.get("total_cost")),
        "token_in": _number(row.get("token_in")),
        "token_out": _number(row.get("token_out")),
        "tool_call_count": _number(row.get("tool_call_count")),
        "thinking_step": _number(row.get("thinking_step")),
        "trace_metrics_details": json.dumps({
            "request_failed": request_failed,
            "gold_intent_available": bool(gold_intent_type),
            "gold_intent_valid": gold_intent_valid,
            "predicted_intent_available": bool(predicted_intent_type),
            "predicted_intent_valid": predicted_intent_valid,
            "predicted_secondary_intents": predicted_secondary_intents,
            "invalid_predicted_secondary_intents": invalid_secondary_intents,
            "gold_intent_type": gold_intent_type or None,
            "predicted_intent_type": predicted_intent_type or None,
            "intent_prediction_source": intent_prediction_source,
            "answer_plan_start_count": len(plan_calls),
            "first_answer_plan_question_type": first_plan_question_type or None,
            "partial_answer_applicable": partial_label,
            "answerable_label": _text(row.get("answerable")) or None,
            "tool_names": tool_names,
            "search_query_count": len(search_queries),
            "question_constraints": question_constraints,
            "query_constraints": query_constraints,
            "constraint_preservation": constraint_details,
            "plan_steps": steps,
            "recognized_planned_tools": planned_tools,
        }, ensure_ascii=False),
    }
    if include_performance:
        performance, performance_details = _tool_performance(row)
        metric_values.update(performance)
        details = json.loads(metric_values["trace_metrics_details"])
        details["tool_performance"] = performance_details
        metric_values["trace_metrics_details"] = json.dumps(details, ensure_ascii=False)
    return metric_values


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None


_TRACE_JSON_SUMMARY_METRICS = (
    "answerability_handling_score",
    "answer_generation_score",
    "correct_refusal_score",
    "false_refusal_score",
    "unsupported_answer_score",
    "partial_answer_handling_score",
    "clarification_handling_score",
    "intent_prediction_score",
    "answer_plan_quality_score",
    "qa_process_execution_score",
    "retrieval_query_constraint_preservation",
    "cross_modal_evidence_coverage",
)


def _write_trace_summary_json(
    target: Path,
    frame: pd.DataFrame,
    selected_columns: set[str] | None = None,
) -> Path:
    """Merge trace metric aggregates into the per-run scores JSON."""
    summary_path = target.with_name(f"{target.stem}_scores.json")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError(f"评分 JSON 必须是对象: {summary_path}")
    else:
        summary = {}

    existing_metrics = summary.get("trace_metrics", {})
    metrics: dict[str, Any] = (
        dict(existing_metrics)
        if selected_columns is not None and isinstance(existing_metrics, dict)
        else {}
    )
    total = len(frame)
    summary_columns = (
        [column for column in _TRACE_JSON_SUMMARY_METRICS if column in selected_columns]
        if selected_columns is not None
        else list(_TRACE_JSON_SUMMARY_METRICS)
    )
    for column in summary_columns:
        values = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(dtype=float)
        scored = int(values.notna().sum())
        mean = values.mean() if scored else None
        metrics[column] = {
            "mean": round(float(mean), 6) if mean is not None and pd.notna(mean) else None,
            "scored": scored,
            "total": total,
        }
    if selected_columns is None:
        status_counts = (
            frame["answer_status"].fillna("").astype(str).value_counts().to_dict()
            if "answer_status" in frame else {}
        )
        metrics["answer_status_counts"] = status_counts
    for name in (("knowledge_search", "knowledge_discover") if selected_columns is None else ()):
        column = f"{name}_durations_s"
        samples = []
        if column in frame:
            for raw in frame[column]:
                values = _jsonish(raw)
                if isinstance(values, list):
                    samples.extend(float(value) for value in values if _number(value) is not None and float(value) >= 0)
        series = pd.Series(samples, dtype=float)
        metrics[column] = {"count": len(samples), "mean": float(series.mean()) if len(series) else None,
                           "p50": float(series.quantile(0.5)) if len(series) else None,
                           "p95": float(series.quantile(0.95)) if len(series) else None,
                           "min": float(series.min()) if len(series) else None,
                           "max": float(series.max()) if len(series) else None}
        count_col = f"{name}_call_count"
        counts = pd.to_numeric(frame[count_col], errors="coerce") if count_col in frame else pd.Series(dtype=float)
        metrics[count_col] = {"mean": float(counts.mean()) if counts.notna().any() else None,
                              "scored": int(counts.notna().sum()), "total": total}
    summary["trace_metrics"] = metrics

    temporary_path = summary_path.with_name(summary_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(summary_path)
    return summary_path


def _load_intent_gold_map(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = {"question_id", "intent_type"} - set(frame.columns)
    if missing:
        raise ValueError(f"意图金标文件缺少列: {sorted(missing)}")
    gold_map: dict[str, str] = {}
    for question_id, group in frame.groupby("question_id", sort=False):
        key = _text(question_id)
        values = {_exact_label(value) for value in group["intent_type"]}
        values.discard("")
        valid_values = values & set(_INTENT_TYPES)
        if not key or len(valid_values) != 1 or len(values) != 1:
            continue
        gold_map[key] = next(iter(valid_values))
    return gold_map


def _parse_metric_columns(value: Any) -> set[str] | None:
    if value is None or pd.isna(value) or not _text(value) or _text(value).casefold() == "all":
        return None
    text = _text(value)
    try:
        parsed = json.loads(text) if text.startswith("[") else None
    except json.JSONDecodeError:
        parsed = None
    values = parsed if isinstance(parsed, list) else re.split(r"[,;，；\n]+", text)
    columns = {str(item).strip() for item in values if str(item).strip()}
    unknown = columns - set(METRIC_COLUMNS)
    if unknown:
        raise ValueError(f"未知 Trace 指标列: {', '.join(sorted(unknown))}")
    return columns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-csv", required=True, help="CSV containing input/output path columns")
    parser.add_argument("--input-col", default="输入地址")
    parser.add_argument("--output-col", default="输出地址")
    parser.add_argument("--metrics-col", default="评测指标")
    parser.add_argument("--model", default=_DEFAULT_EVAL_MODEL)
    parser.add_argument("--checklist-cache", default=None)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--api-request-timeout-seconds", type=int, default=150)
    parser.add_argument(
        "--intent-gold-csv",
        default=str(
            Path(__file__).resolve().parents[1]
            / "config/v2.0/ExpertBuddy2.0评测/ExpertBuddy2.0评测集.csv"
        ),
        help="Canonical question_id/intent_type CSV used by --metrics intent",
    )
    args = parser.parse_args()
    jobs = pd.read_csv(args.config_csv, encoding="utf-8-sig")
    intent_gold_map = _load_intent_gold_map(Path(args.intent_gold_csv).expanduser().resolve())
    cache_path = Path(args.checklist_cache).expanduser().resolve() if args.checklist_cache else (
        Path(args.config_csv).expanduser().resolve().parent / "plan_flow_gold_checklists.json"
    )
    checklist_cache = _load_checklist_cache(cache_path)
    for _, job in jobs.iterrows():
        try:
            selected_columns = _parse_metric_columns(job.get(args.metrics_col))
        except ValueError as exc:
            raise ValueError(f"配置行 {job.name + 2}: {exc}") from exc
        source = Path(str(job[args.input_col])).expanduser().resolve()
        target = Path(str(job[args.output_col])).expanduser().resolve()
        frame = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        scored_rows: list[dict[str, Any]] = []
        for _, row in tqdm(
            frame.iterrows(),
            total=len(frame),
            desc=f"trace_metrics {target.stem}",
            unit="row",
            dynamic_ncols=True,
        ):
            evaluation_row = row
            gold_intent = intent_gold_map.get(_text(row.get("question_id")))
            if gold_intent:
                evaluation_row = row.copy()
                evaluation_row["intent_type"] = gold_intent
            include_performance = (
                selected_columns is None
                or bool(selected_columns & _TRACE_PERFORMANCE_COLUMNS)
            )
            score = evaluate_trace_row(evaluation_row, include_performance=include_performance)
            run_plan_flow = (
                selected_columns is None
                or bool(selected_columns & _PLAN_FLOW_METRIC_COLUMNS)
            )
            if run_plan_flow:
                plan_flow_scores, plan_flow_details = evaluate_plan_flow_row(
                    evaluation_row,
                    checklist_cache,
                    cache_path,
                    args.model,
                    max_retries=args.api_max_retries,
                    request_timeout=args.api_request_timeout_seconds,
                )
                score.update(plan_flow_scores)
                if selected_columns is None or "trace_metrics_details" in selected_columns:
                    try:
                        trace_details = json.loads(score.get("trace_metrics_details") or "{}")
                        if not isinstance(trace_details, dict):
                            trace_details = {}
                    except (json.JSONDecodeError, TypeError):
                        trace_details = {}
                    trace_details["plan_flow"] = plan_flow_details
                    score["trace_metrics_details"] = json.dumps(trace_details, ensure_ascii=False)
            scored_rows.append(score)
        scores = pd.DataFrame(scored_rows)
        columns_to_update = (
            [column for column in scores.columns if column in selected_columns]
            if selected_columns is not None
            else list(scores.columns)
        )
        for column in columns_to_update:
            if column not in frame.columns:
                frame[column] = scores[column]
            else:
                frame[column] = scores[column].where(scores[column].notna(), frame[column])
        write_dataframe_atomic(frame, target)
        summary_path = _write_trace_summary_json(target, frame, selected_columns)
        print(f"[OK] trace metrics written: {target}")
        print(f"[OK] trace metric summary written: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
