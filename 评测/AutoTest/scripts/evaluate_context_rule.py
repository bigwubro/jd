#!/usr/bin/env python3
"""Evaluate model-generated context against a YAML answer key by dimensions."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

try:
    from regression_checkpoint import dataframe_checkpoint, fingerprint, write_dataframe_atomic
except ImportError:
    from scripts.regression_checkpoint import dataframe_checkpoint, fingerprint, write_dataframe_atomic

SILICONFLOW_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
MAX_API_RETRIES = 5
API_RETRY_DELAY = 10
API_REQUEST_TIMEOUT: int | tuple[int, int] = 150
DEFAULT_DIMENSIONS = [
    "knowledge_discover",
    "knowledge_search",
    "video_inspect",
    "image_inspect",
    "text_inspect",
    "list_video_segment",
    "evidence_asr",
    "evidence_ocr",
]
DETERMINISTIC_DIMENSIONS = {
    "knowledge_discover",
    "knowledge_search",
    "video_inspect",
    "image_inspect",
    "text_inspect",
    "list_video_segment",
    "evidence_asr",
    "evidence_ocr",
}
DEFAULT_TOOL_USAGE_COLUMNS = [
    "knowledge_discover",
    "knowledge_search",
    "video_inspect",
    "image_inspect",
    "text_inspect",
    "list_video_segment",
    "evidence_asr",
    "evidence_ocr",
]
LEGACY_TOOL_OUTPUT_COLUMNS = {
    "tool_call_details",
    "knowledge_search_precision",
    "knowledge_search_recall",
    "knowledge_search_f1_score",
    "video_inspect_matched_count",
    "image_inspect_matched_count",
    "text_inspect_video_score",
    "text_inspect_text_score",
    "text_inspect_image_score",
    "text_inspect_matched_count",
    "evidence_ocr_matched_count",
    "evidence_asr_matched_count",
}


def _get_api_key() -> str:
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing environment variable SILICONFLOW_API_KEY")
    return key


def _call_siliconflow_api(
    messages: list[dict[str, Any]],
    model: str,
    *,
    step: str,
    max_tokens: int = 8196,
    request_timeout: int | tuple[int, int] | None = None,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format
    timeout = API_REQUEST_TIMEOUT if request_timeout is None else request_timeout
    payload_size = len(json.dumps(payload, ensure_ascii=False))
    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            print(
                f"      [MODEL] {step} attempt {attempt}/{MAX_API_RETRIES}, "
                f"model={model}, payload={payload_size / 1024:.1f}KB, timeout={timeout}"
            )
            resp = requests.post(
                SILICONFLOW_API_URL,
                headers={
                    "Authorization": f"Bearer {_get_api_key()}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=timeout,
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
                print(f"      [WARN] {step} HTTP {resp.status_code}; retry in {delay:.0f}s")
                time.sleep(delay)
                continue
            raise RuntimeError(f"{step} HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            last_exc = exc
            delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
            print(f"      [WARN] {step} request error: {exc}; retry in {delay:.0f}s")
            time.sleep(delay)
    raise RuntimeError(f"{step} API failed after {MAX_API_RETRIES} retries: {last_exc}")


def _parse_eval_response(api_response: dict[str, Any]) -> dict[str, Any]:
    try:
        message = api_response["choices"][0]["message"]
        content = message.get("content", "") if isinstance(message, dict) else ""
    except (KeyError, IndexError, TypeError) as exc:
        return {"error": f"response structure error: {exc}", "raw": str(api_response)[:500]}

    json_str = str(content or "").strip()
    if json_str.startswith("```"):
        lines = json_str.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        json_str = "\n".join(lines).strip()

    start = json_str.find("{")
    end = json_str.rfind("}")
    if start >= 0 and end > start:
        json_str = json_str[start : end + 1]

    try:
        parsed = json.loads(json_str)
        return parsed if isinstance(parsed, dict) else {"error": "non-object response", "raw": str(content)[:500]}
    except json.JSONDecodeError as exc:
        return {"error": f"JSON parse failed: {exc}", "raw": str(content)[:500]}


def _extract_score_from_text(value: Any) -> float | None:
    text = str(value or "")
    patterns = [
        r'"score"\s*:\s*([01](?:\.\d+)?)',
        r"'score'\s*:\s*([01](?:\.\d+)?)",
        r"(?:score|\u5206\u6570|\u8bc4\u5206)\s*[:\uff1a]\s*([01](?:\.\d+)?)",
        r"\b(0(?:\.5)?|1(?:\.0)?|0\.0)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        try:
            score = float(match.group(1))
        except (TypeError, ValueError):
            continue
        if 0.0 <= score <= 1.0:
            return round(score, 4)
    return None


def _call_json_score_api(
    messages: list[dict[str, Any]],
    model: str,
    *,
    step: str,
    max_tokens: int = 8196,
    parse_retries: int = 2,
) -> dict[str, Any]:
    last_parsed: dict[str, Any] = {}
    for attempt in range(1, max(1, parse_retries) + 1):
        parsed = _parse_eval_response(
            _call_siliconflow_api(
                messages,
                model,
                step=f"{step}_json_attempt_{attempt}",
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        )
        last_parsed = parsed
        if parsed.get("score") is not None:
            try:
                score = float(parsed.get("score"))
                return {
                    "score": round(max(0.0, min(1.0, score)), 4),
                    "reason": str(parsed.get("reason") or ""),
                }
            except (TypeError, ValueError):
                pass
        fallback_score = _extract_score_from_text(parsed.get("raw"))
        if fallback_score is not None:
            return {
                "score": fallback_score,
                "reason": f"score extracted from non-json response: {parsed.get('error')}",
            }
        print(f"      [WARN] {step} JSON parse failed on attempt {attempt}: {parsed.get('error')}")
    return {
        "score": None,
        "reason": str(last_parsed.get("error") or "JSON parse failed after retries"),
        "raw": last_parsed.get("raw"),
    }


def _read_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _loads_jsonish(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return text


def _loads_jsonish_deep(value: Any, max_depth: int = 3) -> Any:
    current = value
    for _ in range(max_depth):
        parsed = _loads_jsonish(current)
        if parsed is current or not isinstance(parsed, str):
            return parsed
        if parsed == current:
            return parsed
        current = parsed
    return current


def _parse_context_messages(value: Any) -> list[dict[str, Any]] | None:
    parsed = _loads_jsonish_deep(value, max_depth=5)
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return None

    messages: list[dict[str, Any]] = []
    for item in parsed:
        item_parsed = _loads_jsonish_deep(item, max_depth=5)
        if isinstance(item_parsed, dict):
            messages.append(item_parsed)
        elif isinstance(item_parsed, list):
            for nested in item_parsed:
                nested_parsed = _loads_jsonish_deep(nested, max_depth=5)
                if isinstance(nested_parsed, dict):
                    messages.append(nested_parsed)
    return messages


def _normalize_tool_name(value: Any) -> str:
    name = str(value or "").strip()
    if name == "list_video_segments":
        return "list_video_segment"
    return name


def _extract_called_tool_names(context_value: Any) -> set[str]:
    context = _parse_context_messages(context_value)
    if not isinstance(context, list):
        return set()
    names: set[str] = set()
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                name = _normalize_tool_name(function.get("name"))
                if name:
                    names.add(name)
        message_name = _normalize_tool_name(message.get("name"))
        if message_name:
            names.add(message_name)
        content = _loads_jsonish_deep(message.get("content"))
        if isinstance(content, dict):
            content_tool = _normalize_tool_name(content.get("tool"))
            if content_tool:
                names.add(content_tool)
    return names


def _extract_tool_call_counts(context_value: Any) -> dict[str, int]:
    """Count actual assistant tool-call requests without counting responses twice."""
    context = _parse_context_messages(context_value)
    if not isinstance(context, list):
        return {}
    counts: dict[str, int] = {}
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            name = _normalize_tool_name(function.get("name"))
            if name:
                counts[name] = counts.get(name, 0) + 1
    return counts


def _normalize_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).strip().strip("\"'")
    text = text.replace("\\", "").strip().strip("\"'")
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def _parse_expected_lib_ids(value: Any) -> list[str]:
    parsed = _loads_jsonish_deep(value)
    raw_items: list[Any]
    if parsed is None:
        raw_items = []
    elif isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        for key in ("lib_id", "lib_ids", "libraries", "ids"):
            if isinstance(parsed.get(key), list):
                raw_items = parsed[key]
                break
        else:
            raw_items = list(parsed.values())
    else:
        text = str(parsed).strip()
        for sep in ["\uff0c", ";", "\uff1b", "|", "\n", "\t"]:
            text = text.replace(sep, ",")
        raw_items = [x.strip() for x in text.split(",")]

    ids: list[str] = []
    for item in raw_items:
        if isinstance(item, dict):
            item = item.get("id") or item.get("lib_id") or item.get("name")
        normalized = _normalize_id(item)
        if normalized and normalized not in ids:
            ids.append(normalized)
    return ids


def _extract_discover_ground_truth_lib_ids(row: pd.Series) -> list[str]:
    metadata = _loads_jsonish_deep(row.get("metadata"))
    if not isinstance(metadata, dict):
        return []
    ground_truth = metadata.get("discover_ground_truth")
    if not isinstance(ground_truth, dict):
        return []
    libraries = ground_truth.get("libraries")
    if not isinstance(libraries, list):
        return []

    ids: list[str] = []
    for library in libraries:
        if not isinstance(library, dict):
            continue
        lib_id = _normalize_id(library.get("id") or library.get("library_id") or library.get("name"))
        if lib_id and lib_id not in ids:
            ids.append(lib_id)
    return ids


def _parse_expected_chunk_ids(value: Any) -> list[str]:
    parsed = _loads_jsonish_deep(value)
    raw_items: list[Any]
    if parsed is None:
        raw_items = []
    elif isinstance(parsed, list):
        raw_items = parsed
    elif isinstance(parsed, dict):
        for key in ("chunk_id", "chunk_ids", "chunks", "ids"):
            if isinstance(parsed.get(key), list):
                raw_items = parsed[key]
                break
        else:
            raw_items = list(parsed.values())
    else:
        text = str(parsed).strip()
        for sep in ["\uff0c", ";", "\uff1b", "|", "\n", "\t"]:
            text = text.replace(sep, ",")
        raw_items = [x.strip() for x in text.split(",")]

    ids: list[str] = []
    for item in raw_items:
        if isinstance(item, dict):
            item = item.get("id") or item.get("chunk_id")
        normalized = _normalize_chunk_id(item)
        if normalized and normalized not in ids:
            ids.append(normalized)
    return ids


def _normalize_chunk_id(value: Any) -> str:
    text = _normalize_id(value)
    if not text:
        return ""
    # Evidence IDs can be full IDs like "...::text::chunk-xxxx"; compare by
    # the final chunk-* token when present, while preserving nonstandard IDs.
    matches = re.findall(r"chunk-[0-9A-Za-z_-]+", text)
    return matches[-1] if matches else text


def _extract_library_ids_from_tool_content(content: Any) -> list[str]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    libraries = parsed.get("libraries")
    if not isinstance(libraries, list):
        return []
    ids: list[str] = []
    for item in libraries:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_id(item.get("id"))
        if normalized and normalized not in ids:
            ids.append(normalized)
    return ids


def _extract_evidence_chunk_ids_from_tool_content(content: Any) -> list[str]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    evidence = parsed.get("evidence")
    if not isinstance(evidence, list):
        return []
    ids: list[str] = []
    for item in evidence:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_chunk_id(item.get("id"))
        if normalized:
            ids.append(normalized)
    return ids


def _extract_segment_chunk_ids_from_tool_content(content: Any) -> list[str]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    segments = parsed.get("segments")
    if not isinstance(segments, list):
        return []
    ids: list[str] = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_chunk_id(item.get("chunk_id") or item.get("id"))
        if normalized and normalized not in ids:
            ids.append(normalized)
    return ids


def _parse_tool_arguments(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return {}
    parsed = _loads_jsonish_deep(function.get("arguments"))
    return parsed if isinstance(parsed, dict) else {}


def _parse_time_to_seconds(value: str) -> float | None:
    text = str(value or "").strip().replace("\uff1a", ":")
    if not text:
        return None
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 1:
        return nums[0]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    return None


def _parse_time_ranges(value: Any) -> list[tuple[float, float]]:
    parsed = _loads_jsonish_deep(value)
    ranges: list[tuple[float, float]] = []

    def add_range(start: Any, end: Any) -> None:
        s = _parse_time_to_seconds(str(start))
        e = _parse_time_to_seconds(str(end))
        if s is None or e is None:
            return
        if e < s:
            s, e = e, s
        ranges.append((float(s), float(e)))

    if isinstance(parsed, dict):
        if isinstance(parsed.get("time_range"), dict):
            tr = parsed["time_range"]
            add_range(tr.get("start_seconds", tr.get("start")), tr.get("end_seconds", tr.get("end")))
        else:
            add_range(parsed.get("start_seconds", parsed.get("start")), parsed.get("end_seconds", parsed.get("end")))
    elif isinstance(parsed, list):
        for item in parsed:
            ranges.extend(_parse_time_ranges(item))
    else:
        normalized_text = (
            str(parsed or "")
            .replace("\uff1a", ":")
            .replace("\uff0d", "-")
            .replace("\u2014", "-")
            .replace("\u2013", "-")
            .replace("~", "-")
            .replace("\uff5e", "-")
        )
        normalized_pattern = r"(?P<start>\d+(?::\d+){0,2}(?:\.\d+)?)\s*(?:-|to|\u81f3|\u5230)\s*(?P<end>\d+(?::\d+){0,2}(?:\.\d+)?)"
        for match in re.finditer(normalized_pattern, normalized_text):
            add_range(match.group("start"), match.group("end"))

    return ranges


def _extract_tool_call_start_offset(tool_call: dict[str, Any]) -> float:
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return 0.0
    arguments = _loads_jsonish_deep(function.get("arguments"))
    if not isinstance(arguments, dict):
        return 0.0
    time_range = arguments.get("time_range")
    if not isinstance(time_range, dict):
        return 0.0
    raw_start = time_range.get("start_seconds", time_range.get("start", 0.0))
    try:
        return float(raw_start or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _offset_ranges(ranges: list[tuple[float, float]], offset_seconds: float) -> list[tuple[float, float]]:
    if not offset_seconds:
        return ranges
    adjusted: list[tuple[float, float]] = []
    for start, end in ranges:
        if start < offset_seconds:
            adjusted.append((start + offset_seconds, end + offset_seconds))
        else:
            adjusted.append((start, end))
    return adjusted


def _extract_video_claim_ranges(content: Any) -> list[dict[str, Any]]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    result = parsed.get("result")
    if not isinstance(result, dict):
        return []
    claims = result.get("claims")
    if not isinstance(claims, list):
        return []
    out: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        ranges = _parse_time_ranges(claim.get("display_label"))
        for start, end in ranges:
            out.append(
                {
                    "start": start,
                    "end": end,
                    "confidence": claim.get("confidence"),
                    "display_label": claim.get("display_label"),
                    "claim": claim.get("claim"),
                    "citation_index": claim.get("citation_index"),
                }
            )
    return out


def _extract_text_inspect_claims(content: Any) -> list[dict[str, Any]]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    result = parsed.get("result")
    if not isinstance(result, dict):
        return []
    claims = result.get("claims")
    if not isinstance(claims, list):
        return []

    out: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        marker = str(claim.get("agent_citation") or "").strip()
        out.append(
            {
                "claim": claim.get("claim"),
                "agent_citation": marker,
                "citation_index": claim.get("citation_index"),
                "display_label": claim.get("display_label"),
                "confidence": claim.get("confidence"),
                "quote_verified": claim.get("quote_verified"),
            }
        )
    return out


def _extract_inspect_eval_claims(content: Any) -> list[dict[str, Any]]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    eval_message = parsed.get("eval_message")
    if not isinstance(eval_message, dict):
        return []
    default_source = eval_message.get("source") if isinstance(eval_message.get("source"), dict) else {}
    claims = eval_message.get("claims")
    if not isinstance(claims, list):
        return []

    out: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        source = claim.get("source") if isinstance(claim.get("source"), dict) else default_source
        out.append(
            {
                "claim": claim.get("claim"),
                "claim_id": claim.get("claim_id"),
                "agent_citation": str(claim.get("agent_citation") or "").strip(),
                "citation_index": claim.get("citation_index"),
                "display_label": claim.get("display_label"),
                "confidence": claim.get("confidence"),
                "quote_verified": claim.get("quote_verified"),
                "verify_reason": claim.get("verify_reason"),
                "source": source if isinstance(source, dict) else {},
            }
        )
    return out


def _extract_ocr_items_from_tool_content(content: Any) -> list[dict[str, Any]]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    evidence = parsed.get("evidence")
    if not isinstance(evidence, dict):
        return []

    metadata = evidence.get("metadata") if isinstance(evidence.get("metadata"), dict) else {}
    ranges = _parse_time_ranges(metadata.get("ocr_time_range"))
    text_parts: list[str] = []
    video_ranges: list[tuple[float, float]] = []

    parts = evidence.get("parts")
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("kind") == "text" and part.get("text"):
                text_parts.append(str(part.get("text") or ""))
            if part.get("kind") == "video":
                video_ranges.extend(_parse_time_ranges(part.get("time_range")))

    if not ranges:
        ranges = video_ranges

    raw_response = metadata.get("raw_response")
    if isinstance(raw_response, dict):
        choices = raw_response.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message")
                if isinstance(message, dict) and message.get("content"):
                    text_parts.append(str(message.get("content") or ""))

    ocr_text = "\n".join(x for x in text_parts if x.strip()).strip()
    return [
        {
            "text": ocr_text,
            "ranges": ranges,
            "asset_id": _normalize_id(metadata.get("asset_id")),
            "library_id": _normalize_id(metadata.get("library_id")),
            "ocr_recognized": metadata.get("ocr_recognized"),
        }
    ]


def _extract_asr_segments_from_tool_content(content: Any) -> list[dict[str, Any]]:
    parsed = _loads_jsonish_deep(content)
    if not isinstance(parsed, dict):
        return []
    evidence = parsed.get("evidence")
    if not isinstance(evidence, dict):
        return []
    metadata = evidence.get("metadata") if isinstance(evidence.get("metadata"), dict) else {}
    segments = metadata.get("asr_segments")
    out: list[dict[str, Any]] = []
    if isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            ranges = _parse_time_ranges(
                {
                    "start_seconds": segment.get("start_seconds"),
                    "end_seconds": segment.get("end_seconds"),
                }
            )
            if not ranges:
                continue
            out.append(
                {
                    "text": str(segment.get("text") or ""),
                    "range": ranges[0],
                    "asset_id": _normalize_id(metadata.get("asset_id")),
                    "library_id": _normalize_id(metadata.get("library_id")),
                    "transcribed": metadata.get("transcribed"),
                    "asr_empty": metadata.get("asr_empty"),
                }
            )
    if out:
        return out

    parts = evidence.get("parts")
    fallback_ranges = _parse_time_ranges(metadata.get("asr_time_range"))
    fallback_texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("kind") == "text" and part.get("text"):
                fallback_texts.append(str(part.get("text") or ""))
            if part.get("kind") == "video" and not fallback_ranges:
                fallback_ranges.extend(_parse_time_ranges(part.get("time_range")))
    if fallback_texts and fallback_ranges:
        return [
            {
                "text": "\n".join(fallback_texts),
                "range": fallback_ranges[0],
                "asset_id": _normalize_id(metadata.get("asset_id")),
                "library_id": _normalize_id(metadata.get("library_id")),
                "transcribed": metadata.get("transcribed"),
                "asr_empty": metadata.get("asr_empty"),
            }
        ]
    return []


def _range_matches(expected: tuple[float, float], actual: tuple[float, float], tolerance: float = 5.0) -> bool:
    expected_start, expected_end = expected
    actual_start, _ = actual
    return expected_start - tolerance <= actual_start <= expected_end + tolerance


def _score_reference_text_match(reference: str, candidate: str, model: str, *, step: str) -> dict[str, Any]:
    reference = str(reference or "").strip()
    candidate = str(candidate or "").strip()
    if not reference or not candidate:
        return {"score": 0.0, "reason": "missing reference or candidate text"}

    messages = [
        {
            "role": "system",
            "content": (
                "You evaluate whether an extracted OCR/ASR text matches the reference answer. "
                "Return strict JSON only: {\"score\": number, \"reason\": string}. "
                "Use score=1 when the candidate expresses the same key information as the reference, "
                "score=0.5 when it partially matches or misses some key information, "
                "and score=0 when it is unrelated, contradictory, or does not contain the reference information."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "reference": reference[:12000],
                    "candidate": candidate[:12000],
                },
                ensure_ascii=False,
            ),
        },
    ]
    return _call_json_score_api(messages, model, step=step, max_tokens=1024)


def _score_chunk_answers_question(question: str, chunk_content: str, model: str) -> dict[str, Any]:
    question = str(question or "").strip()
    chunk_content = str(chunk_content or "").strip()
    if not question or not chunk_content:
        return {"score": 0.0, "reason": "missing question or chunk_content"}

    messages = [
        {
            "role": "system",
            "content": (
                "You evaluate whether a retrieved chunk can answer a question. "
                "Return strict JSON only: {\"score\": number}. Do not include any other text. "
                "score=1 if the chunk contains enough information to answer the question, "
                "score=0.5 if it partially answers, score=0 if it cannot answer."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"question": question, "chunk_content": chunk_content[:12000]},
                ensure_ascii=False,
            ),
        },
    ]
    return _call_json_score_api(messages, model, step="text_inspect_citation", max_tokens=8196)


def _score_image_claim_similarity(claim: str, image_data_url: str, model: str) -> dict[str, Any]:
    claim = str(claim or "").strip()
    image_data_url = str(image_data_url or "").strip()
    if not claim or not image_data_url:
        return {"score": 0.0, "reason": "missing claim or image_data_url"}

    messages = [
        {
            "role": "system",
            "content": (
                "You evaluate whether an image supports a claim. "
                "Return strict JSON only: {\"score\": number}. Do not include any other text. "
                "score=1 if the image clearly supports the claim, score=0.5 if partially/uncertain, "
                "score=0 if unsupported or contradicted."
            ),
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": json.dumps({"claim": claim}, ensure_ascii=False)},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        },
    ]
    return _call_json_score_api(messages, model, step="image_inspect_citation", max_tokens=8196)


def _score_knowledge_discover(row: pd.Series, context_column: str) -> dict[str, Any]:
    expected_ids = _extract_discover_ground_truth_lib_ids(row)
    expected_source = "metadata.discover_ground_truth"
    if not expected_ids:
        expected_ids = _parse_expected_lib_ids(row.get("lib_id"))
        expected_source = "lib_id"
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
            "expected_lib_ids": expected_ids,
            "discovered_lib_ids": [],
        }

    discover_call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            if function.get("name") == "knowledge_discover":
                call_id = _normalize_id(tool_call.get("id"))
                if call_id and call_id not in discover_call_ids:
                    discover_call_ids.append(call_id)

    if not discover_call_ids:
        return {
            "score": None,
            "reason": "context does not contain knowledge_discover tool_call",
            "extracted_result": "",
            "expected_lib_ids": expected_ids,
            "discovered_lib_ids": [],
        }

    discovered_ids: list[str] = []
    matched_call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in discover_call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        for lib_id in _extract_library_ids_from_tool_content(message.get("content")):
            if lib_id not in discovered_ids:
                discovered_ids.append(lib_id)

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"knowledge_discover was called, but no matching tool_call_id response was found; call_ids={discover_call_ids}",
            "extracted_result": "",
            "expected_lib_ids": expected_ids,
            "discovered_lib_ids": discovered_ids,
        }

    missing = [lib_id for lib_id in expected_ids if lib_id not in discovered_ids]
    score = 1.0 if expected_ids and not missing else 0.0
    if not expected_ids:
        reason = "discover ground truth is empty; cannot determine expected library ids"
    elif missing:
        reason = f"knowledge_discover missing expected library ids from {expected_source}: {missing}"
    else:
        reason = f"knowledge_discover returned all expected library ids from {expected_source}"
    return {
        "score": score,
        "reason": reason,
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "expected_source": expected_source,
                "expected_lib_ids": expected_ids,
                "discovered_lib_ids": discovered_ids,
                "missing_lib_ids": missing,
            },
            ensure_ascii=False,
        ),
        "expected_lib_ids": expected_ids,
        "discovered_lib_ids": discovered_ids,
        "matched_count": len(expected_ids) - len(missing),
        "expected_count": len(expected_ids),
        "discovered_count": len(discovered_ids),
    }


def _score_knowledge_search(row: pd.Series, context_column: str, top_k: int = 5) -> dict[str, Any]:
    expected_ids = _parse_expected_chunk_ids(row.get("chunk_id"))
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
            "expected_chunk_ids": expected_ids,
            "retrieved_chunk_ids": [],
        }

    search_call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            if function.get("name") == "knowledge_search":
                call_id = _normalize_id(tool_call.get("id"))
                if call_id and call_id not in search_call_ids:
                    search_call_ids.append(call_id)

    if not search_call_ids:
        return {
            "score": None,
            "reason": "context does not contain knowledge_search tool_call",
            "extracted_result": "",
            "expected_chunk_ids": expected_ids,
            "retrieved_chunk_ids": [],
        }

    retrieved_by_call: dict[str, list[str]] = {}
    matched_call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in search_call_ids:
            continue
        if tool_call_id not in matched_call_ids:
            matched_call_ids.append(tool_call_id)
        call_retrieved_ids = retrieved_by_call.setdefault(tool_call_id, [])
        for chunk_id in _extract_evidence_chunk_ids_from_tool_content(message.get("content")):
            call_retrieved_ids.append(chunk_id)

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"knowledge_search was called, but no matching tool_call_id response was found; call_ids={search_call_ids}",
            "extracted_result": "",
            "expected_chunk_ids": expected_ids,
            "retrieved_chunk_ids": [],
        }

    k = max(1, int(top_k))
    expected_set = set(expected_ids)
    call_results: list[dict[str, Any]] = []
    for call_id in matched_call_ids:
        top_ids = retrieved_by_call.get(call_id, [])[:k]
        hits: list[str] = []
        seen_hits: set[str] = set()
        for chunk_id in top_ids:
            if chunk_id in expected_set and chunk_id not in seen_hits:
                hits.append(chunk_id)
                seen_hits.add(chunk_id)
        precision = round(len(hits) / k, 4)
        recall = round(len(hits) / len(expected_set), 4) if expected_set else 0.0
        f1_score = (
            round((2 * precision * recall / (precision + recall)), 4)
            if (precision + recall)
            else 0.0
        )
        call_results.append(
            {
                "call_id": call_id,
                "retrieved_chunk_ids_at_k": top_ids,
                "hit_chunk_ids": hits,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
            }
        )

    precision = round(
        sum(float(item["precision"]) for item in call_results) / len(call_results),
        4,
    )
    recall = round(
        sum(float(item["recall"]) for item in call_results) / len(call_results),
        4,
    )
    f1_score = round(
        sum(float(item["f1_score"]) for item in call_results) / len(call_results),
        4,
    )
    hits = sorted(
        {
            chunk_id
            for item in call_results
            for chunk_id in item["hit_chunk_ids"]
        }
    )
    top_ids = [
        chunk_id
        for item in call_results
        for chunk_id in item["retrieved_chunk_ids_at_k"]
    ]
    score: float | None = f1_score
    if not expected_ids:
        reason = "CSV chunk_id is empty; cannot determine expected chunks"
        score = None
    elif hits:
        reason = (
            f"knowledge_search {len(call_results)} calls mean top {k} F1={f1_score}; "
            f"hit {len(hits)} expected chunks"
        )
    else:
        reason = f"no knowledge_search call top {k} evidence hit expected chunk_id"
    return {
        "score": score,
        "reason": reason,
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "expected_chunk_ids": expected_ids,
                "aggregation": "mean_f1_across_calls",
                "mean_precision": precision,
                "mean_recall": recall,
                "mean_f1_score": f1_score,
                "call_results": call_results,
                "k": k,
            },
            ensure_ascii=False,
        ),
        "expected_chunk_ids": expected_ids,
        "retrieved_chunk_ids": top_ids,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "hit_count": len(hits),
        "expected_count": len(expected_set),
        "retrieved_count": len(top_ids),
    }


def _score_video_inspect(row: pd.Series, context_column: str, tolerance_seconds: float = 5.0) -> dict[str, Any]:
    expected_file_id = _normalize_id(row.get("file_id") or row.get("asset_id") or row.get("video_id"))
    expected_ranges = _parse_time_ranges(row.get("video_time") or row.get("time_range"))
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    video_call_ids: list[str] = []
    call_assets: dict[str, str] = {}
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "video_inspect":
                continue
            call_id = _normalize_id(tool_call.get("id"))
            args = _parse_tool_arguments(tool_call)
            asset_id = _normalize_id(args.get("asset_id") or args.get("file_id") or args.get("video_id"))
            if call_id:
                video_call_ids.append(call_id)
                call_assets[call_id] = asset_id

    if not video_call_ids:
        return {
            "score": None,
            "reason": "context does not contain video_inspect tool_call",
            "extracted_result": "",
        }
    if not expected_file_id:
        return {
            "score": None,
            "reason": "CSV file_id is empty; cannot determine expected video asset",
            "extracted_result": json.dumps({"video_call_ids": video_call_ids, "call_assets": call_assets}, ensure_ascii=False),
        }
    if not expected_ranges:
        return {
            "score": None,
            "reason": "CSV video_time is empty or not parseable; skip video_inspect scoring",
            "extracted_result": json.dumps({"expected_file_id": expected_file_id, "video_call_ids": video_call_ids}, ensure_ascii=False),
        }

    target_call_ids = [call_id for call_id in video_call_ids if call_assets.get(call_id) == expected_file_id]
    if not target_call_ids:
        return {
            "score": 0.0,
            "reason": f"video_inspect was called, but arguments.asset_id did not match CSV file_id={expected_file_id}",
            "extracted_result": json.dumps({"expected_file_id": expected_file_id, "call_assets": call_assets}, ensure_ascii=False),
        }

    matched_call_ids: list[str] = []
    claim_items: list[dict[str, Any]] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in target_call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        claim_items.extend(_extract_video_claim_ranges(message.get("content")))

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"video_inspect matched file_id, but no matching tool_call_id response was found; call_ids={target_call_ids}",
            "extracted_result": json.dumps({"expected_file_id": expected_file_id, "target_call_ids": target_call_ids}, ensure_ascii=False),
        }
    if not claim_items:
        return {
            "score": 0.0,
            "reason": "video_inspect response did not contain parseable claim display_label time ranges",
            "extracted_result": json.dumps({"expected_file_id": expected_file_id, "matched_call_ids": matched_call_ids}, ensure_ascii=False),
        }

    evaluated: list[dict[str, Any]] = []
    diffs: list[float] = []
    for item in claim_items:
        actual_range = (float(item["start"]), float(item["end"]))
        matched = any(_range_matches(expected, actual_range, tolerance=tolerance_seconds) for expected in expected_ranges)
        target_confidence = 1.0 if matched else 0.0
        original_confidence = item.get("confidence")
        try:
            original_confidence_float = float(original_confidence)
        except (TypeError, ValueError):
            original_confidence_float = 0.0
        diff = abs(original_confidence_float - target_confidence)
        diffs.append(diff)
        evaluated.append(
            {
                "display_label": item.get("display_label"),
                "actual_range": [actual_range[0], actual_range[1]],
                "matched": matched,
                "original_confidence": original_confidence_float,
                "target_confidence": target_confidence,
                "confidence_abs_diff": diff,
                "citation_index": item.get("citation_index"),
            }
        )

    avg_diff = round(sum(diffs) / len(diffs), 4) if diffs else 1.0
    score = round(max(0.0, 1.0 - avg_diff), 4)
    matched_count = sum(1 for item in evaluated if item["matched"])
    return {
        "score": score,
        "reason": (
            f"video_inspect matched file_id={expected_file_id}; "
            f"{matched_count}/{len(evaluated)} claims matched video_time +/-{tolerance_seconds:g}s; "
            f"avg_confidence_abs_diff={avg_diff}"
        ),
        "extracted_result": json.dumps(
            {
                "expected_file_id": expected_file_id,
                "expected_ranges": [[s, e] for s, e in expected_ranges],
                "matched_call_ids": matched_call_ids,
                "claim_count": len(evaluated),
                "matched_count": matched_count,
                "avg_confidence_abs_diff": avg_diff,
                "evaluated_claims": evaluated,
            },
            ensure_ascii=False,
        ),
        "claim_count": len(evaluated),
        "matched_count": matched_count,
        "avg_confidence_abs_diff": avg_diff,
    }


def _score_text_inspect(row: pd.Series, context_column: str, model: str) -> dict[str, Any]:
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    call_questions: dict[str, str] = {}
    call_arguments: dict[str, dict[str, Any]] = {}
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "text_inspect":
                continue
            call_id = _normalize_id(tool_call.get("id"))
            if not call_id:
                continue
            args = _parse_tool_arguments(tool_call)
            call_questions[call_id] = str(args.get("question") or "")
            call_arguments[call_id] = args

    if not call_questions:
        return {
            "score": None,
            "reason": "context does not contain text_inspect tool_call",
            "extracted_result": "",
        }

    matched_call_ids: list[str] = []
    evaluated: list[dict[str, Any]] = []
    unmatched_claims: list[dict[str, Any]] = []
    skipped_claims: list[dict[str, Any]] = []
    type_scores: dict[str, list[float]] = {"video": [], "text": [], "image": []}

    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in call_questions:
            continue
        matched_call_ids.append(tool_call_id)
        question = call_questions.get(tool_call_id, "")
        for claim in _extract_inspect_eval_claims(message):
            marker = str(claim.get("agent_citation") or "").strip()
            source = claim.get("source") if isinstance(claim.get("source"), dict) else {}
            citation_type = str(source.get("type") or source.get("source_type") or "text").strip()
            chunk_content = str(source.get("chunk_content") or "")
            if not chunk_content:
                unmatched_claims.append(
                    {
                        "tool_call_id": tool_call_id,
                        "question": question,
                        "agent_citation": marker,
                        "reason": "eval_message source missing chunk_content",
                        "claim": claim.get("claim"),
                        "display_label": claim.get("display_label"),
                    }
                )
                continue
            score_item = _score_chunk_answers_question(question, chunk_content, model)
            if score_item.get("score") is None:
                skipped_claims.append(
                    {
                        "tool_call_id": tool_call_id,
                        "question": question,
                        "agent_citation": marker,
                        "reason": score_item.get("reason"),
                        "claim": claim.get("claim"),
                        "display_label": claim.get("display_label"),
                    }
                )
                continue
            score = float(score_item["score"])
            reason = score_item["reason"]
            if citation_type in type_scores:
                type_scores[citation_type].append(score)
            evaluated.append(
                {
                    "tool_call_id": tool_call_id,
                    "question": question,
                    "agent_citation": marker,
                    "citation_type": citation_type,
                    "score": score,
                    "reason": reason,
                    "claim": claim.get("claim"),
                    "display_label": claim.get("display_label"),
                    "citation_source": {
                        "document_id": source.get("document_id"),
                        "chunk_id": source.get("chunk_id"),
                        "title": source.get("title"),
                    },
                }
            )

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"text_inspect was called, but no matching tool_call_id response was found; call_ids={list(call_questions)}",
            "extracted_result": json.dumps({"call_ids": list(call_questions)}, ensure_ascii=False),
        }
    if not evaluated and (unmatched_claims or skipped_claims):
        return {
            "score": None,
            "reason": "text_inspect called, but no claims produced a valid score",
            "extracted_result": json.dumps(
                {
                    "matched_call_ids": matched_call_ids,
                    "matched_count": 0,
                    "unmatched_count": len(unmatched_claims),
                    "skipped_count": len(skipped_claims),
                    "unmatched_claims": unmatched_claims,
                    "skipped_claims": skipped_claims,
                },
                ensure_ascii=False,
            ),
            "matched_count": 0,
            "unmatched_count": len(unmatched_claims),
            "type_scores": {"video": None, "text": None, "image": None},
        }
    if not evaluated:
        return {
            "score": 0.0,
            "reason": "text_inspect response did not contain parseable claims",
            "extracted_result": json.dumps({"matched_call_ids": matched_call_ids}, ensure_ascii=False),
        }

    overall = round(sum(float(item["score"]) for item in evaluated) / len(evaluated), 4)
    by_type = {
        key: (round(sum(values) / len(values), 4) if values else None)
        for key, values in type_scores.items()
    }
    return {
        "score": overall,
        "reason": f"text_inspect evaluated {len(evaluated)} cited claims; overall={overall}",
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "call_arguments": call_arguments,
                "type_scores": by_type,
                "matched_count": len(evaluated),
                "unmatched_count": len(unmatched_claims),
                "skipped_count": len(skipped_claims),
                "evaluated_claims": evaluated,
                "unmatched_claims": unmatched_claims,
                "skipped_claims": skipped_claims,
            },
            ensure_ascii=False,
        ),
        "type_scores": by_type,
        "evaluated_count": len(evaluated),
        "matched_count": len(evaluated),
        "unmatched_count": len(unmatched_claims),
    }


def _score_image_inspect(row: pd.Series, context_column: str, model: str) -> dict[str, Any]:
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "image_inspect":
                continue
            call_id = _normalize_id(tool_call.get("id"))
            if call_id and call_id not in call_ids:
                call_ids.append(call_id)

    if not call_ids:
        return {
            "score": None,
            "reason": "context does not contain image_inspect tool_call",
            "extracted_result": "",
        }

    matched_call_ids: list[str] = []
    evaluated: list[dict[str, Any]] = []
    unmatched_claims: list[dict[str, Any]] = []
    skipped_claims: list[dict[str, Any]] = []

    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        for claim in _extract_inspect_eval_claims(message):
            marker = str(claim.get("agent_citation") or "").strip()
            source = claim.get("source") if isinstance(claim.get("source"), dict) else {}
            image_data_url = str(source.get("image_data_url") or "")
            claim_text = str(claim.get("claim") or "")
            if not image_data_url:
                unmatched_claims.append(
                    {
                        "tool_call_id": tool_call_id,
                        "agent_citation": marker,
                        "reason": "eval_message source missing image_data_url",
                        "claim": claim_text,
                    }
                )
                continue
            score_item = _score_image_claim_similarity(claim_text, image_data_url, model)
            if score_item.get("score") is None:
                skipped_claims.append(
                    {
                        "tool_call_id": tool_call_id,
                        "agent_citation": marker,
                        "reason": score_item.get("reason"),
                        "claim": claim_text,
                    }
                )
                continue
            score = float(score_item["score"])
            evaluated.append(
                {
                    "tool_call_id": tool_call_id,
                    "agent_citation": marker,
                    "score": score,
                    "reason": score_item["reason"],
                    "claim": claim_text,
                    "citation_source": {
                        "document_id": source.get("document_id"),
                        "chunk_id": source.get("chunk_id"),
                        "title": source.get("title"),
                        "source_image_id": source.get("source_image_id"),
                    },
                }
            )

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"image_inspect was called, but no matching tool_call_id response was found; call_ids={call_ids}",
            "extracted_result": json.dumps({"call_ids": call_ids}, ensure_ascii=False),
        }
    if not evaluated:
        return {
            "score": None,
            "reason": "image_inspect called, but no eval_message claims produced a valid score",
            "extracted_result": json.dumps(
                {
                    "matched_call_ids": matched_call_ids,
                    "matched_count": 0,
                    "unmatched_count": len(unmatched_claims),
                    "skipped_count": len(skipped_claims),
                    "unmatched_claims": unmatched_claims,
                    "skipped_claims": skipped_claims,
                },
                ensure_ascii=False,
            ),
            "matched_count": 0,
        }

    overall = round(sum(float(item["score"]) for item in evaluated) / len(evaluated), 4)
    return {
        "score": overall,
        "reason": f"image_inspect evaluated {len(evaluated)} cited claims; overall={overall}",
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "matched_count": len(evaluated),
                "unmatched_count": len(unmatched_claims),
                "skipped_count": len(skipped_claims),
                "evaluated_claims": evaluated,
                "unmatched_claims": unmatched_claims,
                "skipped_claims": skipped_claims,
            },
            ensure_ascii=False,
        ),
        "matched_count": len(evaluated),
    }


def _score_list_video_segment(row: pd.Series, context_column: str) -> dict[str, Any]:
    expected_ids = _parse_expected_chunk_ids(row.get("video_chunk"))
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    tool_names = {"list_video_segment", "list_video_segments"}
    call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") not in tool_names:
                continue
            call_id = _normalize_id(tool_call.get("id"))
            if call_id and call_id not in call_ids:
                call_ids.append(call_id)

    if not call_ids:
        return {
            "score": None,
            "reason": "context does not contain list_video_segment/list_video_segments tool_call",
            "extracted_result": "",
        }
    if not expected_ids:
        return {
            "score": 0.0,
            "reason": "CSV video_chunk is empty; cannot determine expected video chunks",
            "extracted_result": json.dumps({"call_ids": call_ids}, ensure_ascii=False),
        }

    listed_ids: list[str] = []
    matched_call_ids: list[str] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        for chunk_id in _extract_segment_chunk_ids_from_tool_content(message.get("content")):
            if chunk_id not in listed_ids:
                listed_ids.append(chunk_id)

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"list_video_segment was called, but no matching tool_call_id response was found; call_ids={call_ids}",
            "extracted_result": json.dumps({"expected_video_chunk_ids": expected_ids, "listed_chunk_ids": listed_ids}, ensure_ascii=False),
        }

    missing = [chunk_id for chunk_id in expected_ids if chunk_id not in listed_ids]
    matched_count = len(expected_ids) - len(missing)
    score = 1.0 if not missing else 0.0
    reason = (
        "list_video_segments returned all expected video_chunk ids"
        if not missing
        else f"list_video_segments missed expected video_chunk ids: {missing}"
    )
    return {
        "score": score,
        "reason": reason,
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "expected_video_chunk_ids": expected_ids,
                "listed_chunk_ids": listed_ids,
                "missing_video_chunk_ids": missing,
                "matched_count": matched_count,
            },
            ensure_ascii=False,
        ),
        "matched_count": matched_count,
        "expected_count": len(expected_ids),
        "listed_count": len(listed_ids),
    }


def _score_evidence_ocr(
    row: pd.Series,
    context_column: str,
    model: str,
    tolerance_seconds: float = 5.0,
) -> dict[str, Any]:
    reference_text = str(row.get("ocr_reference") or "").strip()
    expected_ranges = _parse_time_ranges(row.get("video_time") or row.get("ocr_time_range") or row.get("time_range"))
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    call_ids: list[str] = []
    call_offsets: dict[str, float] = {}
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "evidence_ocr":
                continue
            call_id = _normalize_id(tool_call.get("id"))
            if call_id and call_id not in call_ids:
                call_ids.append(call_id)
                call_offsets[call_id] = _extract_tool_call_start_offset(tool_call)

    if not call_ids:
        return {
            "score": None,
            "reason": "context does not contain evidence_ocr tool_call",
            "extracted_result": "",
        }
    if not reference_text:
        return {
            "score": 0.0,
            "reason": "CSV ocr_reference is empty; cannot compare OCR result",
            "extracted_result": json.dumps({"call_ids": call_ids}, ensure_ascii=False),
        }
    if not expected_ranges:
        return {
            "score": 0.0,
            "reason": "CSV video_time is empty or not parseable; cannot match OCR time range",
            "extracted_result": json.dumps({"call_ids": call_ids, "ocr_reference": reference_text}, ensure_ascii=False),
        }

    matched_call_ids: list[str] = []
    evaluated: list[dict[str, Any]] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        start_offset = call_offsets.get(tool_call_id, 0.0)
        for item in _extract_ocr_items_from_tool_content(message.get("content")):
            item_ranges = item.get("ranges") if isinstance(item.get("ranges"), list) else []
            item_ranges = _offset_ranges(item_ranges, start_offset)
            time_matched = any(
                _range_matches(expected, actual, tolerance=tolerance_seconds)
                for expected in expected_ranges
                for actual in item_ranges
            )
            score_item = (
                _score_reference_text_match(
                    reference_text,
                    str(item.get("text") or ""),
                    model,
                    step="evidence_ocr_text_match",
                )
                if time_matched
                else {"score": None, "reason": "time range did not match"}
            )
            evaluated.append(
                {
                    "time_matched": time_matched,
                    "score": score_item.get("score"),
                    "reason": score_item.get("reason"),
                    "ocr_text": str(item.get("text") or ""),
                    "ocr_ranges": [[float(s), float(e)] for s, e in item_ranges],
                    "start_offset_seconds": start_offset,
                    "asset_id": item.get("asset_id"),
                    "library_id": item.get("library_id"),
                    "ocr_recognized": item.get("ocr_recognized"),
                }
            )

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"evidence_ocr was called, but no matching tool_call_id response was found; call_ids={call_ids}",
            "extracted_result": json.dumps({"expected_ranges": expected_ranges}, ensure_ascii=False),
        }
    if not evaluated:
        return {
            "score": 0.0,
            "reason": "evidence_ocr response did not contain parseable OCR evidence",
            "extracted_result": json.dumps({"matched_call_ids": matched_call_ids}, ensure_ascii=False),
        }

    matched_items = [item for item in evaluated if item["time_matched"]]
    scored_items = [item for item in matched_items if item.get("score") is not None]
    average_score = (
        round(sum(float(item["score"]) for item in scored_items) / len(scored_items), 4)
        if scored_items
        else None
    )
    if matched_items and not scored_items:
        return {
            "score": None,
            "reason": "evidence_ocr matched time range, but model scoring produced no valid score",
            "extracted_result": json.dumps(
                {
                    "matched_call_ids": matched_call_ids,
                    "call_offsets": call_offsets,
                    "expected_ranges": [[s, e] for s, e in expected_ranges],
                    "ocr_reference": reference_text,
                    "evaluated_ocr": evaluated,
                    "matched_count": len(matched_items),
                    "evaluated_count": len(evaluated),
                },
                ensure_ascii=False,
            ),
            "matched_count": len(matched_items),
            "evaluated_count": len(evaluated),
        }
    reason = (
        f"evidence_ocr matched {len(matched_items)} items within video_time +/-{tolerance_seconds:g}s; average_model_score={average_score}"
        if matched_items
        else f"evidence_ocr returned no item matching video_time +/-{tolerance_seconds:g}s"
    )
    return {
        "score": average_score,
        "reason": reason,
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "call_offsets": call_offsets,
                "expected_ranges": [[s, e] for s, e in expected_ranges],
                "ocr_reference": reference_text,
                "evaluated_ocr": evaluated,
                "matched_count": len(matched_items),
                "scored_count": len(scored_items),
                "evaluated_count": len(evaluated),
                "average_model_score": average_score,
            },
            ensure_ascii=False,
        ),
        "matched_count": len(matched_items),
        "evaluated_count": len(evaluated),
    }


def _score_evidence_asr(
    row: pd.Series,
    context_column: str,
    model: str,
    tolerance_seconds: float = 5.0,
) -> dict[str, Any]:
    reference_text = str(row.get("asr_reference") or "").strip()
    expected_ranges = _parse_time_ranges(row.get("video_time") or row.get("asr_time_range") or row.get("time_range"))
    context = _parse_context_messages(row.get(context_column))
    if not isinstance(context, list):
        return {
            "score": 0.0,
            "reason": f"{context_column} is not a parseable message list",
            "extracted_result": "",
        }

    call_ids: list[str] = []
    call_offsets: dict[str, float] = {}
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or function.get("name") != "evidence_asr":
                continue
            call_id = _normalize_id(tool_call.get("id"))
            if call_id and call_id not in call_ids:
                call_ids.append(call_id)
                call_offsets[call_id] = _extract_tool_call_start_offset(tool_call)

    if not call_ids:
        return {
            "score": None,
            "reason": "context does not contain evidence_asr tool_call",
            "extracted_result": "",
        }
    if not reference_text:
        return {
            "score": 0.0,
            "reason": "CSV asr_reference is empty; cannot compare ASR result",
            "extracted_result": json.dumps({"call_ids": call_ids}, ensure_ascii=False),
        }
    if not expected_ranges:
        return {
            "score": 0.0,
            "reason": "CSV video_time is empty or not parseable; cannot match ASR time range",
            "extracted_result": json.dumps({"call_ids": call_ids, "asr_reference": reference_text}, ensure_ascii=False),
        }

    matched_call_ids: list[str] = []
    all_segments: list[dict[str, Any]] = []
    matched_segments: list[dict[str, Any]] = []
    for message in context:
        if not isinstance(message, dict):
            continue
        tool_call_id = _normalize_id(message.get("tool_call_id"))
        if tool_call_id not in call_ids:
            continue
        matched_call_ids.append(tool_call_id)
        start_offset = call_offsets.get(tool_call_id, 0.0)
        for segment in _extract_asr_segments_from_tool_content(message.get("content")):
            segment_range = segment.get("range")
            if not isinstance(segment_range, tuple):
                continue
            segment_range = _offset_ranges([segment_range], start_offset)[0]
            time_matched = any(
                _range_matches(expected, segment_range, tolerance=tolerance_seconds)
                for expected in expected_ranges
            )
            score_item = (
                _score_reference_text_match(
                    reference_text,
                    str(segment.get("text") or ""),
                    model,
                    step="evidence_asr_text_match",
                )
                if time_matched
                else {"score": None, "reason": "time range did not match"}
            )
            item = {
                "time_matched": time_matched,
                "score": score_item.get("score"),
                "reason": score_item.get("reason"),
                "text": str(segment.get("text") or ""),
                "range": [float(segment_range[0]), float(segment_range[1])],
                "start_offset_seconds": start_offset,
                "asset_id": segment.get("asset_id"),
                "library_id": segment.get("library_id"),
                "transcribed": segment.get("transcribed"),
                "asr_empty": segment.get("asr_empty"),
            }
            all_segments.append(item)
            if time_matched:
                matched_segments.append(item)

    if not matched_call_ids:
        return {
            "score": 0.0,
            "reason": f"evidence_asr was called, but no matching tool_call_id response was found; call_ids={call_ids}",
            "extracted_result": json.dumps({"expected_ranges": expected_ranges}, ensure_ascii=False),
        }
    if not all_segments:
        return {
            "score": 0.0,
            "reason": "evidence_asr response did not contain parseable asr_segments",
            "extracted_result": json.dumps({"matched_call_ids": matched_call_ids}, ensure_ascii=False),
        }
    if not matched_segments:
        return {
            "score": 0.0,
            "reason": f"evidence_asr returned no segments matching video_time +/-{tolerance_seconds:g}s",
            "extracted_result": json.dumps(
                {
                    "matched_call_ids": matched_call_ids,
                    "call_offsets": call_offsets,
                    "expected_ranges": [[s, e] for s, e in expected_ranges],
                    "all_segments": all_segments,
                },
                ensure_ascii=False,
            ),
            "matched_count": 0,
            "segment_count": len(all_segments),
        }

    scored_segments = [item for item in matched_segments if item.get("score") is not None]
    average_score = (
        round(sum(float(item["score"]) for item in scored_segments) / len(scored_segments), 4)
        if scored_segments
        else None
    )
    if matched_segments and not scored_segments:
        return {
            "score": None,
            "reason": "evidence_asr matched segments, but model scoring produced no valid score",
            "extracted_result": json.dumps(
                {
                    "matched_call_ids": matched_call_ids,
                    "call_offsets": call_offsets,
                    "expected_ranges": [[s, e] for s, e in expected_ranges],
                    "asr_reference": reference_text,
                    "matched_segments": matched_segments,
                    "all_segments": all_segments,
                    "matched_count": len(matched_segments),
                    "scored_count": len(scored_segments),
                    "segment_count": len(all_segments),
                },
                ensure_ascii=False,
            ),
            "matched_count": len(matched_segments),
            "segment_count": len(all_segments),
        }
    return {
        "score": average_score,
        "reason": (
            f"evidence_asr matched {len(matched_segments)} segments within video_time +/-{tolerance_seconds:g}s; "
            f"average_model_score={average_score}"
        ),
        "extracted_result": json.dumps(
            {
                "matched_call_ids": matched_call_ids,
                "call_offsets": call_offsets,
                "expected_ranges": [[s, e] for s, e in expected_ranges],
                "asr_reference": reference_text,
                "matched_segments": matched_segments,
                "all_segments": all_segments,
                "average_model_score": average_score,
                "matched_count": len(matched_segments),
                "scored_count": len(scored_segments),
                "segment_count": len(all_segments),
            },
            ensure_ascii=False,
        ),
        "matched_count": len(matched_segments),
        "segment_count": len(all_segments),
    }


def _compact_json_text(value: Any, limit: int = 24000) -> str:
    parsed = _loads_jsonish(value)
    if parsed is None:
        return ""
    if isinstance(parsed, str):
        text = parsed
    else:
        text = json.dumps(parsed, ensure_ascii=False, indent=2)
    if len(text) > limit:
        return text[:limit] + "\n...[truncated]"
    return text


def _normalize_dimensions(value: Any) -> list[str]:
    if value is None:
        return list(DEFAULT_DIMENSIONS)
    if isinstance(value, str):
        raw = [x.strip() for x in value.split(",")]
    elif isinstance(value, list):
        raw = [str(x).strip() for x in value]
    else:
        raise ValueError(f"tool_call.dimensions must be a string or list: {value}")
    dims: list[str] = []
    for item in raw:
        if item and item not in dims:
            dims.append(item)
    if not dims:
        raise ValueError("tool_call.dimensions cannot be empty")
    unsupported = [dim for dim in dims if dim not in DETERMINISTIC_DIMENSIONS]
    if unsupported:
        raise ValueError(f"Unsupported tool_call dimensions: {unsupported}")
    return dims


def _tool_call_config(dataset_yaml: Path | None) -> dict[str, Any]:
    cfg = _read_yaml(dataset_yaml)
    stage3 = cfg.get("stage3_evaluate", {}) if isinstance(cfg.get("stage3_evaluate"), dict) else {}
    rule = (
        stage3.get("tool_call")
        or stage3.get("context_rule")
        or stage3.get("context_score")
        or {}
    )
    if not isinstance(rule, dict):
        raise ValueError("stage3_evaluate.tool_call must be an object")
    return rule


def evaluate_row(
    row: pd.Series,
    *,
    model: str,
    dimensions: list[str],
    context_column: str,
    search_top_k: int = 5,
    video_time_tolerance_seconds: float = 5.0,
) -> dict[str, Any]:
    context_text = _compact_json_text(row.get(context_column))
    call_counts = _extract_tool_call_counts(row.get(context_column))
    if not context_text:
        details = {
            dim: {"score": None, "reason": f"missing {context_column} content", "extracted_result": ""}
            for dim in dimensions
        }
        return {
            **{f"{dim}_score": None for dim in dimensions},
            **{f"{dim}_call_count": 0 for dim in dimensions},
            "tool_call_score": None,
            "tool_call_details": json.dumps({"dimensions": details, "overall_reason": f"missing {context_column} content"}, ensure_ascii=False),
        }

    scores: dict[str, float | None] = {}
    normalized_details: dict[str, Any] = {}

    if "knowledge_discover" in dimensions:
        discover_result = _score_knowledge_discover(row, context_column)
        scores["knowledge_discover"] = discover_result["score"]
        normalized_details["knowledge_discover"] = {
            "score": discover_result["score"],
            "reason": discover_result["reason"],
            "extracted_result": discover_result["extracted_result"],
        }

    if "knowledge_search" in dimensions:
        search_result = _score_knowledge_search(row, context_column, top_k=search_top_k)
        scores["knowledge_search"] = search_result["score"]
        normalized_details["knowledge_search"] = {
            "score": search_result["score"],
            "reason": search_result["reason"],
            "extracted_result": search_result["extracted_result"],
        }

    if "video_inspect" in dimensions:
        video_result = _score_video_inspect(row, context_column, tolerance_seconds=video_time_tolerance_seconds)
        scores["video_inspect"] = video_result["score"]
        normalized_details["video_inspect"] = {
            "score": video_result["score"],
            "reason": video_result["reason"],
            "extracted_result": video_result["extracted_result"],
        }

    if "image_inspect" in dimensions:
        image_result = _score_image_inspect(row, context_column, model=model)
        scores["image_inspect"] = image_result["score"]
        normalized_details["image_inspect"] = {
            "score": image_result["score"],
            "reason": image_result["reason"],
            "extracted_result": image_result["extracted_result"],
        }

    if "text_inspect" in dimensions:
        text_result = _score_text_inspect(row, context_column, model=model)
        scores["text_inspect"] = text_result["score"]
        normalized_details["text_inspect"] = {
            "score": text_result["score"],
            "reason": text_result["reason"],
            "extracted_result": text_result["extracted_result"],
        }

    if "list_video_segment" in dimensions:
        segment_result = _score_list_video_segment(row, context_column)
        scores["list_video_segment"] = segment_result["score"]
        normalized_details["list_video_segment"] = {
            "score": segment_result["score"],
            "reason": segment_result["reason"],
            "extracted_result": segment_result["extracted_result"],
        }

    if "evidence_ocr" in dimensions:
        ocr_result = _score_evidence_ocr(
            row,
            context_column,
            model=model,
            tolerance_seconds=video_time_tolerance_seconds,
        )
        scores["evidence_ocr"] = ocr_result["score"]
        normalized_details["evidence_ocr"] = {
            "score": ocr_result["score"],
            "reason": ocr_result["reason"],
            "extracted_result": ocr_result["extracted_result"],
        }

    if "evidence_asr" in dimensions:
        asr_result = _score_evidence_asr(
            row,
            context_column,
            model=model,
            tolerance_seconds=video_time_tolerance_seconds,
        )
        scores["evidence_asr"] = asr_result["score"]
        normalized_details["evidence_asr"] = {
            "score": asr_result["score"],
            "reason": asr_result["reason"],
            "extracted_result": asr_result["extracted_result"],
        }

    valid_scores = [s for s in scores.values() if s is not None]
    overall = round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else None
    details = {
        "dimensions": normalized_details,
        "overall_reason": "",
    }
    return {
        **{f"{dim}_score": scores[dim] for dim in dimensions},
        **{f"{dim}_call_count": call_counts.get(dim, 0) for dim in dimensions},
        "tool_call_score": overall,
        "tool_call_details": json.dumps(details, ensure_ascii=False),
    }


def load_batch_config(csv_path: Path, input_col: str, output_col: str) -> list[tuple[Path, Path]]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if input_col not in df.columns or output_col not in df.columns:
        raise ValueError(f"Config CSV missing columns: {input_col}/{output_col}; actual columns: {list(df.columns)}")
    jobs: list[tuple[Path, Path]] = []
    for _, row in df.iterrows():
        src = Path(str(row[input_col]).strip().strip('"'))
        dst = Path(str(row[output_col]).strip().strip('"'))
        if str(src) and str(dst):
            jobs.append((src, dst))
    return jobs


def build_tool_usage_df(
    df: pd.DataFrame,
    context_column: str,
    dimensions: list[str],
) -> pd.DataFrame:
    counts_by_row: list[dict[str, int]] = []
    for _, row in df.iterrows():
        counts_by_row.append(_extract_tool_call_counts(row.get(context_column)))

    rows: list[dict[str, Any]] = []
    question_col = "user_input" if "user_input" in df.columns else ("question" if "question" in df.columns else "")
    for row_idx, (_, row) in enumerate(df.iterrows()):
        counts = counts_by_row[row_idx]
        item: dict[str, Any] = {"row_index": row_idx}
        if question_col:
            item[question_col] = row.get(question_col)
        for tool_name in dimensions:
            item[f"{tool_name}_call_count"] = counts.get(tool_name, 0)
        rows.append(item)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate context against configured answer-key dimensions")
    parser.add_argument("--config-csv", required=True, help="CSV containing input/output path columns")
    parser.add_argument("--dataset-yaml", required=True, help="Dataset YAML used to read stage3_evaluate.tool_call")
    parser.add_argument("--input-col", default="\u8f93\u5165\u5730\u5740")
    parser.add_argument("--output-col", default="\u8f93\u51fa\u5730\u5740")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    global MAX_API_RETRIES, API_RETRY_DELAY, API_REQUEST_TIMEOUT
    args = parse_args()
    dataset_yaml = Path(args.dataset_yaml).resolve()
    rule = _tool_call_config(dataset_yaml)
    dimensions = _normalize_dimensions(rule.get("dimensions"))

    model = args.model or str(rule.get("model") or DEFAULT_MODEL)
    context_column = str(rule.get("context_column") or "context")
    search_top_k = int(rule.get("knowledge_search_top_k") or rule.get("search_top_k") or 5)
    video_time_tolerance_seconds = float(
        rule.get("video_time_tolerance_seconds") or rule.get("video_time_tolerance") or 5.0
    )
    if rule.get("api_max_retries") is not None:
        MAX_API_RETRIES = max(1, int(rule.get("api_max_retries")))
    if rule.get("api_retry_delay_seconds") is not None:
        API_RETRY_DELAY = max(0, int(rule.get("api_retry_delay_seconds")))
    if rule.get("api_request_timeout_seconds") is not None:
        API_REQUEST_TIMEOUT = max(1, int(rule.get("api_request_timeout_seconds")))
    jobs = load_batch_config(Path(args.config_csv), args.input_col, args.output_col)
    if not jobs:
        print("[WARN] No tool_call scoring jobs")
        return 0

    api_key = _get_api_key()
    print(f"[INFO] tool_call evaluator model={model}")
    print(f"[INFO] dimensions={dimensions}")
    print(f"[INFO] context_column={context_column}")
    print(f"[INFO] knowledge_search_top_k={search_top_k}")
    print(f"[INFO] video_time_tolerance_seconds={video_time_tolerance_seconds}")
    print(f"[INFO] api_request_timeout_seconds={API_REQUEST_TIMEOUT}, api_max_retries={MAX_API_RETRIES}")

    failed = 0
    for idx, (src, dst) in enumerate(jobs, start=1):
        print(f"\n[{idx}/{len(jobs)}] {src} -> {dst}")
        if not src.exists():
            print(f"  [ERROR] Input file does not exist: {src}")
            failed += 1
            continue
        df = pd.read_csv(src, encoding="utf-8-sig")
        stale_tool_columns = {
            "tool_call_score",
            *LEGACY_TOOL_OUTPUT_COLUMNS,
            *(f"{dim}_score" for dim in DEFAULT_DIMENSIONS),
            *(f"{dim}_call_count" for dim in DEFAULT_DIMENSIONS),
        }
        df = df.drop(
            columns=[column for column in stale_tool_columns if column in df.columns],
            errors="ignore",
        )
        rows: list[dict[str, Any]] = []

        checkpoint = dataframe_checkpoint(
            input_path=src,
            output_path=dst,
            stage="stage3_tool_call",
            frame=df,
            config={
                "model": model,
                "dimensions": dimensions,
                "context_column": context_column,
                "search_top_k": search_top_k,
                "video_time_tolerance_seconds": video_time_tolerance_seconds,
                "api_key_fingerprint": fingerprint(api_key),
            },
        )
        scored = {
            int(row_idx): dict(result)
            for row_idx, result in checkpoint.completed_results().items()
            if isinstance(result, dict)
        }

        def write_partial_output() -> None:
            partial_rows: list[dict[str, Any]] = []
            for row_idx, row in df.iterrows():
                base = row.to_dict()
                result = dict(scored.get(int(row_idx), {}))
                result.pop("tool_call_details", None)
                base.update(result)
                partial_rows.append(base)
            partial_df = pd.DataFrame(partial_rows)
            active_partial_dimensions = [
                dim
                for dim in dimensions
                if pd.to_numeric(
                    partial_df.get(f"{dim}_call_count", pd.Series(0, index=partial_df.index)), errors="coerce"
                ).fillna(0).sum() > 0
            ]
            if "tool_call_score" not in partial_df.columns:
                partial_df["tool_call_score"] = pd.NA
            partial_columns = ["tool_call_score"]
            for dim in active_partial_dimensions:
                partial_columns.extend([f"{dim}_score", f"{dim}_call_count"])
            generated_columns = {
                "tool_call_score",
                *(f"{dim}_score" for dim in dimensions),
                *(f"{dim}_call_count" for dim in dimensions),
            }
            passthrough_columns = [
                column for column in partial_df.columns if column not in generated_columns
            ]
            partial_df = partial_df[[*passthrough_columns, *partial_columns]]
            write_dataframe_atomic(partial_df, dst)

        write_partial_output()

        def score_one(item: tuple[int, pd.Series]) -> tuple[int, dict[str, Any]]:
            row_idx, row = item
            return row_idx, evaluate_row(
                row,
                model=model,
                dimensions=dimensions,
                context_column=context_column,
                search_top_k=search_top_k,
                video_time_tolerance_seconds=video_time_tolerance_seconds,
            )

        pending_items = [item for item in df.iterrows() if int(item[0]) not in scored]
        checkpoint.mark_running([int(row_idx) for row_idx, _ in pending_items])
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
            futures = {
                ex.submit(score_one, item): int(item[0])
                for item in pending_items
            }
            for future in concurrent.futures.as_completed(futures):
                row_idx = futures[future]
                try:
                    _, result = future.result()
                    scored[int(row_idx)] = result
                    checkpoint.record(int(row_idx), "success", result)
                    write_partial_output()
                    print(f"  [PROGRESS] row {len(scored)}/{len(df)} done")
                except Exception as exc:
                    print(f"  [ERROR] tool_call scoring failed: {exc}")
                    checkpoint.record(int(row_idx), "failed", {"error": str(exc)})
                    write_partial_output()
                    failed += 1

        audit_rows: list[dict[str, Any]] = []
        question_col = "user_input" if "user_input" in df.columns else "question"
        for row_idx, row in df.iterrows():
            base = row.to_dict()
            result = dict(scored.get(int(row_idx), {}))
            details_text = result.pop("tool_call_details", "")
            details = _loads_jsonish_deep(details_text)
            audit_rows.append(
                {
                    "row_index": int(row_idx),
                    "user_input": row.get(question_col),
                    "details": details if isinstance(details, dict) else {},
                }
            )
            base.update(result)
            rows.append(base)

        out_df = pd.DataFrame(rows)
        active_dimensions = [
            dim
            for dim in dimensions
            if pd.to_numeric(
                out_df.get(f"{dim}_call_count", pd.Series(0, index=out_df.index)), errors="coerce"
            ).fillna(0).sum()
            > 0
        ]
        if "tool_call_score" not in out_df.columns:
            out_df["tool_call_score"] = pd.NA
        compact_tool_columns = ["tool_call_score"]
        for dim in active_dimensions:
            compact_tool_columns.extend([f"{dim}_score", f"{dim}_call_count"])
        all_generated_tool_columns = {
            "tool_call_score",
            *(f"{dim}_score" for dim in dimensions),
            *(f"{dim}_call_count" for dim in dimensions),
        }
        non_tool_columns = [
            column
            for column in out_df.columns
            if column not in all_generated_tool_columns
        ]
        out_df = out_df[[*non_tool_columns, *compact_tool_columns]]
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_dataframe_atomic(out_df, dst)
        tool_usage_path = dst.with_name(f"{dst.stem}_tool_calls.csv")
        build_tool_usage_df(df, context_column, active_dimensions).to_csv(
            tool_usage_path,
            index=False,
            encoding="utf-8-sig",
        )
        summary = {
            "tool_call_score": pd.to_numeric(out_df.get("tool_call_score"), errors="coerce").mean(),
        }
        for dim in active_dimensions:
            score_col = f"{dim}_score"
            count_col = f"{dim}_call_count"
            summary[score_col] = pd.to_numeric(
                out_df.get(score_col), errors="coerce"
            ).mean()
            summary[count_col] = int(
                pd.to_numeric(out_df.get(count_col), errors="coerce").fillna(0).sum()
            )
        json_path = dst.with_name(f"{dst.stem}_tool_call_scores.json")
        json_path.write_text(
            json.dumps(
                {
                    key: (
                        int(value)
                        if key.endswith("_call_count")
                        else (round(float(value), 4) if pd.notna(value) else None)
                    )
                    for key, value in summary.items()
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        audit_path = dst.with_name(f"{dst.stem}_tool_call_details.json")
        audit_path.write_text(
            json.dumps(audit_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  [INFO] scored tools: {active_dimensions}")
        print(f"  [OK] output: {dst}")

    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
