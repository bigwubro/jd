#!/usr/bin/env python3
"""AutoTest 2.0 batch QA runner via the viknow-platform agent API.

Goals:
- No dependency on `viknow` python package.
- Direct input from values resolved out of ``testset.pipeline.yaml``.
- Concurrent HTTP calls to improve throughput.

The Playground at ``http://36.103.198.236:15198/`` serves the UI. Questions go to
the Access API on ``http://36.103.198.236:15175``:

POST {api_base}/api/v1/agent/agents/viknow-v2/sessions
Headers:
  X-App-Key: <app key>
JSON body:
    {"message": ..., "user_id": ..., "library_ids": ["library-a", "library-b"], "agent_model": ...}

The call returns a run id. This script polls the run, then reads its history and
folds tool events back into the Stage 1 CSV columns.

Notes:
- Do NOT hardcode real tokens in this repository.
- Provide the app key via `--access-token` or env `VIKNOW_ACCESS_TOKEN`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import certifi
import httpx
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from metrics.evidence_contexts import extract_agent_evidence_contexts
except ImportError:  # Support imports as scripts.answer_with_context_RAG_v2 in local tools.
    from metrics.evidence_contexts import extract_agent_evidence_contexts

try:
    from regression_checkpoint import (
        SampleCheckpoint,
        checkpoint_path,
        fingerprint,
        write_dataframe_atomic,
    )
except ImportError:  # Support imports as scripts.answer_with_context_RAG_v2 in local tools.
    from scripts.regression_checkpoint import (
        SampleCheckpoint,
        checkpoint_path,
        fingerprint,
        write_dataframe_atomic,
    )

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


# Playground UI is :15198. The agent API for that environment is :15175.
DEFAULT_API_URL = "http://36.103.198.236:15175"
DEFAULT_AGENT_ID = "viknow-v2"
DEFAULT_USER_ID =   "8c561a20-0c28-438d-b614-b9e26c0ea97e"
#"20bc8a6e-8ebe-4bdf-9848-7021cdcc4b24"#"8c561a20-0c28-438d-b614-b9e26c0ea97e"#"b140a036-ab57-41fb-a9b6-2c80195addf9"
DEFAULT_LIBRARY_ID ="Regression_Test_Lib"    # "001113084443000008"  #"Regression_Test_Lib"
DEFAULT_STYLE = "detailed"  # detailed/minimalist
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
INSPECT_TOOLS = {
    "video_inspect",
    "document_inspect",
    "image_inspect",
    "text_inspect",
    "visual_ground",
}
_TERMINAL_RUN_STATUSES = {"completed", "failed", "incomplete", "interrupted"}
DEFAULT_API_EXECUTION_TIMEOUT_S = 900
DEFAULT_HTTP_CLIENT_TIMEOUT_S = 1800
PERFORMANCE_COLUMNS = [
    "ttft",
    "total_cost",
    "token_in",
    "token_out",
    "tool_call_count",
    "thinking_step",
]

AUTOTEST_STATUS_KEY = "_autotest_request_status"
AUTOTEST_ERROR_KEY = "_autotest_request_error"
AUTOTEST_ELAPSED_KEY = "_autotest_request_elapsed_s"


class EmptyAnswerError(ValueError):
    """An API response had metadata but no answer; retain its partial result."""

    def __init__(self, message: str, result: Tuple[str, List[str], dict, dict]):
        super().__init__(message)
        self.result = result


logger = logging.getLogger("batch_answer_with_context_http")


def _percentile(sorted_values: List[float], p: float) -> float:
    """Return pth percentile (0-100) from a sorted list."""

    if not sorted_values:
        return 0.0
    if p <= 0:
        return float(sorted_values[0])
    if p >= 100:
        return float(sorted_values[-1])
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return float(sorted_values[f])
    d0 = sorted_values[f] * (c - k)
    d1 = sorted_values[c] * (k - f)
    return float(d0 + d1)


@dataclass(frozen=True)
class TestCombo:
    qa_csv_basename: str


def _normalize_csv_cell(val: object) -> str:
    """Normalize values read from CSV/Excel exports.

    - Preserve leading zeros for IDs by always using string dtype when reading.
    - Remove common Excel artifact: "123.0" -> "123".
    """

    s = str(val).strip()
    if not s:
        return ""
    if re.fullmatch(r"\d+\.0+", s):
        return s.split(".", 1)[0]
    return s


def build_qa_basename_map(qa_paths: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for p in qa_paths:
        mapping[Path(p).name] = p
    return mapping


def normalize_qa_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the internal 2.0 columns expected by generation and evaluation."""
    aliases = {
        "user_input": "问题内容",
        "reference": "标答",
        "reference_contexts": "证据",
        "question_id": "question_id",
        "question_type": "问题类型",
        "intent_type": "意图类型",
        "answerable": "是否可答",
        "needs_clarification": "是否需要澄清",
        "context_type": "上下文类型",
    }
    for internal_name, source_name in aliases.items():
        if internal_name not in df.columns and source_name in df.columns:
            df[internal_name] = df[source_name]
    return df


def ensure_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "response" not in df.columns:
        df["response"] = ""
    if "retrieved_contexts" not in df.columns:
        df["retrieved_contexts"] = ""
    if "context" not in df.columns:
        df["context"] = ""
    if "metadata" not in df.columns:
        df["metadata"] = ""
    if "citations" not in df.columns:
        df["citations"] = ""
    if "agent_evidence_contexts" not in df.columns:
        df["agent_evidence_contexts"] = ""
    if "agent_evidence_context_count" not in df.columns:
        df["agent_evidence_context_count"] = ""
    df["agent_evidence_context_count"] = df["agent_evidence_context_count"].astype("object")
    if "agent_evidence_context_status" not in df.columns:
        df["agent_evidence_context_status"] = ""
    if "trace_id" not in df.columns:
        df["trace_id"] = pd.Series([""] * len(df), index=df.index, dtype="object")
    else:
        df["trace_id"] = df["trace_id"].astype("object")
    for col in ("platform_run_id", "platform_session_id"):
        if col not in df.columns:
            df[col] = pd.Series([""] * len(df), index=df.index, dtype="object")
        else:
            df[col] = df[col].astype("object")
    for col in ("request_status", "request_error", "request_elapsed_s"):
        if col not in df.columns:
            df[col] = pd.Series([""] * len(df), index=df.index, dtype="object")
        else:
            df[col] = df[col].astype("object")
    for col in PERFORMANCE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.Series([""] * len(df), index=df.index, dtype="object")
        else:
            df[col] = df[col].astype("object")
    return df


def dataframe_indexed_queries(
    df: pd.DataFrame, query_col: str = "user_input"
) -> List[Tuple[int, str, str, List[dict]]]:
    if query_col not in df.columns:
        raise ValueError(f"问答对CSV缺少列 '{query_col}'. 实际列: {list(df.columns)}")

    has_did = "did" in df.columns
    has_attachments = "attachments" in df.columns
    indexed: List[Tuple[int, str, str, List[dict]]] = []
    for idx, row in df.iterrows():
        val = row[query_col]
        if pd.isna(val):
            continue
        q = str(val).strip()
        if not q:
            continue

        # 读取CSV中原始did（可选列，缺失时留空）
        fixed_did = ""
        if has_did:
            fixed_did = _normalize_csv_cell(row["did"]) if not pd.isna(row["did"]) else ""

        # 解析attachments为列表（可选列，缺失时为空列表）
        attach_list: List[dict] = []
        if has_attachments:
            attach_str = str(row["attachments"]).strip() if not pd.isna(row["attachments"]) else "[]"
            try:
                attach_list = json.loads(attach_str)
            except Exception:
                attach_list = []

        indexed.append((int(idx), q, fixed_did, attach_list))
    return indexed



def _strip_citation_like_markers(answer: str) -> str:
    """Remove citation-like markers such as [1], [2]."""

    if not isinstance(answer, str):
        return ""
    # Avoid greedy removal across the entire string.
    return re.sub(r"\[[^\]]*\]", "", answer).strip()


def _pick_performance(*candidates: object) -> dict:
    for candidate in candidates:
        if isinstance(candidate, dict):
            perf = candidate.get("performance")
            if isinstance(perf, dict):
                return perf
    return {}


def _answer_fields(value: object) -> Tuple[str, object, object, object]:
    """Return content/context/metadata/performance from an answer-like value."""
    if isinstance(value, str):
        return value, None, None, None
    if not isinstance(value, dict):
        return "", None, None, None

    content = value.get("content")
    if content is None:
        content = value.get("answer")
    if content is None:
        content = value.get("response")
    if content is None:
        content = value.get("text")

    if isinstance(content, (dict, list)):
        content = json.dumps(content, ensure_ascii=False)
    elif content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    # ``context`` may be the complete agent dialogue Trace. Only the explicit
    # retrieved_contexts field is eligible as passage text for retrieval metrics.
    contexts = value.get("retrieved_contexts")
    return content, contexts, value.get("metadata"), value.get("performance")


def _extract_api_answer(resp_json: dict) -> Tuple[str, List[str], dict, dict]:
    """Extract answer, retrieved contexts, metadata, and performance from API response JSON."""
    if not isinstance(resp_json, dict):
        raise ValueError("Response JSON is not an object")

    # 2.0 eval/runs returns the model result in top-level ``response`` while
    # 1.0 uses ``body.answer.content``.  Do not stringify JSON null: doing so
    # writes the literal text "None" into every CSV response cell.
    response_content, response_contexts, response_metadata, _ = _answer_fields(
        resp_json.get("response")
    )
    answer_content, answer_contexts, answer_metadata, _ = _answer_fields(
        resp_json.get("answer")
    )
    content = response_content or answer_content
    retrieved_contexts = (
        response_contexts
        if response_contexts is not None
        else answer_contexts
        if answer_contexts is not None
        else resp_json.get("retrieved_contexts", [])
    )
    metadata = (
        response_metadata
        if isinstance(response_metadata, dict)
        else answer_metadata
        if isinstance(answer_metadata, dict)
        else resp_json.get("metadata", {})
    )
    performance = _pick_performance(
        resp_json.get("response"), resp_json.get("answer"), resp_json
    )

    if retrieved_contexts is None:
        retrieved_contexts = []
    if not isinstance(retrieved_contexts, list):
        retrieved_contexts = [str(retrieved_contexts)]

    if not isinstance(metadata, dict):
        metadata = {}

    raw_context_trace = resp_json.get("context")
    if raw_context_trace is None:
        for answer_like in (resp_json.get("response"), resp_json.get("answer")):
            if isinstance(answer_like, dict) and answer_like.get("context") is not None:
                raw_context_trace = answer_like.get("context")
                break
    if raw_context_trace is not None:
        metadata = dict(metadata)
        metadata["context_trace_raw"] = raw_context_trace

    # Compatibility with the older dialog-service envelope:
    # {"body": {"answer": {"content": ..., "retrieved_contexts": ..., "metadata": ...}}}
    body = resp_json.get("body")
    if isinstance(body, dict):
        answer_obj = body.get("answer")
        performance = _pick_performance(body, resp_json, metadata)
        nested_content, nested_contexts, nested_metadata, _ = _answer_fields(answer_obj)
        if nested_content and not content:
            content = nested_content
        if nested_contexts is not None and response_contexts is None and answer_contexts is None:
            retrieved_contexts = nested_contexts
        if isinstance(answer_obj, dict) and answer_obj.get("context") is not None:
            metadata = dict(metadata)
            metadata.setdefault("context_trace_raw", answer_obj.get("context"))
        if (
            isinstance(nested_metadata, dict)
            and not isinstance(response_metadata, dict)
            and not isinstance(answer_metadata, dict)
        ):
            metadata = nested_metadata
        performance = _pick_performance(answer_obj, body, resp_json, metadata)

    content = content.strip()
    retrieved_contexts = [str(x) for x in retrieved_contexts if str(x).strip()]
    metadata = dict(metadata)
    trace_candidates = [
        resp_json,
        resp_json.get("response"),
        resp_json.get("answer"),
        body,
        metadata,
    ]
    if isinstance(body, dict):
        trace_candidates.append(body.get("answer"))
    for candidate in trace_candidates:
        if not isinstance(candidate, dict):
            continue
        trace_id = candidate.get("langfuse_trace_id") or candidate.get("trace_id")
        if trace_id is not None and str(trace_id).strip():
            metadata["langfuse_trace_id"] = str(trace_id).strip()
            break
    performance = _pick_performance(metadata, {"performance": performance})
    return content, retrieved_contexts, metadata, performance



def _platform_api_base(api_url: str) -> str:
    """Accept either the Access origin or a leftover eval-runs URL."""
    text = str(api_url or "").strip().rstrip("/")
    for suffix in ("/api/v1/eval/runs", "/playground"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.rstrip("/")


def _selected_library_ids(library_ids: Optional[List[str]]) -> List[str]:
    selected = [str(item).strip() for item in (library_ids or []) if str(item).strip()]
    if not selected:
        logger.info("No library_id provided; using %s", DEFAULT_LIBRARY_ID)
        return [DEFAULT_LIBRARY_ID]
    return selected


def _json_object(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _event_timestamp(value: object) -> float | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _search_summary(data: dict) -> dict:
    library_id = str(data.get("library_id") or "")
    candidates = []
    for item in data.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        candidate = {
            "id": item.get("id"),
            "evidence_id": item.get("id"),
            "chunk_id": meta.get("chunk_id") or item.get("id"),
            "asset_id": (
                item.get("asset_id") or item.get("document_id") or item.get("doc_id")
                or meta.get("asset_id") or meta.get("document_id") or meta.get("doc_id")
                or meta.get("video_id") or meta.get("full_doc_id")
            ),
            "library_id": meta.get("library_id") or library_id,
            "title": item.get("title"),
        }
        document_id = item.get("document_id") or item.get("doc_id") or meta.get("document_id") or meta.get("doc_id")
        if document_id is not None:
            candidate["document_id"] = document_id
        start = meta.get("begin_ts")
        end = meta.get("end_ts")
        if start is None:
            start = item.get("begin_ts")
        if end is None:
            end = item.get("end_ts")
        if start is not None and end is not None:
            candidate["time_range"] = {"start_seconds": start, "end_seconds": end}
        for key in ("page", "bbox", "page_size"):
            value = item.get(key)
            if value is None:
                value = meta.get(key)
            if value is not None:
                candidate[key] = value
        segments = []
        parts = item.get("parts") if isinstance(item.get("parts"), list) else meta.get("parts")
        for part in parts or []:
            if not isinstance(part, dict):
                continue
            time_range = part.get("time_range")
            segment = {
                key: part[key]
                for key in ("page", "bbox", "page_size", "segment_id", "time_range")
                if part.get(key) is not None
            }
            if "time_range" not in segment and (
                part.get("start_seconds") is not None or part.get("end_seconds") is not None
            ):
                segment["time_range"] = {
                    "start_seconds": part.get("start_seconds"),
                    "end_seconds": part.get("end_seconds"),
                }
            if segment:
                segments.append(segment)
            if isinstance(time_range, dict) and "time_range" not in candidate:
                candidate["time_range"] = time_range
            if part.get("page") is not None:
                candidate.setdefault("page", part["page"])
            if part.get("bbox") is not None:
                candidate.setdefault("bbox", part["bbox"])
            if part.get("page_size") is not None:
                candidate.setdefault("page_size", part["page_size"])
        if segments:
            candidate["segments"] = segments
        candidates.append(candidate)
    summary = {
        "library_id": library_id,
        "query": data.get("query"),
        "candidates": candidates,
        "candidate_count": data.get("candidate_count", len(candidates)),
        "complete": data.get("complete", True),
        "truncated": data.get("truncated", False),
    }
    for key in ("requested_top_k", "top_k", "topK", "topk", "k", "limit"):
        if data.get(key) is not None:
            summary["requested_top_k"] = data[key]
            break
    return summary


def _search_evidence_locations(data: dict) -> list[dict]:
    """Keep compact video/document locators for knowledge_search records."""
    locations = []
    default_library_id = str(data.get("library_id") or "")
    for item in data.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        location = {
            "id": item.get("id"),
            "asset_id": (
                item.get("asset_id") or item.get("document_id") or item.get("doc_id")
                or metadata.get("asset_id") or metadata.get("document_id") or metadata.get("doc_id")
                or metadata.get("video_id") or metadata.get("full_doc_id")
            ),
            "library_id": metadata.get("library_id") or item.get("library_id") or default_library_id,
            "title": item.get("title") or metadata.get("file_name") or metadata.get("document_name"),
        }
        document_id = item.get("document_id") or item.get("doc_id") or metadata.get("document_id") or metadata.get("doc_id")
        if document_id is not None:
            location["document_id"] = document_id
        start = metadata.get("begin_ts", item.get("begin_ts"))
        end = metadata.get("end_ts", item.get("end_ts"))
        if start is not None or end is not None:
            location["time_range"] = {
                "start_seconds": start,
                "end_seconds": end,
            }
        for part in item.get("parts") or []:
            if not isinstance(part, dict):
                continue
            time_range = part.get("time_range")
            if isinstance(time_range, dict):
                location["time_range"] = time_range
            if part.get("page") not in (None, [], ""):
                location["page"] = part["page"]
            if part.get("bbox") is not None:
                location["bbox"] = part["bbox"]
        parts = item.get("parts") if isinstance(item.get("parts"), list) else metadata.get("parts")
        segments = [
            {
                key: part[key]
                for key in ("page", "bbox", "page_size", "segment_id", "time_range")
                if part.get(key) is not None
            }
            for part in (parts or [])
            if isinstance(part, dict)
            and any(part.get(key) is not None for key in ("page", "bbox", "time_range"))
        ]
        if segments:
            location["segments"] = segments
        if metadata.get("page") not in (None, [], "") and "page" not in location:
            location["page"] = metadata["page"]
        if metadata.get("bbox") is not None and "bbox" not in location:
            location["bbox"] = metadata["bbox"]
        if metadata.get("page_size") is not None and "page_size" not in location:
            location["page_size"] = metadata["page_size"]
        locations.append({key: value for key, value in location.items() if value is not None})
    return locations


def _search_evidence_details(data: dict) -> dict[str, dict]:
    """Index returned document evidence so citation metadata can include its text."""
    details: dict[str, dict] = {}
    for item in data.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        item_metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        evidence_id = str(
            item.get("id")
            or item_metadata.get("evidence_id")
            or item_metadata.get("chunk_id")
            or ""
        ).strip()
        if not evidence_id:
            continue
        source = {
            "evidence_id": evidence_id,
            "asset_id": item_metadata.get("asset_id") or item_metadata.get("full_doc_id") or "",
            "library_id": item_metadata.get("library_id") or data.get("library_id") or "",
        }
        for key in ("page", "bbox", "segment_content", "chunk_content", "content", "text", "page_content"):
            value = item.get(key)
            if value in (None, ""):
                value = item_metadata.get(key)
            if value not in (None, ""):
                source[key] = value
        for part in item.get("parts") or []:
            if not isinstance(part, dict):
                continue
            for key in ("page", "bbox", "segment_content", "chunk_content", "content", "text", "page_content"):
                if source.get(key) in (None, "") and part.get(key) not in (None, ""):
                    source[key] = part[key]
        details[evidence_id] = source
        chunk_id = str(item_metadata.get("chunk_id") or "").strip()
        if chunk_id:
            details[chunk_id] = source
    return details


def _enrich_citations_with_search_evidence(citations: dict, evidence: dict[str, dict]) -> dict:
    """Attach retrieved document text to platform citations when it is available."""
    if not isinstance(citations, dict) or not evidence:
        return citations
    enriched = dict(citations)
    for key, citation in enriched.items():
        if not isinstance(citation, dict):
            continue
        source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
        evidence_id = str(
            source.get("evidence_id")
            or source.get("chunk_id")
            or source.get("id")
            or citation.get("evidence_id")
            or citation.get("chunk_id")
            or citation.get("id")
            or ""
        ).strip()
        detail = evidence.get(evidence_id)
        if not detail:
            continue
        merged_source = dict(detail)
        merged_source.update(source)
        if not merged_source.get("segment_content") and not merged_source.get("chunk_content"):
            for content_key in ("content", "text", "page_content"):
                if merged_source.get(content_key):
                    merged_source["segment_content"] = merged_source[content_key]
                    break
        enriched[key] = {**citation, "source": merged_source}
    return enriched


def _inspect_summaries(tool_name: str, data: dict) -> list[dict]:
    result = data.get("result") if isinstance(data.get("result"), dict) else data
    claims = result.get("claims") if isinstance(result, dict) else None
    if not isinstance(claims, list):
        claims = data.get("claims") if isinstance(data.get("claims"), list) else []
    summaries = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        sources = []
        if isinstance(claim.get("source"), dict):
            sources.append(claim["source"])
        sources.extend(
            source for source in claim.get("sources") or [] if isinstance(source, dict)
        )
        if not sources:
            sources = [claim]
        for source in sources:
            evidence_id = str(source.get("evidence_id") or claim.get("evidence_id") or "").strip()
            if not evidence_id:
                continue
            summaries.append(
                {
                    "tool": tool_name,
                    "locator": {
                        "evidence_id": evidence_id,
                        "asset_id": source.get("asset_id") or "",
                        "library_id": source.get("library_id") or "",
                    },
                }
            )
    return summaries


def _tool_arguments(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _result_from_platform_events(
    events: list,
    run: dict,
    *,
    trace_name: str,
    platform_run_id: str | None = None,
) -> Tuple[str, List[dict], dict, dict]:
    """Fold one platform run history into the Stage 1 CSV fields."""
    answer = ""
    citations: dict = {}
    token_usage: dict = {}
    context_messages: List[dict] = []
    tool_names: List[str] = []
    completed_tool_count = 0
    model_calls = 0
    search_summaries: List[dict] = []
    inspect_summaries: List[dict] = []
    search_evidence: dict[str, dict] = {}
    tool_call_records: List[dict] = []
    started_at = None
    run_started_at = None
    first_delta_at = None
    tool_started_at = {}
    failure_message = ""

    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("type") or "")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if event_type == "run_started":
            started_at = _event_timestamp(event.get("created_at"))
            run_started_at = event.get("created_at")
        elif event_type == "model_call_started":
            model_calls += 1
        elif event_type == "message_delta" and first_delta_at is None:
            first_delta_at = _event_timestamp(event.get("created_at"))
        elif event_type == "tool_call_started":
            call_id = str(payload.get("id") or "")
            if call_id:
                tool_started_at[call_id] = event.get("created_at")
        elif event_type in {"tool_call_completed", "tool_call_failed"}:
            name = str(payload.get("name") or "")
            call_id = str(payload.get("id") or "")
            result_text = payload.get("result")
            if not isinstance(result_text, str):
                result_text = json.dumps(result_text, ensure_ascii=False) if result_text is not None else ""
            tool_record = {
                "id": call_id,
                "name": name,
                "arguments": payload.get("arguments") or {},
                "status": "completed" if event_type == "tool_call_completed" else "failed",
            }
            start = tool_started_at.get(call_id)
            end = event.get("created_at")
            if start is not None:
                tool_record["start_time"] = start
            if end is not None:
                tool_record["end_time"] = end
            context_messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "function": {
                                "name": name,
                                "arguments": _tool_arguments(payload.get("arguments")),
                            },
                        }
                    ],
                }
            )
            context_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": result_text,
                }
            )
            if event_type == "tool_call_completed":
                completed_tool_count += 1
                tool_names.append(name)
                parsed = _json_object(payload.get("result"))
                data = parsed.get("data") if isinstance(parsed.get("data"), dict) else parsed
                if name == "knowledge_search" and isinstance(data, dict):
                    reference = _json_object(payload.get("reference"))
                    reference_data = (
                        reference.get("data")
                        if isinstance(reference.get("data"), dict)
                        else reference
                    )
                    if not data.get("evidence") and isinstance(reference_data, dict):
                        data = {**reference_data, **data}
                    arguments = _json_object(_tool_arguments(payload.get("arguments")))
                    if not data.get("query") and isinstance(arguments, dict) and arguments.get("query"):
                        data = {**data, "query": arguments["query"]}
                    search_summary = _search_summary(data)
                    if isinstance(arguments, dict):
                        for key in ("top_k", "topK", "topk", "k", "limit"):
                            if arguments.get(key) is not None:
                                search_summary["requested_top_k"] = arguments[key]
                                break
                    result_status = str(parsed.get("status") or "").strip().lower()
                    result_code = str(parsed.get("code") or "").strip().lower()
                    failed_results = {"failed", "failure", "error", "timeout", "timed_out", "cancelled", "canceled"}
                    if result_status in failed_results or result_code in failed_results:
                        tool_record["status"] = "failed"
                    else:
                        search_summaries.append(search_summary)
                    search_evidence.update(_search_evidence_details(data))
                    evidence = _search_evidence_locations(data)
                    if evidence:
                        tool_record["evidence"] = evidence
                if name in INSPECT_TOOLS and isinstance(data, dict):
                    inspect_summaries.extend(_inspect_summaries(name, data))
            tool_call_records.append(tool_record)
        elif event_type == "answer_review_completed":
            review = payload.get("result") if isinstance(payload.get("result"), dict) else {}
            review_citations = review.get("citations")
            if isinstance(review_citations, dict) and review_citations and not citations:
                citations = review_citations
        elif event_type == "message_completed":
            answer = str(payload.get("text") or "")
            if isinstance(payload.get("citations"), dict):
                citations = payload["citations"]
            if isinstance(payload.get("token_usage"), dict):
                token_usage = payload["token_usage"]
        elif event_type in {"run_failed", "run_interrupted"}:
            failure_message = str(payload.get("message") or payload.get("status") or event_type)

    if not answer:
        answer = str(run.get("output") or "")
    if not citations and isinstance(run.get("citations"), dict):
        citations = run["citations"]
    citations = _enrich_citations_with_search_evidence(citations, search_evidence)
    if not token_usage and isinstance(run.get("token_usage"), dict):
        token_usage = run["token_usage"]

    run_id = str(platform_run_id or run.get("id") or "")
    ttft = ""
    if started_at is not None and first_delta_at is not None and first_delta_at >= started_at:
        ttft = round(first_delta_at - started_at, 3)
    performance = {
        "ttft": ttft,
        "total_cost": "",
        "token_in": token_usage.get("input_tokens", ""),
        "token_out": token_usage.get("output_tokens", ""),
        "tool_call_count": completed_tool_count,
        "thinking_step": model_calls,
    }
    metadata = {
        "tool_calls": tool_names,
        "tool_call_records": tool_call_records,
        "search_result_summaries": search_summaries,
        "inspect_result_summaries": inspect_summaries,
        "citations": citations,
        "trace_id": run_id,
        "langfuse_trace_id": run_id,
        "trace_name": trace_name,
        "run_status": run.get("status") or "",
        "run_started_at": run_started_at,
    }
    if failure_message:
        metadata[AUTOTEST_ERROR_KEY] = failure_message
    return answer, context_messages, metadata, performance


def _call_answer_with_context_sync(
    *,
    client: httpx.Client,
    api_url: str,
    access_token: str,
    agent_model: str,
    trace_name: str,
    knowledgebase_id: str,
    question: str,
    style: str,
    cid: str,
    did: str,
    rid: str,
    attachment: List[dict],
    timeout_s: float,
    retries: int,
    request_label: str,
    library_ids: Optional[List[str]] = None,
    user_id: str | None = None,
    agent_id: str = DEFAULT_AGENT_ID,
) -> Tuple[str, List[str], dict, dict]:
    """Open one platform session and wait until that run finishes."""
    del knowledgebase_id, style, cid, did, rid, attachment
    headers = {"X-App-Key": access_token}
    selected_library_ids = _selected_library_ids(library_ids)
    payload = {
        "message": question,
        "user_id": user_id or os.getenv("VIKNOW_USER_ID", DEFAULT_USER_ID),
        "library_ids": selected_library_ids,
    }
    if agent_model and agent_model not in {"默认模型"}:
        payload["agent_model"] = agent_model
    base = _platform_api_base(api_url)
    start_url = f"{base}/api/v1/agent/agents/{agent_id}/sessions"
    request_timeout = max(1.0, min(60.0, float(timeout_s)))
    last_exc: Optional[BaseException] = None

    def get_run_response(
        url: str,
        *,
        run_id: str,
        session_id: str,
        phase: str,
    ) -> httpx.Response:
        """Retry transient transport failures against the same run URL."""
        max_attempts = 5
        for get_attempt in range(1, max_attempts + 1):
            try:
                return client.get(url, headers=headers, timeout=request_timeout)
            except httpx.TransportError as exc:
                if get_attempt >= max_attempts:
                    raise
                delay_s = min(0.5 * (2 ** (get_attempt - 1)), 4.0)
                logger.warning(
                    "Run %s GET transport error request=%s run_id=%s session_id=%s attempt=%s/%s "
                    "error_type=%s error=%s; retrying same run in %.1fs",
                    phase,
                    request_label,
                    run_id,
                    session_id,
                    get_attempt,
                    max_attempts,
                    type(exc).__name__,
                    str(exc)[:300],
                    delay_s,
                )
                time.sleep(delay_s)
        raise RuntimeError("unreachable run GET retry state")

    for attempt in range(retries + 1):
        session_created = False
        run_id = ""
        session_id = ""
        try:
            started = client.post(
                start_url,
                headers=headers,
                json=payload,
                timeout=request_timeout,
            )
            started.raise_for_status()
            created = started.json()
            run_id = str(created.get("run_id") or "")
            session_id = str(created.get("session_id") or "")
            session_created = bool(run_id or session_id)
            if not run_id or not session_id:
                raise ValueError(f"platform session response missing run_id: {created}")
            run_url = (
                f"{base}/api/v1/agent/agents/{agent_id}/sessions/"
                f"{session_id}/runs/{run_id}"
            )
            deadline = time.time() + float(timeout_s)
            run: dict = {}
            while True:
                run_response = get_run_response(
                    run_url,
                    run_id=run_id,
                    session_id=session_id,
                    phase="status",
                )
                run_response.raise_for_status()
                run = run_response.json()
                status = str(run.get("status") or "")
                if status in _TERMINAL_RUN_STATUSES:
                    break
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"platform run {run_id} still {status or 'running'} after {timeout_s}s"
                    )
                time.sleep(min(2.0, max(0.0, deadline - time.time())))
            history_response = get_run_response(
                f"{run_url}/history",
                run_id=run_id,
                session_id=session_id,
                phase="history",
            )
            history_response.raise_for_status()
            events = history_response.json()
            if not isinstance(events, list):
                raise ValueError("platform run history is not a list")
            answer, contexts, metadata, performance = _result_from_platform_events(
                events,
                run,
                trace_name=trace_name,
                platform_run_id=run_id,
            )
            metadata = dict(metadata)
            metadata["platform_run_id"] = run_id
            metadata["platform_session_id"] = session_id
            run_status = str(run.get("status") or "")
            if run_status in {"failed", "incomplete", "interrupted"}:
                metadata[AUTOTEST_STATUS_KEY] = "api_error"
                metadata.setdefault(AUTOTEST_ERROR_KEY, f"run status={run_status}")
                logger.error(
                    "Platform run failed request=%s run_id=%s status=%s error=%s",
                    request_label,
                    run_id,
                    run_status,
                    str(metadata.get(AUTOTEST_ERROR_KEY, ""))[:1000],
                )
                return answer, contexts, metadata, performance
            if not answer.strip():
                request_error = (
                    "platform run returned no model answer "
                    f"(run_id={run_id}, tool_call_count={performance.get('tool_call_count')}, "
                    f"agent_model={agent_model!r})"
                )
                metadata[AUTOTEST_STATUS_KEY] = "empty_answer"
                metadata[AUTOTEST_ERROR_KEY] = request_error
                raise EmptyAnswerError(
                    request_error,
                    (answer, contexts, metadata, performance),
                )
            metadata[AUTOTEST_STATUS_KEY] = "success"
            metadata[AUTOTEST_ERROR_KEY] = ""
            return answer, contexts, metadata, performance
        except EmptyAnswerError:
            raise
        except Exception as exc:
            last_exc = exc
            if run_id:
                setattr(exc, "platform_run_id", run_id)
            if session_id:
                setattr(exc, "platform_session_id", session_id)
            if attempt < retries and not session_created:
                logger.warning(
                    "HTTP ask retry request=%s attempt=%s/%s error_type=%s error=%s",
                    request_label,
                    attempt + 1,
                    retries,
                    type(exc).__name__,
                    str(exc)[:500],
                )
                time.sleep(min(1.0 * (attempt + 1), 3.0))
                continue
            raise
    raise RuntimeError(last_exc)  # type: ignore[arg-type]



def execute_queries_indexed_http_sync(
    *,
    api_url: str,
    access_token: str,
    agent_model: str,
    trace_name: str,
    knowledgebase_id: str,
    indexed_queries: List[Tuple[int, str, str, List[dict]]],
    style: str,
    max_workers: int,
    timeout_s: float,
    retries: int,
    request_id_prefix: str,
    library_ids: Optional[List[str]] = None,
    user_id: str | None = None,
    on_result=None,
) -> Dict[int, Tuple[str, List[str], dict, dict]]:
    """Execute queries concurrently using synchronous HTTP calls."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    # certifi lazily initializes its CA path in module globals. Warm it up on
    # this thread before worker threads construct HTTP transports concurrently.
    certifi.where()
    start_time = time.time()
    thread_local = threading.local()
    created_clients: List[httpx.Client] = []
    created_clients_lock = threading.Lock()
    limits = httpx.Limits(
        max_connections=max(8, max_workers * 2),
        max_keepalive_connections=max(8, max_workers),
        keepalive_expiry=30.0,
    )

    def get_client() -> httpx.Client:
        c = getattr(thread_local, "client", None)
        if c is None:
            transport = httpx.HTTPTransport(limits=limits)
            c = httpx.Client(transport=transport)
            thread_local.client = c
            with created_clients_lock:
                created_clients.append(c)
        return c

    in_flight = 0
    peak_in_flight = 0
    latencies_s: List[float] = []
    probe_lock = threading.Lock()

    def handle_query(
        row_idx: int,
        query: str,
        fixed_did: str,
        attach_list: List[dict],
    ) -> Tuple[int, Tuple[str, List[str], dict, dict]]:
        nonlocal in_flight, peak_in_flight
        t0 = time.perf_counter()
        with probe_lock:
            in_flight += 1
            if in_flight > peak_in_flight:
                peak_in_flight = in_flight

        cid = f"{request_id_prefix}_cid_{row_idx}"
        rid = f"{request_id_prefix}_rid_{row_idx}"
        request_label = f"{request_id_prefix}:csv_record={row_idx + 1}"

        # Use CSV did when attachments are present; otherwise auto-generate.
        if attach_list:
            did = fixed_did
        else:
            did = f"{request_id_prefix}_did_{row_idx}"

        logger.info(
            "HTTP ask start request=%s http_timeout_s=%s api_timeout_s=%s kb=%s q=%s",
            request_label,
            timeout_s,
            DEFAULT_API_EXECUTION_TIMEOUT_S,
            knowledgebase_id,
            query[:80].replace("\n", " "),
        )
        try:
            client = get_client()
            answer, ctxs, metadata, performance = _call_answer_with_context_sync(
                client=client,
                api_url=api_url,
                access_token=access_token,
                agent_model=agent_model,
                trace_name=trace_name,
                knowledgebase_id=knowledgebase_id,
                library_ids=library_ids,
                user_id=user_id,
                question=query,
                style=style,
                cid=cid,
                did=did,
                rid=rid,
                attachment=attach_list,
                timeout_s=timeout_s,
                retries=retries,
                request_label=request_label,
            )
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            metadata.setdefault(
                AUTOTEST_STATUS_KEY,
                "success" if answer.strip() else "empty_answer",
            )
            metadata.setdefault(AUTOTEST_ERROR_KEY, "")
            elapsed = round(max(0.0, time.perf_counter() - t0), 3)
            metadata[AUTOTEST_ELAPSED_KEY] = elapsed
            metadata.setdefault("platform_run_id", "")
            metadata.setdefault("platform_session_id", "")
            request_status = metadata.get(AUTOTEST_STATUS_KEY, "success")
            logger.info(
                "HTTP ask completed request=%s status=%s elapsed_s=%.3f trace_id=%s "
                "run_id=%s session_id=%s error=%s",
                request_label,
                request_status,
                elapsed,
                metadata.get("langfuse_trace_id") or metadata.get("trace_id") or "",
                metadata.get("platform_run_id", ""),
                metadata.get("platform_session_id", ""),
                str(metadata.get(AUTOTEST_ERROR_KEY, ""))[:1000],
            )
            return row_idx, (answer, ctxs, metadata, performance)
        except Exception as e:
            error_message = f"{type(e).__name__}: {e}"[:2000]
            elapsed = round(max(0.0, time.perf_counter() - t0), 3)
            partial_result = getattr(e, "result", None)
            if (
                isinstance(partial_result, tuple)
                and len(partial_result) == 4
            ):
                answer, ctxs, metadata, performance = partial_result
                metadata = dict(metadata) if isinstance(metadata, dict) else {}
            else:
                answer, ctxs, metadata, performance = "", [], {}, {}
            run_id = str(
                getattr(e, "platform_run_id", "")
                or metadata.get("platform_run_id")
                or ""
            )
            session_id = str(
                getattr(e, "platform_session_id", "")
                or metadata.get("platform_session_id")
                or ""
            )
            if run_id:
                metadata["platform_run_id"] = run_id
            if session_id:
                metadata["platform_session_id"] = session_id
            if isinstance(e, EmptyAnswerError):
                metadata[AUTOTEST_STATUS_KEY] = "empty_answer"
            else:
                metadata[AUTOTEST_STATUS_KEY] = "request_error"
            metadata[AUTOTEST_ERROR_KEY] = error_message
            metadata[AUTOTEST_ELAPSED_KEY] = elapsed
            trace_id = metadata.get("langfuse_trace_id") or metadata.get("trace_id") or ""
            logger.exception(
                "API request failed request=%s status=%s elapsed_s=%.3f http_timeout_s=%s "
                "api_timeout_s=%s trace_id=%s run_id=%s session_id=%s error_type=%s error=%s q=%s",
                request_label,
                metadata[AUTOTEST_STATUS_KEY],
                elapsed,
                timeout_s,
                DEFAULT_API_EXECUTION_TIMEOUT_S,
                trace_id,
                run_id,
                session_id,
                type(e).__name__,
                error_message,
                query[:80].replace("\n", " "),
            )
            # Return a row-level failure instead of dropping the future. This
            # keeps the source row and any partial answer/trace metadata visible.
            return row_idx, (answer, ctxs, metadata, performance)
        finally:
            dt = max(0.0, time.perf_counter() - t0)
            with probe_lock:
                in_flight -= 1
                latencies_s.append(dt)

    results: Dict[int, Tuple[str, List[str], dict, dict]] = {}
    success_count = 0
    error_count = 0
    status_counts: Dict[str, int] = {}
    total = len(indexed_queries)
    bar = None
    if tqdm is not None:
        bar = tqdm(total=total, desc="API requests", unit="req")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(handle_query, idx, q, fdid, att): (idx, q)
                for idx, q, fdid, att in indexed_queries
            }
            for fut in concurrent.futures.as_completed(futures):
                expected_idx, query = futures[fut]
                try:
                    row_idx, payload = fut.result()
                except Exception as e:
                    error_message = f"{type(e).__name__}: {e}"[:2000]
                    logger.exception(
                        "Unexpected API worker failure csv_record=%s request_prefix=%s q=%s",
                        expected_idx + 1,
                        request_id_prefix,
                        query[:80].replace("\n", " "),
                    )
                    payload = (
                        "",
                        [],
                        {
                            AUTOTEST_STATUS_KEY: "request_error",
                            AUTOTEST_ERROR_KEY: error_message,
                        },
                        {},
                    )
                    row_idx = expected_idx
                finally:
                    if bar is not None:
                        bar.update(1)
                if row_idx != expected_idx:
                    logger.error(
                        "API worker returned mismatched row index: expected=%s actual=%s",
                        expected_idx,
                        row_idx,
                    )
                    row_idx = expected_idx
                metadata = payload[2] if isinstance(payload[2], dict) else {}
                request_status = metadata.get(AUTOTEST_STATUS_KEY) or (
                    "success" if payload[0].strip() else "empty_answer"
                )
                status_counts[request_status] = status_counts.get(request_status, 0) + 1
                if request_status == "success":
                    success_count += 1
                else:
                    error_count += 1
                results[row_idx] = payload
                if on_result is not None:
                    on_result(row_idx, payload)
    finally:
        if bar is not None:
            bar.close()
        with created_clients_lock:
            for c in created_clients:
                try:
                    c.close()
                except Exception:
                    pass
    logger.info(
        "Processed %s/%s query rows in %.2fs (success=%s non_success=%s kb=%s)",
        len(results),
        len(indexed_queries),
        time.time() - start_time,
        success_count,
        error_count,
        knowledgebase_id,
    )
    logger.info(
        "RequestStatusSummary returned=%s/%s success=%s request_error=%s api_error=%s empty_answer=%s other=%s",
        len(results),
        total,
        success_count,
        status_counts.get("request_error", 0),
        status_counts.get("api_error", 0),
        status_counts.get("empty_answer", 0),
        sum(
            count
            for status, count in status_counts.items()
            if status not in {"success", "request_error", "api_error", "empty_answer"}
        ),
    )
    lat_sorted = sorted(latencies_s)
    avg = (sum(lat_sorted) / len(lat_sorted)) if lat_sorted else 0.0
    logger.info(
        "ConcurrencyProbe kb=%s max_workers=%s peak_in_flight=%s ok=%s err=%s avg=%.3fs p50=%.3fs p90=%.3fs p99=%.3fs",
        knowledgebase_id,
        max_workers,
        peak_in_flight,
        success_count,
        error_count,
        avg,
        _percentile(lat_sorted, 50),
        _percentile(lat_sorted, 90),
        _percentile(lat_sorted, 99),
    )
    return results



def run_one_round(
    *,
    combos: List[TestCombo],
    qa_basename_to_path: Dict[str, str],
    round_idx: int,
    api_url: str,
    access_token: str,
    agent_model: str,
    trace_name: str,
    style: str,
    max_workers: int,
    timeout_s: float,
    retries: int,
    library_ids: Optional[List[str]] = None,
    user_id: str | None = None,
    checkpoint_directory: Optional[Path] = None,
    checkpoint_scope: str = "",
    partial_output_path: Optional[Path] = None,
) -> List[pd.DataFrame]:
    """Run one 2.0 generation round and return one dataframe per input CSV."""

    generated_dfs: List[pd.DataFrame] = []

    for combo in combos:
        qa_path = qa_basename_to_path.get(combo.qa_csv_basename)
        if not qa_path:
            raise ValueError(f"找不到问答 CSV: {combo.qa_csv_basename}")

        logger.info("Round %s: qa=%s", round_idx, combo.qa_csv_basename)

        df = normalize_qa_input_columns(pd.read_csv(qa_path, dtype=str, keep_default_na=False))
        df = ensure_result_columns(df)

        def apply_result(row_idx, payload):
            resp, ctx_list, metadata, performance = payload
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            request_status = metadata.pop(
                AUTOTEST_STATUS_KEY,
                "success" if resp.strip() else "empty_answer",
            )
            request_error = metadata.pop(AUTOTEST_ERROR_KEY, "")
            request_elapsed_s = metadata.pop(AUTOTEST_ELAPSED_KEY, "")
            df.at[row_idx, "response"] = resp
            df.at[row_idx, "request_status"] = request_status
            df.at[row_idx, "request_error"] = request_error
            df.at[row_idx, "request_elapsed_s"] = request_elapsed_s
            df.at[row_idx, "platform_run_id"] = metadata.get("platform_run_id", "")
            df.at[row_idx, "platform_session_id"] = metadata.get("platform_session_id", "")
            raw_context_trace = metadata.pop("context_trace_raw", None)
            if raw_context_trace is None and isinstance(ctx_list, list) and any(
                isinstance(item, dict)
                and (item.get("role") in {"assistant", "tool"} or "tool_calls" in item)
                for item in ctx_list
            ):
                raw_context_trace = ctx_list
            actual_retrieved_contexts = [] if raw_context_trace is not None else ctx_list
            agent_evidence_contexts = extract_agent_evidence_contexts(
                raw_context_trace if raw_context_trace is not None else actual_retrieved_contexts,
                metadata.get("citations"),
                metadata,
            )
            df.at[row_idx, "retrieved_contexts"] = json.dumps(
                actual_retrieved_contexts, ensure_ascii=False
            )
            df.at[row_idx, "context"] = json.dumps(
                raw_context_trace if raw_context_trace is not None else [],
                ensure_ascii=False,
            )
            df.at[row_idx, "metadata"] = json.dumps(metadata, ensure_ascii=False)
            df.at[row_idx, "agent_evidence_contexts"] = json.dumps(
                agent_evidence_contexts,
                ensure_ascii=False,
            )
            df.at[row_idx, "agent_evidence_context_count"] = len(agent_evidence_contexts)
            df.at[row_idx, "agent_evidence_context_status"] = (
                "available" if agent_evidence_contexts else "unscored_no_agent_evidence"
            )
            trace_id = metadata.get("langfuse_trace_id") or metadata.get("trace_id")
            if trace_id is not None and str(trace_id).strip():
                df.at[row_idx, "trace_id"] = str(trace_id).strip()
            df.at[row_idx, "citations"] = json.dumps(
                metadata.get("citations", {}), ensure_ascii=False
            )
            if not isinstance(performance, dict):
                performance = {}
            for col in PERFORMANCE_COLUMNS:
                value = performance.get(col, "")
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                df.at[row_idx, col] = value

        def write_partial_output():
            if partial_output_path is None:
                return
            partial_frames = [*generated_dfs, df]
            partial_df = pd.concat(partial_frames, ignore_index=True)
            if "retrieved_contexts" in partial_df.columns:
                partial_df = partial_df.drop(columns=["retrieved_contexts"])
            write_dataframe_atomic(partial_df, partial_output_path)

        indexed = dataframe_indexed_queries(df, query_col="user_input")
        if not indexed:
            logger.warning("No queries found in %s", qa_path)
            generated_dfs.append(df)
            continue

        # Include the QA file token to avoid request ID collisions when multiple
        # input CSVs are executed in the same round.
        import re as _re_mod
        qa_token = _re_mod.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]+", "_", Path(qa_path).stem)
        request_id_prefix = f"batch_r{round_idx}_{qa_token}"
        checkpoint = None
        results_by_idx = {}
        if checkpoint_directory is not None:
            row_fingerprints = {
                idx: fingerprint(
                    {
                        "query": query,
                        "did": fixed_did,
                        "attachments": attachments,
                        "request": {
                            "api_url": api_url,
                            "agent_model": agent_model,
                            "trace_name": trace_name,
                            "library_ids": library_ids or [],
                            "style": style,
                            "access_token_fingerprint": fingerprint(access_token),
                        },
                    }
                )
                for idx, query, fixed_did, attachments in indexed
            }
            checkpoint = SampleCheckpoint(
                checkpoint_path(
                    checkpoint_directory,
                    f"stage1_v2_{checkpoint_scope}_r{round_idx}_{qa_token}",
                ),
                row_fingerprints,
            )
            results_by_idx = {
                idx: tuple(result)
                for idx, result in checkpoint.completed_results().items()
            }
            for row_idx, payload in results_by_idx.items():
                apply_result(row_idx, payload)
            completed_count = len(results_by_idx)
            if completed_count:
                logger.info(
                    "Resume %s: skipping %s successful samples; %s remain",
                    qa_path,
                    completed_count,
                    len(indexed) - completed_count,
                )
        pending_indexed = [item for item in indexed if item[0] not in results_by_idx]
        if checkpoint is not None:
            checkpoint.mark_running([item[0] for item in pending_indexed])

        def save_result(row_idx, payload):
            metadata = payload[2] if isinstance(payload[2], dict) else {}
            status = metadata.get(AUTOTEST_STATUS_KEY, "request_error")
            checkpoint.record(row_idx, status, list(payload))
            results_by_idx[row_idx] = tuple(payload)
            apply_result(row_idx, payload)
            write_partial_output()

        write_partial_output()

        if pending_indexed:
            new_results = execute_queries_indexed_http_sync(
                api_url=api_url,
                access_token=access_token,
                agent_model=agent_model,
                trace_name=trace_name,
                knowledgebase_id="",
                library_ids=library_ids,
                user_id=user_id,
                indexed_queries=pending_indexed,
                style=style,
                max_workers=max_workers,
                timeout_s=timeout_s,
                retries=retries,
                request_id_prefix=request_id_prefix,
                on_result=save_result if checkpoint is not None else None,
            )
            results_by_idx.update(new_results)
        for row_idx, (resp, ctx_list, metadata, performance) in results_by_idx.items():
            apply_result(row_idx, (resp, ctx_list, metadata, performance))

        generated_dfs.append(df)

    return generated_dfs


def main_direct_batch(
    *,
    input_csvs: List[str],
    query_type: str,
    rounds: int,
    api_url: str,
    access_token: str,
    agent_model: str,
    trace_name: str,
    max_workers: int,
    style: str,
    output_dir: Optional[str],
    date_str: Optional[str],
    timeout_s: float,
    retries: int,
    library_ids: Optional[List[str]] = None,
    user_id: str | None = None,
) -> int:
    """Run 2.0 directly from testset.pipeline.yaml values, without a matrix CSV."""
    try:
        if not input_csvs:
            raise ValueError("--input-csv 至少需要一个问答 CSV")
        if rounds < 1:
            raise ValueError("--rounds 必须 >= 1")
        query_type = str(query_type).strip()
        if not query_type:
            raise ValueError("--query-type 不能为空")
        trace_name = str(trace_name).strip()
        if not trace_name:
            raise ValueError("--trace-name 不能为空")
        normalized_library_ids = [str(value).strip() for value in (library_ids or [])]
        if any(not value for value in normalized_library_ids):
            raise ValueError("--library-id 不能为空")

        resolved_inputs = [str(Path(path).resolve()) for path in input_csvs]
        for path in resolved_inputs:
            if not Path(path).is_file():
                raise FileNotFoundError(f"问答 CSV 不存在: {path}")

        qa_map = build_qa_basename_map(resolved_inputs)
        combos = [
            TestCombo(qa_csv_basename=Path(path).name)
            for path in resolved_inputs
        ]
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(resolved_inputs[0]).parent
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        date_token = date_str or datetime.now().strftime("%Y%m%d")

        logger.info(
            "Loaded direct 2.0 config: query_type=%s qa_files=%s rounds=%s out_dir=%s",
            query_type,
            len(resolved_inputs),
            rounds,
            out_dir,
        )
        for round_idx in range(1, rounds + 1):
            out_path = out_dir / f"{query_type}_{date_token}_{round_idx}.csv"
            dfs = run_one_round(
                combos=combos,
                qa_basename_to_path=qa_map,
                round_idx=round_idx,
                api_url=api_url,
                access_token=access_token,
                agent_model=agent_model,
                trace_name=trace_name,
                library_ids=normalized_library_ids,
                user_id=user_id,
                style=style,
                max_workers=max_workers,
                timeout_s=timeout_s,
                retries=retries,
                checkpoint_directory=out_dir,
                checkpoint_scope=query_type,
                partial_output_path=out_path,
            )
            if not dfs:
                logger.warning(
                    "Round %s: query_type '%s' produced no dataframes",
                    round_idx,
                    query_type,
                )
                continue
            out_df = pd.concat(dfs, ignore_index=True)
            if "retrieved_contexts" in out_df.columns:
                out_df = out_df.drop(columns=["retrieved_contexts"])
            write_dataframe_atomic(out_df, out_path)
            logger.info("Wrote result: %s", out_path)
        return 0
    except KeyboardInterrupt:
        logger.warning("Operation cancelled by user.")
        return 1
    except Exception:
        logger.exception("Unexpected error")
        return 1


def parse_args():
    parser = argparse.ArgumentParser(
        description="VideoRAG batch runner via HTTP API (answer_with_context)"
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        action="append",
        required=True,
        help="Question CSV from qa.source_qa_csv; repeat for multiple files",
    )
    parser.add_argument(
        "--query-type",
        type=str,
        required=True,
        help="Query type used in generated filenames",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of answer-generation rounds",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=DEFAULT_API_URL,
        help="viknow-platform Access origin, for example http://36.103.198.236:15175",
    )
    parser.add_argument(
        "--access-token",
        type=str,
        default=os.getenv("VIKNOW_ACCESS_" \
        "TOKEN", ""),
        help="App key sent as X-App-Key (or env VIKNOW_ACCESS_TOKEN)",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default=os.getenv("VIKNOW_USER_ID", DEFAULT_USER_ID),
        help="Platform user id for the session",
    )
    parser.add_argument(
        "--agent-model",
        type=str,
        default="默认模型",
        help="Agent model sent in the request body",
    )
    parser.add_argument(
        "--trace-name",
        type=str,
        required=True,
        help="Langfuse trace name sent as trace_name in the request body",
    )
    parser.add_argument(
        "--library-id",
        dest="library_ids",
        action="append",
        default=None,
        help="Optional library ID; repeat for multiple library IDs",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=16,
        help="Maximum number of concurrent HTTP requests",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=DEFAULT_STYLE,
        help="Answer style: detailed/minimalist",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write aggregated result CSVs (default: input CSV directory)",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Date token for output filename, format YYYYMMDD (default: today)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HTTP_CLIENT_TIMEOUT_S,
        help="HTTP client timeout seconds; should exceed the API execution timeout",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retries for transient HTTP errors (per request)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG/INFO/WARNING/ERROR)",
    )
    parser.add_argument(
        "--require-tqdm",
        action="store_true",
        help="Fail fast if tqdm is not installed (recommended for progress display)",
    )
    return parser.parse_args()


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


if __name__ == "__main__":
    args = parse_args()
    _setup_logging(args.log_level)

    if args.require_tqdm and tqdm is None:
        raise SystemExit("tqdm is not installed. Install with: pip install tqdm")

    if not args.access_token:
        raise SystemExit(
            "Missing access token. Provide --access-token or set VIKNOW_ACCESS_TOKEN."
        )

    exit_code = main_direct_batch(
        input_csvs=args.input_csv,
        query_type=args.query_type,
        rounds=args.rounds,
        api_url=args.api_url,
        access_token=args.access_token,
        agent_model=args.agent_model,
        trace_name=args.trace_name,
        library_ids=args.library_ids,
        user_id=args.user_id,
        max_workers=args.max_workers,
        style=args.style,
        output_dir=args.output_dir,
        date_str=args.date,
        timeout_s=args.timeout,
        retries=args.retries,
    )
    raise SystemExit(exit_code)
