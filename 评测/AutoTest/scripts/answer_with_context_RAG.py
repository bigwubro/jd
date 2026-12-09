#!/usr/bin/env python3
"""Batch QA runner via HTTP API (dialog-service/answer_with_context).
Goals:
- No dependency on `viknow` python package.
- YAML-driven batch config, compatible with existing CSV matrix approach.
- Concurrent HTTP calls to improve throughput.
API contract (expected):
POST {api_url}
Headers:
  access-token: <token>
JSON body:
  {"query": {"cid":..., "did":..., "rid":..., "ask": {"knowledge":..., "question":..., ...}}}
Response parsing (expected):
  response = ResponseBody["body"]["answer"]["content"]
  retrieved_contexts = ResponseBody["body"]["answer"]["retrieved_contexts"]
Notes:
- Do NOT hardcode real tokens in this repository.
- Provide token via `--access-token` or env `VIKNOW_ACCESS_TOKEN`.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import httpx
import pandas as pd
import yaml
try:
    from regression_checkpoint import (
        SampleCheckpoint,
        checkpoint_path,
        fingerprint,
        write_dataframe_atomic,
    )
except ImportError:  # Support imports as scripts.answer_with_context_RAG in local tools.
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
DEFAULT_API_URL = "http://36.103.198.236:24600/api/dialog-service/answer_with_context"
DEFAULT_STYLE = "detailed"  # detailed/minimalist
AUTOTEST_STATUS_KEY = "_autotest_request_status"
AUTOTEST_ERROR_KEY = "_autotest_request_error"
AUTOTEST_ELAPSED_KEY = "_autotest_request_elapsed_s"
logger = logging.getLogger("batch_answer_with_context_http")
RID_RANDOM_HEX_LENGTH = 8
TRACE_ID_LENGTH = 32
CITATION_MARKER_RE = re.compile(
    r"\[(?:"
    r"\d+"
    r"|imageref:\d+"
    r"|textref:\d+"
    r"|videoref:\d+:\d+(?:\.\d+)?-\d+(?:\.\d+)?"
    r")\]",
    flags=re.IGNORECASE,
)


def generate_request_rid(now: datetime | None = None) -> str:
    """Return a fixed 22-character rid: YYYYMMDDHHMMSS + 8 random hex chars."""
    timestamp = (now or datetime.now()).strftime("%Y%m%d%H%M%S")
    random_suffix = secrets.token_hex(RID_RANDOM_HEX_LENGTH // 2)
    return f"{timestamp}{random_suffix}"


def trace_id_from_rid(rid: str) -> str:
    """Left-pad the fixed-length request rid to a fixed 32-character trace id."""
    if len(rid) != 22:
        raise ValueError(f"rid 长度必须为 22，实际为 {len(rid)}: {rid}")
    return rid.zfill(TRACE_ID_LENGTH)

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
    test_method: str
    knowledgebase_id: str
def _detect_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    cols = {str(c).strip(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip()
        if key in cols:
            return cols[key]
    return None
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

def _parse_history_cell(val: object) -> List[object]:
    """Parse a CSV `history` cell into a list.

    Accepts JSON arrays, Python-style list literals, or plain text.
    """
    if pd.isna(val):
        return []
    if isinstance(val, list):
        return val
    raw = str(val).strip()
    if not raw or raw.lower() == "nan":
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        return [parsed]
    except Exception:
        pass
    try:
        parsed = eval(raw, {}, {})  # noqa: S307
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    return [raw]
def load_batch_config(config_yaml_path: str) -> Tuple[Dict[str, List[str]], str, int]:
    """Load YAML batch config.
    Expected keys:
            - 测试问答对文件: dict[str, list[str]]
      - 测试方法与知识库配置文件: str
      - 答案生成轮次: int
    """
    with open(config_yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    qa_files_by_type = raw.get("测试问答对文件")
    matrix_csv = raw.get("测试方法与知识库配置文件")
    rounds = raw.get("答案生成轮次")
    if not isinstance(qa_files_by_type, dict) or not qa_files_by_type:
        raise ValueError("YAML字段 '测试问答对文件' 必须为非空字典: {问题种类: [CSV路径,...]}")
    normalized_qa_files_by_type: Dict[str, List[str]] = {}
    for query_type, paths in qa_files_by_type.items():
        qt = str(query_type).strip()
        if not qt:
            raise ValueError("YAML字段 '测试问答对文件' 的问题种类不能为空")
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"YAML字段 '测试问答对文件' 中 '{qt}' 对应值必须为非空列表")
        normalized_paths = [str(p) for p in paths if str(p).strip()]
        if not normalized_paths:
            raise ValueError(f"YAML字段 '测试问答对文件' 中 '{qt}' 的CSV路径列表为空")
        normalized_qa_files_by_type[qt] = normalized_paths
    if not isinstance(matrix_csv, str) or not matrix_csv.strip():
        raise ValueError("YAML字段 '测试方法与知识库配置文件' 缺失或为空")
    if not isinstance(rounds, int) or rounds < 1:
        raise ValueError("YAML字段 '答案生成轮次' 必须为 >=1 的整数")
    return normalized_qa_files_by_type, str(matrix_csv), int(rounds)
def load_test_matrix(matrix_csv_path: str) -> List[TestCombo]:
    """Load (qa file, method, kb_id) combinations from matrix CSV."""
    df = pd.read_csv(matrix_csv_path, dtype=str, keep_default_na=False)
    qa_col = _detect_column(
        df, ["问题对CSV文件名", "问答对CSV文件名", "测试问答对文件", "qa_csv", "csv"]
    )
    method_col = _detect_column(df, ["测试方法", "method", "test_method"])
    kb_col = _detect_column(df, ["知识库ID", "knowledgebase_id", "kb_id"])
    missing = [
        name
        for name, col in [
            ("问题对CSV文件名", qa_col),
            ("测试方法", method_col),
            ("知识库ID", kb_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(f"测试组合CSV缺少必要列: {missing}. 实际列: {list(df.columns)}")
    combos: List[TestCombo] = []
    for _, row in df.iterrows():
        qa_basename = _normalize_csv_cell(row[qa_col])
        method = _normalize_csv_cell(row[method_col])
        kb_id = _normalize_csv_cell(row[kb_col])
        if not qa_basename or not method or not kb_id:
            continue
        combos.append(
            TestCombo(
                qa_csv_basename=qa_basename,
                test_method=method,
                knowledgebase_id=kb_id,
            )
        )
    if not combos:
        raise ValueError("测试组合CSV解析后为空，请检查内容")
    return combos
def build_qa_basename_map(qa_paths: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for p in qa_paths:
        mapping[Path(p).name] = p
    return mapping
def ensure_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "response" not in df.columns:
        df["response"] = ""
    if "retrieved_contexts" not in df.columns:
        df["retrieved_contexts"] = ""
    if "video_refs" not in df.columns:
        df["video_refs"] = ""
    if "trace_id" not in df.columns:
        df["trace_id"] = ""
    for col in ("request_status", "request_error", "request_elapsed_s"):
        if col not in df.columns:
            df[col] = pd.Series([""] * len(df), index=df.index, dtype="object")
        else:
            df[col] = df[col].astype("object")
    return df

# ========== 改造点1：扩展读取字段，同时读出 user_input / did / attachments ==========
def dataframe_indexed_queries(
    df: pd.DataFrame, query_col: str = "user_input"
) -> List[Tuple[int, str, str, List[dict], List[object]]]:
    # reference is not sent to the answer API, but Stage3 correctness/context
    # metrics require it in the Stage1 output CSV.
    need_cols = [query_col, "reference", "did", "attachments"]
    for col in need_cols:
        if col not in df.columns:
            raise ValueError(f"问答对CSV缺少列 '{col}'. 实际列: {list(df.columns)}")
    indexed: List[Tuple[int, str, str, List[dict], List[object]]] = []
    history_col = "history" if "history" in df.columns else None
    for idx, row in df.iterrows():
        val = row[query_col]
        if pd.isna(val):
            continue
        q = str(val).strip()
        if not q:
            continue

        # 读取CSV中原始did
        fixed_did = _normalize_csv_cell(row["did"]) if not pd.isna(row["did"]) else ""

        # 解析attachments为列表
        attach_str = str(row["attachments"]).strip() if not pd.isna(row["attachments"]) else "[]"
        attach_list: List[dict] = []
        try:
            attach_list = json.loads(attach_str)
        except Exception:
            attach_list = []

        # 解析history（可选）
        history_list: List[object] = []
        if history_col is not None:
            history_list = _parse_history_cell(row[history_col])

        indexed.append((int(idx), q, fixed_did, attach_list, history_list))
    return indexed

def _extract_api_answer(resp_json: dict) -> Tuple[str, List[str], List[dict]]:
    """Extract answer text, retrieved contexts, and Stage3 video references."""
    if not isinstance(resp_json, dict):
        raise ValueError("Response JSON is not an object")
    body = resp_json.get("body")
    if not isinstance(body, dict):
        # Some servers wrap as {"data": {...}} or return the message directly.
        # Fall back to the top-level if it looks like the message.
        if isinstance(resp_json.get("answer"), dict):
            body = resp_json
        else:
            raise KeyError("Missing 'body' in response")
    answer = body.get("answer")
    if not isinstance(answer, dict):
        raise KeyError("Missing 'answer' in response body")
    content = answer.get("content", "")
    retrieved_contexts = answer.get("retrieved_contexts", [])
    if retrieved_contexts is None:
        retrieved_contexts = []
    if not isinstance(retrieved_contexts, list):
        # Be forgiving; coerce scalars to a list.
        retrieved_contexts = [str(retrieved_contexts)]
    # Stage3's citation metrics need the original reference markers.
    content = str(content).strip()
    retrieved_contexts = [str(x) for x in retrieved_contexts if str(x).strip()]
    metadata = answer.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    video_refs = metadata.get("video_refs", [])
    if video_refs is None:
        video_refs = []
    if not isinstance(video_refs, list):
        video_refs = [video_refs]
    video_refs = [item for item in video_refs if isinstance(item, dict)]
    if content and CITATION_MARKER_RE.search(content) is None:
        logger.warning(
            "上游 answer.content 未返回支持的引用标签（response_chars=%s, contexts=%s）；"
            "Stage1 未执行引用标签过滤",
            len(content),
            len(retrieved_contexts),
        )
    return content, retrieved_contexts, video_refs
def _call_answer_with_context_sync(
    *,
    client: httpx.Client,
    api_url: str,
    access_token: str,
    knowledgebase_id: str,
    question: str,
    style: str,
    cid: str,
    did: str,
    rid: str,
    attachment: List[dict],
    history: List[object],
    timeout_s: float,
    retries: int,
    request_label: str = "",
    trace_id: str = "",
) -> Tuple[str, List[str], List[dict]]:
    """Synchronous version of answer_with_context call.
    Requirement: use synchronous concurrent calls, gather answers, then process.
    """
    headers = {"access-token": access_token}
    # Server-side signature is answer_with_context(self, query: Dict[str, Any])
    # but the HTTP gateway may either pass the full body as `query`, or unwrap
    # a top-level `query` field. To be robust, we try both shapes.
    inner_query = {
        "cid": cid,
        "did": did,
        "rid": rid,
        "ask": {
            "knowledge": knowledgebase_id,
            "question": question,
            "attachment": attachment,
            "history": history,
            "style": style,
        },
    }
    payload_wrapped = {"query": inner_query}
    payload_unwrapped = inner_query
    last_exc: Optional[BaseException] = None
    for attempt in range(retries + 1):
        try:
            for payload in (payload_wrapped, payload_unwrapped):
                r = client.post(
                    api_url,
                    headers=headers,
                    json=payload,
                    timeout=timeout_s,
                )
                try:
                    r.raise_for_status()
                except httpx.HTTPStatusError as e:
                    # If the first payload shape is rejected due to schema,
                    # try the alternative shape once before retry/backoff.
                    last_exc = e
                    continue
                data = r.json()
                result = _extract_api_answer(data)
                if not result[0].strip():
                    http_request_id = next(
                        (
                            r.headers.get(header)
                            for header in (
                                "x-request-id",
                                "request-id",
                                "x-trace-id",
                                "trace-id",
                                "x-correlation-id",
                            )
                            if r.headers.get(header)
                        ),
                        "",
                    )
                    logger.error(
                        "HTTP ask empty answer request=%s rid=%s trace_id=%s http_request_id=%s http_status=%s response_status=%s response_error=%s response_keys=%s answer_type=%s response_type=%s",
                        request_label,
                        rid,
                        trace_id,
                        http_request_id,
                        r.status_code,
                        data.get("status") if isinstance(data, dict) else "",
                        str(data.get("error", ""))[:500] if isinstance(data, dict) else "",
                        sorted(data) if isinstance(data, dict) else type(data).__name__,
                        type(data.get("answer")).__name__ if isinstance(data, dict) else "unknown",
                        type(data.get("response")).__name__ if isinstance(data, dict) else "unknown",
                    )
                return result
            raise last_exc  # type: ignore[misc]
        except Exception as e:
            last_exc = e
            if attempt < retries:
                logger.warning(
                    "HTTP ask will retry request=%s trace_id=%s attempt=%s/%s error_type=%s error=%s",
                    request_label,
                    trace_id,
                    attempt + 1,
                    retries,
                    type(e).__name__,
                    str(e)[:500],
                )
                time.sleep(min(1.0 * (attempt + 1), 3.0))
                continue
            raise
    raise RuntimeError(last_exc)  # type: ignore[arg-type]

# ========== 改造点2：入参增加固定did、附件列表，内部智能判断did来源 ==========
def execute_queries_indexed_http_sync(
    *,
    api_url: str,
    access_token: str,
    knowledgebase_id: str,
    indexed_queries: List[Tuple[int, str, str, List[dict], List[object]]],
    style: str,
    max_workers: int,
    timeout_s: float,
    retries: int,
    request_id_prefix: str,
    on_result=None,
) -> Dict[int, Tuple[str, List[str], List[dict], str, str, str, float]]:
    """Execute queries concurrently using synchronous HTTP calls.
    This uses a thread pool to do synchronous concurrent requests (not async).
    Results are gathered (future completion) and then returned keyed by row index.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    start_time = time.time()
    # IMPORTANT: httpx.Client is not guaranteed to be safe for concurrent use from
    # multiple threads in all environments. To avoid accidental serialization or
    # internal locking, we keep one client per worker thread.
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

    def handle_query(row_idx: int, query: str, fixed_did: str, attach_list: List[dict], history: List[object]) -> Tuple[int, Tuple[str, List[str], List[dict], str, str, str, float]]:
        nonlocal in_flight, peak_in_flight
        t0 = time.perf_counter()
        with probe_lock:
            in_flight += 1
            if in_flight > peak_in_flight:
                peak_in_flight = in_flight

        cid = f"{request_id_prefix}_cid_{row_idx}"
        rid = generate_request_rid()
        trace_id = trace_id_from_rid(rid)

        # 核心规则：有附件或有 history 时使用 CSV 中的 did；否则自动生成
        if (attach_list and len(attach_list) > 0) or (history and len(history) > 0):
            did = fixed_did
        else:
            did = f"{request_id_prefix}_did_{row_idx}"

        logger.info(
            "HTTP ask start request=%s csv_record=%s trace_id=%s kb=%s http_timeout_s=%s q=%s",
            f"{request_id_prefix}:csv_record={row_idx + 1}",
            row_idx + 1,
            trace_id,
            knowledgebase_id,
            timeout_s,
            query[:80].replace("\n", " "),
        )
        try:
            client = get_client()
            answer, ctxs, video_refs = _call_answer_with_context_sync(
                client=client,
                api_url=api_url,
                access_token=access_token,
                knowledgebase_id=knowledgebase_id,
                question=query,
                style=style,
                cid=cid,
                did=did,
                rid=rid,
                attachment=attach_list,
                history=history,
                timeout_s=timeout_s,
                retries=retries,
                request_label=f"{request_id_prefix}:csv_record={row_idx + 1}",
                trace_id=trace_id,
            )
            request_status = "success" if answer.strip() else "empty_answer"
            request_error = "" if answer.strip() else "API returned an empty answer"
            elapsed = round(max(0.0, time.perf_counter() - t0), 3)
            logger_fn = logger.error if request_status == "empty_answer" else logger.info
            logger_fn(
                "HTTP ask completed request=%s status=%s elapsed_s=%.3f trace_id=%s error=%s",
                f"{request_id_prefix}:csv_record={row_idx + 1}",
                request_status,
                elapsed,
                trace_id,
                request_error,
            )
            return row_idx, (
                answer,
                ctxs,
                video_refs,
                trace_id,
                request_status,
                request_error,
                elapsed,
            )
        except Exception as e:
            error_message = f"{type(e).__name__}: {e}"[:2000]
            elapsed = round(max(0.0, time.perf_counter() - t0), 3)
            logger.exception(
                "API request failed request=%s status=request_error rid=%s trace_id=%s elapsed_s=%.3f http_timeout_s=%s error_type=%s error=%s q=%s",
                f"{request_id_prefix}:csv_record={row_idx + 1}",
                rid,
                trace_id,
                elapsed,
                timeout_s,
                type(e).__name__,
                error_message,
                query[:80].replace("\n", " "),
            )
            # Keep the attempted row and locally assigned trace ID when the
            # server may have completed work but the client lost the response.
            return row_idx, (
                "",
                [],
                [],
                trace_id,
                "request_error",
                error_message,
                elapsed,
            )
        finally:
            dt = max(0.0, time.perf_counter() - t0)
            with probe_lock:
                in_flight -= 1
                latencies_s.append(dt)

    results: Dict[int, Tuple[str, List[str], List[dict], str, str, str, float]] = {}
    error_count = 0
    total = len(indexed_queries)
    bar = None
    if tqdm is not None:
        bar = tqdm(total=total, desc="API requests", unit="req")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(handle_query, idx, q, fdid, att, hist): (idx, q)
                for idx, q, fdid, att, hist in indexed_queries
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
                    row_idx = expected_idx
                    payload = (
                        "",
                        [],
                        [],
                        "",
                        "request_error",
                        error_message,
                        "",
                    )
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
                if payload[4] != "success":
                    error_count += 1
                results[row_idx] = payload
                if on_result is not None:
                    on_result(row_idx, payload)
    finally:
        if bar is not None:
            bar.close()
        # Close per-thread clients to release sockets promptly.
        with created_clients_lock:
            for c in created_clients:
                try:
                    c.close()
                except Exception:
                    pass
    logger.info(
        "Processed %s/%s queries in %.2fs (kb=%s)",
        len(results),
        len(indexed_queries),
        time.time() - start_time,
        knowledgebase_id,
    )
    lat_sorted = sorted(latencies_s)
    avg = (sum(lat_sorted) / len(lat_sorted)) if lat_sorted else 0.0
    logger.info(
        "ConcurrencyProbe kb=%s max_workers=%s peak_in_flight=%s ok=%s err=%s avg=%.3fs p50=%.3fs p90=%.3fs p99=%.3fs",
        knowledgebase_id,
        max_workers,
        peak_in_flight,
        len(results),
        error_count,
        avg,
        _percentile(lat_sorted, 50),
        _percentile(lat_sorted, 90),
        _percentile(lat_sorted, 99),
    )
    return results

# ========== 原有run_one_round完全保留，仅适配返回值类型 ==========
def run_one_round(
    *,
    combos: List[TestCombo],
    qa_basename_to_path: Dict[str, str],
    round_idx: int,
    api_url: str,
    access_token: str,
    style: str,
    max_workers: int,
    timeout_s: float,
    retries: int,
    checkpoint_directory: Optional[Path] = None,
    checkpoint_scope: str = "",
    partial_output_path: Optional[Path] = None,
) -> Dict[str, List[pd.DataFrame]]:
    """Run one generation round. Returns method -> list[dataframe]."""
    method_to_dfs: Dict[str, List[pd.DataFrame]] = {}
    for combo in combos:
        qa_path = qa_basename_to_path.get(combo.qa_csv_basename)
        if not qa_path:
            raise ValueError(
                f"测试组合CSV中的文件名 '{combo.qa_csv_basename}' 不在YAML的'测试问答对文件'列表中"
            )
        logger.info(
            "Round %s: method=%s qa=%s kb=%s",
            round_idx,
            combo.test_method,
            combo.qa_csv_basename,
            combo.knowledgebase_id,
        )
        df = pd.read_csv(qa_path)
        df = ensure_result_columns(df)

        def apply_result(row_idx, payload):
            (
                resp,
                ctx_list,
                video_refs,
                trace_id,
                request_status,
                request_error,
                request_elapsed_s,
            ) = payload
            df.at[row_idx, "response"] = resp
            df.at[row_idx, "request_status"] = request_status
            df.at[row_idx, "request_error"] = request_error
            df.at[row_idx, "request_elapsed_s"] = request_elapsed_s
            df.at[row_idx, "retrieved_contexts"] = json.dumps(
                ctx_list, ensure_ascii=False
            )
            df.at[row_idx, "video_refs"] = json.dumps(
                video_refs, ensure_ascii=False
            )
            df.at[row_idx, "trace_id"] = trace_id

        def write_partial_output():
            if partial_output_path is None:
                return
            partial_frames = [*method_to_dfs.get(combo.test_method, []), df]
            if partial_frames:
                write_dataframe_atomic(
                    pd.concat(partial_frames, ignore_index=True),
                    partial_output_path,
                )

        indexed = dataframe_indexed_queries(df, query_col="user_input")
        if not indexed:
            logger.warning("No queries found in %s", qa_path)
            method_to_dfs.setdefault(combo.test_method, []).append(df)
            continue
        # Include QA file token to avoid did/rid/cid collisions when multiple QA
        # CSVs share the same method/kb in the same round.
        qa_token = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]+", "_", Path(qa_path).stem)
        request_id_prefix = (
            f"batch_{combo.test_method}_r{round_idx}_{combo.knowledgebase_id}_{qa_token}"
        )
        checkpoint = None
        results_by_idx = {}
        if checkpoint_directory is not None:
            row_fingerprints = {
                idx: fingerprint(
                    {
                        "query": query,
                        "did": fixed_did,
                        "attachments": attachments,
                        "history": history,
                        "request": {
                            "api_url": api_url,
                            "knowledgebase_id": combo.knowledgebase_id,
                            "style": style,
                            "access_token_fingerprint": fingerprint(access_token),
                        },
                    }
                )
                for idx, query, fixed_did, attachments, history in indexed
            }
            checkpoint = SampleCheckpoint(
                checkpoint_path(
                    checkpoint_directory,
                    f"stage1_v1_{checkpoint_scope}_{combo.test_method}_r{round_idx}_{qa_token}_{combo.knowledgebase_id}",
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
            status = payload[4]
            checkpoint.record(row_idx, status, list(payload))
            results_by_idx[row_idx] = tuple(payload)
            apply_result(row_idx, payload)
            write_partial_output()

        write_partial_output()

        if pending_indexed:
            new_results = execute_queries_indexed_http_sync(
                api_url=api_url,
                access_token=access_token,
                knowledgebase_id=combo.knowledgebase_id,
                indexed_queries=pending_indexed,
                style=style,
                max_workers=max_workers,
                timeout_s=timeout_s,
                retries=retries,
                request_id_prefix=request_id_prefix,
                on_result=save_result if checkpoint is not None else None,
            )
            results_by_idx.update(new_results)
        for row_idx, (
            resp,
            ctx_list,
            video_refs,
            trace_id,
            request_status,
            request_error,
            request_elapsed_s,
        ) in results_by_idx.items():
            apply_result(
                row_idx,
                (
                    resp,
                    ctx_list,
                    video_refs,
                    trace_id,
                    request_status,
                    request_error,
                    request_elapsed_s,
                ),
            )
        method_to_dfs.setdefault(combo.test_method, []).append(df)
    return method_to_dfs

# 下面所有函数完全原封不动，无任何删减修改
def main_batch(
    *,
    config_yaml: str,
    api_url: str,
    access_token: str,
    max_workers: int,
    style: str,
    output_dir: Optional[str],
    date_str: Optional[str],
    timeout_s: float,
    retries: int,
) -> int:
    """Batch runner driven by YAML config."""
    try:
        qa_paths_by_type, matrix_csv_path, rounds = load_batch_config(config_yaml)
        combos = load_test_matrix(matrix_csv_path)
        qa_maps_by_type: Dict[str, Dict[str, str]] = {}
        all_qa_basenames: set[str] = set()
        total_qa_files = 0
        for query_type, qa_paths in qa_paths_by_type.items():
            qa_map = build_qa_basename_map(qa_paths)
            qa_maps_by_type[query_type] = qa_map
            all_qa_basenames.update(qa_map.keys())
            total_qa_files += len(qa_paths)
        missing_from_yaml = sorted(
            {c.qa_csv_basename for c in combos if c.qa_csv_basename not in all_qa_basenames}
        )
        if missing_from_yaml:
            raise ValueError(
                f"测试组合CSV中的文件名未在YAML的'测试问答对文件'中声明: {missing_from_yaml}"
            )
        out_dir = Path(output_dir) if output_dir else Path(config_yaml).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        date_token = date_str or datetime.now().strftime("%Y%m%d")
        logger.info(
            "Loaded config: query_types=%s qa_files=%s combos=%s rounds=%s out_dir=%s",
            len(qa_maps_by_type),
            total_qa_files,
            len(combos),
            rounds,
            out_dir,
        )
        # Preserve first-seen method ordering.
        methods_in_order: List[str] = []
        seen_methods = set()
        for c in combos:
            if c.test_method not in seen_methods:
                seen_methods.add(c.test_method)
                methods_in_order.append(c.test_method)
        for r in range(1, rounds + 1):
            logger.info("========== Starting round %s/%s ==========", r, rounds)
            for query_type, qa_map in qa_maps_by_type.items():
                type_combos = [c for c in combos if c.qa_csv_basename in qa_map]
                if not type_combos:
                    logger.warning(
                        "Round %s: query_type '%s' has no matching combos, skip",
                        r,
                        query_type,
                    )
                    continue
                logger.info(
                    "==== Round %s: starting query_type '%s' (qa_files=%s, combos=%s) ====",
                    r,
                    query_type,
                    len(qa_map),
                    len(type_combos),
                )
                for method in methods_in_order:
                    method_combos = [c for c in type_combos if c.test_method == method]
                    if not method_combos:
                        continue
                    logger.info(
                        "----- Round %s: query_type='%s' method='%s' (combos=%s) -----",
                        r,
                        query_type,
                        method,
                        len(method_combos),
                    )
                    out_path = out_dir / f"{query_type}_{date_token}_{method}{r}.csv"
                    method_to_dfs = run_one_round(
                        combos=method_combos,
                        qa_basename_to_path=qa_map,
                        round_idx=r,
                        api_url=api_url,
                        access_token=access_token,
                        style=style,
                        max_workers=max_workers,
                        timeout_s=timeout_s,
                        retries=retries,
                        checkpoint_directory=out_dir,
                        checkpoint_scope=f"{query_type}_{method}",
                        partial_output_path=out_path,
                    )
                    dfs = method_to_dfs.get(method, [])
                    if not dfs:
                        logger.warning(
                            "Round %s: query_type '%s' method '%s' produced no dataframes",
                            r,
                            query_type,
                            method,
                        )
                        continue
                    out_df = pd.concat(dfs, ignore_index=True)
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
        "--config-yaml",
        type=str,
        required=True,
        help="Batch config YAML (contains QA file list, matrix csv, rounds)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=DEFAULT_API_URL,
        help="dialog-service answer_with_context URL",
    )
    parser.add_argument(
        "--access-token",
        type=str,
        default=os.getenv("VIKNOW_ACCESS_TOKEN", ""),
        help="Access token header value (or env VIKNOW_ACCESS_TOKEN)",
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
        help="Directory to write aggregated result CSVs (default: YAML directory)",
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
        default=300.0,
        help="Per-request timeout seconds",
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
    parser.add_argument(
        "--log-dir",
        type=str,
        default="outputs/log",
        help="Directory to write runtime and error logs (default: outputs/log)",
    )
    return parser.parse_args()
def _setup_logging(level: str, log_dir: str | None = None, date_token: str | None = None) -> None:
    configured_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    for handler in root_logger.handlers:
        handler.setLevel(configured_level)
    logger.setLevel(min(configured_level, logging.INFO))

    if log_dir and date_token:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        log_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        runtime_path = log_path / f"runtime_{date_token}_{log_stamp}.log"
        error_path = log_path / f"errors_{date_token}_{log_stamp}.log"
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s - %(message)s"
        )

        runtime_handler = logging.FileHandler(runtime_path, encoding="utf-8", mode="a")
        runtime_handler.setLevel(min(configured_level, logging.INFO))
        runtime_handler.setFormatter(formatter)
        logger.addHandler(runtime_handler)

        error_handler = logging.FileHandler(error_path, encoding="utf-8", mode="a")
        error_handler.setLevel(logging.WARNING)
        error_handler.setFormatter(formatter)
        logger.addHandler(error_handler)

        print(f"[LOG] runtime: {runtime_path}")
        print(f"[LOG] errors : {error_path}")

        # Keep the legacy markdown file with WARNING+ messages for compatibility.
        log_file = log_path / f"run_log_{date_token}.md"
        handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        handler.setLevel(logging.WARNING)
        handler.setFormatter(
            logging.Formatter("- **%(asctime)s [%(levelname)s]** %(message)s")
        )
        logging.getLogger("batch_answer_with_context_http").addHandler(handler)
if __name__ == "__main__":
    args = parse_args()
    date_token = args.date or datetime.now().strftime("%Y%m%d")
    _setup_logging(args.log_level, args.log_dir, date_token)
    if args.require_tqdm and tqdm is None:
        raise SystemExit("tqdm is not installed. Install with: pip install tqdm")
    if not args.access_token:
        raise SystemExit(
            "Missing access token. Provide --access-token or set VIKNOW_ACCESS_TOKEN."
        )
    exit_code = main_batch(
        config_yaml=args.config_yaml,
        api_url=args.api_url,
        access_token=args.access_token,
        max_workers=args.max_workers,
        style=args.style,
        output_dir=args.output_dir,
        date_str=args.date,
        timeout_s=args.timeout,
        retries=args.retries,
    )
    raise SystemExit(exit_code)
