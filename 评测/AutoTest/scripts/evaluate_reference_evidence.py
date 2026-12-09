#!/usr/bin/env python3
"""Score retrieval, Inspect handoff, and citations against gold evidence.

Document and image evidence are matched semantically against knowledge-base chunk text
using the annotated context. Video evidence is matched by title and time range. Source
matching prefers titles; asset IDs are a fallback when title data is missing. Library IDs
are diagnostic only.

Gold examples use document/image context text or video time ranges, together with
an asset ID or title. Library IDs are diagnostic metadata.
"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


METRIC_COLUMNS = [
    "document_search_evidence_precision",
    "document_search_evidence_recall",
    "video_search_evidence_precision",
    "video_search_evidence_recall",
    "search_evidence_precision",
    "search_evidence_recall",
    "document_search_evidence_gold_hit_count",
    "document_search_evidence_gold_count",
    "video_search_evidence_gold_hit_count",
    "video_search_evidence_gold_count",
    "search_evidence_gold_hit_count",
    "search_evidence_gold_count",
    "search_recall_at_k",
    "search_recall_at_k_hit_count",
    "search_recall_at_k_denominator",
    "document_search_recall_at_k",
    "document_search_recall_at_k_hit_count",
    "document_search_recall_at_k_denominator",
    "video_search_recall_at_k",
    "video_search_recall_at_k_hit_count",
    "video_search_recall_at_k_denominator",
    "document_inspect_input_evidence_recall",
    "video_inspect_input_evidence_recall",
    "inspect_input_evidence_recall",
    "document_final_citation_location_score",
    "document_final_citation_precision",
    "document_final_citation_recall",
    "document_final_citation_correct_count",
    "document_final_citation_count",
    "document_final_citation_gold_count",
    "document_final_citation_gold_hit_count",
    "video_final_citation_location_score",
    "video_final_citation_precision",
    "video_final_citation_recall",
    "video_final_citation_correct_count",
    "video_final_citation_count",
    "video_final_citation_gold_count",
    "video_final_citation_gold_hit_count",
    "final_citation_location_score",
    "final_citation_precision",
    "final_citation_recall",
    "final_citation_correct_count",
    "final_citation_count",
    "final_citation_gold_count",
    "final_citation_gold_hit_count",
    "search_evidence_ranking_score",
    "reference_evidence_eval_details",
]

RETRIEVAL_METRIC_COLUMNS = {
    column for column in METRIC_COLUMNS
    if "search_evidence" in column or "search_recall_at_k" in column
    or column.endswith("inspect_input_evidence_recall")
}

METRIC_SUPPORT_COLUMNS = {
    "document_search_evidence_recall": (
        "document_search_evidence_gold_hit_count",
        "document_search_evidence_gold_count",
    ),
    "video_search_evidence_recall": (
        "video_search_evidence_gold_hit_count",
        "video_search_evidence_gold_count",
    ),
    "search_evidence_recall": (
        "search_evidence_gold_hit_count",
        "search_evidence_gold_count",
    ),
    "search_recall_at_k": (
        "search_recall_at_k_hit_count",
        "search_recall_at_k_denominator",
    ),
    "document_search_recall_at_k": (
        "document_search_recall_at_k_hit_count",
        "document_search_recall_at_k_denominator",
    ),
    "video_search_recall_at_k": (
        "video_search_recall_at_k_hit_count",
        "video_search_recall_at_k_denominator",
    ),
    "document_final_citation_location_score": (
        "document_final_citation_correct_count",
        "document_final_citation_count",
    ),
    "document_final_citation_precision": (
        "document_final_citation_correct_count",
        "document_final_citation_count",
    ),
    "document_final_citation_recall": (
        "document_final_citation_gold_hit_count",
        "document_final_citation_gold_count",
    ),
    "video_final_citation_location_score": (
        "video_final_citation_correct_count",
        "video_final_citation_count",
    ),
    "video_final_citation_precision": (
        "video_final_citation_correct_count",
        "video_final_citation_count",
    ),
    "video_final_citation_recall": (
        "video_final_citation_gold_hit_count",
        "video_final_citation_gold_count",
    ),
    "final_citation_precision": (
        "final_citation_correct_count",
        "final_citation_count",
    ),
    "final_citation_recall": (
        "final_citation_gold_hit_count",
        "final_citation_gold_count",
    ),
}

def _jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list, int, float)):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if isinstance(parsed, str) and parsed.strip() != text:
        nested = _jsonish(parsed)
        return nested if nested is not None else parsed
    return parsed


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _page_numbers(value: Any) -> list[int]:
    raw_pages = value if isinstance(value, list) else [value]
    pages = []
    for raw_page in raw_pages:
        try:
            page = int(raw_page)
        except (TypeError, ValueError):
            continue
        if page not in pages:
            pages.append(page)
    return pages


def _parse_time(value: Any) -> float | None:
    number = _finite_number(value)
    if number is not None:
        return number
    text = str(value or "").strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) not in (2, 3):
        return None
    try:
        nums = [float(part) for part in parts]
    except ValueError:
        return None
    if any(not math.isfinite(part) or part < 0 for part in nums):
        return None
    if len(nums) == 2:
        minutes, seconds = nums
        if seconds >= 60:
            return None
        return minutes * 60 + seconds
    hours, minutes, seconds = nums
    if minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


_TIME_RANGE_RE = re.compile(
    r"(?<![\d:])((?:\d{1,2}:)?\d{1,3}:\d{2}(?:\.\d+)?)\s*[-–—~至到]\s*"
    r"((?:\d{1,2}:)?\d{1,3}:\d{2}(?:\.\d+)?)(?![\d:])"
)


def _reference_items(value: Any) -> list[Any]:
    parsed = _jsonish(value)
    if isinstance(parsed, dict):
        for key in ("reference_contexts", "locations", "items", "evidence"):
            nested = parsed.get(key)
            if isinstance(nested, list):
                return nested
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    if parsed is not None:
        return [parsed]
    text = str(value or "").strip()
    # Some source cells contain several JSON arrays separated by whitespace.
    # Accept the sequence only if every non-whitespace character parses, so a
    # malformed trailing value cannot silently turn into partial gold.
    if text.startswith(("[", "{")):
        decoder = json.JSONDecoder()
        parts = []
        cursor = 0
        try:
            while cursor < len(text):
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                if cursor == len(text):
                    break
                item, cursor = decoder.raw_decode(text, cursor)
                if not isinstance(item, (list, dict)):
                    raise ValueError('invalid structured evidence')
                parts.extend(item if isinstance(item, list) else [item])
            if parts:
                return parts
        except (ValueError, json.JSONDecodeError):
            pass
    return [text] if text else []


def _annotation_modality(item: dict[str, Any], row: pd.Series) -> str | None:
    raw = str(item.get("modality") or item.get("type") or item.get("kind") or "").lower()
    if raw in {"document", "doc", "text", "pdf", "document_page", "image", "img", "picture", "photo", "image_page", "image_region"}:
        # Image evidence is represented by its annotated context and matched
        # against the corresponding knowledge-base chunk, like document text.
        return "document"
    if raw in {"video", "video_clip", "clip"}:
        return "video"
    if any(key in item for key in ("time_range", "time_ranges", "start_seconds", "absolute_start_seconds", "start", "end")):
        return "video"
    if any(key in item for key in ("context", "evidence_text", "text", "content")):
        return "document"
    if any(key in item for key in ("bbox", "page", "page_number", "normalized_bbox")):
        return "document"
    row_modality = _normalize_asset_id(
        _first_nonempty(row.get("reference_modality"), row.get("上下文类型"), row.get("context_type"))
    ).lower()
    if any(token in row_modality for token in ("视频", "video")):
        return "video"
    if any(token in row_modality for token in ("文档", "文本", "document", "text", "pdf")):
        return "document"
    return None


def _normalize_asset_id(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value or "").strip()


def _normalize_filename(value: Any) -> str:
    text = _normalize_asset_id(value).replace("\\", "/").rsplit("/", 1)[-1].split("?", 1)[0].split("#", 1)[0].casefold()
    text = re.sub(r"\.(?:mp4|mov|avi|mkv|webm|m4v|pdf|docx?|pptx?|xlsx?|txt|md)$", "", text)
    # Gold titles sometimes include a generic media label while file_data.title does not.
    text = text.replace("视频", "")
    text = re.sub(r"(?<![a-z0-9])video(?![a-z0-9])", "", text)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", text)


def _file_data_title(value: Any) -> str:
    parsed = _jsonish(value)
    if isinstance(parsed, dict):
        return _normalize_asset_id(parsed.get("title"))
    if isinstance(parsed, list):
        titles = [title for title in (_file_data_title(item) for item in parsed) if title]
        return titles[0] if titles and len(set(titles)) == 1 else ""
    return ""


def _first_nonempty(*values: Any) -> Any:
    for value in values:
        if _normalize_asset_id(value):
            return value
    return None


def _annotation_title(item: dict[str, Any] | None, row: pd.Series | None = None) -> str:
    item = item if isinstance(item, dict) else {}
    row = row if row is not None else pd.Series(dtype=object)
    return _normalize_asset_id(_first_nonempty(
        item.get("title"), item.get("file_name"), item.get("document_name"),
        _file_data_title(item.get("file_data")), _file_data_title(row.get("file_data")),
        row.get("title"), row.get("file_name"), row.get("document_name"), row.get("原始文件名"),
    ))


def _source_identity(item: dict[str, Any] | None, row: pd.Series | None = None) -> dict[str, Any]:
    """Read the annotated asset ID and/or title used to identify its source."""
    item = item if isinstance(item, dict) else {}
    row = row if row is not None else pd.Series(dtype=object)
    asset_id = _normalize_asset_id(_first_nonempty(
        item.get("asset_id"), item.get("assetID"), item.get("assetId"),
        row.get("reference_asset_id"), row.get("reference_assetID"),
    ))
    item_title = _annotation_title(item)
    if item_title or asset_id:
        return {"title": item_title, "asset_id": asset_id,
                "identity_type": "title" if item_title else "asset_id"}
    # Only explicit title columns are safe row-level fallbacks. `原始文件名` can
    # describe the QA source material rather than the asset referenced by gold.
    row_title = _normalize_asset_id(_first_nonempty(
        row.get("title"), row.get("file_name"), row.get("document_name"),
        _file_data_title(row.get("file_data")),
    ))
    if row_title:
        return {"title": row_title, "identity_type": "title"}
    return {"title": "", "identity_type": "unrestricted"}


def _parse_reference_locations(row: pd.Series) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    by_modality: dict[str, list[dict[str, Any]]] = {"document": [], "video": []}
    errors: dict[str, list[str]] = {"document": [], "video": []}
    top_library = _normalize_asset_id(row.get("reference_library_id"))
    items = _reference_items(row.get("reference_contexts"))

    for raw_item in items:
        item = _jsonish(raw_item)
        if item is None and isinstance(raw_item, str):
            item = raw_item.strip()
        if isinstance(item, str):
            # Human-readable video annotations such as "room elevator 3:36-4:00".
            ranges = [(_parse_time(a), _parse_time(b)) for a, b in _TIME_RANGE_RE.findall(item)]
            ranges = [(a, b) for a, b in ranges if a is not None and b is not None and b > a]
            if ranges:
                modality = "video"
                identity = _source_identity({}, row)
                if identity.get("identity_type") == "unrestricted":
                    errors[modality].append("reference_title_missing")
                    continue
                for start, end in ranges:
                    by_modality[modality].append({
                        **identity,
                        "library_id": top_library,
                        "start": start,
                        "end": end,
                        "source": item,
                    })
            continue
        if not isinstance(item, dict):
            continue

        modality = _annotation_modality(item, row)
        if modality is None:
            continue
        # Document positions are intentionally not gold evidence. Document matching
        # uses semantic context text in semantic_retrieval instead.
        if modality == "document":
            continue
        identity = _source_identity(item, row)
        if modality == "video" and identity.get("identity_type") == "unrestricted":
            errors[modality].append("reference_title_missing")
            continue
        library_id = _normalize_asset_id(item.get("library_id") or top_library)

        raw_ranges: list[Any] = []
        if isinstance(item.get("time_ranges"), list):
            raw_ranges.extend(item["time_ranges"])
        elif item.get("time_range") is not None:
            raw_ranges.append(item["time_range"])
        elif any(key in item for key in ("start_seconds", "absolute_start_seconds", "start", "end")):
            raw_ranges.append(item)
        for raw_range in raw_ranges:
            parsed_range = _jsonish(raw_range)
            pairs: list[tuple[float | None, float | None]] = []
            if isinstance(parsed_range, dict):
                pairs.append((
                    _parse_time(parsed_range.get("start_seconds", parsed_range.get("absolute_start_seconds", parsed_range.get("start")))),
                    _parse_time(parsed_range.get("end_seconds", parsed_range.get("absolute_end_seconds", parsed_range.get("end")))),
                ))
            elif isinstance(parsed_range, str):
                pairs.extend((_parse_time(a), _parse_time(b)) for a, b in _TIME_RANGE_RE.findall(parsed_range))
            for start, end in pairs:
                if start is None or end is None or end <= start:
                    continue
                by_modality[modality].append({
                    **identity,
                    "library_id": library_id,
                    "start": start,
                    "end": end,
                    "source": item,
                })
    unique_videos: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in by_modality["video"]:
        identity_type = item.get("identity_type")
        identity_value = (
            _normalize_filename(item.get("title"))
            if identity_type == "title"
            else _normalize_asset_id(item.get("asset_id"))
        )
        identity_key = (identity_type, identity_value)
        key = (identity_key, item["start"], item["end"])
        unique_videos[key] = item
    by_modality["video"] = list(unique_videos.values())
    return by_modality, errors


def _parse_reference_document_pages(
    row: pd.Series,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse document golds for page-level retrieval recall, independently of bbox data."""
    pages: list[dict[str, Any]] = []
    errors: list[str] = []
    for raw_item in _reference_items(row.get("reference_contexts")):
        item = _jsonish(raw_item)
        if not isinstance(item, dict) or _annotation_modality(item, row) != "document":
            continue

        identity = _source_identity(item, row)
        if identity.get("identity_type") == "unrestricted":
            errors.append("reference_title_missing")
            continue

        raw_pages = item.get("page", item.get("page_number"))
        raw_pages = raw_pages if isinstance(raw_pages, list) else [raw_pages]
        parsed_pages: list[int] = []
        invalid_page = False
        for raw_page in raw_pages:
            number = _finite_number(raw_page)
            if number is None or not number.is_integer():
                invalid_page = True
                continue
            page = int(number)
            if page not in parsed_pages:
                parsed_pages.append(page)
        if invalid_page or not parsed_pages:
            errors.append("reference_page_missing_or_invalid")
            continue

        for page in parsed_pages:
            pages.append({
                **identity,
                "page": page,
                "source": item,
            })

    # Any unusable document page makes the question's document gold incomplete.
    if errors:
        return [], errors

    unique_pages: dict[tuple[str, str, int], dict[str, Any]] = {}
    for item in pages:
        identity_type = item.get("identity_type")
        identity_value = (
            _normalize_filename(item.get("title"))
            if identity_type == "title"
            else _normalize_asset_id(item.get("asset_id"))
        )
        unique_pages[(identity_type, identity_value, item["page"])] = item
    return list(unique_pages.values()), []


def _score_document_page_recall(
    gold_pages: list[dict[str, Any]], candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score distinct gold pages retrieved from the same document, without bbox overlap."""
    if not gold_pages:
        return {"score": None, "reason": "no_valid_reference_pages"}
    document_candidates = [
        item for item in candidates
        if item.get("modality") == "document" and item.get("page") is not None
    ]
    matched = [
        gold for gold in gold_pages
        if any(
            candidate.get("page") == gold.get("page") and _asset_matches(gold, candidate)
            for candidate in document_candidates
        )
    ]
    candidate_pages = {
        (
            _normalize_filename(item.get("file_data_title") or item.get("title") or item.get("file_name")),
            item.get("page"),
        )
        for item in document_candidates
    }
    return {
        "score": round(len(matched) / len(gold_pages), 6),
        "mode": "page_recall",
        "granularity": "document_page",
        "gold_location_count": len(gold_pages),
        "predicted_location_count": len(candidate_pages),
        "matched_location_count": len(matched),
        "gold_measure": len(gold_pages),
        "predicted_measure": len(candidate_pages),
        "overlap_measure": len(matched),
        "denominator": len(gold_pages),
        "gold_pages": [
            {"title": item.get("title"), "page": item["page"]}
            for item in gold_pages
        ],
        "matched_gold_pages": [
            {"title": item.get("title"), "page": item["page"]}
            for item in matched
        ],
        "definition": "matched distinct gold pages from the same title / distinct valid gold pages; bbox overlap is ignored",
    }


def _extract_candidate_positions(metadata: dict[str, Any]) -> tuple[list[dict[str, Any]], bool, list[str]]:
    summaries = metadata.get("search_result_summaries")
    if not isinstance(summaries, list):
        return [], False, ["search_result_summaries_missing"]
    if not summaries:
        return [], False, ["search_results_missing"]
    positions: list[dict[str, Any]] = []
    errors: list[str] = []
    for summary_index, summary in enumerate(summaries):
        if not isinstance(summary, dict):
            errors.append(f"search_summary_{summary_index}_invalid")
            continue
        candidates = summary.get("candidates")
        if not isinstance(candidates, list):
            errors.append(f"search_summary_{summary_index}_candidates_missing")
            continue
        candidate_count = summary.get("candidate_count")
        count = _finite_number(candidate_count)
        if count is not None and count > len(candidates):
            errors.append(f"search_summary_{summary_index}_truncated:{len(candidates)}/{int(count)}")
        if summary.get("truncated") is True or summary.get("complete") is False:
            errors.append(f"search_summary_{summary_index}_marked_incomplete")
        for candidate_index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                errors.append(f"search_summary_{summary_index}_candidate_{candidate_index}_invalid")
                continue
            position_count_before = len(positions)
            asset_id = _normalize_asset_id(_first_nonempty(
                candidate.get("asset_id"), candidate.get("assetID"), candidate.get("assetId"), candidate.get("document_id")
            ))
            library_id = _normalize_asset_id(candidate.get("library_id") or summary.get("library_id"))
            candidate_ids = {
                str(value).strip()
                for value in (candidate.get("chunk_id"), candidate.get("id"), candidate.get("evidence_id"))
                if value is not None and str(value).strip()
            }
            file_data_title = _normalize_asset_id(_first_nonempty(
                candidate.get("file_data_title"), _file_data_title(candidate.get("file_data"))
            ))
            title = _normalize_asset_id(_first_nonempty(
                file_data_title, candidate.get("title"), candidate.get("file_name"), candidate.get("document_name"),
            ))
            base = {
                "asset_id": asset_id,
                "source_asset_ids": ([asset_id] if asset_id else candidate.get("source_asset_ids") or []),
                "library_id": library_id,
                "title": title,
                "file_data_title": file_data_title,
                "source_titles": candidate.get("source_titles") or ([file_data_title] if file_data_title else []),
                "file_name": candidate.get("file_name") or candidate.get("document_name"),
                "evidence_ids": candidate_ids,
            }
            tr = candidate.get("time_range")
            if isinstance(tr, dict):
                start = _parse_time(tr.get("start_seconds", tr.get("absolute_start_seconds", tr.get("start"))))
                end = _parse_time(tr.get("end_seconds", tr.get("absolute_end_seconds", tr.get("end"))))
                if start is not None and end is not None and end > start:
                    positions.append({**base, "modality": "video", "start": start, "end": end})
            segments = candidate.get("segments")
            if isinstance(segments, list):
                for segment in segments:
                    if not isinstance(segment, dict) or not isinstance(segment.get("time_range"), dict):
                        continue
                    time_range = segment["time_range"]
                    start = _parse_time(time_range.get("start_seconds", time_range.get("absolute_start_seconds", time_range.get("start"))))
                    end = _parse_time(time_range.get("end_seconds", time_range.get("absolute_end_seconds", time_range.get("end"))))
                    if start is not None and end is not None and end > start:
                        positions.append({**base, "modality": "video", "start": start, "end": end})
            explicit_video = str(candidate.get("modality") or candidate.get("type") or "").lower() in {"video", "video_clip"}
            candidate_title = _normalize_asset_id(_first_nonempty(
                candidate.get("file_data_title"), _file_data_title(candidate.get("file_data")),
                candidate.get("title"), candidate.get("file_name"), candidate.get("document_name"),
            )).lower()
            video_title = bool(re.search(r"\.(?:mp4|mov|avi|mkv|webm|m4v)$", candidate_title))
            if len(positions) == position_count_before and (explicit_video or video_title):
                errors.append(f"search_summary_{summary_index}_candidate_{candidate_index}_locator_missing")
    return positions, not errors, errors


def _candidate_gold_resolution(
    candidate: list[dict[str, Any]], gold: dict[str, Any], modality: str,
) -> str | None:
    positions = [position for position in candidate if position.get("modality") == modality]
    match = _score_final_citations(modality, [gold], positions)
    if match.get("gold_hit_count", 0) <= 0:
        return None
    return "region" if modality == "document" else "time_range"


def _candidate_matches_gold(candidate: list[dict[str, Any]], gold: dict[str, Any], modality: str) -> bool:
    return _candidate_gold_resolution(candidate, gold, modality) is not None


def _extract_inspect_ids(metadata: dict[str, Any]) -> tuple[set[tuple[str, str, str]], bool, list[str]]:
    summaries = metadata.get("inspect_result_summaries")
    if not isinstance(summaries, list):
        return set(), False, ["inspect_result_summaries_missing"]
    ids: set[tuple[str, str, str]] = set()
    errors: list[str] = []
    for index, summary in enumerate(summaries):
        if not isinstance(summary, dict):
            errors.append(f"inspect_summary_{index}_invalid")
            continue
        locator = summary.get("locator")
        if not isinstance(locator, dict):
            errors.append(f"inspect_summary_{index}_locator_missing")
            continue
        evidence_id = str(locator.get("evidence_id") or "").strip()
        asset_id = _normalize_asset_id(_first_nonempty(
            locator.get("asset_id"), locator.get("assetID"), locator.get("assetId"), locator.get("document_id")
        ))
        library_id = _normalize_asset_id(locator.get("library_id"))
        if not evidence_id:
            errors.append(f"inspect_summary_{index}_evidence_id_missing")
            continue
        ids.add((library_id, asset_id, evidence_id))
    return ids, not errors, errors


def _extract_final_positions(metadata: dict[str, Any], row: pd.Series) -> tuple[list[dict[str, Any]], bool, bool, list[str]]:
    """Return video citation ranges; document citations are scored by chunk semantics."""
    branches: list[Any] = []
    answer_review = metadata.get("answer_review")
    if isinstance(answer_review, dict) and isinstance(answer_review.get("citations"), dict):
        branches.append(answer_review["citations"])
    if isinstance(metadata.get("citations"), dict):
        branches.append(metadata["citations"])
    if not branches:
        fallback = _jsonish(row.get("citations"))
        if isinstance(fallback, dict):
            branches.append(fallback)
    chosen: dict[str, Any] | None = None
    for branch in branches:
        if any(
            isinstance(c, dict)
            and (
                (isinstance(c.get("source"), dict) and isinstance(c["source"].get("anchors"), list) and c["source"]["anchors"])
                or (isinstance(c.get("anchors"), list) and c["anchors"])
            )
            for c in branch.values()
        ):
            chosen = branch
            break
    if chosen is None and branches:
        chosen = branches[0]
    if not chosen:
        return [], False, True, []

    candidate_identity_by_alias: dict[str, dict[str, Any]] = {}
    for summary in metadata.get("search_result_summaries") or []:
        if not isinstance(summary, dict):
            continue
        for candidate in summary.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            chunk_id = str(candidate.get("chunk_id") or candidate.get("id") or "").strip()
            if not chunk_id:
                continue
            identity = {
                "asset_id": candidate.get("asset_id") or candidate.get("assetID") or candidate.get("document_id") or "",
                "source_asset_ids": candidate.get("source_asset_ids") or [],
                "title": candidate.get("file_data_title") or _file_data_title(candidate.get("file_data")) or candidate.get("title") or "",
                "file_data_title": candidate.get("file_data_title") or _file_data_title(candidate.get("file_data")) or "",
                "source_titles": candidate.get("source_titles") or [],
            }
            if identity["asset_id"]:
                identity["source_asset_ids"] = [identity["asset_id"]]
            for alias in (candidate.get("chunk_id"), candidate.get("id"), candidate.get("evidence_id")):
                if alias:
                    candidate_identity_by_alias[str(alias)] = identity

    positions: list[dict[str, Any]] = []
    errors: list[str] = []
    anchor_count = 0
    invalid_anchor_count = 0
    citation_without_anchor_count = 0
    has_video_citations = False
    for citation in chosen.values():
        if not isinstance(citation, dict):
            continue
        source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
        anchors = source.get("anchors") if isinstance(source.get("anchors"), list) else citation.get("anchors")
        if not isinstance(anchors, list):
            source_type = str(source.get("type") or "").lower()
            tool = str(citation.get("tool") or "").lower()
            if source_type in {"video", "video_clip"} or tool in {"video_inspect", "list_video_segment"}:
                has_video_citations = True
                citation_without_anchor_count += 1
            continue
        if not anchors:
            source_type = str(source.get("type") or "").lower()
            tool = str(citation.get("tool") or "").lower()
            if source_type in {"video", "video_clip"} or tool in {"video_inspect", "list_video_segment"}:
                has_video_citations = True
                citation_without_anchor_count += 1
            continue
        for anchor in anchors:
            if not isinstance(anchor, dict):
                continue
            kind = str(anchor.get("kind") or "").lower()
            if kind != "video_clip":
                continue
            has_video_citations = True
            asset_id = _normalize_asset_id(
                source.get("asset_id") or source.get("assetID") or source.get("document_id")
                or citation.get("asset_id") or citation.get("assetID") or anchor.get("asset_id") or anchor.get("assetID")
            )
            library_id = _normalize_asset_id(source.get("library_id") or citation.get("library_id") or anchor.get("library_id"))
            start = _parse_time(anchor.get("absolute_start_seconds", anchor.get("start_seconds", source.get("timestamp_start"))))
            end = _parse_time(anchor.get("absolute_end_seconds", anchor.get("end_seconds", source.get("timestamp_end"))))
            if start is None or end is None or end <= start:
                invalid_anchor_count += 1
                continue
            raw_chunk_id = (
                anchor.get("chunk_id") or source.get("chunk_id") or citation.get("chunk_id")
                or anchor.get("evidence_id") or source.get("evidence_id") or citation.get("evidence_id")
            )
            candidate_identity = candidate_identity_by_alias.get(str(raw_chunk_id), {}) if raw_chunk_id else {}
            file_data_title = (
                _normalize_asset_id(candidate_identity.get("file_data_title"))
                or _file_data_title(source.get("file_data"))
                or _file_data_title(anchor.get("file_data"))
            )
            title = _annotation_title(source) or _annotation_title(anchor) or file_data_title
            source_asset_ids = candidate_identity.get("source_asset_ids") or ([asset_id] if asset_id else [])
            if asset_id:
                source_asset_ids = [asset_id]
            source_titles = candidate_identity.get("source_titles") or ([file_data_title] if file_data_title else [])
            positions.append({
                "modality": "video", "asset_id": asset_id, "source_asset_ids": source_asset_ids,
                "title": title, "file_data_title": file_data_title,
                "source_titles": source_titles, "library_id": library_id, "start": start, "end": end,
            })
            anchor_count += 1
    if invalid_anchor_count:
        errors.append(f"invalid_final_anchors:{invalid_anchor_count}")
    if citation_without_anchor_count:
        errors.append(f"citations_without_anchors:{citation_without_anchor_count}")
    positional_complete = (not has_video_citations) or (
        anchor_count > 0 and invalid_anchor_count == 0 and citation_without_anchor_count == 0
    )
    return positions, has_video_citations, positional_complete, errors


def _asset_matches(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    """Prefer matching source titles; use exact asset IDs if a title is unavailable."""
    source = gold.get("source") if isinstance(gold.get("source"), dict) else {}
    pred_source = pred.get("source") if isinstance(pred.get("source"), dict) else {}
    gold_title = _normalize_filename(_first_nonempty(
        gold.get("title"), gold.get("file_name"), gold.get("document_name"),
        source.get("title"), source.get("file_name"), source.get("document_name"),
        _file_data_title(source.get("file_data")), source.get("file_data_title"),
    ))
    predicted_titles: list[Any] = []
    raw_source_titles = pred.get("source_titles") or []
    predicted_titles.extend(raw_source_titles if isinstance(raw_source_titles, (list, tuple, set)) else [raw_source_titles])
    predicted_titles.extend((
        pred.get("file_data_title"), pred.get("title"), pred.get("file_name"), pred.get("document_name"),
    ))
    predicted_titles.extend((
        pred_source.get("title"), pred_source.get("file_name"), pred_source.get("document_name"),
        _file_data_title(pred_source.get("file_data")),
    ))
    normalized_predicted_titles = {
        _normalize_filename(value) for value in predicted_titles if _normalize_filename(value)
    }
    if gold_title and normalized_predicted_titles:
        return gold_title in normalized_predicted_titles

    gold_asset = _normalize_asset_id(_first_nonempty(
        gold.get("asset_id"), gold.get("assetID"), gold.get("assetId"),
        source.get("asset_id"), source.get("assetID"), source.get("assetId"),
    ))
    source_assets = pred.get("source_asset_ids") or []
    if not isinstance(source_assets, (list, tuple, set)):
        source_assets = [source_assets]
    pred_assets = {_normalize_asset_id(value) for value in (*source_assets,
        pred.get("asset_id"), pred.get("assetID"), pred.get("assetId"),
        pred_source.get("asset_id"), pred_source.get("assetID"), pred_source.get("assetId"))
        if _normalize_asset_id(value)}
    return bool(gold_asset and gold_asset in pred_assets)


def _rect_union_area(rects: Iterable[tuple[float, float, float, float]]) -> float:
    items = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    if not items:
        return 0.0
    xs = sorted({x for rect in items for x in (rect[0], rect[2])})
    area = 0.0
    for x1, x2 in zip(xs, xs[1:]):
        if x2 <= x1:
            continue
        spans = sorted((y1, y2) for ax1, y1, ax2, y2 in items if ax1 < x2 and ax2 > x1)
        covered = 0.0
        if spans:
            low, high = spans[0]
            for y1, y2 in spans[1:]:
                if y1 <= high:
                    high = max(high, y2)
                else:
                    covered += high - low
                    low, high = y1, y2
            covered += high - low
        area += (x2 - x1) * covered
    return area


def _scaled_rectangles(items: list[dict[str, Any]]) -> list[tuple[float, float, float, float]]:
    has_sizes = all(isinstance(item.get("page_size"), list) and len(item["page_size"]) == 2 for item in items)
    out = []
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        if has_sizes:
            width, height = item["page_size"]
            out.append((x1 / width, y1 / height, x2 / width, y2 / height))
        else:
            out.append((x1, y1, x2, y2))
    return out


def _rect_intersections(left: list[tuple[float, float, float, float]], right: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    out = []
    for ax1, ay1, ax2, ay2 in left:
        for bx1, by1, bx2, by2 in right:
            rect = (max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2))
            if rect[2] > rect[0] and rect[3] > rect[1]:
                out.append(rect)
    return out


def _doc_areas(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Union gold area, union predicted area, and their intersection, by title/page."""
    def title_key(item: dict[str, Any]) -> str:
        return _normalize_filename(_first_nonempty(
            item.get("file_data_title"), item.get("title"), item.get("file_name"), item.get("document_name"),
        ))

    group_keys = {(title_key(x), x.get("page")) for x in gold + pred}
    gold_area = pred_area = intersection_area = 0.0
    for key, page in group_keys:
        gs = [x for x in gold if title_key(x) == key and x.get("page") == page]
        ps = [x for x in pred if title_key(x) == key and x.get("page") == page and any(_asset_matches(g, x) for g in gs)]
        # Predicted regions on unrelated pages/titles are extra citation area for final IoU,
        # but cannot overlap the gold and therefore are counted below in pred_area.
        if not gs:
            ps = [x for x in pred if title_key(x) == key and x.get("page") == page]
        all_items = gs + ps
        rects = _scaled_rectangles(all_items)
        gr = rects[:len(gs)]
        pr = rects[len(gs):]
        gold_area += _rect_union_area(gr)
        pred_area += _rect_union_area(pr)
        intersection_area += _rect_union_area(_rect_intersections(gr, pr))
    return gold_area, pred_area, intersection_area


def _merge_intervals(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted((a, b) for a, b in intervals if b > a)
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def _interval_measure(intervals: Iterable[tuple[float, float]]) -> float:
    return sum(end - start for start, end in _merge_intervals(intervals))


def _interval_intersection_measure(left: Iterable[tuple[float, float]], right: Iterable[tuple[float, float]]) -> float:
    a = _merge_intervals(left)
    b = _merge_intervals(right)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _video_measures(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> tuple[float, float, float]:
    gold_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in gold:
        title_key = _normalize_filename(item.get("title"))
        if not title_key and item.get("asset_id"):
            title_key = "asset:" + item["asset_id"]
        if title_key:
            gold_by_title[title_key].append(item)
    unmatched_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, item in enumerate(pred):
        raw_source_titles = item.get("source_titles") or []
        if isinstance(raw_source_titles, (list, tuple, set)):
            fallback_source_title = next(iter(sorted(str(value) for value in raw_source_titles if value)), None)
        else:
            fallback_source_title = raw_source_titles
        raw_title = _first_nonempty(
            item.get("file_data_title"), item.get("title"), item.get("file_name"),
            item.get("document_name"), fallback_source_title,
        )
        matched_title = next((
            title_key for title_key, title_gold in gold_by_title.items()
            if any(_asset_matches(gold_item, item) for gold_item in title_gold)
        ), None)
        if matched_title is not None:
            pred_by_title[matched_title].append(item)
        else:
            title_key = _normalize_filename(raw_title) or f"__missing_title_{index}"
            unmatched_by_title[title_key].append(item)
    gold_length = pred_length = overlap = 0.0
    for title_key, gs in gold_by_title.items():
        ps = pred_by_title.get(title_key, [])
        gi = [(x["start"], x["end"]) for x in gs]
        pi = [(x["start"], x["end"]) for x in ps]
        gold_length += _interval_measure(gi)
        pred_length += _interval_measure(pi)
        overlap += _interval_intersection_measure(gi, pi)
    # Predictions from titles absent from gold remain false-positive duration
    # in the precision union.
    for items in unmatched_by_title.values():
        pred_length += _interval_measure([(x["start"], x["end"]) for x in items])
    return gold_length, pred_length, overlap


def _score_stage(modality: str, gold: list[dict[str, Any]], pred: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    if not gold:
        return {"score": None, "reason": "no_valid_reference_locations"}
    if modality == "document":
        pred = [
            item for item in pred
            if isinstance(item.get("bbox"), list) and len(item["bbox"]) == 4
        ]
        gold_measure, pred_measure, overlap = _doc_areas(gold, pred)
    else:
        gold_measure, pred_measure, overlap = _video_measures(gold, pred)
    if gold_measure <= 0:
        return {"score": None, "reason": "reference_has_no_measurable_area"}
    if mode == "recall":
        score = overlap / gold_measure
        denom = gold_measure
    else:
        denom = gold_measure + pred_measure - overlap
        score = overlap / denom if denom > 0 else None
    return {
        "score": round(min(1.0, max(0.0, score)), 6) if score is not None else None,
        "gold_location_count": len(gold),
        "predicted_location_count": len(pred),
        "gold_measure": round(gold_measure, 6),
        "predicted_measure": round(pred_measure, 6),
        "overlap_measure": round(overlap, 6),
        "denominator": round(denom, 6),
        "mode": mode,
    }


def _document_boxes_intersect(gold: dict[str, Any], pred: dict[str, Any]) -> bool:
    if gold.get("page") != pred.get("page") or not _asset_matches(gold, pred):
        return False
    gold_bbox = gold.get("bbox")
    pred_bbox = pred.get("bbox")
    if (
        not isinstance(gold_bbox, list) or len(gold_bbox) != 4
        or not isinstance(pred_bbox, list) or len(pred_bbox) != 4
    ):
        return False
    rects = _scaled_rectangles([gold, pred])
    return bool(_rect_intersections(rects[:1], rects[1:]))


def _video_citation_score(gold: dict[str, Any], pred: dict[str, Any]) -> float:
    if not _asset_matches(gold, pred):
        return 0.0
    source = gold.get('source')
    if isinstance(source, dict) and source.get('full_video') is True:
        return 1.0 if min(pred['end'], gold['end']) > max(pred['start'], gold['start']) else 0.0
    start_error = abs(float(pred["start"]) - float(gold["start"]))
    contains_gold = pred["start"] <= gold["start"] and pred["end"] >= gold["end"]
    if contains_gold:
        return 1.0 if start_error <= 5.0 else 0.7
    overlap = max(0.0, min(pred["end"], gold["end"]) - max(pred["start"], gold["start"]))
    overlaps_gold = overlap > 0
    if overlaps_gold and overlap / (gold["end"] - gold["start"]) >= 0.5:
        return 0.7
    if overlaps_gold and start_error <= 5.0:
        return 0.4
    return 0.0


def _score_final_citations(
    modality: str, gold: list[dict[str, Any]], pred: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score final citation anchors using the agreed document/video rules."""
    if not gold:
        return {"score": None, "precision": None, "recall": None,
                "correct_count": None, "citation_count": None, "gold_count": None,
                "reason": "no_valid_reference_locations"}

    if modality == "document":
        citation_scores = [
            1.0 if any(_document_boxes_intersect(g, p) for g in gold) else 0.0
            for p in pred
        ]
        gold_hits = [any(_document_boxes_intersect(g, p) for p in pred) for g in gold]
        rule = "binary_positive_area_intersection_same_asset_and_exact_page"
    else:
        citation_scores = [
            max((_video_citation_score(g, p) for g in gold), default=0.0)
            for p in pred
        ]
        gold_hits = [
            any(_video_citation_score(g, p) >= 0.7 for p in pred)
            for g in gold
        ]
        rule = "containment_start_error_or_50pct_gold_overlap; full_video_positive_overlap; correct_threshold>=0.7"

    correct_count = sum(score >= (0.7 if modality == "video" else 1.0) for score in citation_scores)
    citation_count = len(citation_scores)
    gold_hit_count = sum(gold_hits)
    precision = correct_count / citation_count if citation_count else 0.0
    recall = gold_hit_count / len(gold)
    score = sum(citation_scores) / citation_count if citation_count else 0.0
    return {
        "score": round(score, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "correct_count": correct_count,
        "citation_count": citation_count,
        "gold_count": len(gold),
        "gold_hit_count": gold_hit_count,
        "citation_scores": [round(value, 6) for value in citation_scores],
        "gold_hits": gold_hits,
        "rule": rule,
    }


def _score_search_evidence(
    modality: str, gold: list[dict[str, Any]], candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score retrieved evidence with the same per-position rules as final citations."""
    citation_result = _score_final_citations(modality, gold, candidates)
    if citation_result.get("gold_count") is None:
        return {
            "score": None,
            "precision": None,
            "recall": None,
            "correct_count": None,
            "position_count": None,
            "gold_count": None,
            "gold_hit_count": None,
            "candidate_scores": None,
            "reason": citation_result.get("reason"),
            "rule": citation_result.get("rule"),
        }
    return {
        "score": citation_result["recall"],
        "precision": citation_result["precision"],
        "recall": citation_result["recall"],
        "correct_count": citation_result["correct_count"],
        "position_count": citation_result["citation_count"],
        "gold_count": citation_result["gold_count"],
        "gold_hit_count": citation_result["gold_hit_count"],
        "candidate_scores": citation_result["citation_scores"],
        "gold_hits": citation_result["gold_hits"],
        "rule": citation_result["rule"],
    }


def _inspect_positions(
    candidates: list[dict[str, Any]], inspect_ids: set[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    selected = []
    for candidate in candidates:
        evidence_ids = candidate.get("evidence_ids") or set()
        for _library_id, _asset_id, evidence_id in inspect_ids:
            if evidence_id not in evidence_ids:
                continue
            selected.append(candidate)
            break
    return selected


def _metadata_for_row(row: pd.Series) -> dict[str, Any] | None:
    metadata = _jsonish(row.get("metadata"))
    return metadata if isinstance(metadata, dict) else None


def _backfill_candidate_locators(metadata: dict[str, Any]) -> dict[str, Any]:
    summaries = metadata.get("search_result_summaries")
    records = metadata.get("tool_call_records")
    if not isinstance(summaries, list) or not isinstance(records, list):
        return metadata

    locator_by_id: dict[str, dict[str, Any]] = {}
    locator_fields = ("asset_id", "assetID", "library_id", "title", "file_data", "time_range", "segments")
    for record in records:
        if not isinstance(record, dict) or record.get("name") != "knowledge_search":
            continue
        evidence = record.get("evidence")
        if not isinstance(evidence, list):
            continue
        for item in evidence:
            if not isinstance(item, dict):
                continue
            locator = {key: item[key] for key in locator_fields if item.get(key) is not None}
            for key in ("id", "evidence_id", "chunk_id"):
                value = item.get(key)
                if value is not None and str(value).strip():
                    locator_by_id.setdefault(str(value).strip(), {}).update(locator)

    enriched = dict(metadata)
    enriched_summaries: list[Any] = []
    search_records = [record for record in records if isinstance(record, dict)
                      and record.get("name") == "knowledge_search"
                      and str(record.get("status") or "completed").lower() in {"completed", "success", "succeeded", "ok"}]
    for summary_index, summary in enumerate(summaries):
        if not isinstance(summary, dict) or not isinstance(summary.get("candidates"), list):
            enriched_summaries.append(summary)
            continue
        enriched_summary = dict(summary)
        if len(search_records) == len(summaries):
            arguments = _jsonish(search_records[summary_index].get("arguments"))
            if isinstance(arguments, dict):
                if not enriched_summary.get("query") and arguments.get("query"):
                    enriched_summary["query"] = arguments["query"]
                if enriched_summary.get("requested_top_k") is None:
                    for key in ("top_k", "topK", "topk", "k", "limit"):
                        if arguments.get(key) is not None:
                            enriched_summary["requested_top_k"] = arguments[key]
                            break
        enriched_candidates = []
        for candidate in summary["candidates"]:
            if not isinstance(candidate, dict):
                enriched_candidates.append(candidate)
                continue
            merged = dict(candidate)
            ids = [
                str(candidate[key]).strip()
                for key in ("id", "evidence_id", "chunk_id")
                if candidate.get(key) is not None and str(candidate[key]).strip()
            ]
            locator = next((locator_by_id[value] for value in ids if value in locator_by_id), None)
            if locator:
                for key, value in locator.items():
                    if merged.get(key) in (None, "", []):
                        merged[key] = value
            enriched_candidates.append(merged)
        enriched_summary["candidates"] = enriched_candidates
        enriched_summaries.append(enriched_summary)
    enriched["search_result_summaries"] = enriched_summaries
    return enriched


def _row_succeeded(row: pd.Series) -> bool:
    status = _normalize_asset_id(row.get("request_status")).lower()
    if status and status not in {"success", "succeeded", "ok", "completed", "200"}:
        return False
    error = _normalize_asset_id(row.get("request_error"))
    return not error


def _scored_final_citation_summaries(stage_details: dict[str, Any]) -> list[dict[str, Any]]:
    modalities = stage_details.get("modalities", {})
    summaries = []
    for modality in ("document", "video"):
        summary = modalities.get(modality, {}).get("final_citation", {})
        if summary.get("citation_count") is not None and summary.get("gold_count") is not None:
            summaries.append(summary)
    return summaries


def _combined_final_citation_count(stage_details: dict[str, Any], key: str) -> int | None:
    summaries = _scored_final_citation_summaries(stage_details)
    return sum(int(summary.get(key) or 0) for summary in summaries) if summaries else None


def _combined_final_citation_ratio(stage_details: dict[str, Any], mode: str) -> float | None:
    summaries = _scored_final_citation_summaries(stage_details)
    if not summaries:
        return None
    if mode == "precision":
        numerator = sum(int(summary.get("correct_count") or 0) for summary in summaries)
        denominator = sum(int(summary.get("citation_count") or 0) for summary in summaries)
    else:
        numerator = sum(int(summary.get("gold_hit_count") or 0) for summary in summaries)
        denominator = sum(int(summary.get("gold_count") or 0) for summary in summaries)
    return round(numerator / denominator, 6) if denominator else 0.0


def evaluate_row(row: pd.Series, *, retrieval_only: bool = False) -> dict[str, Any]:
    references, annotation_errors = _parse_reference_locations(row)
    try:
        from scripts import semantic_retrieval
    except ModuleNotFoundError:
        import semantic_retrieval
    document_gold, document_errors = semantic_retrieval._doc_gold(row)
    annotation_errors["document"].extend(document_errors)
    if not document_gold and not document_errors and not references["video"]:
        empty = {column: None for column in METRIC_COLUMNS}
        empty["reference_evidence_eval_details"] = json.dumps(
            {"skip": "gold_evidence_missing"},
            ensure_ascii=False,
        )
        return empty

    metadata = _metadata_for_row(row)
    if metadata is None:
        metadata = {}
    metadata = _backfill_candidate_locators(metadata)
    try:
        metadata, ranking_summaries = semantic_retrieval.prepare_search_metadata(row, metadata)
        search_prepare_error = None
    except Exception as exc:
        search_prepare_error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        metadata = {**metadata, "search_result_summaries": []}
        ranking_summaries = None

    candidates, search_complete, search_errors = _extract_candidate_positions(metadata)
    inspect_ids, inspect_complete, inspect_errors = _extract_inspect_ids(metadata)
    final_positions, has_citations, final_positions_complete, final_errors = _extract_final_positions(metadata, row)
    succeeded = _row_succeeded(row)
    result: dict[str, Any] = {}
    stage_details: dict[str, Any] = {
        "annotation_errors": annotation_errors,
        "search_complete": search_complete,
        "search_errors": search_errors,
        "inspect_complete": inspect_complete,
        "inspect_errors": inspect_errors,
        "final_anchor_errors": final_errors,
        "modalities": {},
    }
    modality_scores: dict[str, dict[str, float | None]] = {}
    for modality in ("document", "video"):
        gold = references[modality]
        ann_errors = annotation_errors[modality]
        details: dict[str, Any] = {"reference_count": len(gold), "annotation_errors": ann_errors}
        modality_scores[modality] = {}
        if modality == "document":
            if ann_errors:
                details["search"] = {
                    "score": None,
                    "precision": None,
                    "recall": None,
                    "reason": "invalid_reference_annotation",
                    "annotation_errors": ann_errors,
                }
            elif not gold:
                details["search"] = {"score": None, "reason": "no_reference_for_modality"}
            elif not succeeded:
                details["search"] = {"score": None, "reason": "request_failed"}
            elif not search_complete:
                details["search"] = {"score": None, "reason": "search_results_incomplete"}
            else:
                search_pred = [x for x in candidates if x.get("modality") == modality]
                details["search"] = _score_search_evidence(modality, gold, search_pred)
        else:
            if ann_errors:
                details["search"] = {
                    "score": None, "precision": None, "recall": None,
                    "reason": "invalid_reference_annotation",
                }
            elif not gold:
                details["search"] = {"score": None, "reason": "no_reference_for_modality"}
            elif not succeeded:
                details["search"] = {"score": None, "reason": "request_failed"}
            elif not search_complete:
                details["search"] = {"score": None, "reason": "search_results_incomplete"}
            else:
                search_pred = [x for x in candidates if x.get("modality") == modality]
                details["search"] = _score_search_evidence(modality, gold, search_pred)
                details["search"]["time_coverage_diagnostic"] = _score_stage(
                    modality, gold, search_pred, mode="recall"
                )

        if ann_errors:
            details["inspect_input"] = {"score": None, "reason": "invalid_reference_annotation"}
            details["final_citation"] = {
                "score": None, "precision": None, "recall": None,
                "correct_count": None, "citation_count": None, "gold_count": None,
                "reason": "invalid_reference_annotation",
            }
        elif not gold:
            details["inspect_input"] = {"score": None, "reason": "no_reference_for_modality"}
            details["final_citation"] = {
                "score": None, "precision": None, "recall": None,
                "correct_count": None, "citation_count": None, "gold_count": None,
                "reason": "no_reference_for_modality",
            }
        else:
            if not succeeded:
                details["inspect_input"] = {"score": None, "reason": "request_failed"}
            elif not search_complete:
                details["inspect_input"] = {"score": None, "reason": "search_results_incomplete"}
            elif not inspect_complete:
                details["inspect_input"] = {"score": None, "reason": "inspect_handoff_incomplete"}
            else:
                inspect_pred_all = _inspect_positions(candidates, inspect_ids)
                inspect_pred = [x for x in inspect_pred_all if x.get("modality") == modality]
                details["inspect_input"] = _score_search_evidence(modality, gold, inspect_pred)

            if not succeeded:
                details["final_citation"] = {
                    "score": None, "precision": None, "recall": None,
                    "correct_count": None, "citation_count": None, "gold_count": None,
                    "reason": "request_failed",
                }
            elif not has_citations:
                details["final_citation"] = _score_final_citations(modality, gold, [])
                details["final_citation"]["reason"] = "no_final_citations"
            elif not final_positions_complete:
                details["final_citation"] = {
                    "score": None, "precision": None, "recall": None,
                    "correct_count": None, "citation_count": None, "gold_count": None,
                    "reason": "final_citation_position_anchors_missing_or_invalid",
                }
            else:
                final_pred = [x for x in final_positions if x.get("modality") == modality]
                details["final_citation"] = _score_final_citations(modality, gold, final_pred)

        for stage in ("search", "inspect_input", "final_citation"):
            modality_scores[modality][stage] = details[stage].get("score")
        stage_details["modalities"][modality] = details

    def average(stage: str, modality: str | None = None) -> float | None:
        names = [modality] if modality else ["document", "video"]
        scores = [modality_scores[name][stage] for name in names if modality_scores[name][stage] is not None]
        return round(sum(scores) / len(scores), 6) if scores else None

    def combined_stage_ratio(stage: str, ratio: str) -> float | None:
        summaries = []
        for modality in ("document", "video"):
            modality_details = stage_details["modalities"][modality]
            if modality_details.get("annotation_errors"):
                return None
            if not modality_details.get("reference_count"):
                continue
            summary = modality_details.get(stage, {})
            if summary.get("gold_count") is None:
                return None
            summaries.append(summary)
        if not summaries:
            return None
        if ratio == "precision":
            numerator = sum(int(item.get("correct_count") or 0) for item in summaries)
            denominator = sum(int(item.get("position_count") or 0) for item in summaries)
        else:
            numerator = sum(int(item.get("gold_hit_count") or 0) for item in summaries)
            denominator = sum(int(item.get("gold_count") or 0) for item in summaries)
        return round(numerator / denominator, 6) if denominator else 0.0

    def combined_stage_count(stage: str, field: str) -> int | None:
        summaries = []
        for modality in ("document", "video"):
            modality_details = stage_details["modalities"][modality]
            if modality_details.get("annotation_errors"):
                return None
            if not modality_details.get("reference_count"):
                continue
            summary = modality_details.get(stage, {})
            if summary.get("gold_count") is None:
                return None
            summaries.append(summary)
        if not summaries:
            return None
        return sum(int(item.get(field) or 0) for item in summaries)

    result.update({
        "document_search_evidence_precision": stage_details["modalities"]["document"]["search"].get("precision"),
        "document_search_evidence_recall": stage_details["modalities"]["document"]["search"].get("recall"),
        "document_search_evidence_gold_hit_count": stage_details["modalities"]["document"]["search"].get("gold_hit_count"),
        "document_search_evidence_gold_count": stage_details["modalities"]["document"]["search"].get("gold_count"),
        "video_search_evidence_precision": stage_details["modalities"]["video"]["search"].get("precision"),
        "video_search_evidence_recall": stage_details["modalities"]["video"]["search"].get("recall"),
        "video_search_evidence_gold_hit_count": stage_details["modalities"]["video"]["search"].get("gold_hit_count"),
        "video_search_evidence_gold_count": stage_details["modalities"]["video"]["search"].get("gold_count"),
        "search_evidence_precision": combined_stage_ratio("search", "precision"),
        "search_evidence_recall": combined_stage_ratio("search", "recall"),
        "search_evidence_gold_hit_count": combined_stage_count("search", "gold_hit_count"),
        "search_evidence_gold_count": combined_stage_count("search", "gold_count"),
        "document_inspect_input_evidence_recall": average("inspect_input", "document"),
        "video_inspect_input_evidence_recall": average("inspect_input", "video"),
        "inspect_input_evidence_recall": average("inspect_input"),
        "document_final_citation_location_score": average("final_citation", "document"),
        "document_final_citation_precision": stage_details["modalities"]["document"]["final_citation"].get("precision"),
        "document_final_citation_recall": stage_details["modalities"]["document"]["final_citation"].get("recall"),
        "document_final_citation_correct_count": stage_details["modalities"]["document"]["final_citation"].get("correct_count"),
        "document_final_citation_count": stage_details["modalities"]["document"]["final_citation"].get("citation_count"),
        "document_final_citation_gold_count": stage_details["modalities"]["document"]["final_citation"].get("gold_count"),
        "document_final_citation_gold_hit_count": stage_details["modalities"]["document"]["final_citation"].get("gold_hit_count"),
        "video_final_citation_location_score": average("final_citation", "video"),
        "video_final_citation_precision": stage_details["modalities"]["video"]["final_citation"].get("precision"),
        "video_final_citation_recall": stage_details["modalities"]["video"]["final_citation"].get("recall"),
        "video_final_citation_correct_count": stage_details["modalities"]["video"]["final_citation"].get("correct_count"),
        "video_final_citation_count": stage_details["modalities"]["video"]["final_citation"].get("citation_count"),
        "video_final_citation_gold_count": stage_details["modalities"]["video"]["final_citation"].get("gold_count"),
        "video_final_citation_gold_hit_count": stage_details["modalities"]["video"]["final_citation"].get("gold_hit_count"),
        "final_citation_location_score": average("final_citation"),
        "final_citation_precision": _combined_final_citation_ratio(stage_details, "precision"),
        "final_citation_recall": _combined_final_citation_ratio(stage_details, "recall"),
        "final_citation_correct_count": _combined_final_citation_count(stage_details, "correct_count"),
        "final_citation_count": _combined_final_citation_count(stage_details, "citation_count"),
        "final_citation_gold_count": _combined_final_citation_count(stage_details, "gold_count"),
        "final_citation_gold_hit_count": _combined_final_citation_count(stage_details, "gold_hit_count"),
        "search_evidence_ranking_score": None,
        "reference_evidence_eval_details": json.dumps(stage_details, ensure_ascii=False, separators=(",", ":")),
    })
    # Semantic document/image matching replaces the old page/bbox score for these
    # metrics. A failed lookup/judge must never fall back to the old score.
    try:
        if not succeeded:
            raise ValueError("request_failed")
        if search_prepare_error:
            raise ValueError(search_prepare_error)
        if document_errors:
            raise ValueError(document_errors[0])
        semantic = semantic_retrieval.evaluate(row, metadata, ranking_summaries, retrieval_only=retrieval_only)
        if ranking_summaries is None:
            semantic["recall_at_k"] = None
            semantic["recall_at_k_hit_count"] = None
            semantic["recall_at_k_pool_count"] = None
            semantic["ranking_score"] = None
            semantic["ranking_first_hit_rank"] = None
            semantic["ranking_score_pool_count"] = None
            semantic["ranking_score_gold_hit_count"] = None
            semantic["ranking_score_gold_count"] = None
            semantic["ranking_details"] = None
            for modality in ("document", "video"):
                semantic[f"{modality}_recall_at_k"] = None
                semantic[f"{modality}_recall_at_k_hit_count"] = None
    except Exception as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        semantic = {"status": "data_missing", "reason": reason}
    stage_details["semantic_retrieval"] = semantic
    stage_details["search_recall_at_k"] = {
        "status": "data_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("status"),
        "reason": "context_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("reason"),
        "hit_gold_count": semantic.get("recall_at_k_hit_count"),
        "denominator": semantic.get("recall_at_k_denominator"),
        "candidate_pool_count": semantic.get("recall_at_k_pool_count"),
        "score": semantic.get("recall_at_k"),
    }
    stage_details["search_evidence_ranking"] = {
        "status": "data_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("status"),
        "reason": "context_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("reason"),
        "metric": "MRR@10",
        "first_hit_rank": semantic.get("ranking_first_hit_rank"),
        "candidate_pool_count": semantic.get("ranking_score_pool_count"),
        "gold_hit_count": semantic.get("ranking_score_gold_hit_count"),
        "gold_count": semantic.get("ranking_score_gold_count"),
        "score": semantic.get("ranking_score"),
        "gold_first_hits": semantic.get("ranking_details"),
    }
    for modality in ("document", "video"):
        stage_details[f"{modality}_search_recall_at_k"] = {
            "status": "data_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("status"),
            "reason": "context_missing" if ranking_summaries is None and semantic.get("status") == "scored" else semantic.get("reason"),
            "hit_gold_count": semantic.get(f"{modality}_recall_at_k_hit_count"),
            "denominator": semantic.get(f"{modality}_recall_at_k_denominator"),
            "candidate_pool_count": semantic.get("recall_at_k_pool_count"),
            "score": semantic.get(f"{modality}_recall_at_k"),
        }
    result["search_evidence_recall"] = semantic.get("recall")
    result["search_evidence_ranking_score"] = semantic.get("ranking_score")
    if semantic.get("status") == "scored":
        semantic_gold_count = semantic.get("gold_count")
        semantic_hits = semantic.get("hit_indices") or []
        document_gold_count = semantic.get("document_gold_count")
        document_gold_hits = semantic.get("document_gold_hits")
        video_gold_count = semantic.get("video_gold_count")
        video_gold_hits = semantic.get("video_gold_hits")
        result["search_evidence_gold_hit_count"] = len(semantic_hits)
        result["search_evidence_gold_count"] = semantic_gold_count
        result["document_search_evidence_recall"] = (
            document_gold_hits / document_gold_count if document_gold_count else None
        )
        result["document_search_evidence_gold_hit_count"] = document_gold_hits
        result["document_search_evidence_gold_count"] = document_gold_count
        result["video_search_evidence_recall"] = (
            video_gold_hits / video_gold_count if video_gold_count else None
        )
        result["video_search_evidence_gold_hit_count"] = video_gold_hits
        result["video_search_evidence_gold_count"] = video_gold_count
    else:
        for column in (
            "search_evidence_gold_hit_count",
            "search_evidence_gold_count",
            "document_search_evidence_recall",
            "document_search_evidence_gold_hit_count",
            "document_search_evidence_gold_count",
            "video_search_evidence_recall",
            "video_search_evidence_gold_hit_count",
            "video_search_evidence_gold_count",
        ):
            result[column] = None
    result["search_recall_at_k"] = semantic.get("recall_at_k")
    result["search_recall_at_k_hit_count"] = semantic.get("recall_at_k_hit_count")
    result["search_recall_at_k_denominator"] = semantic.get("recall_at_k_denominator")
    for modality in ("document", "video"):
        result[f"{modality}_search_recall_at_k"] = semantic.get(f"{modality}_recall_at_k")
        result[f"{modality}_search_recall_at_k_hit_count"] = semantic.get(f"{modality}_recall_at_k_hit_count")
        result[f"{modality}_search_recall_at_k_denominator"] = semantic.get(f"{modality}_recall_at_k_denominator")
    docs, document_errors = semantic_retrieval._doc_gold(row)
    has_document_gold = bool(docs or document_errors)
    if has_document_gold:
        document_details = stage_details["modalities"]["document"]
        document_details["search"] = {"rule": "database_chunk_semantic_support", "status": semantic.get("status"),
                                      "reason": semantic.get("reason"), "gold_count": semantic.get("document_gold_count"),
                                      "gold_hit_count": semantic.get("document_gold_hits")}
        document_details["inspect_input"] = {"rule": "inspected_chunk_semantic_support", "status": semantic.get("status"),
                                             "gold_count": semantic.get("document_gold_count"),
                                             "gold_hit_count": semantic.get("document_inspect_gold_hits")}
        document_details["final_citation"] = {"rule": "cited_database_chunk_semantic_support", "status": semantic.get("status"),
                                              "reason": semantic.get("reason"), "gold_count": semantic.get("document_gold_count"),
                                              "gold_hit_count": semantic.get("document_citation_gold_hits")}
        doc_count = semantic.get("document_gold_count")
        doc_hits = semantic.get("document_gold_hits")
        candidate_count = semantic.get("document_candidate_count")
        candidate_correct = semantic.get("document_candidate_correct")
        result["document_search_evidence_recall"] = doc_hits / doc_count if doc_count else None
        result["document_search_evidence_gold_hit_count"] = doc_hits if semantic.get("status") == "scored" else None
        result["document_search_evidence_gold_count"] = doc_count if semantic.get("status") == "scored" else None
        result["document_search_evidence_precision"] = (candidate_correct / candidate_count if candidate_count else 0.0) if candidate_count is not None else None
        inspect_hits = semantic.get("document_inspect_gold_hits")
        doc_inspect = inspect_hits / doc_count if inspect_hits is not None and doc_count else None
        result["document_inspect_input_evidence_recall"] = doc_inspect
        video_inspect = result["video_inspect_input_evidence_recall"]
        if doc_inspect is not None and (not stage_details["modalities"]["video"].get("reference_count") or video_inspect is not None):
            result["inspect_input_evidence_recall"] = (doc_inspect + video_inspect) / 2 if video_inspect is not None else doc_inspect
        else:
            result["inspect_input_evidence_recall"] = None
        citation_count = semantic.get("document_citation_count")
        citation_correct = semantic.get("document_citation_correct")
        citation_hits = semantic.get("document_citation_gold_hits")
        citation_complete = citation_count is not None and not semantic.get("document_citation_missing")
        result["document_final_citation_count"] = citation_count if citation_complete else None
        result["document_final_citation_correct_count"] = citation_correct if citation_complete else None
        result["document_final_citation_gold_count"] = doc_count if citation_complete else None
        result["document_final_citation_gold_hit_count"] = citation_hits if citation_complete else None
        result["document_final_citation_precision"] = (citation_correct / citation_count if citation_count else 0.0) if citation_complete else None
        result["document_final_citation_location_score"] = result["document_final_citation_precision"]
        result["document_final_citation_recall"] = citation_hits / doc_count if citation_complete and doc_count else None
        video = stage_details["modalities"]["video"]
        search_video = video.get("search", {})
        video_gold_count = semantic.get("video_gold_count")
        video_gold_hits = semantic.get("video_gold_hits")
        if semantic.get("status") == "scored" and (not video.get("reference_count") or search_video.get("position_count") is not None):
            count = candidate_count + int(search_video.get("position_count") or 0)
            correct = candidate_correct + int(search_video.get("correct_count") or 0)
            result["search_evidence_precision"] = correct / count if count else 0.0
        else:
            result["search_evidence_precision"] = None
        if semantic.get("status") == "scored" and (not video.get("reference_count") or video_gold_count is not None):
            total_gold = int(doc_count or 0) + int(video_gold_count or 0)
            total_hits = int(doc_hits or 0) + int(video_gold_hits or 0)
            result["search_evidence_gold_count"] = total_gold or None
            result["search_evidence_gold_hit_count"] = total_hits if total_gold else None
        else:
            result["search_evidence_gold_count"] = None
            result["search_evidence_gold_hit_count"] = None
        final_video = video.get("final_citation", {})
        if citation_complete and (not video.get("reference_count") or final_video.get("gold_count") is not None):
            count = citation_count + int(final_video.get("citation_count") or 0)
            correct = citation_correct + int(final_video.get("correct_count") or 0)
            gold_count = doc_count + int(final_video.get("gold_count") or 0)
            gold_hits = citation_hits + int(final_video.get("gold_hit_count") or 0)
            result.update({"final_citation_count": count, "final_citation_correct_count": correct,
                           "final_citation_gold_count": gold_count,
                           "final_citation_gold_hit_count": gold_hits,
                           "final_citation_precision": correct / count if count else 0.0,
                           "final_citation_recall": gold_hits / gold_count if gold_count else None})
            result["video_final_citation_gold_count"] = final_video.get("gold_count")
            result["video_final_citation_gold_hit_count"] = final_video.get("gold_hit_count")
            scores = [result["document_final_citation_location_score"]]
            if video.get("reference_count"):
                scores.append(final_video.get("score"))
            result["final_citation_location_score"] = sum(scores) / len(scores) if all(s is not None for s in scores) else None
        else:
            for key in ("final_citation_count", "final_citation_correct_count", "final_citation_gold_count", "final_citation_gold_hit_count", "final_citation_precision", "final_citation_recall", "final_citation_location_score"):
                result[key] = None
    result["reference_evidence_eval_details"] = json.dumps(stage_details, ensure_ascii=False, separators=(",", ":"))
    return result


def load_batch_config(
    csv_path: Path,
    input_col: str,
    output_col: str,
    metrics_col: str = "评测指标",
) -> list[tuple[Path, Path, str | None]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if input_col not in (reader.fieldnames or []) or output_col not in (reader.fieldnames or []):
            raise ValueError(f"配置 CSV 缺少列: {input_col}/{output_col}; 实际列: {reader.fieldnames}")
        return [
            (
                Path((row.get(input_col) or "").strip()),
                Path((row.get(output_col) or "").strip()),
                (row.get(metrics_col) or "").strip() if metrics_col in (reader.fieldnames or []) else None,
            )
            for row in reader
            if (row.get(input_col) or "").strip() and (row.get(output_col) or "").strip()
        ]


def _parse_metric_columns(value: str | None) -> set[str] | None:
    if not value or value.strip().casefold() == "all":
        return None
    text = value.strip()
    try:
        parsed = json.loads(text) if text.startswith("[") else None
    except json.JSONDecodeError:
        parsed = None
    values = parsed if isinstance(parsed, list) else re.split(r"[,;，；\n]+", text)
    columns = {str(item).strip() for item in values if str(item).strip()}
    unknown = columns - set(METRIC_COLUMNS)
    if unknown:
        raise ValueError(f"未知 reference-evidence 指标列: {', '.join(sorted(unknown))}")
    return columns


def _merge_retrieval_details(old_value: Any, new_value: Any) -> str:
    old = _jsonish(old_value)
    new = _jsonish(new_value)
    old = old if isinstance(old, dict) else {}
    if not isinstance(new, dict):
        return json.dumps(old, ensure_ascii=False, separators=(",", ":"))
    for key in (
        "search_complete", "search_errors", "inspect_complete", "inspect_errors",
        "search_recall_at_k", "search_evidence_ranking",
        "document_search_recall_at_k", "video_search_recall_at_k",
    ):
        if key in new:
            old[key] = new[key]
    old_modalities = old.setdefault("modalities", {})
    if not isinstance(old_modalities, dict):
        old_modalities = old["modalities"] = {}
    for modality, detail in new.get("modalities", {}).items():
        if not isinstance(detail, dict):
            continue
        previous = old_modalities.setdefault(modality, {})
        if not isinstance(previous, dict):
            previous = old_modalities[modality] = {}
        for key in ("search", "inspect_input"):
            if key in detail:
                previous[key] = detail[key]
    semantic = new.get("semantic_retrieval")
    if isinstance(semantic, dict):
        previous = old.get("semantic_retrieval")
        previous = previous if isinstance(previous, dict) else {}
        citation_values = {key:value for key, value in previous.items() if key.startswith('document_citation_')}
        old["semantic_retrieval"] = {key:value for key, value in semantic.items() if not key.startswith('document_citation_')}
        old["semantic_retrieval"].update(citation_values)
    return json.dumps(old, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    parser = argparse.ArgumentParser(description="依据人工 reference_contexts 评测检索、Inspect 交接与最终引用位置")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--config-csv", help="CSV，包含 输入地址/输出地址 两列")
    sources.add_argument("--retrieval-rescore-dir", help="仅重算该评测目录中的检索和 Inspect 输入指标")
    parser.add_argument("--input-col", default="输入地址")
    parser.add_argument("--output-col", default="输出地址")
    parser.add_argument("--metrics-col", default="评测指标", help="配置 CSV 中指定输出指标列的字段名")
    parser.add_argument("--preserve-output", action="store_true", help="从输入文件评分，仅更新已有输出文件中的指定指标")
    args = parser.parse_args()
    if args.retrieval_rescore_dir:
        from dotenv import load_dotenv
        import yaml
        root = Path(args.retrieval_rescore_dir).resolve()
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
        config = yaml.safe_load((root / "resolved_pipeline.yaml").read_text(encoding="utf-8")) or {}
        database = config.get("stage3_evaluate", {}).get("reference_evidence_db", {})
        for key in ("host", "port", "database", "schema", "table", "id_column", "content_column"):
            if database.get(key) is not None:
                os.environ["RETRIEVAL_POSTGRES_" + key.upper()] = str(database[key])
        inputs = sorted((root / "evaluation_data" / "input").glob("*.stage3_input.csv"))
        jobs = [(src, root / "evaluation_data" / "scores" / (src.name.removesuffix(".stage3_input.csv") + ".csv"),
                 ";".join(sorted(RETRIEVAL_METRIC_COLUMNS))) for src in inputs]
        if not jobs:
            raise ValueError("no stage3 input CSV files found")
        args.preserve_output = True
    else:
        jobs = load_batch_config(Path(args.config_csv), args.input_col, args.output_col, args.metrics_col)
    failures = 0
    for job_index, (src, dst, metric_value) in enumerate(jobs, start=1):
        try:
            selected_columns = _parse_metric_columns(metric_value)
        except ValueError as exc:
            print(f"[ERROR] {src}: {exc}")
            failures += 1
            continue
        if not src.exists():
            print(f"[ERROR] 输入不存在: {src}")
            failures += 1
            continue
        frame = pd.read_csv(src, encoding="utf-8-sig", dtype=object)
        allowed_columns = set(METRIC_COLUMNS) if selected_columns is None else selected_columns
        if args.preserve_output:
            if selected_columns is None or not dst.exists():
                raise ValueError("--preserve-output requires selected metrics and an existing output CSV")
            output_frame = pd.read_csv(dst, encoding="utf-8-sig", dtype=object)
            identity_columns = ("user_input", "reference", "reference_contexts")
            if len(frame) != len(output_frame) or "user_input" not in frame or "user_input" not in output_frame or any(
                not frame[column].fillna("").equals(output_frame[column].fillna(""))
                for column in identity_columns if column in frame and column in output_frame
            ):
                raise ValueError("input and output question rows do not match")
        results = [evaluate_row(row, retrieval_only=True) if args.retrieval_rescore_dir else evaluate_row(row)
               for _, row in frame.iterrows()]
        result_frame = pd.DataFrame(results, index=frame.index)
        if args.preserve_output:
            frame = output_frame
        updated_columns = [column for column in result_frame.columns if column in allowed_columns]
        support_columns = [
            support_column
            for metric in allowed_columns
            for support_column in METRIC_SUPPORT_COLUMNS.get(metric, ())
        ]
        updated_columns = list(dict.fromkeys([*updated_columns, *support_columns]))
        if selected_columns is None and "search_recall_at_k" in allowed_columns and "search_evidence_ranking_score" in result_frame.columns:
            updated_columns = list(dict.fromkeys([*updated_columns, "search_evidence_ranking_score"]))
        for column in updated_columns:
            # A newly unscorable row must replace an old score with missing;
            # preserving the old value would mix incompatible evaluations.
            frame[column] = result_frame[column]
        if args.retrieval_rescore_dir and "reference_evidence_eval_details" in result_frame:
            old_details = frame.get("reference_evidence_eval_details", pd.Series(None, index=frame.index))
            frame["reference_evidence_eval_details"] = [
                _merge_retrieval_details(old, new)
                for old, new in zip(old_details, result_frame["reference_evidence_eval_details"])
            ]
        dst.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(dst, index=False, encoding="utf-8-sig")
        summary_path = dst.with_name(f"{dst.stem}_reference_evidence_scores.json")
        summary_columns = [*METRIC_COLUMNS, "search_evidence_ranking_score"]
        summary = {}
        if selected_columns is not None and summary_path.exists():
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(existing_summary, dict):
                summary.update(existing_summary)
        def summary_mean(column: str) -> float | None:
            values = pd.to_numeric(frame[column], errors="coerce")
            if column == "search_evidence_ranking_score" and "user_input" in frame:
                # Match the report: each distinct question has equal weight.
                values = values.groupby(frame["user_input"], dropna=False).mean()
            return round(float(values.mean()), 6) if values.notna().any() else None

        summary.update({
            column: summary_mean(column)
            for column in summary_columns
            if column in frame.columns and column != "reference_evidence_eval_details"
            and (selected_columns is None or column in updated_columns)
        })
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{job_index}/{len(jobs)}] reference evidence scores -> {dst}")
    return 2 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
