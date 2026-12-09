#!/usr/bin/env python3
"""Evaluate video/text/image citation quality from stage1 CSV outputs.

Input CSV rows are expected to contain `citations` or `metadata` JSON. Each citation is
scored independently, then averaged into per-row video/text scores.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass
from pathlib import Path
from threading import Semaphore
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
VL_SEMAPHORE = Semaphore(3)
CITATION_EVALUATOR_SCHEMA_VERSION = 3


@dataclass
class CitationScore:
    marker: str
    citation_type: str
    score: float | None
    raw: dict[str, Any]
    error: str = ""


def _get_api_key() -> str:
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少环境变量 SILICONFLOW_API_KEY")
    return key


def _call_siliconflow_api(
    messages: list[dict[str, Any]],
    model: str,
    *,
    step: str,
    max_tokens: int = 8192,
    request_timeout: int | tuple[int, int] = 150,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            resp = requests.post(
                SILICONFLOW_API_URL,
                headers={
                    "Authorization": f"Bearer {_get_api_key()}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=request_timeout,
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
                print(f"      [WARN] {step} HTTP {resp.status_code}, {delay:.0f}s 后重试")
                time.sleep(delay)
                continue
            raise RuntimeError(f"{step} HTTP {resp.status_code}: {resp.text[:300]}")
        except requests.RequestException as exc:
            last_exc = exc
            delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
            print(f"      [WARN] {step} 请求异常: {exc}; {delay:.0f}s 后重试")
            time.sleep(delay)
    raise RuntimeError(f"{step} API 失败 ({MAX_API_RETRIES} 次重试): {last_exc}")


def _parse_eval_response(api_response: dict[str, Any]) -> dict[str, Any]:
    try:
        message = api_response["choices"][0]["message"]
        content = message.get("content", "") if isinstance(message, dict) else ""
    except (KeyError, IndexError, TypeError) as exc:
        return {"error": f"response structure error: {exc}", "raw": str(api_response)[:500]}

    if content is None or not str(content).strip():
        return {"error": "empty_model_response", "raw": "", "empty_response": True}

    json_str = str(content).strip()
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
        raw = str(content)[:500]
        return {"error": f"JSON parse failed: {exc}", "raw": raw, "empty_response": not raw.strip()}


def _is_empty_eval_result(result: dict[str, Any]) -> bool:
    if result.get("empty_response") is True:
        return True
    raw = result.get("raw")
    if raw is not None and not str(raw).strip():
        return True
    return False


def _call_eval_model_once_retry_empty(
    messages: list[dict[str, Any]],
    model: str,
    *,
    step: str,
    max_tokens: int = 8192,
    request_timeout: int | tuple[int, int] = 150,
) -> dict[str, Any]:
    result = _parse_eval_response(
        _call_siliconflow_api(
            messages,
            model,
            step=step,
            max_tokens=max_tokens,
            request_timeout=request_timeout,
        )
    )
    if _is_empty_eval_result(result):
        print(f"      [WARN] {step} returned empty raw response, retry once")
        result = _parse_eval_response(
            _call_siliconflow_api(
                messages,
                model,
                step=f"{step}/retry-empty",
                max_tokens=max_tokens,
                request_timeout=request_timeout,
            )
        )
    return result


def _snap_score(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    allowed = [0.0, 0.4, 0.7, 1.0]
    return min(allowed, key=lambda x: abs(x - numeric))


def _strip_reference_source_section(response: str) -> str:
    """Remove trailing source-list sections so markers there are not evaluated as claims."""
    text = str(response or "")
    if not text:
        return ""

    source_heading = (
        "\u5f15\u7528\u6765\u6e90|"  # ????
        "\u53c2\u8003\u6765\u6e90|"  # ????
        "\u5f15\u7528\u5217\u8868|"  # ????
        "\u53c2\u8003\u8d44\u6599|"  # ????
        "\u6765\u6e90|"              # ??
        "References?|Sources?"
    )
    heading_patterns = [
        rf"(?im)^\s*(?:#{{1,6}}\s*)?(?:\*\*)?\s*(?:{source_heading})\s*[:\uff1a]?\s*(?:\*\*)?\s*$",
        rf"(?im)^\s*[-*]\s*(?:{source_heading})\s*[:\uff1a]\s*$",
    ]
    cut_positions: list[int] = []
    for pattern in heading_patterns:
        for match in re.finditer(pattern, text):
            cut_positions.append(match.start())
    if not cut_positions:
        return text
    return text[: min(cut_positions)].rstrip()


def _clean_cited_sentence(sentence: str) -> str:
    text = str(sentence or "").strip()
    if not text:
        return ""

    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"(?m)^\s*>+\s?", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)\uff0e\u3001]\s*", "", text)
    text = text.replace("**", "").replace("__", "")
    text = text.replace("*", "").replace("_", "")
    text = re.sub(r"\s+", " ", text).strip()
    # A cited claim may be wrapped as `> （claim。）[3]`. Sentence splitting
    # consumes the closing wrapper, so remove its matching opening wrapper.
    text = text.lstrip("\uff08(").strip()
    trailing_punctuation = " \t\r\n" + "\u3002\uff01\uff1f!?\uff1b;\uff1a:"
    return text.rstrip(trailing_punctuation + "\uff09)").strip()


def _extract_preceding_sentence(response: str, marker: str) -> str:
    """Extract the nearest sentence immediately before a citation marker such as [2]."""
    text = _strip_reference_source_section(response)
    marker_text = str(marker or "").strip()
    if not text or not marker_text:
        return ""

    pos = text.find(marker_text)
    if pos < 0:
        return ""

    preceding = text[:pos].strip()
    if not preceding:
        return ""

    trailing_punctuation = " \t\r\n" + "\u3002\uff01\uff1f!?\uff1b;\uff1a:"
    # For adjacent markers like [1][2], extracting [2] leaves [1] at the end
    # of the preceding text. Remove trailing citation-marker clusters first.
    while True:
        trimmed = re.sub(r"(?:\s*\[[^\]]+\])+\s*$", "", preceding).rstrip(trailing_punctuation)
        if trimmed == preceding:
            break
        preceding = trimmed
    markdown_wrapper_chars = " *_`~"
    preceding = preceding.rstrip(trailing_punctuation).rstrip(markdown_wrapper_chars).rstrip(trailing_punctuation)
    if not preceding:
        return ""

    # Consume closing parentheses together with sentence punctuation. Otherwise
    # `（claim。）[3]` would be split into `claim` and a bogus final sentence `）`.
    sentence_delimiters = r"(?:[\u3002\uff01\uff1f!?\uff1b;]+[\uff09)]*)|\n+"
    parts = [part.strip() for part in re.split(sentence_delimiters, preceding) if part.strip()]
    sentence = parts[-1] if parts else preceding.strip()
    return _clean_cited_sentence(sentence)


def _video_to_base64(video_path: Path) -> str:
    data = video_path.read_bytes()
    if not data:
        raise RuntimeError(f"视频文件为空: {video_path}")
    return "data:video/mp4;base64," + base64.b64encode(data).decode("ascii")


def _run_ffmpeg(args: list[str], desc: str) -> None:
    try:
        result = subprocess.run(["ffmpeg"] + args, capture_output=True, text=True, errors="replace", timeout=300)
    except FileNotFoundError:
        raise RuntimeError("未找到 ffmpeg，请先安装 ffmpeg")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg 超时: {desc}")
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 失败 ({desc}): {result.stderr.strip()[:500]}")


def _get_video_duration(video_path: Path) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass
    raise RuntimeError(f"无法获取视频时长: {video_path}")


def _cut_video_segment(video_path: Path, start_sec: float, end_sec: float, segments_dir: Path) -> Path | None:
    if end_sec <= start_sec:
        return None
    duration = _get_video_duration(video_path)
    if start_sec < 0 or start_sec >= duration:
        return None
    safe_end = min(float(end_sec), duration)
    clip_duration = safe_end - float(start_sec)
    if clip_duration <= 0:
        return None
    segments_dir.mkdir(parents=True, exist_ok=True)
    seg_path = segments_dir / f"{video_path.stem}_{start_sec:.3f}-{safe_end:.3f}.mp4"
    if seg_path.exists() and seg_path.stat().st_size > 0:
        return seg_path
    _run_ffmpeg([
        "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(video_path),
        "-t", f"{clip_duration:.3f}",
        "-c", "copy",
        str(seg_path),
    ], desc=f"cut {video_path.name} [{start_sec}-{safe_end}]")
    return seg_path


class VideoResolver:
    VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [p for p in roots if p.exists()]
        self.cache: dict[str, Path | None] = {}

    def resolve(self, source_identifier: str) -> Path | None:
        raw = str(source_identifier or "").strip()
        name = Path(raw).name
        candidates: list[Path] = []
        if raw:
            candidates.append(Path(raw))
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate
        if not name:
            return None

        cache_key = name.casefold()
        if cache_key in self.cache:
            return self.cache[cache_key]

        names = [name]
        if Path(name).suffix.casefold() not in self.VIDEO_EXTENSIONS:
            names.extend(f"{name}{extension}" for extension in self.VIDEO_EXTENSIONS)
        for root in self.roots:
            for candidate_name in names:
                direct = root / candidate_name
                if direct.exists() and direct.is_file():
                    self.cache[cache_key] = direct
                    return direct
                match = next(root.rglob(candidate_name), None)
                if match is not None:
                    self.cache[cache_key] = match
                    return match
        self.cache[cache_key] = None
        return None


def _extract_video_time_range(source: dict[str, Any]) -> tuple[Any, Any]:
    for key in ("absolute_time_range", "time_range"):
        value = source.get(key)
        if isinstance(value, dict):
            start = value.get("start_seconds")
            end = value.get("end_seconds")
            if start is not None and end is not None:
                return start, end
    return (
        source.get("absolute_timestamp_start", source.get("timestamp_start")),
        source.get("absolute_timestamp_end", source.get("timestamp_end")),
    )


def _build_video_prompt(cited_sentence: str, label: str) -> tuple[str, str]:
    system = (
        "You are a professional video citation evaluator. Watch the video clip and judge "
        "whether it supports the sentence immediately before the citation marker. "
        "Return strict JSON only. The reason field must be written in Simplified Chinese."
    )
    user = f"""Please watch the video clip and score the citation.

[Sentence immediately before the citation marker]
{cited_sentence}

[Citation label]
{label}

Scoring rubric:
- 1.0: The video clip clearly supports the sentence; key people/actions/objects/time relations match.
- 0.7: The video clip mostly supports the sentence, with minor omissions or harmless wording/generalization differences.
- 0.4: The video clip supports only a small part of the sentence; key facts are missing or noticeably different.
- 0.0: The video clip does not support the sentence, or is clearly unrelated/contradictory.

Return strict JSON:
{{"citation_score": 0.0|0.4|0.7|1.0, "reason": "Simplified Chinese reason"}}"""
    return system, user


def _build_text_prompt(cited_sentence: str, evidence: str, label: str) -> tuple[str, str]:
    system = (
        "You are a professional document citation evaluator. Judge whether the document evidence "
        "supports the sentence immediately before the citation marker. Return strict JSON only. The reason field must be written in Simplified Chinese."
    )
    user = f"""Please score based on the document evidence.

[Sentence immediately before the citation marker]
{cited_sentence}

[Document evidence]
{evidence}

[Citation label]
{label}

Scoring rubric:
- 1.0: The evidence clearly supports the sentence; key facts match.
- 0.7: The evidence mostly supports the sentence, with minor omissions, generalization, or wording differences.
- 0.4: The evidence supports only a small part of the sentence; key facts are missing or incomplete.
- 0.0: The evidence does not support the sentence, or is unrelated/contradictory.

Return strict JSON:
{{"citation_score": 0.0|0.4|0.7|1.0, "reason": "Simplified Chinese reason"}}"""
    return system, user


def _build_image_prompt(cited_sentence: str, label: str) -> tuple[str, str]:
    system = (
        "You are a professional image citation evaluator. Inspect the image and judge "
        "whether it supports the sentence immediately before the citation marker. "
        "Return strict JSON only. The reason field must be written in Simplified Chinese."
    )
    user = f"""Please inspect the image and score the citation.

[Sentence immediately before the citation marker]
{cited_sentence}

[Citation label]
{label}

Scoring rubric:
- 1.0: The image clearly supports the sentence; key people/objects/actions/text/data match.
- 0.7: The image mostly supports the sentence, with minor omissions or harmless wording/generalization differences.
- 0.4: The image supports only a small part of the sentence; key facts are missing or noticeably different.
- 0.0: The image does not support the sentence, or is clearly unrelated/contradictory.

Return strict JSON:
{{"citation_score": 0.0|0.4|0.7|1.0, "reason": "Simplified Chinese reason"}}"""
    return system, user


def _score_text_citation(citation: dict[str, Any], cited_sentence: str, model: str) -> CitationScore:
    marker = str(citation.get("marker") or "")
    source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
    evidence = str(source.get("segment_content") or source.get("chunk_content") or "").strip()
    if not cited_sentence or not evidence:
        return CitationScore(
            marker,
            "text",
            None,
            {"error": "missing preceding sentence or document evidence", "cited_sentence": cited_sentence},
            "missing preceding sentence or document evidence",
        )
    system, prompt = _build_text_prompt(cited_sentence, evidence, str(citation.get("display_label") or marker))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    result = _call_eval_model_once_retry_empty(messages, model, step=f"text {marker}")
    result.setdefault("cited_sentence", cited_sentence)
    return CitationScore(marker, "text", _snap_score(result.get("citation_score")), result, str(result.get("error", "")))


def _local_document_page_data_url(
    citation: dict[str, Any], asset_roots: list[Path]
) -> tuple[str | None, str]:
    source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
    metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    anchors = source.get("anchors")
    page_anchor = next(
        (
            anchor
            for anchor in anchors or []
            if isinstance(anchor, dict) and anchor.get("kind") == "document_page"
        ),
        {},
    )
    if not page_anchor and isinstance(anchors, list) and anchors:
        page_anchor = next((item for item in anchors if isinstance(item, dict)), {})

    asset_id = str(source.get("asset_id") or metadata.get("asset_id") or "").strip()
    if not asset_id:
        return None, "local document asset id is missing"
    suffix = Path(str(metadata.get("file_path") or source.get("uri") or "")).suffix.lower()
    asset_path = None
    for root in asset_roots:
        candidates = [root / f"{asset_id}{suffix}"] if suffix else []
        if not candidates or not candidates[0].is_file():
            candidates.extend(root.glob(f"{asset_id}.*"))
        asset_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if asset_path is not None:
            break
    if asset_path is None:
        return None, f"local document asset not found: {asset_id}"

    page_value = page_anchor.get("page")
    if page_value is None:
        document_page = metadata.get("document_page")
        page_value = max(0, int(document_page) - 1) if document_page is not None else 0
    try:
        page_index = int(page_value)
    except (TypeError, ValueError):
        return None, f"invalid document page index: {page_value}"

    pdf_path = asset_path
    temporary_directory: tempfile.TemporaryDirectory | None = None
    if asset_path.suffix.lower() != ".pdf":
        soffice = shutil.which("soffice")
        if not soffice:
            return None, "soffice is required to render the local document page"
        temporary_directory = tempfile.TemporaryDirectory(prefix="citation-page-")
        try:
            result = subprocess.run(
                [
                    soffice,
                    f"-env:UserInstallation={(Path(temporary_directory.name) / 'lo-profile').as_uri()}",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    temporary_directory.name,
                    str(asset_path),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                return None, f"document to PDF conversion failed: {result.stderr.strip()[:500]}"
            pdf_path = Path(temporary_directory.name) / f"{asset_path.stem}.pdf"
            if not pdf_path.is_file():
                return None, "document conversion did not produce a PDF"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, f"document conversion failed: {exc}"

    try:
        import fitz

        with fitz.open(pdf_path) as document:
            if page_index < 0 or page_index >= len(document):
                return None, f"document page index out of range: {page_index}"
            pixmap = document.load_page(page_index).get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image_bytes = pixmap.tobytes("png")
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return f"data:image/png;base64,{encoded}", ""
    except (ImportError, OSError, RuntimeError) as exc:
        return None, f"local document page rendering failed: {exc}"
    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()


def _image_data_url(
    citation: dict[str, Any], asset_roots: list[Path] | None = None
) -> tuple[str | None, str]:
    source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
    render = citation.get("render") if isinstance(citation.get("render"), dict) else {}
    if source.get("image_data_url"):
        return str(source["image_data_url"]).strip(), ""

    candidates = [render.get("url"), source.get("uri")]
    anchors = source.get("anchors")
    if isinstance(anchors, list):
        candidates.extend(
            anchor.get("page_image_url")
            for anchor in anchors
            if isinstance(anchor, dict)
        )

    base_url = (
        os.getenv("CITATION_MEDIA_BASE_URL")
        or os.getenv("VIDEO_BASE_URL")
        or "http://36.103.198.236:5175"
    ).rstrip("/")
    base_origin = urlparse(base_url).netloc
    last_error = "missing image URL or image_data_url"
    for candidate in candidates:
        value = str(candidate or "").strip()
        if not value:
            continue
        if value.startswith("data:image/"):
            return value, ""

        parsed = urlparse(value)
        if parsed.scheme in {"http", "https"}:
            if parsed.netloc != base_origin:
                last_error = "image URL is outside the configured media host"
                continue
            image_url = value
        elif value.startswith("/media/libraries/"):
            image_url = urljoin(f"{base_url}/", value.lstrip("/"))
        else:
            last_error = "unsupported image URL"
            continue

        try:
            response = requests.get(image_url, timeout=(15, 60))
            response.raise_for_status()
        except requests.RequestException as exc:
            last_error = f"image download failed: {exc}"
            continue

        content_type = str(response.headers.get("Content-Type") or "").split(";", 1)[0].strip()
        if not content_type.startswith("image/"):
            last_error = f"media endpoint returned non-image content: {content_type or 'unknown'}"
            continue
        if not response.content:
            last_error = "downloaded image is empty"
            continue
        encoded = base64.b64encode(response.content).decode("ascii")
        return f"data:{content_type};base64,{encoded}", ""

    local_image, local_error = _local_document_page_data_url(citation, asset_roots or [])
    if local_image:
        return local_image, ""
    if local_error != "local document asset id is missing":
        return None, local_error
    return None, last_error


def _score_image_citation(
    citation: dict[str, Any],
    cited_sentence: str,
    model: str,
    asset_roots: list[Path] | None = None,
) -> CitationScore:
    marker = str(citation.get("marker") or "")
    image_data_url, image_error = _image_data_url(citation, asset_roots)
    if not cited_sentence or not image_data_url:
        error = "missing preceding sentence" if not cited_sentence else image_error
        return CitationScore(
            marker,
            "image",
            None,
            {"error": error, "cited_sentence": cited_sentence},
            error,
        )

    system, prompt = _build_image_prompt(
        cited_sentence,
        str(citation.get("display_label") or marker),
    )
    with VL_SEMAPHORE:
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        result = _call_eval_model_once_retry_empty(
            messages,
            model,
            step=f"image {marker}",
            max_tokens=2048,
            request_timeout=(15, 300),
        )
    result.setdefault("cited_sentence", cited_sentence)
    return CitationScore(
        marker,
        "image",
        _snap_score(result.get("citation_score")),
        result,
        str(result.get("error", "")),
    )


def _score_video_citation(citation: dict[str, Any], cited_sentence: str, model: str, resolver: VideoResolver, segments_dir: Path) -> CitationScore:
    marker = str(citation.get("marker") or "")
    source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
    video_path = None
    # Platform citations may expose the video identity as document_id, asset_id,
    # or video_id depending on the API envelope.
    video_identifier = (
        source.get("document_id")
        or source.get("asset_id")
        or source.get("video_id")
        or ""
    )
    video_path = resolver.resolve(str(video_identifier))
    if not cited_sentence:
        return CitationScore(
            marker,
            "video",
            None,
            {"error": "missing preceding sentence", "cited_sentence": cited_sentence},
            "missing preceding sentence",
        )
    if video_path is None:
        return CitationScore(
            marker,
            "video",
            None,
            {
                "error": "local video not found",
                "document_id": video_identifier,
                "cited_sentence": cited_sentence,
            },
            "local video not found",
        )
    start, end = _extract_video_time_range(source)
    try:
        start_f = float(start)
        end_f = float(end)
    except (TypeError, ValueError):
        return CitationScore(marker, "video", None, {"error": "missing valid timestamp", "source": source, "cited_sentence": cited_sentence}, "missing valid timestamp")
    seg_path = _cut_video_segment(video_path, start_f, end_f, segments_dir)
    if seg_path is None:
        return CitationScore(marker, "video", None, {"error": "video segment time invalid or out of range", "source": source, "cited_sentence": cited_sentence}, "video segment time invalid or out of range")

    system, prompt = _build_video_prompt(cited_sentence, str(citation.get("display_label") or marker))
    with VL_SEMAPHORE:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": _video_to_base64(seg_path)}},
                {"type": "text", "text": prompt},
            ]},
        ]
        result = _call_eval_model_once_retry_empty(messages, model, step=f"video {marker}", max_tokens=2048, request_timeout=(15, 300))
    result.setdefault("cited_sentence", cited_sentence)
    return CitationScore(marker, "video", _snap_score(result.get("citation_score")), result, str(result.get("error", "")))


def _loads_jsonish(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _extract_citations(row: pd.Series) -> dict[str, Any]:
    citations = _loads_jsonish(row.get("citations"))
    if isinstance(citations, dict) and citations:
        return citations
    metadata = _loads_jsonish(row.get("metadata"))
    if isinstance(metadata, dict) and isinstance(metadata.get("citations"), dict):
        metadata_citations = metadata["citations"]
        if metadata_citations:
            return metadata_citations
    return citations if isinstance(citations, dict) else {}


def _citation_type(citation: dict[str, Any]) -> str:
    source = citation.get("source") if isinstance(citation.get("source"), dict) else {}
    render = citation.get("render") if isinstance(citation.get("render"), dict) else {}
    values = (
        citation.get("type"),
        source.get("type"),
        citation.get("modality"),
        source.get("modality"),
        citation.get("kind"),
        source.get("kind"),
        citation.get("tool"),
        render.get("kind"),
    )
    aliases = {
        "video": "video",
        "video_clip": "video",
        "video_inspect": "video",
        "text": "text",
        "text_inspect": "text",
        "document": "text",
        "document_page": "text",
        "document_inspect": "text",
        "doc": "text",
        "pdf": "text",
        "image": "image",
        "image_inspect": "image",
    }
    for value in values:
        normalized = str(value or "").strip().lower().replace("-", "_")
        if normalized in aliases:
            return aliases[normalized]
    return "unknown"


def _mean(scores: list[float | None]) -> float | None:
    valid = [float(s) for s in scores if s is not None and not pd.isna(s)]
    return round(sum(valid) / len(valid), 4) if valid else None


def evaluate_row(
    row: pd.Series,
    model: str,
    resolver: VideoResolver,
    segments_dir: Path,
    max_workers: int,
    citation_types: set[str] | None = None,
) -> dict[str, Any]:
    selected_types = citation_types or {"video", "text", "image"}
    citations = _extract_citations(row)
    if not citations:
        return {
            **{f"{kind}_citation_score": None for kind in selected_types},
            "citation_score": None,
            "citation_score_scope": ",".join(sorted(selected_types)),
            "citation_eval_details": json.dumps({"skip": "无 citations"}, ensure_ascii=False),
        }

    response_text = str(row.get("response") or "")
    ordered = [
        citation
        for _, citation in sorted(citations.items(), key=lambda kv: str(kv[0]))
        if isinstance(citation, dict)
        and _citation_type(citation) in selected_types
    ]
    details: list[dict[str, Any]] = []
    video_scores: list[float | None] = []
    text_scores: list[float | None] = []
    image_scores: list[float | None] = []

    def score_one(c: dict[str, Any]) -> CitationScore:
        ctype = _citation_type(c)
        marker = str(c.get("marker") or "")
        cited_sentence = _extract_preceding_sentence(response_text, marker)
        if ctype == "video":
            return _score_video_citation(c, cited_sentence, model, resolver, segments_dir)
        if ctype == "text":
            return _score_text_citation(c, cited_sentence, model)
        if ctype == "image":
            return _score_image_citation(c, cited_sentence, model, resolver.roots)
        return CitationScore(marker, ctype or "unknown", None, {"skip": "unknown citation type", "cited_sentence": cited_sentence})

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futures = [ex.submit(score_one, c) for c in ordered]
        for fut in concurrent.futures.as_completed(futures):
            try:
                item = fut.result()
            except Exception as exc:
                item = CitationScore("", "unknown", None, {"error": str(exc)}, str(exc))
            details.append({
                "marker": item.marker,
                "type": item.citation_type,
                "score": item.score,
                "error": item.error,
                "cited_sentence": item.raw.get("cited_sentence", "") if isinstance(item.raw, dict) else "",
                "raw": item.raw,
            })
            if item.citation_type == "video":
                video_scores.append(item.score)
            elif item.citation_type == "text":
                text_scores.append(item.score)
            elif item.citation_type == "image":
                image_scores.append(item.score)

    video_avg = _mean(video_scores)
    text_avg = _mean(text_scores)
    image_avg = _mean(image_scores)
    averages = {"video": video_avg, "text": text_avg, "image": image_avg}
    overall = _mean([averages[kind] for kind in selected_types])
    return {
        **{f"{kind}_citation_score": averages[kind] for kind in selected_types},
        "citation_score": overall,
        "citation_score_scope": ",".join(sorted(selected_types)),
        "citation_eval_details": json.dumps(sorted(details, key=lambda x: str(x.get("marker"))), ensure_ascii=False),
    }


def _merge_selected_citation_scores(
    source_row: dict[str, Any],
    result: dict[str, Any],
    selected_types: set[str],
) -> dict[str, Any]:
    merged = dict(source_row)
    merged.update(
        {
            key: value
            for key, value in result.items()
            if key not in {
                f"{kind}_citation_score"
                for kind in {"video", "text", "image"} - selected_types
            }
        }
    )
    return merged


def _read_yaml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


def _video_roots_from_config(dataset_yaml: Path | None, cli_roots: list[str]) -> list[Path]:
    roots: list[str] = []
    roots.extend(cli_roots)
    env_roots = os.getenv("CITATION_VIDEO_ROOTS", "")
    if env_roots.strip():
        roots.extend([x for x in env_roots.split(os.pathsep) if x.strip()])
    cfg = _read_yaml(dataset_yaml)
    for section_name in ("stage3_evaluate", "citation_evaluate", "video"):
        section = cfg.get(section_name, {}) if isinstance(cfg.get(section_name), dict) else {}
        value = section.get("video_roots") or section.get("video_root") or section.get("local_video_roots")
        if isinstance(value, list):
            roots.extend(str(x) for x in value)
        elif isinstance(value, str):
            roots.append(value)
    base = dataset_yaml.parent if dataset_yaml else Path.cwd()
    out: list[Path] = []
    for raw in roots:
        p = Path(str(raw).strip())
        if not p.is_absolute():
            p = (base / p).resolve()
        out.append(p)
    out.append(Path.cwd())
    return out


def load_batch_config(csv_path: Path, input_col: str, output_col: str) -> list[tuple[Path, Path]]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if input_col not in df.columns or output_col not in df.columns:
        raise ValueError(f"配置 CSV 缺少列: {input_col}/{output_col}; 实际列: {list(df.columns)}")
    jobs: list[tuple[Path, Path]] = []
    for _, row in df.iterrows():
        src = Path(str(row[input_col]).strip().strip('"'))
        dst = Path(str(row[output_col]).strip().strip('"'))
        if str(src) and str(dst):
            jobs.append((src, dst))
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测 metadata.citations 中的视频/文档引用正确性")
    parser.add_argument("--config-csv", required=True, help="CSV，包含 输入地址/输出地址 两列")
    parser.add_argument("--dataset-yaml", default=None, help="可选：数据集 YAML，用于读取 video_roots/model")
    parser.add_argument("--input-col", default="输入地址")
    parser.add_argument("--output-col", default="输出地址")
    parser.add_argument("--model", default=None, help=f"评分模型，默认 {DEFAULT_MODEL}")
    parser.add_argument("--video-root", action="append", default=[], help="本地视频根目录，可重复传入")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--citation-types",
        nargs="+",
        choices=("video", "text", "image"),
        default=None,
        help="可选：只评分指定类型的引用，默认评分全部类型",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_yaml = Path(args.dataset_yaml).resolve() if args.dataset_yaml else None
    cfg = _read_yaml(dataset_yaml)
    video_cfg = cfg.get("video", {}) if isinstance(cfg.get("video"), dict) else {}
    stage3_cfg = cfg.get("stage3_evaluate", {}) if isinstance(cfg.get("stage3_evaluate"), dict) else {}
    model = args.model or str(stage3_cfg.get("model") or video_cfg.get("model") or DEFAULT_MODEL)

    selected_types = set(args.citation_types or ("video", "text", "image"))
    try:
        api_key = _get_api_key()
        if "video" in selected_types:
            subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=10)
            subprocess.run(["ffprobe", "-version"], capture_output=True, timeout=10)
    except Exception as exc:
        print(f"[FATAL] 环境检查失败: {exc}")
        return 1

    roots = _video_roots_from_config(dataset_yaml, args.video_root)
    resolver = VideoResolver(roots)
    jobs = load_batch_config(Path(args.config_csv), args.input_col, args.output_col)
    if not jobs:
        print("[WARN] 无评分任务")
        return 0

    print(f"[INFO] citation evaluator model={model}")
    print(f"[INFO] video roots: {', '.join(str(p) for p in roots)}")

    failed = 0
    for idx, (src, dst) in enumerate(jobs, start=1):
        print(f"\n[{idx}/{len(jobs)}] {src} -> {dst}")
        if not src.exists():
            print(f"  [ERROR] 输入不存在: {src}")
            failed += 1
            continue
        df = pd.read_csv(src, encoding="utf-8-sig")
        segments_dir = dst.parent / ".citation_segments" / src.stem
        checkpoint = dataframe_checkpoint(
            input_path=src,
            output_path=dst,
            stage="stage3_citation_quality",
            frame=df,
            config={
                "model": model,
                "max_workers": args.max_workers,
                "citation_types": args.citation_types,
                "video_roots": [str(path) for path in roots],
                "api_key_fingerprint": fingerprint(api_key),
                "evaluator_schema_version": CITATION_EVALUATOR_SCHEMA_VERSION,
            },
        )
        completed = checkpoint.completed_results()
        rows_by_idx: dict[int, dict[str, Any]] = {
            int(row_idx): dict(result)
            for row_idx, result in completed.items()
            if isinstance(result, dict)
        }

        def write_partial_output() -> None:
            partial_rows: list[dict[str, Any]] = []
            for row_idx, source_row in df.iterrows():
                partial_rows.append(
                    _merge_selected_citation_scores(
                        source_row.to_dict(),
                        rows_by_idx.get(int(row_idx), {}),
                        selected_types,
                    )
                )
            write_dataframe_atomic(pd.DataFrame(partial_rows), dst)

        write_partial_output()
        for ri, row in df.iterrows():
            if int(ri) in completed and isinstance(completed[int(ri)], dict):
                print(f"  [{ri + 1}/{len(df)}] restored citation result from checkpoint")
                continue
            else:
                print(f"  [{ri + 1}/{len(df)}] scoring citations")
                checkpoint.mark_running([int(ri)])
                try:
                    result = evaluate_row(
                        row,
                        model,
                        resolver,
                        segments_dir,
                        args.max_workers,
                        set(args.citation_types) if args.citation_types else None,
                    )
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    checkpoint.record(int(ri), "failed", {"error": message})
                    rows_by_idx[int(ri)] = {"stage3_error": message}
                    write_partial_output()
                    raise
                try:
                    detail_items = json.loads(result.get("citation_eval_details", "[]"))
                except (TypeError, json.JSONDecodeError):
                    detail_items = []
                if not isinstance(detail_items, list):
                    detail_items = []
                row_errors = [
                    str(item["error"])
                    for item in detail_items
                    if isinstance(item, dict) and item.get("error")
                ]
                checkpoint.record(
                    int(ri),
                    "failed" if row_errors else "success",
                    {
                        **result,
                        **({"error": "; ".join(row_errors)[:2000]} if row_errors else {}),
                    },
                )
                if row_errors:
                    result["stage3_error"] = "; ".join(row_errors)[:2000]
            rows_by_idx[int(ri)] = dict(result)
            write_partial_output()
        out_df = pd.DataFrame(
            [
                _merge_selected_citation_scores(
                    row.to_dict(), rows_by_idx.get(int(ri), {}), selected_types
                )
                for ri, row in df.iterrows()
            ]
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_dataframe_atomic(out_df, dst)
        selected_summary_columns = {"citation_score"} | {
            f"{kind}_citation_score" for kind in selected_types
        }
        summary = {
            column: (
                pd.to_numeric(out_df[column], errors="coerce").mean()
                if column in selected_summary_columns and column in out_df.columns
                else None
            )
            for column in (
                "video_citation_score", "text_citation_score",
                "image_citation_score", "citation_score",
            )
        }
        json_path = dst.with_name(f"{dst.stem}_scores.json")
        serialized_summary = {
            k: (round(float(v), 4) if pd.notna(v) else None)
            for k, v in summary.items()
        }
        # Citation scoring may be rerun after trace scoring. Preserve the
        # separately generated trace summary so the shared per-run JSON does
        # not silently lose intent/answerability results.
        if json_path.exists():
            existing_summary = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(existing_summary, dict) and isinstance(existing_summary.get("trace_metrics"), dict):
                serialized_summary["trace_metrics"] = existing_summary["trace_metrics"]
        json_path.write_text(
            json.dumps(serialized_summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  [OK] 输出: {dst}")

    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
