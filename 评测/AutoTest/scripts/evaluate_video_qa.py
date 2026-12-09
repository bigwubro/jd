#!/usr/bin/env python3
"""视频问答多维度评分脚本。

流程：
1. 读取 Stage1 输出 CSV（response 中含 [videoref:x:aa-bb] 标记）
2. 解析视频引用 -> 视频引用准确度和 OCR 仍使用视频片段，时序逻辑和跨模态改为纯文本评估
3. visual_element_f1 / temporal_logic / cross_modal 使用纯文本 LLM 调用（无需视频）
4. video_reference_accuracy 使用 VL 模型评估视频片段与引用的匹配度
5. video_ocr 使用文本模型基于人工标注评估
6. 输出含各维度评分的 CSV

评分维度：
  1. visual_element_f1     -> 视觉元素识别准确性（纯文本评估）
    2. temporal_logic        -> 时序逻辑理解能力（纯文本，先判断是否需要多帧，再评分）
  3. video_reference_accuracy -> 视频引用准确度（取[videoref]前一句话）
    4. video_ocr              -> 视频 OCR 理解能力（纯文本，基于人工标注）
    5. cross_modal            -> 跨模态理解能力（纯文本，使用[videoref]前一句话判断是否可回答）

依赖：
  - ffmpeg (用于视频切割)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
from threading import Semaphore
import json
import os
import re
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

try:
    from regression_checkpoint import dataframe_checkpoint, fingerprint, write_dataframe_atomic
except ImportError:
    from scripts.regression_checkpoint import dataframe_checkpoint, fingerprint, write_dataframe_atomic

VIDEOREF_PATTERN = re.compile(r"\[videoref:(\d+):(\d+)-(\d+)\]")
TEXTREF_PATTERN = re.compile(r"\[textref:([^\]]+)\]")

SILICONFLOW_API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MAX_API_RETRIES = 5
API_RETRY_DELAY = 10

VL_SEMAPHORE = Semaphore(5) 


@dataclass
class VideoRef:
    """解析后的视频引用"""
    video_index: int
    start_sec: int
    end_sec: int


@dataclass
class DimensionScores:
    """一个问答对的 5 维度评分"""
    user_input: str = ""
    response: str = ""
    reference: str = ""
    visual_element_f1: float | None = None
    temporal_logic: float | None = None
    video_reference_accuracy: float | None = None
    video_ocr_text: float | None = None
    video_ocr_correlation: float | None = None
    video_ocr_overall: float | None = None
    cross_modal: float | None = None
    error: str = ""


# ─────────────────────────────────────────────
# 1. 解析视频引用 [videoref:x:aa-bb]
# ─────────────────────────────────────────────
def parse_video_refs(text: str) -> list[VideoRef]:
    refs: list[VideoRef] = []
    for m in VIDEOREF_PATTERN.finditer(text):
        refs.append(VideoRef(
            video_index=int(m.group(1)),
            start_sec=int(m.group(2)),
            end_sec=int(m.group(3)),
        ))
    return refs


# ─────────────────────────────────────────────
# 2. 视频处理（下载 / 切割）
# ─────────────────────────────────────────────
def _run_ffmpeg(args: list[str], desc: str = "") -> None:
    try:
        result = subprocess.run(
            ["ffmpeg"] + args,
            capture_output=True, text=True, errors="replace", timeout=300,
        )
    except FileNotFoundError:
        raise RuntimeError("未找到 ffmpeg，请先安装: https://ffmpeg.org/")
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg 超时: {desc}")
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 失败 ({desc}): {result.stderr.strip()[:500]}"
        )


def _get_video_duration(video_path: Path) -> float:
    """用 ffprobe 获取视频实际时长（秒）"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
             str(video_path)],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    raise RuntimeError(f"无法获取视频时长: {video_path}")


def ensure_video_downloaded(
    video_id: str,
    source_url_or_path: str,
    videos_dir: Path,
) -> Path:
    """下载/缓存完整视频，返回本地路径"""
    videos_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mp4"
    if source_url_or_path.startswith(("http://", "https://")):
        url_path = source_url_or_path.split("?")[0].rstrip("/")
        if "." in url_path.split("/")[-1]:
            ext = "." + url_path.split("/")[-1].split(".")[-1]
        local_path = videos_dir / f"video_{video_id}{ext}"
        if local_path.exists():
            return local_path
        print(f"    [VIDEO] 下载视频 {video_id} ...")
        resp = requests.get(source_url_or_path, stream=True, timeout=600)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"    [VIDEO] 下载完成")
        return local_path
    else:
        local_path = Path(source_url_or_path)
        if not local_path.exists():
            raise FileNotFoundError(
                f"视频源不存在: {local_path} (video_id={video_id})"
            )
        return local_path


class VideoResolver:
    """Resolve ``<video_id>.mp4`` recursively from local video roots."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = [root for root in roots if root.exists()]
        self.cache: dict[str, Path | None] = {}

    def resolve(self, video_id: str) -> Path | None:
        normalized_id = str(video_id or "").strip()
        if not normalized_id:
            return None
        cache_key = normalized_id.casefold()
        if cache_key in self.cache:
            return self.cache[cache_key]

        filename = f"{normalized_id}.mp4"
        for root in self.roots:
            direct = root / filename
            if direct.is_file():
                self.cache[cache_key] = direct
                return direct
            match = next(
                (path for path in root.rglob("*.mp4") if path.name.casefold() == filename.casefold()),
                None,
            )
            if match is not None:
                self.cache[cache_key] = match
                return match

        self.cache[cache_key] = None
        return None


def cut_video_segment(
    video_path: Path, start_sec: int, end_sec: int, segments_dir: Path,
) -> Path | None:
    """从完整视频中截取指定时间范围的 MP4 片段。
    若时间超出视频实际时长则返回 None，调用方应将该指标记 0 分。
    """
    segments_dir.mkdir(parents=True, exist_ok=True)

    clip_duration = end_sec - start_sec
    if clip_duration <= 0:
        return None

    # 检查时间范围是否在视频有效时长内
    video_duration = _get_video_duration(video_path)
    if end_sec > int(video_duration) or start_sec < 0:
        print(f"    [WARN] 片段 [{start_sec}-{end_sec}] 超出视频时长 {video_duration:.1f}s，记 0 分")
        return None

    seg_name = f"{video_path.stem}_{start_sec}-{end_sec}.mp4"
    seg_path = segments_dir / seg_name
    if seg_path.exists():
        return seg_path
    _run_ffmpeg([
        "-y",
        "-ss", str(start_sec),
        "-i", str(video_path),
        "-t", str(clip_duration),
        "-c", "copy",
        str(seg_path),
    ], desc=f"cut {video_path.name} [{start_sec}-{end_sec}]")
    return seg_path


def _video_to_base64(video_path: Path) -> str:
    """读取 MP4 文件并转为 base64 data URI"""
    with open(video_path, "rb") as f:
        data = f.read()
    if len(data) == 0:
        raise RuntimeError(f"视频文件为空: {video_path}")
    return f"data:video/mp4;base64,{base64.b64encode(data).decode('ascii')}"


# ─────────────────────────────────────────────
# 3. 通用 API 调用基础设施
# ─────────────────────────────────────────────
def _get_api_key() -> str:
    key = os.getenv("SILICONFLOW_API_KEY")
    if not key:
        raise RuntimeError("缺少环境变量 SILICONFLOW_API_KEY")
    return key


def _call_siliconflow_api(
    messages: list[dict],
    model: str,
    step: str = "",
    max_tokens: int = 4096,
    request_timeout: int | tuple = 70,
) -> dict[str, Any]:
    """通用 SiliconFlow API 调用，同时支持文本和 VL"""
    tag = f"API/{step}" if step else "API"
    api_key = _get_api_key()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    last_exc: Exception | None = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            print(f"      [{tag}] 请求中 (尝试 {attempt}/{MAX_API_RETRIES})...")
            resp = requests.post(
                SILICONFLOW_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=request_timeout,
            )
            elapsed = resp.elapsed.total_seconds()
            if resp.status_code == 200:
                print(f"      [{tag}] 响应成功 ({elapsed:.1f}s)")
                return resp.json()
            elif resp.status_code == 429:
                delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
                print(f"    [{tag}] 限流, {delay:.0f}s 重试 ({attempt}/{MAX_API_RETRIES})")
                time.sleep(delay)
                continue
            else:
                print(f"    [{tag}] HTTP {resp.status_code} ({elapsed:.1f}s): {resp.text[:200]}")
                if attempt < MAX_API_RETRIES:
                    delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
                    time.sleep(delay)
                continue
        except requests.RequestException as e:
            last_exc = e
            print(f"    [{tag}] 请求异常 ({attempt}/{MAX_API_RETRIES}): {e}")
            delay = min(API_RETRY_DELAY * (2 ** (attempt - 1)), 60) + random.uniform(0, 5)
            time.sleep(delay)
    raise RuntimeError(f"[{tag}] API 失败 ({MAX_API_RETRIES} 次重试): {last_exc}")


def _call_text_model(system_prompt: str, user_prompt: str, model: str, step: str = "", max_tokens: int = 4096) -> dict[str, Any]:
    """纯文本模型调用（不含视频）"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
    ]
    return _call_siliconflow_api(messages, model, step=step, max_tokens=max_tokens, request_timeout=150)


def _extract_preceding_sentences(text: str) -> list[tuple[VideoRef, str]]:
    """提取每个 [videoref] 标记前面的句子。
    返回 [(VideoRef, preceding_sentence), ...]
    """
    refs = list(VIDEOREF_PATTERN.finditer(text))
    results: list[tuple[VideoRef, str]] = []
    for i, m in enumerate(refs):
        ref = VideoRef(
            video_index=int(m.group(1)),
            start_sec=int(m.group(2)),
            end_sec=int(m.group(3)),
        )
        # 从前一个 ref 末尾（或字符串开头）到当前 ref 起始
        if i == 0:
            preceding = text[:m.start()]
        else:
            preceding = text[refs[i - 1].end() : m.start()]
        # 取最后一个句子
        parts = re.split(r"[:。！？\n]+", preceding)
        sentence = parts[-1].strip() if parts else ""
        results.append((ref, sentence))
    return results


def _clamp(v: Any, lo: float, hi: float) -> float | None:
    if v is None:
        return None
    try:
        return round(max(lo, min(hi, float(v))), 4)
    except (TypeError, ValueError):
        return None


def _snap(v: Any, allowed: set[float]) -> float | None:
    if v is None:
        return None
    try:
        return min(allowed, key=lambda x: abs(x - float(v)))
    except (TypeError, ValueError):


        return None


def call_vl_model_with_video(
    eval_instruction: str,
    model: str,
    video_segments: list[Path],
    system_prompt: str | None = None,
    step: str = "",
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """将 MP4 片段以 video_url 形式上传 VL 模型进行评分"""
    with VL_SEMAPHORE:
        content: list[dict[str, Any]] = []
        for vp in video_segments:
            if vp.exists():
                file_size_mb = vp.stat().st_size / (1024 * 1024)
                if file_size_mb > 40:
                    print(f"    [WARN] 视频片段较大: {file_size_mb:.1f}MB, {vp.name}")
                content.append({
                    "type": "video_url",
                    "video_url": {"url": _video_to_base64(vp)},
                })
        content.append({"type": "text", "text": eval_instruction})
        messages = [
            {"role": "system", "content": system_prompt or "你是一个专业的视频问答评测助手。"},
            {"role": "user", "content": content},
        ]
        return _call_siliconflow_api(messages, model, step=step, max_tokens=max_tokens, request_timeout=(15, 300))


# ═════════════════════════════════════════════
# 4. 各维度专用评分 Prompt 生成器
# ═════════════════════════════════════════════

def _build_visual_element_prompt(user_input: str, response: str, reference: str) -> tuple[str, str]:
    """视觉元素识别 - 实体一致性评估（两步法）"""
    system = (
    "你是一个专业的视频问答评测助手。"
    "请基于语义理解计算视觉元素识别准确度的 F1 分数。"
    "输出严格的 JSON 格式，不要包含其他文字。\n\n"
    "视觉元素实体的定义范围：仅包括通过视觉可观察到的具体名词实体，如：物体、人物、食材、工具、颜色、形状、"
    "空间位置（上下左右等）、屏幕上可见的文字。\n"
    "不包括范围：抽象概念、推测/推断、听觉信息（声音、音乐）、时序关系（先后顺序）、主观评价等非视觉内容。"
    )
    user = f"""请完成评分任务。

【问题】
{user_input}

【标准答案】
{reference}

【待评分的回答】
{response}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

评分规则：基于语义理解计算视觉元素识别准确度。
语义匹配规则：不要求文字完全一致，概念/语义相同即可。例如"猪梅肉"与"肉丁"语义匹配。
具体步骤：先分别从标准答案中提取视觉元素实体集合（取与问题概念匹配的部分作为 expected_entities），以及从回答中提取视觉元素实体（取与问题概念匹配的部分作为 response_entities）。然后基于语义匹配计算 precision/recall/F1。
匹配规则：只需要概念相同即可，不需要完全相同。例如问题中的"食材"和标准答案中的"猪梅肉","菠萝"概念相同，就取"猪梅肉","菠萝"。

  - precision = response_entities 中与 expected_entities 语义匹配的个数 / response_entities 总数。如果 response_entities 为空，precision 为 0.0。
  - recall = expected_entities 中与 response_entities 语义匹配的个数 / expected_entities 总数。如果 expected_entities 为空，recall 为 null（此时 visual_element_f1 也为 null）。
  - visual_element_f1 = 2 × (precision × recall) / (precision + recall)。如果 precision 和 recall 均为 null，则 f1 也为 null。

注意：实体提取时只关注是否为视觉元素实体，不关注回答的正确性。评分也只关注视觉元素实体是否被回答提及，不关注回答整体是否正确。
实体范围仅限于上面定义的视觉元素实体，不包括抽象概念和听觉信息。

⚠ 关键强制规则（必须遵守）：
1. 只要问题或标准答案中包含任何食材、工具、人物、物体、颜色、形状、空间位置、文字等视觉元素实体，expected_entities 就绝对不能为空！
2. 即使问题是推理型（如"为什么"、"能否"、"如何"）、时序型（如"下一步"、"之后"），只要文本中有食材名称等视觉实体，就必须提取并计算评分。
3. 判断实体存在与否只看文本内容，不看问题类型。例如"为什么不用五花肉"——"五花肉"是食材实体 → expected_entities 必须非空 → 必须计算 visual_element_f1。

输出严格 JSON:
{{"visual_element_f1": 0.0~1.0}}
所有分数均四舍五入保留4位小数。若某项不适用则设为 null。"""
    return system, user

def _build_temporal_classify_and_score_prompt(user_input: str, response: str, reference: str) -> tuple[str, str]:
    """时序逻辑：纯文本版，不再上传视频片段"""
    system = (
        "你是一个专业的视频问答评测助手。"
        "请根据问题和标准答案，"
        "先判断问题是否需要多帧时序理解，再对回答的时序逻辑理解能力进行评分。"
        "输出严格的 JSON 格式。"
    )
    user = f"""完成两项任务。

【问题】
{user_input}

【标准答案】
{reference}

【待评分的回答】
{response}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

任务1 - 判断是否需要多帧时序理解 (needs_temporal):
- true: 问题需要理解多个时间点的内容或操作步骤的先后顺序才能回答
    例如："先做什么后做什么"、"在第几秒发生了什么"、"前后的变化是什么"、"操作步骤的顺序"
- false: 仅需要单帧/单时间点的信息即可回答
    例如："视频中有哪些食材"、"某个物体的颜色是什么"、"视频中出现了什么"

任务2 - 如果 needs_temporal 为 true，评分时序逻辑理解能力 (temporal_logic)；如果为 false，temporal_logic 设为 null:
评分时请将【待评分的回答】与【标准答案】进行对比，判断回答中关于操作顺序、时间先后、步骤流程的描述是否与标准答案一致。
- 1.0: 回答正确提取了多帧/多时间点的信息，且对时序逻辑关系的描述与标准答案完全一致
- 0.7: 回答正确提取了多帧/多时间点的信息，但对时序逻辑关系的描述与标准答案部分不一致或理解有偏差
- 0.4: 仅提取了单帧/单时间点的信息，或者提取了多帧但未能正确描述时序关系
- 0.0: 无法从回答中找到相关时序信息，或回答与标准答案无关

输出严格 JSON:
{{"needs_temporal": true|false, "temporal_logic": 0.0|0.4|0.7|1.0|null}}"""
    return system, user


def _build_cross_modal_classify_and_score_prompt(
    user_input: str, response: str, reference: str,
    preceding_sentences: list[str] | None = None,
) -> tuple[str, str]:
    """跨模态：文本版，使用视频标签前一句话作为上下文"""
    # 构建视频标签上下文
    context_lines = [f"- {s}" for s in (preceding_sentences or []) if s.strip()]
    context = "\n".join(context_lines) if context_lines else "（无可用视频标签上下文）"
    
    system = (
        "你是一个专业的视频问答评测助手。"
        "请根据提供的视频标签上下文，"
        "先判断是否仅凭这些描述就能回答问题，再对回答的跨模态理解能力进行评分。"
        "输出严格的 JSON 格式。"
    )
    user = f"""完成两项任务。

【视频标签上下文】（回答中[videoref]标记前一句话）
{context}

【问题】
{user_input}

【标准答案】
{reference}

【待评分的回答】
{response}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

任务1 - 判断是否仅凭视频标签上下文就能回答此问题 (context_only):
 - true: 仅凭回答中[videoref]前一句话的描述就能回答此问题，无需额外知识
 - false: 需要结合参考文档才能回答，仅凭标签上下文无法回答

任务2 - 如果 context_only 为 false（即仅凭上下文无法回答），评分跨模态理解能力 (cross_modal)；如果为 true，cross_modal 设为 null:
 - 1.0: 回答完整正确，与标准答案一致且正确理解了视频与文档内容的逻辑关联
 - 0.5: 回答了部分内容，但不完整或有偏差，能识别内容但不能理解逻辑关联
 - 0.0: 回答错误或与问题无关或识别缺失，不能理解关系

 注意：评分时请将【待评分的回答】与【标准答案】进行直接对比，判断回答是否答对、答不全还是答错。文档部分看[textref]标记。

输出严格 JSON:
{{"context_only": true|false, "cross_modal": 0.0|0.5|1.0|null}}"""
    return system, user


def _eval_visual_element_f1(user_input: str, response: str, reference: str, model: str) -> tuple[float | None, str]:
    """视觉元素识别 - 纯文本评估，无需视频"""
    print(f"      [EVAL] visual_element_f1...")
    system, prompt = _build_visual_element_prompt(user_input, response, reference)
    for retry in range(2):
        try:
            api_resp = _call_text_model(system, prompt, model, step="visual_element_f1")
            result = parse_eval_response(api_resp)
            if "error" not in result or retry == 1:
                break
            print(f"      [WARN] visual_element_f1 返回异常，重试...")
        except Exception:
            if retry == 1:
                raise
            print(f"      [WARN] visual_element_f1 请求异常，重试...")
            continue
    else:
        result = {"error": "visual_element_f1 重试后仍失败"}
    try:
        raw_json = json.dumps(result, ensure_ascii=False)
        # 直接从 LLM 返回读取评分（基于语义理解）
        f1 = _clamp(result.get("visual_element_f1"), 0.0, 1.0)
        if f1 is None:
            print(f"      [SKIP] visual_element_f1: 评分为 null，设为空")
        else:
                print(f"      [F1] f1={f1}")
        return f1, raw_json
    except Exception as e:
        err = json.dumps({"error": str(e)}, ensure_ascii=False)
        print(f"    [WARN] visual_element_f1 评估失败: {e}")
        return None, err
def _build_ref_accuracy_prompt(preceding_sentence: str) -> tuple[str, str]:
    """视频引用准确度 - 单维度 prompt"""
    system = (
        "你是一个专业的视频问答评测助手。"
        "请观看视频片段，判断描述与视频内容的相关性。"
        "输出严格的 JSON 格式。"
    )
    user = f"""请观看视频片段，完成评分任务。

【回答中引用该视频片段的前一句话】
{preceding_sentence}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

评分 - 视频引用准确度 (video_reference_accuracy):
- 1.0: 引用片段包含描述内容，且起点偏差 <= 5秒
- 0.7: 引用片段包含描述内容，但起点偏差 > 5秒
- 0.4: 引用片段未包含描述内容，但起点偏差 <= 5秒
- 0.0: 引用片段未包含描述内容，且起点偏差 > 5秒

输出严格 JSON:
{{"video_reference_accuracy": 0.0|0.4|0.7|1.0}}"""
    return system, user


def _build_ocr_text_prompt(preceding_sentence: str, ocr_reference_raw: str) -> tuple[str, str]:
    """OCR 理解能力 - 纯文本评估 prompt（基于人工标注，无需视频）"""
    system = (
        "你是一个专业的视频问答评测助手。"
        "请根据【回答句子】和【人工标注】进行语义匹配和评分。"
        "注意：标注可能描述字幕中有什么（如'字幕中有XX'），也可能描述字幕中没有什么（如'字幕中没有XX'）。"
        "对于否定标注（字幕中没有XX），如果句子中出现了该内容代表模型回答错误。"
        "输出严格的 JSON 格式。"
    )
    has_ref = bool(ocr_reference_raw.strip())
    criteria_str = (
        "1. video_ocr_text - 视频文字提取准确度:\n"
        "- 1.0: 与标注文字完全一致或语义基本一致\n"
        "- 0.5: 有不同，语义/数量有错漏\n"
        "- 0.0: 明显不同，严重错漏\n\n"
        "2. video_ocr_correlation - 文字与视觉关联准确度:\n"
        "- 1.0: 正确理解文字和视觉内容的关系\n"
        "- 0.5: 能识别但不能正确理解关系，能识别到正确字幕文字，也识别到画面内容，只是画面匹配错\n"
        "- 0.0: 识别缺失/不能理解关系，画面引用完全无关、画面内容和字幕毫无关联，甚至画面识别大量缺失"
    ) if has_ref else "（无可用评分项）"
    user = f"""请完成评分任务。

【回答中引用该视频片段的前一句话】
{preceding_sentence}

【人工标注完整原文】
{ocr_reference_raw if has_ref else "（未标注）"}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

步骤1 — 判断【回答句子】是否与【人工标注所述的字幕事实】一致或矛盾（match）：
 - true: 【回答句子】描述的内容与标注所述的字幕事实一致或矛盾（即句子的内容在讨论标注所指的事物）
 - false: 【回答句子】描述的内容与标注所述的字幕事实完全无关（即句子讨论的是另一回事）

如果 match 为 false，则直接输出 {{"match": false}}，不再进行步骤2。

步骤2 — 仅当 match 为 true 时，参考【人工标注完整原文】对以下评分项进行评分：
{criteria_str}

⚠ 否定标注的评分规则：标注中如果带有"没有"、"未出现"、"不存在"等否定词（例如"字幕中没有好吃"），
则评分标准为：
 - 对于 video_ocr_text：句子中是否出现了该被否定的内容。
   * 句子中含有被否定的词（如"好吃"）→ 回答与字幕事实不符 → 0.0
   * 句子中没有出现被否定的内容 → 回答正确 → 1.0
 - 对于 video_ocr_correlation：同上 — 如果句子提及了标注中明确否定的内容，说明模型对文字与视觉关系的理解也是错误的 → 0.0。反之如果句子未提及 → 1.0。

输出严格 JSON:
{{"match": true|false, "video_ocr_text": 0.0|0.5|1.0|null, "video_ocr_correlation": 0.0|0.5|1.0|null}}

**评分限制：标注中可能包含多条信息，评分时只评估【回答句子】实际涉及的那部分内容。句子未提及的信息不影响评分。**
"""
    return system, user



def _eval_ref_accuracy_for_clip(
    preceding_sentence: str,
    segment_path: Path, model: str,
) -> tuple[float | None, str]:
    """视频引用准确度评分，返回 (acc, raw_json)"""
    system, prompt = _build_ref_accuracy_prompt(preceding_sentence)
    for retry in range(2):
        try:
            api_resp = call_vl_model_with_video(prompt, model, [segment_path], system_prompt=system, step="ref")
            result = parse_eval_response(api_resp)
            if "error" not in result or retry == 1:
                break
            print(f"      [WARN] ref 返回异常，重试...")
        except Exception:
            if retry == 1:
                raise
            print(f"      [WARN] ref 请求异常，重试...")
            continue
    else:
        result = {"error": "ref 重试后仍失败"}
    raw_json = json.dumps(result, ensure_ascii=False)
    acc = _snap(result.get("video_reference_accuracy"), {0.0, 0.4, 0.7, 1.0})
    return acc, raw_json



def _eval_ocr_text_only(sentence: str, ocr_reference_raw: str, model: str) -> tuple[float | None, float | None, str]:
    """OCR 理解能力 - 纯文本评估（基于人工标注，无需视频输入）
    返回 (text_score, corr_score, raw_json)
    """
    if not ocr_reference_raw or not ocr_reference_raw.strip():
        print(f"      [SKIP] ocr_text_only: ocr_reference 为空")
        return None, None, json.dumps({"skip": "ocr_reference 为空"}, ensure_ascii=False)
    system, prompt = _build_ocr_text_prompt(sentence, ocr_reference_raw)
    for retry in range(2):
        try:
            api_resp = _call_text_model(system, prompt, model, step="ocr_text_only")
            result = parse_eval_response(api_resp)
            if "error" not in result or retry == 1:
                break
            print(f"      [WARN] ocr_text_only 返回异常，重试...")
        except Exception:
            if retry == 1:
                raise
            print(f"      [WARN] ocr_text_only 请求异常，重试...")
            continue
    else:
        result = {"error": "ocr_text_only 重试后仍失败"}
    raw_json = json.dumps(result, ensure_ascii=False)
    # 如果 LLM 判断无语义匹配，跳过评分
    if result.get("match") is False:
        print(f"      [SKIP] ocr_text_only: 句子与标注无语义匹配（match=false）")
        return None, None, raw_json
    text_score = _snap(result.get("video_ocr_text"), {0.0, 0.5, 1.0})
    corr_score = _snap(result.get("video_ocr_correlation"), {0.0, 0.5, 1.0})
    return text_score, corr_score, raw_json

def _evaluate_temporal_block(
        user_input: str, response: str, reference: str,
        all_segments: list[Path], model: str,
    ) -> tuple[float | None, str]:
        """时序逻辑块：纯文本版，不再上传视频片段
        先判断问题是否需要多帧回答，再进行评分
        返回 (score, raw_json)"""
        print(f"      [EVAL] temporal_logic ...")
        system, prompt = _build_temporal_classify_and_score_prompt(user_input, response, reference)
        for retry in range(2):
            try:
                api_resp = _call_text_model(system, prompt, model, step="temporal_logic")
                result = parse_eval_response(api_resp)
                if "error" not in result or retry == 1:
                    break
                print(f"      [WARN] temporal_logic 返回异常，重试...")
            except Exception:
                if retry == 1:
                    raise
                print(f"      [WARN] temporal_logic 请求异常，重试...")
                continue
        else:
            result = {"error": "temporal_logic 重试后仍失败"}
        try:
            raw_json = json.dumps(result, ensure_ascii=False)
            needs_temporal = result.get("needs_temporal")
            if needs_temporal is True:
                return _snap(result.get("temporal_logic"), {0.0, 0.4, 0.7, 1.0}), raw_json
            else:
                print(f"      [SKIP] temporal_logic: 问题不需要时序理解")
                return None, raw_json
        except Exception as e:
            err = json.dumps({"error": str(e)}, ensure_ascii=False)
            print(f"    [WARN] temporal_logic 评估失败: {e}")
            return None, err


def _evaluate_refs_and_ocr_block(
        response: str,
        segment_map: dict[tuple[int, int, int], Path],
        model: str,
        ocr_reference: str = "",
        segments_by_index: dict[int, dict] | None = None,
        out_of_range_keys: set[tuple[int, int, int]] | None = None,
    ) -> tuple[float | None, float | None, float | None, float | None, str]:
    """视频引用+OCR块：对每个 [videoref] 顺序评估引用准确度；
    OCR 改为基于人工标注的纯文本评估（不需要视频输入）：
      1. response 无 [videoref] → OCR 为空
      2. ocr_reference 无有效内容 → OCR 为空
      3. 多段场景：逐个 [videoref] 与各 OCR 片段时间戳匹配 → 对每对匹配分别评分
      4. 未匹配到的 OCR 片段 → 回退：将该片段与 response 直接语义比对评分
      5. 子项在标注中不存在则为空
      6. 所有评分取均值
    返回 (ref_acc, ocr_txt, ocr_corr, ocr_overall, raw_combined)"""
    if out_of_range_keys is None:
        out_of_range_keys = set()
    if segments_by_index is None:
        segments_by_index = {}
    response_refs = parse_video_refs(response)
    if not response_refs:
        return None, None, None, None, ""

        # pandas NaN 是 float 类型，不能 .strip()
    if not isinstance(ocr_reference, str):
        ocr_reference = ""
    has_ocr_ref = bool(ocr_reference and ocr_reference.strip())
    if not has_ocr_ref:
        print(f"      [SKIP] OCR: ocr_reference 为空，跳过 OCR 评分")

    ref_sentences = _extract_preceding_sentences(response)
    seen: set[tuple[int, int, int]] = set()
    unique_pairs: list[tuple[VideoRef, str]] = []
    for ref, sentence in ref_sentences:
        key = (ref.video_index, ref.start_sec, ref.end_sec)
        if key not in seen:
            seen.add(key)
            unique_pairs.append((ref, sentence))

    ref_acc_scores: list[float] = []
    ocr_text_scores: list[float] = []
    ocr_corr_scores: list[float] = []

    MAX_OFFSET = 30
    raw_jsons: list[str] = []

    # 第一步：处理无需API调用的跳过片段，收集需要API调用的任务
    api_tasks: list[tuple[VideoRef, str, tuple[int, int, int], Path]] = []
    for ref, sentence in unique_pairs:
        seg_key = (ref.video_index, ref.start_sec, ref.end_sec)
        seg_path = segment_map.get(seg_key)
        # 超出视频时长 → ref=0, OCR空
        if seg_key in out_of_range_keys:
            print(f"      [SKIP] [{ref.video_index}:{ref.start_sec}-{ref.end_sec}] 超出视频时长，引用准确度=0，OCR跳过")
            ref_acc_scores.append(0.0)
            raw_jsons.append(json.dumps({"skip": "out_of_range", "key": list(seg_key)}, ensure_ascii=False))
            continue
        if not seg_path or not sentence:
            continue
        if ref.start_sec > MAX_OFFSET or ref.end_sec > MAX_OFFSET:
            print(f"      [SKIP] 偏移量超限 ({ref.start_sec}-{ref.end_sec} > {MAX_OFFSET}s)，引用准确度=0，OCR跳过")
            ref_acc_scores.append(0.0)
            raw_jsons.append(json.dumps({"skip": "max_offset", "start": ref.start_sec, "end": ref.end_sec}, ensure_ascii=False))
            continue
        api_tasks.append((ref, sentence, seg_key, seg_path))

    # 第二步：多个片段同时并发API调用（每个片段内部ref和OCR也并发）
    if api_tasks:
        # ref 池 — VL 模型调用，受 VL_SEMAPHORE 约束
        ref_futures: dict[concurrent.futures.Future, tuple[VideoRef, str]] = {}
        # OCR 池 — 纯文本调用，无需 VL semaphore
        ocr_futures: dict[concurrent.futures.Future, tuple[VideoRef, str]] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ref_pool, \
             concurrent.futures.ThreadPoolExecutor(max_workers=3) as ocr_pool:

            for ref, sentence, seg_key, seg_path in api_tasks:
                fut_ref = ref_pool.submit(_eval_ref_accuracy_for_clip, sentence, seg_path, model)
                ref_futures[fut_ref] = (ref, sentence)

                if has_ocr_ref:
                    fut_ocr = ocr_pool.submit(_eval_ocr_text_only, sentence, ocr_reference, model)
                    ocr_futures[fut_ocr] = (ref, sentence)

            # 收集 ref 结果
            for fut in concurrent.futures.as_completed(ref_futures):
                ref, sentence = ref_futures[fut]
                try:
                    acc, acc_raw = fut.result()
                except Exception as e:
                    print(f"      [ERROR] ref [{ref.video_index}:{ref.start_sec}-{ref.end_sec}] 失败: {e}")
                    raw_jsons.append(json.dumps({"error": str(e)}, ensure_ascii=False))
                    continue
                raw_jsons.append(acc_raw)
                if acc is not None:
                    ref_acc_scores.append(acc)

            # 收集 OCR 结果
            if ocr_futures:
                for fut in concurrent.futures.as_completed(ocr_futures):
                    ref, sentence = ocr_futures[fut]
                    try:
                        txt, corr, ocr_raw = fut.result()
                    except Exception as e:
                        print(f"      [ERROR] OCR [{ref.video_index}:{ref.start_sec}-{ref.end_sec}] 失败: {e}")
                        raw_jsons.append(json.dumps({"error": str(e)}, ensure_ascii=False))
                        continue
                    raw_jsons.append(ocr_raw)
                    if txt is not None and corr is not None:
                        ocr_text_scores.append(txt)
                        ocr_corr_scores.append(corr)


    ref_acc = round(sum(ref_acc_scores) / len(ref_acc_scores), 4) if ref_acc_scores else None

    ocr_txt = round(sum(ocr_text_scores) / len(ocr_text_scores), 4) if ocr_text_scores else None
    ocr_corr = round(sum(ocr_corr_scores) / len(ocr_corr_scores), 4) if ocr_corr_scores else None
    ocr_overall = round((ocr_txt + ocr_corr) / 2, 4) if ocr_txt is not None and ocr_corr is not None else ocr_txt
    raw_combined = "|".join(raw_jsons) if raw_jsons else ""
    return ref_acc, ocr_txt, ocr_corr, ocr_overall, raw_combined


def _evaluate_cross_modal_block(
        user_input: str, response: str, reference: str,
        all_segments: list[Path], model: str,
    ) -> tuple[float | None, str]:
        """跨模态块：文本版，使用回答中[videoref]前一句话评估
        先判断是否可回答，再评分
        返回 (score, raw_json)"""
        print(f"      [EVAL] cross_modal...")
        # 前置条件：response 中无 [textref] 标记则直接跳过
        if not TEXTREF_PATTERN.search(response):
            print(f"      [SKIP] cross_modal: response 中无 [textref] 标记，直接为空")
            return None, json.dumps({"skip": "response 中无 [textref] 标记"}, ensure_ascii=False)
        # 提取所有 [videoref] 前一句话作为上下文
        ref_sentences = _extract_preceding_sentences(response)
        preceding_sentences = [s for _, s in ref_sentences if s.strip()]
        if not preceding_sentences:
            print(f"      [SKIP] cross_modal: response 中无有效 [videoref] 前一句话")
            return None, json.dumps({"skip": "无有效 [videoref] 前一句话"}, ensure_ascii=False)
        system, prompt = _build_cross_modal_classify_and_score_prompt(
            user_input, response, reference, preceding_sentences
        )
        for retry in range(2):
            try:
                api_resp = _call_text_model(system, prompt, model, step="cross_modal")
                result = parse_eval_response(api_resp)
                if "error" not in result or retry == 1:
                    break
                print(f"      [WARN] cross_modal 返回异常，重试...")
            except Exception:
                if retry == 1:
                    raise
                print(f"      [WARN] cross_modal 请求异常，重试...")
                continue
        else:
            result = {"error": "cross_modal 重试后仍失败"}
        try:
            raw_json = json.dumps(result, ensure_ascii=False)
            context_only = result.get("context_only")
            if context_only is True:
                print(f"      [SKIP] cross_modal: 仅凭视频标签上下文即可回答，无需跨模态")
                return None, raw_json
            else:
                return _snap(result.get("cross_modal"), {0.0, 0.5, 1.0}), raw_json
        except Exception as e:
            err = json.dumps({"error": str(e)}, ensure_ascii=False)
            print(f"    [WARN] cross_modal 评估失败: {e}")
            return None, err



def parse_eval_response(api_response: dict[str, Any]) -> dict[str, Any]:
    try:
        content = api_response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        return {"error": f"响应结构异常: {e}", "raw": str(api_response)[:500]}

    json_str = content.strip()
    if json_str.startswith("```"):
        lines = json_str.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        json_str = "\n".join(lines).strip()

    brace_start = json_str.find("{")
    brace_end = json_str.rfind("}")
    if brace_start >= 0 and brace_end > brace_start:
        json_str = json_str[brace_start:brace_end + 1]

    try:
        result = json.loads(json_str)
        return result if isinstance(result, dict) else {"error": "非对象", "raw": content[:500]}
    except json.JSONDecodeError as e:
        return {"error": f"JSON解析失败: {e}", "raw": content[:500]}


def extract_scores(eval_result: dict[str, Any]) -> tuple[DimensionScores, str]:
    scores = DimensionScores()
    raw_json = json.dumps(eval_result, ensure_ascii=False)

    if "error" in eval_result:
        scores.error = eval_result["error"]
        return scores, raw_json

    def clamp(v: Any, lo: float, hi: float) -> float | None:
        if v is None:
            return None
        try:
            return round(max(lo, min(hi, float(v))), 4)
        except (TypeError, ValueError):
            return None

    def snap(v: Any, allowed: set[float]) -> float | None:
        if v is None:
            return None
        try:
            return min(allowed, key=lambda x: abs(x - float(v)))
        except (TypeError, ValueError):
            return None

    scores.visual_element_f1 = clamp(eval_result.get("visual_element_f1"), 0.0, 1.0)
    scores.temporal_logic = snap(eval_result.get("temporal_logic"), {0.0, 0.4, 0.7, 1.0})
    scores.video_reference_accuracy = snap(eval_result.get("video_reference_accuracy"), {0.0, 0.4, 0.7, 1.0})
    scores.video_ocr_text = snap(eval_result.get("video_ocr_text"), {0.0, 0.5, 1.0})
    scores.video_ocr_correlation = snap(eval_result.get("video_ocr_correlation"), {0.0, 0.5, 1.0})
    scores.cross_modal = snap(eval_result.get("cross_modal"), {0.0, 0.5, 1.0})

    if scores.video_ocr_text is not None and scores.video_ocr_correlation is not None:
        scores.video_ocr_overall = round((scores.video_ocr_text + scores.video_ocr_correlation) / 2, 4)
    elif scores.video_ocr_text is not None:
        scores.video_ocr_overall = scores.video_ocr_text

    return scores, raw_json


# ─────────────────────────────────────────────
# 7. 单条问答对评测（新规则）
# ─────────────────────────────────────────────
def evaluate_single_row(
    row: dict[str, Any],
    video_sources: dict[str, str],
    video_resolver: VideoResolver,
    videos_dir: Path,
    model: str,
) -> DimensionScores:
    """按新规则分维度评估一个问答对。

    各维度规则：
    - visual_element_f1: 纯文本，无需视频
    - temporal_logic: 纯文本评估，先判断问题是否需要多帧回答，再对时序逻辑评分
    - video_reference_accuracy: 取response中[videoref:seg_idx:offset-start_offset-end]前一句话+片段，相关性评分
    - video_ocr: 纯文本，基于人工标注
    - cross_modal: 纯文本评估，使用[videoref]前一句话作为上下文，判断是否可回答，不能则评分
    """
    user_input = str(row.get("user_input", "")).strip()
    response = str(row.get("response", "")).strip()
    reference = str(row.get("reference", "")).strip()

    scores = DimensionScores(user_input=user_input, response=response, reference=reference)

    if not user_input:
        scores.error = "user_input 为空"
        return scores

    # ===== 新增：从 CSV 的 video_refs 列解析片段索引映射 =====
    video_refs_raw = row.get("video_refs", "")
    segments_by_index: dict[int, dict] = {}
    if video_refs_raw and str(video_refs_raw).strip():
        try:
            refs_list = json.loads(video_refs_raw) if isinstance(video_refs_raw, str) else video_refs_raw
            for position, seg in enumerate(refs_list, start=1):
                segments_by_index[position] = seg
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 解析视频引用
    response_refs = parse_video_refs(response)
    all_refs = response_refs + parse_video_refs(reference)

    # 去重（segment_index, offset_start, offset_end）
    unique_all = list(set((r.video_index, r.start_sec, r.end_sec) for r in all_refs))
    segment_map: dict[tuple[int, int, int], Path] = {}
    all_segments: list[Path] = []
    download_ok = True
    out_of_range_keys: set[tuple[int, int, int]] = set()

    try:
        for seg_idx, offset_start, offset_end in unique_all:
            # 通过 segment_index 查找对应的视频片段信息
            segment = segments_by_index.get(seg_idx)
            if not segment:
                print(f"    [WARN] video_refs 中未找到 segment_index={seg_idx}，跳过")
                continue

            # 计算实际时间 = segment 起点 + 偏移量
            base_start = segment.get("segment_start_time", 0) or 0
            actual_start = int(base_start) + offset_start
            actual_end = int(base_start) + offset_end

            # 从 segment 中获取 video_id 并查找视频源
            video_id = str(segment.get("video_id", ""))
            source = video_sources.get(video_id)
            if source:
                video_path = ensure_video_downloaded(video_id, source, videos_dir / "raw")
            else:
                video_path = video_resolver.resolve(video_id)
                if video_path is None:
                    print(f"    [WARN] 本地未找到 {video_id}.mp4，跳过")
                    continue
            seg_path = cut_video_segment(video_path, actual_start, actual_end, videos_dir / "segments")
            ref_key = (seg_idx, offset_start, offset_end)
            if seg_path is None:
                out_of_range_keys.add(ref_key)
                continue
            segment_map[ref_key] = seg_path
            all_segments.append(seg_path)
    except Exception as e:
        download_ok = False
        scores.error = f"视频下载/切割失败: {e}"

    has_video = download_ok and bool(all_segments)
    print(f"      [PARALLEL] 5个维度并行评分（时序/跨模态为文本评估）...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_f1 = ex.submit(_eval_visual_element_f1, user_input, response, reference, model)
        fut_refs_ocr = ex.submit(
            _evaluate_refs_and_ocr_block, response, segment_map, model,
            row.get("ocr_reference", ""), segments_by_index, out_of_range_keys
        )

        # 时序逻辑和跨模态改为文本评估，不再依赖视频
        fut_temporal = ex.submit(
            _evaluate_temporal_block, user_input, response, reference, all_segments, model
        )
        fut_cross = ex.submit(
            _evaluate_cross_modal_block, user_input, response, reference, all_segments, model
        )

        f1_score, _ = fut_f1.result()
        scores.visual_element_f1 = f1_score
        ref_acc, ocr_txt, ocr_corr, ocr_overall, _ = fut_refs_ocr.result()
        scores.video_reference_accuracy = ref_acc
        scores.video_ocr_text = ocr_txt
        scores.video_ocr_correlation = ocr_corr
        scores.video_ocr_overall = ocr_overall
        temp_score, _ = fut_temporal.result()
        scores.temporal_logic = temp_score
        cross_score, _ = fut_cross.result()
        scores.cross_modal = cross_score

    # 全部视频片段都超界 → ref_acc 记为 0（对应视频引用准确度），其余视频维度保持 None
    if out_of_range_keys and not has_video and scores.video_reference_accuracy is None:
        scores.video_reference_accuracy = 0.0
        print(f"      [RESULT] 所有视频片段均超出时长，video_reference_accuracy=0.0")

    return scores


# ─────────────────────────────────────────────
# 8. 辅助函数
# ─────────────────────────────────────────────
def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"YAML 不存在: {path}")
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return d if isinstance(d, dict) else {}


# ─────────────────────────────────────────────
# 9. 主流程
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="视频问答多维度评分")
    parser.add_argument("--config-csv", required=True,
                        help="CSV 含 输入地址,输出地址 两列")
    parser.add_argument("--dataset-yaml", required=True,
                        help="数据集 pipeline YAML（含 video 配置段）")
    parser.add_argument("--video-root", action="append", default=[],
                        help="本地视频根目录，可重复传入")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_csv = Path(args.config_csv)
    dataset_yaml_path = Path(args.dataset_yaml)

    ds_config = load_yaml(dataset_yaml_path)
    video_cfg = ds_config.get("video", {}) or {}
    stage3_cfg = ds_config.get("stage3_evaluate", {}) or {}
    raw_sources = video_cfg.get("sources", {}) or {}
    model = str(stage3_cfg.get("model") or video_cfg.get("model") or "Qwen/Qwen3-VL-30B-A3B-Instruct")

    video_sources: dict[str, str] = {str(k).strip(): str(v).strip() for k, v in raw_sources.items()}
    configured_roots = stage3_cfg.get("video_roots", []) or []
    if isinstance(configured_roots, str):
        configured_roots = [configured_roots]
    raw_roots = [*args.video_root, *(str(root) for root in configured_roots)]
    env_roots = os.getenv("CITATION_VIDEO_ROOTS", "")
    if env_roots.strip():
        raw_roots.extend(root for root in env_roots.split(os.pathsep) if root.strip())
    video_roots: list[Path] = []
    for raw_root in raw_roots:
        root = Path(str(raw_root).strip())
        if not root.is_absolute():
            root = (dataset_yaml_path.parent / root).resolve()
        video_roots.append(root)
    video_roots.append(Path.cwd())
    video_resolver = VideoResolver(video_roots)

    # 检查环境
    try:
        api_key = _get_api_key()
    except RuntimeError as e:
        print(f"[FATAL] {e}")
        return 1
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("[FATAL] 未安装 ffmpeg: https://ffmpeg.org/")
        return 1

    if not config_csv.exists():
        print(f"[FATAL] 配置文件不存在: {config_csv}")
        return 1
    cfg_df = pd.read_csv(config_csv, encoding="utf-8-sig")
    if not {"输入地址", "输出地址"}.issubset(cfg_df.columns):
        print("[FATAL] config CSV 缺少 输入地址/输出地址 列")
        return 1

    print(f"\n{'='*60}")
    print(f"  视频问答评分引擎")
    print(f"  模型: {model}")
    print(f"  视频源数: {len(video_sources)}")
    print(f"  本地视频目录: {', '.join(str(root) for root in video_roots)}")
    print(f"  评分任务数: {len(cfg_df)}")
    print(f"{'='*60}")

    for idx, task_row in cfg_df.iterrows():
        src = Path(str(task_row["输入地址"]).strip())
        dst = Path(str(task_row["输出地址"]).strip())
        print(f"\n[{idx + 1}/{len(cfg_df)}] {src.name} -> {dst.name}")

        if not src.exists():
            print(f"  [WARN] 源文件不存在: {src}")
            continue

        src_df = pd.read_csv(src, encoding="utf-8-sig")
        if src_df.empty:
            print(f"  [WARN] CSV 为空")
            continue
        print(f"  共 {len(src_df)} 条问答")

        # videos 目录在 dataset_root 下
        dataset_root = dst.parent.parent.parent
        videos_dir = dataset_root / str(video_cfg.get("download_dir", "videos"))

        checkpoint = dataframe_checkpoint(
            input_path=src,
            output_path=dst,
            stage="stage3_video_qa",
            frame=src_df,
            config={
                "model": model,
                "video_sources": video_sources,
                "video_roots": [str(root) for root in video_roots],
                "download_dir": str(video_cfg.get("download_dir", "videos")),
                "api_key_fingerprint": fingerprint(api_key),
            },
        )
        completed = checkpoint.completed_results()
        results: dict[int, dict[str, Any]] = {}

        def write_partial_output() -> None:
            partial_rows: list[dict[str, Any]] = []
            for row_idx, source_row in src_df.iterrows():
                base = source_row.to_dict()
                base.update(results.get(int(row_idx), {}))
                partial_rows.append(base)
            write_dataframe_atomic(pd.DataFrame(partial_rows), dst)

        write_partial_output()
        for ri, row in src_df.iterrows():
            saved = completed.get(int(ri))
            if isinstance(saved, dict) and isinstance(saved.get("scores"), dict):
                results[int(ri)] = dict(saved["scores"])
                print(f"    [{ri + 1}/{len(src_df)}] restored from checkpoint")
                continue
            q = str(row.get("user_input", ""))[:50]
            print(f"    [{ri + 1}/{len(src_df)}] {q}...")
            checkpoint.mark_running([int(ri)])
            try:
                s = evaluate_single_row(
                    row.to_dict(), video_sources, video_resolver, videos_dir, model
                )
            except Exception as exc:
                checkpoint.record(
                    int(ri),
                    "failed",
                    {"scores": {}, "error": f"{type(exc).__name__}: {exc}"},
                )
                results[int(ri)] = {"stage3_error": f"{type(exc).__name__}: {exc}"}
                write_partial_output()
                raise
            score_values = {
                "visual_element_f1": s.visual_element_f1,
                "temporal_logic": s.temporal_logic,
                "video_reference_accuracy": s.video_reference_accuracy,
                "video_ocr_text": s.video_ocr_text,
                "video_ocr_correlation": s.video_ocr_correlation,
                "video_ocr_overall": s.video_ocr_overall,
                "cross_modal": s.cross_modal,
                "stage3_error": s.error,
            }
            results[int(ri)] = score_values
            checkpoint.record(
                int(ri),
                "failed" if s.error else "success",
                {"scores": score_values, "error": s.error},
            )
            write_partial_output()
            if s.error and not s.visual_element_f1:
                print(f"      [ERROR] {s.error}")
            else:
                print(f"      [OK] F1={s.visual_element_f1} "
                      f"时序={s.temporal_logic} "
                      f"引用={s.video_reference_accuracy} "
                      f"OCR={s.video_ocr_overall} "
                      f"跨模态={s.cross_modal}")

        out_rows: list[dict[str, Any]] = []
        for ri, orig_row in src_df.iterrows():
            r = results[int(ri)]
            base = orig_row.to_dict()
            base.update(r)
            out_rows.append(base)

        out_df = pd.DataFrame(out_rows)
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_dataframe_atomic(out_df, dst)
        print(f"  [OK] 输出: {dst}")

    print(f"\n{'='*60}")
    print(f"  视频问答评分完成")
    print(f"{'='*60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
