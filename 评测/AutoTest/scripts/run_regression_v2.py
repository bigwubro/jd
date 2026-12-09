#!/usr/bin/env python3
"""One-click orchestration for multi-dataset RAG regression pipeline.

Pipeline stages:
1) answer_with_context_RAG_v2.py (2.0 eval-runs API answers + trace payload)
2) batch_test_siliconflow_qa.py (SiliconFlow direct-answer baselines)
3) evaluate_citation_quality.py (video/text citation scoring)
4) generate_report.py (charts + markdown report)
"""

from __future__ import annotations

import argparse
import codecs
import datetime as dt
import hashlib
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv

# 新增：导入汇总函数
from csv_test_files import process_summary, SCORES_DIR_KEYWORDS

MIXED_FILE_PATTERN = re.compile(r"^混合(?P<round>\d+)\.csv$")
REQUIRED_COLUMNS = [
    "user_input",
    "response",
    "reference",
]
# Keep structured retrieval/citation evidence in score files for audit and
# re-scoring. The very large raw dialogue Trace remains in the Stage 1 source.
STAGE3_PAYLOAD_COLUMNS = ["context"]
RAGAS_STAGE3_METRICS = {
    "answer_correctness",
    "context_precision",
    "evidence_consistency",
    "all_citation_completeness",
    "question_coverage",
    "requirement_alignment",
    "answer_professionalism",
}
STAGE3_METRIC_GROUPS = {
    "context_metrics": (
        "context_precision",
    ),
    "reliability_metrics": (
        "evidence_consistency",
        "all_citation_completeness",
    ),
    "relevance_metrics": (
        "question_coverage",
        "requirement_alignment",
    ),
    "professionalism_metrics": (
        "answer_professionalism",
    ),
}

_ACTIVE_RUNTIME_LOG: Path | None = None
_ACTIVE_ERROR_LOG: Path | None = None
_LOG_WRITE_LOCK = threading.Lock()


class _LogTee:
    """Keep normal console output while also writing it to the active run logs."""

    def __init__(self, console: Any, *, errors: bool = False) -> None:
        self._console = console
        self._errors = errors

    @property
    def encoding(self) -> str:
        return getattr(self._console, "encoding", None) or "utf-8"

    def write(self, value: str) -> int:
        if not value:
            return 0
        written = self._console.write(value)
        self._console.flush()
        runtime_path = _ACTIVE_RUNTIME_LOG
        error_path = _ACTIVE_ERROR_LOG if self._errors else None
        with _LOG_WRITE_LOCK:
            if runtime_path is not None:
                with runtime_path.open("a", encoding="utf-8", errors="replace") as stream:
                    stream.write(value)
            if error_path is not None:
                with error_path.open("a", encoding="utf-8", errors="replace") as stream:
                    stream.write(value)
        return written if written is not None else len(value)

    def flush(self) -> None:
        self._console.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._console, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._console.fileno()

    def writable(self) -> bool:
        return True


@dataclass
class SelectedRecord:
    user_input: str
    trace_id: str
    round_id: int
    answer_correctness: float | None
    citation_score: float | None
    retrieved_contexts: str
    reference_contexts: str
    response: str
    reference: str
    all_round_scores: list[float]
    all_round_citation_scores: list[float]


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _to_score(value: Any) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
        if pd.isna(f):
            return None
        return f
    except Exception:
        return None


def _resolve_answer_correctness_column(df: pd.DataFrame) -> str | None:
    """Prefer conclusion correctness for the historical regression score."""
    base_column = "answer_correctness"
    if base_column in df.columns:
        base_scores = pd.to_numeric(df[base_column], errors="coerce")
        if base_scores.notna().any():
            return base_column

    mode_columns = [
        str(column)
        for column in df.columns
        if re.fullmatch(r"answer_correctness\(mode=.+\)", str(column))
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]
    if not mode_columns:
        return base_column if base_column in df.columns else None

    conclusion_column = "answer_correctness(mode=conclusion)"
    if conclusion_column in mode_columns:
        return conclusion_column

    score_points_column = "answer_correctness(mode=score_points)"
    if score_points_column in mode_columns:
        return score_points_column
    return mode_columns[0]


def _drop_stage3_payload_columns(output_paths: set[Path]) -> None:
    for output_path in sorted(output_paths, key=str):
        if not output_path.exists():
            continue
        df = pd.read_csv(output_path, encoding="utf-8-sig")
        columns_to_drop = [column for column in STAGE3_PAYLOAD_COLUMNS if column in df.columns]
        if not columns_to_drop:
            continue
        df.drop(columns=columns_to_drop).to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[INFO] Stage3 输出已移除列: {output_path} ({', '.join(columns_to_drop)})")


def _merge_existing_stage3_columns(
    source_path: Path,
    output_path: Path,
    merged_input_path: Path,
) -> Path:
    """Use fresh upstream rows while carrying forward prior Stage3-only columns."""
    if not output_path.exists() or source_path.resolve() == output_path.resolve():
        return source_path

    source = pd.read_csv(source_path, encoding="utf-8-sig", dtype=object)
    previous = pd.read_csv(output_path, encoding="utf-8-sig", dtype=object)
    if "user_input" not in source.columns or "user_input" not in previous.columns:
        print(f"[WARN] 无法按 user_input 合并旧 Stage3 列，继续使用上游文件: {output_path}")
        return source_path

    preserved_columns = [column for column in previous.columns if column not in source.columns]
    if not preserved_columns:
        return source_path

    key_columns = ["user_input"]
    if "question_id" in source.columns and "question_id" in previous.columns:
        key_columns.insert(0, "question_id")

    def occurrence_keys(frame: pd.DataFrame) -> list[tuple[str, ...]]:
        seen: dict[tuple[str, ...], int] = {}
        keys: list[tuple[str, ...]] = []
        for values in frame[key_columns].itertuples(index=False, name=None):
            base = tuple("" if pd.isna(value) else str(value) for value in values)
            occurrence = seen.get(base, 0)
            seen[base] = occurrence + 1
            keys.append((*base, str(occurrence)))
        return keys

    previous_rows = {
        key: index for index, key in enumerate(occurrence_keys(previous))
    }
    source_keys = occurrence_keys(source)
    matched_rows = 0
    for column in preserved_columns:
        old_values = previous[column].tolist()
        merged_values = []
        for key in source_keys:
            old_index = previous_rows.get(key)
            merged_values.append(old_values[old_index] if old_index is not None else None)
            if old_index is not None:
                matched_rows += 1
        source[column] = merged_values

    if matched_rows == 0:
        print(f"[WARN] 旧 Stage3 文件没有与上游文件匹配的行，未继承旧列: {output_path}")
        return source_path

    merged_input_path.parent.mkdir(parents=True, exist_ok=True)
    source.to_csv(merged_input_path, index=False, encoding="utf-8-sig")
    print(
        f"[INFO] Stage3 输入继承旧评分列: {output_path} "
        f"({len(preserved_columns)} 列，匹配 {matched_rows} 个列值)"
    )
    return merged_input_path


def _discover_dataset_dirs(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        raise FileNotFoundError(f"回归目录不存在: {run_dir}")

    def _is_dataset_dir(path: Path) -> bool:
        return (
            (path / "evaluation_data" / "scores").exists()
            or (path / "半导体人工AI评估").exists()
        )

    children = [p for p in run_dir.iterdir() if p.is_dir()]
    dataset_dirs = [p for p in children if _is_dataset_dir(p)]

    if not dataset_dirs and _is_dataset_dir(run_dir):
        dataset_dirs = [run_dir]

    return sorted(dataset_dirs, key=lambda p: p.name)


def _find_scores_dir(dataset_dir: Path) -> Path:
    candidates = [
        dataset_dir / "evaluation_data" / "scores",
        dataset_dir / "半导体人工AI评估",
        dataset_dir / "evaluation_data",
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    raise FileNotFoundError(f"未找到评分目录: {dataset_dir}")


def _analysis_dir(dataset_dir: Path, scores_dir: Path) -> Path:
    evaluation_data_dir = dataset_dir / "evaluation_data"
    if evaluation_data_dir.exists() and evaluation_data_dir.is_dir():
        out = evaluation_data_dir / "analysis"
    else:
        out = dataset_dir / "evaluation_data" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    return out

def _discover_mixed_round_files(scores_dir: Path) -> list[tuple[int, Path]]:
    """查找所有混合N.csv文件并提取轮次号"""
    mixed_files = []
    for file in scores_dir.glob("混合*.csv"):
        match = MIXED_FILE_PATTERN.match(file.name)
        if match:
            round_id = int(match.group("round"))
            mixed_files.append((round_id, file))
    return sorted(mixed_files, key=lambda x: x[0])
# ========== 从csv_test_files.py迁移的核心常量和函数 ==========
SCORE_DELTA_THRESHOLD = 0.3  # 和csv_test_files保持一致
FIXED_QUESTION_COL = "user_input"  # 新增：补充缺失的常量
FIXED_SCORE_COL = "answer_correctness"  # 新增：补充缺失的常量

def calculate_final_score(scores):
    """仅用于混合得分计算，不影响错题分析逻辑"""
    valid_scores = [float(s) for s in scores if pd.notna(s)]
    if not valid_scores:
        return None
    if len(valid_scores) == 1:
        return round(valid_scores[0], 4)
    
    max_s, min_s = max(valid_scores), min(valid_scores)
    if max_s - min_s < SCORE_DELTA_THRESHOLD:
        return round(sum(valid_scores)/len(valid_scores), 4)
    
    mean = sum(valid_scores)/len(valid_scores)
    above = [s for s in valid_scores if s > mean]
    below = [s for s in valid_scores if s < mean]
    
    filtered = below if len(above) < len(below) else above
    if len(above) == len(below):
        dist_above = sum(abs(s-mean) for s in above)
        dist_below = sum(abs(s-mean) for s in below)
        filtered = above if dist_above < dist_below else below
    
    return round(sum(filtered)/len(filtered) if len(filtered)>1 else mean, 4)

def find_mixed_csvs_recursive(scores_dir: Path) -> list[Path]:
    """递归查找scores目录下所有符合规则的混合CSV文件"""
    mixed_csvs = []
    for root, _, files in os.walk(scores_dir):
        for file in files:
            if MIXED_FILE_PATTERN.match(file):
                mixed_csvs.append(Path(root) / file)
    return sorted(mixed_csvs)

def load_mixed_csv(csv_path: Path) -> pd.DataFrame | None:
    """加载混合CSV并标准化格式"""
    try: df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except Exception as e:
        print(f"      [WARN] 读取CSV失败 {csv_path}: {e}")
        return None
    
    if FIXED_QUESTION_COL not in df.columns or FIXED_SCORE_COL not in df.columns:
        print(f"      [WARN] CSV缺少固定列 {csv_path}: 需要[{FIXED_QUESTION_COL}, {FIXED_SCORE_COL}]")
        return None
    
    df = df[[FIXED_QUESTION_COL, FIXED_SCORE_COL]].copy()
    # 标准化问题文本
    df[FIXED_QUESTION_COL] = df[FIXED_QUESTION_COL].astype(str)\
        .str.strip()\
        .str.replace(r'\s+', '', regex=True)\
        .str.replace('，', ',')\
        .str.replace('。', '.')\
        .str.replace('？', '?')
    df [FIXED_QUESTION_COL] = df[FIXED_QUESTION_COL].str.strip()
    df = df[df[FIXED_QUESTION_COL] != ""]
    
    # 标准化分数
    df [FIXED_SCORE_COL] = pd.to_numeric(df[FIXED_SCORE_COL], errors="coerce")
    df = df.dropna(subset=[FIXED_SCORE_COL])
    
    return df
# ========== 迁移结束 ==========


def _validate_columns(df: pd.DataFrame, csv_path: Path) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} 缺少列: {missing}")


def _choose_normal_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """仅修改得分计算逻辑，保留原有返回单条记录的接口，不影响错题分析"""
    if not records:
        raise ValueError("records 为空")

    # 过滤掉 None 分数，防止 float(None) 报错
    valid_records = [r for r in records if r["answer_correctness"] is not None]
    if not valid_records:
        selected = records[0]
        selected["answer_correctness"] = None
        return selected

    # 只使用有效分数计算
    scores = [float(r["answer_correctness"]) for r in valid_records]
    final_score = calculate_final_score(scores) or scores[0]

    # 找到最接近最终得分的记录
    min_diff = float('inf')
    selected = valid_records[0]
    for r in valid_records:
        diff = abs(float(r["answer_correctness"]) - final_score)
        if diff < min_diff:
            min_diff = diff
            selected = r

    selected["answer_correctness"] = final_score
    return selected


def _load_selected_mixed_scores(scores_dir: Path) -> dict[str, SelectedRecord]:
    mixed_rounds = _discover_mixed_round_files(scores_dir)
    if not mixed_rounds:
        raise FileNotFoundError(f"未找到混合评分文件(混合N.csv): {scores_dir}")

    per_question: dict[str, list[dict[str, Any]]] = {}

    for round_id, csv_path in mixed_rounds:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        _validate_columns(df, csv_path)
        score_column = _resolve_answer_correctness_column(df)

        for row_idx, row in df.iterrows():
            user_input = _to_text(row.get("user_input")).strip()
            if not user_input:
                continue

            # ===================== 【你要的唯一修改】 =====================
            # 读取 response 和原始分数
            response_text = _to_text(row.get("response")).strip()
            score = _to_score(row.get(score_column)) if score_column else None
            citation_score = _to_score(row.get("citation_score"))
            
            # 只要 response 为空，分数强制变成空（不删除、不跳过，只置空）
            if not response_text:
                score = None
                row["answer_correctness"] = None
            # =============================================================

            rec = {
                "round_id": round_id,
                "row_idx": int(row_idx),
                "user_input": user_input,
                "trace_id": _to_text(row.get("trace_id")).strip(),
                "retrieved_contexts": _to_text(row.get("retrieved_contexts")),
                "reference_contexts": _to_text(row.get("reference_contexts")),
                "response": _to_text(row.get("response")),
                "reference": _to_text(row.get("reference")),
                "answer_correctness": score,  # 这里直接用处理后的 score
                "citation_score": citation_score,
                "video_citation_score": _to_score(row.get("video_citation_score")),
                "text_citation_score": _to_score(row.get("text_citation_score")),
                "image_citation_score": _to_score(row.get("image_citation_score")),
                "citation_eval_details": _to_text(row.get("citation_eval_details")),
            }
            per_question.setdefault(user_input, []).append(rec)

    selected: dict[str, SelectedRecord] = {}
    for user_input, records in per_question.items():
        records_sorted = sorted(records, key=lambda r: (int(r["round_id"]), int(r["row_idx"])))
        chosen = _choose_normal_record(records_sorted)

        all_round_scores = [float(r["answer_correctness"]) for r in records_sorted if r["answer_correctness"] is not None]
        final_score = calculate_final_score(all_round_scores) if all_round_scores else None
        all_round_citation_scores = [float(r["citation_score"]) for r in records_sorted if r.get("citation_score") is not None]
        final_citation_score = calculate_final_score(all_round_citation_scores) if all_round_citation_scores else None

        selected[user_input] = SelectedRecord(
            user_input=user_input,
            trace_id=_to_text(chosen["trace_id"]),
            round_id=int(chosen["round_id"]),
            answer_correctness=final_score,
            citation_score=final_citation_score,
            retrieved_contexts=_to_text(chosen["retrieved_contexts"]),
            reference_contexts=_to_text(chosen["reference_contexts"]),
            response=_to_text(chosen["response"]),
            reference=_to_text(chosen["reference"]),
            all_round_scores=all_round_scores,
            all_round_citation_scores=all_round_citation_scores,
        )

    return selected


def _get_error_type(all_round_scores: list[float], threshold: float = 0.3) -> str:
    all_wrong = all(s < threshold for s in all_round_scores)
    return "确定性错题" if all_wrong else "概率性错题"


def _write_answer_low_score_csv(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord] | None,
    output_csv: Path,
    threshold: float = 0.3,
) -> None:
    rows = []
    for rec in selected_new.values():
        if rec.answer_correctness is not None and rec.answer_correctness < threshold:
            error_type = _get_error_type(
                rec.all_round_scores,
                threshold=threshold,
            )
            old_rec = (
                selected_old.get(rec.user_input)
                if selected_old is not None
                else None
            )
            if selected_old is None:
                both_wrong = ""
            else:
                both_wrong = (
                    "是"
                    if (
                        old_rec
                        and old_rec.answer_correctness is not None
                        and old_rec.answer_correctness < threshold
                    )
                    else "否"
                )

            rows.append({
                "user_input": rec.user_input,
                "trace_id": rec.trace_id,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "错题类型": error_type,
                "两次都未答对": both_wrong,
                "各轮次回答正确性分数": ", ".join(
                    f"{s:.2f}" for s in rec.all_round_scores
                ),
            })

    out_df = pd.DataFrame(
        rows,
        columns=[
            "user_input",
            "trace_id",
            "retrieved_contexts",
            "reference_contexts",
            "response",
            "reference",
            "answer_correctness",
            "错题类型",
            "两次都未答对",
            "各轮次回答正确性分数",
        ],
    )
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["answer_correctness", "user_input"],
            ascending=[True, True],
        )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def _write_answer_review_csv(
    selected_new: dict[str, SelectedRecord],
    output_csv: Path,
    threshold: float = 0.5,
) -> None:
    """Export all questions below the review threshold, including wrong answers."""
    rows = []
    for rec in selected_new.values():
        if rec.answer_correctness is None or rec.answer_correctness >= threshold:
            continue
        rows.append(
            {
                "user_input": rec.user_input,
                "trace_id": rec.trace_id,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "复核标记": f"低于{threshold:.1f}，需复核",
                "各轮次回答正确性分数": ", ".join(
                    f"{score:.2f}" for score in rec.all_round_scores
                ),
            }
        )

    out_df = pd.DataFrame(
        rows,
        columns=[
            "user_input",
            "trace_id",
            "retrieved_contexts",
            "reference_contexts",
            "response",
            "reference",
            "answer_correctness",
            "复核标记",
            "各轮次回答正确性分数",
        ],
    )
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["answer_correctness", "user_input"],
            ascending=[True, True],
        )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def _write_citation_low_score_csv(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord] | None,
    output_csv: Path,
    threshold: float = 0.5,
) -> None:
    rows = []
    for rec in selected_new.values():
        if rec.citation_score is not None and rec.citation_score < threshold:
            error_type = _get_error_type(rec.all_round_citation_scores, threshold=threshold)
            old_rec = (
                selected_old.get(rec.user_input)
                if selected_old is not None
                else None
            )
            if selected_old is None:
                both_wrong = ""
            else:
                both_wrong = "是" if (
                    old_rec
                    and old_rec.citation_score is not None
                    and old_rec.citation_score < threshold
                ) else "否"

            rows.append({
                "user_input": rec.user_input,
                "trace_id": rec.trace_id,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "citation_score": rec.citation_score,
                "错题类型": error_type,
                "两次都未答对": both_wrong,
                "各轮次引用分数": ", ".join(f"{s:.2f}" for s in rec.all_round_citation_scores)
            })

    out_df = pd.DataFrame(
        rows,
        columns=[
            "user_input",
            "trace_id",
            "retrieved_contexts",
            "reference_contexts",
            "response",
            "reference",
            "answer_correctness",
            "citation_score",
            "错题类型",
            "两次都未答对",
            "各轮次引用分数",
        ],
    )
    if not out_df.empty:
        out_df = out_df.sort_values(by=["citation_score", "user_input"], ascending=[True, True])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def _build_change_rows(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord],
    *,
    delta_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int, int]:
    shared_questions = set(selected_new.keys()) & set(selected_old.keys())

    increase_rows: list[dict[str, Any]] = []
    decrease_rows: list[dict[str, Any]] = []

    up_old_low_count = 0
    down_drop_to_low_count = 0
    both_wrong_count = 0

    for q in sorted(shared_questions):
        n = selected_new[q]
        o = selected_old[q]

        new_score = n.answer_correctness
        old_score = o.answer_correctness

        # 情况1：新旧都没分 → 算两次答错
        if new_score is None and old_score is None:
            both_wrong_count += 1
            continue

        # 情况2：任意一个没分 → 无法对比，跳过
        if new_score is None or old_score is None:
            continue

        # 能走到这里 = 两个都是有效数字
        delta = new_score - old_score

        if new_score < 0.3 and old_score < 0.3:
            both_wrong_count += 1

        row = {
            "user_input": q,
            "new_trace_id": n.trace_id,
            "old_trace_id": o.trace_id,
            "score_delta": delta,
            "new_answer_correctness": new_score,
            "old_answer_correctness": old_score,
            "new_retrieved_contexts": n.retrieved_contexts,
            "old_retrieved_contexts": o.retrieved_contexts,
            "new_reference_contexts": n.reference_contexts,
            "old_reference_contexts": o.reference_contexts,
            "new_response": n.response,
            "old_response": o.response,
            "new_reference": n.reference,
            "old_reference": o.reference,
        }

        if delta > delta_threshold:
            increase_rows.append(row)
            if old_score < 0.3:
                up_old_low_count += 1
        elif delta < -delta_threshold:
            decrease_rows.append(row)
            if old_score >= 0.3 and new_score < 0.3:
                down_drop_to_low_count += 1

    increase_rows.sort(key=lambda r: float(r["score_delta"]), reverse=True)
    decrease_rows.sort(key=lambda r: float(r["score_delta"]))
    return increase_rows, decrease_rows, up_old_low_count, down_drop_to_low_count, both_wrong_count


def _write_change_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")


def _write_error_count_csv(
    answer_low_score_count: int,
    citation_low_score_count: int,
    up_score_delta_count: int,
    down_score_delta_count: int,
    both_wrong_count: int,
    old_run_label: str,
    delta_threshold: float,
    output_dir: Path
) -> None:
    stats_data = {
        "统计维度": [
            "回答正确性低分错题集总数",
            "引用低分错题集总数",
            f"对比{old_run_label}得分上升（差值>{delta_threshold:g}）",
            f"对比{old_run_label}得分下降（差值< -{delta_threshold:g}）",
            f"对比{old_run_label}两次都未答对"
        ],
        "数量": [
            answer_low_score_count,
            citation_low_score_count,
            up_score_delta_count,
            down_score_delta_count,
            both_wrong_count
        ]
    }
    output_file = output_dir / f"对比{old_run_label}错题变化数量.csv"
    pd.DataFrame(stats_data).to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 错题变化统计: {output_file}")


def _write_current_error_count_csv(
    *,
    answer_low_score_count: int,
    answer_review_count: int,
    citation_low_score_count: int,
    output_dir: Path,
) -> None:
    output_file = output_dir / "错题统计数量.csv"
    pd.DataFrame(
        {
            "统计维度": [
                "回答正确性低分错题集总数",
                "回答正确性低于0.5待复核题集总数",
                "引用低分错题集总数",
            ],
            "数量": [
                answer_low_score_count,
                answer_review_count,
                citation_low_score_count,
            ],
        }
    ).to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 当前回归错题统计: {output_file}")


def _map_old_datasets(new_datasets: list[Path], old_datasets: list[Path]) -> dict[str, Path | None]:
    old_by_name = {p.name: p for p in old_datasets}
    mapped: dict[str, Path | None] = {}

    for new_ds in new_datasets:
        mapped[new_ds.name] = old_by_name.get(new_ds.name)

    if len(new_datasets) == 1 and len(old_datasets) == 1:
        mapped[new_datasets[0].name] = old_datasets[0]

    return mapped


def _resolve_run_dir(root_dir: Path, run_ref: str) -> Path:
    ref = str(run_ref).strip()
    if not ref:
        raise ValueError("run 参数不能为空")

    p = Path(ref)
    if p.is_absolute():
        return p.resolve()

    rel_resolved = p.resolve()
    if rel_resolved.exists():
        return rel_resolved

    return (root_dir / p).resolve()

# ========== 关键修改1：重构analyze_runs为单数据集分析函数 ==========
def analyze_single_dataset(
    *,
    root_dir: Path,
    new_run_ref: str,
    old_run_ref: str | None,
    dataset_name: str,
    delta_threshold: float = 0.3,
) -> None:
    """统计当前回归错题；提供 old_run_ref 时额外生成跨回归对比。"""
    new_run_dir = _resolve_run_dir(root_dir, new_run_ref)

    new_datasets = _discover_dataset_dirs(new_run_dir)
    new_ds = next((p for p in new_datasets if p.name == dataset_name), None)
    if new_ds is None:
        print(f"[WARN] new run 中未找到数据集: {dataset_name}")
        return

    print(f"\n[DATASET] {new_ds.name}")
    new_scores_dir = _find_scores_dir(new_ds)
    out_dir = _analysis_dir(new_ds, new_scores_dir)

    try:
        selected_new = _load_selected_mixed_scores(new_scores_dir)
    except FileNotFoundError:
        print(f"[WARN] new run 缺少混合评分文件，跳过: {new_scores_dir}")
        return

    selected_old: dict[str, SelectedRecord] | None = None
    old_run_label: str | None = None
    if old_run_ref:
        old_run_dir = _resolve_run_dir(root_dir, old_run_ref)
        old_run_label = old_run_dir.name
        old_datasets = _discover_dataset_dirs(old_run_dir)
        old_ds = next(
            (p for p in old_datasets if p.name == dataset_name),
            None,
        )
        if old_ds is None and len(new_datasets) == 1 and len(old_datasets) == 1:
            old_ds = old_datasets[0]
            print(
                f"[WARN] old run 中未找到同名数据集 {dataset_name}，"
                f"新旧回归各只有一个数据集，按唯一数据集匹配: {old_ds.name}"
            )
        if old_ds is None:
            print(
                f"[WARN] old run 中未找到数据集: {dataset_name}; "
                "仅生成当前回归错题统计"
            )
        else:
            old_scores_dir = _find_scores_dir(old_ds)
            try:
                selected_old = _load_selected_mixed_scores(old_scores_dir)
            except FileNotFoundError:
                print(
                    f"[WARN] old run 缺少混合评分文件: {old_scores_dir}; "
                    "仅生成当前回归错题统计"
                )

    answer_low_score_count = sum(
        1
        for r in selected_new.values()
        if r.answer_correctness is not None and r.answer_correctness < 0.3
    )
    answer_review_count = sum(
        1
        for r in selected_new.values()
        if r.answer_correctness is not None and r.answer_correctness < 0.5
    )
    citation_low_score_count = sum(
        1
        for r in selected_new.values()
        if r.citation_score is not None and r.citation_score < 0.5
    )
    has_answer_scores = any(
        r.answer_correctness is not None for r in selected_new.values()
    )
    has_citation_scores = any(
        r.citation_score is not None for r in selected_new.values()
    )

    answer_low_score_csv = out_dir / "回答正确性低分错题集.csv"
    answer_review_csv = out_dir / "回答正确性低于0.5待复核题集.csv"
    citation_low_score_csv = out_dir / "引用低分错题集.csv"
    if has_answer_scores:
        _write_answer_low_score_csv(
            selected_new,
            selected_old,
            answer_low_score_csv,
        )
        _write_answer_review_csv(
            selected_new,
            answer_review_csv,
        )
    if has_citation_scores:
        _write_citation_low_score_csv(
            selected_new,
            selected_old,
            citation_low_score_csv,
        )

    _write_current_error_count_csv(
        answer_low_score_count=answer_low_score_count,
        answer_review_count=answer_review_count,
        citation_low_score_count=citation_low_score_count,
        output_dir=out_dir,
    )

    if has_answer_scores:
        print(f"[OK] 回答正确性低分错题集: {answer_low_score_csv}")
        print(f"[OK] 回答正确性低于0.5待复核题集: {answer_review_csv}")
    if has_citation_scores:
        print(f"[OK] 引用低分错题集: {citation_low_score_csv}")
    print(
        "[STAT] new_questions=%s, answer_low_score=%s, "
        "answer_review=%s, citation_low_score=%s"
        % (
            len(selected_new),
            answer_low_score_count,
            answer_review_count,
            citation_low_score_count,
        )
    )

    if selected_old is None or old_run_label is None:
        return

    up_rows, down_rows, up_old_low_count, down_drop_to_low_count, both_wrong_count = _build_change_rows(
        selected_new,
        selected_old,
        delta_threshold=delta_threshold,
    )

    up_csv = out_dir / f"对比{old_run_label}得分上升.csv"
    down_csv = out_dir / f"对比{old_run_label}得分下降.csv"

    _write_change_csv(up_rows, up_csv)
    _write_change_csv(down_rows, down_csv)

    _write_error_count_csv(
        answer_low_score_count=answer_low_score_count,
        citation_low_score_count=citation_low_score_count,
        up_score_delta_count=len(up_rows),
        down_score_delta_count=len(down_rows),
        both_wrong_count=both_wrong_count,
        old_run_label=old_run_label,
        delta_threshold=delta_threshold,
        output_dir=out_dir
    )

    print(f"[OK] 得分上升题集: {up_csv}")
    print(f"[OK] 得分下降题集: {down_csv}")
    print(
        "[COMPARE] old_questions=%s, overlap=%s, up=%s, down=%s, "
        "up_old_low=%s, down_drop_to_low=%s, both_wrong=%s"
        % (
            len(selected_old),
            len(set(selected_new.keys()) & set(selected_old.keys())),
            len(up_rows),
            len(down_rows),
            up_old_low_count,
            down_drop_to_low_count,
            both_wrong_count
        )
    )

# ========== 保留原analyze_runs函数（兼容原有逻辑） ==========
def analyze_runs(
    *,
    root_dir: Path,
    new_run_ref: str,
    old_run_ref: str,
    delta_threshold: float = 0.3,
) -> None:
    new_run_dir = _resolve_run_dir(root_dir, new_run_ref)
    old_run_dir = _resolve_run_dir(root_dir, old_run_ref)
    
    new_datasets = _discover_dataset_dirs(new_run_dir)
    if not new_datasets:
        raise FileNotFoundError(f"new run 下未发现测试集目录: {new_run_dir}")
    
    for new_ds in new_datasets:
        analyze_single_dataset(
            root_dir=root_dir,
            new_run_ref=new_run_ref,
            old_run_ref=old_run_ref,
            dataset_name=new_ds.name,
            delta_threshold=delta_threshold
        )


def _abs(base: Path, path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    s = str(path_str).strip()
    if not s:
        return None
    p = Path(s)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def _now_run_id() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _install_log_tee() -> None:
    if not isinstance(sys.stdout, _LogTee):
        sys.stdout = _LogTee(sys.stdout)
    if not isinstance(sys.stderr, _LogTee):
        sys.stderr = _LogTee(sys.stderr, errors=True)


def _start_dataset_logs(log_dir: Path, run_id: str, dataset_id: str) -> None:
    global _ACTIVE_RUNTIME_LOG, _ACTIVE_ERROR_LOG

    started_at = dt.datetime.now()
    stamp = started_at.strftime("%Y%m%d_%H%M%S_%f")
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id).strip("_.") or "run"
    safe_dataset_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("_.") or "dataset"
    log_stem = f"{safe_run_id}_{safe_dataset_id}_{stamp}"
    _ACTIVE_RUNTIME_LOG = log_dir / f"runtime_{log_stem}.log"
    _ACTIVE_ERROR_LOG = log_dir / f"errors_{log_stem}.log"

    _ACTIVE_RUNTIME_LOG.write_text(
        f"Regression run started: {started_at.isoformat(timespec='seconds')}\n"
        f"run_id: {run_id}\n"
        f"dataset: {dataset_id}\n"
        f"runtime log: {_ACTIVE_RUNTIME_LOG}\n"
        f"error log: {_ACTIVE_ERROR_LOG}\n\n",
        encoding="utf-8",
    )
    _ACTIVE_ERROR_LOG.write_text(
        f"Standard error and error output for run_id={run_id}, dataset={dataset_id}.\n"
        "This includes Python ERROR records, tracebacks, and any progress output written to stderr.\n\n",
        encoding="utf-8",
    )


def _redact_command(cmd: list[str]) -> str:
    sensitive_options = {
        "--access-token",
        "--token",
        "--api-key",
        "--password",
        "--secret",
    }
    safe_args: list[str] = []
    redact_next = False
    for arg in cmd:
        if redact_next:
            safe_args.append("[REDACTED]")
            redact_next = False
            continue
        option, separator, value = arg.partition("=")
        if option.lower() in sensitive_options:
            if separator:
                safe_args.append(f"{option}=[REDACTED]")
            else:
                safe_args.append(option)
                redact_next = True
        else:
            safe_args.append(arg)
    return " ".join(safe_args)


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"\n[RUN] {_redact_command(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    pump_errors: list[BaseException] = []

    def _forward(source: Any, target: Any) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                chunk = source.read1(4096)
                if not chunk:
                    break
                text = decoder.decode(chunk)
                if text:
                    target.write(text)
                    target.flush()
            remainder = decoder.decode(b"", final=True)
            if remainder:
                target.write(remainder)
                target.flush()
        except BaseException as exc:
            pump_errors.append(exc)
        finally:
            source.close()

    assert process.stdout is not None
    assert process.stderr is not None
    stdout_thread = threading.Thread(
        target=_forward, args=(process.stdout, sys.stdout), daemon=True
    )
    stderr_thread = threading.Thread(
        target=_forward, args=(process.stderr, sys.stderr), daemon=True
    )
    stdout_thread.start()
    stderr_thread.start()
    return_code = process.wait()
    stdout_thread.join()
    stderr_thread.join()

    if pump_errors:
        raise RuntimeError(f"读取子进程日志失败: {pump_errors[0]}") from pump_errors[0]
    if return_code:
        print(f"[ERROR] 子进程退出码: {return_code}", file=sys.stderr)
        raise subprocess.CalledProcessError(return_code, _redact_command(cmd))


_REFERENCE_EVIDENCE_DB_ENV = {
    "host": "RETRIEVAL_POSTGRES_HOST",
    "port": "RETRIEVAL_POSTGRES_PORT",
    "database": "RETRIEVAL_POSTGRES_DATABASE",
    "schema": "RETRIEVAL_POSTGRES_SCHEMA",
    "table": "RETRIEVAL_POSTGRES_TABLE",
    "id_column": "RETRIEVAL_POSTGRES_ID_COLUMN",
    "content_column": "RETRIEVAL_POSTGRES_CONTENT_COLUMN",
}


def _reference_evidence_db_env(
    stage3: dict[str, Any], base_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Apply optional per-dataset retrieval DB settings to the evaluator environment."""
    env = dict(os.environ if base_env is None else base_env)
    settings = stage3.get("reference_evidence_db") or {}
    if not isinstance(settings, dict):
        raise ValueError("stage3_evaluate.reference_evidence_db 必须是映射")
    for config_key, env_key in _REFERENCE_EVIDENCE_DB_ENV.items():
        value = settings.get(config_key)
        if value is not None and str(value).strip():
            env[env_key] = str(value).strip()
    return env


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是对象: {path}")
    return data


def _build_layout(dataset_out_root: Path) -> dict[str, Path]:
    layout = {
        "dataset_root": dataset_out_root,
        "evaluation_data": dataset_out_root / "evaluation_data",
        "qa_source": dataset_out_root / "qa_data" / "source",
        "qa_generated": dataset_out_root / "qa_data" / "generated",
        "eval_input": dataset_out_root / "evaluation_data" / "input",
        "eval_scores": dataset_out_root / "evaluation_data" / "scores",
        "plots": dataset_out_root / "evaluation_data" / "plots",
        "analysis": dataset_out_root / "evaluation_data" / "analysis",
        "logs": dataset_out_root / "logs",
    }
    for p in layout.values():
        p.mkdir(parents=True, exist_ok=True)
    return layout


def _build_metadata(
    *,
    source_csvs: list[Path] | Path,
    out_csv: Path,
    question_type_col: str,
    context_type_col: str,
) -> Path:
    if isinstance(source_csvs, Path):
        source_csvs = [source_csvs]

    frames: list[pd.DataFrame] = []
    for source_csv in source_csvs:
        df = pd.read_csv(source_csv, encoding="utf-8-sig")
        if "user_input" not in df.columns and "问题内容" in df.columns:
            df["user_input"] = df["问题内容"]
        cols = ["user_input"]
        if question_type_col in df.columns:
            cols.append(question_type_col)
        else:
            df[question_type_col] = ""
            cols.append(question_type_col)
        if context_type_col in df.columns:
            cols.append(context_type_col)
        else:
            df[context_type_col] = ""
            cols.append(context_type_col)
        frames.append(df[cols].copy())

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            question_type_col: "问题类型",
            context_type_col: "上下文类型",
        }
    )
    md = df.dropna(subset=["user_input"]).drop_duplicates(subset=["user_input"], keep="first")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    md.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def _build_stage2_input_csv(
    source_csv: Path,
    output_csv: Path,
    filter_columns: list[str] | None = None,
) -> Path | None:
    df = pd.read_csv(source_csv, dtype=str, keep_default_na=False)
    if filter_columns is None:
        filter_columns = ["did", "history", "attachments"]

    def is_blank(value: object) -> bool:
        s = str(value).strip()
        if not s:
            return True
        if s.lower() in {"nan", "[]", "[ ]", "null", "none"}:
            return True
        return False

    conditions: list[pd.Series] = []
    if "did" in df.columns:
        conditions.append(df["did"].apply(is_blank))
    if "history" in df.columns:
        conditions.append(df["history"].apply(is_blank))
    if "attachments" in df.columns:
        conditions.append(df["attachments"].apply(is_blank))

    if conditions:
        pure_mask = conditions[0]
        for cond in conditions[1:]:
            pure_mask = pure_mask & cond
    else:
        pure_mask = pd.Series([True] * len(df), index=df.index)

    pure_df = df[pure_mask].copy()
    if pure_df.empty:
        return None
    
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pure_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return output_csv


def _find_stage1_file(
    stage1_dir: Path,
    round_id: int,
    query_type: str | None = None,
) -> Path:
    suffix = f"_{round_id}.csv"
    if query_type:
        prefix = f"{query_type}_"
        candidates = sorted(
            [p for p in stage1_dir.glob("*.csv") if p.name.startswith(prefix) and p.name.endswith(suffix)]
        )
    else:
        candidates = sorted([p for p in stage1_dir.glob("*.csv") if p.name.endswith(suffix)])
    if not candidates:
        header = f"query_type={query_type}, " if query_type else ""
        raise FileNotFoundError(
            f"未找到 stage1 产物: {header}round={round_id}, dir={stage1_dir}"
        )
    if len(candidates) > 1:
        raise ValueError(f"stage1 产物匹配到多个文件，请收窄条件: {candidates}")
    return candidates[0]


def _resolve_source_ref(
    *,
    ref: str,
    dataset_dir: Path,
    layout: dict[str, Path],
) -> Path:
    s = str(ref).strip()
    if not s:
        raise ValueError("source 不能为空")

    if s.startswith("stage1:"):
        # format: stage1:round=1[,query_type=...]
        payload = s.split(":", 1)[1]
        kv = {}
        for part in payload.split(","):
            part = part.strip()
            if not part or "=" not in part:
                continue
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
        round_id = int(kv.get("round", "1"))
        query_type = kv.get("query_type")
        return _find_stage1_file(layout["qa_generated"], round_id, query_type=query_type)

    if s.startswith("stage2:"):
        # format: stage2:filename.csv
        name = s.split(":", 1)[1].strip()
        if not name:
            raise ValueError(f"stage2 引用缺少文件名: {s}")
        p = layout["qa_generated"] / name
        if not p.exists():
            raise FileNotFoundError(f"stage2 引用文件不存在: {p}")
        return p

    p = Path(s)
    if p.is_absolute():
        return p

    # First try dataset dir, then output dataset root
    p1 = (dataset_dir / p).resolve()
    if p1.exists():
        return p1
    p2 = (layout["dataset_root"] / p).resolve()
    return p2


def _write_eval_config(jobs: list[dict[str, str]], config_csv: Path) -> Path:
    if not jobs:
        raise ValueError("evaluation jobs 为空")
    rows: list[dict[str, str]] = []
    extra_columns: list[str] = []
    for job in jobs:
        values = list(job.values())
        if len(values) < 2:
            raise ValueError(f"evaluation job missing input/output paths: {job}")
        row = {"输入地址": str(job["输入地址"]), "输出地址": str(job["输出地址"])}
        for column, value in job.items():
            if column not in row:
                row[column] = str(value)
                if column not in extra_columns:
                    extra_columns.append(column)
        rows.append(row)
    df = pd.DataFrame(rows, columns=["输入地址", "输出地址", *extra_columns])
    config_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config_csv, index=False, encoding="utf-8-sig")
    return config_csv


def _stage3_metric_column_owners() -> dict[str, str]:
    try:
        from scripts.evaluate_reference_evidence import METRIC_COLUMNS as reference_columns
        from scripts.evaluate_trace_metrics import METRIC_COLUMNS as trace_columns
    except ModuleNotFoundError:
        from evaluate_reference_evidence import METRIC_COLUMNS as reference_columns
        from evaluate_trace_metrics import METRIC_COLUMNS as trace_columns
    return {
        **{column.lower(): "reference_evidence" for column in reference_columns},
        **{column.lower(): "trace_metrics" for column in trace_columns},
    }


def _stage3_metric_column_selections(value: Any) -> dict[str, set[str] | None]:
    if isinstance(value, str):
        raw_items = [item.strip() for item in value.split(",")]
    elif isinstance(value, list):
        raw_items = [str(item).strip() for item in value]
    else:
        return {}
    owners = _stage3_metric_column_owners()
    aliases = {
        "reference_evidence": "reference_evidence",
        "evidence_citation": "reference_evidence",
        "evidence_recall_citation": "reference_evidence",
        "trace_metrics": "trace_metrics",
        "understanding": "trace_metrics",
    }
    selections: dict[str, set[str] | None] = {}
    for item in raw_items:
        key = item.lower()
        owner = owners.get(key)
        if owner:
            if owner not in selections:
                selections[owner] = set()
            if selections[owner] is not None:
                selections[owner].add(item)
        else:
            owner = aliases.get(key)
            if owner:
                selections[owner] = None
    return selections


def _stage3_evaluator_job(
    input_path: Path,
    output_path: Path,
    evaluator: str,
    selections: dict[str, set[str] | None],
) -> dict[str, str]:
    job = {"输入地址": str(input_path), "输出地址": str(output_path)}
    selected_columns = selections.get(evaluator)
    if selected_columns is not None:
        job["评测指标"] = ";".join(sorted(selected_columns))
    return job


def _normalize_stage3_metrics(value: Any) -> list[str]:
    if value is None:
        return ["citation"]
    if isinstance(value, str):
        raw_items = [x.strip() for x in value.split(",")]
    elif isinstance(value, list):
        raw_items = [str(x).strip() for x in value]
    else:
        raise ValueError(f"stage3_evaluate.metrics must be a string or list: {value}")

    aliases = {
        **{name: (name,) for name in RAGAS_STAGE3_METRICS},
        **STAGE3_METRIC_GROUPS,
        "context_recall": ("context_precision",),
        "citation_completeness": ("all_citation_completeness",),
        "answer_correctness": ("answer_correctness",),
        "correctness": ("answer_correctness",),
        "answer": ("answer_correctness",),
        "citation": ("citation",),
        "citation_score": ("citation",),
        "citation_quality": ("citation",),
        # Delivery evaluator output fields can be selected directly in YAML.
        "citation_position_score": ("delivery",),
        "delivery": ("delivery",),
        "delivery_compliance": ("delivery",),
        "trace_metrics": ("trace_metrics",),
        "understanding": ("trace_metrics",),
        "temporal_logic": ("temporal_logic",),
        "tool_call": ("tool_call",),
        "reference_evidence": ("reference_evidence",),
        "evidence_citation": ("reference_evidence",),
        "evidence_recall_citation": ("reference_evidence",),
        # Backward-compatible aliases for pre-merge 2.0 configs.
        "context_rule": ("tool_call",),
        "context_score": ("tool_call",),
    }
    metrics: list[str] = []
    column_owners = _stage3_metric_column_owners()
    for item in raw_items:
        if not item:
            continue
        key = item.lower()
        if key in aliases:
            expanded_metrics = aliases[key]
        elif key in column_owners:
            expanded_metrics = (column_owners[key],)
        else:
            raise ValueError(f"unsupported stage3 metric: {item}")
        for metric in expanded_metrics:
            if metric not in metrics:
                metrics.append(metric)
    if not metrics:
        raise ValueError("stage3_evaluate.metrics cannot be empty")
    return metrics


def _citation_type_args(stage3: dict[str, Any]) -> list[str]:
    citation_types = stage3.get("citation_types")
    if citation_types is None:
        return []
    if not isinstance(citation_types, list) or not citation_types:
        raise ValueError("stage3_evaluate.citation_types 必须是非空列表")
    normalized = [str(value).strip().lower() for value in citation_types]
    allowed = {"video", "text", "image"}
    invalid = set(normalized) - allowed
    if invalid:
        raise ValueError(f"unsupported citation types: {sorted(invalid)}")
    return ["--citation-types", *normalized]


def _stage1_script(stage1: dict[str, Any]) -> str:
    backend = str(stage1.get("backend", "platform_agent")).strip()
    scripts = {
        "platform_agent": "answer_with_context_RAG_v2.py",
        "eval_runs": "answer_with_context_RAG_v2.0api.py",
    }
    if backend not in scripts:
        raise ValueError(f"unsupported stage1_rag.backend: {backend}")
    return scripts[backend]


def _run_dataset(
    *,
    project_root: Path,
    dataset_yaml_path: Path,
    run_id: str,
    regression_root: Path,
    run_date: str,
    old_run_id: str | None = None,  # 新增参数：传入旧run_id
    delta_threshold: float = 0.3    # 新增参数：分数阈值
) -> None:
    raw_ds = _load_yaml(dataset_yaml_path)
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from evaluation_versions import resolve_dataset_config, write_resolved_pipeline

    evaluation_version, ds = resolve_dataset_config(raw_ds)
    if evaluation_version != "2.0":
        raise ValueError(
            f"run_regression_v2 只能执行 2.0 配置，实际为 {evaluation_version}"
        )
    dataset_dir = dataset_yaml_path.parent.resolve()

    dataset_id = str(ds.get("dataset_id", dataset_dir.name)).strip() or dataset_dir.name
    layout = _build_layout((regression_root / run_id / dataset_id).resolve())
    # 2.0 datasets are also dispatched here through run_regression.py, so main()
    # in this module may not run. Install the tee before starting dataset logs
    # to ensure subprocess output is copied into this dataset's runtime log.
    _install_log_tee()
    _start_dataset_logs(layout["logs"], run_id, dataset_id)
    print(f"[LOG] runtime: {_ACTIVE_RUNTIME_LOG}")
    print(f"[LOG] errors : {_ACTIVE_ERROR_LOG}")
    write_resolved_pipeline(
        layout["dataset_root"],
        source_path=dataset_yaml_path,
        version=evaluation_version,
        resolved_config=ds,
    )

    print(f"\n===== DATASET: {dataset_id} (evaluation {evaluation_version}) =====")
    print(f"dataset_yaml: {dataset_yaml_path}")
    print(f"output_root : {layout['dataset_root']}")

    # Stage 1
    stage1 = ds.get("stage1_rag", {}) or {}
    if bool(stage1.get("enabled", True)):
        qa_cfg = ds.get("qa", {}) or {}
        source_qa_csv = qa_cfg.get("source_qa_csv")
        if isinstance(source_qa_csv, str):
            source_qa_csvs = [source_qa_csv]
        elif isinstance(source_qa_csv, list):
            source_qa_csvs = [str(path) for path in source_qa_csv]
        else:
            raise ValueError("qa.source_qa_csv 必须是字符串或非空列表")
        input_csvs = [_abs(dataset_dir, path) for path in source_qa_csvs]
        if not input_csvs or any(path is None for path in input_csvs):
            raise ValueError("qa.source_qa_csv 不能为空")

        token_env_name = str(stage1.get("access_token_env", "VIKNOW_ACCESS_TOKEN"))
        token = os.getenv(token_env_name, "").strip()
        if not token:
            raise ValueError(f"缺少环境变量 {token_env_name}，无法执行 stage1")
        trace_name = str(stage1.get("trace_name", "")).strip()
        if not trace_name:
            raise ValueError("2.0 stage1_rag.trace_name 不能为空")

        cmd = [
            sys.executable,
            str((project_root / "scripts" / _stage1_script(stage1)).resolve()),
            "--query-type",
            str(stage1.get("query_type", dataset_id)),
            "--rounds",
            str(stage1.get("rounds", 1)),
            "--access-token",
            token,
            "--agent-model",
            str(stage1.get("agent_model", "默认模型")),
            "--trace-name",
            trace_name,
            "--output-dir",
            str(layout["qa_generated"]),
            "--date",
            str(stage1.get("date", run_date)),
            "--max-workers",
            str(stage1.get("max_workers", 8)),
            "--timeout",
            str(stage1.get("timeout", 1200)),
            "--retries",
            str(stage1.get("retries", 3)),
        ]
        for input_csv in input_csvs:
            cmd.extend(["--input-csv", str(input_csv)])
        if stage1.get("api_url"):
            cmd.extend(["--api-url", str(stage1.get("api_url"))])
        if stage1.get("style"):
            cmd.extend(["--style", str(stage1.get("style"))])
        if stage1.get("log_level"):
            cmd.extend(["--log-level", str(stage1.get("log_level"))])
        if stage1.get("user_id"):
            cmd.extend(["--user-id", str(stage1.get("user_id"))])
        library_ids = stage1.get("library_ids")
        if library_ids is not None:
            if not isinstance(library_ids, list) or not library_ids:
                raise ValueError("stage1_rag.library_ids 必须是非空列表")
            normalized_library_ids = []
            for library in library_ids:
                library_id = str(library).strip() if isinstance(library, str) else ""
                if not library_id:
                    raise ValueError("stage1_rag.library_ids 中不能包含空值")
                normalized_library_ids.append(library_id)
            for library_id in normalized_library_ids:
                cmd.extend(["--library-id", library_id])
        _run_cmd(cmd)

    # Stage 2
    stage2 = ds.get("stage2_siliconflow", {}) or {}
    if bool(stage2.get("enabled", True)):
        combos = stage2.get("combos", ["ds_ret", "ds_ref"])
        if isinstance(combos, list):
            combos_arg = ",".join(str(x).strip() for x in combos if str(x).strip())
        else:
            combos_arg = str(combos).strip()
        if not combos_arg:
            raise ValueError("stage2_siliconflow.combos 不能为空")

        input_ref = str(stage2.get("input_csv", "")).strip()
        if not input_ref:
            raise ValueError("stage2_siliconflow.input_csv 不能为空")
        input_csv = _resolve_source_ref(ref=input_ref, dataset_dir=dataset_dir, layout=layout)

        auto_split = bool(stage2.get("auto_split", False))
        stage2_skipped = False
        if auto_split:
            split_output = layout["qa_generated"] / f"{Path(input_csv).stem}_stage2_input.csv"
            input_csv = _build_stage2_input_csv(source_csv=input_csv, output_csv=split_output)
            if input_csv is None:
                print(f"[SKIP] stage2 auto_split 结果为空，{input_ref} 中未找到纯文本行，跳过 Stage2")
                stage2_skipped = True

        if not stage2_skipped:
            selected_modes = stage2.get("selected_modes", ["question_with_context_and_prompt"])
            if isinstance(selected_modes, list):
                selected_modes_arg = ",".join(str(x).strip() for x in selected_modes if str(x).strip())
            else:
                selected_modes_arg = str(selected_modes).strip()

            cmd = [
                sys.executable,
                str((project_root / "scripts" / "batch_test_siliconflow_qa.py").resolve()),
                "--input",
                str(input_csv),
                "--output-dir",
                str(layout["qa_generated"]),
                "--prefix",
                str(stage2.get("prefix", "siliconflow")),
                "--combos",
                combos_arg,
                "--max-workers",
                str(stage2.get("max_workers", 8)),
                "--task-retries",
                str(stage2.get("task_retries", 2)),
            ]
            if selected_modes_arg:
                cmd.extend(["--selected-modes", selected_modes_arg])
            _run_cmd(cmd)

    # Stage 3
    stage3 = ds.get("stage3_evaluate", {}) or {}
    if bool(stage3.get("enabled", True)):
        jobs_cfg = stage3.get("jobs", [])
        if not isinstance(jobs_cfg, list) or not jobs_cfg:
            raise ValueError("stage3_evaluate.jobs 必须为非空列表")

        default_metric_config = stage3.get("metrics")
        _normalize_stage3_metrics(default_metric_config)
        citation_jobs: list[dict[str, str]] = []
        delivery_jobs: list[dict[str, str]] = []
        trace_metrics_jobs: list[dict[str, str]] = []
        temporal_logic_jobs: list[dict[str, str]] = []
        tool_call_jobs: list[dict[str, str]] = []
        reference_evidence_jobs: list[dict[str, str]] = []
        ragas_jobs: dict[tuple[tuple[str, ...], str], list[dict[str, str]]] = {}
        stage3_output_paths: set[Path] = set()
        for job in jobs_cfg:
            if not isinstance(job, dict):
                raise ValueError(f"stage3 job 非法: {job}")
            source = str(job.get("source", ""))
            if not source:
                raise ValueError(f"stage3 job 缺少 source: {job}")
            try:
                src = _resolve_source_ref(
                    ref=source,
                    dataset_dir=dataset_dir,
                    layout=layout,
                )
            except FileNotFoundError as e:
                if source.startswith(("stage1:", "stage2:")):
                    print(f"[WARN] 跳过缺失的上游输出: {source} ({e})")
                    continue
                raise
            target_name = str(job.get("target_name", "")).strip()
            if not target_name:
                raise ValueError(f"stage3 job 缺少 target_name: {job}")
            out = layout["eval_scores"] / target_name
            stage3_output_paths.add(out)
            stage3_input = _merge_existing_stage3_columns(
                src,
                out,
                layout["eval_input"] / f"{out.stem}.stage3_input.csv",
            )
            metric_config = job.get("metrics", default_metric_config)
            job_metrics = _normalize_stage3_metrics(metric_config)
            metric_column_selections = _stage3_metric_column_selections(metric_config)
            job_ragas_metrics = tuple(
                metric for metric in job_metrics if metric in RAGAS_STAGE3_METRICS
            )

            if job_ragas_metrics:
                retrieval_context_metrics = {
                    "context_precision",
                    "context_recall",
                    "llm_context_precision_without_reference",
                }
                agent_evidence_metrics = {
                    "evidence_consistency",
                    "faithfulness",
                    "ner_faithfulness",
                }
                retrieval_names = tuple(
                    metric for metric in job_ragas_metrics
                    if metric in retrieval_context_metrics
                )
                agent_names = tuple(
                    metric for metric in job_ragas_metrics
                    if metric in agent_evidence_metrics
                )
                neutral_names = tuple(
                    metric for metric in job_ragas_metrics
                    if metric not in retrieval_context_metrics | agent_evidence_metrics
                )
                if retrieval_names and agent_names:
                    ragas_jobs.setdefault(
                        (retrieval_names + neutral_names, "retrieved_contexts"), []
                    ).append({"输入地址": str(stage3_input), "输出地址": str(out)})
                    ragas_jobs.setdefault(
                        (agent_names, "agent_evidence_contexts"), []
                    ).append({"输入地址": str(stage3_input), "输出地址": str(out)})
                else:
                    context_column = (
                        "agent_evidence_contexts" if agent_names else "retrieved_contexts"
                    )
                    ragas_jobs.setdefault(
                        (job_ragas_metrics, context_column), []
                    ).append({"输入地址": str(stage3_input), "输出地址": str(out)})

            if "tool_call" in job_metrics:
                context_input = out if job_ragas_metrics else stage3_input
                tool_call_jobs.append({"输入地址": str(context_input), "输出地址": str(out)})

            if "citation" in job_metrics:
                citation_input = out if (job_ragas_metrics or "tool_call" in job_metrics) else stage3_input
                citation_jobs.append({"输入地址": str(citation_input), "输出地址": str(out)})
            if "reference_evidence" in job_metrics:
                evidence_input = out if (job_ragas_metrics or "tool_call" in job_metrics or "citation" in job_metrics) else stage3_input
                reference_evidence_jobs.append(
                    _stage3_evaluator_job(
                        evidence_input, out, "reference_evidence", metric_column_selections
                    )
                )
            if "delivery" in job_metrics:
                delivery_input = out if (job_ragas_metrics or "tool_call" in job_metrics or "citation" in job_metrics or "reference_evidence" in job_metrics) else stage3_input
                delivery_jobs.append({"输入地址": str(delivery_input), "输出地址": str(out)})
            if "trace_metrics" in job_metrics:
                trace_input = out if (job_ragas_metrics or "tool_call" in job_metrics or "citation" in job_metrics or "reference_evidence" in job_metrics or "delivery" in job_metrics) else stage3_input
                trace_metrics_jobs.append(
                    _stage3_evaluator_job(
                        trace_input, out, "trace_metrics", metric_column_selections
                    )
                )
            if "temporal_logic" in job_metrics:
                temporal_input = out if (job_ragas_metrics or "tool_call" in job_metrics or "citation" in job_metrics or "reference_evidence" in job_metrics or "delivery" in job_metrics or "trace_metrics" in job_metrics) else stage3_input
                temporal_logic_jobs.append({"输入地址": str(temporal_input), "输出地址": str(out)})
        if not ragas_jobs and not tool_call_jobs and not citation_jobs and not reference_evidence_jobs and not delivery_jobs and not trace_metrics_jobs and not temporal_logic_jobs:
            print("[WARN] Stage 3 没有可执行的 job，所有缺失的上游输出均已跳过")

        for group_index, ((metric_names, context_column), metric_jobs) in enumerate(
            ragas_jobs.items(), start=1
        ):
            ragas_cfg = _write_eval_config(
                metric_jobs,
                layout["eval_input"] / f"batch_ragas_metrics_{group_index}.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "batch_evaluate.py").resolve()),
                "--config-csv",
                str(ragas_cfg),
                "--evaluation-version",
                "2.0",
                "--metrics",
                ",".join(metric_names),
                "--context-column",
                context_column,
                "--max-workers",
                str(stage3.get("max_workers", 4)),
                "--timeout",
                str(stage3.get("timeout", 600)),
            ]
            if stage3.get("answer_correctness_beta") is not None:
                cmd.extend(["--answer-correctness-beta", str(stage3.get("answer_correctness_beta"))])
            if "ragas_model" in stage3:
                model = str(stage3["ragas_model"] or "").strip()
                if not model:
                    raise ValueError("stage3_evaluate.ragas_model 不能为空")
                cmd.extend(["--ragas-model", model])
            if stage3.get("answer_correctness_mode") is not None:
                cmd.extend(["--answer-correctness-mode", str(stage3.get("answer_correctness_mode"))])
            if stage3.get("answer_correctness_modes") is not None:
                modes = stage3.get("answer_correctness_modes")
                if not isinstance(modes, list) or not modes:
                    raise ValueError("stage3_evaluate.answer_correctness_modes 必须是非空列表")
                cmd.extend(["--answer-correctness-modes", ",".join(str(mode) for mode in modes)])
            _run_cmd(cmd)

        if tool_call_jobs:
            tool_call_cfg = _write_eval_config(
                tool_call_jobs,
                layout["eval_input"] / "batch_tool_call_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_context_rule.py").resolve()),
                "--config-csv",
                str(tool_call_cfg),
                "--dataset-yaml",
                str(dataset_yaml_path),
                "--max-workers",
                str(stage3.get("max_workers", 4)),
            ]
            tool_call = stage3.get("tool_call")
            if not isinstance(tool_call, dict):
                legacy_tool_call = stage3.get("context_rule")
                tool_call = legacy_tool_call if isinstance(legacy_tool_call, dict) else {}
            if tool_call.get("model") or stage3.get("model"):
                cmd.extend(["--model", str(tool_call.get("model") or stage3.get("model"))])
            _run_cmd(cmd)

        if citation_jobs:
            citation_cfg = _write_eval_config(
                citation_jobs,
                layout["eval_input"] / "batch_citation_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_citation_quality.py").resolve()),
                "--config-csv",
                str(citation_cfg),
                "--dataset-yaml",
                str(dataset_yaml_path),
                "--max-workers",
                str(stage3.get("max_workers", 4)),
            ]
            if stage3.get("model"):
                cmd.extend(["--model", str(stage3.get("model"))])
            cmd.extend(_citation_type_args(stage3))
            for video_root in stage3.get("video_roots", []) or []:
                cmd.extend(["--video-root", str(video_root)])
            _run_cmd(cmd)

        if reference_evidence_jobs:
            evidence_cfg = _write_eval_config(
                reference_evidence_jobs,
                layout["eval_input"] / "batch_reference_evidence_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_reference_evidence.py").resolve()),
                "--config-csv",
                str(evidence_cfg),
            ]
            _run_cmd(cmd, env=_reference_evidence_db_env(stage3))

        if delivery_jobs:
            delivery_cfg = _write_eval_config(
                delivery_jobs,
                layout["eval_input"] / "batch_delivery_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_delivery.py").resolve()),
                "--config-csv",
                str(delivery_cfg),
            ]
            _run_cmd(cmd)

        if trace_metrics_jobs:
            trace_cfg = _write_eval_config(
                trace_metrics_jobs,
                layout["eval_input"] / "batch_trace_metrics_config.auto.csv",
            )
            trace_metric_options = stage3.get("trace_metrics", {}) or {}
            if not isinstance(trace_metric_options, dict):
                raise ValueError("stage3_evaluate.trace_metrics must be a mapping")
            cache_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id).strip("_.") or "dataset"
            cache_fingerprint = hashlib.sha256(
                str(dataset_yaml_path.resolve()).encode("utf-8")
            ).hexdigest()[:12]
            checklist_cache_path = (
                regression_root / "_evaluation_cache" / f"{cache_slug}_{cache_fingerprint}"
                / "plan_flow_gold_checklists.json"
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_trace_metrics.py").resolve()),
                "--config-csv",
                str(trace_cfg),
                "--checklist-cache",
                str(checklist_cache_path),
                "--api-max-retries",
                str(trace_metric_options.get("api_max_retries", 3)),
                "--api-request-timeout-seconds",
                str(trace_metric_options.get("api_request_timeout_seconds", 150)),
            ]
            _run_cmd(cmd)

        if temporal_logic_jobs:
            temporal_cfg = _write_eval_config(
                temporal_logic_jobs,
                layout["eval_input"] / "batch_temporal_logic_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_temporal_logic.py").resolve()),
                "--config-csv",
                str(temporal_cfg),
            ]
            _run_cmd(cmd)

        _drop_stage3_payload_columns(stage3_output_paths)

    # Stage 4
    stage4 = ds.get("stage4_report", {}) or {}
    if bool(stage4.get("enabled", True)):
        qa_cfg = ds.get("qa", {}) or {}
        source_qa_csv = qa_cfg.get("source_qa_csv")
        if source_qa_csv is None:
            raise ValueError("qa.source_qa_csv 不能为空")
        if isinstance(source_qa_csv, str):
            source_csvs = [_abs(dataset_dir, source_qa_csv)]
        elif isinstance(source_qa_csv, list):
            source_csvs = [_abs(dataset_dir, str(p)) for p in source_qa_csv]
        else:
            raise ValueError("qa.source_qa_csv 必须为字符串或字符串列表")
        if any(p is None for p in source_csvs):
            raise ValueError("qa.source_qa_csv 包含无效路径")

        question_type_col = str(qa_cfg.get("question_type_column", "synthesizer_name"))
        context_type_col = str(qa_cfg.get("context_type_column", "上下文类型"))
        metadata_path = layout["qa_source"] / str(
            qa_cfg.get("metadata_filename", "问答对_metadata.csv")
        )
        _build_metadata(
            source_csvs=source_csvs,
            out_csv=metadata_path,
            question_type_col=question_type_col,
            context_type_col=context_type_col,
        )

        report_name = str(
            stage4.get("report_filename_template", "知识库AI回答正确性评估报告_{date}.md")
        ).replace("{date}", run_date)
        report_output = layout["dataset_root"] / report_name

        cmd = [
            sys.executable,
            str((project_root / "scripts" / "generate_report_v2.py").resolve()),
            "--input_dir",
            str(layout["eval_scores"]),
            "--output_dir",
            str(layout["plots"]),
            "--metadata_path",
            str(metadata_path),
            "--report_output",
            str(report_output),
            "--report_date",
            str(stage4.get("report_date", run_date)),
            "--log-dir",
            str(layout["logs"]),
            "--log-level",
            "WARNING",
        ]
        filename_map = _abs(dataset_dir, stage4.get("filename_map"))
        if filename_map:
            cmd.extend(["--filename_map", str(filename_map)])
        if bool(stage4.get("no_report", False)):
            cmd.append("--no_report")
        _run_cmd(cmd)

        if old_run_id:
            print(
                f"\n===== 开始执行{dataset_id}数据集错题统计"
                f"（new={run_id}, old={old_run_id}）====="
            )
        else:
            print(
                f"\n===== 开始执行{dataset_id}数据集错题统计"
                f"（run={run_id}）====="
            )
        analyze_single_dataset(
            root_dir=regression_root,
            new_run_ref=run_id,
            old_run_ref=old_run_id,
            dataset_name=dataset_id,
            delta_threshold=delta_threshold
        )
    print(f"\n===== DATASET COMPLETE: {dataset_id} =====")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-click regression pipeline")
    parser.add_argument(
        "--config-yaml",
        default=str(Path("config") / "regression_pipeline.yaml"),
        help="Master regression config yaml",
    )
    parser.add_argument(
        "--dataset-dirs",
        default=None,
        help="可选。逗号分隔数据集目录列表（优先于 master config 的 datasets）",
    )
    parser.add_argument(
        "--dataset-config-name",
        default="testset.pipeline.yaml",
        help="当使用 --dataset-dirs 时，每个目录中的 dataset config 文件名",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="回归任务ID（默认自动时间戳）",
    )
    parser.add_argument(
        "--regression-root",
        default=None,
        help="覆盖输出根目录（默认读取 master config 的 run.regression_root）",
    )
    parser.add_argument(
        "--old-run-id",
        default=None,
        help="用于对比的旧回归任务ID（可选，若指定则自动执行错题分析）",
    )
    parser.add_argument(
        "--delta-threshold",
        type=float,
        default=0.3,
        help="分数变化阈值（默认 0.3）",
    )
    # 新增：汇总相关参数
    parser.add_argument(
        "--summary-excel",
        required=True,
        help="混合汇总Excel输出路径"
    )
    parser.add_argument(
        "--scores-keywords",
        default="scores",
        help="scores目录关键词（多个用逗号分隔）"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _install_log_tee()
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env", override=False)

    master = _load_yaml(_abs(project_root, args.config_yaml) or Path(args.config_yaml))
    run_cfg = master.get("run", {}) or {}

    run_id = str(args.run_id or run_cfg.get("run_id") or _now_run_id())
    run_date = dt.datetime.now().strftime("%Y%m%d")

    regression_root = _abs(
        project_root,
        args.regression_root or run_cfg.get("regression_root") or "outputs/regression",
    )
    if regression_root is None:
        raise ValueError("无法确定 regression_root")

    dataset_yaml_paths: list[Path] = []
    if args.dataset_dirs:
        for raw in str(args.dataset_dirs).split(","):
            d = raw.strip()
            if not d:
                continue
            d_path = _abs(project_root, d)
            if d_path is None:
                continue
            dataset_yaml_paths.append((d_path / args.dataset_config_name).resolve())
    else:
        datasets = master.get("datasets", [])
        if not isinstance(datasets, list) or not datasets:
            raise ValueError("master config 缺少 datasets 列表")
        for item in datasets:
            if isinstance(item, str):
                p = _abs(project_root, item)
                if p is None:
                    continue
                dataset_yaml_paths.append(p)
            elif isinstance(item, dict):
                p = _abs(project_root, str(item.get("config", "")))
                if p is None:
                    continue
                dataset_yaml_paths.append(p)

    if not dataset_yaml_paths:
        raise ValueError("未解析到任何 dataset config")

    print(f"run_id={run_id}")
    print(f"regression_root={regression_root}")

    for ds_yaml in dataset_yaml_paths:
        _run_dataset(
            project_root=project_root,
            dataset_yaml_path=ds_yaml,
            run_id=run_id,
            regression_root=regression_root,
            run_date=run_date,
            old_run_id=args.old_run_id,  # 传入旧run_id
            delta_threshold=args.delta_threshold  # 传入分数阈值
        )
    print(f"\n===== 开始执行混合CSV汇总 =====")
    summary_excel = args.summary_excel.replace("${args:run-id}", run_id)

    #  准备scores_keywords参数
    scores_keywords_list = [k.strip() for k in args.scores_keywords.split(",") if k.strip()]

    # 调用汇总函数时传入scores_keywords参数
    process_summary(
        regression_root=str(Path(regression_root) / run_id),
        output_excel=summary_excel,
        scores_keywords=scores_keywords_list  # 新增参数
    )

    print("\n✅ 回归任务完成")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
