#!/usr/bin/env python3
"""One-click orchestration for multi-dataset RAG regression pipeline.

Pipeline stages:
1) answer_with_context_RAG.py (RAG answers + retrieved contexts)
2) batch_test_siliconflow_qa.py (SiliconFlow direct-answer baselines)
3) batch_evaluate.py (RAGAS scoring)
4) generate_report.py (charts + markdown report)
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
try:
    from regression_checkpoint import fingerprint, write_json_atomic
except ImportError:  # Support imports as scripts.run_regression in local tools.
    from scripts.regression_checkpoint import fingerprint, write_json_atomic

# 新增：导入汇总函数
from csv_test_files import process_summary, SCORES_DIR_KEYWORDS
from aggregate_metric_scores import write_knowledgebase_metric_summary

MIXED_FILE_PATTERN = re.compile(r"^混合(?P<round>\d+)\.csv$")
REQUIRED_COLUMNS = [
    "user_input",
    "response",
    "reference",
]


@dataclass
class SelectedRecord:
    user_input: str
    round_id: int
    trace_id: str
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
        df = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            dtype={"trace_id": "string"},
        )
        _validate_columns(df, csv_path)

        for row_idx, row in df.iterrows():
            user_input = _to_text(row.get("user_input")).strip()
            if not user_input:
                continue

            # 读取 response 和原始分数
            response_text = _to_text(row.get("response")).strip()
            score = _to_score(row.get("answer_correctness"))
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
                "trace_id": _to_text(row.get("trace_id")),
                "retrieved_contexts": _to_text(row.get("retrieved_contexts")),
                "reference_contexts": _to_text(row.get("reference_contexts")),
                "response": _to_text(row.get("response")),
                "reference": _to_text(row.get("reference")),
                "answer_correctness": score,  # 这里直接用处理后的 score
                "citation_score": citation_score,
            }
            per_question.setdefault(user_input, []).append(rec)

    selected: dict[str, SelectedRecord] = {}
    for user_input, records in per_question.items():
        records_sorted = sorted(records, key=lambda r: (int(r["round_id"]), int(r["row_idx"])))
        chosen = _choose_normal_record(records_sorted)

        all_round_scores = [float(r["answer_correctness"]) for r in records_sorted if r["answer_correctness"] is not None]
        final_score = calculate_final_score(all_round_scores) if all_round_scores else None
        all_round_citation_scores = [
            float(r["citation_score"])
            for r in records_sorted
            if r.get("citation_score") is not None
        ]
        final_citation_score = (
            calculate_final_score(all_round_citation_scores)
            if all_round_citation_scores
            else None
        )

        selected[user_input] = SelectedRecord(
            user_input=user_input,
            round_id=int(chosen["round_id"]),
            trace_id=_to_text(chosen["trace_id"]),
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
            error_type = _get_error_type(rec.all_round_scores, threshold=threshold)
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
                "各轮次分数": ", ".join(f"{s:.2f}" for s in rec.all_round_scores)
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
            "各轮次分数",
        ],
    )
    if not out_df.empty:
        out_df = out_df.sort_values(by=["answer_correctness", "user_input"], ascending=[True, True])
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
        if rec.citation_score is None or rec.citation_score >= threshold:
            continue
        old_rec = (
            selected_old.get(rec.user_input)
            if selected_old is not None
            else None
        )
        both_wrong = ""
        if selected_old is not None:
            both_wrong = (
                "是"
                if old_rec
                and old_rec.citation_score is not None
                and old_rec.citation_score < threshold
                else "否"
            )
        rows.append(
            {
                "user_input": rec.user_input,
                "trace_id": rec.trace_id,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "citation_score": rec.citation_score,
                "错题类型": _get_error_type(
                    rec.all_round_citation_scores,
                    threshold=threshold,
                ),
                "两次都未答对": both_wrong,
                "各轮次引用分数": ", ".join(
                    f"{score:.2f}" for score in rec.all_round_citation_scores
                ),
            }
        )
    columns = [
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
    ]
    out_df = pd.DataFrame(rows, columns=columns)
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["citation_score", "user_input"],
            ascending=[True, True],
        )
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
    citation_low_score_count: int,
    output_dir: Path,
) -> None:
    output_file = output_dir / "错题统计数量.csv"
    pd.DataFrame(
        {
            "统计维度": [
                "回答正确性低分错题集总数",
                "引用低分错题集总数",
            ],
            "数量": [answer_low_score_count, citation_low_score_count],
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
        for rec in selected_new.values()
        if rec.answer_correctness is not None and rec.answer_correctness < 0.3
    )
    citation_low_score_count = sum(
        1
        for rec in selected_new.values()
        if rec.citation_score is not None and rec.citation_score < 0.5
    )
    has_answer_scores = any(
        rec.answer_correctness is not None for rec in selected_new.values()
    )
    has_citation_scores = any(
        rec.citation_score is not None for rec in selected_new.values()
    )

    answer_low_score_csv = out_dir / "回答正确性低分错题集.csv"
    citation_low_score_csv = out_dir / "引用低分错题集.csv"
    if has_answer_scores:
        _write_answer_low_score_csv(
            selected_new,
            selected_old,
            answer_low_score_csv,
        )
    if has_citation_scores:
        _write_citation_low_score_csv(
            selected_new,
            selected_old,
            citation_low_score_csv,
        )

    _write_current_error_count_csv(
        answer_low_score_count=answer_low_score_count,
        citation_low_score_count=citation_low_score_count,
        output_dir=out_dir,
    )

    if has_answer_scores:
        print(f"[OK] 回答正确性低分错题集: {answer_low_score_csv}")
    if has_citation_scores:
        print(f"[OK] 引用低分错题集: {citation_low_score_csv}")
    print(
        "[STAT] new_questions=%s, answer_low_score=%s, citation_low_score=%s"
        % (
            len(selected_new),
            answer_low_score_count,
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


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    sensitive_flags = {"--access-token", "--api-key", "--token", "--authorization"}
    logged_cmd: list[str] = []
    redact_next = False
    for arg in cmd:
        if redact_next:
            logged_cmd.append("[REDACTED]")
            redact_next = False
        elif arg in sensitive_flags:
            logged_cmd.append(arg)
            redact_next = True
        elif any(arg.startswith(f"{flag}=") for flag in sensitive_flags):
            logged_cmd.append(f"{arg.split('=', 1)[0]}=[REDACTED]")
        else:
            logged_cmd.append(arg)
    print(f"\n[RUN] {' '.join(logged_cmd)}")
    subprocess.run(cmd, check=True, env=env)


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
        required = {"user_input", question_type_col, context_type_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"生成 metadata 失败，源CSV缺少列: {sorted(missing)} @ {source_csv}"
            )
        frames.append(df[["user_input", question_type_col, context_type_col]].copy())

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
    method: str,
    round_id: int,
    query_type: str | None = None,
) -> Path:
    if query_type:
        prefix = f"{query_type}_"
        suffix = f"{method}{round_id}.csv"
        candidates = sorted(
            [p for p in stage1_dir.glob("*.csv") if p.name.startswith(prefix) and p.name.endswith(suffix)]
        )
    else:
        suffix = f"{method}{round_id}.csv"
        candidates = sorted([p for p in stage1_dir.glob("*.csv") if p.name.endswith(suffix)])
    if not candidates:
        header = f"query_type={query_type}, " if query_type else ""
        raise FileNotFoundError(
            f"未找到 stage1 产物: {header}method={method}, round={round_id}, dir={stage1_dir}"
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
        # format: stage1:method=混合,round=1[,query_type=...] 
        payload = s.split(":", 1)[1]
        kv = {}
        for part in payload.split(","):
            part = part.strip()
            if not part or "=" not in part:
                continue
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()
        method = kv.get("method", "")
        round_id = int(kv.get("round", "1"))
        query_type = kv.get("query_type")
        if not method:
            raise ValueError(f"stage1 引用缺少 method: {s}")
        return _find_stage1_file(layout["qa_generated"], method, round_id, query_type=query_type)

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
    df = pd.DataFrame(jobs, columns=["输入地址", "输出地址"])
    config_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config_csv, index=False, encoding="utf-8-sig")
    return config_csv


def _split_1_0_stage3_metrics(value: Any) -> tuple[list[str], bool]:
    """Split normal 1.0 metrics from the video citation evaluator."""
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("1.0 stage3_evaluate.metrics 必须是字符串或列表")

    citation_aliases = {"citation", "citation_score", "citation_quality"}
    citation_enabled = any(item.lower() in citation_aliases for item in items)
    regular_metrics = [
        item for item in items if item.lower() not in citation_aliases
    ]
    if not regular_metrics and not citation_enabled:
        raise ValueError("1.0 stage3_evaluate.metrics 不能为空")
    return regular_metrics, citation_enabled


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
    if evaluation_version == "2.0":
        from run_regression_v2 import _run_dataset as run_v2_dataset

        return run_v2_dataset(
            project_root=project_root,
            dataset_yaml_path=dataset_yaml_path,
            run_id=run_id,
            regression_root=regression_root,
            run_date=run_date,
            old_run_id=old_run_id,
            delta_threshold=delta_threshold,
        )
    dataset_dir = dataset_yaml_path.parent.resolve()

    dataset_id = str(ds.get("dataset_id", dataset_dir.name)).strip() or dataset_dir.name
    layout = _build_layout((regression_root / run_id / dataset_id).resolve())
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
        cfg_yaml = _abs(dataset_dir, str(stage1.get("config_yaml", "")))
        if cfg_yaml is None:
            raise ValueError("stage1_rag.config_yaml 不能为空")

        token_env_name = str(stage1.get("access_token_env", "VIKNOW_ACCESS_TOKEN"))
        token = os.getenv(token_env_name, "").strip()
        if not token:
            raise ValueError(f"缺少环境变量 {token_env_name}，无法执行 stage1")

        cmd = [
            sys.executable,
            str((project_root / "scripts" / "answer_with_context_RAG.py").resolve()),
            "--config-yaml",
            str(cfg_yaml),
            "--access-token",
            token,
            "--output-dir",
            str(layout["qa_generated"]),
            "--log-dir",
            str(layout["logs"]),
            "--date",
            str(stage1.get("date", run_date)),
            "--max-workers",
            str(stage1.get("max_workers", 8)),
            "--timeout",
            str(stage1.get("timeout", 300)),
            "--retries",
            str(stage1.get("retries", 3)),
        ]
        if stage1.get("api_url"):
            cmd.extend(["--api-url", str(stage1.get("api_url"))])
        if stage1.get("style"):
            cmd.extend(["--style", str(stage1.get("style"))])
        if stage1.get("log_level"):
            cmd.extend(["--log-level", str(stage1.get("log_level"))])
        _run_cmd(cmd)

    # Stage 2
    stage2 = ds.get("stage2_siliconflow", {}) or {}
    stage2_enabled = bool(stage2.get("enabled", False))
    if stage2_enabled:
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

        default_metrics, default_citation = _split_1_0_stage3_metrics(
            stage3.get("metrics", [])
        )
        ragas_jobs: dict[tuple[str, ...], list[dict[str, str]]] = {}
        citation_jobs: list[dict[str, str]] = []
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
                if source.startswith("stage2:"):
                    print(f"[WARN] 跳过缺失的 stage2 输出: {source} ({e})")
                    continue
                raise
            target_name = str(job.get("target_name", "")).strip()
            if not target_name:
                raise ValueError(f"stage3 job 缺少 target_name: {job}")
            out = layout["eval_scores"] / target_name
            job_metric_value = job.get("metrics")
            if job_metric_value is None:
                regular_metrics = default_metrics
                citation_enabled = default_citation
            else:
                regular_metrics, citation_enabled = _split_1_0_stage3_metrics(
                    job_metric_value
                )
            if regular_metrics:
                ragas_jobs.setdefault(tuple(regular_metrics), []).append(
                    {"输入地址": str(src), "输出地址": str(out)}
                )
            if citation_enabled:
                citation_input = out if regular_metrics else src
                citation_jobs.append(
                    {"输入地址": str(citation_input), "输出地址": str(out)}
                )

        if not ragas_jobs and not citation_jobs:
            raise ValueError("stage3_evaluate 生成的 jobs 为空，可能所有 stage2 输出均被跳过")
        for group_index, (metric_names, metric_jobs) in enumerate(
            ragas_jobs.items(), start=1
        ):
            eval_cfg = _write_eval_config(
                metric_jobs,
                layout["eval_input"]
                / f"batch_ragas_metrics_{group_index}.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "batch_evaluate.py").resolve()),
                "--config-csv",
                str(eval_cfg),
                "--evaluation-version",
                "1.0",
                "--max-workers",
                str(stage3.get("max_workers", 8)),
                "--timeout",
                str(stage3.get("timeout", 600)),
                "--metrics",
                ",".join(metric_names),
            ]
            if stage3.get("answer_correctness_beta") is not None:
                cmd.extend(
                    [
                        "--answer-correctness-beta",
                        str(stage3.get("answer_correctness_beta")),
                    ]
                )
            if stage3.get("answer_correctness_mode") is not None:
                cmd.extend(
                    [
                        "--answer-correctness-mode",
                        str(stage3.get("answer_correctness_mode")),
                    ]
                )
            _run_cmd(cmd)

        if citation_jobs:
            citation_cfg = _write_eval_config(
                citation_jobs,
                layout["eval_input"] / "batch_citation_config.auto.csv",
            )
            cmd = [
                sys.executable,
                str((project_root / "scripts" / "evaluate_video_qa.py").resolve()),
                "--config-csv",
                str(citation_cfg),
                "--dataset-yaml",
                str(dataset_yaml_path),
            ]
            for video_root in stage3.get("video_roots", []) or []:
                cmd.extend(["--video-root", str(video_root)])
            _run_cmd(cmd)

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
            str((project_root / "scripts" / "generate_report.py").resolve()),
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
    project_root = Path(__file__).resolve().parent.parent

    master_config_path = _abs(project_root, args.config_yaml) or Path(args.config_yaml)
    master = _load_yaml(master_config_path)
    run_cfg = master.get("run", {}) or {}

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

    requested_run_id = args.run_id or run_cfg.get("run_id")
    run_state_path = Path(regression_root) / ".active_regression_run.json"
    run_signature = fingerprint(
        {
            "master_config_path": str(Path(master_config_path).resolve()),
            "master_config": master,
            "dataset_configs": {
                str(path.resolve()): path.read_text(encoding="utf-8")
                for path in dataset_yaml_paths
            },
        }
    )
    if requested_run_id:
        run_id = str(requested_run_id)
    else:
        try:
            previous_run = yaml.safe_load(run_state_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            previous_run = {}
        if not isinstance(previous_run, dict):
            previous_run = {}
        if (
            previous_run.get("status") == "running"
            and previous_run.get("config_fingerprint") == run_signature
            and previous_run.get("run_id")
        ):
            run_id = str(previous_run["run_id"])
            print(f"检测到未完成的回归任务，自动从 run_id={run_id} 恢复")
        else:
            run_id = _now_run_id()

    write_json_atomic(
        run_state_path,
        {
            "run_id": run_id,
            "status": "running",
            "config_fingerprint": run_signature,
        },
    )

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

    has_v1_dataset = any(
        str(_load_yaml(dataset_yaml).get("evaluation_version") or "").strip()
        == "1.0"
        for dataset_yaml in dataset_yaml_paths
    )
    if has_v1_dataset:
        print("\n===== 开始汇总 1.0 全部知识库指标均分 =====")
        run_root = Path(regression_root) / run_id
        metric_summary_csv = run_root / "全部知识库指标均分.csv"
        metric_summary = write_knowledgebase_metric_summary(
            run_root=run_root,
            output_csv=metric_summary_csv,
            output_excel=Path(summary_excel),
        )
        print(metric_summary.to_string(index=False))
        print(f"[OK] 1.0 全部知识库指标均分: {metric_summary_csv}")
    else:
        print("\n[SKIP] 本次没有 evaluation_version=1.0 数据集，跳过全部知识库指标均分")

    write_json_atomic(
        run_state_path,
        {
            "run_id": run_id,
            "status": "completed",
            "config_fingerprint": run_signature,
        },
    )
    print("\n✅ 回归任务完成")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
