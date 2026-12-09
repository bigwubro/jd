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

# 新增：导入汇总函数
from csv_test_files import process_summary, SCORES_DIR_KEYWORDS

MIXED_FILE_PATTERN = re.compile(r"^混合(?P<round>\d+)\.csv$")
REQUIRED_COLUMNS = [
    "user_input",
    "retrieved_contexts",
    "reference_contexts",
    "response",
    "reference",
    "answer_correctness",
]


@dataclass
class SelectedRecord:
    user_input: str
    round_id: int
    answer_correctness: float
    retrieved_contexts: str
    reference_contexts: str
    response: str
    reference: str
    all_round_scores: list[float]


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
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        _validate_columns(df, csv_path)

        for row_idx, row in df.iterrows():
            user_input = _to_text(row.get("user_input")).strip()
            if not user_input:
                continue

            response_text = _to_text(row.get("response")).strip()
            score = _to_score(row.get("answer_correctness"))
            
            # 只要 response 为空，分数强制变成空（不删除、不跳过，只置空）
            if not response_text:
                score = None
                row["answer_correctness"] = None

            rec = {
                "round_id": round_id,
                "row_idx": int(row_idx),
                "user_input": user_input,
                "retrieved_contexts": _to_text(row.get("retrieved_contexts")),
                "reference_contexts": _to_text(row.get("reference_contexts")),
                "response": _to_text(row.get("response")),
                "reference": _to_text(row.get("reference")),
                "answer_correctness": score,  # 这里直接用处理后的 score
            }
            per_question.setdefault(user_input, []).append(rec)

    selected: dict[str, SelectedRecord] = {}
    for user_input, records in per_question.items():
        records_sorted = sorted(records, key=lambda r: (int(r["round_id"]), int(r["row_idx"])))
        chosen = _choose_normal_record(records_sorted)

        all_round_scores = [float(r["answer_correctness"]) for r in records_sorted if r["answer_correctness"] is not None]
        final_score = calculate_final_score(all_round_scores) if all_round_scores else None

        selected[user_input] = SelectedRecord(
            user_input=user_input,
            round_id=int(chosen["round_id"]),
            answer_correctness=final_score,
            retrieved_contexts=_to_text(chosen["retrieved_contexts"]),
            reference_contexts=_to_text(chosen["reference_contexts"]),
            response=_to_text(chosen["response"]),
            reference=_to_text(chosen["reference"]),
            all_round_scores=all_round_scores,
        )

    return selected


def _get_error_type(all_round_scores: list[float], threshold: float = 0.3) -> str:
    all_wrong = all(s < threshold for s in all_round_scores)
    return "确定性错题" if all_wrong else "概率性错题"


def _write_low_score_csv(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord],
    output_csv: Path
) -> None:
    rows = []
    for rec in selected_new.values():
        if rec.answer_correctness is not None and rec.answer_correctness < 0.3:
            error_type = _get_error_type(rec.all_round_scores)
            old_rec = selected_old.get(rec.user_input)
            both_wrong = "是" if (old_rec and old_rec.answer_correctness < 0.3) else "否"

            rows.append({
                "user_input": rec.user_input,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "错题类型": error_type,
                "两次都未答对": both_wrong,
                "各轮次分数": ", ".join(f"{s:.2f}" for s in rec.all_round_scores)
            })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(by=["answer_correctness", "user_input"], ascending=[True, True])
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

        if delta >= delta_threshold:
            increase_rows.append(row)
            if old_score < 0.3:
                up_old_low_count += 1
        elif delta <= -delta_threshold:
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
    low_score_count: int,
    up_old_low_count: int,
    down_drop_to_low_count: int,
    both_wrong_count: int,
    old_run_label: str,
    output_dir: Path
) -> None:
    stats_data = {
        "统计维度": [
            "低分错题集总数",
            f"对比{old_run_label}得分上升（旧分数<0.3）",
            f"对比{old_run_label}得分下降（旧≥0.3→新<0.3）",
            f"对比{old_run_label}两次都未答对"
        ],
        "数量": [
            low_score_count,
            up_old_low_count,
            down_drop_to_low_count,
            both_wrong_count
        ]
    }
    output_file = output_dir / f"对比{old_run_label}错题变化数量.csv"
    pd.DataFrame(stats_data).to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 错题变化统计: {output_file}")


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
    old_run_ref: str,
    dataset_name: str,
    delta_threshold: float = 0.3,
) -> None:
    """单数据集的错题分析函数（从原analyze_runs拆分）"""
    new_run_dir = _resolve_run_dir(root_dir, new_run_ref)
    old_run_dir = _resolve_run_dir(root_dir, old_run_ref)
    old_run_label = old_run_dir.name

    # 只分析指定名称的数据集
    new_datasets = _discover_dataset_dirs(new_run_dir)
    old_datasets = _discover_dataset_dirs(old_run_dir)
    
    new_ds = next((p for p in new_datasets if p.name == dataset_name), None)
    old_ds = next((p for p in old_datasets if p.name == dataset_name), None)
    
    if new_ds is None:
        print(f"[WARN] new run 中未找到数据集: {dataset_name}")
        return
    if old_ds is None:
        print(f"[WARN] old run 中未找到数据集: {dataset_name}")
        return

    print(f"\n[DATASET] {new_ds.name}")
    new_scores_dir = _find_scores_dir(new_ds)
    old_scores_dir = _find_scores_dir(old_ds)
    out_dir = _analysis_dir(new_ds, new_scores_dir)

    try:
        selected_new = _load_selected_mixed_scores(new_scores_dir)
    except FileNotFoundError:
        print(f"[WARN] new run 缺少混合评分文件，跳过: {new_scores_dir}")
        return

    try:
        selected_old = _load_selected_mixed_scores(old_scores_dir)
    except FileNotFoundError:
        print(f"[WARN] old run 缺少混合评分文件，跳过: {old_scores_dir}")
        return

    low_score_count = sum(1 for r in selected_new.values() if (r.answer_correctness is not None and r.answer_correctness < 0.3))

    low_score_csv = out_dir / "低分错题集.csv"
    _write_low_score_csv(selected_new, selected_old, low_score_csv)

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
        low_score_count=low_score_count,
        up_old_low_count=up_old_low_count,
        down_drop_to_low_count=down_drop_to_low_count,
        both_wrong_count=both_wrong_count,
        old_run_label=old_run_label,
        output_dir=out_dir
    )

    print(f"[OK] 低分错题集: {low_score_csv}")
    print(f"[OK] 得分上升题集: {up_csv}")
    print(f"[OK] 得分下降题集: {down_csv}")
    print(
        "[STAT] new_questions=%s, old_questions=%s, overlap=%s, low_score=%s, up=%s, down=%s, up_old_low=%s, down_drop_to_low=%s, both_wrong=%s"
        % (
            len(selected_new),
            len(selected_old),
            len(set(selected_new.keys()) & set(selected_old.keys())),
            low_score_count,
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


def _run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"\n[RUN] {' '.join(cmd)}")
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
        "qa_source": dataset_out_root / "qa_data" / "source",
        "qa_generated": dataset_out_root / "qa_data" / "generated",
        "eval_input": dataset_out_root / "evaluation_data" / "input",
        "eval_scores": dataset_out_root / "evaluation_data" / "scores",
        "plots": dataset_out_root / "evaluation_data" / "plots",
    }
    for p in layout.values():
        p.mkdir(parents=True, exist_ok=True)
    return layout


def _build_metadata(
    *,
    source_csv: Path,
    out_csv: Path,
    question_type_col: str,
    context_type_col: str,
) -> Path:
    df = pd.read_csv(source_csv, encoding="utf-8-sig")

    required = {"user_input", question_type_col, context_type_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"生成 metadata 失败，源CSV缺少列: {sorted(missing)} @ {source_csv}")

    md = (
        df[["user_input", question_type_col, context_type_col]]
        .copy()
        .rename(
            columns={
                question_type_col: "问题类型",
                context_type_col: "上下文类型",
            }
        )
    )
    md = md.dropna(subset=["user_input"]).drop_duplicates(subset=["user_input"], keep="first")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    md.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_csv


def _find_stage1_file(stage1_dir: Path, method: str, round_id: int) -> Path:
    suffix = f"{method}{round_id}.csv"
    candidates = sorted([p for p in stage1_dir.glob("*.csv") if p.name.endswith(suffix)])
    if not candidates:
        raise FileNotFoundError(f"未找到 stage1 产物: method={method}, round={round_id}, dir={stage1_dir}")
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
        # format: stage1:method=混合,round=1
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
        if not method:
            raise ValueError(f"stage1 引用缺少 method: {s}")
        return _find_stage1_file(layout["qa_generated"], method, round_id)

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
    ds = _load_yaml(dataset_yaml_path)
    dataset_dir = dataset_yaml_path.parent.resolve()

    dataset_id = str(ds.get("dataset_id", dataset_dir.name)).strip() or dataset_dir.name
    layout = _build_layout((regression_root / run_id / dataset_id).resolve())

    print(f"\n===== DATASET: {dataset_id} =====")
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

        jobs: list[dict[str, str]] = []
        for job in jobs_cfg:
            if not isinstance(job, dict):
                raise ValueError(f"stage3 job 非法: {job}")
            src = _resolve_source_ref(
                ref=str(job.get("source", "")),
                dataset_dir=dataset_dir,
                layout=layout,
            )
            target_name = str(job.get("target_name", "")).strip()
            if not target_name:
                raise ValueError(f"stage3 job 缺少 target_name: {job}")
            out = layout["eval_scores"] / target_name
            jobs.append({"输入地址": str(src), "输出地址": str(out)})

        eval_cfg = _write_eval_config(jobs, layout["eval_input"] / "batch_evaluate_config.auto.csv")
        cmd = [
            sys.executable,
            str((project_root / "batch_evaluate.py").resolve()),
            "--config-csv",
            str(eval_cfg),
        ]
        _run_cmd(cmd)

    # Stage 4
    stage4 = ds.get("stage4_report", {}) or {}
    if bool(stage4.get("enabled", True)):
        qa_cfg = ds.get("qa", {}) or {}
        source_qa_csv = _abs(dataset_dir, str(qa_cfg.get("source_qa_csv", "")))
        if source_qa_csv is None:
            raise ValueError("qa.source_qa_csv 不能为空")

        question_type_col = str(qa_cfg.get("question_type_column", "synthesizer_name"))
        context_type_col = str(qa_cfg.get("context_type_column", "上下文类型"))
        metadata_path = layout["qa_source"] / str(
            qa_cfg.get("metadata_filename", "问答对_metadata.csv")
        )
        _build_metadata(
            source_csv=source_qa_csv,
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
        ]
        filename_map = _abs(dataset_dir, stage4.get("filename_map"))
        if filename_map:
            cmd.extend(["--filename_map", str(filename_map)])
        if bool(stage4.get("no_report", False)):
            cmd.append("--no_report")
        _run_cmd(cmd)

    if old_run_id:
        print(f"\n===== 开始执行{dataset_id}数据集错题分析（new={run_id}, old={old_run_id}）=====")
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