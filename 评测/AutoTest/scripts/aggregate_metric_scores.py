#!/usr/bin/env python3
"""Aggregate Stage3 metric means across all knowledge-base datasets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

try:
    from .generate_report import (
        ANSWER_STATUS_COUNT_COLUMNS,
        ANSWER_STATUSES,
        METRIC_COLUMNS,
        available_metric_columns,
        discover_score_csvs,
        load_scores,
    )
except ImportError:  # Direct execution: python scripts/aggregate_metric_scores.py
    from generate_report import (
        ANSWER_STATUS_COUNT_COLUMNS,
        ANSWER_STATUSES,
        METRIC_COLUMNS,
        available_metric_columns,
        discover_score_csvs,
        load_scores,
    )


LOGGER = logging.getLogger("aggregate_metric_scores")
KNOWLEDGEBASE_COL = "知识库"
QUESTION_COUNT_COL = "问题数"
SCORE_FILE_COUNT_COL = "评分文件数"
ANSWER_RECORD_COUNT_COL = "回答记录数"
EVIDENCE_APPLICABLE_COUNT_COL = "除正确性外指标适用记录数"
SUMMARY_EVALUATION_VERSION = "1.0"


def _dataset_evaluation_version(dataset_dir: Path) -> str | None:
    """Read the evaluation version persisted with a dataset run."""
    for config_name in ("run_metadata.yaml", "resolved_pipeline.yaml"):
        config_path = dataset_dir / config_name
        if not config_path.exists():
            continue
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            LOGGER.warning("无法读取数据集版本元数据 %s: %s", config_path, exc)
            continue
        if not isinstance(config, dict):
            LOGGER.warning("数据集版本元数据不是 YAML 映射，已忽略: %s", config_path)
            continue
        version = str(config.get("evaluation_version") or "").strip()
        if version:
            return version
    return None


def _dataset_score_dirs(run_root: Path) -> list[tuple[str, Path]]:
    results: list[tuple[str, Path]] = []
    if not run_root.exists():
        raise FileNotFoundError(f"回归任务目录不存在: {run_root}")
    for dataset_dir in sorted(
        (path for path in run_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    ):
        version = _dataset_evaluation_version(dataset_dir)
        if version != SUMMARY_EVALUATION_VERSION:
            if version:
                LOGGER.info(
                    "跳过 evaluation_version=%s 的数据集，不计入 %s 汇总: %s",
                    version,
                    SUMMARY_EVALUATION_VERSION,
                    dataset_dir.name,
                )
            else:
                LOGGER.warning(
                    "数据集缺少 evaluation_version 元数据，不计入 %s 汇总: %s",
                    SUMMARY_EVALUATION_VERSION,
                    dataset_dir,
                )
            continue
        scores_dir = dataset_dir / "evaluation_data" / "scores"
        if scores_dir.exists():
            results.append((dataset_dir.name, scores_dir))
    return results


def build_knowledgebase_metric_summary(run_root: Path) -> pd.DataFrame:
    """Build the 1.0-only per-KB and overall metric summary."""
    dataset_frames: list[tuple[str, int, pd.DataFrame]] = []
    all_frames: list[pd.DataFrame] = []

    for dataset_name, scores_dir in _dataset_score_dirs(run_root):
        score_files = discover_score_csvs(scores_dir)
        frames: list[pd.DataFrame] = []
        for parsed, score_path in score_files:
            try:
                frames.append(load_scores(score_path, parsed))
            except (OSError, ValueError) as exc:
                LOGGER.warning("跳过无法汇总的评分文件 %s: %s", score_path, exc)
        if not frames:
            continue
        dataset_scores = pd.concat(frames, ignore_index=True)
        dataset_frames.append((dataset_name, len(score_files), dataset_scores))
        tagged = dataset_scores.copy()
        tagged[KNOWLEDGEBASE_COL] = dataset_name
        all_frames.append(tagged)

    if not all_frames:
        raise FileNotFoundError(
            f"未找到可汇总的 evaluation_version={SUMMARY_EVALUATION_VERSION} "
            f"Stage3 评分 CSV: {run_root}"
        )

    combined = pd.concat(all_frames, ignore_index=True)
    metric_columns = available_metric_columns(combined)
    if not metric_columns:
        raise ValueError("所有知识库评分文件中均没有有效数值指标")

    rows: list[dict[str, object]] = []
    pooled_per_question: list[pd.DataFrame] = []
    for dataset_name, score_file_count, dataset_scores in dataset_frames:
        # Multiple rounds/files for the same question are averaged first so a
        # question is not overweighted merely because it has more score files.
        per_question = (
            dataset_scores.groupby("user_input", as_index=False)[metric_columns]
            .mean()
        )
        tagged_questions = per_question.copy()
        tagged_questions[KNOWLEDGEBASE_COL] = dataset_name
        pooled_per_question.append(tagged_questions)

        means = per_question[metric_columns].mean(skipna=True)
        row: dict[str, object] = {
            KNOWLEDGEBASE_COL: dataset_name,
            QUESTION_COUNT_COL: int(per_question["user_input"].nunique()),
            SCORE_FILE_COUNT_COL: score_file_count,
        }
        status_counts = dataset_scores["answer_status"].value_counts()
        row[ANSWER_RECORD_COUNT_COL] = int(len(dataset_scores))
        for status in ANSWER_STATUSES:
            row[ANSWER_STATUS_COUNT_COLUMNS[status]] = int(status_counts.get(status, 0))
        row[EVIDENCE_APPLICABLE_COUNT_COL] = (
            row[ANSWER_STATUS_COUNT_COLUMNS["answered"]]
            + row[ANSWER_STATUS_COUNT_COLUMNS["partial_answer"]]
        )
        row.update(means.to_dict())
        rows.append(row)

    summary = pd.DataFrame(rows)
    per_kb_metric_means = summary[metric_columns]
    equal_kb_row: dict[str, object] = {
        KNOWLEDGEBASE_COL: "全部知识库等权均值",
        QUESTION_COUNT_COL: int(summary[QUESTION_COUNT_COL].sum()),
        SCORE_FILE_COUNT_COL: int(summary[SCORE_FILE_COUNT_COL].sum()),
    }
    count_columns = [
        ANSWER_RECORD_COUNT_COL,
        *ANSWER_STATUS_COUNT_COLUMNS.values(),
        EVIDENCE_APPLICABLE_COUNT_COL,
    ]
    for column in count_columns:
        equal_kb_row[column] = int(summary[column].sum())
    equal_kb_row.update(per_kb_metric_means.mean(skipna=True).to_dict())

    pooled = pd.concat(pooled_per_question, ignore_index=True)
    pooled_row: dict[str, object] = {
        KNOWLEDGEBASE_COL: "全部问题加权均值",
        QUESTION_COUNT_COL: int(len(pooled)),
        SCORE_FILE_COUNT_COL: int(summary[SCORE_FILE_COUNT_COL].sum()),
    }
    for column in count_columns:
        pooled_row[column] = int(summary[column].sum())
    pooled_row.update(pooled[metric_columns].mean(skipna=True).to_dict())

    summary = pd.concat(
        [summary, pd.DataFrame([equal_kb_row, pooled_row])],
        ignore_index=True,
    )
    ordered_columns = [
        KNOWLEDGEBASE_COL,
        QUESTION_COUNT_COL,
        SCORE_FILE_COUNT_COL,
        *count_columns,
        *[column for column in METRIC_COLUMNS if column in metric_columns],
    ]
    return summary[ordered_columns]


def write_knowledgebase_metric_summary(
    *,
    run_root: Path,
    output_csv: Path,
    output_excel: Path | None = None,
    sheet_name: str = "知识库指标均分",
) -> pd.DataFrame:
    summary = build_knowledgebase_metric_summary(run_root)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_csv, index=False, encoding="utf-8-sig")

    if output_excel is not None:
        output_excel.parent.mkdir(parents=True, exist_ok=True)
        if output_excel.exists():
            with pd.ExcelWriter(
                output_excel,
                engine="openpyxl",
                mode="a",
                if_sheet_exists="replace",
            ) as writer:
                summary.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
                summary.to_excel(writer, sheet_name=sheet_name, index=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="汇总 evaluation_version=1.0 知识库的 Stage3 指标均分"
    )
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-excel", default=None)
    args = parser.parse_args()
    result = write_knowledgebase_metric_summary(
        run_root=Path(args.run_root),
        output_csv=Path(args.output_csv),
        output_excel=Path(args.output_excel) if args.output_excel else None,
    )
    print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
