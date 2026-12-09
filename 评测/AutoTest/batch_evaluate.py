"""Batch evaluate multiple CSVs using the existing evaluate.py logic.

Requirements implemented:
- Accept a batch CSV through --config-csv, or one input/output pair directly.
- Each row maps:
    - column "输入地址" -> config.yaml testset_evaluator.input
    - column "输出地址" -> config.yaml testset_evaluator.output
- For each row, run RAGAS evaluation via evaluate.TestsetEvaluator without modifying evaluate.py.
- Ensure output directory exists before writing.

Usage:
    python batch_evaluate.py --config-csv path/to/batch_evaluate_config.csv
    python batch_evaluate.py --input path/to/input.csv --output path/to/scores.csv

Notes:
- This script imports `evaluate.py`, which initializes the LLM/embeddings at import time.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

import pandas as pd
from loguru import logger


# Expected header names in the config CSV
INPUT_COL = "输入地址"
OUTPUT_COL = "输出地址"


def _normalize_path(value: str) -> str:
    """Normalize paths read from CSV.

    The sample CSV sometimes wraps values like:
        "C:\\path\\file.csv"
    or includes extra quotes.
    """
    if value is None:
        return ""
    s = str(value).strip()

    # Remove surrounding triple quotes ("""...") if present
    if s.startswith('"""') and s.endswith('"""') and len(s) >= 6:
        s = s[3:-3]

    # Remove single or double surrounding quotes
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1]

    return s.strip()


def _ensure_parent_dir(file_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(file_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def load_batch_config(
    csv_path: str,
    *,
    input_col: str = INPUT_COL,
    output_col: str = OUTPUT_COL,
) -> List[Tuple[str, str]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Batch config CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")

    missing = [c for c in [input_col, output_col] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Batch config CSV missing columns: {missing}. "
            f"Found columns: {df.columns.tolist()}"
        )

    pairs: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        input_path = _normalize_path(row[input_col])
        output_path = _normalize_path(row[output_col])
        if not input_path or not output_path:
            continue
        pairs.append((input_path, output_path))

    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one or more CSVs with evaluate.py"
    )
    parser.add_argument(
        "--config-csv",
        default=None,
        help="Batch config CSV mapping input and output paths",
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        default=None,
        help="Evaluate one input CSV directly (requires --output)",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="Score CSV output path for --input",
    )
    parser.add_argument(
        "--input-col",
        default=INPUT_COL,
        help=f"Input path column name (default: {INPUT_COL})",
    )
    parser.add_argument(
        "--output-col",
        default=OUTPUT_COL,
        help=f"Output path column name (default: {OUTPUT_COL})",
    )
    parser.add_argument(
        "--context-only",
        action="store_true",
        help="Only recompute context precision/recall and preserve other scores",
    )
    parser.add_argument(
        "--evaluation-version",
        choices=("1.0", "2.0"),
        default="1.0",
        help="Evaluator implementation to use (default: 1.0)",
    )
    parser.add_argument(
        "--ragas-model",
        default=None,
        help="Explicit Stage 3 Ragas judge model; DeepSeek V3.2 selects legacy correctness for 2.0",
    )
    parser.add_argument(
        "--answer-correctness-beta",
        type=float,
        default=None,
        help="Override testset_evaluator.answer_correctness_beta",
    )
    parser.add_argument(
        "--answer-correctness-mode",
        choices=("conclusion", "score_points"),
        default=None,
        help="Override testset_evaluator.answer_correctness_mode",
    )
    parser.add_argument(
        "--answer-correctness-modes",
        default=None,
        help="Comma-separated answer correctness modes to run together",
    )
    parser.add_argument(
        "--correctness-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override testset_evaluator.correctness_only",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="Comma-separated metric names or metric groups",
    )
    parser.add_argument(
        "--context-column",
        default=None,
        help="Explicit CSV column to use as evidence text contexts (default: retrieved_contexts)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Override concurrent workers",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override timeout in seconds",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Evaluator clients are initialized during import, so apply the per-run
    # model before importing them. A missing option preserves existing behavior.
    if args.ragas_model is not None:
        model = args.ragas_model.strip()
        if not model:
            raise ValueError("--ragas-model must not be empty")
        os.environ["OPENAI_MODEL"] = model

    if bool(args.input_path) != bool(args.output_path):
        raise ValueError("--input 和 --output 必须同时提供")
    if args.input_path and args.config_csv:
        raise ValueError("单文件模式（--input/--output）不能同时使用 --config-csv")

    if args.input_path:
        pairs = [(args.input_path, args.output_path)]
    elif args.config_csv:
        pairs = load_batch_config(
            args.config_csv,
            input_col=args.input_col,
            output_col=args.output_col,
        )
    else:
        raise ValueError(
            "请指定 --config-csv 批量配置，或用 --input 和 --output 评测单个 CSV"
        )
    if not pairs:
        logger.warning(f"No valid rows found in batch config: {args.config_csv}")
        return 0

    if args.evaluation_version == "2.0":
        from evaluate_v2 import (
            TestsetEvaluator,
            calculate_evaluation_score_from_csv,
        )
        from metrics.v2_context_metrics import ContextPrecision
    else:
        from evaluate import TestsetEvaluator, calculate_evaluation_score_from_csv
        from metrics.context_metrics import ContextPrecision

    job_source = args.config_csv or "single-input mode"
    logger.info(f"Loaded {len(pairs)} evaluation jobs from: {job_source}")

    evaluator_overrides = {}
    if args.ragas_model is not None and args.evaluation_version == "2.0":
        evaluator_overrides["ragas_model"] = args.ragas_model.strip()
    if args.answer_correctness_beta is not None:
        evaluator_overrides["answer_correctness_beta"] = args.answer_correctness_beta
    if args.answer_correctness_mode is not None:
        evaluator_overrides["answer_correctness_mode"] = args.answer_correctness_mode
    if args.answer_correctness_modes is not None:
        modes = [item.strip() for item in args.answer_correctness_modes.split(",") if item.strip()]
        evaluator_overrides["answer_correctness_modes"] = modes
    if args.max_workers is not None:
        if args.max_workers < 1:
            raise ValueError("--max-workers must be at least 1")
        evaluator_overrides["max_workers"] = args.max_workers
    if args.timeout is not None:
        if args.timeout < 1:
            raise ValueError("--timeout must be at least 1")
        evaluator_overrides["timeout"] = args.timeout
    if args.metrics is not None:
        evaluator_overrides["metrics"] = [
            item.strip() for item in args.metrics.split(",") if item.strip()
        ]
        evaluator_overrides["correctness_only"] = False
    elif args.correctness_only is not None:
        evaluator_overrides["correctness_only"] = args.correctness_only
    if args.context_column is not None:
        evaluator_overrides["context_column"] = args.context_column

    evaluator = TestsetEvaluator(config_overrides=evaluator_overrides)
    if args.context_only:
        if args.evaluation_version != "1.0":
            raise ValueError("--context-only 仅适用于 evaluation_version=1.0")
        evaluator.metrics = [
            metric
            for metric in evaluator.metrics
            if isinstance(metric, ContextPrecision)
        ]
        evaluator.all_metric_names = [
            "context_precision",
            "context_recall",
            "context_precision_max_denominator",
            "context_evaluation_status",
        ]

    failed: List[Tuple[str, str, str]] = []

    for idx, (input_path, output_path) in enumerate(pairs, start=1):
        logger.info(f"[{idx}/{len(pairs)}] Evaluating input: {input_path}")
        logger.info(f"[{idx}/{len(pairs)}] Output will be: {output_path}")

        try:
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"Input CSV not found: {input_path}")

            _ensure_parent_dir(output_path)

            # Update evaluator config in-memory (do NOT edit config.yaml)
            evaluator.config["input"] = input_path
            evaluator.config["output"] = output_path

            produced_output = evaluator.test_evaluation()
            calculate_evaluation_score_from_csv(produced_output)

        except Exception as e:
            msg = str(e)
            logger.exception(f"Job failed for input={input_path} output={output_path}: {msg}")
            failed.append((input_path, output_path, msg))
            continue

    if failed:
        logger.error("Some jobs failed:")
        for input_path, output_path, msg in failed:
            logger.error(f"- input={input_path} output={output_path} error={msg}")
        return 2

    logger.info("All batch evaluation jobs completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
