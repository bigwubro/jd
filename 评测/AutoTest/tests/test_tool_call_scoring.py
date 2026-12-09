import json
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (str(PROJECT_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from evaluate_context_rule import (  # noqa: E402
    _score_knowledge_search,
    build_tool_usage_df,
    evaluate_row,
)
import evaluate_context_rule as tool_evaluator  # noqa: E402


def _knowledge_search_context() -> str:
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-first",
                    "function": {
                        "name": "knowledge_search",
                        "arguments": "{}",
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-first",
            "content": json.dumps(
                {"evidence": [{"id": "chunk-wrong"}]},
                ensure_ascii=False,
            ),
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-second",
                    "function": {
                        "name": "knowledge_search",
                        "arguments": "{}",
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-second",
            "content": json.dumps(
                {"evidence": [{"id": "chunk-expected"}]},
                ensure_ascii=False,
            ),
        },
    ]
    return json.dumps(messages, ensure_ascii=False)


class ToolCallScoringTests(unittest.TestCase):
    def test_knowledge_search_averages_top_k_f1_across_multiple_calls(self):
        row = pd.Series(
            {
                "chunk_id": "chunk-expected",
                "context": _knowledge_search_context(),
            }
        )

        result = _score_knowledge_search(row, "context", top_k=1)

        self.assertEqual(result["score"], 0.5)
        self.assertIn("2 calls mean", result["reason"])

    def test_missing_chunk_annotation_is_not_scored_as_zero(self):
        row = pd.Series(
            {
                "chunk_id": "",
                "context": _knowledge_search_context(),
            }
        )

        result = _score_knowledge_search(row, "context", top_k=1)

        self.assertIsNone(result["score"])

    def test_compact_result_has_only_scores_counts_and_audit_details(self):
        row = pd.Series(
            {
                "chunk_id": "chunk-expected",
                "context": _knowledge_search_context(),
            }
        )

        result = evaluate_row(
            row,
            model="unused",
            dimensions=["knowledge_search", "video_inspect"],
            context_column="context",
            search_top_k=1,
        )

        self.assertEqual(result["knowledge_search_score"], 0.5)
        self.assertEqual(result["knowledge_search_call_count"], 2)
        self.assertIsNone(result["video_inspect_score"])
        self.assertEqual(result["video_inspect_call_count"], 0)
        self.assertNotIn("knowledge_search_precision", result)
        self.assertIn("tool_call_details", result)

    def test_usage_output_only_contains_configured_tool_call_counts(self):
        frame = pd.DataFrame(
            [{"user_input": "q", "context": _knowledge_search_context()}]
        )

        usage = build_tool_usage_df(
            frame,
            "context",
            ["knowledge_search", "video_inspect"],
        )

        self.assertEqual(
            list(usage.columns),
            [
                "row_index",
                "user_input",
                "knowledge_search_call_count",
                "video_inspect_call_count",
            ],
        )
        self.assertEqual(usage.loc[0, "knowledge_search_call_count"], 2)
        self.assertEqual(usage.loc[0, "video_inspect_call_count"], 0)

    def test_main_writes_compact_score_columns_and_separate_audit(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source.csv"
            output = root / "output.csv"
            batch_config = root / "batch.csv"
            dataset_yaml = root / "dataset.yaml"
            pd.DataFrame(
                [
                    {
                        "user_input": "q",
                        "chunk_id": "chunk-expected",
                        "context": _knowledge_search_context(),
                        "knowledge_search_precision": 0.25,
                        "tool_call_details": "stale",
                    }
                ]
            ).to_csv(source, index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [{"输入地址": str(source), "输出地址": str(output)}]
            ).to_csv(batch_config, index=False, encoding="utf-8-sig")
            dataset_yaml.write_text(
                "stage3_evaluate:\n"
                "  tool_call:\n"
                "    context_column: context\n"
                "    knowledge_search_top_k: 1\n"
                "    dimensions: [knowledge_search, video_inspect]\n",
                encoding="utf-8",
            )
            args = argparse.Namespace(
                config_csv=str(batch_config),
                dataset_yaml=str(dataset_yaml),
                input_col="输入地址",
                output_col="输出地址",
                model=None,
                max_workers=1,
            )

            with (
                patch.object(tool_evaluator, "parse_args", return_value=args),
                patch.object(tool_evaluator, "_get_api_key", return_value="test"),
            ):
                exit_code = tool_evaluator.main()

            result = pd.read_csv(output, encoding="utf-8-sig")
            audit_path = root / "output_tool_call_details.json"
            audit_exists = audit_path.exists()

        self.assertEqual(exit_code, 0)
        self.assertIn("tool_call_score", result.columns)
        self.assertIn("knowledge_search_score", result.columns)
        self.assertIn("knowledge_search_call_count", result.columns)
        self.assertNotIn("video_inspect_score", result.columns)
        self.assertNotIn("video_inspect_call_count", result.columns)
        self.assertNotIn("knowledge_search_precision", result.columns)
        self.assertNotIn("tool_call_details", result.columns)
        self.assertEqual(result.loc[0, "knowledge_search_score"], 0.5)
        self.assertEqual(result.loc[0, "knowledge_search_call_count"], 2)
        self.assertTrue(audit_exists)


if __name__ == "__main__":
    unittest.main()
