from pathlib import Path
import tempfile
import unittest

import pandas as pd

from metrics.answer_status import (
    ANSWERED,
    EMPTY,
    PARTIAL_ANSWER,
    REFUSED,
    classify_answer_status,
)
from scripts.generate_report import ParsedName, build_answer_status_counts, load_scores


class AnswerStatusTests(unittest.TestCase):
    def test_empty_values(self):
        for value in (None, "", "  ", "[]", "null"):
            with self.subTest(value=value):
                self.assertEqual(classify_answer_status(value), EMPTY)

    def test_answered(self):
        self.assertEqual(
            classify_answer_status("根据文档，设备支持100 MHz带宽。"),
            ANSWERED,
        )

    def test_refused(self):
        for value in (
            "抱歉，无法回答这个问题。",
            "资料不足，无法确定。请提供更多信息。",
            "The context does not contain enough information, so I cannot answer.",
        ):
            with self.subTest(value=value):
                self.assertEqual(classify_answer_status(value), REFUSED)

    def test_partial_answer(self):
        self.assertEqual(
            classify_answer_status(
                "设备带宽为100 MHz。文档未说明是否支持外部时钟。"
            ),
            PARTIAL_ANSWER,
        )

    def test_status_summary_uses_counts_not_percentages(self):
        scores = pd.DataFrame(
            {
                "method": ["混合", "混合", "混合", "纯净"],
                "answer_status": [ANSWERED, ANSWERED, REFUSED, EMPTY],
            }
        )
        result = build_answer_status_counts(scores).set_index("method")
        self.assertEqual(result.loc["混合", "回答记录数"], 3)
        self.assertEqual(result.loc["混合", "回答数"], 2)
        self.assertEqual(result.loc["混合", "拒答数"], 1)
        self.assertEqual(result.loc["混合", "除正确性外指标适用记录数"], 2)
        self.assertEqual(result.loc["纯净", "空回答数"], 1)

    def test_old_score_csv_is_masked_using_current_applicability_rules(self):
        source = pd.DataFrame(
            {
                "user_input": ["q1", "q2"],
                "response": ["抱歉，无法回答。", ""],
                "answer_correctness": [0.2, 0.8],
                "context_precision": [0.7, 0.6],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "混合1.csv"
            source.to_csv(csv_path, index=False, encoding="utf-8-sig")
            scores = load_scores(csv_path, ParsedName("混合", 1))

        self.assertEqual(scores.loc[0, "answer_correctness"], 0.2)
        self.assertTrue(pd.isna(scores.loc[1, "answer_correctness"]))
        self.assertTrue(scores["context_precision"].isna().all())


if __name__ == "__main__":
    unittest.main()
