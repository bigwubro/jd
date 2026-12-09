import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from ragas.dataset_schema import EvaluationDataset

from metrics.context_metrics import ContextPrecision


class _DummyMetric:
    def __init__(self, name: str):
        self.name = name


class _FakeResult:
    def __init__(self, dataset, metrics):
        self._frame = dataset.to_pandas()
        for metric in metrics:
            self._frame[metric.name] = 0.5

    def to_pandas(self):
        return self._frame


class EvaluationRoutingTests(unittest.TestCase):
    def test_v1_metric_groups_expand_in_declaration_order(self):
        evaluate_module = importlib.import_module("evaluate")
        evaluator = evaluate_module.TestsetEvaluator.__new__(
            evaluate_module.TestsetEvaluator
        )
        evaluator.config = {
            "metrics": [
                "answer_correctness",
                "context_metrics",
                "reliability_metrics",
            ]
        }

        self.assertEqual(
            evaluator.configured_metric_names(),
            [
                "answer_correctness",
                "context_precision",
                "evidence_consistency",
                "all_citation_completeness",
            ],
        )

    def test_v1_unknown_metric_is_rejected(self):
        evaluate_module = importlib.import_module("evaluate")
        evaluator = evaluate_module.TestsetEvaluator.__new__(
            evaluate_module.TestsetEvaluator
        )
        evaluator.config = {"metrics": ["unknown_metric"]}

        with self.assertRaisesRegex(ValueError, "不支持的 1.0 metric"):
            evaluator.configured_metric_names()

    def test_refusals_only_receive_correctness_and_empty_receives_none(self):
        evaluate_module = importlib.import_module("evaluate")
        dataset = EvaluationDataset.from_list(
            [
                {
                    "user_input": "q1",
                    "response": "完整回答",
                    "reference": "标准答案",
                    "reference_contexts": ["r1"],
                    "retrieved_contexts": ["c1"],
                },
                {
                    "user_input": "q2",
                    "response": "已回答一部分。文档未说明其余内容。",
                    "reference": "标准答案",
                    "reference_contexts": ["r2"],
                    "retrieved_contexts": ["c2"],
                },
                {
                    "user_input": "q3",
                    "response": "抱歉，无法回答这个问题。",
                    "reference": "标准答案",
                    "reference_contexts": ["r3"],
                    "retrieved_contexts": ["c3"],
                },
                {
                    "user_input": "q4",
                    "response": "",
                    "reference": "标准答案",
                    "reference_contexts": ["r4"],
                    "retrieved_contexts": ["c4"],
                },
            ]
        )
        evaluator = evaluate_module.TestsetEvaluator.__new__(
            evaluate_module.TestsetEvaluator
        )
        evaluator.llm = None
        evaluator.embedding_model = None
        evaluator.config = {"timeout": 1}
        context_metric = ContextPrecision()
        correctness_metric = _DummyMetric("answer_correctness")
        evidence_metric = _DummyMetric("evidence_consistency")
        call_sizes = []

        def fake_evaluate(*, dataset, metrics, **_kwargs):
            call_sizes.append((tuple(metric.name for metric in metrics), len(dataset)))
            return _FakeResult(dataset, metrics)

        with patch.object(evaluate_module, "evaluate", side_effect=fake_evaluate):
            result = evaluator.evaluate_dataset_with_llm(
                dataset,
                [context_metric, correctness_metric, evidence_metric],
            )

        self.assertEqual(call_sizes[0], (("context_precision",), 2))
        self.assertEqual(
            call_sizes[1],
            (("evidence_consistency",), 2),
        )
        self.assertEqual(call_sizes[2], (("answer_correctness",), 3))
        self.assertTrue((result.loc[:1, "context_precision"] == 0.5).all())
        self.assertTrue(pd.isna(result.loc[2, "context_precision"]))
        self.assertTrue(pd.isna(result.loc[3, "context_precision"]))
        self.assertEqual(result.loc[2, "answer_correctness"], 0.5)
        self.assertTrue(pd.isna(result.loc[3, "answer_correctness"]))
        self.assertTrue(pd.isna(result.loc[2, "evidence_consistency"]))
        self.assertTrue(pd.isna(result.loc[3, "evidence_consistency"]))

    def test_rerun_clears_stale_non_applicable_evidence_score(self):
        evaluate_module = importlib.import_module("evaluate")
        evaluator = evaluate_module.TestsetEvaluator.__new__(
            evaluate_module.TestsetEvaluator
        )
        original = pd.DataFrame(
            {
                "user_input": ["q1"],
                "response": ["抱歉，无法回答。"],
                "reference": ["标准答案"],
                "evidence_consistency": [0.9],
                "context_precision": [0.8],
                "question_coverage": [0.7],
            }
        )
        metrics = pd.DataFrame(
            {
                "user_input": ["q1"],
                "answer_status": ["refused"],
                "evidence_consistency": [pd.NA],
                "context_precision": [pd.NA],
                "question_coverage": [pd.NA],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "scores.csv"
            original.to_csv(output_path, index=False, encoding="utf-8")
            evaluator.update_csv_with_metrics(str(output_path), metrics)
            updated = pd.read_csv(output_path, encoding="utf-8")

        self.assertEqual(updated.loc[0, "answer_status"], "refused")
        self.assertTrue(pd.isna(updated.loc[0, "evidence_consistency"]))
        self.assertTrue(pd.isna(updated.loc[0, "context_precision"]))
        self.assertTrue(pd.isna(updated.loc[0, "question_coverage"]))

    def test_rerun_clears_stale_empty_answer_correctness(self):
        evaluate_module = importlib.import_module("evaluate")
        evaluator = evaluate_module.TestsetEvaluator.__new__(
            evaluate_module.TestsetEvaluator
        )
        original = pd.DataFrame(
            {
                "user_input": ["q1"],
                "response": [""],
                "reference": ["标准答案"],
                "answer_correctness": [0.9],
            }
        )
        metrics = pd.DataFrame(
            {
                "user_input": ["q1"],
                "answer_status": ["empty"],
                "answer_correctness": [pd.NA],
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "scores.csv"
            original.to_csv(output_path, index=False, encoding="utf-8")
            evaluator.update_csv_with_metrics(str(output_path), metrics)
            updated = pd.read_csv(output_path, encoding="utf-8")

        self.assertTrue(pd.isna(updated.loc[0, "answer_correctness"]))


if __name__ == "__main__":
    unittest.main()
