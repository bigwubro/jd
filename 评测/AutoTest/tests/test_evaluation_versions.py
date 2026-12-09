import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation_versions import (  # noqa: E402
    normalize_evaluation_version,
    resolve_dataset_config,
)
from scripts.evaluation_models import get_evaluation_llm_config


class EvaluationVersionTests(unittest.TestCase):
    def test_evaluation_llm_config_uses_selected_model_and_records_parameters(self):
        with patch.dict(os.environ, {"OPENAI_MODEL": "test-judge-model"}):
            config = get_evaluation_llm_config()

        self.assertEqual(config["model"], "test-judge-model")
        self.assertEqual(config["temperature"], 0.1)
        self.assertEqual(config["max_tokens"], 8192)
        self.assertEqual(config["top_p"], 0.7)
        self.assertEqual(config["base_url"], "https://api.siliconflow.cn/v1/")

    def test_scores_json_records_evaluation_config(self):
        module_was_loaded = "evaluate_v2" in sys.modules
        with patch.dict(
            os.environ,
            {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"},
        ):
            import evaluate_v2
        if not module_was_loaded:
            self.addCleanup(sys.modules.pop, "evaluate_v2", None)

        evaluation_config = {"judge_llm": {"model": "test-judge-model"}}
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "scores.csv"
            evaluate_v2.pd.DataFrame(
                {
                    "user_input": ["question"],
                    "response": ["answer"],
                    "reference": ["reference"],
                    "synthesizer_name": ["test"],
                    "answer_correctness": [1.0],
                }
            ).to_csv(csv_path, index=False)

            with patch.object(
                evaluate_v2,
                "get_evaluation_metadata",
                return_value=evaluation_config,
            ):
                evaluate_v2.calculate_evaluation_score_from_csv(str(csv_path))

            with (Path(temp_dir) / "scores_scores.json").open(encoding="utf-8") as file:
                scores = json.load(file)

        self.assertEqual(scores["metadata"]["evaluation_config"], evaluation_config)

    def test_stage3_normalizes_correctness_column_and_drops_blank_headers(self):
        module_was_loaded = "evaluate_v2" in sys.modules
        with patch.dict(
            os.environ,
            {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"},
        ):
            import evaluate_v2
        if not module_was_loaded:
            self.addCleanup(sys.modules.pop, "evaluate_v2", None)

        metric = evaluate_v2.AnswerCoreCorrectness(mode="conclusion")
        metric.name = "answer_correctness(mode=conclusion)"
        result_df = evaluate_v2.pd.DataFrame(
            {
                "answer_correctness(mode=conclusion)(mode=conclusion)": [0.7],
                "answer_correctness(mode=conclusion)": [None],
                "Unnamed: 7": [1.0],
                "Unnamed: 8": [None],
                "user_input": ["question"],
            }
        )

        normalized = evaluate_v2.TestsetEvaluator._normalize_answer_correctness_columns(
            result_df, [metric]
        )
        cleaned = evaluate_v2.TestsetEvaluator._drop_blank_header_columns(normalized)

        self.assertCountEqual(cleaned.columns, ["answer_correctness", "user_input"])
        self.assertEqual(cleaned.loc[0, "answer_correctness"], 0.7)

    def test_answer_correctness_output_excludes_semantic_diagnostic(self):
        module_was_loaded = "evaluate_v2" in sys.modules
        with patch.dict(
            os.environ,
            {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"},
        ):
            import evaluate_v2
        if not module_was_loaded:
            self.addCleanup(sys.modules.pop, "evaluate_v2", None)

        metric = evaluate_v2.AnswerCoreCorrectness(mode="conclusion")
        metric.name = "answer_correctness"
        scores = evaluate_v2.pd.DataFrame(
            {
                "answer_correctness": [0.0],
                "answer_correctness_fbeta": [0.0],
                "answer_correctness_final": [0.0],
                "answer_correctness_semantic_similarity": [0.81],
            }
        )
        cleaned = evaluate_v2.TestsetEvaluator._normalize_answer_correctness_columns(
            scores, [metric]
        )

        self.assertCountEqual(cleaned.columns, ["answer_correctness"])

        multimode = scores.rename(columns={
            "answer_correctness_semantic_similarity": "answer_correctness(mode=conclusion)_semantic_similarity"
        })
        cleaned_multimode = evaluate_v2.TestsetEvaluator._drop_redundant_answer_correctness_columns(multimode)
        self.assertNotIn("answer_correctness(mode=conclusion)_semantic_similarity", cleaned_multimode.columns)

    def test_correctness_beta_does_not_call_similarity(self):
        from metrics.answer_correctness import AnswerCoreCorrectness
        from ragas.metrics._faithfulness import StatementGeneratorOutput

        for beta, expected in [(1.0, 2 / 3), (2.0, 5 / 9)]:
            with self.subTest(beta=beta):
                metric = AnswerCoreCorrectness(beta=beta)
                metric.llm = MagicMock()
                metric.answer_similarity = MagicMock()
                metric.answer_similarity.ascore = AsyncMock()
                metric.correctness_prompt = MagicMock()
                metric.correctness_prompt.generate = AsyncMock(
                    return_value=MagicMock(TP=[1], FP=[], FN=[1])
                )
                with patch.object(
                    metric, "_create_simplified_statements",
                    new=AsyncMock(return_value=StatementGeneratorOutput(statements=["fact"])),
                ):
                    score = asyncio.run(metric._ascore(
                        {"user_input": "question", "response": "answer", "reference": "reference"},
                        callbacks=None,
                    ))
                self.assertAlmostEqual(score, expected)
                metric.answer_similarity.ascore.assert_not_awaited()

    def test_correctness_score_points_and_audit_do_not_use_similarity(self):
        from metrics.answer_correctness import AnswerCoreCorrectness
        from ragas.metrics._faithfulness import StatementGeneratorOutput
        from scripts.audit_answer_correctness import evaluate_case

        row = {"user_input": "question", "response": "answer", "reference": "reference"}
        points_metric = AnswerCoreCorrectness(mode="score_points")
        points_metric.llm = MagicMock()
        with patch.object(points_metric, "_score_by_points", new=AsyncMock(return_value=0.75)):
            self.assertEqual(asyncio.run(points_metric._ascore(row, callbacks=None)), 0.75)

        metric = AnswerCoreCorrectness(beta=2.0)
        metric.llm = MagicMock()
        metric.correctness_prompt = MagicMock()
        metric.correctness_prompt.generate = AsyncMock(
            return_value=MagicMock(TP=[1], FP=[], FN=[1])
        )
        with patch.object(
            metric, "_create_simplified_statements",
            new=AsyncMock(return_value=StatementGeneratorOutput(statements=["fact"])),
        ):
            result = asyncio.run(evaluate_case(metric, row, capture_rendered_prompt=False))
        self.assertEqual(result["status"], "success")
        self.assertAlmostEqual(result["answer_correctness"], 5 / 9)
        self.assertNotIn("semantic_similarity", result)

    def test_v1_v2_resume_old_checkpoint_without_similarity_or_reevaluation(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"}):
            import evaluate
            import evaluate_v2

        for module in (evaluate, evaluate_v2):
            with self.subTest(version=module.__name__):
                evaluator = object.__new__(module.TestsetEvaluator)
                evaluator.metrics = []
                evaluator.config = {}
                metric = module.AnswerCoreCorrectness()
                dataset = MagicMock()
                dataset.to_pandas.return_value = module.pd.DataFrame({
                    "user_input": ["question"], "response": ["answer"], "reference": ["reference"],
                    "answer_correctness_semantic_similarity": [0.8],
                })
                values = {"answer_correctness": 0.6, "answer_correctness_semantic_similarity": 0.8}
                checkpoint = MagicMock()
                checkpoint.completed_results.return_value = {0: values}
                checkpoint.saved_results.return_value = {0: values}
                with patch.object(module, "evaluate") as evaluate_call:
                    result = evaluator.evaluate_dataset_with_llm(dataset, [metric], checkpoint=checkpoint)
                evaluate_call.assert_not_called()
                self.assertEqual(result.loc[0, "answer_correctness"], 0.6)
                self.assertNotIn("answer_correctness_semantic_similarity", result.columns)

    def test_v1_v2_new_checkpoints_do_not_store_similarity(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"}):
            import evaluate
            import evaluate_v2

        for module in (evaluate, evaluate_v2):
            with self.subTest(version=module.__name__):
                evaluator = object.__new__(module.TestsetEvaluator)
                evaluator.metrics = []
                evaluator.config = {}
                evaluator.llm = MagicMock()
                evaluator.embedding_model = MagicMock()
                evaluator.all_metric_names = ["answer_correctness"]
                metric = module.AnswerCoreCorrectness()
                dataset = MagicMock()
                dataset.to_pandas.return_value = module.pd.DataFrame({
                    "user_input": ["question"], "response": ["answer"], "reference": ["reference"],
                    "retrieved_contexts": [[]], "reference_contexts": [[]],
                })
                checkpoint = MagicMock()
                checkpoint.completed_results.return_value = {}
                checkpoint.saved_results.return_value = {}

                def mock_evaluate(**kwargs):
                    kwargs["on_row_complete"](0, {"answer_correctness": 0.6}, False, "")
                    result = MagicMock()
                    result.to_pandas.return_value = module.pd.DataFrame({
                        "user_input": ["question"], "answer_correctness": [0.6],
                    })
                    return result

                with patch.object(module, "evaluate", side_effect=mock_evaluate):
                    result = evaluator.evaluate_dataset_with_llm(dataset, [metric], checkpoint=checkpoint)
                saved_results = [call.args[2] for call in checkpoint.record.call_args_list]
                self.assertTrue(saved_results)
                self.assertTrue(all("answer_correctness_semantic_similarity" not in item for item in saved_results))
                self.assertEqual(result.loc[0, "answer_correctness"], 0.6)

    def test_v1_v2_reuse_persisted_checkpoint_with_old_similarity(self):
        from ragas import EvaluationDataset
        from scripts.regression_checkpoint import dataframe_checkpoint

        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"}):
            import evaluate
            import evaluate_v2

        for module in (evaluate, evaluate_v2):
            with self.subTest(version=module.__name__), tempfile.TemporaryDirectory() as temp_dir:
                dataset = EvaluationDataset.from_list([{
                    "user_input": "question", "response": "answer", "reference": "reference",
                }])
                params = {
                    "input_path": Path(temp_dir) / "input.csv",
                    "output_path": Path(temp_dir) / "output.csv",
                    "stage": module.__name__, "frame": dataset.to_pandas(), "config": {},
                }
                old_checkpoint = dataframe_checkpoint(**params)
                old_checkpoint.record(0, "success", {
                    "answer_correctness": 0.6, "answer_correctness_semantic_similarity": 0.8,
                })
                checkpoint = dataframe_checkpoint(**params)
                evaluator = object.__new__(module.TestsetEvaluator)
                evaluator.metrics = []
                evaluator.config = {}
                with patch.object(module, "evaluate") as evaluate_call:
                    result = evaluator.evaluate_dataset_with_llm(
                        dataset, [module.AnswerCoreCorrectness()], checkpoint=checkpoint
                    )
                evaluate_call.assert_not_called()
                self.assertEqual(result.loc[0, "answer_correctness"], 0.6)
                self.assertNotIn("answer_correctness_semantic_similarity", result.columns)

    def test_v1_v2_csv_and_json_drop_old_answer_similarity_only(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"}):
            import evaluate
            import evaluate_v2

        for module in (evaluate, evaluate_v2):
            with self.subTest(version=module.__name__), tempfile.TemporaryDirectory() as temp_dir:
                csv_path = Path(temp_dir) / "scores.csv"
                scores = module.pd.DataFrame({
                    "user_input": ["question"], "response": ["answer"], "reference": ["reference"],
                    "answer_correctness": [0.6], "answer_correctness_semantic_similarity": [0.8],
                    "other_semantic_similarity": [0.9],
                })
                scores.to_csv(csv_path, index=False)
                evaluator = object.__new__(module.TestsetEvaluator)
                evaluator.metrics = []
                evaluator.config = {}
                evaluator.update_csv_with_metrics(str(csv_path), scores)
                written = module.pd.read_csv(csv_path)
                self.assertNotIn("answer_correctness_semantic_similarity", written.columns)
                self.assertEqual(written.loc[0, "other_semantic_similarity"], 0.9)
                scores.to_csv(csv_path, index=False)
                result = module.calculate_evaluation_score_from_csv(str(csv_path))
                self.assertNotIn("answer_correctness_semantic_similarity", result["overall"])
                self.assertEqual(result["overall"]["answer_correctness"], 0.6)

    def test_answer_correctness_metric_is_built_once_for_supported_names(self):
        module_was_loaded = "evaluate_v2" in sys.modules
        with patch.dict(
            os.environ,
            {"SILICONFLOW_API_KEY": "test-key", "EMBEDDING_API_KEY": "test-key"},
        ):
            import evaluate_v2
        if not module_was_loaded:
            self.addCleanup(sys.modules.pop, "evaluate_v2", None)

        for configured_name in ("answer_correctness", "ner_faithfulness"):
            with self.subTest(metric=configured_name):
                evaluator = object.__new__(evaluate_v2.TestsetEvaluator)
                evaluator.config = {"metrics": [configured_name]}
                evaluator.language = "chinese"
                metric = MagicMock()
                metric.mode = "conclusion"

                def close_prompt_adaptation(coroutine):
                    coroutine.close()
                    return {}

                with (
                    patch.object(
                        evaluate_v2, "AnswerCoreCorrectness", return_value=metric
                    ) as metric_factory,
                    patch.object(
                        evaluate_v2.asyncio,
                        "run",
                        side_effect=close_prompt_adaptation,
                    ),
                ):
                    built_metrics = evaluator.build_metrics()

                self.assertEqual(built_metrics, [metric])
                metric_factory.assert_called_once_with(mode="conclusion")

    def test_stage1_generators_are_isolated_by_version(self):
        v1_runner = (PROJECT_ROOT / "scripts" / "run_regression.py").read_text(
            encoding="utf-8-sig"
        )
        v2_runner = (
            PROJECT_ROOT / "scripts" / "run_regression_v2.py"
        ).read_text(encoding="utf-8-sig")
        v1_generator = (
            PROJECT_ROOT / "scripts" / "answer_with_context_RAG.py"
        ).read_text(encoding="utf-8-sig")
        v2_generator = (
            PROJECT_ROOT / "scripts" / "answer_with_context_RAG_v2.py"
        ).read_text(encoding="utf-8-sig")

        self.assertIn('"answer_with_context_RAG.py"', v1_runner)
        self.assertNotIn('"--agent-model"', v1_runner)
        self.assertIn('"answer_with_context_RAG_v2.py"', v2_runner)
        self.assertIn('"--agent-model"', v2_runner)
        self.assertIn('"--input-csv"', v2_runner)
        self.assertIn('"--rounds"', v2_runner)
        self.assertIn('"--trace-name"', v2_runner)
        self.assertNotIn('"--method"', v2_runner)
        self.assertIn("/api/dialog-service/answer_with_context", v1_generator)
        self.assertIn("payload_wrapped", v1_generator)
        self.assertIn("/api/v1/eval/runs", v2_generator)
        self.assertIn('"agent_model": agent_model', v2_generator)
        self.assertNotIn('"--config-yaml"', v2_generator)
        self.assertNotIn('"--method"', v2_generator)

    def test_v1_error_analysis_is_current_run_first(self):
        runner = (PROJECT_ROOT / "scripts" / "run_regression.py").read_text(
            encoding="utf-8-sig"
        )
        self.assertIn("old_run_ref: str | None", runner)
        self.assertIn('output_dir / "错题统计数量.csv"', runner)
        self.assertIn(
            "if selected_old is None or old_run_label is None:",
            runner,
        )
        self.assertIn("仅生成当前回归错题统计", runner)

    def test_missing_version_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "缺少必填字段 evaluation_version"):
            normalize_evaluation_version(None)

    def test_unknown_version_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "不支持的 evaluation_version"):
            normalize_evaluation_version("3.0")

    def test_dataset_config_is_used_without_merging_defaults(self):
        raw = {
            "evaluation_version": "2.0",
            "stage3_evaluate": {
                "max_workers": 12,
                "metrics": ["answer_correctness"],
            },
        }
        version, resolved = resolve_dataset_config(raw)

        self.assertEqual(version, "2.0")
        self.assertEqual(resolved, raw)
        self.assertIsNot(resolved, raw)
        self.assertNotIn("timeout", resolved["stage3_evaluate"])

    def test_all_repository_testsets_declare_supported_versions(self):
        pipeline_paths = sorted(
            (PROJECT_ROOT / "config").glob("*/testset.pipeline.yaml")
        )
        self.assertTrue(pipeline_paths)
        for path in pipeline_paths:
            with self.subTest(path=path):
                with path.open("r", encoding="utf-8-sig") as file:
                    config = yaml.safe_load(file) or {}
                self.assertIn(config.get("evaluation_version"), {"1.0", "2.0"})
                stage3 = config.get("stage3_evaluate") or {}
                self.assertIsInstance(stage3.get("max_workers"), int)
                self.assertIsInstance(stage3.get("timeout"), int)
                if config.get("evaluation_version") == "1.0":
                    metrics = stage3.get("metrics")
                    self.assertIsInstance(metrics, list)
                    self.assertTrue(metrics)
                if config.get("evaluation_version") == "2.0":
                    stage1 = config.get("stage1_rag") or {}
                    self.assertTrue(str(stage1.get("agent_model", "")).strip())
                    self.assertNotIn("config_yaml", stage1)
                    self.assertNotIn("method", stage1)
                    self.assertTrue(str(stage1.get("trace_name", "")).strip())
                    self.assertIsInstance(stage1.get("rounds"), int)
                    self.assertGreaterEqual(stage1["rounds"], 1)
                    metrics = stage3.get("metrics") or []
                    self.assertNotIn("context_rule", metrics)
                    self.assertNotIn("context_rule", stage3)
                    if "tool_call" in metrics:
                        self.assertIsInstance(stage3.get("tool_call"), dict)


if __name__ == "__main__":
    unittest.main()
