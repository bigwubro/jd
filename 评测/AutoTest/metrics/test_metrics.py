import asyncio
import json
import math
import unittest

import numpy as np

from metrics.answer_relevance import (
    QuestionCoverage,
    RequirementAlignment,
    SubquestionCoverage,
)
from ragas.metrics._answer_relevance import ResponseRelevancy
from metrics.answer_reliability import (
    CitationAssessment,
    CitationCompleteness,
    hallucination_rate_from_faithfulness,
)
from metrics.context_metrics import (
    CompactContextBatchOutput,
    ContextPrecision,
    ContextRelevanceAssessment,
    JointContextEvaluationOutput,
    ReferenceClaimDecompositionOutput,
    ReferenceClaimSupport,
)
from metrics.professionalism import (
    AnswerProfessionalism,
    DimensionScore,
    ProfessionalismOutput,
)


class FakeJointContextPrompt:
    def __init__(self, output):
        self.output = output
        self.call_count = 0

    async def generate(self, **_kwargs):
        self.call_count += 1
        return self.output


class FakeReferenceClaimPrompt:
    def __init__(self, claims=None):
        self.claims = ["claim-a"] if claims is None else claims
        self.call_count = 0

    async def generate(self, **_kwargs):
        self.call_count += 1
        return ReferenceClaimDecompositionOutput(claims=self.claims)


class BatchedJointContextPrompt:
    def __init__(self, invalid_first=False):
        self.invalid_first = invalid_first
        self.call_count = 0
        self.batch_lengths = []

    async def generate(self, **kwargs):
        self.call_count += 1
        contexts = kwargs["data"].contexts
        self.batch_lengths.append(len(contexts))
        if self.invalid_first and self.call_count == 1:
            return CompactContextBatchOutput(
                relevant_context_indices=[len(contexts)],
                supported_claim_indices=[],
            )
        return CompactContextBatchOutput(
            relevant_context_indices=[
                index for index, context in enumerate(contexts) if "relevant" in context
            ],
            supported_claim_indices=(
                [0] if any("supports-claim" in c for c in contexts) else []
            ),
        )


class SlowJointContextPrompt:
    def __init__(self):
        self.call_count = 0

    async def generate(self, **_kwargs):
        self.call_count += 1
        await asyncio.sleep(0.05)
        raise AssertionError("batch timeout did not cancel the request")


class SizeSensitiveContextPrompt(BatchedJointContextPrompt):
    async def generate(self, **kwargs):
        contexts = kwargs["data"].contexts
        self.call_count += 1
        self.batch_lengths.append(len(contexts))
        if len(contexts) > 4:
            return CompactContextBatchOutput(
                relevant_context_indices=[len(contexts)],
                supported_claim_indices=[],
            )
        return CompactContextBatchOutput(
            relevant_context_indices=[0],
            supported_claim_indices=[0],
        )


class MetricFormulaTests(unittest.TestCase):
    def test_context_precision_matches_design_example(self):
        self.assertAlmostEqual(ContextPrecision._compute_score([1, 0, 1]), 2 / 3)
        self.assertAlmostEqual(ContextPrecision._compute_score([1, 1, 0]), 2 / 3)
        self.assertEqual(ContextPrecision._compute_score([0, 0]), 0.0)
        self.assertTrue(math.isnan(ContextPrecision._compute_score([])))

    def test_context_recall_uses_atomic_statement_verdicts(self):
        claims = [
            ReferenceClaimSupport(statement="a", reason="", supported=1),
            ReferenceClaimSupport(statement="b", reason="", supported=0),
            ReferenceClaimSupport(statement="c", reason="", supported=1),
        ]
        self.assertAlmostEqual(
            ContextPrecision._compute_recall_score(claims), 2 / 3
        )

    def test_joint_context_output_requires_original_context_order(self):
        assessments = [
            ContextRelevanceAssessment(
                context_index=0, relevant=1, reason=""
            ),
            ContextRelevanceAssessment(
                context_index=1, relevant=0, reason=""
            ),
        ]
        self.assertTrue(
            ContextPrecision._valid_context_assessments(assessments, 2)
        )
        self.assertFalse(
            ContextPrecision._valid_context_assessments(
                list(reversed(assessments)), 2
            )
        )

    def test_context_metric_decomposes_reference_once_then_scores_batch(self):
        reference_prompt = FakeReferenceClaimPrompt(["a", "b"])
        context_prompt = FakeJointContextPrompt(
            CompactContextBatchOutput(
                relevant_context_indices=[0],
                supported_claim_indices=[0],
            )
        )
        metric = ContextPrecision()
        metric.llm = object()
        metric.reference_claim_prompt = reference_prompt
        metric.context_batch_prompt = context_prompt

        precision = asyncio.run(
            metric._ascore(
                {
                    "user_input": "q",
                    "reference": "a; b",
                    "retrieved_contexts": [
                        '{"tool":"knowledge_search","evidence":["ctx-a"]}',
                        '{"tool":"text_inspect","result":"noise"}',
                    ],
                },
                callbacks=None,
            )
        )

        self.assertEqual(reference_prompt.call_count, 1)
        self.assertEqual(context_prompt.call_count, 1)
        self.assertEqual(precision, 0.5)
        self.assertEqual(metric.max_denominators_by_user_input["q"], 2)
        self.assertEqual(metric.recall_scores_by_user_input["q"], 0.5)

    def test_context_precision_max_denominator_counts_selected_tool_results(self):
        contexts = [
            '{"tool":"knowledge_search","evidence":[]}',
            (
                "{'role': 'tool', 'content': "
                "'{\"tool\":\"video_inspect\",\"result\":{}}'}"
            ),
            '{"role":"tool","content":"{\\"tool\\":\\"image-inspect\\"}"}',
            {"role": "tool", "content": {"tool": "text_inspect"}},
            '{"tool":"knowledge_discover"}',
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "knowledge_search"}}
                ],
            },
            "plain context",
        ]
        self.assertEqual(
            ContextPrecision._count_precision_contexts(contexts), 4
        )

    def test_context_precision_batches_all_contexts_and_merges_results(self):
        prompt = BatchedJointContextPrompt()
        reference_prompt = FakeReferenceClaimPrompt()
        metric = ContextPrecision(batch_size=4, batch_retries=0)
        metric.llm = object()
        metric.reference_claim_prompt = reference_prompt
        metric.context_batch_prompt = prompt
        contexts = [f"context-{index}" for index in range(10)]
        contexts[1] += " relevant"
        contexts[8] += " relevant supports-claim"

        precision = asyncio.run(
            metric._ascore(
                {
                    "user_input": "q-batched",
                    "reference": "claim-a",
                    "retrieved_contexts": contexts,
                },
                callbacks=None,
            )
        )

        self.assertEqual(prompt.batch_lengths, [4, 4, 2])
        self.assertEqual(reference_prompt.call_count, 1)
        self.assertAlmostEqual(precision, 0.2)
        self.assertEqual(metric.max_denominators_by_user_input["q-batched"], 10)
        self.assertEqual(metric.recall_scores_by_user_input["q-batched"], 1.0)

    def test_context_precision_retries_empty_batch_result(self):
        prompt = BatchedJointContextPrompt(invalid_first=True)
        reference_prompt = FakeReferenceClaimPrompt()
        metric = ContextPrecision(batch_size=8, batch_retries=1)
        metric.llm = object()
        metric.reference_claim_prompt = reference_prompt
        metric.context_batch_prompt = prompt

        precision = asyncio.run(
            metric._ascore(
                {
                    "user_input": "q-retry",
                    "reference": "claim-a",
                    "retrieved_contexts": ["relevant supports-claim"],
                },
                callbacks=None,
            )
        )

        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(precision, 1.0)
        self.assertEqual(metric.recall_scores_by_user_input["q-retry"], 1.0)

    def test_context_precision_recovers_failed_batch_by_splitting(self):
        prompt = SizeSensitiveContextPrompt()
        metric = ContextPrecision(batch_size=8, batch_retries=0)
        metric.llm = object()
        metric.reference_claim_prompt = FakeReferenceClaimPrompt()
        metric.context_batch_prompt = prompt

        precision = asyncio.run(
            metric._ascore(
                {
                    "user_input": "q-split",
                    "reference": "claim-a",
                    "retrieved_contexts": [f"context-{i}" for i in range(8)],
                },
                callbacks=None,
            )
        )

        self.assertEqual(prompt.batch_lengths, [8, 4, 4])
        self.assertEqual(precision, 0.25)
        self.assertEqual(metric.recall_scores_by_user_input["q-split"], 1.0)
        self.assertEqual(
            metric.evaluation_status_by_user_input["q-split"],
            "ok_split_recovery",
        )

    def test_context_precision_applies_timeout_to_each_batch_attempt(self):
        prompt = SlowJointContextPrompt()
        reference_prompt = FakeReferenceClaimPrompt()
        metric = ContextPrecision(
            batch_size=8,
            batch_retries=1,
            batch_timeout=0.01,
        )
        metric.llm = object()
        metric.reference_claim_prompt = reference_prompt
        metric.context_batch_prompt = prompt

        precision = asyncio.run(
            metric._ascore(
                {
                    "user_input": "q-timeout",
                    "reference": "claim-a",
                    "retrieved_contexts": ["context"],
                },
                callbacks=None,
            )
        )

        self.assertEqual(prompt.call_count, 2)
        self.assertTrue(math.isnan(precision))
        self.assertTrue(
            math.isnan(metric.recall_scores_by_user_input["q-timeout"])
        )

    def test_context_precision_falls_back_to_plain_retrieved_contexts(self):
        contexts = [
            "plain context one",
            "plain context two",
            {"text": "plain mapping context"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "knowledge_search"}}
                ],
            },
            {"tool": "knowledge_discover", "content": "not evaluated"},
        ]
        selected = ContextPrecision._select_precision_contexts(contexts)
        self.assertEqual(
            selected,
            contexts[:3],
        )

    def test_tool_contexts_take_priority_over_plain_fallback(self):
        contexts = [
            "flattened context",
            {"tool": "knowledge_search", "content": "tool result"},
        ]
        self.assertEqual(
            ContextPrecision._select_precision_contexts(contexts),
            [contexts[1]],
        )

    def test_hallucination_rate_is_derived_from_faithfulness(self):
        self.assertEqual(hallucination_rate_from_faithfulness(0.75), 0.25)
        self.assertEqual(hallucination_rate_from_faithfulness(-1), 1.0)
        self.assertEqual(hallucination_rate_from_faithfulness(2), 0.0)
        self.assertTrue(
            math.isnan(hallucination_rate_from_faithfulness(float("nan")))
        )

    def test_citation_completeness_uses_trailing_citation_markers(self):
        assessments = [
            CitationAssessment(
                statement="a",
                source_sentence="核心结论。",
                importance=5,
                reason="",
            ),
            CitationAssessment(
                statement="b",
                source_sentence="补充结论。",
                importance=3,
                reason="",
            ),
        ]
        response = "核心结论。[1]\n补充结论。"
        metric = CitationCompleteness()
        self.assertEqual(
            metric._compute_score(assessments, response), 5 / 8
        )
        self.assertEqual(
            metric._compute_core_score(assessments, response), 1.0
        )

    def test_citation_completeness_supports_typed_reference_markers(self):
        marker_cases = [
            "[imageref:1]",
            "[textref:3]",
            "[videoref:3:0-29]",
            "[videoref:2:6.5-13.2]",
        ]
        assessment = CitationAssessment(
            statement="设备支持对应功能。",
            source_sentence="设备支持对应功能。",
            importance=5,
            reason="",
        )
        for marker in marker_cases:
            with self.subTest(marker=marker):
                self.assertEqual(
                    CitationCompleteness._compute_score(
                        [assessment],
                        f"设备支持对应功能。{marker}",
                    ),
                    1.0,
                )

    def test_repeated_typed_marker_uses_each_occurrence_position(self):
        assessment = CitationAssessment(
            statement="第二个结论成立。",
            source_sentence="第二个结论成立。",
            importance=5,
            reason="",
        )
        response = (
            "第一个结论成立。[textref:1]\n"
            "第二个结论成立。[textref:1]"
        )
        self.assertEqual(
            CitationCompleteness._compute_score([assessment], response),
            1.0,
        )

    def test_citation_marker_in_source_list_does_not_count(self):
        assessment = CitationAssessment(
            statement="a",
            source_sentence="核心结论。",
            importance=5,
            reason="",
        )
        response = "核心结论。\n\n引用来源\n[1] 某文档"
        self.assertEqual(
            CitationCompleteness._compute_score([assessment], response), 0.0
        )

    def test_citation_matches_atomic_claim_inside_formatted_sentence(self):
        assessment = CitationAssessment(
            statement="作业人员将黄色圆盘固定安装在玻璃窗上。",
            source_sentence="作业人员将黄色圆盘固定安装在玻璃窗上。",
            importance=5,
            reason="",
        )
        response = (
            "1. **玻璃窗上** — 在视频片段 05:42.6-05:46.6 中，"
            "作业人员将黄色圆盘固定安装在玻璃窗上[1][2]。"
        )
        self.assertEqual(
            CitationCompleteness._compute_score([assessment], response), 1.0
        )

    def test_citation_fuzzy_match_rejects_numeric_or_negation_conflicts(self):
        assessment = CitationAssessment(
            statement="万用表旋钮共有12个档位标识。",
            source_sentence="万用表旋钮共有12个档位标识。",
            importance=5,
            reason="",
        )
        self.assertEqual(
            CitationCompleteness._compute_score(
                [assessment], "万用表旋钮共有11个档位标识。[1]"
            ),
            0.0,
        )
        negative_assessment = CitationAssessment(
            statement="视频中有乘客。",
            source_sentence="视频中有乘客。",
            importance=5,
            reason="",
        )
        self.assertEqual(
            CitationCompleteness._compute_score(
                [negative_assessment], "视频中没有乘客。[1]"
            ),
            0.0,
        )

    def test_grouped_citations_only_support_the_immediately_preceding_sentence(self):
        assessment = CitationAssessment(
            statement="最上方是一台数字万用表。",
            source_sentence="最上方是一台数字万用表。",
            importance=5,
            reason="",
        )
        response = (
            "最上方是一台数字万用表。\n"
            "最下方是一台数据采集器。\n[1][2]"
        )
        self.assertEqual(
            CitationCompleteness._compute_score([assessment], response), 0.0
        )

    def test_core_citation_completeness_is_nan_without_core_claims(self):
        assessment = CitationAssessment(
            statement="a",
            source_sentence="补充说明。",
            importance=3,
            reason="",
        )
        self.assertTrue(
            math.isnan(
                CitationCompleteness()._compute_core_score(
                    [assessment], "补充说明。[1]"
                )
            )
        )

    def test_question_coverage_counts_answered_subquestions(self):
        coverage = [
            SubquestionCoverage(subquestion="a", answered=1, reason=""),
            SubquestionCoverage(subquestion="b", answered=0, reason=""),
        ]
        self.assertEqual(QuestionCoverage._compute_score(coverage), 0.5)
        self.assertEqual(
            json.loads(QuestionCoverage._serialize_reasons(coverage)),
            [
                {"subquestion": "a", "answered": 1, "reason": ""},
                {"subquestion": "b", "answered": 0, "reason": ""},
            ],
        )

    def test_requirement_alignment_uses_ragas_answer_relevancy(self):
        metric = RequirementAlignment()
        self.assertIsInstance(metric, ResponseRelevancy)
        self.assertEqual(metric.name, "requirement_alignment")
        self.assertEqual(metric.strictness, 1)
        self.assertEqual(
            metric.required_columns["SINGLE_TURN"],
            {"user_input", "response"},
        )

    def test_professionalism_defaults_to_equal_weights(self):
        result = ProfessionalismOutput(
            domain_knowledge=DimensionScore(
                applicable=True, score=1.0, reason=""
            ),
            engineering_analysis=DimensionScore(
                applicable=True, score=0.8, reason=""
            ),
            engineering_practice=DimensionScore(
                applicable=True, score=0.6, reason=""
            ),
            technical_service=DimensionScore(
                applicable=True, score=0.4, reason=""
            ),
        )
        metric = AnswerProfessionalism()
        self.assertAlmostEqual(metric._compute_score(result), 0.7)
        self.assertEqual(
            metric._dimension_scores(result),
            {
                "domain_knowledge_professionalism": 1.0,
                "engineering_analysis_professionalism": 0.8,
                "engineering_practice_professionalism": 0.6,
                "technical_service_professionalism": 0.4,
            },
        )

    def test_professionalism_excludes_non_applicable_dimensions(self):
        result = ProfessionalismOutput(
            domain_knowledge=DimensionScore(
                applicable=True, score=1.0, reason=""
            ),
            engineering_analysis=DimensionScore(
                applicable=False, score=None, reason=""
            ),
            engineering_practice=DimensionScore(
                applicable=False, score=None, reason=""
            ),
            technical_service=DimensionScore(
                applicable=False, score=None, reason=""
            ),
        )
        metric = AnswerProfessionalism()
        self.assertEqual(metric._compute_score(result), 1.0)
        self.assertIsNone(
            metric._dimension_scores(result)[
                "engineering_analysis_professionalism"
            ]
        )

if __name__ == "__main__":
    unittest.main()
