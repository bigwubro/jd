from __future__ import annotations

import json
import typing as t
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics.base import (
    MetricOutputType,
    MetricType,
    MetricWithLLM,
    SingleTurnMetric,
)
from ragas.prompt import PydanticPrompt

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks


class QuestionDecompositionInput(BaseModel):
    question: str


class QuestionDecompositionOutput(BaseModel):
    subquestions: list[str]


class QuestionDecompositionPrompt(
    PydanticPrompt[QuestionDecompositionInput, QuestionDecompositionOutput]
):
    instruction = """
将用户问题拆成最小且互不重复的子问题。保留所有明确要求、约束和需要交付的内容；
简单的单一问题只输出一个子问题。不要回答问题。输出 JSON。
"""
    input_model = QuestionDecompositionInput
    output_model = QuestionDecompositionOutput
    examples = [
        (
            QuestionDecompositionInput(
                question="设备如何升级固件，升级前要备份什么？"
            ),
            QuestionDecompositionOutput(
                subquestions=["设备如何升级固件？", "升级前需要备份什么？"]
            ),
        )
    ]


class SubquestionCoverage(BaseModel):
    subquestion: str
    answered: int = Field(ge=0, le=1)
    reason: str


class CoverageEvaluationInput(BaseModel):
    response: str
    subquestions: list[str]


class CoverageEvaluationOutput(BaseModel):
    coverage: list[SubquestionCoverage]


class CoverageEvaluationPrompt(
    PydanticPrompt[CoverageEvaluationInput, CoverageEvaluationOutput]
):
    instruction = """
判断回答是否实质性回答了每个子问题。仅重复问题、含糊回避或只给无关背景均记为 0；
给出明确答案或可执行信息记为 1。逐项输出，不得遗漏、合并或新增子问题。输出 JSON。
"""
    input_model = CoverageEvaluationInput
    output_model = CoverageEvaluationOutput
    examples = [
        (
            CoverageEvaluationInput(
                response="先备份当前配置，然后在系统菜单选择固件包执行升级。",
                subquestions=["如何升级？", "升级前备份什么？"],
            ),
            CoverageEvaluationOutput(
                coverage=[
                    SubquestionCoverage(
                        subquestion="如何升级？",
                        answered=1,
                        reason="给出了升级入口和操作。",
                    ),
                    SubquestionCoverage(
                        subquestion="升级前备份什么？",
                        answered=1,
                        reason="说明要备份当前配置。",
                    ),
                ]
            ),
        )
    ]


@dataclass
class QuestionCoverage(MetricWithLLM, SingleTurnMetric):
    """用户问题的子问题被回答的比例。"""

    name: str = "question_coverage"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {"user_input", "response"}
        }
    )
    output_type: t.Optional[MetricOutputType] = MetricOutputType.CONTINUOUS
    decomposition_prompt: PydanticPrompt = field(
        default_factory=QuestionDecompositionPrompt
    )
    coverage_prompt: PydanticPrompt = field(
        default_factory=CoverageEvaluationPrompt
    )
    reasons_by_user_input: dict[str, str] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @staticmethod
    def _compute_score(items: t.Sequence[SubquestionCoverage]) -> float:
        if not items:
            return np.nan
        return float(sum(item.answered for item in items) / len(items))

    @staticmethod
    def _serialize_reasons(
        items: t.Sequence[SubquestionCoverage],
    ) -> str:
        return json.dumps(
            [
                {
                    "subquestion": item.subquestion,
                    "answered": item.answered,
                    "reason": item.reason,
                }
                for item in items
            ],
            ensure_ascii=False,
        )

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        return await self._ascore(sample.to_dict(), callbacks)

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM is not set"

        decomposition: QuestionDecompositionOutput = (
            await self.decomposition_prompt.generate(
                data=QuestionDecompositionInput(question=row["user_input"]),
                llm=self.llm,
                callbacks=callbacks,
            )
        )
        if not decomposition.subquestions:
            return np.nan

        result: CoverageEvaluationOutput = await self.coverage_prompt.generate(
            data=CoverageEvaluationInput(
                response=row["response"],
                subquestions=decomposition.subquestions,
            ),
            llm=self.llm,
            callbacks=callbacks,
        )
        if len(result.coverage) != len(decomposition.subquestions):
            return np.nan
        if [
            item.subquestion for item in result.coverage
        ] != decomposition.subquestions:
            return np.nan
        self.reasons_by_user_input[row["user_input"]] = (
            self._serialize_reasons(result.coverage)
        )
        return self._compute_score(result.coverage)


@dataclass
class RequirementAlignment(ResponseRelevancy):
    """使用 Ragas AnswerRelevancy 评估回答与原始问题的相关性。"""

    name: str = "requirement_alignment"
    strictness: int = 1


question_coverage = QuestionCoverage()
requirement_alignment = RequirementAlignment()
