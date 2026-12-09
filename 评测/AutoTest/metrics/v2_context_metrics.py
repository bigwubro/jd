from __future__ import annotations

import ast
import json
import typing as t
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics.base import (
    MetricOutputType,
    MetricType,
    MetricWithLLM,
    SingleTurnMetric,
)
from ragas.prompt import PydanticPrompt

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks


class JointContextEvaluationInput(BaseModel):
    question: str
    reference: str
    contexts: list[str]


class ContextRelevanceAssessment(BaseModel):
    context_index: int = Field(ge=0)
    relevant: int = Field(ge=0, le=1)
    reason: str


class ReferenceClaimSupport(BaseModel):
    statement: str
    supported: int = Field(ge=0, le=1)
    reason: str


class JointContextEvaluationOutput(BaseModel):
    context_relevance: list[ContextRelevanceAssessment]
    reference_claims: list[ReferenceClaimSupport]


class JointContextEvaluationPrompt(
    PydanticPrompt[JointContextEvaluationInput, JointContextEvaluationOutput]
):
    instruction = """
一次完成检索上下文精确率和召回率所需的判断。

第一部分 context_relevance：
1. 必须按照输入 contexts 的原始顺序逐条返回，context_index 从 0 开始；
2. 不得遗漏、合并、新增或重新排序上下文；
3. relevant=1 表示该上下文包含回答问题所需的信息，或能直接支持标准答案中的至少一项事实；
4. relevant=0 表示该上下文与问题无关、没有提供有效信息，或只包含无法支持问题及标准答案的背景噪声；
5. 只判断相关性，不因为上下文排在前面或后面改变结论；所有上下文权重相同。

第二部分 reference_claims：
1. 结合问题，将标准答案拆成最小、独立、可验证的原子事实声明；
2. 一个声明只保留一个事实，并保留数字、型号、条件、否定、范围和因果限定；
3. 不得遗漏标准答案中的事实，不得添加标准答案没有的信息，不得重复声明；
4. supported=1 表示该声明能由全部 contexts 直接支持或无需外部知识即可合理推出；
5. supported=0 表示 contexts 未提及、信息不足、只支持部分关键事实，或者与声明矛盾；
6. 只能使用输入 contexts 判断支持情况，不能使用外部知识。

输出严格 JSON。
"""
    input_model = JointContextEvaluationInput
    output_model = JointContextEvaluationOutput
    examples = [
        (
            JointContextEvaluationInput(
                question="设备的最大带宽是多少，是否支持外部时钟？",
                reference="设备最大带宽为 100 MHz，并支持 10 MHz 外部参考时钟。",
                contexts=[
                    "规格表显示最大分析带宽为 100 MHz。",
                    "设备支持接入 10 MHz 外部参考时钟。",
                    "设备外壳为黑色。",
                ],
            ),
            JointContextEvaluationOutput(
                context_relevance=[
                    ContextRelevanceAssessment(
                        context_index=0,
                        relevant=1,
                        reason="支持最大带宽结论。",
                    ),
                    ContextRelevanceAssessment(
                        context_index=1,
                        relevant=1,
                        reason="支持外部参考时钟结论。",
                    ),
                    ContextRelevanceAssessment(
                        context_index=2,
                        relevant=0,
                        reason="外壳颜色与问题和标准答案无关。",
                    ),
                ],
                reference_claims=[
                    ReferenceClaimSupport(
                        statement="设备最大带宽为 100 MHz。",
                        supported=1,
                        reason="第一段上下文直接支持。",
                    ),
                    ReferenceClaimSupport(
                        statement="设备支持 10 MHz 外部参考时钟。",
                        supported=1,
                        reason="第二段上下文直接支持。",
                    ),
                ],
            ),
        )
    ]


@dataclass
class ContextPrecision(MetricWithLLM, SingleTurnMetric):
    """一次读取上下文，同时计算检索上下文精确率和召回率。"""

    PRECISION_CONTEXT_TOOLS = {
        "knowledge_search",
        "video_inspect",
        "image_inspect",
        "text_inspect",
    }
    name: str = "context_precision"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {
                "user_input",
                "retrieved_contexts",
                "reference",
            }
        }
    )
    output_type: t.Optional[MetricOutputType] = MetricOutputType.CONTINUOUS
    joint_context_prompt: PydanticPrompt = field(
        default_factory=JointContextEvaluationPrompt
    )
    recall_scores_by_user_input: dict[str, float] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    max_denominators_by_user_input: dict[str, int] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @staticmethod
    def _compute_score(verdicts: t.Sequence[int]) -> float:
        """计算相关上下文条数占全部参与评估上下文条数的比例。"""
        relevant = [1 if verdict else 0 for verdict in verdicts]
        if not relevant:
            return np.nan
        return float(sum(relevant) / len(relevant))

    @staticmethod
    def _compute_recall_score(
        claims: t.Sequence[ReferenceClaimSupport],
    ) -> float:
        if not claims:
            return np.nan
        supported = sum(int(claim.supported == 1) for claim in claims)
        return float(supported / len(claims))

    @staticmethod
    def _valid_context_assessments(
        assessments: t.Sequence[ContextRelevanceAssessment],
        context_count: int,
    ) -> bool:
        return [item.context_index for item in assessments] == list(
            range(context_count)
        )

    @staticmethod
    def _parse_mapping(value: t.Any) -> dict[str, t.Any] | None:
        if isinstance(value, dict):
            return value
        if not isinstance(value, str) or not value.strip():
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
            except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @classmethod
    def _context_text(cls, context: t.Any) -> str | None:
        mapping = cls._parse_mapping(context)
        if mapping is not None:
            # Never score serialized dialogue messages as evidence passages.
            if (
                mapping.get("role") in {"assistant", "tool", "user"}
                or "tool_calls" in mapping
                or "tool_call_id" in mapping
            ):
                return None
            tool_name = str(mapping.get("tool") or "").strip().lower().replace("-", "_")
            if tool_name and tool_name not in cls.PRECISION_CONTEXT_TOOLS | {"document_inspect"}:
                return None
            for key in ("content", "text", "chunk_content", "segment_content", "page_content"):
                value = mapping.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return None
        if isinstance(context, str) and context.strip():
            return context.strip()
        return None

    @classmethod
    def _select_precision_contexts(
        cls, contexts: t.Sequence[t.Any]
    ) -> list[str]:
        selected: list[str] = []
        for context in contexts:
            text = cls._context_text(context)
            if text:
                selected.append(text)
        return selected

    @classmethod
    def _count_precision_contexts(cls, contexts: t.Sequence[t.Any]) -> int:
        return len(cls._select_precision_contexts(contexts))

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        return await self._ascore(sample.to_dict(), callbacks)

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM is not set"

        raw_contexts = self._select_precision_contexts(
            row["retrieved_contexts"]
        )
        contexts = raw_contexts
        user_input = row["user_input"]
        self.max_denominators_by_user_input[user_input] = len(contexts)
        if not contexts:
            self.recall_scores_by_user_input[user_input] = np.nan
            return np.nan
        result: JointContextEvaluationOutput = (
            await self.joint_context_prompt.generate(
                data=JointContextEvaluationInput(
                    question=row["user_input"],
                    reference=row["reference"],
                    contexts=contexts,
                ),
                llm=self.llm,
                callbacks=callbacks,
            )
        )

        if not self._valid_context_assessments(
            result.context_relevance, len(contexts)
        ):
            self.recall_scores_by_user_input[user_input] = np.nan
            return np.nan

        self.recall_scores_by_user_input[user_input] = (
            self._compute_recall_score(result.reference_claims)
        )
        return self._compute_score(
            [item.relevant for item in result.context_relevance]
        )


context_precision = ContextPrecision()

