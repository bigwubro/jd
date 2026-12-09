from __future__ import annotations

import asyncio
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


class ReferenceClaimDecompositionInput(BaseModel):
    question: str
    reference: str


class ReferenceClaimDecompositionOutput(BaseModel):
    claims: list[str]


class ReferenceClaimDecompositionPrompt(
    PydanticPrompt[
        ReferenceClaimDecompositionInput,
        ReferenceClaimDecompositionOutput,
    ]
):
    instruction = """
结合问题，将标准答案拆成最小、独立、可验证的原子事实。
每条事实只保留一个结论，保留数字、型号、条件、否定、范围和因果限定。
不得遗漏、重复或添加标准答案中没有的信息。
只返回 claims 字符串数组，不返回理由或其他字段。
"""
    input_model = ReferenceClaimDecompositionInput
    output_model = ReferenceClaimDecompositionOutput
    examples = [
        (
            ReferenceClaimDecompositionInput(
                question="设备带宽是多少，是否支持外部时钟？",
                reference="设备带宽为100 MHz，并支持10 MHz外部时钟。",
            ),
            ReferenceClaimDecompositionOutput(
                claims=[
                    "设备带宽为100 MHz。",
                    "设备支持10 MHz外部时钟。",
                ]
            ),
        )
    ]


class CompactContextBatchInput(BaseModel):
    question: str
    claims: list[str]
    contexts: list[str]


class CompactContextBatchOutput(BaseModel):
    relevant_context_indices: list[int]
    supported_claim_indices: list[int]


class CompactContextBatchPrompt(
    PydanticPrompt[CompactContextBatchInput, CompactContextBatchOutput]
):
    instruction = """
只返回两个稀疏下标数组，不返回理由、事实文本或其他字段。下标均从0开始：
1. relevant_context_indices：列出能够回答问题，或直接支持claims中至少一项事实的contexts下标；没有相关上下文时返回空数组。
2. supported_claim_indices：列出可由本批contexts直接支持或合理推出的claims下标；没有被支持的事实时返回空数组。
下标不得重复或越界。
"""
    input_model = CompactContextBatchInput
    output_model = CompactContextBatchOutput
    examples = [
        (
            CompactContextBatchInput(
                question="设备带宽是多少，是否支持外部时钟？",
                claims=[
                    "设备带宽为100 MHz。",
                    "设备支持10 MHz外部时钟。",
                ],
                contexts=[
                    "规格表显示带宽为100 MHz。",
                    "设备外壳为黑色。",
                ],
            ),
            CompactContextBatchOutput(
                relevant_context_indices=[0],
                supported_claim_indices=[0],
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
    batch_size: int = 8
    batch_retries: int = 2
    batch_timeout: float = 300.0
    reference_claim_prompt: PydanticPrompt = field(
        default_factory=ReferenceClaimDecompositionPrompt
    )
    context_batch_prompt: PydanticPrompt = field(
        default_factory=CompactContextBatchPrompt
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
    evaluation_status_by_user_input: dict[str, str] = field(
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
    def _valid_binary_vector(values: t.Sequence[int], expected_size: int) -> bool:
        return len(values) == expected_size and all(value in (0, 1) for value in values)

    @staticmethod
    def _valid_sparse_indices(values: t.Sequence[int], upper_bound: int) -> bool:
        return (
            len(values) == len(set(values))
            and all(type(value) is int and 0 <= value < upper_bound for value in values)
        )

    @staticmethod
    def _claim_key(statement: str) -> str:
        return "".join(str(statement).split()).casefold()

    @classmethod
    def _merge_reference_claims(
        cls,
        merged: dict[str, ReferenceClaimSupport],
        claims: t.Sequence[ReferenceClaimSupport],
        *,
        allow_new: bool,
    ) -> None:
        """Merge batch support into the first batch's canonical claim set."""
        for claim in claims:
            key = cls._claim_key(claim.statement)
            if not key:
                continue
            existing = merged.get(key)
            if existing is None and not allow_new:
                continue
            if existing is None or claim.supported > existing.supported:
                merged[key] = claim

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
    def _context_tool_name(cls, context: t.Any) -> str | None:
        current = context
        for _ in range(3):
            mapping = cls._parse_mapping(current)
            if mapping is None:
                return None
            tool_name = mapping.get("tool")
            if isinstance(tool_name, str) and tool_name.strip():
                return tool_name.strip().lower().replace("-", "_")
            current = mapping.get("content")
        return None

    @classmethod
    def _select_precision_contexts(
        cls, contexts: t.Sequence[t.Any]
    ) -> list[t.Any]:
        tool_contexts = [
            context
            for context in contexts
            if cls._context_tool_name(context) in cls.PRECISION_CONTEXT_TOOLS
        ]
        if tool_contexts:
            return tool_contexts

        # Stage1's answer API may expose retrieved_contexts as an already
        # flattened list of context texts instead of raw tool messages. When
        # no supported tool-tagged item exists, treat those text items as the
        # retrieval results. Explicit tool messages from unsupported tools and
        # assistant tool_calls are still excluded.
        plain_contexts: list[t.Any] = []
        for context in contexts:
            mapping = cls._parse_mapping(context)
            if mapping is None:
                if str(context).strip():
                    plain_contexts.append(context)
                continue

            role = str(mapping.get("role", "")).strip().lower()
            if role == "assistant" or mapping.get("tool_calls"):
                continue
            if cls._context_tool_name(context) is not None:
                continue
            if mapping.get("content") is not None or mapping.get("text") is not None:
                plain_contexts.append(context)
        return plain_contexts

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
        contexts = [str(item) for item in raw_contexts]
        user_input = row["user_input"]
        self.max_denominators_by_user_input[user_input] = len(contexts)
        if not contexts:
            self.evaluation_status_by_user_input[user_input] = "no_context"
            self.recall_scores_by_user_input[user_input] = np.nan
            return np.nan

        batch_size = max(1, int(self.batch_size))
        max_attempts = max(1, int(self.batch_retries) + 1)
        reference = str(row["reference"]).strip()
        claims: list[str] = []
        if reference:
            for _attempt in range(max_attempts):
                try:
                    decomposition = await asyncio.wait_for(
                        self.reference_claim_prompt.generate(
                            data=ReferenceClaimDecompositionInput(
                                question=row["user_input"],
                                reference=reference,
                            ),
                            llm=self.llm,
                            callbacks=callbacks,
                            retries_left=0,
                        ),
                        timeout=max(0.001, float(self.batch_timeout)),
                    )
                except Exception:
                    continue
                if decomposition is None:
                    continue
                claims = list(
                    dict.fromkeys(
                        str(claim).strip()
                        for claim in decomposition.claims
                        if str(claim).strip()
                    )
                )
                if claims:
                    break
            if not claims:
                self.evaluation_status_by_user_input[user_input] = (
                    "reference_claim_decomposition_failed"
                )
                self.recall_scores_by_user_input[user_input] = np.nan
                return np.nan

        relevance_verdicts: list[int] = []
        claim_support = [0] * len(claims)
        used_split_recovery = False

        async def evaluate_context_batch(
            batch: list[str],
        ) -> tuple[list[int], list[int]] | None:
            nonlocal used_split_recovery
            valid_result: CompactContextBatchOutput | None = None
            # A failed multi-item batch is more likely to recover by shrinking
            # than by repeating the same large request. Retain configured
            # retries only for the irreducible single-context case.
            batch_attempts = max_attempts if len(batch) == 1 else 1
            for _attempt in range(batch_attempts):
                try:
                    result = await asyncio.wait_for(
                        self.context_batch_prompt.generate(
                            data=CompactContextBatchInput(
                                question=row["user_input"],
                                claims=claims,
                                contexts=batch,
                            ),
                            llm=self.llm,
                            callbacks=callbacks,
                            retries_left=0,
                        ),
                        timeout=max(0.001, float(self.batch_timeout)),
                    )
                except Exception:
                    continue
                if result is None:
                    continue
                if self._valid_sparse_indices(
                    result.relevant_context_indices, len(batch)
                ) and self._valid_sparse_indices(
                    result.supported_claim_indices, len(claims)
                ):
                    valid_result = result
                    break

            if valid_result is not None:
                relevant_indices = set(valid_result.relevant_context_indices)
                batch_relevance = [
                    int(index in relevant_indices) for index in range(len(batch))
                ]
                batch_support = [0] * len(claims)
                for claim_index in valid_result.supported_claim_indices:
                    batch_support[claim_index] = 1
                return batch_relevance, batch_support

            if len(batch) <= 1:
                return None

            used_split_recovery = True
            midpoint = len(batch) // 2
            left = await evaluate_context_batch(batch[:midpoint])
            right = await evaluate_context_batch(batch[midpoint:])
            if left is None or right is None:
                return None
            return (
                [*left[0], *right[0]],
                [max(a, b) for a, b in zip(left[1], right[1])],
            )

        for start in range(0, len(contexts), batch_size):
            batch = contexts[start : start + batch_size]
            batch_result = await evaluate_context_batch(batch)
            if batch_result is None:
                self.evaluation_status_by_user_input[user_input] = (
                    f"context_batch_failed:{start}-{start + len(batch) - 1}"
                )
                self.recall_scores_by_user_input[user_input] = np.nan
                return np.nan

            relevance_verdicts.extend(batch_result[0])
            claim_support = [
                max(previous, current)
                for previous, current in zip(claim_support, batch_result[1])
            ]

        self.recall_scores_by_user_input[user_input] = (
            self._compute_score(claim_support)
        )
        self.evaluation_status_by_user_input[user_input] = (
            "ok_split_recovery" if used_split_recovery else "ok"
        )
        return self._compute_score(relevance_verdicts)


context_precision = ContextPrecision()
