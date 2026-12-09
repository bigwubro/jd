from __future__ import annotations

from difflib import SequenceMatcher
import re
import typing as t
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._faithfulness import (
    Faithfulness,
    StatementGeneratorInput,
    StatementGeneratorOutput,
    StatementGeneratorPrompt,
)
from ragas.metrics.base import (
    MetricOutputType,
    MetricType,
    MetricWithLLM,
    SingleTurnMetric,
)
from ragas.prompt import PydanticPrompt

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks


CITATION_MARKER_RE = re.compile(
    r"\[(?:"
    r"\d+"
    r"|imageref:\d+"
    r"|textref:\d+"
    r"|videoref:\d+:\d+(?:\.\d+)?-\d+(?:\.\d+)?"
    r")\]",
    flags=re.IGNORECASE,
)


@dataclass
class EvidenceConsistency(Faithfulness):
    """回答原子声明中可由检索上下文推出的比例。"""

    name: str = "evidence_consistency"


def hallucination_rate_from_faithfulness(faithfulness_score: float) -> float:
    """由 Faithfulness 分数直接派生幻觉率，不触发额外评测。"""
    try:
        score = float(faithfulness_score)
    except (TypeError, ValueError):
        return np.nan
    if np.isnan(score):
        return np.nan
    return float(np.clip(1.0 - score, 0.0, 1.0))


class CitationAssessment(BaseModel):
    statement: str = Field(description="被评估的回答声明")
    source_sentence: str = Field(
        description="该声明对应的回答原文完整句子，必须逐字复制"
    )
    importance: float = Field(
        ge=0.0, le=5.0, description="声明对回答核心结论的重要性，0 到 5"
    )
    reason: str = Field(description="简短的评分理由")


class CitationAssessmentOutput(BaseModel):
    assessments: list[CitationAssessment]


class CitationAssessmentInput(BaseModel):
    question: str
    response: str
    statements: list[str]


class CitationAssessmentPrompt(
    PydanticPrompt[CitationAssessmentInput, CitationAssessmentOutput]
):
    instruction = """
你是回答声明重要性评估器。结合用户问题和完整回答，逐条处理输入声明：
1. source_sentence 必须逐字复制该声明在完整回答中对应的原始完整句子，不得改写；
2. importance 取 0 到 5，表示声明对直接回答用户问题或形成核心结论的重要程度：
   - 5：不可缺少的核心结论或关键操作；
   - 4：直接支撑核心结论的重要事实；
   - 3：有实际价值的补充结论；
   - 2：次要说明、条件或示例；
   - 1：边缘信息；
   - 0：与问题无关、套话或非事实内容；
3. 只评估重要性，不判断引用是否正确或是否存在；
4. 不得遗漏、合并、新增或调整输入声明顺序。
输出 JSON。
"""
    input_model = CitationAssessmentInput
    output_model = CitationAssessmentOutput
    examples = [
        (
            CitationAssessmentInput(
                question="设备的带宽是多少？",
                response="设备支持 100 MHz 带宽。[1] 设备应每年校准一次。",
                statements=["设备支持 100 MHz 带宽。", "设备应每年校准一次。"],
            ),
            CitationAssessmentOutput(
                assessments=[
                    CitationAssessment(
                        statement="设备支持 100 MHz 带宽。",
                        source_sentence="设备支持 100 MHz 带宽。",
                        importance=5,
                        reason="直接回答带宽问题。",
                    ),
                    CitationAssessment(
                        statement="设备应每年校准一次。",
                        source_sentence="设备应每年校准一次。",
                        importance=1,
                        reason="校准周期不是当前问题的核心。",
                    ),
                ]
            ),
        )
    ]


def _strip_reference_source_section(response: str) -> str:
    """与 citation 评分一致：忽略回答末尾单独列出的来源清单。"""
    text = str(response or "")
    source_heading = (
        "引用来源|参考来源|引用列表|参考资料|来源|References?|Sources?"
    )
    patterns = [
        rf"(?im)^\s*(?:#{{1,6}}\s*)?(?:\*\*)?\s*(?:{source_heading})\s*[:：]?\s*(?:\*\*)?\s*$",
        rf"(?im)^\s*[-*]\s*(?:{source_heading})\s*[:：]\s*$",
    ]
    positions = [
        match.start()
        for pattern in patterns
        for match in re.finditer(pattern, text)
    ]
    return text[: min(positions)].rstrip() if positions else text


def _clean_cited_sentence(sentence: str) -> str:
    """沿用 citation 评分的原句清洗规则。"""
    text = str(sentence or "").strip()
    text = re.sub(r"\[[^\]]+\]", "", text)
    text = re.sub(r"(?m)^\s*>+\s?", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+[.)．、]\s*", "", text)
    text = text.replace("**", "").replace("__", "")
    text = text.replace("*", "").replace("_", "")
    text = re.sub(r"\s+", " ", text).strip().lstrip("（(").strip()
    return text.rstrip(" \t\r\n。！？!?；;：:）)").strip()


def _extract_preceding_sentence_at(response: str, position: int) -> str:
    """提取 citation 标签紧邻的前一句，规则与 citation 评分一致。"""
    text = str(response or "")
    if position < 0 or position > len(text):
        return ""

    preceding = text[:position].strip()
    trailing_punctuation = " \t\r\n。！？!?；;：:"
    while preceding:
        trimmed = re.sub(
            r"(?:\s*\[[^\]]+\])+\s*$", "", preceding
        ).rstrip(trailing_punctuation)
        if trimmed == preceding:
            break
        preceding = trimmed
    preceding = preceding.rstrip(trailing_punctuation).rstrip(" *_`~")
    parts = [
        part.strip()
        for part in re.split(r"(?:[。！？!?；;]+[）)]*)|\n+", preceding)
        if part.strip()
    ]
    return _clean_cited_sentence(parts[-1] if parts else preceding)


def _extract_preceding_sentence(response: str, marker: str) -> str:
    """兼容旧调用：提取指定标签第一次出现位置之前的句子。"""
    text = _strip_reference_source_section(response)
    return _extract_preceding_sentence_at(text, text.find(marker))


def _normalized_sentence(sentence: str) -> str:
    return re.sub(r"[\W_]+", "", _clean_cited_sentence(sentence)).casefold()


def _has_negation(text: str) -> bool:
    normalized = _normalized_sentence(text)
    return any(
        token in normalized
        for token in (
            "不",
            "未",
            "无",
            "没有",
            "并非",
            "不是",
            "不能",
            "不可",
            "否",
        )
    )


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", str(text or "")))


def _matches_cited_sentence(candidate: str, cited_sentence: str) -> bool:
    """将原子声明或模型定位原句确定性对齐到带引用标签的回答原句。"""
    candidate_key = _normalized_sentence(candidate)
    cited_key = _normalized_sentence(cited_sentence)
    if not candidate_key or not cited_key:
        return False

    if candidate_key == cited_key:
        return True

    # 数字和否定含义不一致时禁止宽松匹配，避免把相反结论对齐。
    candidate_numbers = _numbers(candidate)
    cited_numbers = _numbers(cited_sentence)
    if candidate_numbers and not candidate_numbers.issubset(cited_numbers):
        return False
    if _has_negation(candidate) != _has_negation(cited_sentence):
        return False

    shorter, longer = sorted(
        (candidate_key, cited_key), key=len
    )
    if len(shorter) >= 6 and shorter in longer:
        return True

    if min(len(candidate_key), len(cited_key)) < 8:
        return False
    return SequenceMatcher(
        None, candidate_key, cited_key
    ).ratio() >= 0.78


def _has_citation_support(
    response: str,
    source_sentence: str,
    statement: str | None = None,
) -> bool:
    """对应原句后紧邻至少一个数字引用标签时返回 True。"""
    candidates = [source_sentence]
    if statement:
        candidates.append(statement)
    candidates = [item for item in candidates if _normalized_sentence(item)]
    if not candidates:
        return False

    citation_text = _strip_reference_source_section(response)
    markers = list(CITATION_MARKER_RE.finditer(citation_text))
    return any(
        _matches_cited_sentence(
            candidate,
            _extract_preceding_sentence_at(citation_text, marker.start()),
        )
        for marker in markers
        for candidate in candidates
    )


@dataclass
class CitationCompleteness(MetricWithLLM, SingleTurnMetric):
    """按声明重要性加权的有效引用覆盖率。"""

    name: str = "all_citation_completeness"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {
                "user_input",
                "response",
            }
        }
    )
    output_type: t.Optional[MetricOutputType] = MetricOutputType.CONTINUOUS
    statement_generator_prompt: PydanticPrompt = field(
        default_factory=StatementGeneratorPrompt
    )
    citation_assessment_prompt: PydanticPrompt = field(
        default_factory=CitationAssessmentPrompt
    )
    core_importance_threshold: float = 4.0
    core_scores_by_user_input: dict[str, float] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    @staticmethod
    def _compute_weighted_score(
        assessments: t.Sequence[CitationAssessment],
        response: str,
        *,
        minimum_importance: float | None = None,
    ) -> float:
        selected = [
            item
            for item in assessments
            if minimum_importance is None
            or item.importance >= minimum_importance
        ]
        total_weight = sum(item.importance for item in selected)
        if total_weight == 0:
            return np.nan
        supported_weight = sum(
            item.importance
            * int(
                _has_citation_support(
                    response,
                    item.source_sentence,
                    item.statement,
                )
            )
            for item in selected
        )
        return float(supported_weight / total_weight)

    @classmethod
    def _compute_score(
        cls,
        assessments: t.Sequence[CitationAssessment],
        response: str,
    ) -> float:
        return cls._compute_weighted_score(assessments, response)

    def _compute_core_score(
        self,
        assessments: t.Sequence[CitationAssessment],
        response: str,
    ) -> float:
        return self._compute_weighted_score(
            assessments,
            response,
            minimum_importance=self.core_importance_threshold,
        )

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        return await self._ascore(sample.to_dict(), callbacks)

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM is not set"

        generated: StatementGeneratorOutput = (
            await self.statement_generator_prompt.generate(
                data=StatementGeneratorInput(
                    question=row["user_input"], answer=row["response"]
                ),
                llm=self.llm,
                callbacks=callbacks,
            )
        )
        if not generated.statements:
            return np.nan

        result: CitationAssessmentOutput = (
            await self.citation_assessment_prompt.generate(
                data=CitationAssessmentInput(
                    question=row["user_input"],
                    response=row["response"],
                    statements=generated.statements,
                ),
                llm=self.llm,
                callbacks=callbacks,
            )
        )
        if len(result.assessments) != len(generated.statements):
            return np.nan
        if [item.statement for item in result.assessments] != generated.statements:
            return np.nan
        self.core_scores_by_user_input[row["user_input"]] = (
            self._compute_core_score(result.assessments, row["response"])
        )
        return self._compute_score(result.assessments, row["response"])


evidence_consistency = EvidenceConsistency()
all_citation_completeness = CitationCompleteness()
# 兼容旧导入名；指标输出列名为 all_citation_completeness。
citation_completeness = all_citation_completeness
