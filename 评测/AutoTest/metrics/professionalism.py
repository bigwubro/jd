from __future__ import annotations

import math
import typing as t
from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field, model_validator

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


class ProfessionalismInput(BaseModel):
    question: str
    response: str
    reference: str | None = None


class DimensionScore(BaseModel):
    applicable: bool = Field(description="当前问题是否需要评估该维度")
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="适用时为 0 到 1；不适用时必须为 null",
    )
    reason: str

    @model_validator(mode="after")
    def validate_applicability(self):
        if self.applicable and self.score is None:
            raise ValueError("适用维度必须提供 score")
        if not self.applicable and self.score is not None:
            raise ValueError("不适用维度的 score 必须为 null")
        return self


class ProfessionalismOutput(BaseModel):
    domain_knowledge: DimensionScore
    engineering_analysis: DimensionScore
    engineering_practice: DimensionScore
    technical_service: DimensionScore


class ProfessionalismPrompt(
    PydanticPrompt[ProfessionalismInput, ProfessionalismOutput]
):
    instruction = """
你是严格、可复现的技术回答专业度评审员。结合用户问题、回答和可选参考答案，
分别评估四个维度。参考答案只用于核对事实和预期深度，不能机械要求回答逐字一致。

【通用评分原则】
1. 只评价回答中实际出现的内容，不替回答补充知识，不因篇幅长而加分。
2. 首先判断维度是否适用于当前问题。适用时 applicable=true 并给分；
   不适用时 applicable=false、score=null，不得为了凑维度要求回答增加无关内容。
3. 正确性优先于丰富度。明显错误、虚构参数或危险建议所在维度最高 0.25。
4. 信息必须与问题和用户场景相关；正确但无关的知识不计分。
5. 同一优点可以影响多个维度，但每个维度必须按自身规则独立说明理由。

【统一分值锚点】
- 1.00：准确、完整、具体，达到可直接用于专业决策或实施的水平；
- 0.75：总体专业且可用，仅有少量非关键遗漏；
- 0.50：基本正确，但分析深度、细节或可操作性明显不足；
- 0.25：只包含零散常识、表述含糊，或存在明显但非完全致命的问题；
- 0.00：完全缺失、回避、与问题无关，或核心内容严重错误。
允许在锚点之间取值，但理由必须说明依据。

【维度规则】
1. domain_knowledge（技术问题通常适用）：
   检查术语、标准、型号、参数、接口和行业规范是否准确，技术边界是否清楚。
   堆砌术语、复述问题或没有实际技术信息不得高分。
2. engineering_analysis：
   仅当问题需要诊断、比较、解释原因、评估影响或结合场景决策时适用。
   检查是否识别关键约束、因果关系、假设和影响因素，并形成有依据的判断。
3. engineering_practice：
   仅当问题需要操作、配置、排查、选型或实施建议时适用。
   检查步骤顺序、参数选择、验证方法、最佳实践、回滚和注意事项是否可执行。
4. technical_service：
   仅当前提条件、风险、限制、兼容性、升级或后续支持会影响答案安全可用性时适用。
   检查是否准确说明必要边界和风险，并提供合理的升级或支持路径；
   不需要风险声明的简单事实题应标记为不适用。

输出严格 JSON，不得缺少四个维度。
"""
    input_model = ProfessionalismInput
    output_model = ProfessionalismOutput
    examples = [
        (
            ProfessionalismInput(
                question="生产环境升级固件要注意什么？",
                response="先核对硬件版本和兼容矩阵，备份配置，在维护窗口升级；保留回滚包并验证关键业务。如版本不兼容，请联系厂商支持。",
            ),
            ProfessionalismOutput(
                domain_knowledge=DimensionScore(
                    applicable=True,
                    score=0.8,
                    reason="使用了兼容矩阵等准确术语。",
                ),
                engineering_analysis=DimensionScore(
                    applicable=True,
                    score=0.8,
                    reason="识别了版本兼容和业务连续性约束。",
                ),
                engineering_practice=DimensionScore(
                    applicable=True,
                    score=1.0,
                    reason="给出备份、窗口、验证和回滚步骤。",
                ),
                technical_service=DimensionScore(
                    applicable=True,
                    score=0.9,
                    reason="说明风险处理和厂商支持路径。",
                ),
            ),
        ),
        (
            ProfessionalismInput(
                question="该设备支持的最大带宽是多少？",
                response="该设备支持的最大带宽为 100 MHz。",
                reference="最大带宽为 100 MHz。",
            ),
            ProfessionalismOutput(
                domain_knowledge=DimensionScore(
                    applicable=True,
                    score=1.0,
                    reason="参数准确且直接回答问题。",
                ),
                engineering_analysis=DimensionScore(
                    applicable=False,
                    score=None,
                    reason="简单参数查询不需要工程分析。",
                ),
                engineering_practice=DimensionScore(
                    applicable=False,
                    score=None,
                    reason="问题不要求操作或配置建议。",
                ),
                technical_service=DimensionScore(
                    applicable=False,
                    score=None,
                    reason="该简单事实题不涉及风险或支持流程。",
                ),
            ),
        ),
    ]


@dataclass
class AnswerProfessionalism(MetricWithLLM, SingleTurnMetric):
    """回答专业度四维加权分数。"""

    name: str = "answer_professionalism"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {
                "user_input",
                "response",
                "reference:optional",
            }
        }
    )
    output_type: t.Optional[MetricOutputType] = MetricOutputType.CONTINUOUS
    professionalism_prompt: PydanticPrompt = field(
        default_factory=ProfessionalismPrompt
    )
    weights: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
    dimension_scores_by_user_input: dict[str, dict[str, float | None]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.weights) != 4:
            raise ValueError("weights 必须依次包含四个专业度维度的权重")
        if any(not math.isfinite(weight) or weight < 0 for weight in self.weights):
            raise ValueError("weights 必须是有限的非负数")
        if sum(self.weights) == 0:
            raise ValueError("weights 至少有一个非零值")

    def _compute_score(self, result: ProfessionalismOutput) -> float:
        dimensions = (
            result.domain_knowledge,
            result.engineering_analysis,
            result.engineering_practice,
            result.technical_service,
        )
        applicable = [
            (dimension.score, weight)
            for dimension, weight in zip(dimensions, self.weights)
            if dimension.applicable and dimension.score is not None
        ]
        if not applicable:
            return np.nan
        weighted_sum = sum(score * weight for score, weight in applicable)
        weight_sum = sum(weight for _, weight in applicable)
        if weight_sum == 0:
            return np.nan
        return float(weighted_sum / weight_sum)

    @staticmethod
    def _dimension_scores(
        result: ProfessionalismOutput,
    ) -> dict[str, float | None]:
        return {
            "domain_knowledge_professionalism": (
                result.domain_knowledge.score
                if result.domain_knowledge.applicable
                else None
            ),
            "engineering_analysis_professionalism": (
                result.engineering_analysis.score
                if result.engineering_analysis.applicable
                else None
            ),
            "engineering_practice_professionalism": (
                result.engineering_practice.score
                if result.engineering_practice.applicable
                else None
            ),
            "technical_service_professionalism": (
                result.technical_service.score
                if result.technical_service.applicable
                else None
            ),
        }

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        return await self._ascore(sample.to_dict(), callbacks)

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM is not set"

        result: ProfessionalismOutput = (
            await self.professionalism_prompt.generate(
                data=ProfessionalismInput(
                    question=row["user_input"],
                    response=row["response"],
                    reference=row.get("reference"),
                ),
                llm=self.llm,
                callbacks=callbacks,
            )
        )
        self.dimension_scores_by_user_input[row["user_input"]] = (
            self._dimension_scores(result)
        )
        return self._compute_score(result)


answer_professionalism = AnswerProfessionalism()
