from __future__ import annotations

from loguru import logger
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



class NERExtractorInput(BaseModel):
    response: str = Field(..., description="用于提取专有名词的RAG回答文本。")


class NERExtractorOutput(BaseModel):
    entities: list[str] = Field(..., description="提取的专有名词列表。")


class NERExtractorPrompt(
    PydanticPrompt[NERExtractorInput, NERExtractorOutput]
):
    instruction = "请分析以下文本，并提取其中所有涉及人名、地名、组织机构、专业术语或特定事件等类型的专有名词。请仅以列表形式输出。"
    input_model = NERExtractorInput
    output_model = NERExtractorOutput
    examples = [
        (
            NERExtractorInput(
                response="在医学分子生物学实验中，首先使用碱变性法提取质粒DNA。具体步骤包括：1）将带有质粒的大肠杆菌培养液离心后加入PA溶液混匀；2）加入新配制的NaOH和SDS溶液（PB溶液）进行碱变性；3）加入PC溶液中和并混匀；4）通过高速离心分离上清液，其中含有质粒DNA。离心过程中，变性的染色体DNA和蛋白-SDS复合物会形成沉淀，而质粒DNA保留在上清液中。为确保纯度，需轻柔颠倒混匀避免DNA断裂，并通过离心去除杂质。最终，上清液中主要含有纯净的质粒DNA及少量可溶蛋白和金属盐离子。",
            ),
            NERExtractorOutput(
                entities=[
                    "碱变性法",
                    "质粒DNA",
                    "大肠杆菌",
                    "PA溶液",
                    "NaOH",
                    "SDS",
                    "PB溶液",
                    "PC溶液",
                    "染色体DNA",
                    "蛋白-SDS复合物",
                    "上清液",
                    "可溶蛋白",
                    "金属盐离子",
                ]
            ),
        )
    ]


class CitationPrecisionInput(BaseModel):
    context: str = Field(..., description="RAG检索到的上下文内容")
    entities: t.List[str] = Field(..., description="从RAG系统回答中提取的专有名词")


class CitationPrecisionOutput(BaseModel):
    verdicts: t.List[int] = Field(..., description="每个专有名词的引用是否精确来自于上下文，1表示是，0表示不是")


class CitationPrecisionPrompt(
    PydanticPrompt[CitationPrecisionInput, CitationPrecisionOutput]
):
    instruction = (
        "你是一个专业的文本校对专家。你的任务是根据给定的上下文判断一系列专有名词的引用是否精确。对于每个专有名词，如果该专有名词在上下文中被提及，并且使用的字词与上下文中完全一致或仅有细微但不影响意思的语法变动，则返回判定结果 1；否则返回判定结果 0。请确保仅返回由逗号分隔的 1 或 0 列表，不要包含任何其他文本或解释。确保返回的列表长度与输入的专有名词列表长度相同。"
    )
    input_model = CitationPrecisionInput
    output_model = CitationPrecisionOutput
    examples = [
        (
            CitationPrecisionInput(
                context="蚀刻工艺中的常见问题主要围绕蚀铜未净、蚀铜过度、退膜不尽和板面氧化，其解决方法核心在于调整工艺参数，如药水浓度、温度、压力和设备速度。",
                entities=["蚀刻不净", "过度蚀刻", "退膜不尽", "板面氧化", "工艺参数"]
            ),
            CitationPrecisionOutput(
                verdicts=[0, 0, 1, 1, 1]
            ),
        )
    ]


@dataclass
class NERFaithfulness(SingleTurnMetric, MetricWithLLM):
    """专有名词引用精确度（NER Faithfulness）"""

    name: str = "ner_faithfulness"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {
            MetricType.SINGLE_TURN: {
                "response",
                "retrieved_contexts",
            }
        }
    )
    output_type: t.Optional[MetricOutputType] = MetricOutputType.CONTINUOUS
    ner_extractor_prompt: PydanticPrompt = field(
        default_factory=NERExtractorPrompt
    )
    citation_precision_prompt: PydanticPrompt = field(
        default_factory=CitationPrecisionPrompt
    )

    max_retries: int = 1

    async def _create_verdicts(
        self, row: t.Dict, entities: t.List[str], callbacks: Callbacks
    ) -> CitationPrecisionOutput:
        assert self.llm is not None, "llm must be set to compute score"

        contexts_str: str = "\n".join(row["retrieved_contexts"])
        verdicts = await self.citation_precision_prompt.generate(
                data=CitationPrecisionInput(context=contexts_str, entities=entities),
                llm=self.llm,
                callbacks=callbacks,
            )
        # logger.debug(f"For {len(entities)} entities, generate {len(verdicts.verdicts)} verdicts.")
        return verdicts
    
    async def _extract_entities(
        self, row: t.Dict, callbacks: Callbacks
    ) -> t.List[str]:
        """使用NER模型提取专有名词"""
        assert self.llm is not None, "llm is not set"

        text = row["response"]
        ner_input = NERExtractorInput(response=text)
        ner_result = await self.ner_extractor_prompt.generate(
            llm=self.llm,
            data=ner_input,
            callbacks=callbacks,
        )
        
        return ner_result.entities
    
    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        row = sample.to_dict()
        return await self._ascore(row, callbacks)
    
    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        assert self.llm is not None, "LLM is not set"

        entities = await self._extract_entities(row, callbacks)
        # logger.debug(f"Extracted entities: {entities}")
        if entities == []:
            return np.nan
        
        verdicts = await self._create_verdicts(row, entities, callbacks)
        # logger.debug(f"Verdicts: {verdicts.verdicts}")
        score = sum(verdicts.verdicts) / len(verdicts.verdicts)
        return score