from ragas import EvaluationDataset
from ragas import evaluate
# from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
import pandas as pd
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference
from metrics._ner_faithfulness import NERFaithfulness
from metrics.answer_correctness import (
    ANSWER_CORRECTNESS_SCORING_VERSION,
    AnswerCoreCorrectness,
    is_answer_correctness_similarity,
)
from metrics.answer_correctness_legacy_v2 import (
    ANSWER_CORRECTNESS_SCORING_VERSION as LEGACY_CORRECTNESS_VERSION,
    AnswerCoreCorrectness as LegacyAnswerCoreCorrectness,
)
from metrics.answer_relevance import (
    QuestionCoverage,
    RequirementAlignment,
)
from metrics.v2_answer_reliability import (
    CitationCompleteness,
    EvidenceConsistency,
    hallucination_rate_from_faithfulness,
)
from metrics.v2_context_metrics import ContextPrecision
from metrics.professionalism import AnswerProfessionalism
from scripts.evaluation_models import (
    get_evaluation_llm_config,
    get_evaluation_metadata,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
import ast
import asyncio
from loguru import logger
import time
import warnings
import yaml
import os
import re
from pathlib import Path
from pandas import DataFrame
import json
from typing import Any

try:
    from scripts.regression_checkpoint import (
        SampleCheckpoint,
        dataframe_checkpoint,
        write_dataframe_atomic,
    )
except ImportError:
    from regression_checkpoint import (
        SampleCheckpoint,
        dataframe_checkpoint,
        write_dataframe_atomic,
    )

import logging
# or specifically for ragas
logging.getLogger('ragas').setLevel(logging.DEBUG)

# Load the project .env regardless of the caller's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}，请在项目 .env 文件中配置")
    return value


class JsonCleanChatOpenAI(ChatOpenAI):
    """Strip Markdown JSON fences before Ragas validates model output."""

    @staticmethod
    def _clean_json_fence(text: str) -> str:
        text = text.strip()
        match = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return text

    @classmethod
    def _clean_message_content(cls, content: Any) -> Any:
        if isinstance(content, str):
            return cls._clean_json_fence(content)
        if isinstance(content, list):
            cleaned = []
            for item in content:
                if isinstance(item, dict):
                    item = dict(item)
                    if isinstance(item.get("text"), str):
                        item["text"] = cls._clean_json_fence(item["text"])
                cleaned.append(item)
            return cleaned
        return content

    @classmethod
    def _clean_response(cls, response: Any) -> Any:
        if hasattr(response, "content"):
            try:
                response.content = cls._clean_message_content(response.content)
            except (AttributeError, TypeError):
                pass

        for generation_group in getattr(response, "generations", []):
            for generation in generation_group:
                message = getattr(generation, "message", None)
                if message is not None and hasattr(message, "content"):
                    try:
                        message.content = cls._clean_message_content(message.content)
                    except (AttributeError, TypeError):
                        pass
                text = getattr(generation, "text", None)
                if isinstance(text, str):
                    try:
                        generation.text = cls._clean_json_fence(text)
                    except (AttributeError, TypeError):
                        pass
        return response

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        response = await super().ainvoke(input, config=config, **kwargs)
        return self._clean_response(response)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        response = super().invoke(input, config=config, **kwargs)
        return self._clean_response(response)

    async def agenerate(
        self,
        messages: Any,
        stop: Any = None,
        callbacks: Any = None,
        **kwargs: Any,
    ) -> Any:
        response = await super().agenerate(messages, stop=stop, callbacks=callbacks, **kwargs)
        return self._clean_response(response)

    def generate(
        self,
        messages: Any,
        stop: Any = None,
        callbacks: Any = None,
        **kwargs: Any,
    ) -> Any:
        response = super().generate(messages, stop=stop, callbacks=callbacks, **kwargs)
        return self._clean_response(response)


llm = JsonCleanChatOpenAI(
    **get_evaluation_llm_config(),
    api_key=_required_env("SILICONFLOW_API_KEY"),
)

embedding_model = OpenAIEmbeddings(
    model=os.getenv("VIKNOW_EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B"),
    base_url=os.getenv("EMBEDDING_BASE_URL", "http://ai.qingxiang.tech:8601/v1"),
    api_key=os.getenv("EMBEDDING_API_KEY"),
    # Previous Ollama configuration:
    # OllamaEmbeddings(
    #     model="bge-m3:latest",
    #     base_url="http://10.168.1.207:11434",
    # )
)

class TestsetEvaluator:
    DEPRECATED_METRIC_COLUMNS = {
        "semantic_requirement_alignment",
    }
    METRIC_GROUPS = {
        "context_metrics": [
            "context_precision",
        ],
        "reliability_metrics": [
            "evidence_consistency",
            "all_citation_completeness",
        ],
        "relevance_metrics": [
            "question_coverage",
            "requirement_alignment",
        ],
        "professionalism_metrics": [
            "answer_professionalism",
        ],
    }
    DEFAULT_METRIC_NAMES = [
        "llm_context_precision_without_reference",
        "context_recall",
        "faithfulness",
        "ner_faithfulness",
        "answer_correctness",
    ]
    CONTEXT_DEPENDENT_METRIC_NAMES = {
        "llm_context_precision_without_reference",
        "context_precision",
        "context_recall",
        "faithfulness",
        "ner_faithfulness",
        "evidence_consistency",
        "hallucination_rate",
    }
    SUPPORTED_METRIC_NAMES = {
        "llm_context_precision_without_reference",
        "context_precision",
        "context_recall",
        "faithfulness",
        "ner_faithfulness",
        "answer_correctness",
        "evidence_consistency",
        "all_citation_completeness",
        "question_coverage",
        "requirement_alignment",
        "answer_professionalism",
    }
    METRIC_ALIASES = {
        "citation_completeness": "all_citation_completeness",
        "context_recall": "context_precision",
    }

    def __init__(self, config_overrides: dict[str, Any] | None = None):
        with open("config.yaml", 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        self.config = config.get("testset_evaluator", {})
        if config_overrides:
            self.config.update(config_overrides)
        self.language = self.config.get("language", "chinese")
        explicit_model = str(self.config.get("ragas_model") or "").strip()
        self.legacy_correctness = explicit_model.casefold() == "pro/deepseek-ai/deepseek-v3.2"
        if explicit_model:
            model_config = get_evaluation_llm_config()
            model_config["model"] = explicit_model
            self.llm = JsonCleanChatOpenAI(
                **model_config, api_key=_required_env("SILICONFLOW_API_KEY")
            )
        else:
            self.llm = llm
        self.embedding_model = embedding_model
        self.metrics = self.build_metrics()
        self.context_dependent_metric_names = self.CONTEXT_DEPENDENT_METRIC_NAMES
        self.all_metric_names = []
        for metric in self.metrics:
            self.all_metric_names.append(metric.name)
            if metric.name == "context_precision":
                self.all_metric_names.append(
                    "context_precision_max_denominator"
                )
                self.all_metric_names.append("context_recall")
            if metric.name == "evidence_consistency":
                self.all_metric_names.append("hallucination_rate")
            if metric.name == "all_citation_completeness":
                self.all_metric_names.append("core_citation_completeness")
            if metric.name == "question_coverage":
                self.all_metric_names.append("question_coverage_reason")
            if metric.name == "answer_professionalism":
                self.all_metric_names.extend(
                    [
                        "domain_knowledge_professionalism",
                        "engineering_analysis_professionalism",
                        "engineering_practice_professionalism",
                        "technical_service_professionalism",
                    ]
                )
        # self.metrics = [Faithfulness()]

    def configured_metric_names(self) -> list[str]:
        if self.config.get("correctness_only", False):
            return ["answer_correctness"]

        raw_metrics = self.config.get("metrics")
        if raw_metrics is None:
            return list(self.DEFAULT_METRIC_NAMES)

        if isinstance(raw_metrics, str):
            metric_names = [
                item.strip() for item in raw_metrics.split(",") if item.strip()
            ]
        elif isinstance(raw_metrics, list):
            metric_names = [
                str(item).strip() for item in raw_metrics if str(item).strip()
            ]
        else:
            raise ValueError("testset_evaluator.metrics 必须是字符串或列表")

        supported_names = (
            self.SUPPORTED_METRIC_NAMES
            | set(self.METRIC_GROUPS)
            | set(self.METRIC_ALIASES)
        )
        unsupported = [name for name in metric_names if name not in supported_names]
        if unsupported:
            raise ValueError(f"不支持的评测指标: {unsupported}")
        if not metric_names:
            raise ValueError("testset_evaluator.metrics 不能为空")

        expanded_names: list[str] = []
        for name in metric_names:
            concrete_names = self.METRIC_GROUPS.get(name, [name])
            for concrete_name in concrete_names:
                concrete_name = self.METRIC_ALIASES.get(
                    concrete_name, concrete_name
                )
                if concrete_name not in expanded_names:
                    expanded_names.append(concrete_name)
        return expanded_names

    def build_metrics(self):
        metrics = []
        metric_names = self.configured_metric_names()

        if "llm_context_precision_without_reference" in metric_names:
            context_precision = LLMContextPrecisionWithoutReference()
            prompt = asyncio.run(
                context_precision.adapt_prompts(
                    language=self.language,
                    llm=self.llm,
                    adapt_instruction=True,
                )
            )
            context_precision.set_prompts(**prompt)
            logger.debug(f"Adapted prompt for LLMContextPrecisionWithoutReference: {prompt}")
            metrics.append(context_precision)

        if "context_precision" in metric_names:
            metrics.append(ContextPrecision())

        if "faithfulness" in metric_names:
            faithfulness = Faithfulness()
            prompt = asyncio.run(
                    faithfulness.adapt_prompts(
                        language=self.language,
                        llm=self.llm,
                        adapt_instruction=True,
                    )
                )
            prompt['statement_generator_prompt'].instruction += "\nOnly output valid JSON."
            faithfulness.set_prompts(**prompt)
            logger.debug(f"Adapted prompt for Faithfulness: {prompt}")
            metrics.append(faithfulness)

        if "ner_faithfulness" in metric_names or "answer_correctness" in metric_names:
            configured_modes = self.config.get("answer_correctness_modes")
            if configured_modes is None:
                configured_modes = [
                    self.config.get("answer_correctness_mode", "conclusion")
                ]
            if isinstance(configured_modes, str):
                configured_modes = [
                    item.strip() for item in configured_modes.split(",") if item.strip()
                ]
            modes = list(dict.fromkeys(configured_modes))
            for mode in modes:
                correctness_class = LegacyAnswerCoreCorrectness if self.legacy_correctness else AnswerCoreCorrectness
                answer_correctness = correctness_class(mode=mode)
                answer_correctness.beta = self.config.get("answer_correctness_beta", 1.0)
                answer_correctness.name = (
                    "answer_correctness"
                    if len(modes) == 1
                    else f"answer_correctness(mode={mode})"
                )
                if answer_correctness.mode == "score_points":
                    prompt_attributes = (
                        "score_point_extraction_prompt",
                        "score_point_coverage_prompt",
                    )
                else:
                    prompt_attributes = (
                        "statement_generator_prompt",
                        "correctness_prompt",
                    )

                async def adapt_active_prompts(metric=answer_correctness, attributes=prompt_attributes):
                    adapted_prompts = await asyncio.gather(
                        *(
                            getattr(metric, attribute).adapt(
                                target_language=self.language,
                                llm=self.llm,
                                adapt_instruction=True,
                            )
                            for attribute in attributes
                        )
                    )
                    return {prompt.name: prompt for prompt in adapted_prompts}

                prompt = asyncio.run(adapt_active_prompts())
                answer_correctness.set_prompts(**prompt)
                logger.debug(f"Adapted prompts for {answer_correctness.name}: {prompt}")
                metrics.append(answer_correctness)

        metric_factories = {
            "evidence_consistency": EvidenceConsistency,
            "all_citation_completeness": CitationCompleteness,
            "question_coverage": QuestionCoverage,
            "requirement_alignment": RequirementAlignment,
            "answer_professionalism": AnswerProfessionalism,
        }
        for metric_name, metric_factory in metric_factories.items():
            if metric_name in metric_names:
                metrics.append(metric_factory())

        metric_order = {name: index for index, name in enumerate(metric_names)}
        metrics.sort(
            key=lambda metric: metric_order.get(
                metric.name.split("(mode=", 1)[0], len(metric_order)
            )
        )

        return metrics

    @staticmethod
    def _context_text(value: Any) -> str | None:
        if isinstance(value, dict):
            # Conversation/tool messages are Trace, not evidence passages.
            if (
                value.get("role") in {"assistant", "tool", "user"}
                or "tool_calls" in value
                or "tool_call_id" in value
            ):
                return None
            for key in ("content", "text", "chunk_content", "segment_content", "page_content"):
                content = value.get(key)
                if isinstance(content, str) and content.strip():
                    return content.strip()
            return None
        if not isinstance(value, (str, bytes, bytearray)):
            return None
        text = value.decode("utf-8", errors="replace") if isinstance(value, (bytes, bytearray)) else value
        text = str(text).strip()
        if not text:
            return None
        mapping = TestsetEvaluator._parse_context_mapping(text)
        if mapping is not None and (
            mapping.get("role") in {"assistant", "tool", "user"}
            or "tool_calls" in mapping
            or "tool_call_id" in mapping
        ):
            return None
        return text

    @staticmethod
    def _parse_context_mapping(value: str) -> dict[str, Any] | None:
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(value)
            except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                return parsed
        return None

    @classmethod
    def _parse_context_field(cls, raw_value: Any) -> list[str]:
        if isinstance(raw_value, list):
            output = []
            for item in raw_value:
                text = cls._context_text(item)
                if text:
                    output.append(text)
            return output
        if raw_value is None:
            return []
        if not isinstance(raw_value, (str, bytes, bytearray)) and pd.isna(raw_value):
            return []
        if isinstance(raw_value, (str, bytes, bytearray)):
            value = raw_value.decode("utf-8", errors="replace") if isinstance(raw_value, (bytes, bytearray)) else raw_value
            value = value.strip()
            if not value:
                return []

            # Avoid parsing raw CSV text as Python source; strings like "\m", "\c",
            # "\p" are invalid escape sequences and trigger SyntaxWarning.
            if not (value.startswith("[") and value.endswith("]")):
                return [value]

            try:
                parsed = json.loads(value)
            except Exception:
                try:
                    # Contexts may be Python-list reprs rather than JSON, and
                    # include LaTeX such as ``\m`` or ``\%``. literal_eval
                    # preserves those backslashes but emits SyntaxWarning.
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", SyntaxWarning)
                        parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    return [value]

            if isinstance(parsed, list):
                return cls._parse_context_field(parsed)
            if isinstance(parsed, str) and parsed.strip():
                text = cls._context_text(parsed)
                return [text] if text else []
            return []
        text = cls._context_text(raw_value)
        return [text] if text else []

    @staticmethod
    def _drop_blank_header_columns(df: DataFrame) -> DataFrame:
        blank_header_columns = [
            column
            for column in df.columns
            if not str(column).strip()
            or re.fullmatch(r"Unnamed:\s*\d+(?:\.\d+)?", str(column))
        ]
        return df.drop(columns=blank_header_columns)

    @staticmethod
    def _drop_redundant_answer_correctness_columns(df: DataFrame) -> DataFrame:
        redundant_columns = [
            column
            for column in df.columns
            if str(column).startswith("answer_correctness")
            and str(column).endswith(("_fbeta", "_final", "_semantic_similarity"))
        ]
        return df.drop(columns=redundant_columns, errors="ignore")

    @staticmethod
    def _normalize_answer_correctness_columns(
        result_df: DataFrame, metrics: list
    ) -> DataFrame:
        correctness_metrics = [
            metric
            for metric in metrics
            if isinstance(metric, (AnswerCoreCorrectness, LegacyAnswerCoreCorrectness))
        ]
        single_mode = len(correctness_metrics) == 1

        for metric in correctness_metrics:
            expected_column = (
                "answer_correctness" if single_mode else metric.name
            )
            mode_suffix = f"(mode={metric.mode})"
            candidate_columns = [metric.name, f"{metric.name}{mode_suffix}"]
            if single_mode:
                candidate_columns.extend(
                    [
                        f"answer_correctness{mode_suffix}",
                        f"answer_correctness{mode_suffix}{mode_suffix}",
                    ]
                )

            for column in dict.fromkeys(candidate_columns):
                if column == expected_column or column not in result_df.columns:
                    continue
                if expected_column in result_df.columns:
                    result_df[expected_column] = result_df[expected_column].combine_first(
                        result_df[column]
                    )
                else:
                    result_df[expected_column] = result_df[column]
                result_df = result_df.drop(columns=[column])

        return TestsetEvaluator._drop_redundant_answer_correctness_columns(result_df)

    @classmethod
    def load_evaluation_dataset_from_csv(
        cls,
        file_path: str,
        context_column: str = "retrieved_contexts",
    ) -> tuple[EvaluationDataset, bool]:
        """Load an evaluation dataset from a CSV file."""
        df = pd.read_csv(file_path, encoding='utf-8')
        df = cls._drop_blank_header_columns(df)
        df = cls._drop_redundant_answer_correctness_columns(df)
        df = df.drop(
            columns=list(cls.DEPRECATED_METRIC_COLUMNS),
            errors="ignore",
        )
        # Only use an explicitly named evidence-text field. ``context`` is
        # preserved as a raw agent Trace and must never be aliased here.
        if context_column in df.columns:
            df['retrieved_contexts'] = df[context_column]
        elif context_column == 'retrieved_contexts' and 'retrieved_context' in df.columns:
            df['retrieved_contexts'] = df['retrieved_context']
        else:
            df['retrieved_contexts'] = "[]"
        had_retrieved_col = context_column in df.columns or (
            context_column == 'retrieved_contexts' and 'retrieved_context' in df.columns
        )

        if 'retrieved_contexts' not in df.columns:
            # Allow web API direct-answer CSVs to pass schema validation.
            df['retrieved_contexts'] = "[]"
        if 'reference_contexts' not in df.columns:
            df['reference_contexts'] = "[]"
        if 'reference' not in df.columns:
            df['reference'] = ""

        # convert df to list of dict
        data = df.to_dict(orient='records')
        has_non_empty_retrieval = False
        for item in data:
            item.setdefault('retrieved_contexts', [])
            item.setdefault('reference_contexts', [])
            item.setdefault('reference', "")

            # Handle NaN values
            for key, value in item.items():
                if pd.isna(value):
                    if key in ['reference_contexts', 'retrieved_contexts']:
                        item[key] = []
                    else:
                        item[key] = ""

            item['reference_contexts'] = cls._parse_context_field(item.get('reference_contexts'))
            item['retrieved_contexts'] = cls._parse_context_field(item.get('retrieved_contexts'))
            if item['retrieved_contexts']:
                has_non_empty_retrieval = True

        # whitelist = [82]
        # data = [q for i, q in enumerate(data) if i in whitelist]
        evaluation_dataset = EvaluationDataset.from_list(data)
        has_retrieval_context = had_retrieved_col and has_non_empty_retrieval
        return evaluation_dataset, has_retrieval_context


    def evaluate_dataset_with_llm(
        self,
        evaluation_dataset: EvaluationDataset,
        metrics: list | None,
        checkpoint: SampleCheckpoint | None = None,
        output_path: str | None = None,
    ) -> DataFrame:
    # 先转df，过滤空response，直接不打分
        df = self._drop_redundant_answer_correctness_columns(evaluation_dataset.to_pandas())
        if output_path is not None:
            df = self._merge_existing_output_columns(df, output_path)
        active_metrics = self.metrics if metrics is None else metrics
    
        def is_empty(s):
            if pd.isna(s):
                return True
            s = str(s).strip()
            return s in ("", "none", "nan", "[]")

    # 标记空response行
        empty_mask = df["response"].apply(is_empty)

        completed_rows: set[int] = set()
        if checkpoint is not None:
            for row_idx, values in checkpoint.completed_results().items():
                if not isinstance(values, dict) or row_idx not in df.index:
                    continue
                completed_rows.add(row_idx)
                for column, value in values.items():
                    if not is_answer_correctness_similarity(column):
                        df.at[row_idx, column] = value
            for row_idx in df.index[empty_mask]:
                if int(row_idx) not in completed_rows:
                    checkpoint.record(int(row_idx), "success", {})
                    completed_rows.add(int(row_idx))
    
    # 只拿非空的去打分
        pending_mask = pd.Series(
            ~df.index.isin(completed_rows), index=df.index
        )
        valid_df = df[~empty_mask & pending_mask].copy()
        if valid_df.empty:
            return df

        if not active_metrics:
            if checkpoint is not None:
                for row_idx in df.index[pending_mask]:
                    checkpoint.record(int(row_idx), "success", {})
            return df

        if checkpoint is not None:
            checkpoint.mark_running([int(idx) for idx in valid_df.index])
        if output_path is not None:
            write_dataframe_atomic(df, output_path, encoding="utf-8")

        context_precision_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, ContextPrecision)
            ),
            None,
        )
        if context_precision_metric is not None:
            context_precision_metric.recall_scores_by_user_input.clear()
            context_precision_metric.max_denominators_by_user_input.clear()

        question_coverage_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, QuestionCoverage)
            ),
            None,
        )
        if question_coverage_metric is not None:
            question_coverage_metric.reasons_by_user_input.clear()

    # 重建只含有效数据的评估数据集
        for column in ("retrieved_contexts", "reference_contexts"):
            if column in valid_df.columns:
                valid_df[column] = valid_df[column].map(
                    self._parse_context_field
                )
        valid_dataset = EvaluationDataset.from_pandas(valid_df)
        target_indices = [int(idx) for idx in valid_df.index]
        # Keep Stage 3 failures visible in the score CSV as well as the checkpoint.
        if "evaluation_error" not in df.columns:
            df["evaluation_error"] = ""
        citation_completeness_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, CitationCompleteness)
            ),
            None,
        )
        professionalism_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, AnswerProfessionalism)
            ),
            None,
        )

        def record_stage3_row(
            local_idx: int,
            scores: dict[str, Any],
            failed: bool,
            error: str,
        ) -> None:
            if checkpoint is None or local_idx < 0 or local_idx >= len(target_indices):
                return
            row_idx = target_indices[local_idx]
            user_input = df.at[row_idx, "user_input"]
            row_scores = dict(scores)
            if context_precision_metric is not None:
                row_scores["context_precision_max_denominator"] = (
                    context_precision_metric.max_denominators_by_user_input.get(user_input)
                )
                row_scores["context_recall"] = (
                    context_precision_metric.recall_scores_by_user_input.get(user_input)
                )
            if question_coverage_metric is not None:
                row_scores["question_coverage_reason"] = (
                    question_coverage_metric.reasons_by_user_input.get(user_input)
                )
            if "evidence_consistency" in row_scores:
                row_scores["hallucination_rate"] = (
                    hallucination_rate_from_faithfulness(
                        row_scores["evidence_consistency"]
                    )
                )
            if citation_completeness_metric is not None:
                row_scores["core_citation_completeness"] = (
                    citation_completeness_metric.core_scores_by_user_input.get(user_input)
                )
            if professionalism_metric is not None:
                dimensions = professionalism_metric.dimension_scores_by_user_input.get(
                    user_input, {}
                )
                for column in (
                    "domain_knowledge_professionalism",
                    "engineering_analysis_professionalism",
                    "engineering_practice_professionalism",
                    "technical_service_professionalism",
                ):
                    row_scores[column] = dimensions.get(column)
            if error:
                row_scores["error"] = error
            row_scores["evaluation_error"] = str(error)[:2000] if error else ""
            for column, value in row_scores.items():
                if column != "error":
                    df.at[row_idx, column] = value
            checkpoint.record(
                row_idx,
                "failed" if failed else "success",
                row_scores,
            )
            if output_path is not None:
                write_dataframe_atomic(df, output_path, encoding="utf-8")

        results = evaluate(
            dataset=valid_dataset,
            metrics=active_metrics,
            llm=self.llm,
            embeddings=self.embedding_model,
            run_config=RunConfig(
                max_retries=1,
                max_wait=60,
                max_workers=self.config.get("max_workers", 4),
                log_tenacity=True,
                timeout=self.config.get("timeout", 600),
            ),
            on_row_complete=(record_stage3_row if checkpoint is not None else None),
        )
        res_df = results.to_pandas()
        res_df = self._normalize_answer_correctness_columns(
            res_df, active_metrics
        )
        res_df = res_df.reset_index(drop=True)
        if context_precision_metric is not None:
            max_denominators = (
                context_precision_metric.max_denominators_by_user_input
            )
            res_df["context_precision_max_denominator"] = res_df[
                "user_input"
            ].map(max_denominators.get)
            recall_scores = (
                context_precision_metric.recall_scores_by_user_input
            )
            res_df["context_recall"] = res_df["user_input"].map(
                recall_scores.get
            )

        if question_coverage_metric is not None:
            reasons = question_coverage_metric.reasons_by_user_input
            res_df["question_coverage_reason"] = res_df["user_input"].map(
                reasons.get
            )

        if "evidence_consistency" in res_df.columns:
            evidence_scores = pd.to_numeric(
                res_df["evidence_consistency"], errors="coerce"
            )
            res_df["hallucination_rate"] = evidence_scores.map(
                hallucination_rate_from_faithfulness
            )

        citation_completeness_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, CitationCompleteness)
            ),
            None,
        )
        if citation_completeness_metric is not None:
            core_scores = citation_completeness_metric.core_scores_by_user_input
            res_df["core_citation_completeness"] = res_df["user_input"].map(
                core_scores.get
            )

        professionalism_metric = next(
            (
                metric
                for metric in active_metrics
                if isinstance(metric, AnswerProfessionalism)
            ),
            None,
        )
        if professionalism_metric is not None:
            dimension_columns = [
                "domain_knowledge_professionalism",
                "engineering_analysis_professionalism",
                "engineering_practice_professionalism",
                "technical_service_professionalism",
            ]
            scores_by_user_input = (
                professionalism_metric.dimension_scores_by_user_input
            )
            for column in dimension_columns:
                res_df[column] = res_df["user_input"].map(
                    lambda user_input, dimension=column: scores_by_user_input
                    .get(user_input, {})
                    .get(dimension)
                )

    # 把分数回填，空行保持无分
        for col in res_df.columns:
            df.loc[target_indices, col] = res_df[col].values

        metric_columns = [
            name for name in self.all_metric_names if name in df.columns
        ]
        metric_column_set = set(metric_columns)
        non_metric_columns = [
            name for name in df.columns if name not in metric_column_set
        ]
        return df[non_metric_columns + metric_columns]

    def _merge_existing_output_columns(
        self, source_df: DataFrame, output_path: str
    ) -> DataFrame:
        """Carry prior Stage 3 columns into the progress frame before writing it."""
        if not os.path.exists(output_path) or "user_input" not in source_df.columns:
            return source_df

        try:
            existing_df = pd.read_csv(output_path, encoding="utf-8-sig")
            existing_df = self._drop_blank_header_columns(existing_df)
            if "user_input" not in existing_df.columns:
                return source_df

            input_path = self.config.get("input")
            if input_path and os.path.exists(input_path):
                source_columns = set(
                    pd.read_csv(input_path, encoding="utf-8-sig", nrows=0).columns
                )
            else:
                source_columns = set(source_df.columns)

            metric_columns = set(self.all_metric_names)
            metric_columns.update(
                column
                for column in existing_df.columns
                if str(column).endswith("_diagnostics")
            )

            source_keys = self._occurrence_keys(source_df["user_input"].tolist())
            existing_keys = self._occurrence_keys(existing_df["user_input"].tolist())
            existing_positions = {
                key: position for position, key in enumerate(existing_keys)
            }

            for column in existing_df.columns:
                if column in source_columns and column not in metric_columns:
                    continue
                if column not in source_df.columns:
                    source_df[column] = pd.NA
                for row_index, key in zip(source_df.index, source_keys):
                    existing_position = existing_positions.get(key)
                    if existing_position is None:
                        continue
                    value = existing_df.iloc[existing_position][column]
                    if pd.isna(value) or (
                        isinstance(value, str) and not value.strip()
                    ):
                        continue
                    source_df.at[row_index, column] = value
            return source_df
        except Exception as exc:
            logger.warning(
                "Could not carry existing Stage 3 columns into the evaluation frame: {}",
                exc,
            )
            return source_df
    
    def _restore_source_columns(self, output_df: DataFrame) -> DataFrame:
        """Restore raw inputs that Ragas' EvaluationDataset schema drops."""
        input_path = self.config.get("input")
        if not input_path or not os.path.exists(input_path):
            return output_df

        source_df = pd.read_csv(input_path, encoding="utf-8-sig")
        source_df = self._drop_blank_header_columns(source_df)
        if "user_input" not in source_df.columns or "user_input" not in output_df.columns:
            logger.warning("Cannot restore source columns: user_input is missing")
            return output_df

        source_keys = self._occurrence_keys(source_df["user_input"].tolist())
        output_keys = self._occurrence_keys(output_df["user_input"].tolist())
        source_positions = {key: index for index, key in enumerate(source_keys)}
        # Align rows one by one instead of requiring identical row counts. Blank
        # padding rows in the source CSV, plus metric rows appended for unmatched
        # user_input, used to trip this guard and drop every raw column
        # (trace_id, context, metadata, citations, ...).
        source_indices = [source_positions.get(key) for key in output_keys]
        matched = sum(index is not None for index in source_indices)
        if matched == 0:
            logger.warning(
                "Cannot restore source columns: no user_input matched "
                "({} input rows, {} output rows)",
                len(source_keys),
                len(output_keys),
            )
            return output_df
        if matched != len(output_keys):
            logger.warning(
                "Partially restoring source columns: {} of {} output rows matched "
                "({} input rows)",
                matched,
                len(output_keys),
                len(source_keys),
            )

        raw_columns = {
            "context",
            "agent_evidence_contexts",
            "metadata",
            "citations",
            "reference_contexts",
            "request_status",
            "request_error",
        }
        restored_columns: list[str] = []
        for column in source_df.columns:
            if column not in output_df.columns or column in raw_columns:
                output_df[column] = [
                    source_df.iloc[index][column] if index is not None else pd.NA
                    for index in source_indices
                ]
                restored_columns.append(column)

        if restored_columns:
            logger.info("Restored raw source columns for Stage 3: {}", restored_columns)
        return output_df

    @staticmethod
    def _align_key(value: Any) -> str:
        """NaN/None-safe key for aligning raw source rows with metric rows."""
        return "" if pd.isna(value) else str(value)

    @classmethod
    def _occurrence_keys(cls, values: list[Any]) -> list[tuple[str, int]]:
        """Disambiguate repeated questions by their occurrence order."""
        counts: dict[str, int] = {}
        keys: list[tuple[str, int]] = []
        for value in values:
            key = cls._align_key(value)
            occurrence = counts.get(key, 0)
            counts[key] = occurrence + 1
            keys.append((key, occurrence))
        return keys

    def update_csv_with_metrics(self, output_path: str, metric_df: DataFrame):
        """更新CSV输出文件中的metric数据，保留原有的其他列数据"""
        try:
            metric_df = self._drop_blank_header_columns(metric_df)
            metric_df = self._normalize_answer_correctness_columns(
                metric_df, self.metrics
            )
            # 首先检查csv文件是否存在,不存在则直接写入metric_df
            if not os.path.exists(output_path):
               input_path = self.config.get("input")
               if input_path and os.path.exists(input_path):
                   original_df = pd.read_csv(input_path, encoding='utf-8')
                   original_df = self._drop_blank_header_columns(original_df)
                   original_df = self._normalize_answer_correctness_columns(
                       original_df, self.metrics
                   )
                   original_df = original_df.drop(
                       columns=list(self.DEPRECATED_METRIC_COLUMNS),
                       errors="ignore",
                   )
                   output_df = original_df.copy()
                   original_keys = self._occurrence_keys(
                       original_df['user_input'].tolist()
                   )
                   original_key_to_index = {
                       key: idx for idx, key in zip(original_df.index, original_keys)
                   }
                   metric_keys = self._occurrence_keys(
                       metric_df['user_input'].tolist()
                   )
                   base_columns = [
                       'user_input', 'response', 'reference', 'reference_contexts',
                        'retrieved_contexts', 'context', 'agent_evidence_contexts',
                        'metadata', 'citations',
                       'synthesizer_name',
                   ]
                   metric_columns = [col for col in metric_df.columns if col not in base_columns]
                   for col in metric_columns:
                       if col not in output_df.columns:
                           output_df[col] = pd.NA
                       for (_, metric_row), key in zip(
                           metric_df.iterrows(), metric_keys
                       ):
                           if key in original_key_to_index:
                               original_idx = original_key_to_index[key]
                               new_value = metric_row[col]
                               if pd.isna(new_value) or new_value is None or (isinstance(new_value, str) and new_value.strip() == ''):
                                   continue
                               output_df.loc[original_idx, col] = new_value
                   write_dataframe_atomic(output_df, output_path, encoding="utf-8")
               else:
                   write_dataframe_atomic(metric_df, output_path, encoding="utf-8")
               logger.info(f"Write to new CSV file: {output_path}")
               return

            # 读取原始CSV文件
            original_df = pd.read_csv(output_path, encoding='utf-8')
            original_df = self._drop_blank_header_columns(original_df)
            original_df = self._normalize_answer_correctness_columns(
                original_df, self.metrics
            )
            original_df = original_df.drop(
                columns=list(self.DEPRECATED_METRIC_COLUMNS),
                errors="ignore",
            )
            logger.info(f"Original CSV shape: {original_df.shape}")
            
            # 获取metric列（排除基础数据列）
            base_columns = [
                'user_input', 'response', 'reference', 'reference_contexts',
                'retrieved_contexts', 'context', 'agent_evidence_contexts',
                'metadata', 'citations',
                'synthesizer_name',
            ]
            metric_columns = [col for col in metric_df.columns if col not in base_columns]
            logger.info(f"Metric columns to update: {metric_columns}")
            
            # 创建输出DataFrame，从原始数据开始
            output_df = original_df.copy()
            
            # 创建user_input到索引的映射
            original_keys = self._occurrence_keys(
                original_df['user_input'].tolist()
            )
            original_key_to_index = {
                key: idx for idx, key in zip(original_df.index, original_keys)
            }
            metric_keys = self._occurrence_keys(metric_df['user_input'].tolist())
            
            # 更新或添加metric列
            for col in metric_columns:
                # 如果原始CSV中没有这个列，先添加这个列并填充NaN
                if col not in output_df.columns:
                    output_df[col] = pd.NA

                # Align duplicate questions by their occurrence, not just text.
                for (_, metric_row), key in zip(
                    metric_df.iterrows(), metric_keys
                ):
                    user_input, _ = key
                    if key in original_key_to_index:
                        original_idx = original_key_to_index[key]
                        new_value = metric_row[col]
                        if pd.isna(new_value) or new_value is None or (isinstance(new_value, str) and new_value.strip() == ''):
                            continue  # skip empty new values
                        output_df.loc[original_idx, col] = new_value
                    else:
                        # 如果user_input在原始数据中不存在，则添加新行
                        new_row = {c: pd.NA for c in output_df.columns}
                        new_row['user_input'] = user_input
                        new_row[col] = metric_row[col]
                        # pandas>=2.0 不再支持 DataFrame.append，使用 concat
                        output_df = pd.concat([output_df, pd.DataFrame([new_row])], ignore_index=True)
                        # 立刻更新映射，避免后续其他metric列为同一user_input重复新增行
                        original_key_to_index[key] = len(output_df) - 1
            
            output_df = self._restore_source_columns(output_df)
            output_df = self._drop_blank_header_columns(output_df)
            output_df = self._drop_redundant_answer_correctness_columns(output_df)

            # 保存更新后的CSV文件
            write_dataframe_atomic(output_df, output_path, encoding="utf-8")
            logger.info(f"Successfully updated CSV file: {output_path}")
            logger.info(f"Updated CSV shape: {output_df.shape}")
            
        except Exception as e:
            logger.error(f"Error updating CSV file: {str(e)}")
            # 如果更新失败，回退到原始行为
            logger.info("Falling back to original behavior - saving full metric dataframe")
            write_dataframe_atomic(metric_df, output_path, encoding="utf-8")
    

    def test_evaluation(self):
        input_path = self.config.get("input")
        output_path = self.config.get("output", "testset_evaluation.csv")
        assert input_path is not None, "Input path must be specified in the config."
        assert os.path.exists(input_path), f"Input file does not exist: {input_path}"

        start_time = time.time()
        evaluation_dataset, has_retrieval_context = self.load_evaluation_dataset_from_csv(
            input_path,
            context_column=self.config.get("context_column", "retrieved_contexts"),
        )

        effective_metrics = self.metrics
        skipped_metric_names: list[str] = []
        if not has_retrieval_context and not self.config.get("correctness_only", False):
            effective_metrics = [
                metric for metric in self.metrics
                if metric.name not in self.context_dependent_metric_names
            ]
            skipped_metric_names = [
                name for name in self.all_metric_names
                if name in self.context_dependent_metric_names
            ]
            logger.warning(
                "No retrieval contexts detected in input CSV. "
                f"Fallback to non-context metrics only. Skipped: {skipped_metric_names}"
            )

        checkpoint_frame = evaluation_dataset.to_pandas()
        checkpoint_config = {
            "metrics": [metric.name for metric in effective_metrics],
            "evaluator_config": self.config,
            "skipped_metrics": skipped_metric_names,
        }
        if any(
            isinstance(metric, (AnswerCoreCorrectness, LegacyAnswerCoreCorrectness))
            for metric in effective_metrics
        ):
            checkpoint_config["answer_correctness_scoring_version"] = (
                LEGACY_CORRECTNESS_VERSION if self.legacy_correctness else ANSWER_CORRECTNESS_SCORING_VERSION
            )
        checkpoint = dataframe_checkpoint(
            input_path=input_path,
            output_path=output_path,
            stage="stage3_ragas_v2",
            frame=checkpoint_frame,
            config=checkpoint_config,
        )
        if not Path(output_path).exists():
            write_dataframe_atomic(checkpoint_frame, output_path, encoding="utf-8")
        metric_df = self.evaluate_dataset_with_llm(
            evaluation_dataset,
            effective_metrics,
            checkpoint=checkpoint,
            output_path=output_path,
        )

        # Keep a stable metric-column schema even when some metrics are skipped.
        for metric_name in self.all_metric_names:
            if metric_name not in metric_df.columns:
                metric_df[metric_name] = pd.NA

        # 从原始 response CSV 带出分组列与 trace_id，便于报告分组和链路追溯。
        # 这里按 user_input 合并，即使源 CSV 含空行或与评分行数不一致也能保留。
        try:
            source_df = pd.read_csv(input_path, encoding='utf-8', dtype={'trace_id': 'string'})
            passthrough_columns = [
                column
                for column in ('synthesizer_name', 'trace_id')
                if column in source_df.columns
            ]
            if passthrough_columns:
                metric_df = metric_df.merge(
                    source_df[['user_input', *passthrough_columns]].drop_duplicates('user_input'),
                    on='user_input', how='left'
                )
        except Exception as e:
            logger.warning(f"Failed to merge passthrough columns from input CSV: {e}")
        
        # 更新CSV文件：保留原有数据，只更新/新增metric列
        self.update_csv_with_metrics(output_path, metric_df)

        end_time = time.time()
        duration = end_time - start_time
        logger.info(f"Evaluation completed in {duration:.2f} seconds.")
        
        return output_path


def calculate_evaluation_score_from_csv(csv_fp):
    """Calculate overall and per-synthesizer average scores from an evaluation CSV.

    The CSV is expected to contain base columns like:
      - user_input, response, reference, reference_contexts, retrieved_contexts
    and may optionally include a grouping column:
      - synthesizer_name (indicates which synthesizer generated the question)

    All remaining numeric columns are considered metric columns whose means
    will be computed while skipping NaN values.
    """
    df = TestsetEvaluator._drop_redundant_answer_correctness_columns(
        pd.read_csv(csv_fp, encoding='utf-8')
    )

    # Treat these as non-metric columns
    base_columns = [
        'user_input', 'response', 'reference', 'reference_contexts', 'retrieved_contexts',
        'synthesizer_name', 'context_precision_max_denominator',
        'question_coverage_reason',
    ]

    # Only take numeric columns as metrics to avoid errors with textual columns
    numeric_cols = set(df.select_dtypes(include=['number', 'bool']).columns.tolist())
    metric_columns = [col for col in numeric_cols if col not in set(base_columns)]

    # Compute overall (global) average for each metric
    overall_scores = {}
    for col in metric_columns:
        if col in df.columns:
            mean_val = pd.to_numeric(df[col], errors='coerce').mean(skipna=True)
            overall_scores[col] = round(float(mean_val), 4) if pd.notna(mean_val) else None

    print(f"Overall Evaluation Scores: {overall_scores}")

    # Compute per-synthesizer averages if column exists
    by_synthesizer = {}
    if 'synthesizer_name' in df.columns:
        grouped = df.groupby('synthesizer_name', dropna=False)
        for synth_name, g in grouped:
            synth_scores = {}
            for col in metric_columns:
                if col in g.columns:
                    mean_val = pd.to_numeric(g[col], errors='coerce').mean(skipna=True)
                    synth_scores[col] = round(float(mean_val), 4) if pd.notna(mean_val) else None
            by_synthesizer[str(synth_name)] = synth_scores

        print("Per-Synthesizer Evaluation Scores:")
        for synth, scores in by_synthesizer.items():
            print(f"  {synth}: {scores}")

    result = {
        "metadata": {"evaluation_config": get_evaluation_metadata()},
        "overall": overall_scores,
        "by_synthesizer": by_synthesizer,
    }

    # Write result to a JSON file in the same directory as the input CSV
    try:
        base_dir = os.path.dirname(csv_fp)
        base_name = os.path.splitext(os.path.basename(csv_fp))[0]
        json_fp = os.path.join(base_dir, f"{base_name}_scores.json")
        with open(json_fp, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Saved evaluation scores JSON to: {json_fp}")
    except Exception as e:
        logger.warning(f"Failed to write scores JSON: {e}")

    return result


if __name__ == "__main__":
    evaluator = TestsetEvaluator()
    output_path = evaluator.test_evaluation()
    calculate_evaluation_score_from_csv(output_path)
    
    # calculate_evaluation_score_from_csv("outputs/Keysight_1117_minimalist/testset_Keysight_evaluation.csv")
