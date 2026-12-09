from ragas import EvaluationDataset
from ragas import evaluate
from ragas.run_config import RunConfig

import pandas as pd

from metrics.answer_correctness import AnswerCoreCorrectness, is_answer_correctness_similarity
from metrics.answer_status import (
    ANSWERED,
    EMPTY,
    PARTIAL_ANSWER,
    REFUSED,
    classify_answer_status,
    is_empty_response,
)

from metrics.answer_relevance import (
    QuestionCoverage,
    RequirementAlignment,
)

from metrics.answer_reliability import (
    CitationCompleteness,
    EvidenceConsistency,
    hallucination_rate_from_faithfulness,
)

from metrics.context_metrics import ContextPrecision
from metrics.professionalism import AnswerProfessionalism
from scripts.evaluation_models import (
    get_evaluation_llm_config,
    get_evaluation_metadata,
)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

import ast
import asyncio
import math
import logging
import os
from dotenv import load_dotenv
load_dotenv()
import re
import time
import warnings
import yaml
import json

from loguru import logger
from pandas import DataFrame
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


logging.getLogger("ragas").setLevel(logging.DEBUG)


class JsonCleanChatOpenAI(ChatOpenAI):

    @staticmethod
    def _clean_json_fence(text: str) -> str:
        if not isinstance(text, str):
            return text

        text = text.strip()

        match = re.fullmatch(
            r"```(?:json|JSON)?\s*(.*?)\s*```",
            text,
            flags=re.DOTALL,
        )

        if match:
            return match.group(1).strip()

        if text.startswith("```json"):
            text = text[len("```json"):].strip()

        elif text.startswith("```JSON"):
            text = text[len("```JSON"):].strip()

        elif text.startswith("```"):
            text = text[3:].strip()

        if text.endswith("```"):
            text = text[:-3].strip()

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
                        item["text"] = cls._clean_json_fence(
                            item["text"]
                        )

                    cleaned.append(item)
                else:
                    cleaned.append(item)

            return cleaned

        return content

    @classmethod
    def _clean_response(cls, response):

        if hasattr(response, "content"):
            try:
                response.content = cls._clean_message_content(
                    response.content
                )
            except Exception:
                pass

        if hasattr(response, "generations"):
            try:
                for generation_group in response.generations:
                    for generation in generation_group:

                        message = getattr(
                            generation,
                            "message",
                            None,
                        )

                        if (
                            message is not None
                            and hasattr(message, "content")
                        ):
                            message.content = (
                                cls._clean_message_content(
                                    message.content
                                )
                            )

                        if hasattr(generation, "text"):
                            generation.text = (
                                cls._clean_json_fence(
                                    generation.text
                                )
                            )

            except Exception:
                pass

        return response

    async def ainvoke(
        self,
        input,
        config=None,
        **kwargs,
    ):
        response = await super().ainvoke(
            input,
            config=config,
            **kwargs,
        )

        return self._clean_response(response)

    def invoke(
        self,
        input,
        config=None,
        **kwargs,
    ):
        response = super().invoke(
            input,
            config=config,
            **kwargs,
        )

        return self._clean_response(response)

    async def agenerate(
        self,
        messages,
        stop=None,
        callbacks=None,
        **kwargs,
    ):
        result = await super().agenerate(
            messages,
            stop=stop,
            callbacks=callbacks,
            **kwargs,
        )

        return self._clean_response(result)

    def generate(
        self,
        messages,
        stop=None,
        callbacks=None,
        **kwargs,
    ):
        result = super().generate(
            messages,
            stop=stop,
            callbacks=callbacks,
            **kwargs,
        )

        return self._clean_response(result)


llm = JsonCleanChatOpenAI(
    **get_evaluation_llm_config(),
    api_key=os.environ["SILICONFLOW_API_KEY"],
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
    DEFAULT_RETRIEVED_CONTEXTS_TOP_K = None
    METRIC_GROUPS = {
        "context_metrics": ["context_precision"],
        "reliability_metrics": [
            "evidence_consistency",
            "all_citation_completeness",
        ],
        "relevance_metrics": ["question_coverage", "requirement_alignment"],
        "professionalism_metrics": ["answer_professionalism"],
    }
    DEFAULT_METRIC_NAMES = [
        "answer_correctness",
        "context_precision",
        "evidence_consistency",
        "all_citation_completeness",
        "question_coverage",
        "requirement_alignment",
        "answer_professionalism",
    ]
    SUPPORTED_METRIC_NAMES = set(DEFAULT_METRIC_NAMES)
    METRIC_ALIASES = {
        "context_recall": "context_precision",
        "citation_completeness": "all_citation_completeness",
    }
    DERIVED_METRIC_NAMES = {
        "context_precision": [
            "context_recall",
            "context_precision_max_denominator",
            "context_evaluation_status",
        ],
        "evidence_consistency": ["hallucination_rate"],
        "all_citation_completeness": ["core_citation_completeness"],
        "question_coverage": ["question_coverage_reasons"],
        "answer_professionalism": [
            "domain_knowledge_professionalism",
            "engineering_analysis_professionalism",
            "engineering_practice_professionalism",
            "technical_service_professionalism",
        ],
    }
    NON_APPLICABLE_FOR_NON_ANSWER = {
        "context_precision",
        "context_recall",
        "context_precision_max_denominator",
        "context_evaluation_status",
        "evidence_consistency",
        "hallucination_rate",
        "all_citation_completeness",
        "core_citation_completeness",
        "question_coverage",
        "question_coverage_reasons",
        "requirement_alignment",
        "answer_professionalism",
        "domain_knowledge_professionalism",
        "engineering_analysis_professionalism",
        "engineering_practice_professionalism",
        "technical_service_professionalism",
    }

    def __init__(self, config_overrides: dict[str, Any] | None = None):
        with open("config.yaml", 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        self.config = config.get("testset_evaluator", {})
        if config_overrides:
            self.config.update(config_overrides)
        self.language = self.config.get("language", "chinese")
        self.llm = llm
        self.embedding_model = embedding_model
        self.metrics = self.build_metrics()
        self.context_dependent_metric_names = {
            "context_precision",
            "evidence_consistency",
        }
        self.derived_metric_names = []
        for metric in self.metrics:
            self.derived_metric_names.extend(
                self.DERIVED_METRIC_NAMES.get(metric.name, [])
            )
        self.all_metric_names = [
            *[metric.name for metric in self.metrics],
            *self.derived_metric_names,
        ]

    def configured_metric_names(self) -> list[str]:
        """Resolve configured metric names and groups in declaration order."""
        if self.config.get("correctness_only", False):
            return ["answer_correctness"]

        raw_metrics = self.config.get("metrics")
        if raw_metrics is None:
            return list(self.DEFAULT_METRIC_NAMES)
        if isinstance(raw_metrics, str):
            configured = [item.strip() for item in raw_metrics.split(",")]
        elif isinstance(raw_metrics, list):
            configured = [str(item).strip() for item in raw_metrics]
        else:
            raise ValueError("testset_evaluator.metrics 必须是字符串或列表")

        resolved: list[str] = []
        for name in configured:
            if not name:
                continue
            concrete_names = self.METRIC_GROUPS.get(name, [name])
            for concrete_name in concrete_names:
                concrete_name = self.METRIC_ALIASES.get(
                    concrete_name, concrete_name
                )
                if concrete_name not in self.SUPPORTED_METRIC_NAMES:
                    supported = sorted(
                        self.SUPPORTED_METRIC_NAMES
                        | set(self.METRIC_GROUPS)
                        | set(self.METRIC_ALIASES)
                    )
                    raise ValueError(
                        f"不支持的 1.0 metric={name!r}；可选值：{supported}"
                    )
                if concrete_name not in resolved:
                    resolved.append(concrete_name)
        if not resolved:
            raise ValueError("testset_evaluator.metrics 不能为空")
        return resolved

    def build_metrics(self):
        metrics = []
        metric_names = self.configured_metric_names()

        if "context_precision" in metric_names:
            context_precision = ContextPrecision(
                batch_size=self.config.get("context_evaluation_batch_size", 8),
                batch_retries=self.config.get("context_evaluation_batch_retries", 2),
                batch_timeout=self.config.get("context_evaluation_batch_timeout", 300),
            )
            metrics.append(context_precision)

        if "evidence_consistency" in metric_names:
            evidence_consistency = EvidenceConsistency()
            metrics.append(evidence_consistency)

        metric_factories = {
            "all_citation_completeness": CitationCompleteness,
            "question_coverage": QuestionCoverage,
            "requirement_alignment": RequirementAlignment,
            "answer_professionalism": AnswerProfessionalism,
        }
        for metric_name, metric_factory in metric_factories.items():
            if metric_name in metric_names:
                metrics.append(metric_factory())

        if "answer_correctness" in metric_names:
            answer_correctness = AnswerCoreCorrectness(
                mode=self.config.get("answer_correctness_mode", "conclusion")
            )
            answer_correctness.beta = self.config.get("answer_correctness_beta", 1.0)
            metrics.append(answer_correctness)

        metric_order = {name: index for index, name in enumerate(metric_names)}
        metrics.sort(key=lambda metric: metric_order[metric.name])

        return metrics

    @staticmethod
    def _parse_context_field(raw_value: Any) -> list[str]:
        if isinstance(raw_value, list):
            return [str(x) for x in raw_value if str(x).strip()]
        if raw_value is None:
            return []
        if not isinstance(raw_value, (str, bytes, bytearray)) and pd.isna(raw_value):
            return []
        if isinstance(raw_value, str):
            value = raw_value.strip()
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
                return [str(x) for x in parsed if str(x).strip()]
            if isinstance(parsed, str) and parsed.strip():
                return [parsed.strip()]
            return []
        return [str(raw_value)] if str(raw_value).strip() else []

    @classmethod
    def load_evaluation_dataset_from_csv(
        cls,
        file_path: str,
        retrieved_contexts_top_k: int | None = DEFAULT_RETRIEVED_CONTEXTS_TOP_K,
    ) -> tuple[EvaluationDataset, bool]:
        """Load an evaluation dataset from a CSV file."""
        if retrieved_contexts_top_k is not None and retrieved_contexts_top_k < 1:
            raise ValueError("retrieved_contexts_top_k 必须大于等于 1，或设置为 None")
        df = pd.read_csv(file_path, encoding='utf-8')
        df = df.drop(columns=[column for column in df.columns if is_answer_correctness_similarity(column)])
        if 'retrieved_contexts' not in df.columns and 'retrieved_context' in df.columns:
            df['retrieved_contexts'] = df['retrieved_context']
        had_retrieved_col = 'retrieved_contexts' in df.columns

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
            if retrieved_contexts_top_k is not None:
                item['retrieved_contexts'] = item['retrieved_contexts'][
                    :retrieved_contexts_top_k
                ]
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
        metrics: list | None = None,
        checkpoint: SampleCheckpoint | None = None,
        output_path: str | None = None,
    ) -> DataFrame:
        """Evaluate metrics only on rows where each metric is applicable."""
        for metric in self.metrics:
            if hasattr(metric, "adapt_prompts"):
                prompt_dict = asyncio.run(
                    metric.adapt_prompts(
                        language=self.language,
                        llm=self.llm,
                        adapt_instruction=True
                )
            )
                # 针对 evidence_consistency 特殊追加指令
            if metric.name == "evidence_consistency" and "statement_generator_prompt" in prompt_dict:
                prompt_dict["statement_generator_prompt"].instruction += "\nOnly output valid JSON."
            if hasattr(metric, "set_prompts"):
                metric.set_prompts(**prompt_dict)
        df = evaluation_dataset.to_pandas()
        df = df.drop(columns=[column for column in df.columns if is_answer_correctness_similarity(column)])
        selected_metrics = self.metrics if metrics is None else metrics
        df["answer_status"] = df["response"].map(classify_answer_status)

        completed_rows: set[int] = set()
        row_metric_values: dict[int, dict[str, Any]] = {}
        completed_groups_by_row: dict[int, set[str]] = {}
        group_errors_by_row: dict[int, dict[str, str]] = {}
        if checkpoint is not None:
            completed_rows = set(checkpoint.completed_results())
            for row_idx, values in checkpoint.saved_results().items():
                if not isinstance(values, dict) or row_idx not in df.index:
                    continue
                row_metric_values[row_idx] = {
                    column: value
                    for column, value in values.items()
                    if not column.startswith("_checkpoint_") and column != "error"
                    and not is_answer_correctness_similarity(column)
                }
                saved_groups = values.get("_checkpoint_groups_done", [])
                completed_groups_by_row[row_idx] = (
                    set(saved_groups)
                    if isinstance(saved_groups, (list, tuple, set))
                    else set()
                )
                saved_errors = values.get("_checkpoint_group_errors", {})
                group_errors_by_row[row_idx] = (
                    {str(key): str(value) for key, value in saved_errors.items()}
                    if isinstance(saved_errors, dict)
                    else {}
                )
                for column, value in values.items():
                    if not column.startswith("_checkpoint_") and column != "error" and not is_answer_correctness_similarity(column):
                        df.at[row_idx, column] = value

        context_metrics = [
            metric
            for metric in selected_metrics
            if isinstance(metric, ContextPrecision)
        ]
        correctness_metrics = [
            metric
            for metric in selected_metrics
            if metric.name == "answer_correctness"
        ]
        other_response_metrics = [
            metric
            for metric in selected_metrics
            if not isinstance(metric, ContextPrecision)
            and metric.name != "answer_correctness"
        ]

        applicable_groups_by_row: dict[int, set[str]] = {}

        def save_completed_row(
            group_name: str,
            subset_metrics: list,
            target_indices: list[int],
            local_idx: int,
            scores: dict[str, Any],
            failed: bool,
            error: str,
        ) -> None:
            if local_idx < 0 or local_idx >= len(target_indices):
                return
            row_idx = int(target_indices[local_idx])
            row_values = row_metric_values.setdefault(row_idx, {})
            metric_frame = pd.DataFrame(
                [{"user_input": df.at[row_idx, "user_input"], **scores}]
            )
            self._add_derived_metric_columns(metric_frame, subset_metrics)
            for column in metric_frame.columns:
                if column != "user_input":
                    row_values[column] = metric_frame.iloc[0][column]
                    df.at[row_idx, column] = metric_frame.iloc[0][column]
            if checkpoint is not None:
                groups_done = completed_groups_by_row.setdefault(row_idx, set())
                group_errors = group_errors_by_row.setdefault(row_idx, {})
                if not failed:
                    groups_done.add(group_name)
                    group_errors.pop(group_name, None)
                else:
                    group_errors[group_name] = error or "metric evaluation failed"
                result = dict(row_values)
                result["_checkpoint_groups_done"] = sorted(groups_done)
                result["_checkpoint_groups_required"] = sorted(
                    applicable_groups_by_row.get(row_idx, set())
                )
                result["_checkpoint_group_errors"] = dict(group_errors)
                if group_errors:
                    result["error"] = "; ".join(
                        f"{name}: {message}"
                        for name, message in sorted(group_errors.items())
                    )[:2000]
                all_groups_done = applicable_groups_by_row.get(
                    row_idx, set()
                ).issubset(groups_done)
                checkpoint.record(
                    row_idx,
                    "success" if all_groups_done and not group_errors else (
                        "failed" if group_errors else "running"
                    ),
                    result,
                )
            if output_path is not None:
                write_dataframe_atomic(df, output_path, encoding="utf-8")

        def evaluate_subset(
            mask: pd.Series,
            subset_metrics: list,
            group_name: str,
            *,
            timeout: int | None = None,
        ) -> None:
            if not subset_metrics or not bool(mask.any()):
                return
            subset_df = df.loc[mask].copy()
            for column in ("retrieved_contexts", "reference_contexts"):
                if column in subset_df.columns:
                    subset_df[column] = subset_df[column].map(
                        self._parse_context_field
                    )
            target_index = [int(idx) for idx in subset_df.index]
            subset_dataset = EvaluationDataset.from_pandas(subset_df)
            results = evaluate(
                dataset=subset_dataset,
                metrics=subset_metrics,
                llm=self.llm,
                embeddings=self.embedding_model,
                run_config=RunConfig(
                    max_retries=1,
                    max_wait=60,
                    max_workers=self.config.get("max_workers", 8),
                    log_tenacity=True,
                    timeout=timeout or self.config.get("timeout", 300),
                ),
                on_row_complete=(
                    lambda local_idx, scores, failed, error: save_completed_row(
                        group_name,
                        subset_metrics,
                        target_index,
                        local_idx,
                        scores,
                        failed,
                        error,
                    )
                    if checkpoint is not None
                    else None
                ),
            )
            result_df = results.to_pandas()
            self._add_derived_metric_columns(result_df, subset_metrics)
            for column in result_df.columns:
                df.loc[target_index, column] = result_df[column].to_numpy()

        # Answered and partial responses remain eligible for all metrics.
        pending_mask = pd.Series(~df.index.isin(completed_rows), index=df.index)
        substantive_mask = df["answer_status"].isin(
            [ANSWERED, PARTIAL_ANSWER]
        ) & pending_mask
        context_timeout = self.config.get("timeout", 300)
        if context_metrics and bool(substantive_mask.any()):
            max_context_count = max(
                ContextPrecision._count_precision_contexts(contexts)
                for contexts in df.loc[substantive_mask, "retrieved_contexts"]
            )
            max_batch_size = max(
                1, max(int(metric.batch_size) for metric in context_metrics)
            )
            max_batch_retries = max(
                int(metric.batch_retries) for metric in context_metrics
            )
            max_batch_timeout = max(
                float(metric.batch_timeout) for metric in context_metrics
            )
            max_batches = max(1, math.ceil(max_context_count / max_batch_size))
            # Ragas also wraps the whole metric in a timeout. Raise that outer
            # guard so it cannot cancel a valid sequence of per-batch timeouts.
            # One reference-decomposition call plus all context batches.
            context_timeout = math.ceil(
                max_batch_timeout
                * (max_batches + 1)
                * (max_batch_retries + 1)
                + 60
            )
        # Refusals are scored normally for correctness rather than hard-coded.
        # Empty responses are excluded and therefore remain NaN.
        correctness_mask = df["answer_status"].isin(
            [ANSWERED, PARTIAL_ANSWER, REFUSED]
        ) & ~df["reference"].map(is_empty_response) & pending_mask

        groups = [
            ("context", context_metrics, substantive_mask),
            ("other_response", other_response_metrics, substantive_mask),
            ("correctness", correctness_metrics, correctness_mask),
        ]
        for group_name, group_metrics, group_mask in groups:
            if group_metrics:
                for row_idx in df.index[group_mask]:
                    applicable_groups_by_row.setdefault(int(row_idx), set()).add(
                        group_name
                    )

        if checkpoint is not None:
            for row_idx in df.index[pending_mask]:
                if int(row_idx) not in applicable_groups_by_row:
                    checkpoint.record(int(row_idx), "success", {})
            checkpoint.mark_running(
                [
                    int(row_idx)
                    for row_idx in df.index[pending_mask]
                    if int(row_idx) in applicable_groups_by_row
                ]
            )
        if output_path is not None:
            write_dataframe_atomic(df, output_path, encoding="utf-8")

        for group_name, group_metrics, group_mask in groups:
            if not group_metrics:
                continue
            group_pending_mask = group_mask.copy()
            for row_idx in df.index[group_mask]:
                if group_name in completed_groups_by_row.get(int(row_idx), set()):
                    group_pending_mask.at[row_idx] = False
            evaluate_subset(
                group_pending_mask,
                group_metrics,
                group_name,
                timeout=(context_timeout if group_name == "context" else None),
            )

        return df

    @staticmethod
    def _lookup_by_user_input(
        frame: DataFrame,
        values: dict[str, Any],
    ) -> pd.Series:
        return frame["user_input"].map(values)

    def _add_derived_metric_columns(
        self,
        metric_df: DataFrame,
        metrics: list,
    ) -> None:
        """Add secondary columns cached by the custom metric instances."""
        for metric in metrics:
            if isinstance(metric, ContextPrecision):
                metric_df["context_recall"] = self._lookup_by_user_input(
                    metric_df, metric.recall_scores_by_user_input
                )
                metric_df["context_precision_max_denominator"] = (
                    self._lookup_by_user_input(
                        metric_df, metric.max_denominators_by_user_input
                    )
                )
                metric_df["context_evaluation_status"] = self._lookup_by_user_input(
                    metric_df,
                    metric.evaluation_status_by_user_input,
                )
            elif isinstance(metric, EvidenceConsistency):
                metric_df["hallucination_rate"] = metric_df[
                    metric.name
                ].map(hallucination_rate_from_faithfulness)
            elif isinstance(metric, CitationCompleteness):
                metric_df["core_citation_completeness"] = (
                    self._lookup_by_user_input(
                        metric_df, metric.core_scores_by_user_input
                    )
                )
            elif isinstance(metric, QuestionCoverage):
                metric_df["question_coverage_reasons"] = (
                    self._lookup_by_user_input(
                        metric_df, metric.reasons_by_user_input
                    )
                )
            elif isinstance(metric, AnswerProfessionalism):
                dimensions = metric_df["user_input"].map(
                    metric.dimension_scores_by_user_input
                )
                for column in (
                    "domain_knowledge_professionalism",
                    "engineering_analysis_professionalism",
                    "engineering_practice_professionalism",
                    "technical_service_professionalism",
                ):
                    metric_df[column] = dimensions.map(
                        lambda value: (
                            value.get(column)
                            if isinstance(value, dict)
                            else None
                        )
                    )
    
    def update_csv_with_metrics(self, output_path: str, metric_df: DataFrame):
        """更新CSV输出文件中的metric数据，保留原有的其他列数据"""
        metric_df = metric_df.drop(columns=[column for column in metric_df.columns if is_answer_correctness_similarity(column)])
        try:
            # 首先检查csv文件是否存在,不存在则直接写入metric_df
            if not os.path.exists(output_path):
               write_dataframe_atomic(metric_df, output_path, encoding="utf-8")
               logger.info(f"Write to new CSV file: {output_path}")
               return

            # 读取原始CSV文件
            original_df = pd.read_csv(output_path, encoding='utf-8')
            original_df = original_df.drop(columns=[column for column in original_df.columns if is_answer_correctness_similarity(column)])
            logger.info(f"Original CSV shape: {original_df.shape}")
            
            # 获取metric列（排除基础数据列）
            base_columns = ['user_input', 'response', 'reference', 'reference_contexts', 'retrieved_contexts', 'synthesizer_name']
            metric_columns = [col for col in metric_df.columns if col not in base_columns]
            logger.info(f"Metric columns to update: {metric_columns}")
            
            # 创建输出DataFrame，从原始数据开始
            output_df = original_df.copy()
            
            # 创建user_input到索引的映射
            original_user_input_to_index = {row['user_input']: idx for idx, row in original_df.iterrows()}
            
            # 更新或添加metric列
            for col in metric_columns:
                # 如果原始CSV中没有这个列，先添加这个列并填充NaN
                if col not in output_df.columns:
                    output_df[col] = pd.NA

                # 通过user_input列对齐数据行，更新数据
                for _, metric_row in metric_df.iterrows():
                    user_input = metric_row['user_input']
                    if user_input in original_user_input_to_index:
                        original_idx = original_user_input_to_index[user_input]
                        new_value = metric_row[col]
                        if pd.isna(new_value) or new_value is None or (isinstance(new_value, str) and new_value.strip() == ''):
                            answer_status = metric_row.get("answer_status")
                            should_clear_non_applicable = (
                                answer_status in {REFUSED, EMPTY}
                                and col in self.NON_APPLICABLE_FOR_NON_ANSWER
                            ) or (
                                answer_status == EMPTY
                                and col == "answer_correctness"
                            )
                            if should_clear_non_applicable:
                                # A previous run may contain a stale score here.
                                # Explicitly clear metrics that are not applicable
                                # to a pure refusal or empty response.
                                output_df.loc[original_idx, col] = pd.NA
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
                        original_user_input_to_index[user_input] = len(output_df) - 1
            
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
            retrieved_contexts_top_k=self.config.get(
                "retrieved_contexts_top_k",
                self.DEFAULT_RETRIEVED_CONTEXTS_TOP_K,
            ),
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
        checkpoint = dataframe_checkpoint(
            input_path=input_path,
            output_path=output_path,
            stage="stage3_ragas_v1",
            frame=checkpoint_frame,
            config={
                "metrics": [metric.name for metric in effective_metrics],
                "evaluator_config": self.config,
                "skipped_metrics": skipped_metric_names,
            },
        )
        if not os.path.exists(output_path):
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

        # 从原始response CSV中带出synthesizer_name列，以便后续按分组统计
        try:
            source_df = pd.read_csv(
                input_path,
                encoding='utf-8',
                dtype={'trace_id': 'string'},
            )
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
            logger.warning(f"Failed to merge synthesizer_name from input CSV: {e}")
        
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
    df = pd.read_csv(csv_fp, encoding='utf-8')
    df = df.drop(columns=[column for column in df.columns if is_answer_correctness_similarity(column)])

    # Treat these as non-metric columns
    base_columns = [
        'user_input', 'response', 'reference', 'reference_contexts', 'retrieved_contexts',
        'synthesizer_name'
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
