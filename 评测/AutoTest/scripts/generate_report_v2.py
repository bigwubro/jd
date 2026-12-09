import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import math
import logging
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAG_METHODS = ["纯净", "干扰语言", "干扰型号", "干扰类型", "干扰叠加", "干扰标参", "干扰技术", "干扰实操_技术适配", "干扰文档", "干扰型号_工艺", "混合"]
ALL_METHODS = ["纯净", "干扰语言", "干扰型号", "干扰类型", "干扰叠加", "干扰标参", "干扰技术", "干扰实操_技术适配", "干扰文档", "干扰型号_工艺", "混合", "仅问题直答", "问题+上下文直答", "问题+上下文+提示词直答","问题+标准上下文+提示词直答_ds", "问题+检索上下文+提示词直答_ds","问题+标准上下文+提示词直答_qwen"]
METRIC_COUNT_RATIO_FIELDS = {
    "citation_marker_format_score": ("citation_marker_compliant_count", "citation_marker_count"),
    "search_evidence_recall": ("search_evidence_gold_hit_count", "search_evidence_gold_count"),
    "document_search_evidence_recall": ("document_search_evidence_gold_hit_count", "document_search_evidence_gold_count"),
    "video_search_evidence_recall": ("video_search_evidence_gold_hit_count", "video_search_evidence_gold_count"),
    "search_recall_at_k": ("search_recall_at_k_hit_count", "search_recall_at_k_denominator"),
    "document_search_recall_at_k": ("document_search_recall_at_k_hit_count", "document_search_recall_at_k_denominator"),
    "video_search_recall_at_k": ("video_search_recall_at_k_hit_count", "video_search_recall_at_k_denominator"),
    "document_final_citation_precision": ("document_final_citation_correct_count", "document_final_citation_count"),
    "document_final_citation_recall": ("document_final_citation_gold_hit_count", "document_final_citation_gold_count"),
    "video_final_citation_precision": ("video_final_citation_correct_count", "video_final_citation_count"),
    "video_final_citation_recall": ("video_final_citation_gold_hit_count", "video_final_citation_gold_count"),
    "final_citation_precision": ("final_citation_correct_count", "final_citation_count"),
    "final_citation_recall": ("final_citation_gold_hit_count", "final_citation_gold_count"),
}
METRIC_COUNT_COLUMNS = sorted({column for pair in METRIC_COUNT_RATIO_FIELDS.values() for column in pair})
BINARY_REPORT_METRICS = {
    "citation_marker_format_score",
    "citation_number_mapping_score",
    "intent_prediction_score",
    "clarification_handling_score",
    "qa_process_execution_score",
    "correct_refusal_score",
    "false_refusal_score",
    "internal_id_leak_score",
}

# Stage3 中所有可参与数值统计的评分列。说明字段和统计辅助字段不在这里。
METRIC_GROUPS: dict[str, list[str]] = {
    "答案生成": [
        "answer_correctness",
        "score_points_coverage",
        "format_score",
    ],
    "引用生成": [
        "citation_marker_format_score",
        "citation_number_mapping_score",
        "citation_position_score",
        "citation_score",
        "final_citation_location_score",
        "document_final_citation_location_score",
        "document_final_citation_precision",
        "document_final_citation_recall",
        "video_final_citation_location_score",
        "video_final_citation_precision",
        "video_final_citation_recall",
        "final_citation_precision",
        "final_citation_recall",
        "internal_id_leak_score",
    ],
    "问题理解": [
        "intent_prediction_score",
        "answer_plan_quality_score",
        "clarification_handling_score",
        "retrieval_query_constraint_preservation",
    ],
    "问答规划": [
        "answer_plan_quality_score",
        "qa_process_execution_score",
    ],
    "证据判断": [
        "correct_refusal_score",
        "false_refusal_score",
    ],
    "检索与相关排序": [
        "document_search_evidence_precision",
        "document_search_evidence_recall",
        "video_search_evidence_precision",
        "video_search_evidence_recall",
        "search_evidence_precision",
        "search_evidence_recall",
        "search_evidence_ranking_score",
        "document_inspect_input_evidence_recall",
        "video_inspect_input_evidence_recall",
        "inspect_input_evidence_recall",
        "document_search_recall_at_k",
        "video_search_recall_at_k",
        "search_recall_at_k",
    ],
}

METRIC_EVALUATION_ITEMS = {
    "answer_correctness": "回答正确性（结论一致性）",
    "score_points_coverage": "回答正确性（得分要点覆盖）",
    "format_score": "生成格式控制",
    "citation_marker_format_score": "引用标记格式",
    "citation_number_mapping_score": "引用标记格式",
    "citation_position_score": "引用标记位置",
    "final_citation_location_score": "引用位置准确性",
    "internal_id_leak_score": "内部 ID / 调试信息泄漏",
    "intent_prediction_score": "意图识别",
    "answer_plan_quality_score": "问答计划",
    "clarification_handling_score": "意图识别",
    "retrieval_query_constraint_preservation": "对象与约束识别",
    "qa_process_execution_score": "问答执行（问答流程）",
    "correct_refusal_score": "证据不足时拒答",
    "false_refusal_score": "证据不足时拒答",
    "search_evidence_recall": "检索召回",
    "search_evidence_ranking_score": "相关证据排序 MRR@10",
    "document_search_recall_at_k": "文档 Recall@10",
    "video_search_recall_at_k": "视频 Recall@10",
    "search_recall_at_k": "Top 10 相关证据覆盖率",
}

METRIC_DISPLAY_NAMES = {
    "answer_correctness": "回答正确性（结论一致性）",
    "score_points_coverage": "回答正确性（得分要点覆盖）",
    "format_score": "生成格式控制",
    "citation_marker_format_score": "格式",
    "citation_number_mapping_score": "编号映射",
    "citation_position_score": "挂接位置",
    "final_citation_location_score": "引用位置准确性",
    "internal_id_leak_score": "内部 ID / 调试信息泄漏",
    "intent_prediction_score": "任务类型",
    "answer_plan_quality_score": "问答计划",
    "clarification_handling_score": "澄清",
    "retrieval_query_constraint_preservation": "对象与约束识别",
    "qa_process_execution_score": "问答执行（问答流程）",
    "correct_refusal_score": "不可答正确拒答率",
    "false_refusal_score": "可答误拒率",
    "search_evidence_recall": "检索召回率",
    "search_evidence_ranking_score": "相关证据排序 MRR@10",
    "document_search_recall_at_k": "文档 Recall@10",
    "video_search_recall_at_k": "视频 Recall@10",
    "search_recall_at_k": "Top 10 相关证据覆盖率",
}

METRIC_REPORT_FIELDS = {
    "final_citation_location_score": "final_citation_location_score",
}

METRIC_REPORT_NOTES = {
    "answer_correctness": "最终回答的结论与标答结论是否一致；按结论一致性评分。",
    "score_points_coverage": "覆盖且正确的必答点数 ÷ 必答点总数；作为回答正确性的第二种判断依据展示。",
    "format_score": "当前实现按 general_format_score 与适用的 comparison_table_format_score 取平均；不适用的对比表格项不计入平均。",
    "citation_marker_format_score": "标记格式正确记 1，否则记 0；题目要求引用但回答无标记记 0，无引用要求且无标记记 N/A。另统计格式正确且能唯一对应公开引用条目的标记出现次数 ÷ 实际标记出现次数。",
    "citation_number_mapping_score": "正文标记编号能唯一对应公开引用列表条目记 1，否则记 0；题目要求引用但回答无标记记 0，无引用要求且无标记记 N/A。",
    "final_citation_location_score": "复用 final_citation_location_score；当前文档定位字段按 gold 文档证据内容匹配，视频按时间位置规则计算。",
    "internal_id_leak_score": "检查到内部 ID 泄漏记 0，检查且未泄漏记 1；无可检查回答时 N/A。",
    "intent_prediction_score": "模型第一次 answer_plan(start).question_type 与人工标注 intent_type 完全一致记 1，否则记 0。",
    "answer_plan_quality_score": "人工标注 required_subgoals 存在时按覆盖子目标数 ÷ 标注子目标总数；使用自动清单时按覆盖率、依赖顺序和步骤相关性三项平均。",
    "clarification_handling_score": "需要澄清时在确定作答前提出必要澄清；当前实现按澄清关键词规则判断。",
    "retrieval_query_constraint_preservation": "检索 query 保留的问题约束槽位数 ÷ 从问题提取的适用约束槽位总数；当前为规则判断。",
    "qa_process_execution_score": "适用的相关检索、Inspect 与非空回答阶段全部成功记 1，否则记 0；当前实现不检查阶段顺序。",
    "correct_refusal_score": "正确拒答数 ÷ 可评分不可答题数。",
    "false_refusal_score": "错误拒答数 ÷ 可评分可答题数。",
    "search_evidence_recall": "命中的 gold 证据数 ÷ 该 query 的 gold 证据总数。",
    "search_evidence_ranking_score": "按成功检索调用同位次交错取前 10 项；每题取首条命中任一标注证据的名次倒数，未命中记 0，再对有效题目取平均。",
    "document_search_recall_at_k": "Top 10 命中的唯一文档 gold 数 ÷ 该题唯一文档 gold 总数；不含文档 gold 的题记 N/A。",
    "video_search_recall_at_k": "Top 10 命中的唯一视频 gold 数 ÷ 该题唯一视频 gold 总数；不含视频 gold 的题记 N/A。",
    "search_recall_at_k": "跨轮同位次交错抽取最多 10 个检索 chunk；Top 10 覆盖到的唯一 gold 数 ÷ 该题唯一 gold 总数。重复 chunk 仍占 Top-10 名额，但同一 gold 只计一次。",
}

# 面向报告读者的中文名及其与《评测标准设计与实现规范》的对应关系。
# 第三个字段明确区分规范主项、近似代理和额外诊断，避免把代码字段误读成
# 一组同层级、可互相替代的正式指标。
METRIC_INFO: dict[str, tuple[str, str, str]] = {
    "answer_correctness": (
        "回答正确性（结论）", "规范 §3.1 回答正确性；能力项 #1",
        "规范主指标；使用 conclusion 口径，与历史回答正确性评分保持一致。",
    ),
    "score_points_coverage": (
        "回答完整性（评分点覆盖率）", "规范 §3.1 回答完整性；能力项 #2",
        "规范主指标，部分实现：评分点按每轮动态抽取，尚未按题固定缓存 required_points。",
    ),
    "answer_generation_score": (
        "回答生成总分", "规范 §3.1 回答生成总分",
        "按回答正确性 × 评分点覆盖率计算；覆盖率受动态抽点限制。",
    ),
    "evidence_consistency": (
        "回答证据一致性", "规范 §3.3 引用内容支持度（相关，但不等同）",
        "RAGAS Faithfulness 补充诊断；不替代逐条核验引用来源是否支持陈述。",
    ),
    "hallucination_rate": (
        "幻觉率（1−证据一致性）", "规范 §3.3 引用内容支持度（相关，但不等同）",
        "由 1−证据一致性派生；高分表示风险更高，方向与多数得分相反。",
    ),
    "all_citation_completeness": (
        "全部声明引用完整率", "规范 §3.3 引用挂接位置（相关代理）",
        "补充代理：统计声明是否有邻近引用；不核实引用内容支持或 gold 来源定位。",
    ),
    "core_citation_completeness": (
        "核心声明引用完整率", "规范 §3.3 引用挂接位置（相关代理）",
        "补充代理：只统计高重要度声明的邻近引用；不等同于规范的逐条引用挂接评分。",
    ),
    "question_coverage": (
        "问题子问题覆盖率", "规范 §3.1 回答完整性（近似代理）",
        "评测模型动态拆分子问题；不等同于固定 required_points 的完整性 coverage。",
    ),
    "requirement_alignment": (
        "回答相关性", "问题理解/相关性（补充诊断，规范未单列同名指标）",
        "RAGAS Answer Relevancy；不衡量型号、数值、否定等约束是否保留。",
    ),
    "answer_professionalism": (
        "回答专业度总分", "扩展诊断（规范 V1 未单列）",
        "按适用专业度子项汇总；属于扩展质量观察，不并入回答正确性。",
    ),
    "domain_knowledge_professionalism": (
        "领域知识专业度", "扩展诊断（规范 V1 未单列）",
        "回答专业度子项；不替代结论正确性评分。",
    ),
    "engineering_analysis_professionalism": (
        "工程分析专业度", "扩展诊断（规范 V1 未单列）",
        "回答专业度子项；按适用题目评分。",
    ),
    "engineering_practice_professionalism": (
        "工程实践专业度", "扩展诊断（规范 V1 未单列）",
        "回答专业度子项；按适用题目评分。",
    ),
    "technical_service_professionalism": (
        "技术服务专业度", "扩展诊断（规范 V1 未单列）",
        "回答专业度子项；按适用题目评分。",
    ),
    "text_citation_score": (
        "文本引用内容支持度", "规范 §3.3 引用内容支持度",
        "逐条评估文本来源是否支持对应陈述；本次有效题数见评分覆盖。",
    ),
    "image_citation_score": (
        "图片引用内容支持度", "规范 §3.3 引用内容支持度",
        "逐条评估图片来源是否支持对应陈述；本次有效题数见评分覆盖。",
    ),
    "video_citation_score": (
        "视频引用内容支持度", "规范 §3.3 引用内容支持度",
        "逐条评估视频来源是否支持对应陈述；本次有效题数见评分覆盖。",
    ),
    "citation_score": (
        "引用内容支持度（综合）", "规范 §3.3 引用内容支持度",
        "按有分数的模态汇总引用支持度；无有效评分时不可解释为 0 分。",
    ),
    "document_search_evidence_precision": (
        "文档检索证据精确率", "规范 §3.7 检索精确率；能力项 #22",
        "数据库 chunk 内容语义支持 gold 的候选数/文档候选数。",
    ),
    "document_search_evidence_recall": (
        "文档检索证据召回率", "规范 §3.7 检索召回；能力项 #22",
        "数据库 chunk 内容语义支持的不同文档 gold 数/文档 gold 总数。",
    ),
    "video_search_evidence_precision": (
        "视频检索证据精确率", "规范 §3.7 检索精确率；能力项 #22",
        "使用最终引用的四档视频时间段规则；得分达到 0.7 的位置数/Trace 中所有 knowledge_search 调用返回的可定位视频位置数。",
    ),
    "video_search_evidence_recall": (
        "视频检索证据召回率", "规范 §3.7 检索召回；能力项 #22",
        "使用最终引用的四档视频时间段规则；至少被一个得分达到 0.7 的检索位置命中的 gold 时间段数/gold 时间段数。",
    ),
    "search_evidence_precision": (
        "检索证据精确率（跨模态）", "规范 §3.7 检索精确率；能力项 #22",
        "覆盖全部检索调用；文档按 chunk 内容语义判断，视频按时间规则及 0.7 阈值判断。",
    ),
    "search_evidence_recall": (
        "检索证据召回率（跨模态）", "规范 §3.7 检索召回；能力项 #22",
        "全链路命中的不同 gold 证据数/有效 gold 证据数；文档按 chunk 内容语义判断，视频按时间规则判断。",
    ),
    "document_inspect_input_evidence_recall": (
        "文档查看输入证据覆盖率", "证据查看过程诊断（规范未单列独立指标）",
        "根据送入 Inspect 的候选 chunk 内容与 gold 文本的语义支持关系计算。",
    ),
    "video_inspect_input_evidence_recall": (
        "视频查看输入证据覆盖率", "证据查看过程诊断（规范未单列独立指标）",
        "衡量视频 Inspect 输入是否覆盖 gold 时间段；属于过程诊断。",
    ),
    "inspect_input_evidence_recall": (
        "查看输入证据覆盖率（跨模态汇总）", "证据查看过程诊断（规范未单列独立指标）",
        "汇总文档与视频 Inspect 输入覆盖；不等同于最终回答中的引用定位。",
    ),
    "document_final_citation_location_score": (
        "文档最终引用来源定位准确度", "规范 §3.3 引用来源定位",
        "判断引用的 chunk 内容是否语义支持任一 gold 文档证据，按引用取均值。",
    ),
    "document_final_citation_precision": (
        "文档最终引用精确率", "reference_evidence 文档引用指标",
        "语义命中 gold 的文档引用数/文档引用数。",
    ),
    "document_final_citation_recall": (
        "文档最终引用召回率", "reference_evidence 文档引用指标",
        "被引用 chunk 内容支持的不同 gold 文档证据数/gold 文档证据总数。",
    ),
    "document_final_citation_correct_count": (
        "文档正确引用数", "reference_evidence 文档引用指标",
        "chunk 内容支持 gold 的文档引用数。",
    ),
    "document_final_citation_count": (
        "文档引用数", "reference_evidence 文档引用指标",
        "最终回答中可定位的文档引用框数。",
    ),
    "document_final_citation_gold_count": (
        "文档标注证据数", "reference_evidence 文档引用指标",
        "有效 gold 文档框数。",
    ),
    "video_final_citation_location_score": (
        "视频最终引用来源定位准确度", "规范 §3.3 引用来源定位",
        "对每个预测片段按包含关系和起点误差计 1/0.7/0.4/0 分，再对预测片段取均值；不代表引用内容本身正确。",
    ),
    "video_final_citation_precision": (
        "视频最终引用精确率", "reference_evidence 视频引用指标",
        "评分达到 0.7 或以上的预测片段数/预测视频引用片段数。",
    ),
    "video_final_citation_recall": (
        "视频最终引用召回率", "reference_evidence 视频引用指标",
        "至少被一个评分达到 0.7 的预测片段命中的 gold 时间段数/gold 时间段数。",
    ),
    "video_final_citation_correct_count": (
        "视频正确引用数", "reference_evidence 视频引用指标",
        "按引用精确率口径，评分达到 0.7 或以上的预测片段数。",
    ),
    "video_final_citation_count": (
        "视频引用数", "reference_evidence 视频引用指标",
        "最终回答中可定位的视频引用片段数。",
    ),
    "video_final_citation_gold_count": (
        "视频标注时间段数", "reference_evidence 视频引用指标",
        "有效 gold 视频时间段数。",
    ),
    "final_citation_location_score": (
        "最终引用来源定位准确度（跨模态汇总）", "规范 §3.3 引用来源定位",
        "对有有效 gold 的文档和视频分数取宏平均；与引用内容支持度分别报告。",
    ),
    "final_citation_precision": (
        "最终引用精确率（跨模态）", "reference_evidence 引用指标",
        "跨模态正确引用总数/引用总数；视频正确阈值为 0.7，文档按 chunk 内容语义判断。",
    ),
    "final_citation_recall": (
        "最终引用召回率（跨模态）", "reference_evidence 引用指标",
        "跨模态命中的 gold 证据总数/有效 gold 证据总数。",
    ),
    "final_citation_correct_count": (
        "正确引用数（跨模态）", "reference_evidence 引用指标",
        "文档语义命中数与视频评分达到 0.7 的引用数之和。",
    ),
    "final_citation_count": (
        "引用数（跨模态）", "reference_evidence 引用指标",
        "最终回答中可定位的文档和视频引用数之和。",
    ),
    "final_citation_gold_count": (
        "标注证据数（跨模态）", "reference_evidence 引用指标",
        "有效 gold 文档框和视频时间段数量之和。",
    ),
    "search_recall_at_k": (
        "Top 10 相关证据覆盖率（Recall@10）", "检索质量",
        "按成功 knowledge_search 的同位次跨轮交错顺序取最多 10 个 chunk；Top 10 覆盖到的唯一 gold 数/该题唯一 gold 总数。重复 chunk 仍占名额，但同一 gold 只计一次。",
    ),
    "search_evidence_ranking_score": (
        "相关证据排序 MRR@10", "检索质量",
        "在与 Recall@10 相同的跨轮交错 Top 10 候选池中，取每题首条命中任一标注证据的名次倒数；未命中记 0，再对有效题目取平均。",
    ),
    "document_search_recall_at_k": (
        "文档 Recall@10", "检索质量",
        "Top 10 候选覆盖到的唯一文档 gold 数/该题唯一文档 gold 总数；没有文档 gold 的题不适用。",
    ),
    "video_search_recall_at_k": (
        "视频 Recall@10", "检索质量",
        "Top 10 候选覆盖到的唯一视频 gold 数/该题唯一视频 gold 总数；没有视频 gold 的题不适用。",
    ),
    "general_format_score": (
        "通用格式得分", "规范 §3.2 通用格式",
        "规则代理检查可读结构及明确交付要求；不能完全替代人工可读性判断。",
    ),
    "comparison_table_format_score": (
        "对比表格格式得分", "规范 §3.2 对比表格格式",
        "仅对适用的对比题评分；其他题目为 N/A。",
    ),
    "format_score": (
        "格式控制总分", "规范 §3.2 格式控制",
        "对适用格式子项取平均；适用性及子项覆盖应结合明细查看。",
    ),
    "citation_marker_format_score": (
        "引用标记格式得分", "规范 §3.3 引用标记格式",
        "检查公开引用标记格式及可见内部标记；受导出字段完整性影响。",
    ),
    "citation_number_mapping_score": (
        "引用编号映射得分", "规范 §3.3 引用标记格式/公开引用映射",
        "检查回答标记与公开引用条目的映射；与来源支持度不同。",
    ),
    "citation_position_score": (
        "引用挂接位置得分", "规范 §3.3 引用挂接位置",
        "规则代理检查引用与前文陈述的相邻关系；未完全实现逐条语义挂接裁判。",
    ),
    "paragraph_marker_cluster_score": (
        "段落引用堆叠规范得分", "规范 §3.3 引用挂接位置（诊断代理）",
        "由段尾堆叠比例取反得到；是位置质量代理，不等同于规范逐条挂接分。",
    ),
    "internal_id_leak_score": (
        "内部 ID/调试信息泄漏检查", "规范 §3.3 内部 ID / 调试信息泄漏",
        "对最终可见回答做规则扫描；平台隐藏字段是否可见取决于导出数据。",
    ),
    "answerability_handling_score": (
        "可答性处理得分", "规范 §3.6 可答性与拒答；能力项 #18",
        "按题目标注与回答状态做粗粒度匹配；不审查证据理由是否充分。",
    ),
    "correct_refusal_score": (
        "不可答题正确拒答率", "规范 §3.6 不可答题正确拒答率",
        "当前按回答状态识别拒答；尚未逐条核实拒答理由及是否编造。",
    ),
    "false_refusal_score": (
        "可答题误拒率（越低越好）", "规范 §3.6 可答题误拒率",
        "当前按回答状态识别拒答；高分代表误拒更多，方向为越低越好。",
    ),
    "unsupported_answer_score": (
        "不可答题无依据作答率（越低越好）", "规范 §3.6 不可答题无依据作答率",
        "当前把不可答题上的 answered/partial 状态作为代理；高分代表风险更高。",
    ),
    "partial_answer_handling_score": (
        "部分可答题处理率", "规范 §3.6 部分可答处理",
        "本次 Stage1 的 answerable 标签只有可答/不可答，没有部分可答样本；因此本指标无适用题，不是原始列丢失。",
    ),
    "clarification_handling_score": (
        "澄清处理得分", "规范 §2.2 与 §3.5 澄清处理",
        "关键词规则代理；不等同于人工判断澄清是否充分、必要。",
    ),
    "intent_prediction_score": (
        "预测意图准确率", "规范 §3.5 意图识别",
        "从 Stage1 context 的第一次 answer_plan(start).question_type 读取模型预测，与题集 intent_type 按 factual、explanation、comparison、procedure、diagnosis、evaluation、collection、recommendation、synthesis、planning 十类 ID 精确匹配。gold 只接受这十个 ID；有效 gold 下，缺失预测不计分、非空非法预测记错。secondary_types 仅保留在 Trace 明细供复核，不参与此指标。",
    ),
    "answer_plan_present": (
        "回答计划生成率", "规范 §3.5 意图/计划（仅存在性代理）",
        "只检查是否产生计划；不表示计划主题正确或条件覆盖完整。",
    ),
    "answer_plan_tool_coverage": (
        "计划工具步骤覆盖率", "规范 §3.5 初始计划条件覆盖（工具代理）",
        "检查计划提到的工具是否执行；不等同于基于 gold 子目标的语义计划覆盖。",
    ),
    "answer_plan_quality_score": (
        "问答计划质量分", "规范 §3.5 问答计划质量",
        "将最后一次 answer_plan 步骤映射到题集 CSV 人工标注的 required_subgoals，按覆盖点数/标注点数评分；计划缺失记 0，Trace 或裁判数据缺失时不计分。没有人工标注列的旧题集沿用自动清单评分。",
    ),
    "qa_process_execution_score": (
        "问答流程执行分", "规范 §3.5 问答流程执行",
        "二值指标：必需的相关检索和指定模态查看成功、运行正常且回答非空为 1，否则为 0；不检查调用顺序，也不要求调用计划工具。Trace/检索相关性裁判数据缺失时不计分。此指标不判断回答事实正确性或 Inspect 内容相关性。",
    ),
    "retrieval_query_constraint_preservation": (
        "检索查询约束保留率", "能力项 #11 对象与约束识别 / #13 查询改写",
        "规则代理检查可识别的型号、数字、单位、比较、否定和时间限定；不覆盖完整语义等价。",
    ),
    "temporal_logic": (
        "视频时序理解得分", "视频时序理解范围；能力项 #20",
        "仅时序/顺序类视频题评分；复用文本 rubric，不直接核验视频画面。",
    ),
    "tool_call_score": (
        "工具调用质量总分", "能力项 #15 问答执行流程（扩展过程指标）",
        "工具调用评测汇总；不替代最终答案正确性或位置级检索召回。",
    ),
    "knowledge_discover_score": (
        "知识库发现工具调用得分", "能力项 #15 问答执行流程（扩展过程指标）",
        "检查知识发现工具调用质量；属于过程指标。",
    ),
    "knowledge_search_score": (
        "知识检索工具调用得分", "能力项 #22 检索召回（工具调用代理）",
        "基于候选 chunk 的工具评分；不能替代按 gold 位置计算的检索召回/排序。",
    ),
    "video_inspect_score": (
        "视频查看工具调用得分", "能力项 #15 问答执行流程（扩展过程指标）",
        "检查视频 Inspect 调用；不评价视频 Caption/ASR/OCR 质量。",
    ),
    "image_inspect_score": (
        "图片查看工具调用得分", "能力项 #15 问答执行流程（扩展过程指标）",
        "检查图片 Inspect 调用；不等同于图像解析质量。",
    ),
    "text_inspect_score": (
        "文本查看工具调用得分", "能力项 #15 问答执行流程（扩展过程指标）",
        "检查文本 Inspect 调用；属于过程指标。",
    ),
    "list_video_segment_score": (
        "视频片段枚举工具调用得分", "能力项 #15 问答执行流程（扩展过程指标）",
        "检查视频片段枚举调用；属于过程指标。",
    ),
    "evidence_asr_score": (
        "ASR 证据提取得分", "规范明确排除项：Caption/ASR 质量",
        "规范范围外，不作为本规范评测项或验收通过依据。",
    ),
    "evidence_ocr_score": (
        "OCR 证据提取得分", "规范明确排除项：Caption/OCR 质量",
        "规范范围外，不作为本规范评测项或验收通过依据。",
    ),
}

METRIC_REPORT_GROUP_OVERRIDES = {
    ("问题理解", "answer_plan_quality_score"): ("意图识别", "计划条件"),
}


def _metric_report_metadata(metric: str, group_name: str | None = None) -> tuple[str, str, str, str]:
    group = group_name or next(
        (name for name, metrics in METRIC_GROUPS.items() if metric in metrics),
        "",
    )
    metric_name, _, implementation_note = METRIC_INFO.get(
        metric, (metric, "", "")
    )
    evaluation_item = METRIC_EVALUATION_ITEMS.get(metric, metric_name)
    display_name = METRIC_DISPLAY_NAMES.get(metric, metric_name)
    if (group, metric) in METRIC_REPORT_GROUP_OVERRIDES:
        evaluation_item, display_name = METRIC_REPORT_GROUP_OVERRIDES[(group, metric)]
    implementation_note = METRIC_REPORT_NOTES.get(metric, implementation_note)
    return evaluation_item, display_name, METRIC_REPORT_FIELDS.get(metric, metric), implementation_note

PERFORMANCE_INFO: dict[str, str] = {
    "request_elapsed_s": "端到端响应延迟（秒）",
    "ttft": "首字时间（秒）",
    "total_cost": "请求成本",
    "token_in": "输入 token 消耗",
    "token_out": "输出 token 消耗",
    "tool_call_count": "工具调用次数",
    "knowledge_search_call_count": "knowledge_search 调用次数",
    "knowledge_discover_call_count": "knowledge_discover 调用次数",
    "thinking_step": "推理步骤数",
}

SCORING_METRIC_COLUMNS = [
    *dict.fromkeys(
        metric
        for group_metrics in METRIC_GROUPS.values()
        for metric in group_metrics
    )
]
PERFORMANCE_COLUMNS = (
    "request_elapsed_s",
    "ttft",
    "total_cost",
    "token_in",
    "token_out",
    "tool_call_count",
    "knowledge_search_call_count",
    "knowledge_discover_call_count",
    "thinking_step",
)
METRIC_GROUP_FILENAMES = {
    "答案生成": "answer_generation",
    "引用生成": "citation_generation",
    "问题理解": "question_understanding",
    "问答规划": "qa_planning",
    "证据判断": "evidence_judgment",
    "检索与相关排序": "retrieval_and_ranking",
}


@dataclass(frozen=True)
class ParsedName:
    method: str
    round_id: int


def _configure_matplotlib_chinese_font() -> None:
    # Try common Chinese fonts on Windows first; fallback to defaults.
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Microsoft JhengHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def parse_filename(name: str) -> ParsedName | None:
    # Expected patterns like:
    #   纯净1.csv
    #   问题+上下文直答1.csv
    m = re.match(r"^(?P<method>.+?)(?P<round>\d+)\.csv$", name)
    if not m:
        return None
    method = m.group("method").strip()
    round_id = int(m.group("round"))
    return ParsedName(method=method, round_id=round_id)


def load_filename_map(filename_map_path: Path | None) -> dict[str, ParsedName]:
    """Load filename mapping for score CSV discovery.

    Supported value formats:
    1) "混合1" or "混合1.csv"
    2) {"method": "混合", "round": 1}
    """
    if filename_map_path is None:
        return {}
    if not filename_map_path.exists():
        raise FileNotFoundError(f"filename_map 不存在: {filename_map_path}")

    text = filename_map_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    raw: object
    suffix = filename_map_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)

    if not isinstance(raw, dict):
        raise ValueError("filename_map 必须是对象映射: {源文件名: 目标方法轮次}")

    out: dict[str, ParsedName] = {}
    for k, v in raw.items():
        src_name = str(k).strip()
        if not src_name:
            continue

        parsed: ParsedName | None = None
        if isinstance(v, dict):
            method = str(v.get("method", "")).strip()
            round_obj = v.get("round")
            if method and round_obj is not None:
                try:
                    round_id = int(round_obj)
                    parsed = ParsedName(method=method, round_id=round_id)
                except Exception:
                    parsed = None
        else:
            value_str = str(v).strip()
            if value_str and not value_str.endswith(".csv"):
                value_str = f"{value_str}.csv"
            parsed = parse_filename(value_str)

        if parsed is None:
            raise ValueError(f"filename_map 映射值无法解析: {src_name} -> {v}")
        out[src_name] = parsed
    return out


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_path, encoding="utf-8-sig")
    required = {"user_input", "问题类型", "上下文类型"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata 缺少列: {sorted(missing)}")
    return df[["user_input", "问题类型", "上下文类型"]].copy()


def discover_score_csvs(
    input_dir: Path,
    *,
    metadata_filename: str = "问答对_metadata.csv",
    filename_map: dict[str, ParsedName] | None = None,
) -> list[tuple[ParsedName, Path]]:
    results: list[tuple[ParsedName, Path]] = []
    name_map = filename_map or {}
    for p in input_dir.glob("*.csv"):
        if p.name == metadata_filename:
            continue
        parsed = name_map.get(p.name)
        if parsed is None:
            parsed = parse_filename(p.name)
        if parsed is None:
            continue
        results.append((parsed, p))

    # Stable ordering: method then round
    results.sort(key=lambda x: (x[0].method, x[0].round_id))
    return results


def _escape_md_table_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", "<br>")
    text = text.replace("|", "\\|")
    return text


def _today_yyyymmdd() -> str:
    return date.today().strftime("%Y%m%d")


def _bin_edges_and_labels(max_value: float, step: float = 0.1, min_upper: float | None = None) -> tuple[list[float], list[str]]:
    """Create [0, step, 2*step, ..., upper] bins and labels "a~b".

    The last edge is slightly extended to include exact upper-bound values.
    """
    if max_value < 0:
        max_value = 0.0
    upper = math.ceil(max_value / step) * step if step > 0 else max_value
    if min_upper is not None:
        upper = max(upper, min_upper)
    # Ensure at least one bin
    upper = max(upper, step)
    n_bins = int(round(upper / step))
    edges = [round(i * step, 10) for i in range(n_bins)] + [upper + 1e-9]
    labels = [f"{i * step:.1f}~{(i + 1) * step:.1f}" for i in range(n_bins)]
    return edges, labels


def load_reference_map(score_csvs: list[tuple[ParsedName, Path]]) -> dict[str, str]:
    """Build user_input -> reference map from available score CSVs.

    Some CSVs may not contain 'reference'. We pick the first non-empty reference per user_input.
    """
    ref_map: dict[str, str] = {}
    for _, csv_path in score_csvs:
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception:
            continue

        if "user_input" not in df.columns or "reference" not in df.columns:
            continue

        for _, row in df[["user_input", "reference"]].iterrows():
            q = row.get("user_input")
            ref = row.get("reference")
            if not isinstance(q, str) or not q.strip():
                continue
            if q in ref_map and ref_map[q]:
                continue
            if isinstance(ref, str) and ref.strip():
                ref_map[q] = ref.strip()
            elif pd.notna(ref):
                ref_map[q] = str(ref)
    return ref_map


def _answer_correctness_source_column(df: pd.DataFrame) -> str | None:
    """Find the populated correctness score, including a mode-specific column."""
    base_column = "answer_correctness"
    if base_column in df.columns:
        base_scores = pd.to_numeric(df[base_column], errors="coerce")
        if base_scores.notna().any():
            return base_column

    mode_columns = [
        str(column)
        for column in df.columns
        if re.fullmatch(r"answer_correctness\(mode=.+\)", str(column))
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]
    if not mode_columns:
        return base_column if base_column in df.columns else None

    conclusion_column = "answer_correctness(mode=conclusion)"
    if conclusion_column in mode_columns:
        return conclusion_column

    score_points_column = "answer_correctness(mode=score_points)"
    if score_points_column in mode_columns:
        return score_points_column
    return mode_columns[0]


def load_scores(csv_path: Path, parsed: ParsedName) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required = {"user_input"}
    missing = required - set(df.columns)
    metric_sources = {
        metric: metric
        for metric in SCORING_METRIC_COLUMNS
        if metric in df.columns
    }
    metric_suffixes = ("_score", "_recall", "_precision", "_coverage", "_rate")
    dynamic_metrics = [
        str(column)
        for column in df.columns
        if str(column).endswith(metric_suffixes)
        and column not in metric_sources
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]
    metric_sources.update({metric: metric for metric in dynamic_metrics})
    score_points_source = "answer_correctness(mode=score_points)"
    if (
        score_points_source in df.columns
        and pd.to_numeric(df[score_points_source], errors="coerce").notna().any()
    ):
        metric_sources["score_points_coverage"] = score_points_source
    answer_correctness_source = _answer_correctness_source_column(df)
    if answer_correctness_source is not None:
        metric_sources["answer_correctness"] = answer_correctness_source
    available_metrics = list(metric_sources)
    if not available_metrics:
        missing.add("任一已支持的评分指标")
    if missing:
        raise ValueError(f"{csv_path} 缺少列: {sorted(missing)}")

    numeric_metrics = {
        metric: pd.to_numeric(df[metric_sources[metric]], errors="coerce")
        for metric in available_metrics
    }
    populated_metrics = [
        metric
        for metric in available_metrics
        if numeric_metrics[metric].notna().any()
    ]
    score_col = "answer_correctness" if "answer_correctness" in populated_metrics else None
    out = df[["user_input"]].copy()
    if "question_id" in df.columns:
        out["question_id"] = df["question_id"]
    for metric_col in available_metrics:
        out[metric_col] = numeric_metrics[metric_col]
    for column in METRIC_COUNT_COLUMNS:
        if column in df.columns:
            out[column] = pd.to_numeric(df[column], errors="coerce")
    for column in PERFORMANCE_COLUMNS:
        if column in df.columns:
            out[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("knowledge_search_durations_s", "knowledge_discover_durations_s"):
        if column in df.columns:
            out[column] = df[column]
    if "request_status" in df.columns:
        out["request_status"] = df["request_status"].astype("string")

    # Never promote an unrelated metric to the primary correctness score.
    out["score_metric_name"] = metric_sources.get(score_col, score_col) if score_col else None
    if "response" in df.columns:
        out["response"] = df["response"]
    if "reference" in df.columns:
        out["reference"] = df["reference"]
    out["method"] = parsed.method
    out["round"] = parsed.round_id
    return out


def _available_metric_columns(scores: pd.DataFrame) -> list[str]:
    metric_suffixes = ("_score", "_recall", "_precision", "_coverage", "_rate")
    return [
        str(metric)
        for metric in scores.columns
        if metric not in METRIC_COUNT_COLUMNS
        and (
            metric in SCORING_METRIC_COLUMNS
            or str(metric).endswith(metric_suffixes)
        )
    ]


def build_metric_summary(
    *,
    per_question_metrics: pd.DataFrame,
    metric_columns: list[str],
    method_order: list[str],
    raw_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """按方法统计各指标；每题先跨轮次求均值，再计算方法级统计。"""
    rows: list[dict[str, object]] = []
    for method in method_order:
        method_df = per_question_metrics[
            per_question_metrics["method"] == method
        ]
        total_questions = int(method_df["user_input"].nunique())
        for metric in metric_columns:
            group_name = next(
                (name for name, group_metrics in METRIC_GROUPS.items() if metric in group_metrics),
                "",
            )
            evaluation_item, metric_name, metric_field, implementation_note = (
                _metric_report_metadata(metric, group_name)
            )
            values = pd.to_numeric(method_df[metric], errors="coerce").dropna()
            valid_questions = int(values.count())
            row: dict[str, object] = {
                    "测试方法": method,
                    "细分能力项": group_name,
                    "评测项": evaluation_item,
                    "指标": metric,
                    "指标中文名": metric_name,
                    "指标字段": metric_field,
                    "实现/计算口径": implementation_note,
                    "有效题数": valid_questions,
                    "总题数": total_questions,
                    "覆盖率": (
                        valid_questions / total_questions
                        if total_questions
                        else float("nan")
                    ),
                    "均值": values.mean() if valid_questions else float("nan"),
                    "得分分子": values.sum() if valid_questions else float("nan"),
                    "得分分母": valid_questions if valid_questions else float("nan"),
                    "标准差": (
                        values.std(ddof=0) if valid_questions else float("nan")
                    ),
                    "最小值": values.min() if valid_questions else float("nan"),
                    "最大值": values.max() if valid_questions else float("nan"),
                }
            count_fields = METRIC_COUNT_RATIO_FIELDS.get(metric)
            raw_method_df = (
                raw_scores[raw_scores["method"] == method]
                if raw_scores is not None and "method" in raw_scores
                else pd.DataFrame()
            )
            if count_fields and all(column in raw_method_df.columns for column in count_fields):
                numerator_column, denominator_column = count_fields
                numerators = pd.to_numeric(raw_method_df[numerator_column], errors="coerce")
                denominators = pd.to_numeric(raw_method_df[denominator_column], errors="coerce")
                valid_counts = numerators.notna() & denominators.notna()
                if valid_counts.any():
                    numerator_total = numerators[valid_counts].sum()
                    denominator_total = denominators[valid_counts].sum()
                    row["分子合计"] = int(numerator_total)
                    row["分母合计"] = int(denominator_total)
                    row["微平均"] = numerator_total / denominator_total if denominator_total else float("nan")
                else:
                    row["分子合计"] = float("nan")
                    row["分母合计"] = float("nan")
                    row["微平均"] = float("nan")
            if metric in BINARY_REPORT_METRICS and metric in raw_method_df.columns:
                raw_values = pd.to_numeric(raw_method_df[metric], errors="coerce").dropna()
                row["通过数合计"] = float(raw_values.sum()) if not raw_values.empty else float("nan")
                row["适用数合计"] = int(raw_values.count()) if not raw_values.empty else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def build_performance_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Report measured execution and resource values without turning missing data into zero."""
    rows: list[dict[str, object]] = []

    def performance_name(column: str) -> str:
        if column.startswith("request_status:"):
            status = column.split(":", 1)[1]
            status_zh = {
                "success": "成功",
                "succeeded": "成功",
                "ok": "成功",
                "completed": "已完成",
                "200": "成功（200）",
                "failed": "失败",
                "error": "错误",
            }.get(status.casefold(), status)
            return f"请求状态：{status_zh}"
        return PERFORMANCE_INFO.get(column, column)

    for method, method_df in scores.groupby("method", dropna=False):
        for column in PERFORMANCE_COLUMNS:
            if column not in method_df.columns:
                continue
            values = pd.to_numeric(method_df[column], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append({
                "测试方法": method,
                "指标": column,
                "指标中文名": performance_name(column),
                "有效运行数": int(values.count()),
                "均值": values.mean(),
                "中位数": values.median(),
                "P95": values.quantile(0.95),
                "最小值": values.min(),
                "最大值": values.max(),
            })
        for tool in ("knowledge_search", "knowledge_discover"):
            column = f"{tool}_durations_s"
            if column not in method_df:
                continue
            samples = []
            for raw in method_df[column]:
                try:
                    data = json.loads(raw) if isinstance(raw, str) else raw
                except (ValueError, TypeError):
                    continue
                if isinstance(data, list):
                    samples.extend(v for v in data if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0)
            values = pd.Series(samples, dtype=float)
            if not values.empty:
                rows.append({"测试方法": method, "指标": column, "指标中文名": f"{tool} 单次耗时（秒）",
                             "有效运行数": len(values), "均值": values.mean(), "中位数": values.median(),
                             "P95": values.quantile(.95), "最小值": values.min(), "最大值": values.max()})
        if "request_status" in method_df.columns:
            statuses = method_df["request_status"].dropna().astype(str).str.strip()
            statuses = statuses[statuses.ne("")]
            if not statuses.empty:
                for status, count in statuses.value_counts().items():
                    rows.append({
                        "测试方法": method,
                        "指标": f"request_status:{status}",
                        "指标中文名": performance_name(f"request_status:{status}"),
                        "有效运行数": int(count),
                        "均值": float("nan"),
                        "中位数": float("nan"),
                        "P95": float("nan"),
                        "最大值": float("nan"),
                    })
    summary = pd.DataFrame(rows)
    if not summary.empty:
        preferred_columns = [
            "测试方法", "指标中文名", "指标", "有效运行数", "均值", "中位数", "P95", "最小值", "最大值"
        ]
        summary = summary[[column for column in preferred_columns if column in summary.columns]]
    return summary


def build_consistency_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Report repeated-run success statistics per question."""
    identity_column = "question_id" if "question_id" in scores.columns else "user_input"
    rows: list[dict[str, object]] = []
    success_statuses = {"success", "succeeded", "ok", "completed", "200"}
    for (method, question_id), group in scores.groupby(
        ["method", identity_column], dropna=False
    ):
        planned_runs = len(group)
        if "request_status" not in group.columns:
            success_runs: int | None = None
            success_rate: float | None = None
        else:
            status = group["request_status"].astype("string").str.strip().str.casefold()
            success_runs = int(status.isin(success_statuses).sum())
            success_rate = success_runs / planned_runs if planned_runs else None

        rows.append({
            "测试方法": method,
            identity_column: question_id,
            "计划运行数": planned_runs,
            "成功运行数": success_runs,
            "成功率": success_rate,
        })
    return pd.DataFrame(rows)


def build_consistency_method_summary(
    consistency_summary: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    if consistency_summary.empty:
        return pd.DataFrame(columns=["测试方法", "计划运行数", "成功运行数", "成功率", "正确性分数方差"])
    rows: list[dict[str, object]] = []
    for method, group in consistency_summary.groupby("测试方法", dropna=False):
        planned_runs = pd.to_numeric(group.get("计划运行数"), errors="coerce").sum(min_count=1)
        successful_runs = pd.to_numeric(group.get("成功运行数"), errors="coerce").sum(min_count=1)
        success_rate = successful_runs / planned_runs if pd.notna(planned_runs) and planned_runs else None
        variance_mean: float | None = None
        if {"method", "user_input", "answer_correctness"}.issubset(scores.columns):
            method_scores = scores[scores["method"] == method].copy()
            method_scores["answer_correctness"] = pd.to_numeric(
                method_scores["answer_correctness"], errors="coerce"
            )
            variances = method_scores.groupby("user_input")["answer_correctness"].agg(
                lambda values: float(values.var(ddof=0)) if values.count() > 1 else float("nan")
            ).dropna()
            if not variances.empty:
                variance_mean = float(variances.mean())
        rows.append({
            "测试方法": method,
            "计划运行数": int(planned_runs) if pd.notna(planned_runs) else None,
            "成功运行数": int(successful_runs) if pd.notna(successful_runs) else None,
            "成功率": success_rate,
            "正确性分数方差": variance_mean,
        })
    return pd.DataFrame(rows)


def _format_score(value: float) -> str:
    """Format score values consistently with conventional half-up rounding."""
    return str(Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def write_anomaly_summary_csv(
    *,
    all_scores: pd.DataFrame,
    metadata: pd.DataFrame,
    reference_map: dict[str, str],
    output_path: Path,
) -> None:
    if all_scores.empty:
        return

    raw = all_scores.copy()
    summary = (
        raw.groupby(["method", "user_input"], as_index=False)["answer_correctness"]
        .agg(
            n_rounds="count",
            avg_score="mean",
        )
    )
    temp_min_max = raw.groupby(["method", "user_input"], as_index=False)["answer_correctness"].agg(
        min_score="min",
        max_score="max"
    )
    summary = summary.merge(temp_min_max, on=["method", "user_input"], how="left")
    summary["score_range"] = summary["max_score"] - summary["min_score"]
    summary = summary.drop(columns=["min_score", "max_score"])

    summary = summary[summary["score_range"] > 0.3].copy()

    # 关联元数据与参考信息
    metadata_index = metadata.set_index("user_input")
    summary["问题类型"] = summary["user_input"].map(metadata_index["问题类型"])
    summary["上下文类型"] = summary["user_input"].map(metadata_index["上下文类型"])
    summary["reference"] = summary["user_input"].map(reference_map)

    # 关联各轮次分数
    score_pivot = raw.pivot_table(
        index=["method", "user_input"],
        columns="round",
        values="answer_correctness",
        aggfunc="first",
    )
    score_pivot.columns = [f"round_{int(col)}_score" for col in score_pivot.columns]
    summary = summary.merge(score_pivot.reset_index(), on=["method", "user_input"], how="left")

    if "response" in raw.columns:
        response_pivot = raw.pivot_table(
            index=["method", "user_input"],
            columns="round",
            values="response",
            aggfunc="first",
        )
        response_pivot.columns = [f"round_{int(col)}_response" for col in response_pivot.columns]
        summary = summary.merge(response_pivot.reset_index(), on=["method", "user_input"], how="left")

    summary = summary.sort_values(["score_range"], ascending=[False])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 清洗文本列：替换换行符为空格，避免多行单元格破坏 CSV 可读性
    text_cols = ["reference"] + [c for c in summary.columns if c.startswith("round_") and c.endswith("_response")]
    for col in text_cols:
        if col in summary.columns:
                summary[col] = (
                    summary[col]
                    .astype(str)
                    .str.replace(r"[\r\n]+", " ", regex=True)
                    .str.replace(r"\s{2,}", " ", regex=True)
                    .str.strip()
                )

    # 写出 CSV：QUOTE_ALL 确保多行文本 / 逗号 / 引号不会破坏列对齐
    summary.to_csv(output_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)

def plot_bar(
    *,
    series: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    rotate_xticks: int = 30,
    ylim: tuple[float, float] | None = (0.0, 1.05),
    value_format: str | None = "{:.3f}",
) -> None:
    if series.empty:
        logging.getLogger("generate_report").warning("跳过空图表：%s", title)
        return

    fig_w = max(10, int(len(series) * 0.9))
    fig_h = 6
    plt.figure(figsize=(fig_w, fig_h))

    ax = series.plot(kind="bar")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Show value labels on each bar
    if value_format is not None:
        values = [float(v) if pd.notna(v) else None for v in series.tolist()]
        labels = [value_format.format(v) if v is not None else "" for v in values]
        try:
            for container in ax.containers:
                ax.bar_label(container, labels=labels, padding=2, fontsize=9)
        except Exception:
            # Fallback for older matplotlib versions without bar_label
            for i, v in enumerate(values):
                if v is None:
                    continue
                ax.text(i, v, value_format.format(v), ha="center", va="bottom", fontsize=9)

    plt.xticks(rotation=rotate_xticks, ha="right")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_grouped_bars(
    *,
    df: pd.DataFrame,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    rotate_xticks: int = 30,
    ylim: tuple[float, float] | None = None,
    colors: dict[str, str] | None = None,
    bar_total_width: float = 0.8,
    show_values: bool = False,
    value_format: str = "{:.3f}",
) -> None:
    """Plot grouped bar chart where df.index are categories and df.columns are series groups."""
    if df.empty:
        return

    # Keep stable order
    df = df.copy()
    categories = [str(x) for x in df.index.tolist()]
    groups = [str(c) for c in df.columns.tolist()]
    n_groups = max(1, len(groups))

    fig_w = max(12, int(len(categories) * 1.2))
    fig_h = 6
    plt.figure(figsize=(fig_w, fig_h))
    ax = plt.gca()

    x = list(range(len(categories)))
    group_width = bar_total_width / n_groups
    # Make bars a bit thinner than their slot
    bar_width = group_width * 0.85
    offset_start = -bar_total_width / 2 + group_width / 2

    # Default color palette
    cmap = plt.get_cmap("tab10")
    for gi, g in enumerate(groups):
        vals = df[g].tolist()
        offsets = [xi + offset_start + gi * group_width for xi in x]
        color = None
        if colors and g in colors:
            color = colors[g]
        else:
            color = cmap(gi % 10)
        bars = ax.bar(offsets, vals, width=bar_width, label=g, color=color)
        if show_values:
            safe_vals = [float(v) if pd.notna(v) else None for v in vals]
            labels = [value_format.format(v) if v is not None else "" for v in safe_vals]
            try:
                ax.bar_label(bars, labels=labels, padding=2, fontsize=8)
            except Exception:
                for bx, v, lab in zip(offsets, safe_vals, labels):
                    if v is None:
                        continue
                    ax.text(bx, v, lab, ha="center", va="bottom", fontsize=8)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    plt.xticks(rotation=rotate_xticks, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.legend(ncol=min(3, n_groups), fontsize=9)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def _setup_logging(level: str, log_dir: str | None = None, date_token: str | None = None) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    if log_dir and date_token:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        log_file = log_path / f"run_log_{date_token}.md"
        handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
        handler.setLevel(logging.WARNING)
        handler.setFormatter(
            logging.Formatter("- **%(asctime)s [%(levelname)s]** %(message)s")
        )
        logging.getLogger("generate_report").addHandler(handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="统计 answer_correctness 并生成图表")
    parser.add_argument(
        "--input_dir",
        default=str(Path(__file__).parent.parent / "outputs" / "知识库AI评测_半导体"),
        help="包含各测试方式CSV与问答对_metadata.csv的目录",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="图表输出目录（默认: input_dir/plots）",
    )
    parser.add_argument(
        "--metadata_path",
        default=None,
        help="metadata CSV 路径（默认: input_dir/问答对_metadata.csv）",
    )
    parser.add_argument(
        "--metadata_filename",
        default="问答对_metadata.csv",
        help="metadata 文件名（仅在未设置 --metadata_path 时生效）",
    )
    parser.add_argument(
        "--filename_map",
        default=None,
        help="可选文件名映射 JSON/YAML 路径: {源文件名: 目标方法轮次}",
    )
    parser.add_argument(
        "--report_output",
        default=None,
        help="Markdown 报告输出路径（默认: input_dir/知识库AI回答正确性评估报告_YYYYMMDD.md）",
    )

    parser.add_argument(
        "--anomaly_csv",
        default=None,
        help="异常值摘要 CSV 输出路径（默认: output_dir/../analysis/anomalous_questions.csv）",
    )

    parser.add_argument(
        "--report_date",
        default=None,
        help="报告日期（YYYYMMDD，默认今天）",
    )
    parser.add_argument(
        "--no_report",
        action="store_true",
        help="不生成 Markdown 报告，只生成图表",
    )

    parser.add_argument(
        "--log-dir",
        default=None,
        help="日志输出目录（默认为 output_dir/logs）",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="日志级别（默认 INFO）",
    )

    args = parser.parse_args()
    date_token = args.report_date or date.today().strftime("%Y%m%d")
    _setup_logging(
        level=args.log_level,
        log_dir=args.log_dir or (Path(args.output_dir).parent / "logs" if args.output_dir else None),
        date_token=date_token,
    )
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    output_dir = Path(args.output_dir) if args.output_dir else (input_dir / "plots")

    _configure_matplotlib_chinese_font()

    metadata_path = Path(args.metadata_path) if args.metadata_path else (input_dir / args.metadata_filename)
    if not metadata_path.exists():
        raise FileNotFoundError(f"找不到 metadata: {metadata_path}")
    metadata = load_metadata(metadata_path)

    filename_map = load_filename_map(Path(args.filename_map)) if args.filename_map else {}
    score_files = discover_score_csvs(
        input_dir,
        metadata_filename=Path(metadata_path).name,
        filename_map=filename_map,
    )
    if not score_files:
        raise FileNotFoundError("未找到符合命名规则的评分 CSV（例如 纯净1.csv）")

    reference_map = load_reference_map(score_files)

    frames: list[pd.DataFrame] = []
    for parsed, path in score_files:
        frames.append(load_scores(path, parsed))

    all_scores = pd.concat(frames, ignore_index=True)
    score_metric_names = [str(x) for x in all_scores.get("score_metric_name", pd.Series(dtype=str)).dropna().unique()]
    score_metric_name = score_metric_names[0] if len(score_metric_names) == 1 else None
    if "answer_correctness" not in all_scores.columns:
        all_scores["answer_correctness"] = float("nan")
    has_primary_scores = pd.to_numeric(
        all_scores["answer_correctness"], errors="coerce"
    ).notna().any()
    available_metric_columns = [
        metric
        for metric in _available_metric_columns(all_scores)
        if metric in set(SCORING_METRIC_COLUMNS)
    ]
    report_metric_groups = {name: list(metrics) for name, metrics in METRIC_GROUPS.items()}

    anomaly_csv_path = Path(args.anomaly_csv) if args.anomaly_csv else (output_dir.parent / "analysis" / "anomalous_questions.csv")
    write_anomaly_summary_csv(
        all_scores=all_scores,
        metadata=metadata,
        reference_map=reference_map,
        output_path=anomaly_csv_path,
    )

    # 固定已知方法顺序，同时保留配置中新增的方法，避免静默漏统计。
    methods_seen = [
        str(method)
        for method in all_scores["method"].dropna().drop_duplicates().tolist()
    ]
    methods_present = [m for m in ALL_METHODS if m in methods_seen]
    methods_present.extend(m for m in methods_seen if m not in methods_present)
    rag_methods_present = [m for m in RAG_METHODS if m in set(all_scores["method"].unique())]

    # 新增指标统一统计：先对同一方法、同一问题的多轮结果求均值，再计算
    # 方法级均值和离散程度。NaN 不按 0 计入，并通过覆盖率单独反映缺失。
    per_question_metrics = (
        all_scores.groupby(["method", "user_input"], as_index=False)[
            available_metric_columns
        ]
        .mean()
    )
    metric_summary = build_metric_summary(
        per_question_metrics=per_question_metrics,
        metric_columns=available_metric_columns,
        method_order=methods_present,
        raw_scores=all_scores,
    )
    if metric_summary.empty:
        metric_summary = pd.DataFrame(columns=[
            "测试方法", "细分能力项", "评测项", "指标", "指标中文名", "指标字段",
            "实现/计算口径", "有效题数", "总题数", "覆盖率", "均值", "得分分子",
            "得分分母", "标准差", "最小值", "最大值", "分子合计", "分母合计", "微平均",
            "通过数合计", "适用数合计",
        ])
    metric_summary_path = (
        output_dir.parent / "analysis" / "metric_summary_by_method.csv"
    )
    metric_summary_path.parent.mkdir(parents=True, exist_ok=True)
    metric_summary.to_csv(
        metric_summary_path,
        index=False,
        encoding="utf-8-sig",
    )
    performance_summary = build_performance_summary(all_scores)
    if not performance_summary.empty:
        performance_summary = performance_summary[
            performance_summary["指标"].isin({"request_elapsed_s", "ttft", "token_in", "token_out"})
            | performance_summary["指标"].astype(str).str.startswith("request_status:")
        ].copy()
        performance_summary["细分能力项"] = "稳定性与性能"
        performance_summary["评测项"] = performance_summary["指标"].map(
            lambda metric: "端到端响应延迟"
            if metric in {"request_elapsed_s", "ttft"} or str(metric).startswith("request_status:")
            else "性能指标"
        )
        performance_summary["指标字段"] = performance_summary["指标"]
        planned_by_method = all_scores.groupby("method").size()
        performance_summary["计划运行数"] = performance_summary["测试方法"].map(planned_by_method)
        performance_summary = performance_summary[[
            "测试方法", "细分能力项", "评测项", "指标中文名", "指标字段",
            "有效运行数", "计划运行数", "均值", "中位数", "最大值",
        ]]
    performance_summary_path = (
        output_dir.parent / "analysis" / "performance_summary_by_method.csv"
    )
    if not performance_summary.empty:
        performance_summary.to_csv(
            performance_summary_path,
            index=False,
            encoding="utf-8-sig",
        )
    consistency_summary = build_consistency_summary(all_scores)
    if not consistency_summary.empty:
        consistency_summary.insert(0, "评测项", "多次问答一致性")
        consistency_summary.insert(0, "细分能力项", "稳定性与性能")
    consistency_summary_path = (
        output_dir.parent / "analysis" / "consistency_summary_by_question.csv"
    )
    if not consistency_summary.empty:
        consistency_summary.to_csv(
            consistency_summary_path,
            index=False,
            encoding="utf-8-sig",
        )

    metric_group_plot_files: dict[str, str] = {}
    for group_name, configured_metrics in report_metric_groups.items():
        group_metrics = [
            metric
            for metric in configured_metrics
            if metric in available_metric_columns
        ]
        if not group_metrics:
            continue
        group_means = (
            metric_summary[
                metric_summary["指标"].isin(group_metrics)
            ]
            .pivot(index="测试方法", columns="指标", values="均值")
            .reindex(index=methods_present, columns=group_metrics)
            .dropna(axis=0, how="all")
            .dropna(axis=1, how="all")
        )
        if group_means.empty:
            continue
        group_means = group_means.rename(
            columns={
                metric: _metric_report_metadata(metric, group_name)[1]
                for metric in group_means.columns
            }
        )
        plot_filename = (
            f"all_methods_{METRIC_GROUP_FILENAMES[group_name]}.png"
        )
        plot_grouped_bars(
            df=group_means,
            title=f"不同测试方法的{group_name}指标对比",
            xlabel="测试方法",
            ylabel="平均得分",
            output_path=output_dir / plot_filename,
            rotate_xticks=15,
            ylim=(0.0, 1.05),
            bar_total_width=0.85,
            show_values=False,
        )
        metric_group_plot_files[group_name] = plot_filename

    # 1) 同一测试方式下：按轮次对每个问题取均值
    if "answer_correctness" in per_question_metrics.columns:
        per_question_avg = per_question_metrics[
            ["method", "user_input", "answer_correctness"]
        ].rename(columns={"answer_correctness": "avg_answer_correctness"})
    else:
        per_question_avg = (
            all_scores.groupby(["method", "user_input"], as_index=False)["answer_correctness"]
            .mean()
            .rename(columns={"answer_correctness": "avg_answer_correctness"})
        )

    # 合并 metadata（问题类型 / 上下文类型）
    merged = per_question_avg.merge(metadata, on="user_input", how="left")

    missing_meta = merged[merged["问题类型"].isna() | merged["上下文类型"].isna()]["user_input"].unique()
    if len(missing_meta) > 0:
        logging.getLogger("generate_report").warning("以下 user_input 在 metadata 中存在，但问题类型或上下文类型为空，将在分组统计中被忽略:")
        for q in missing_meta:
            print(f"  - {q}")

    # 固定类别顺序（按 metadata 首次出现顺序）
    question_type_order = metadata["问题类型"].dropna().drop_duplicates().tolist()
    context_type_order = metadata["上下文类型"].dropna().drop_duplicates().tolist()

    # 2) 对 纯净/干扰/混合：按 问题类型 / 上下文类型 统计均分并绘图
    for method in rag_methods_present:
        method_df = merged[merged["method"] == method].copy()

        # 问题类型
        qt = (
            method_df.dropna(subset=["问题类型", "avg_answer_correctness"])
            .groupby("问题类型")["avg_answer_correctness"]
            .mean()
        )
        qt = qt.reindex(question_type_order)
        plot_bar(
            series=qt,
            title=f"{method}不同问题类型回答正确性分布",
            xlabel="问题类型",
            ylabel="平均 answer_correctness",
            output_path=output_dir / f"{method}_by_question_type.png",
            rotate_xticks=30,
        )

        # 上下文类型
        ct = (
            method_df.dropna(subset=["上下文类型", "avg_answer_correctness"])
            .groupby("上下文类型")["avg_answer_correctness"]
            .mean()
        )
        ct = ct.reindex(context_type_order)
        plot_bar(
            series=ct,
            title=f"{method}不同上下文类型回答正确性分布",
            xlabel="上下文类型",
            ylabel="平均 answer_correctness",
            output_path=output_dir / f"{method}_by_context_type.png",
            rotate_xticks=0,
        )

        # 得分分布直方图（区间长度 0.1）
        method_scores = method_df["avg_answer_correctness"].dropna().clip(lower=0.0, upper=1.0)

        score_bin_edges = [round(i * 0.1, 1) for i in range(10)] + [1.000000001]
        score_bin_labels = [f"{round(i * 0.1, 1):.1f}~{round((i + 1) * 0.1, 1):.1f}" for i in range(10)]

        bucketed = pd.cut(method_scores, bins=score_bin_edges, labels=score_bin_labels, include_lowest=True, right=True)
        counts = bucketed.value_counts().reindex(score_bin_labels).fillna(0).astype(int)
        plot_bar(
            series=counts,
            title=f"{method}回答正确性得分分布(0.1区间)",
            xlabel="得分区间",
            ylabel="问答计数",
            output_path=output_dir / f"{method}_score_hist.png",
            rotate_xticks=30,
            ylim=None,
            value_format="{:.0f}",
        )

    # 2a) 合并：不同 RAG 方法得分直方图（分组柱状图）
    if rag_methods_present:
        score_bin_labels = [f"{round(i * 0.1, 1):.1f}~{round((i + 1) * 0.1, 1):.1f}" for i in range(10)]
        combined_counts: dict[str, list[int]] = {}
        for method in rag_methods_present:
            method_df = merged[merged["method"] == method]
            method_scores = method_df["avg_answer_correctness"].dropna().clip(lower=0.0, upper=1.0)
            score_bin_edges = [round(i * 0.1, 1) for i in range(10)] + [1.000000001]
            bucketed = pd.cut(method_scores, bins=score_bin_edges, labels=score_bin_labels, include_lowest=True, right=True)
            counts = bucketed.value_counts().reindex(score_bin_labels).fillna(0).astype(int)
            combined_counts[method] = counts.tolist()

        combined_df = pd.DataFrame(combined_counts, index=score_bin_labels)
        plot_grouped_bars(
            df=combined_df,
            title="不同RAG方法回答正确性得分分布对比(0.1区间)",
            xlabel="得分区间",
            ylabel="问答计数",
            output_path=output_dir / "rag_methods_score_hist_grouped.png",
            rotate_xticks=30,
            ylim=None,
            bar_total_width=0.85,
            show_values=False,
            value_format="{:.0f}",
        )

    # 2b) RAG 方法：跨轮次方差分析
    # per-question variance of answer_correctness across rounds (ddof=0), then histogram (0.1 step)
    rag_scores = all_scores[all_scores["method"].isin(rag_methods_present)].copy()
    rag_scores["answer_correctness"] = rag_scores["answer_correctness"].clip(lower=0.0, upper=1.0)

    if not rag_scores.empty:
        per_question_var = (
            rag_scores.groupby(["method", "user_input"], as_index=False)["answer_correctness"]
            .agg(n_rounds="count", variance=lambda s: float(s.var(ddof=0)) if len(s) > 1 else float("nan"))
        )

        # Histogram per method
        for method in rag_methods_present:
            method_vars = per_question_var.loc[per_question_var["method"] == method, "variance"].dropna()
            if method_vars.empty:
                continue
            edges, labels = _bin_edges_and_labels(float(method_vars.max()), step=0.1, min_upper=0.3)
            bucketed = pd.cut(method_vars, bins=edges, labels=labels, include_lowest=True, right=True)
            counts = bucketed.value_counts().reindex(labels).fillna(0).astype(int)
            plot_bar(
                series=counts,
                title=f"{method}回答正确性方差分布(0.1区间)",
                xlabel="方差区间",
                ylabel="问答计数",
                output_path=output_dir / f"{method}_variance_hist.png",
                rotate_xticks=30,
                ylim=None,
                value_format="{:.0f}",
            )

        # Mean variance comparison across methods
        mean_var_by_method = (
            per_question_var.groupby("method")["variance"].mean().reindex(rag_methods_present).dropna()
        )
        if not mean_var_by_method.empty:
            plot_bar(
                series=mean_var_by_method,
                title="不同RAG测试方法下问题方差均值对比",
                xlabel="测试方法",
                ylabel="平均方差(跨轮次)",
                output_path=output_dir / "rag_methods_mean_variance.png",
                rotate_xticks=15,
                ylim=None,
                value_format="{:.4f}",
            )

        # 合并：不同 RAG 方法方差分布直方图（分组柱状图）
        all_vars = per_question_var["variance"].dropna()
        if not all_vars.empty:
            edges, labels = _bin_edges_and_labels(float(all_vars.max()), step=0.1, min_upper=0.3)
            combined_var_counts: dict[str, list[int]] = {}
            for method in rag_methods_present:
                method_vars = per_question_var.loc[per_question_var["method"] == method, "variance"].dropna()
                bucketed = pd.cut(method_vars, bins=edges, labels=labels, include_lowest=True, right=True)
                counts = bucketed.value_counts().reindex(labels).fillna(0).astype(int)
                combined_var_counts[method] = counts.tolist()

            combined_var_df = pd.DataFrame(combined_var_counts, index=labels)
            plot_grouped_bars(
                df=combined_var_df,
                title="不同RAG方法回答正确性方差分布对比(0.1区间)",
                xlabel="方差区间",
                ylabel="问答计数",
                output_path=output_dir / "rag_methods_variance_hist_grouped.png",
                rotate_xticks=30,
                ylim=None,
                bar_total_width=0.85,
                show_values=False,
                value_format="{:.0f}",
            )

    # 3) 对 5 种方法：每种方法所有问题的平均分对比
    method_overall = (
        merged.dropna(subset=["avg_answer_correctness"])
        .groupby("method")["avg_answer_correctness"]
        .mean()
        .reindex(methods_present)
    )
    method_overall = method_overall.dropna()

    plot_bar(
        series=method_overall,
        title="不同测试方法回答正确性对比",
        xlabel="测试方法",
        ylabel="平均 answer_correctness",
        output_path=output_dir / "all_methods_overall.png",
        rotate_xticks=15,
    )

    # 3b) 合并：不同 RAG 方法按问题类型/上下文类型均分对比（分组柱状图）
    if rag_methods_present:
        # by question type
        qt_rows: dict[str, list[float]] = {}
        for method in rag_methods_present:
            method_df = merged[merged["method"] == method].copy()
            qt = (
                method_df.dropna(subset=["问题类型", "avg_answer_correctness"])
                .groupby("问题类型")["avg_answer_correctness"]
                .mean()
            ).reindex(question_type_order)
            qt_rows[method] = [float(v) if pd.notna(v) else float("nan") for v in qt.tolist()]

        qt_df = pd.DataFrame(qt_rows, index=question_type_order)
        plot_grouped_bars(
            df=qt_df,
            title="不同RAG方法按问题类型回答正确性对比",
            xlabel="问题类型",
            ylabel="平均 answer_correctness",
            output_path=output_dir / "rag_methods_by_question_type_grouped.png",
            rotate_xticks=30,
            ylim=(0.0, 1.05),
            bar_total_width=0.85,
            show_values=False,
            value_format="{:.3f}",
        )

        # by context type
        ct_rows: dict[str, list[float]] = {}
        for method in rag_methods_present:
            method_df = merged[merged["method"] == method].copy()
            ct = (
                method_df.dropna(subset=["上下文类型", "avg_answer_correctness"])
                .groupby("上下文类型")["avg_answer_correctness"]
                .mean()
            ).reindex(context_type_order)
            ct_rows[method] = [float(v) if pd.notna(v) else float("nan") for v in ct.tolist()]

        ct_df = pd.DataFrame(ct_rows, index=context_type_order)
        plot_grouped_bars(
            df=ct_df,
            title="不同RAG方法按上下文类型回答正确性对比",
            xlabel="上下文类型",
            ylabel="平均 answer_correctness",
            output_path=output_dir / "rag_methods_by_context_type_grouped.png",
            rotate_xticks=0,
            ylim=(0.0, 1.05),
            bar_total_width=0.85,
            show_values=False,
            value_format="{:.3f}",
        )

    # 4) 生成 Markdown 报告
    if not args.no_report:
        report_date = args.report_date.strip() if isinstance(args.report_date, str) and args.report_date.strip() else _today_yyyymmdd()
        report_name = f"知识库AI回答正确性评估报告_{report_date}.md"
        report_path = Path(args.report_output) if args.report_output else (input_dir / report_name)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        rel_plot_dir = Path(".")
        try:
            rel_plot_dir = Path(output_dir).resolve().relative_to(report_path.parent.resolve())
        except Exception:
            rel_plot_dir = Path(
                os.path.relpath(
                    str(output_dir.resolve()),
                    str(report_path.parent.resolve()),
                )
            )

        def _plot_ref(name: str) -> str:
            return (rel_plot_dir / name).as_posix()

        question_count = int(metadata["user_input"].dropna().nunique())

        # Build question detail table in metadata order
        rows = []
        missing_reference_questions: list[str] = []
        for _, r in metadata.iterrows():
            q = r.get("user_input")
            if not isinstance(q, str) or not q.strip():
                continue
            ref = reference_map.get(q, "")
            if not ref:
                missing_reference_questions.append(q)
            rows.append(
                {
                    "问题": q,
                    "标准答案": ref,
                    "问题类型": r.get("问题类型", ""),
                    "上下文类型": r.get("上下文类型", ""),
                }
            )

        details_df = pd.DataFrame(rows)

        # Prepare result summaries
        method_overall_table = method_overall.dropna().to_frame(name="平均分").reset_index().rename(columns={"method": "测试方法"})
        method_overall_table["平均分"] = method_overall_table["平均分"].map(_format_score)

        def _df_to_md_table(df: pd.DataFrame) -> str:
            cols = df.columns.tolist()
            header = "|" + "|".join(cols) + "|\n"
            sep = "|" + "|".join(["---"] * len(cols)) + "|\n"
            lines = [header, sep]
            for _, rr in df.iterrows():
                line = "|" + "|".join(_escape_md_table_cell(rr[c]) for c in cols) + "|\n"
                lines.append(line)
            return "".join(lines)

        def _metric_group_table(group_name: str, group_metrics: list[str]) -> pd.DataFrame:
            rows: list[dict[str, str]] = []
            for metric in group_metrics:
                evaluation_item, metric_name, metric_field, implementation_note = (
                    _metric_report_metadata(metric, group_name)
                )
                row: dict[str, str] = {
                    "细分能力项": group_name,
                    "评测项": evaluation_item,
                    "指标中文名": metric_name,
                    "指标字段": metric_field,
                    "实现/计算口径": implementation_note,
                }
                for method in methods_present:
                    matches = metric_summary[
                        (metric_summary["测试方法"] == method)
                        & (metric_summary["指标"] == metric)
                    ]
                    if matches.empty:
                        row[method] = "未评分（输入数据无该字段）"
                        continue
                    item = matches.iloc[0]
                    if pd.isna(item["均值"]):
                        row[method] = f"N/A（0/{int(item['总题数'])}）"
                        continue
                    score_numerator = item.get("得分分子")
                    score_denominator = item.get("得分分母")
                    if pd.notna(score_numerator) and pd.notna(score_denominator):
                        score_fraction = (
                            f"{_format_score(float(score_numerator))}/"
                            f"{int(score_denominator)}"
                        )
                    else:
                        score_fraction = "N/A"
                    row[method] = (
                        f"{_format_score(float(item['均值']))} "
                        f"（{score_fraction}；{int(item['有效题数'])}/{int(item['总题数'])}）"
                    )
                    if pd.notna(item.get("分子合计")) and pd.notna(item.get("分母合计")):
                        micro_value = item.get("微平均")
                        micro_text = (
                            _format_score(float(micro_value))
                            if pd.notna(micro_value)
                            else "N/A"
                        )
                        row[method] += (
                            f"；分子/分母 {int(item['分子合计'])}/"
                            f"{int(item['分母合计'])}（{micro_text}）"
                        )
                    if pd.notna(item.get("通过数合计")) and pd.notna(item.get("适用数合计")):
                        row[method] += (
                            f"；单题分子/分母 {int(item['通过数合计'])}/"
                            f"{int(item['适用数合计'])}"
                        )
                    if (
                        metric == "citation_marker_format_score"
                        and {"citation_marker_format_score", "citation_number_mapping_score"}.issubset(all_scores.columns)
                    ):
                        answer_rows = all_scores[all_scores["method"] == method]
                        marker_format = pd.to_numeric(
                            answer_rows["citation_marker_format_score"], errors="coerce"
                        )
                        number_mapping = pd.to_numeric(
                            answer_rows["citation_number_mapping_score"], errors="coerce"
                        )
                        applicable = marker_format.notna() | number_mapping.notna()
                        full_pass_count = int(
                            ((marker_format == 1) & (number_mapping == 1) & applicable).sum()
                        )
                        applicable_count = int(applicable.sum())
                        if applicable_count:
                            row[method] += (
                                f"；整题通过数/适用题数 {full_pass_count}/{applicable_count}"
                            )
                rows.append(row)
            if group_name == "问题理解":
                rows.append({
                    "细分能力项": group_name,
                    "评测项": "意图识别",
                    "指标中文名": "初始主题方向",
                    "指标字段": "无对应字段",
                    "实现/计算口径": "当前没有该项评分字段。",
                    **{method: "未评测" for method in methods_present},
                })
            return pd.DataFrame(
                rows,
                columns=[
                    "细分能力项", "评测项", "指标中文名", "指标字段",
                    "实现/计算口径", *methods_present,
                ],
            )

        try:
            metric_summary_ref = Path(metric_summary_path).resolve().relative_to(
                report_path.parent.resolve()
            ).as_posix()
        except Exception:
            metric_summary_ref = Path(
                os.path.relpath(
                    str(metric_summary_path.resolve()),
                    str(report_path.parent.resolve()),
                )
            ).as_posix()

        # Markdown 报告仅列出用户表格中的细分能力项和对应指标。
        md_lines: list[str] = []
        md_lines.append(f"# 知识库AI回答正确性评估报告_{report_date}\n\n")
        md_lines.append("## 概览\n")
        md_lines.append(f"- 测试集问题数：{question_count}\n")
        if score_metric_name:
            md_lines.append(
                f"- 主评分指标：回答正确性（结论口径，原始字段 `{score_metric_name}`）。"
                "按题对实际轮次的有效分数取算术平均，再汇总题目。\n"
            )
        else:
            md_lines.append(
                "- 主评分指标：本次输入未包含有效的回答正确性评分；不使用检索、引用或其他指标替代。\n"
            )
        md_lines.append(
            "各指标按细分能力项分别展示；不同评测项不合成为一个总分。"
            "N/A 与没有有效评分数据分别保留。\n"
        )
        if (
            "混合" in methods_present
            and "answer_correctness" in per_question_metrics.columns
        ):
            mixed_correctness = pd.to_numeric(
                per_question_metrics.loc[
                    per_question_metrics["method"] == "混合",
                    "answer_correctness",
                ],
                errors="coerce",
            ).dropna()
            if not mixed_correctness.empty:
                mixed_wrong_count = int((mixed_correctness < 0.3).sum())
                mixed_review_count = int((mixed_correctness < 0.5).sum())
                md_lines.append(
                    f"- 最终混合评分：{_format_score(float(mixed_correctness.mean()))} "
                    f"({len(mixed_correctness)}/{int(per_question_metrics.loc[per_question_metrics['method'] == '混合', 'user_input'].nunique())})；"
                    f"低于 0.3 的错题 {mixed_wrong_count} 道，低于 0.5 的待复核题 {mixed_review_count} 道。\n"
                )
                wrong_csv = metric_summary_path.parent / "回答正确性低分错题集.csv"
                review_csv = metric_summary_path.parent / "回答正确性低于0.5待复核题集.csv"
                wrong_csv_ref = Path(
                    os.path.relpath(str(wrong_csv.resolve()), str(report_path.parent.resolve()))
                ).as_posix()
                review_csv_ref = Path(
                    os.path.relpath(str(review_csv.resolve()), str(report_path.parent.resolve()))
                ).as_posix()
                md_lines.append(
                    f"- 题目清单：[`低于 0.3 错题`]({wrong_csv_ref})；"
                    f"[`低于 0.5 待复核题`]({review_csv_ref})。\n"
                )
        md_lines.append("\n")

        md_lines.append("## 测试集问题详情\n")
        md_lines.append("下表汇总了测试集中每个问题与标准答案，以及用于分析的分类信息。\n\n")
        md_lines.append(_df_to_md_table(details_df))
        md_lines.append("\n")

        if missing_reference_questions:
            md_lines.append("\n> 说明：以下问题在可用 CSV 中未找到 `reference`，表格中的“标准答案”为空。\n")
            for q in missing_reference_questions:
                md_lines.append(f"> - {_escape_md_table_cell(q)}\n")
            md_lines.append("\n")

        if len(missing_meta) > 0:
            md_lines.append("\n> 说明：以下问题在 `问答对_metadata.csv` 中未匹配到分类信息，因此不会进入“按类型”统计。\n")
            for q in missing_meta:
                md_lines.append(f"> - {_escape_md_table_cell(q)}\n")
            md_lines.append("\n")

        md_lines.append("## 多指标统计\n\n")
        md_lines.append(
            "以下指标按细分能力项和评测项分组，列出指标中文名、指标字段、实现/计算口径及各测试方法的分数。"
            "得分分子为各题平均分之和，得分分母为有效题数；括号中的有效题数/总题数表示评分覆盖情况。"
            "存在指标原始计数时，另列对应的分子/分母。\n\n"
        )
        for group_name, configured_metrics in report_metric_groups.items():
            group_metrics = list(configured_metrics)
            if not group_metrics:
                continue
            md_lines.append(f"### {group_name}\n\n")
            md_lines.append(_df_to_md_table(_metric_group_table(group_name, group_metrics)))
            md_lines.append("\n")
            plot_filename = metric_group_plot_files.get(group_name)
            if plot_filename and (output_dir / plot_filename).exists():
                md_lines.append(f"![]({_plot_ref(plot_filename)})\n\n")

        if not performance_summary.empty or not consistency_summary.empty:
            md_lines.append("### 稳定性与性能\n\n")
        if not performance_summary.empty:
            performance_summary_ref = os.path.relpath(
                performance_summary_path, report_path.parent
            ).replace(os.sep, "/")
            md_lines.append(
                f"统计结果见 [`performance_summary_by_method.csv`]({performance_summary_ref})。\n\n"
            )
            for evaluation_item in ("端到端响应延迟", "性能指标"):
                rows_for_item = performance_summary[
                    performance_summary["评测项"] == evaluation_item
                ]
                if rows_for_item.empty:
                    continue
                md_lines.append(f"#### {evaluation_item}\n\n")
                md_lines.append(_df_to_md_table(rows_for_item.drop(columns=["评测项"])))
                md_lines.append("\n")
        if not consistency_summary.empty:
            consistency_summary_ref = os.path.relpath(
                consistency_summary_path, report_path.parent
            ).replace(os.sep, "/")
            md_lines.append(
                f"多次问答一致性明细见 [`consistency_summary_by_question.csv`]({consistency_summary_ref})。\n\n"
            )
            md_lines.append("#### 多次问答一致性\n\n")
            consistency_by_method = build_consistency_method_summary(consistency_summary, all_scores)
            consistency_by_method.insert(0, "评测项", "多次问答一致性")
            consistency_by_method.insert(0, "细分能力项", "稳定性与性能")
            md_lines.append(_df_to_md_table(consistency_by_method))
            md_lines.append("\n")

        md_lines.append("## 测试结果\n")
        if has_primary_scores:
            md_lines.append("本节按固定顺序编排全部图表，便于快速对比不同测试方法及不同问题类型/上下文类型下的表现差异。\n\n")

            # 1) 每种方法所有问题的平均分对比
            md_lines.append("### 1. 每种方法所有问题的平均分对比\n")
            md_lines.append("对每个测试方法：先对同一问题的多轮次得分求平均，再对所有问题求整体平均，得到方法级别的平均正确性分数。\n\n")
            md_lines.append(_df_to_md_table(method_overall_table))
            md_lines.append("\n")
            md_lines.append(f"![]({_plot_ref('all_methods_overall.png')})\n\n")

            # 2) 每个RAG方法的得分分布直方图
            md_lines.append("### 2. 每个RAG方法的得分分布直方图\n")
            md_lines.append("直方图以 0.1 为区间长度统计每题均分在各区间的数量。此处将所有 RAG 方法的分布合并为分组柱状图，便于横向对比。\n\n")
            md_lines.append(f"![]({_plot_ref('rag_methods_score_hist_grouped.png')})\n\n")

            # 3) 每个RAG方法的按问题类型得分分布图
            md_lines.append("### 3. 每个RAG方法的按问题类型得分分布图\n")
            md_lines.append("将每题均分按“问题类型”聚合求平均。此处将所有 RAG 方法合并为分组柱状图，便于对比。\n\n")
            md_lines.append(f"![]({_plot_ref('rag_methods_by_question_type_grouped.png')})\n\n")

            # 4) 每个RAG方法的按上下文类型得分分布图
            md_lines.append("### 4. 每个RAG方法的按上下文类型得分分布图\n")
            md_lines.append("将每题均分按“上下文类型”聚合求平均。此处将所有 RAG 方法合并为分组柱状图，便于对比。\n\n")
            md_lines.append(f"![]({_plot_ref('rag_methods_by_context_type_grouped.png')})\n\n")
        else:
            md_lines.append("本次没有有效的回答正确性评分，因此未展示基于主分的对比表和图表。\n\n")

        report_path.write_text("".join(md_lines), encoding="utf-8")
        print(f"完成：已生成报告 {report_path}")

    print(f"完成：已生成图表到 {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
