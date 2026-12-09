import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from datetime import date
import math
import logging
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

try:
    from .answer_status import (
        ANSWERED,
        ANSWER_STATUSES,
        EMPTY,
        PARTIAL_ANSWER,
        REFUSED,
        classify_answer_status,
    )
except ImportError:  # Direct execution: python scripts/generate_report.py
    from answer_status import (
        ANSWERED,
        ANSWER_STATUSES,
        EMPTY,
        PARTIAL_ANSWER,
        REFUSED,
        classify_answer_status,
    )


RAG_METHODS = ["纯净", "干扰语言", "干扰型号", "干扰类型", "干扰叠加", "干扰标参", "干扰技术", "干扰实操_技术适配", "干扰文档", "干扰型号_工艺", "混合"]
ALL_METHODS = ["纯净", "干扰语言", "干扰型号", "干扰类型", "干扰叠加", "干扰标参", "干扰技术", "干扰实操_技术适配", "干扰文档", "干扰型号_工艺", "混合", "仅问题直答", "问题+上下文直答", "问题+上下文+提示词直答","问题+标准上下文+提示词直答_ds", "问题+检索上下文+提示词直答_ds","问题+标准上下文+提示词直答_qwen"]

# Stage3 numeric score columns. Auxiliary/non-score columns such as
# question_coverage_reasons and context_precision_max_denominator are excluded.
METRIC_LABELS = {
    "answer_correctness": "回答正确性",
    "context_precision": "上下文精确率",
    "context_recall": "上下文召回率",
    "evidence_consistency": "证据一致性",
    "hallucination_rate": "幻觉率（越低越好）",
    "all_citation_completeness": "全部引用完整性",
    "core_citation_completeness": "核心引用完整性",
    "question_coverage": "问题覆盖率",
    "requirement_alignment": "需求对齐度",
    "answer_professionalism": "回答专业度",
    "domain_knowledge_professionalism": "领域知识专业度",
    "engineering_analysis_professionalism": "工程分析专业度",
    "engineering_practice_professionalism": "工程实践专业度",
    "technical_service_professionalism": "技术服务规范性",
    "visual_element_f1": "视觉元素识别 F1",
    "temporal_logic": "时序逻辑理解",
    "video_reference_accuracy": "视频引用准确度",
    "video_ocr_text": "视频文字提取准确度",
    "video_ocr_correlation": "文字与视觉关联准确度",
    "video_ocr_overall": "视频 OCR 综合",
    "cross_modal": "跨模态理解",
    "video_citation_score": "视频引用得分",
    "text_citation_score": "文本引用得分",
    "image_citation_score": "图片引用得分",
    "citation_score": "综合引用得分",
    "document_search_evidence_recall": "文档检索证据召回率",
    "video_search_evidence_recall": "视频检索证据召回率",
    "search_evidence_recall": "检索证据召回率",
    "document_inspect_input_evidence_recall": "文档 Inspect 接收召回率",
    "video_inspect_input_evidence_recall": "视频 Inspect 接收召回率",
    "inspect_input_evidence_recall": "Inspect 接收证据召回率",
    "document_final_citation_location_score": "文档最终引用位置二值均分",
    "document_final_citation_precision": "文档最终引用精确率",
    "document_final_citation_recall": "文档最终引用召回率",
    "document_final_citation_correct_count": "文档正确引用数",
    "document_final_citation_count": "文档引用数",
    "document_final_citation_gold_count": "文档标注证据数",
    "video_final_citation_location_score": "视频最终引用四档均分",
    "video_final_citation_precision": "视频最终引用精确率",
    "video_final_citation_recall": "视频最终引用召回率",
    "video_final_citation_correct_count": "视频正确引用数（评分≥0.7）",
    "video_final_citation_count": "视频引用数",
    "video_final_citation_gold_count": "视频标注时间段数",
    "final_citation_location_score": "最终引用位置评分（跨模态均值）",
    "final_citation_precision": "最终引用精确率（跨模态）",
    "final_citation_recall": "最终引用召回率（跨模态）",
    "final_citation_correct_count": "正确引用数（跨模态）",
    "final_citation_count": "引用数（跨模态）",
    "final_citation_gold_count": "标注证据数（跨模态）",
}
METRIC_COLUMNS = list(METRIC_LABELS)
ANSWER_STATUS_COUNT_COLUMNS = {
    ANSWERED: "回答数",
    PARTIAL_ANSWER: "部分回答数",
    REFUSED: "拒答数",
    EMPTY: "空回答数",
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


def load_scores(csv_path: Path, parsed: ParsedName) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        dtype={"trace_id": "string"},
    )

    required = {"user_input"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} 缺少列: {sorted(missing)}")

    present_metrics = [column for column in METRIC_COLUMNS if column in df.columns]
    if not present_metrics:
        raise ValueError(f"{csv_path} 中没有已知评分指标列")

    passthrough_columns = [
        column for column in ("trace_id",) if column in df.columns
    ]
    out = df[["user_input", *passthrough_columns, *present_metrics]].copy()
    for column in present_metrics:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    if "response" in df.columns:
        out["response"] = df["response"]
    if "answer_status" in df.columns:
        normalized_status = df["answer_status"].astype("string").str.strip()
        out["answer_status"] = normalized_status.where(
            normalized_status.isin(ANSWER_STATUSES),
            df.get("response", pd.Series(index=df.index, dtype="object")).map(
                classify_answer_status
            ),
        )
    else:
        response = df.get("response", pd.Series(index=df.index, dtype="object"))
        out["answer_status"] = response.map(classify_answer_status)
    non_substantive_mask = out["answer_status"].isin([REFUSED, EMPTY])
    for column in present_metrics:
        if column != "answer_correctness":
            out.loc[non_substantive_mask, column] = pd.NA
    if "answer_correctness" in present_metrics:
        out.loc[out["answer_status"] == EMPTY, "answer_correctness"] = pd.NA
    if "reference" in df.columns:
        out["reference"] = df["reference"]
    out["method"] = parsed.method
    out["round"] = parsed.round_id
    return out


def collapse_answer_status(values: pd.Series) -> str:
    """Collapse repeated rounds to one question status using best-result precedence."""
    present = set(values.dropna().astype(str))
    for status in ANSWER_STATUSES:
        if status in present:
            return status
    return EMPTY


def build_answer_status_counts(all_scores: pd.DataFrame) -> pd.DataFrame:
    """Count answer-result records by method without converting to percentages."""
    counts = (
        all_scores.groupby(["method", "answer_status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=ANSWER_STATUSES, fill_value=0)
        .reset_index()
        .rename(columns=ANSWER_STATUS_COUNT_COLUMNS)
    )
    count_columns = list(ANSWER_STATUS_COUNT_COLUMNS.values())
    counts.insert(1, "回答记录数", counts[count_columns].sum(axis=1))
    counts["除正确性外指标适用记录数"] = counts["回答数"] + counts["部分回答数"]
    return counts


def available_metric_columns(all_scores: pd.DataFrame) -> list[str]:
    """Return known Stage3 score columns that contain at least one value."""
    return [
        column
        for column in METRIC_COLUMNS
        if column in all_scores.columns and all_scores[column].notna().any()
    ]


def build_metric_summaries(
    *,
    all_scores: pd.DataFrame,
    metadata: pd.DataFrame,
    metric_columns: list[str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Average rounds per question, then aggregate each score dimension."""
    per_question = (
        all_scores.groupby(["method", "user_input"], as_index=False)[
            metric_columns
        ]
        .mean()
    )
    merged = per_question.merge(metadata, on="user_input", how="left")

    by_method = (
        merged.groupby("method", as_index=False)[metric_columns]
        .mean()
    )
    by_question_type = (
        merged.dropna(subset=["问题类型"])
        .groupby(["method", "问题类型"], as_index=False)[metric_columns]
        .mean()
    )
    by_context_type = (
        merged.dropna(subset=["上下文类型"])
        .groupby(["method", "上下文类型"], as_index=False)[metric_columns]
        .mean()
    )
    return per_question, merged, by_method, by_question_type, by_context_type


def _display_metric_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=METRIC_LABELS)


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

    if "trace_id" in raw.columns:
        latest_trace = (
            raw.sort_values("round")
            .dropna(subset=["trace_id"])
            .groupby(["method", "user_input"], as_index=False)
            .tail(1)[["method", "user_input", "trace_id"]]
        )
        summary = summary.merge(
            latest_trace,
            on=["method", "user_input"],
            how="left",
        )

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

def _plot_bar_impl(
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


def plot_bar(**kwargs) -> bool:
    """Generate one chart; report failures without aborting Stage4."""
    try:
        _plot_bar_impl(**kwargs)
        return True
    except Exception:
        plt.close("all")
        logging.getLogger("generate_report").exception(
            "图表生成失败，已跳过且继续 Stage4: %s",
            kwargs.get("output_path", kwargs.get("title", "unknown")),
        )
        return False


def _plot_grouped_bars_impl(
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


def plot_grouped_bars(**kwargs) -> bool:
    """Generate one grouped chart; report failures without aborting Stage4."""
    try:
        _plot_grouped_bars_impl(**kwargs)
        return True
    except Exception:
        plt.close("all")
        logging.getLogger("generate_report").exception(
            "图表生成失败，已跳过且继续 Stage4: %s",
            kwargs.get("output_path", kwargs.get("title", "unknown")),
        )
        return False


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
    parser = argparse.ArgumentParser(description="统计 Stage3 评分并生成图表和报告")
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
    # Legacy correctness-specific charts and anomaly helpers still reference
    # this column. Keep a typed empty compatibility column when Stage3 was run
    # with citation/other metrics only; it is excluded from metric_columns.
    if "answer_correctness" not in all_scores.columns:
        all_scores["answer_correctness"] = pd.Series(
            float("nan"), index=all_scores.index, dtype="float64"
        )
    metric_columns = available_metric_columns(all_scores)
    if not metric_columns:
        raise ValueError("评分 CSV 中没有可统计的数值指标")

    anomaly_csv_path = Path(args.anomaly_csv) if args.anomaly_csv else (output_dir.parent / "analysis" / "anomalous_questions.csv")
    write_anomaly_summary_csv(
        all_scores=all_scores,
        metadata=metadata,
        reference_map=reference_map,
        output_path=anomaly_csv_path,
    )

    # Keep the configured order, then include newly configured methods so
    # their overall scores are not silently omitted from the report.
    methods_seen = [
        str(method)
        for method in all_scores["method"].dropna().drop_duplicates().tolist()
    ]
    methods_present = [m for m in ALL_METHODS if m in methods_seen]
    methods_present.extend(m for m in methods_seen if m not in methods_present)
    rag_methods_present = [m for m in RAG_METHODS if m in set(all_scores["method"].unique())]

    # 同一测试方式下，先按问题对各轮次取均值，再做分类汇总。
    (
        per_question_metrics,
        merged_metrics,
        metrics_by_method,
        metrics_by_question_type,
        metrics_by_context_type,
    ) = build_metric_summaries(
        all_scores=all_scores,
        metadata=metadata,
        metric_columns=metric_columns,
    )
    answer_status_counts = build_answer_status_counts(all_scores)

    output_dir.mkdir(parents=True, exist_ok=True)
    answer_status_counts.to_csv(
        output_dir / "answer_status_counts_by_method.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics_by_method.to_csv(
        output_dir / "metrics_by_method.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics_by_question_type.to_csv(
        output_dir / "metrics_by_question_type.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metrics_by_context_type.to_csv(
        output_dir / "metrics_by_context_type.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Keep the existing answer_correctness-specific plots and anomaly analysis.
    merged = merged_metrics.rename(
        columns={"answer_correctness": "avg_answer_correctness"}
    )
    if "avg_answer_correctness" not in merged.columns:
        # New metrics may succeed even when answer_correctness is entirely NaN.
        # Keep Stage4 running and let correctness-only charts be skipped.
        merged["avg_answer_correctness"] = pd.NA

    missing_meta = merged[merged["问题类型"].isna() | merged["上下文类型"].isna()]["user_input"].unique()
    if len(missing_meta) > 0:
        logging.getLogger("generate_report").warning("以下 user_input 在 metadata 中存在，但问题类型或上下文类型为空，将在分组统计中被忽略:")
        for q in missing_meta:
            print(f"  - {q}")

    # 固定类别顺序（按 metadata 首次出现顺序）
    question_type_order = metadata["问题类型"].dropna().drop_duplicates().tolist()
    context_type_order = metadata["上下文类型"].dropna().drop_duplicates().tolist()

    method_metric_plot = (
        metrics_by_method.set_index("method")[metric_columns]
        .T.rename(index=METRIC_LABELS)
    )
    plot_grouped_bars(
        df=method_metric_plot,
        title="不同测试方法新增评测指标均分对比",
        xlabel="评测指标",
        ylabel="平均分",
        output_path=output_dir / "all_metrics_by_method.png",
        rotate_xticks=35,
        ylim=(0.0, 1.05),
        bar_total_width=0.9,
        show_values=False,
    )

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
            .agg(n_rounds="count", variance=lambda s: float(s.var(ddof=0)) if len(s) > 1 else 0.0)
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
        report_name = f"知识库AI综合评估报告_{report_date}.md"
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
        method_overall_table["平均分"] = method_overall_table["平均分"].map(lambda x: f"{x:.4f}")

        def _format_metric_summary(
            frame: pd.DataFrame,
            dimension_names: dict[str, str],
        ) -> pd.DataFrame:
            table = _display_metric_table(frame).rename(
                columns={"method": "测试方法", **dimension_names}
            )
            score_names = [
                METRIC_LABELS[column]
                for column in metric_columns
                if METRIC_LABELS[column] in table.columns
            ]
            for column in score_names:
                table[column] = table[column].map(
                    lambda value: f"{value:.4f}" if pd.notna(value) else ""
                )
            return table

        metrics_by_method_table = _format_metric_summary(
            metrics_by_method,
            {},
        )
        metrics_by_question_type_table = _format_metric_summary(
            metrics_by_question_type,
            {"问题类型": "问题类型"},
        )
        metrics_by_context_type_table = _format_metric_summary(
            metrics_by_context_type,
            {"上下文类型": "上下文类型"},
        )

        # Variance tables (RAG only)
        mean_var_table = None
        if 'per_question_var' in locals():
            mv = per_question_var.groupby("method")["variance"].mean().reindex(rag_methods_present).dropna()
            if not mv.empty:
                mean_var_table = mv.to_frame(name="方差均值").reset_index().rename(columns={"method": "测试方法"})
                mean_var_table["方差均值"] = mean_var_table["方差均值"].map(lambda x: f"{x:.4f}")

        def _df_to_md_table(df: pd.DataFrame) -> str:
            cols = df.columns.tolist()
            header = "|" + "|".join(cols) + "|\n"
            sep = "|" + "|".join(["---"] * len(cols)) + "|\n"
            lines = [header, sep]
            for _, rr in df.iterrows():
                line = "|" + "|".join(_escape_md_table_cell(rr[c]) for c in cols) + "|\n"
                lines.append(line)
            return "".join(lines)

        # Compose markdown
        md_lines: list[str] = []
        md_lines.append(f"# 知识库AI综合评估报告_{report_date}\n")
        md_lines.append("\n")
        md_lines.append("## 概览\n")
        md_lines.append(f"- 测试集问题数：{question_count}\n")
        md_lines.append(
            "- 评分指标："
            + "、".join(f"`{column}`" for column in metric_columns)
            + "。同一测试方法下先对多轮次结果按问题取均值，再进行方法和分类统计。\n"
        )
        if "hallucination_rate" in metric_columns:
            md_lines.append("- 指标方向：除 `hallucination_rate`（幻觉率，越低越好）外，其余评分均为越高越好。\n")
        if rag_methods_present:
            md_lines.append("- 稳定性指标：对 RAG 类测试方法，额外统计每题跨轮次得分的方差（ddof=0），用于衡量模型输出波动。\n")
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

        md_lines.append("## 测试结果\n")
        md_lines.append("本节按固定顺序编排全部图表，便于快速对比不同测试方法及不同问题类型/上下文类型下的表现差异。\n\n")

        md_lines.append("### 回答状态数量\n\n")
        md_lines.append(
            "以下按实际评分记录统计回答、部分回答、拒答和空回答的数量，不换算百分比。"
            "拒答仅正常计算回答正确性，不硬编码分数；空回答的正确性保持为空且不进入均分。"
            "其余指标仅适用于回答和部分回答。\n\n"
        )
        md_lines.append(_df_to_md_table(answer_status_counts))
        md_lines.append("\n")

        md_lines.append("### 新增评分指标汇总\n")
        md_lines.append("以下统计均先对同一问题的多轮评分取平均，避免轮次数量影响最终均值。\n\n")
        md_lines.append("#### 按测试方法\n\n")
        md_lines.append(_df_to_md_table(metrics_by_method_table))
        md_lines.append("\n")
        md_lines.append(f"![]({_plot_ref('all_metrics_by_method.png')})\n\n")
        md_lines.append("#### 按问题类型\n\n")
        md_lines.append(_df_to_md_table(metrics_by_question_type_table))
        md_lines.append("\n")
        md_lines.append("#### 按上下文类型\n\n")
        md_lines.append(_df_to_md_table(metrics_by_context_type_table))
        md_lines.append("\n")
        md_lines.append(
            "上述三类原始汇总同时保存为 "
            "`metrics_by_method.csv`、`metrics_by_question_type.csv` 和 "
            "`metrics_by_context_type.csv`。\n\n"
        )

        # 1) 每种方法所有问题的平均分对比
        md_lines.append("### 回答正确性专项分析\n\n")
        md_lines.append("#### 1. 每种方法所有问题的平均分对比\n")
        md_lines.append("对每个测试方法：先对同一问题的多轮次得分求平均，再对所有问题求整体平均，得到方法级别的平均正确性分数。\n\n")
        md_lines.append(_df_to_md_table(method_overall_table))
        md_lines.append("\n")
        md_lines.append(f"![]({_plot_ref('all_methods_overall.png')})\n\n")

        # 2) 每个RAG方法的得分分布直方图
        md_lines.append("#### 2. 每个RAG方法的得分分布直方图\n")
        md_lines.append("直方图以 0.1 为区间长度统计每题均分在各区间的数量。此处将所有 RAG 方法的分布合并为分组柱状图，便于横向对比。\n\n")
        md_lines.append(f"![]({_plot_ref('rag_methods_score_hist_grouped.png')})\n\n")

        # 5) 方差分析（跨轮次稳定性）
        if rag_methods_present and (output_dir / "rag_methods_mean_variance.png").exists():
            md_lines.append("#### 5. RAG方法跨轮次方差分析（稳定性）\n")
            md_lines.append("对每个问题，统计同一测试方法下多轮次 `answer_correctness` 的方差；方差越大表示回答质量在不同轮次间波动越明显。\n\n")
            if mean_var_table is not None:
                md_lines.append(_df_to_md_table(mean_var_table))
                md_lines.append("\n")
            md_lines.append(f"![]({_plot_ref('rag_methods_mean_variance.png')})\n\n")
            if (output_dir / "rag_methods_variance_hist_grouped.png").exists():
                md_lines.append("##### 各方法方差分布直方图（合并）\n")
                md_lines.append(f"![]({_plot_ref('rag_methods_variance_hist_grouped.png')})\n\n")

        # 3) 每个RAG方法的按问题类型得分分布图
        md_lines.append("#### 3. 每个RAG方法的按问题类型得分分布图\n")
        md_lines.append("将每题均分按“问题类型”聚合求平均。此处将所有 RAG 方法合并为分组柱状图，便于对比。\n\n")
        md_lines.append(f"![]({_plot_ref('rag_methods_by_question_type_grouped.png')})\n\n")

        # 4) 每个RAG方法的按上下文类型得分分布图
        md_lines.append("#### 4. 每个RAG方法的按上下文类型得分分布图\n")
        md_lines.append("将每题均分按“上下文类型”聚合求平均。此处将所有 RAG 方法合并为分组柱状图，便于对比。\n\n")
        md_lines.append(f"![]({_plot_ref('rag_methods_by_context_type_grouped.png')})\n\n")

        report_path.write_text("".join(md_lines), encoding="utf-8")
        print(f"完成：已生成报告 {report_path}")

    print(f"完成：已生成图表到 {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
