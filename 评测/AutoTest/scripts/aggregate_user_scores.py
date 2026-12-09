import argparse
import ast
import json
import os
from typing import Any, Dict, Optional

import pandas as pd
import matplotlib.pyplot as plt


def _configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


METRIC_FIELDS = ["correctness", "accuracy", "clarity", "citation_errors"]


def _parse_score(value: Any) -> Optional[Dict[str, Any]]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _to_number(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if isinstance(value, str) and not value.strip():
            return None
        return float(value)
    except Exception:
        return None


def build_difficulty_stats(df: pd.DataFrame) -> Dict[str, Any]:
    rows = []
    for _, row in df.iterrows():
        score = _parse_score(row.get("score"))
        if not score:
            continue
        difficulty = _to_number(score.get("difficulty"))
        if difficulty is None:
            continue
        record = {"difficulty": int(difficulty)}
        for field in METRIC_FIELDS:
            record[field] = _to_number(score.get(field))
        rows.append(record)

    if not rows:
        return {"by_difficulty": {}, "total_scored": 0}

    stats_df = pd.DataFrame(rows)
    grouped = stats_df.groupby("difficulty", dropna=True)

    result: Dict[str, Any] = {
        "total_scored": int(len(stats_df)),
        "by_difficulty": {},
    }

    for difficulty, group in grouped:
        metrics = {}
        for field in METRIC_FIELDS:
            metrics[f"{field}_avg"] = (
                float(group[field].mean()) if group[field].notna().any() else None
            )
        metrics["count"] = int(len(group))
        result["by_difficulty"][str(int(difficulty))] = metrics

    return result


def build_comment_csv(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        score = _parse_score(row.get("score"))
        if not score:
            continue
        comment = score.get("comment")

        # 如果需要筛选出有评论的记录，可以取消下面的注释
        # if comment is None or str(comment).strip() == "":
        #     continue
        
        record = {
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "comment": str(comment),
            "difficulty": _to_number(score.get("difficulty")),
            "correctness": _to_number(score.get("correctness")),
            "accuracy": _to_number(score.get("accuracy")),
            "clarity": _to_number(score.get("clarity")),
            "citation_errors": _to_number(score.get("citation_errors")),
        }
        records.append(record)

    if not records:
        return pd.DataFrame(
            columns=[
                "question",
                "answer",
                "comment",
                "difficulty",
                "correctness",
                "accuracy",
                "clarity",
                "citation_errors",
            ]
        )

    out_df = pd.DataFrame(records)
    out_df = out_df.sort_values(
        by=["correctness", "accuracy", "clarity"],
        ascending=[False, False, False],
        na_position="last",
    )
    return out_df


def build_user_score_averages(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        score = _parse_score(row.get("score"))
        if not score:
            continue
        username = row.get("username")
        if username is None or str(username).strip() == "":
            continue
        record = {
            "username": str(username),
            "correctness": _to_number(score.get("correctness")),
            "accuracy": _to_number(score.get("accuracy")),
            "clarity": _to_number(score.get("clarity")),
        }
        records.append(record)

    if not records:
        return pd.DataFrame(columns=["username", "correctness", "accuracy", "clarity"])

    user_df = pd.DataFrame(records)
    grouped = user_df.groupby("username", dropna=True).mean(numeric_only=True)
    grouped = grouped.reset_index()
    return grouped


def build_kb_question_counts(df: pd.DataFrame) -> pd.DataFrame:
    kb_series = df["kb_id"].fillna("")
    kb_series = kb_series.apply(lambda x: str(x).strip())
    kb_series = kb_series[kb_series != ""]
    if kb_series.empty:
        return pd.DataFrame(columns=["kb_id", "count"])
    counts = kb_series.value_counts().reset_index()
    counts.columns = ["kb_id", "count"]
    return counts


def plot_user_scores(user_df: pd.DataFrame, output_path: str) -> Optional[str]:
    if user_df.empty:
        return None
    user_df = user_df.sort_values("username")
    x = range(len(user_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(user_df) * 0.6), 6))
    ax.bar([i - width for i in x], user_df["correctness"], width, label="correctness")
    ax.bar(x, user_df["accuracy"], width, label="accuracy")
    ax.bar([i + width for i in x], user_df["clarity"], width, label="clarity")
    ax.set_xticks(list(x))
    ax.set_xticklabels(user_df["username"], rotation=45, ha="right")
    ax.set_ylabel("Average Score")
    ax.set_title("User Rating Tendencies")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_kb_distribution(kb_df: pd.DataFrame, output_path: str) -> Optional[str]:
    if kb_df.empty:
        return None
    kb_df = kb_df.sort_values("count", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(
        kb_df["count"],
        labels=kb_df["kb_id"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.set_title("Question Distribution by Knowledge Base")
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_difficulty_scores(stats: Dict[str, Any], output_path: str) -> Optional[str]:
    by_diff = stats.get("by_difficulty", {}) if isinstance(stats, dict) else {}
    if not by_diff:
        return None

    rows = []
    for diff_key, metrics in by_diff.items():
        try:
            diff = int(diff_key)
        except Exception:
            continue
        rows.append(
            {
                "difficulty": diff,
                "count": metrics.get("count", 0),
                "correctness": metrics.get("correctness_avg"),
                "accuracy": metrics.get("accuracy_avg"),
                "clarity": metrics.get("clarity_avg"),
            }
        )

    if not rows:
        return None

    diff_df = pd.DataFrame(rows).sort_values("difficulty")
    labels = [
        f"难度{int(row.difficulty)}_{int(row.count)}个" for row in diff_df.itertuples()
    ]
    x = range(len(diff_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(diff_df) * 1.2), 6))
    ax.bar([i - width for i in x], diff_df["correctness"], width, label="correctness")
    ax.bar(x, diff_df["accuracy"], width, label="accuracy")
    ax.bar([i + width for i in x], diff_df["clarity"], width, label="clarity")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Average Score")
    ax.set_title("Average Scores by Difficulty")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def write_report(
    report_path: str,
    stats: Dict[str, Any],
    user_df: pd.DataFrame,
    kb_df: pd.DataFrame,
    user_plot_path: Optional[str],
    kb_plot_path: Optional[str],
    difficulty_plot_path: Optional[str],
    stats_json_path: str,
) -> None:
    if user_plot_path:
        user_plot_path = os.path.basename(user_plot_path)
    if kb_plot_path:
        kb_plot_path = os.path.basename(kb_plot_path)
    if difficulty_plot_path:
        difficulty_plot_path = os.path.basename(difficulty_plot_path)

    def _df_to_markdown_table(df: pd.DataFrame) -> str:
        if df.empty:
            return ""
        header = "| " + " | ".join(df.columns) + " |"
        separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        rows = []
        for _, row in df.iterrows():
            rows.append("| " + " | ".join([str(x) for x in row.tolist()]) + " |")
        return "\n".join([header, separator] + rows)

    lines = [
        "# 用户评分统计报告",
        "",
        "## 基础统计（feedback_score.json）",
        "",
        f"- 统计文件：{stats_json_path}",
        "",
        "```json",
        json.dumps(stats, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 用户评分倾向（均值）",
        "",
    ]

    if user_plot_path:
        lines.append(f"![]({user_plot_path.replace(os.sep, '/')})")
        lines.append("")

    if not user_df.empty:
        lines.append(_df_to_markdown_table(user_df))
        lines.append("")

    lines.extend([
        "## 知识库问题数量分布",
        "",
    ])

    if kb_plot_path:
        lines.append(f"![]({kb_plot_path.replace(os.sep, '/')})")
        lines.append("")

    if not kb_df.empty:
        lines.append(_df_to_markdown_table(kb_df))
        lines.append("")

    lines.extend([
        "## 难度分组平均分",
        "",
    ])

    if difficulty_plot_path:
        lines.append(f"![]({difficulty_plot_path.replace(os.sep, '/')})")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    _configure_chinese_font()
    parser = argparse.ArgumentParser(
        description="统计用户评分信息并导出统计 JSON 与评论 CSV"
    )
    parser.add_argument("--input-csv", required=True, help="输入 CSV 路径")
    parser.add_argument("--stats-json", help="输出统计 JSON 路径")
    parser.add_argument("--comments-csv", help="输出评论 CSV 路径")
    parser.add_argument("--report-md", help="输出 Markdown 报告路径")
    parser.add_argument("--plot-dir", help="输出图表目录")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv, encoding="utf-8")

    base_dir = os.path.dirname(args.input_csv)
    base_name = os.path.splitext(os.path.basename(args.input_csv))[0]
    stats_json = args.stats_json or os.path.join(base_dir, f"{base_name}_score_stats.json")
    comments_csv = args.comments_csv or os.path.join(
        base_dir, f"{base_name}_score_comments.csv"
    )
    report_md = args.report_md or os.path.join(base_dir, f"{base_name}_score_report.md")
    plot_dir = args.plot_dir or os.path.join(base_dir, f"{base_name}_score_plots")
    os.makedirs(plot_dir, exist_ok=True)

    stats = build_difficulty_stats(df)
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    comments_df = build_comment_csv(df)
    comments_df.to_csv(comments_csv, index=False, encoding="utf-8")

    user_df = build_user_score_averages(df)
    kb_df = build_kb_question_counts(df)

    user_plot = plot_user_scores(
        user_df,
        os.path.join(plot_dir, "user_rating_tendencies.png"),
    )
    kb_plot = plot_kb_distribution(
        kb_df,
        os.path.join(plot_dir, "kb_question_distribution.png"),
    )
    difficulty_plot = plot_difficulty_scores(
        stats,
        os.path.join(plot_dir, "difficulty_score_groups.png"),
    )
    
    write_report(
        report_path=report_md,
        stats=stats,
        user_df=user_df,
        kb_df=kb_df,
        user_plot_path=user_plot,
        kb_plot_path=kb_plot,
        difficulty_plot_path=difficulty_plot,
        stats_json_path=stats_json,
    )

    print(f"Saved stats JSON to: {stats_json}")
    print(f"Saved comments CSV to: {comments_csv}")
    print(f"Saved report Markdown to: {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())