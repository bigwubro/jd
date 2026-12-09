#!/usr/bin/env python3
"""Analyze low-score and large-score-change questions between regression runs.
Usage:
    # 两轮对比模式
    python scripts/analyze_regression_round_changes.py \
      --new-run-id 回归测试260227 \
      --old-run-id 半导体刻蚀多跳扩2_26_0212

    # 单轮仅低分模式（无需 old-run-id）
    python scripts/analyze_regression_round_changes.py \
      --new-run-id 回归测试260227
"""
from __future__ import annotations
import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import pandas as pd

MIXED_FILE_PATTERN = re.compile(r"^混合(?P<round>\d+)\.csv$")
REQUIRED_COLUMNS = [
    "user_input",
    "retrieved_contexts",
    "reference_contexts",
    "response",
    "reference",
    "answer_correctness",
]


@dataclass
class SelectedRecord:
    user_input: str
    round_id: int
    trace_id: str
    answer_correctness: float
    retrieved_contexts: str
    reference_contexts: str
    response: str
    reference: str
    all_round_scores: list[float]

def calculate_final_score(scores: list[float]) -> float | None:
    """多轮得分取平均值作为最终分数"""
    if not scores:
        return None
    return sum(scores) / len(scores)
def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _to_score(value: Any) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
        if pd.isna(f):
            return None
        return f
    except Exception:
        return None


def _discover_dataset_dirs(run_dir: Path) -> list[Path]:
    if not run_dir.exists():
        raise FileNotFoundError(f"回归目录不存在: {run_dir}")

    def _is_dataset_dir(path: Path) -> bool:
        return (
            (path / "evaluation_data" / "scores").exists()
            or (path / "半导体人工AI评估").exists()
        )

    children = [p for p in run_dir.iterdir() if p.is_dir()]
    dataset_dirs = [p for p in children if _is_dataset_dir(p)]
    # 兼容“run目录就是单测试集目录”的历史结构
    if not dataset_dirs and _is_dataset_dir(run_dir):
        dataset_dirs = [run_dir]
    return sorted(dataset_dirs, key=lambda p: p.name)


def _find_scores_dir(dataset_dir: Path) -> Path:
    candidates = [
        dataset_dir / "evaluation_data" / "scores",
        dataset_dir / "半导体人工AI评估",
        dataset_dir / "evaluation_data",
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    raise FileNotFoundError(f"未找到评分目录: {dataset_dir}")


def _analysis_dir(dataset_dir: Path, scores_dir: Path) -> Path:
    evaluation_data_dir = dataset_dir / "evaluation_data"
    if evaluation_data_dir.exists() and evaluation_data_dir.is_dir():
        out = evaluation_data_dir / "analysis"
    else:
        out = dataset_dir / "evaluation_data" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _discover_mixed_round_files(scores_dir: Path) -> list[tuple[int, Path]]:
    files: list[tuple[int, Path]] = []
    for p in scores_dir.glob("*.csv"):
        m = MIXED_FILE_PATTERN.match(p.name)
        if not m:
            continue
        files.append((int(m.group("round")), p))
    files.sort(key=lambda x: x[0])
    return files


def _validate_columns(df: pd.DataFrame, csv_path: Path) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} 缺少列: {missing}")


def _choose_normal_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select normal record by the provided rule."""
    if not records:
        raise ValueError("records 为空")
    scored_records = [
        record for record in records
        if record["answer_correctness"] is not None
    ]
    if not scored_records:
        return records[0]
    if len(scored_records) == 1:
        return scored_records[0]
    scores = [float(r["answer_correctness"]) for r in scored_records]
    if max(scores) - min(scores) < 0.3:
        return scored_records[0]
    avg = sum(scores) / len(scores)
    lower_count = sum(1 for s in scores if s < avg)
    upper_count = sum(1 for s in scores if s > avg)
    if lower_count < upper_count:
        remaining = [r for r in scored_records if float(r["answer_correctness"]) >= avg]
    elif upper_count < lower_count:
        remaining = [r for r in scored_records if float(r["answer_correctness"]) <= avg]
    else:
        remaining = scored_records
    if not remaining:
        return scored_records[0]
    return remaining[0]


def _load_selected_mixed_scores(scores_dir: Path) -> dict[str, SelectedRecord]:
    mixed_rounds = _discover_mixed_round_files(scores_dir)
    if not mixed_rounds:
        raise FileNotFoundError(f"未找到混合评分文件(混合N.csv): {scores_dir}")
    per_question: dict[str, list[dict[str, Any]]] = {}
    for round_id, csv_path in mixed_rounds:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        _validate_columns(df, csv_path)
        for row_idx, row in df.iterrows():
            user_input = _to_text(row.get("user_input")).strip()
            if not user_input:
                continue
            # 新增读取trace_id
            trace = _to_text(row.get("trace_id", ""))
            response_text = _to_text(row.get("response")).strip()
            score = _to_score(row.get("answer_correctness"))
            # response为空分数置空逻辑保留
            if not response_text:
                score = None
            rec = {
                "trace_id": trace,
                "round_id": round_id,
                "row_idx": int(row_idx),
                "user_input": user_input,
                "retrieved_contexts": _to_text(row.get("retrieved_contexts")),
                "reference_contexts": _to_text(row.get("reference_contexts")),
                "response": _to_text(row.get("response")),
                "reference": _to_text(row.get("reference")),
                "answer_correctness": score,
            }
            per_question.setdefault(user_input, []).append(rec)
    selected: dict[str, SelectedRecord] = {}
    for user_input, records in per_question.items():
        records_sorted = sorted(records, key=lambda r: (int(r["round_id"]), int(r["row_idx"])))
        chosen = _choose_normal_record(records_sorted)
        all_round_scores = [float(r["answer_correctness"]) for r in records if r["answer_correctness"] is not None]
        final_score = calculate_final_score(all_round_scores) if all_round_scores else None
        # 实例化时传入trace_id
        selected[user_input] = SelectedRecord(
            user_input=user_input,
            trace_id=chosen["trace_id"],
            round_id=int(chosen["round_id"]),
            answer_correctness=final_score,
            retrieved_contexts=_to_text(chosen["retrieved_contexts"]),
            reference_contexts=_to_text(chosen["reference_contexts"]),
            response=_to_text(chosen["response"]),
            reference=_to_text(chosen["reference"]),
            all_round_scores=all_round_scores,
        )
    return selected


def _get_error_type(all_round_scores: list[float], threshold: float = 0.3) -> str:
    """
    确定性错题：所有轮次都 < threshold
    概率性错题：至少一轮 ≥ threshold
    """
    all_wrong = all(s < threshold for s in all_round_scores)
    return "确定性错题" if all_wrong else "概率性错题"


def _write_low_score_csv(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord],
    output_csv: Path
) -> None:
    rows = []
    for rec in selected_new.values():
        if rec.answer_correctness is not None and rec.answer_correctness < 0.3:
            error_type = _get_error_type(rec.all_round_scores)
            old_rec = selected_old.get(rec.user_input)
            both_wrong = "是" if (old_rec and old_rec.answer_correctness is not None and old_rec.answer_correctness < 0.3) else "否"
            # 首列增加trace_id
            rows.append({
                "trace_id": rec.trace_id,
                "user_input": rec.user_input,
                "retrieved_contexts": rec.retrieved_contexts,
                "reference_contexts": rec.reference_contexts,
                "response": rec.response,
                "reference": rec.reference,
                "answer_correctness": rec.answer_correctness,
                "错题类型": error_type,
                "两次都未答对": both_wrong,
                "各轮次分数": ", ".join(f"{s:.2f}" for s in rec.all_round_scores)
            })
    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(by=["answer_correctness", "user_input"], ascending=[True, True])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")


def _build_change_rows(
    selected_new: dict[str, SelectedRecord],
    selected_old: dict[str, SelectedRecord],
    *,
    delta_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int, int]:
    shared_questions = set(selected_new.keys()) & set(selected_old.keys())
    increase_rows: list[dict[str, Any]] = []
    decrease_rows: list[dict[str, Any]] = []
    up_old_low_count = 0
    down_drop_to_low_count = 0
    both_wrong_count = 0
    for q in sorted(shared_questions):
        n = selected_new[q]
        o = selected_old[q]
        new_score = n.answer_correctness
        old_score = o.answer_correctness
        # 新旧都无分
        if new_score is None and old_score is None:
            both_wrong_count += 1
            continue
        # 任意一个无分跳过
        if new_score is None or old_score is None:
            continue
        delta = new_score - old_score
        if new_score < 0.3 and old_score < 0.3:
            both_wrong_count += 1
        # 每行数据增加trace_id
        row = {
            "trace_id": n.trace_id,
            "user_input": q,
            "score_delta": delta,
            "new_answer_correctness": new_score,
            "old_answer_correctness": old_score,
            "new_retrieved_contexts": n.retrieved_contexts,
            "old_retrieved_contexts": o.retrieved_contexts,
            "new_reference_contexts": n.reference_contexts,
            "old_reference_contexts": o.reference_contexts,
            "new_response": n.response,
            "old_response": o.response,
            "new_reference": n.reference,
            "old_reference": o.reference,
        }
        if delta > delta_threshold:
            increase_rows.append(row)
            if old_score < 0.3:
                up_old_low_count += 1
        elif delta < -delta_threshold:
            decrease_rows.append(row)
            if old_score >= 0.3 and new_score < 0.3:
                down_drop_to_low_count += 1
    increase_rows.sort(key=lambda r: float(r["score_delta"]), reverse=True)
    decrease_rows.sort(key=lambda r: float(r["score_delta"]))
    return increase_rows, decrease_rows, up_old_low_count, down_drop_to_low_count, both_wrong_count


def _write_change_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False, encoding="utf-8-sig")


def _write_error_count_csv(
    low_score_count: int,
    up_score_delta_count: int,
    down_score_delta_count: int,
    both_wrong_count: int,
    old_run_label: str,
    delta_threshold: float,
    output_dir: Path
) -> None:
    stats_data = {
        "统计维度": [
            "低分错题集总数",
            f"对比{old_run_label}得分上升（差值>{delta_threshold:g}）",
            f"对比{old_run_label}得分下降（差值< -{delta_threshold:g}）",
            f"对比{old_run_label}两次都未答对"
        ],
        "数量": [
            low_score_count,
            up_score_delta_count,
            down_score_delta_count,
            both_wrong_count
        ]
    }
    output_file = output_dir / f"对比{old_run_label}错题变化数量.csv"
    pd.DataFrame(stats_data).to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"[OK] 错题变化统计: {output_file}")


def _map_old_datasets(new_datasets: list[Path], old_datasets: list[Path]) -> dict[str, Path | None]:
    old_by_name = {p.name: p for p in old_datasets}
    mapped: dict[str, Path | None] = {}
    for new_ds in new_datasets:
        mapped[new_ds.name] = old_by_name.get(new_ds.name)
    if len(new_datasets) == 1 and len(old_datasets) == 1:
        mapped[new_datasets[0].name] = old_datasets[0]
    return mapped


def _resolve_run_dir(root_dir: Path, run_ref: str) -> Path:
    ref = str(run_ref).strip()
    if not ref:
        raise ValueError("run 参数不能为空")
    p = Path(ref)
    if p.is_absolute():
        return p.resolve()
    rel_resolved = p.resolve()
    if rel_resolved.exists():
        return rel_resolved
    return (root_dir / p).resolve()


def analyze_runs(
    *,
    root_dir: Path,
    new_run_ref: str,
    old_run_ref: str | None,
    delta_threshold: float = 0.3,
) -> None:
    new_run_dir = _resolve_run_dir(root_dir, new_run_ref)
    new_datasets = _discover_dataset_dirs(new_run_dir)
    if not new_datasets:
        raise FileNotFoundError(f"new run 下未发现测试集目录: {new_run_dir}")

    # ========== 单轮分析分支：不传 old-run-id 时走这里 ==========
    if old_run_ref is None or old_run_ref.strip() == "":
        print("===== 单轮错题分析模式（无历史版本对比） =====")
        for new_ds in new_datasets:
            print(f"\n[DATASET] {new_ds.name}")
            new_scores_dir = _find_scores_dir(new_ds)
            out_dir = _analysis_dir(new_ds, new_scores_dir)
            try:
                selected_new = _load_selected_mixed_scores(new_scores_dir)
            except FileNotFoundError:
                print(f"[WARN] new run 缺少混合评分文件，跳过: {new_scores_dir}")
                continue
            low_score_count = sum(
                1 for r in selected_new.values()
                if r.answer_correctness is not None and r.answer_correctness < 0.3
            )
            low_score_csv = out_dir / "低分错题集_单轮.csv"
            _write_low_score_csv(selected_new, {}, low_score_csv)
            print(f"[OK] 单轮低分错题集输出至: {low_score_csv}")
            print(f"[STAT] 本轮总题目数={len(selected_new)}, 低分错题数量={low_score_count}")
            # 新增：输出单轮独立统计表格
            single_stats_data = {
                "统计维度": [
                    "本轮全部题目总数",
                        "低分错题（分数<0.3）数量"
                ],
                "数量": [
                    len(selected_new),
                    low_score_count
                ]
            }
            single_stat_csv = out_dir / "单轮错题统计.csv"
            pd.DataFrame(single_stats_data).to_csv(single_stat_csv, index=False, encoding="utf-8-sig")
            print(f"[OK] 单轮错题统计文件: {single_stat_csv}")
        return

    # ========== 以下是原有两轮对比逻辑，完全不变 ==========
    old_run_dir = _resolve_run_dir(root_dir, old_run_ref)
    old_run_label = old_run_dir.name
    old_datasets = _discover_dataset_dirs(old_run_dir)
    if not old_datasets:
        raise FileNotFoundError(f"old run 下未发现测试集目录: {old_run_dir}")
    old_mapping = _map_old_datasets(new_datasets, old_datasets)

    for new_ds in new_datasets:
        print(f"\n[DATASET] {new_ds.name}")
        old_ds = old_mapping.get(new_ds.name)
        if old_ds is None:
            print(f"[WARN] old run 中未找到同名测试集，跳过对比: {new_ds.name}")
            continue
        new_scores_dir = _find_scores_dir(new_ds)
        old_scores_dir = _find_scores_dir(old_ds)
        out_dir = _analysis_dir(new_ds, new_scores_dir)
        try:
            selected_new = _load_selected_mixed_scores(new_scores_dir)
        except FileNotFoundError:
            print(f"[WARN] new run 缺少混合评分文件，跳过: {new_scores_dir}")
            continue
        try:
            selected_old = _load_selected_mixed_scores(old_scores_dir)
        except FileNotFoundError:
            print(f"[WARN] old run 缺少混合评分文件，跳过: {old_scores_dir}")
            continue
        low_score_count = sum(
            1 for r in selected_new.values()
            if r.answer_correctness is not None and r.answer_correctness < 0.3
        )
        low_score_csv = out_dir / "低分错题集.csv"
        _write_low_score_csv(selected_new, selected_old, low_score_csv)
        up_rows, down_rows, up_old_low_count, down_drop_to_low_count, both_wrong_count = _build_change_rows(
            selected_new,
            selected_old,
            delta_threshold=delta_threshold,
        )
        up_csv = out_dir / f"对比{old_run_label}得分上升.csv"
        down_csv = out_dir / f"对比{old_run_label}得分下降.csv"
        _write_change_csv(up_rows, up_csv)
        _write_change_csv(down_rows, down_csv)
        _write_error_count_csv(
            low_score_count=low_score_count,
            up_score_delta_count=len(up_rows),
            down_score_delta_count=len(down_rows),
            both_wrong_count=both_wrong_count,
            old_run_label=old_run_label,
            delta_threshold=delta_threshold,
            output_dir=out_dir
        )
        print(f"[OK] 低分错题集: {low_score_csv}")
        print(f"[OK] 得分上升题集: {up_csv}")
        print(f"[OK] 得分下降题集: {down_csv}")
        print(
            "[STAT] new_questions=%s, old_questions=%s, overlap=%s, low_score=%s, up=%s, down=%s, up_old_low=%s, down_drop_to_low=%s, both_wrong=%s"
            % (
                len(selected_new),
                len(selected_old),
                len(set(selected_new.keys()) & set(selected_old.keys())),
                low_score_count,
                len(up_rows),
                len(down_rows),
                up_old_low_count,
                down_drop_to_low_count,
                both_wrong_count
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="筛选低分错题与跨回归大幅波动题（基于混合评分文件）"
    )
    parser.add_argument(
        "--new-run-id",
        required=True,
        help="本次回归目录名，或相对/绝对路径",
    )
    # 已修改：required=False，默认None
    parser.add_argument(
        "--old-run-id",
        required=False,
        default=None,
        help="上次回归目录名，或相对/绝对路径；不传则仅分析当前单轮低分错题，不做新旧对比",
    )
    parser.add_argument(
        "--root-dir",
        default=str(Path("outputs") / "回归测试"),
        help="回归测试根目录（默认 outputs/回归测试）",
    )
    parser.add_argument(
        "--delta-threshold",
        type=float,
        default=0.3,
        help="分数变化阈值（默认 0.3）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    analyze_runs(
        root_dir=Path(args.root_dir).resolve(),
        new_run_ref=str(args.new_run_id).strip(),
        old_run_ref=args.old_run_id,  # 不强制转str，保留None
        delta_threshold=float(args.delta_threshold),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())