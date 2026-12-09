import pandas as pd
import os
import re
import argparse
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
import warnings
warnings.filterwarnings('ignore')

SCORE_DELTA_THRESHOLD = 0.3
MIXED_FILE_PAT = re.compile(r"^混合\d+\.csv$", re.IGNORECASE)
FIXED_QUESTION_COL = "user_input"
FIXED_SCORE_COL = "answer_correctness"
ANSWER_CORRECTNESS_MODE_COL_PAT = re.compile(r"^answer_correctness\(mode=.+\)$")
# 通用正则：提取核心名称 + 单跳/多跳（忽略后缀）
CORE_NAME_PAT = re.compile(r"(.+?)(单跳|多跳)", re.IGNORECASE)
# 可配置：scores目录的关键词（支持多关键词，如["scores", "得分目录"]）
SCORES_DIR_KEYWORDS = ["scores"]

def sort_version_dirs(version_list):
    """
    优先按6位日期数字（如260123）排序，兼容：
    - 回归测试260123、扩1数据集260203（6位日期）
    - 回归测试v1、扩数据集2（纯数字/版本号）
    - 无数字的纯文本目录
    """
    def extract_sort_key(version):
        # 步骤1：提取所有数字组
        num_parts = re.findall(r'\d+', version)
        # 步骤2：优先找6位数字（日期）
        date_6digit = None
        for num in num_parts:
            if len(num) == 6:
                date_6digit = int(num)
                break
        # 步骤3：构建排序键（优先级：6位日期 > 所有数字组 > 文本）
        if date_6digit is not None:
            # 有6位日期：优先按日期排，文本作为次要键
            return (date_6digit, version.lower())
        else:
            # 无6位日期：按数字组（转int）+ 文本排序
            num_tuple = tuple(int(n) for n in num_parts) if num_parts else ()
            return (num_tuple, version.lower())
    
    return sorted(version_list, key=extract_sort_key)

def calculate_final_score(scores):
    valid_scores = [float(s) for s in scores if pd.notna(s)]
    if not valid_scores:
        return None
    if len(valid_scores) == 1:
        return round(valid_scores[0], 4)
    
    max_s, min_s = max(valid_scores), min(valid_scores)
    if max_s - min_s < SCORE_DELTA_THRESHOLD:
        return round(sum(valid_scores)/len(valid_scores), 4)
    
    mean = sum(valid_scores)/len(valid_scores)
    above = [s for s in valid_scores if s > mean]
    below = [s for s in valid_scores if s < mean]
    
    filtered = below if len(above) < len(below) else above
    if len(above) == len(below):
        dist_above = sum(abs(s-mean) for s in above)
        dist_below = sum(abs(s-mean) for s in below)
        filtered = above if dist_above < dist_below else below
    
    return round(sum(filtered)/len(filtered) if len(filtered)>1 else mean, 4)

def _resolve_answer_correctness_column(df):
    """Use the populated answer-correctness column, including mode-specific names."""
    if FIXED_SCORE_COL in df.columns:
        base_scores = pd.to_numeric(df[FIXED_SCORE_COL], errors="coerce")
        if base_scores.notna().any():
            return FIXED_SCORE_COL

    mode_columns = [
        column
        for column in df.columns
        if ANSWER_CORRECTNESS_MODE_COL_PAT.fullmatch(str(column))
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]
    if not mode_columns:
        return FIXED_SCORE_COL if FIXED_SCORE_COL in df.columns else None

    # Keep the historical answer-correctness series when both modes are present.
    conclusion_column = "answer_correctness(mode=conclusion)"
    if conclusion_column in mode_columns:
        return conclusion_column

    score_points_column = "answer_correctness(mode=score_points)"
    if score_points_column in mode_columns:
        return score_points_column
    return mode_columns[0]


def load_mixed_csv(csv_path):
    print(f"      [读取] {os.path.basename(csv_path)}")
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
    except:
        print(f"        ❌ CSV读取失败（编码/路径错误）")
        return None
    
    score_column = _resolve_answer_correctness_column(df)
    if FIXED_QUESTION_COL not in df.columns or score_column is None:
        print(
            f"        ❌ 缺失评分列：必须包含[{FIXED_QUESTION_COL}, "
            f"{FIXED_SCORE_COL} 或 answer_correctness(mode=...)]"
        )
        return None
    
    df = df[[FIXED_QUESTION_COL, score_column]].copy()
    df.rename(columns={score_column: FIXED_SCORE_COL}, inplace=True)
    df[FIXED_QUESTION_COL] = df[FIXED_QUESTION_COL].astype(str) \
        .str.strip() \
        .str.replace(r'\s+', '', regex=True) \
        .str.replace('，', ',') \
        .str.replace('。', '.') \
        .str.replace('？', '?')
    df[FIXED_QUESTION_COL] = df[FIXED_QUESTION_COL].astype(str).str.strip()
    df = df[df[FIXED_QUESTION_COL] != ""]
    df[FIXED_SCORE_COL] = pd.to_numeric(df[FIXED_SCORE_COL], errors="coerce")
    df = df.dropna(subset=[FIXED_SCORE_COL])
    
    df.rename(columns={
        FIXED_QUESTION_COL: "question",
        FIXED_SCORE_COL: "score"
    }, inplace=True)
    
    print(f"        ✅ 有效数据：{len(df)} 条")
    return df

def find_mixed_csvs_recursive(scores_root):
    """
    递归查找scores目录下所有符合规则的混合CSV文件
    :param scores_root: scores目录根路径
    :return: 符合规则的CSV文件路径列表
    """
    mixed_csvs = []
    # 递归遍历所有子目录
    for root, _, files in os.walk(scores_root):
        for file in files:
            # 仅匹配 混合\d+.csv 格式的文件（忽略大小写）
            if MIXED_FILE_PAT.match(file):
                mixed_csvs.append(os.path.join(root, file))
    return mixed_csvs

def find_all_scores_dirs(base_dir):
    """
    递归查找base_dir下所有名为scores（或匹配关键词）的目录
    :param base_dir: 根目录
    :return: 所有scores目录的路径列表
    """
    scores_dirs = []
    for root, dirs, _ in os.walk(base_dir):
        for dir_name in dirs:
            # 匹配关键词（忽略大小写）
            if any(keyword.lower() == dir_name.lower() for keyword in SCORES_DIR_KEYWORDS):
                scores_path = os.path.join(root, dir_name)
                scores_dirs.append(scores_path)
                print(f"    🔍 找到scores目录：{scores_path}")
    return scores_dirs

def process_summary(regression_root, output_excel, scores_keywords=None):
    """
    处理回归测试汇总
    :param regression_root: 回归测试根目录
    :param output_excel: 输出Excel路径
    :param scores_keywords: scores目录关键词列表，如 ["scores", "得分目录"]，默认使用全局SCORES_DIR_KEYWORDS
    """
    # 如果传入了scores_keywords，则更新全局变量
    if scores_keywords is not None:
        global SCORES_DIR_KEYWORDS
        SCORES_DIR_KEYWORDS = scores_keywords
    
    if not os.path.exists(regression_root):
        print(f"❌ 回归根目录不存在：{regression_root}")
        return False
    
    data_store = {}
    regression_root = os.path.abspath(regression_root)
    output_excel = os.path.abspath(output_excel)

    regression_dirs = sort_version_dirs([d for d in os.listdir(regression_root) if os.path.isdir(os.path.join(regression_root, d))])
    if not regression_dirs:
        print("❌ 回归根目录下无任何子目录")
        return False

    print("="*80)
    print("          回归得分汇总（完整版本兼容）          ")
    print("="*80)
    print(f"📁 回归根目录：{regression_root}")
    print(f"📊 输出Excel：{output_excel}")
    print(f"🔍 固定列名：问题[{FIXED_QUESTION_COL}] | 得分[{FIXED_SCORE_COL}]")
    print("="*80)

    for reg_dir in regression_dirs:
        reg_path = os.path.join(regression_root, reg_dir)
        reg_version = reg_dir
        print(f"\n📅 处理回归版本：{reg_version}")

        if os.path.isdir(os.path.join(reg_path, "evaluation_data", "scores")):
            # Current pipeline layout: each first-level directory is a dataset,
            # with its score files under evaluation_data/scores.
            testset_dirs = [reg_path]
        else:
            # Backward-compatible layout: testsets are nested below the run.
            testset_dirs = [
                os.path.join(reg_path, name)
                for name in os.listdir(reg_path)
                if os.path.isdir(os.path.join(reg_path, name))
            ]

        for ts_path in testset_dirs:
            ts_dir = os.path.basename(ts_path)
            
            # 通用正则提取核心名称+单跳/多跳，忽略后缀
            match = CORE_NAME_PAT.search(ts_dir)
            ts_name = match.group(1).strip() + match.group(2) if match else ts_dir
            print(f"  📁 处理测试集：{ts_name}")

            if ts_name not in data_store:
                data_store[ts_name] = {
                    "version_questions": {},
                    "all_questions": [],
                    "scores": {},
                    "modify_dates": {}
                }
            ts_data = data_store[ts_name]

            # 核心修改1：递归查找ts_path下所有scores目录（不再限制evaluation_data父级）
            all_scores_dirs = find_all_scores_dirs(ts_path)
            if not all_scores_dirs:
                print(f"    ⚠️  未找到任何scores目录，跳过")
                ts_data["version_questions"][reg_version] = []
                ts_data["scores"][reg_version] = {}
                continue

            # 核心修改2：遍历所有找到的scores目录，收集混合CSV
            all_mixed_csvs = []
            for scores_dir in all_scores_dirs:
                mixed_csvs = find_mixed_csvs_recursive(scores_dir)
                all_mixed_csvs.extend(mixed_csvs)
            
            if not all_mixed_csvs:
                print(f"    ⚠️  所有scores目录下无混合CSV，跳过")
                ts_data["version_questions"][reg_version] = []
                ts_data["scores"][reg_version] = {}
                continue
            # 打印找到的CSV文件路径（便于调试）
            print(f"    🔍 累计找到混合CSV：{[os.path.basename(p) for p in all_mixed_csvs]}")

            version_questions = []
            version_scores = {}
            for csv_f_path in all_mixed_csvs:
                df = load_mixed_csv(csv_f_path)
                if df is None:
                    continue
                for _, row in df.iterrows():
                    q = row["question"]
                    s = row["score"]
                    if q not in version_questions:
                        version_questions.append(q)
                    if q not in version_scores:
                        version_scores[q] = [s]
                    else:
                        version_scores[q].append(s)

            final_version_scores = {}
            for q, scores in version_scores.items():
                final_score = calculate_final_score(scores)
                if final_score is not None:
                    final_version_scores[q] = final_score

            ts_data["version_questions"][reg_version] = version_questions
            ts_data["scores"][reg_version] = final_version_scores

            for q in version_questions:
                if q not in ts_data["all_questions"]:
                    ts_data["all_questions"].append(q)
                if q not in ts_data["modify_dates"]:
                    ts_data["modify_dates"][q] = reg_version

    if not data_store:
        print("\n❌ 无有效数据可汇总")
        return False

    wb = Workbook()
    wb.remove(wb.active)

    for ts_name, ts_data in data_store.items():
        sheet_name = ts_name[:31]
        ws = wb.create_sheet(title=sheet_name)

        sorted_versions = sort_version_dirs(ts_data["version_questions"].keys())
        headers = ["问题内容"] + sorted_versions
        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
            cell.alignment = Alignment(horizontal="center")

        row_idx = 2
        for q in ts_data["all_questions"]:
            last_version = sorted_versions[-1] if sorted_versions else ""
            is_deleted = last_version and q not in ts_data["version_questions"].get(last_version, [])
            
            if is_deleted:
                print(f"  🗑️  测试集[{ts_name}]：删除问题「{q[:20]}...」（最后版本已移除）")
                continue

            ws.cell(row=row_idx, column=1, value=q).alignment = Alignment(wrap_text=True)
            q_modify_date = ts_data["modify_dates"].get(q)

            for col_idx, version in enumerate(sorted_versions, 2):
                if q_modify_date and version < q_modify_date:
                    ws.cell(row=row_idx, column=col_idx, value=None)
                elif q not in ts_data["version_questions"].get(version, []):
                    ws.cell(row=row_idx, column=col_idx, value=None)
                else:
                    score = ts_data["scores"][version].get(q)
                    ws.cell(row=row_idx, column=col_idx, value=score).alignment = Alignment(horizontal="center")

            row_idx += 1

        ws.column_dimensions["A"].width = 65
        for col in range(2, len(headers)+1):
            ws.column_dimensions[chr(64+col)].width = 15

    try:
        os.makedirs(os.path.dirname(output_excel), exist_ok=True)
        wb.save(output_excel)
        print(f"\n🎉 汇总完成！")
        print(f"📁 文件路径：{output_excel}")
        print(f"📋 包含测试集：{list(data_store.keys())}")
        print("="*80)
        return True
    except Exception as e:
        print(f"❌ 保存失败：{str(e)}")
        return False

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regression-root", type=str, required=True, help="回归测试根目录（必填）")
    parser.add_argument("--output-excel", type=str, required=True, help="输出Excel路径（必填）")
    # 可选：通过命令行指定scores目录关键词，进一步提升灵活性
    parser.add_argument("--scores-keywords", type=str, default="scores", 
                        help="scores目录关键词（多个用逗号分隔，如：scores,得分目录）")
    return parser.parse_args()

def main():
    args = parse_args()
    # 解析命令行传入的scores关键词
    global SCORES_DIR_KEYWORDS
    SCORES_DIR_KEYWORDS = [k.strip() for k in args.scores_keywords.split(",") if k.strip()]
    success = process_summary(args.regression_root, args.output_excel)
    return 0 if success else 1

if __name__ == "__main__":
    raise SystemExit(main())
