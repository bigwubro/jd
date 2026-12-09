import os
import time
import random
import requests
import argparse
import pandas as pd
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
try:
    from regression_checkpoint import (
        SampleCheckpoint,
        checkpoint_path,
        fingerprint,
        write_dataframe_atomic,
    )
except ImportError:  # Support imports as scripts.batch_test_siliconflow_qa in local tools.
    from scripts.regression_checkpoint import (
        SampleCheckpoint,
        checkpoint_path,
        fingerprint,
        write_dataframe_atomic,
    )

# --------------------------
# 0. 脚本内配置（按需修改）
# --------------------------
# 三种文本问答模式（按需选择任意组合）：
# - question_only: 仅问题内容
# - question_with_context: 问题内容+上下文
# - question_with_context_and_prompt: 问题内容+上下文+提示词
# --------------------------
SELECTED_MODES = [
    "question_only",
    # "question_with_context",
    "question_with_context_and_prompt",
]


CONTEXT_ITEM_DELIMITER = "|||"
MAX_WORKERS = 10  # 并发线程数

# OUTPUT_DIR = r"D:\keysight测试集问答对\扩充测试数据集\keysight扩充多跳\多跳扩充2"
# OUTPUT_PREFIX = "多跳扩2"

# 模型简称映射
MODEL_SHORTNAMES = {
    "Qwen/Qwen3-VL-30B-A3B-Instruct": "qwen",
    "deepseek-ai/DeepSeek-V3.2": "ds"
}

# 上下文列简称映射
CONTEXT_SHORTNAMES = {
    "reference_contexts": "ref",
    "retrieved_contexts": "ret"
}

# --------------------------
# 1. 环境初始化与 API Key 验证
# --------------------------
load_dotenv()
API_KEY = os.getenv("SILICONFLOW_API_KEY")
if not API_KEY:
    print("❌ 未读取到 API Key！检查 .env 文件：SILICONFLOW_API_KEY=sk-xxx")
    exit()
print(f"✅ API Key 读取成功：{API_KEY[:6]}...{API_KEY[-6:]}")

API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_QWEN = "Qwen/Qwen3-VL-30B-A3B-Instruct"
MODEL_DS = "deepseek-ai/DeepSeek-V3.2"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

PROMPT_WITH_CONTEXT = """
作为RAG问答助理，请根据以上提供的上下文回答以下问题：
{query}

请按照以下步骤进行思考，但不要在最终答案中展示这些步骤：

1. **信息分析**：仔细分析上下文内容，提取关键信息
2. **信息整合**：将上下文信息与问题进行关联分析
3. **答案构建**：基于整合的信息构建答案框架

## 回答要求
- 直接给出最精简的必要内容，仅包含**结论**
- 如果上下文中不包含答案，请明确说明信息不足
- 不得使用外部知识，严格基于上下文
""".strip()

ADDITIONAL_PROMPT = """
额外指导原则：
- 优先从提供的上下文中寻找答案
- 如果上下文信息不足以完全回答问题，请指出缺失的部分
- 保持答案与上下文内容的一致性
""".strip()

# --------------------------
# 2. 工具函数
# --------------------------
def _split_context_field(value: str, delimiter: str):
    value = (value or "").strip()
    if not value:
        return []
    if delimiter in value:
        parts = [p.strip() for p in value.split(delimiter)]
        return [p for p in parts if p]
    return [value]

def build_context_items(text_context: str, delimiter: str = CONTEXT_ITEM_DELIMITER):
    """构建有序的复数上下文列表，每段上下文仅含文本"""
    text_parts = _split_context_field(text_context, delimiter)
    if not text_parts:
        return []
    return [{"text": part.strip()} for part in text_parts]

def build_messages(question, context_items, mode):
    user_content = []

    if mode == "question_only":
        user_content.append({"type": "text", "text": question.strip()})
    elif mode in ("question_with_context", "question_with_context_and_prompt"):
        if not context_items:
            user_content.append({"type": "text", "text": question.strip()})
            return [{"role": "user", "content": user_content}]

        user_content.append({"type": "text", "text": "以下为上下文（按顺序编号）："})
        for i, item in enumerate(context_items, start=1):
            item_text = (item.get("text") or "").strip()
            user_content.append({"type": "text", "text": f"[上下文{i}]\n{item_text}" if item_text else f"[上下文{i}]\n（无文本）"})

        if mode == "question_with_context":
            user_content.append({"type": "text", "text": f"问题：\n{question.strip()}"})
        else:
            prompt_text = PROMPT_WITH_CONTEXT.format(query=question.strip())
            prompt_text += "\n\n" + ADDITIONAL_PROMPT
            user_content.append({"type": "text", "text": prompt_text})

    return [{"role": "user", "content": user_content}]

TEXT_MODE_SPECS = {
    "question_only": {"name": "仅问题内容", "requires_context": False},
    "question_with_context": {"name": "问题内容+上下文", "requires_context": True},
    "question_with_context_and_prompt": {"name": "问题内容+上下文+提示词", "requires_context": True},
}

def get_selected_text_modes(mode_ids=None):
    source_modes = mode_ids if mode_ids is not None else SELECTED_MODES
    seen = set()
    selected = []
    for mode_id in source_modes:
        if mode_id in seen:
            continue
        seen.add(mode_id)
        if mode_id not in TEXT_MODE_SPECS:
            raise ValueError(f"不支持的模式：{mode_id}")
        selected.append(mode_id)
    if not selected:
        raise ValueError("SELECTED_MODES 为空")
    return selected

def call_siliconflow_api(messages, model_name, max_retries=3):
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 2048,
        "stream": False,
        "presence_penalty": 1.2,
    }
    for attempt in range(max_retries + 1):
        try:
            r = requests.post(
                API_URL,
                headers=HEADERS,
                json=payload,
                timeout=30  # 添加超时
            )

            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]

            elif r.status_code == 429:
                # 限流：使用 Retry-After 或指数退避
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else (2 ** attempt) + random.uniform(0, 1)
                print(f"⏳ 429 限流，{wait:.1f}秒后重试（第{attempt+1}次）")
                time.sleep(wait)
                continue

            elif r.status_code >= 500:
                # 服务器错误，重试
                print(f"⚠️ 服务器错误 {r.status_code}，{r.text}，{2**attempt}秒后重试")
                time.sleep((2 ** attempt) + random.uniform(0, 1))
                continue

            else:
                # 4xx 客户端错误（如 400 模型不存在），不再重试
                print(f"❌ 客户端错误 {r.status_code}: {r.text}")
                return ""               # 改为返回空

        except requests.exceptions.Timeout:
            print(f"⏰ 请求超时，重试（第{attempt+1}次）")
            time.sleep((2 ** attempt) + random.uniform(0, 1))
        except requests.exceptions.ConnectionError:
            print(f"🔌 连接错误，重试（第{attempt+1}次）")
            time.sleep((2 ** attempt) + random.uniform(0, 1))
        except Exception as e:
            print(f"💥 未知异常: {e}，重试（第{attempt+1}次）")
            time.sleep((2 ** attempt) + random.uniform(0, 1))

    # 所有重试都失败
    return ""


def process_single_question(args, model_name, context_col, max_task_retries=2, selected_modes=None):
    idx, row = args
    results = []

    question_id = idx + 1
    question = str(row["user_input"]).strip()
    text_ctx = str(row.get(context_col, "")).strip() if context_col else ""
    correct = str(row.get("reference", "")).strip()

    if not question:
        print(f"❌ 第 {question_id} 条问题内容为空，跳过")
        return results

    context_items = build_context_items(text_ctx, delimiter=CONTEXT_ITEM_DELIMITER)
    if "question_only" in get_selected_text_modes(selected_modes):
        print(f"问题 {question_id}：{question[:80]}... | question_only（仅问题输入）")
    else:
        print(f"问题 {question_id}：{question[:80]}... | 上下文段数：{len(context_items)}")

    test_modes = []
    for mode_id in get_selected_text_modes(selected_modes):
        spec = TEXT_MODE_SPECS[mode_id]
        if spec["requires_context"] and not context_items:
            print(f"⏭️ 跳过模式（缺少上下文）：{spec['name']}")
            continue
        test_modes.append({"mode": mode_id, "name": spec["name"]})

    if not test_modes:
        print(f"⚠️ 问题 {question_id} 没有可执行的模式")
        return results

    def is_failure_answer(ans: str):
        if not isinstance(ans, str):
            return True
        low = ans.strip().lower()
        if not low:                        # 空答案视为失败
            return True
        return low.startswith("❌") or "错误" in low or "失败" in low or "客户端错误" in low

    for mode_info in test_modes:
        mode = mode_info["mode"]
        name = mode_info["name"]
        print(f"\n📝 执行：问题 {question_id} - {name}")

        msgs = build_messages(question=question, context_items=context_items, mode=mode)
        attempt = 0
        answer = None
        while attempt <= max_task_retries:
            # 内部 call_siliconflow_api 已有重试（max_retries 参数），这里可再做任务级重试
            answer = call_siliconflow_api(msgs, model_name, max_retries=3)
            if not is_failure_answer(answer):
                break
            attempt += 1
            wait = (2 ** attempt) + random.uniform(0, 1)
            print(f"⚠️ 回答不合格或失败，重试第 {attempt} 次，等待 {wait:.1f}s")
            time.sleep(wait)

        if is_failure_answer(answer):
            print(f"❌ 模式 {name} 在多个尝试后仍失败，记录失败信息")
            answer = ""          # 最终输出空值
        else:
            print(f"✅ 获得回答（尝试次数 {attempt+1}）")

        result_data = {
            "问题ID": question_id,
            "测试模式ID": mode,
            "测试方式": name,
            "执行次数": attempt + 1,
            "问题": question,
            "使用上下文": "有" if context_items else "无",
            "模型回答": answer,
            "正确答案": correct,
            "测试时间": time.strftime("%Y-%m-%d %H:%M:%S"),
            "模型名称": model_name,
            "上下文列名": context_col or ""
        }
        results.append(result_data)

    return results

def write_results_by_mode(all_results, output_dir, output_prefix, model_name, context_col):
    if not all_results:
        print("⚠️ 没有生成任何结果")
        return

    os.makedirs(output_dir, exist_ok=True)
    df_all = pd.DataFrame(all_results)

    for mode_id, group in df_all.groupby("测试模式ID", sort=False):
        model_short = MODEL_SHORTNAMES.get(model_name, model_name.replace("/", "_").replace("-", "_"))
        if mode_id == "question_only":
            output_csv = os.path.join(output_dir, f"{output_prefix}__{mode_id}__{model_short}.csv")
        elif context_col:
            context_short = CONTEXT_SHORTNAMES.get(context_col, context_col.replace("_", ""))
            output_csv = os.path.join(output_dir, f"{output_prefix}__{mode_id}__{model_short}_{context_short}.csv")
        else:
            output_csv = os.path.join(output_dir, f"{output_prefix}__{mode_id}__{model_short}.csv")
        
        group = group.sort_values(by=["问题ID", "测试方式", "执行次数"])
        rename_map = {"问题": "user_input", "模型回答": "response", "正确答案": "reference"}
        group_to_save = group.rename(columns=rename_map)

        # question_only 保持独立输出格式：
        # 文件名固定为 xxx__question_only__qwen.csv，
        # 但字段结构仍保持标准测试结果格式，方便后续评测和汇总。
        if mode_id == "question_only":
            question_only_columns = [
                "问题ID",
                "测试模式ID",
                "测试方式",
                "执行次数",
                "user_input",
                "使用上下文",
                "response",
                "reference",
                "测试时间",
                "模型名称",
            ]
            for col in question_only_columns:
                if col not in group_to_save.columns:
                    group_to_save[col] = ""
            # 预留评分字段，stage3 会覆盖/补充实际评分结果
            if "answer_correctness" not in group_to_save.columns:
                group_to_save["answer_correctness"] = ""
            group_to_save = group_to_save[question_only_columns + ["answer_correctness"]]

        write_dataframe_atomic(group_to_save, output_csv)
        mode_name = TEXT_MODE_SPECS.get(mode_id, {}).get("name", mode_id)
        print(f"✅ 已输出：{mode_name} -> {output_csv}")

def run_all_tests(
    csv_path,
    model_name,
    context_col,
    output_dir,
    output_prefix,
    max_workers=None,
    task_retries=2,
    selected_modes=None,
    checkpoint_scope="",
):
    # 如果未传入 max_workers，则使用全局默认值
    if max_workers is None:
        max_workers = MAX_WORKERS
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ 读取 CSV 失败：{e}")
        return

    # ...existing validation code...

    tasks = [(idx, row) for idx, row in df.iterrows()]
    checkpoint = SampleCheckpoint(
        checkpoint_path(
            Path(output_dir),
            f"stage2_{checkpoint_scope}_{output_prefix}_{model_name}_{context_col or 'no_context'}",
        ),
        {
            idx: fingerprint(
                {
                    "row": row.to_dict(),
                    "model_name": model_name,
                    "context_col": context_col,
                    "api_key_fingerprint": fingerprint(API_KEY),
                    "selected_modes": get_selected_text_modes(selected_modes),
                    "task_retries": task_retries,
                }
            )
            for idx, row in tasks
        },
    )

    all_results = []
    completed_results = checkpoint.completed_results()
    for result in completed_results.values():
        all_results.extend(result)
    if all_results:
        write_results_by_mode(
            all_results, output_dir, output_prefix, model_name, context_col
        )
    pending_tasks = [task for task in tasks if task[0] not in completed_results]
    if completed_results:
        print(
            f"⏭️ 恢复检查点：跳过 {len(completed_results)} 条已成功样本，"
            f"继续处理 {len(pending_tasks)} 条"
        )
    checkpoint.mark_running([idx for idx, _ in pending_tasks])

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(
                process_single_question,
                task,
                model_name,
                context_col,
                task_retries,
                selected_modes,
            ): task
            for task in pending_tasks
        }
        for future in as_completed(future_to_task):
            task_idx, _ = future_to_task[future]
            try:
                result = future.result()
                raw_question = df.at[task_idx, "user_input"]
                is_blank_question = pd.isna(raw_question) or not str(raw_question).strip()
                eligible_modes = [
                    mode
                    for mode in get_selected_text_modes(selected_modes)
                    if not TEXT_MODE_SPECS[mode]["requires_context"]
                    or bool(build_context_items(
                        str(df.at[task_idx, context_col]).strip()
                        if context_col and pd.notna(df.at[task_idx, context_col])
                        else ""
                    ))
                ]
                result_modes = {item.get("测试模式ID") for item in result}
                succeeded = (
                    is_blank_question
                    or (
                        result_modes == set(eligible_modes)
                        and all(str(item.get("模型回答", "")).strip() for item in result)
                    )
                )
                checkpoint.record(
                    task_idx,
                    "success" if succeeded else "failed",
                    result,
                )
                all_results.extend(result)
                write_results_by_mode(
                    all_results, output_dir, output_prefix, model_name, context_col
                )
            except Exception as e:
                print(f"❌ 处理任务时出错: {e}")
                checkpoint.record(task_idx, "failed", [])

    write_results_by_mode(all_results, output_dir, output_prefix, model_name, context_col)
    print(f"\n🎉 批量测试结束！共生成 {len(all_results)} 条结果")

def parse_args():
    p = argparse.ArgumentParser(description="硅基流动API批量测试问答")
    p.add_argument("--input", required=True, help="输入 CSV 文件路径")
    p.add_argument("--output-dir", required=True, help="输出目录")
    p.add_argument("--prefix", default="run", help="输出文件前缀")
    p.add_argument(
        "--combos",
        default="qwen_ref",
        help="逗号分隔的组合: qwen_ref, ds_ret, ds_ref 或 all"
    )
    p.add_argument("--max-workers", type=int, default=8, help="最大并发数")
    p.add_argument("--task-retries", type=int, default=2, help="每个问题的重试次数（任务级）")
    p.add_argument(
        "--selected-modes",
        default=None,
        help=(
            "逗号分隔的模式列表，覆盖脚本内 SELECTED_MODES。"
            "可选: question_only,question_with_context,question_with_context_and_prompt"
        ),
    )
    return p.parse_args()

def run_for_combo(combo, args, selected_modes):
    # 映射到你的实际 model_name 和 context_col
    mapping = {
        "qwen_ref": {"model_name": MODEL_QWEN, "context_col": "reference_contexts"},
        "ds_ret":  {"model_name": MODEL_DS,   "context_col": "retrieved_contexts"},
        "ds_ref":  {"model_name": MODEL_DS,   "context_col": "reference_contexts"},
    }
    cfg = mapping.get(combo)
    if not cfg:
        print(f"⚠️ 未知 combo: {combo}")
        return

    print(f"▶ 运行组合: {combo} | 模型: {cfg['model_name']} | 上下文列: {cfg['context_col']}")

    try:
        csv_columns = pd.read_csv(args.input, nrows=0).columns.tolist()
    except Exception as e:
        print(f"❌ 读取输入 CSV 头部失败：{e}")
        return

    requires_context = any(
        TEXT_MODE_SPECS.get(mode, {}).get("requires_context", False)
        for mode in selected_modes
    )
    if requires_context and cfg["context_col"] not in csv_columns:
        print(
            f"⚠️ 组合 {combo} 需要列 '{cfg['context_col']}'，但输入 CSV 中不存在。"
            " 请检查 Stage2 输入是否为包含检索/引用上下文的 Stage1 输出文件。"
        )
        return
    if not requires_context and cfg["context_col"] not in csv_columns:
        print(
            f"⚠️ 输入 CSV 中缺少列 '{cfg['context_col']}'，但当前只运行无需上下文的模式，已继续执行。"
        )
        cfg = {**cfg, "context_col": None}

    run_all_tests(
        csv_path=args.input,
        model_name=cfg["model_name"],
        context_col=cfg["context_col"],
        output_dir=args.output_dir,
        output_prefix=args.prefix,
        max_workers=args.max_workers,
        task_retries=args.task_retries,
        selected_modes=selected_modes,
        checkpoint_scope=combo,
    )

if __name__ == "__main__":
    args = parse_args()

    if args.selected_modes is None or not str(args.selected_modes).strip():
        args._selected_modes_list = list(SELECTED_MODES)
    else:
        modes = [m.strip() for m in str(args.selected_modes).split(",") if m.strip()]
        # Validate early
        get_selected_text_modes(modes)
        args._selected_modes_list = modes
    
    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)

    # === 新的 combos 解析逻辑（带去重和校验）===
    if args.combos == "all":
        combos = ["qwen_ref", "ds_ret", "ds_ref"]
    else:
        # 去重并保留顺序
        seen = set()
        combos = []
        for x in args.combos.split(","):
            x = x.strip()
            if x and x not in seen:
                seen.add(x)
                combos.append(x)

    # 校验有效性
    valid_combos = {"qwen_ref", "ds_ret", "ds_ref"}
    invalid = [c for c in combos if c not in valid_combos]
    if invalid:
        print(f"❌ 错误：未知的组合 {invalid}。有效组合为: {list(valid_combos)}")
        exit(1)
    # === 解析结束 ===

    print(f"🚀 开始批量测试 | 输入: {args.input} | 输出目录: {args.output_dir}")
    print(f"📋 原始组合配置: {combos}\n")
    print(f"🧩 原始模式配置: {args._selected_modes_list}\n")

    # question_only：只跑 qwen，只输入 user_input
    if "question_only" in args._selected_modes_list:
        print("\n====== 执行 question_only（单模型） ======")
        run_for_combo("qwen_ref", args, ["question_only"])

    # 上下文模式：跑三个组合
    context_modes = [m for m in args._selected_modes_list if m != "question_only"]
    if context_modes:
        print("\n====== 执行 context 模式（三组合） ======")
        for combo in ["qwen_ref", "ds_ret", "ds_ref"]:
            run_for_combo(combo, args, context_modes)
