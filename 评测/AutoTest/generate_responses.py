#!/usr/bin/env python
"""
Generate LLM responses for rows in a CSV.

Reads a CSV with columns:
  - user_input: the question
  - retrieved_contexts: list-like string or JSON array of context passages
Optionally existing column:
  - response: will be filled only if empty unless --overwrite set

Supported providers: openai (GPT-5 placeholder), deepseek.

Example usage:
  python generate_responses.py --input test/testset_XIO_response.csv --provider deepseek --model deepseek-chat --limit 50

If an API key is missing, the script will insert a placeholder response instead of failing.
"""
from __future__ import annotations
import os
import json
import time
import argparse
import math
import ast
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
import requests
import re

logger = logging.getLogger("csv_llm_gen")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

DEFAULT_PROMPT_TEMPLATE = (
    "You are a helpful AI assistant. Use the provided contexts to answer the question.\n"
    "If the answer is not contained in the contexts, say you are unsure.\n\n"
    "Answer in Chinese.\n\n"
    "Contexts:\n{contexts}\n\nQuestion: {question}\n\nAnswer:"
)

# VIKNOW_MINIMALIST_PROMPT_TEMPLATE = (
#     "作为RAG问答助理，请严格根据以下内容来回答用户的问题，直接给出结论和引用。\n"
#     "Contexts:\n{contexts}\n\n"
#     "请严格根据以上内容，回答以下问题："
#     "{question}\n"
#     "## 思考指导（内部思考，不要输出\n\n请按照以下步骤进行思考，但不要在最终答案中展示这些步骤：\n\n1. **信息分析**：仔细分析所有文本片段、图片和视频片段，提取关键信息\n2. **信息整合**：将不同模态的信息进行关联分析，确定哪些信息直接回答用户问题\n3. **答案构建**：基于整合的信息构建答案框架，确保准确、完整、简洁\n\n## 回答要求\n- **核心要求**：在确保回答了问题中的所有要点的基础上，直接给出最精简的必要内容，仅包含**结论**和**依据引用**。如果上下文中不包含答案，请明确说明信息不足，不得使用外部或记忆中的知识。严格引述专有名词，不要翻译或改写。\n- **引用规范**:\n  - 文本: `[textref:N]`（N为文本片段编号，从1开始）\n  - 图片: `[imageref:N]`（N为图片编号，从1开始）\n  - 视频: `[videoref:N:S-E]`（N为视频片段编号，从1开始，S为开始时间——注意，这是相对于片段开始时间的偏移，不是在完整视频中的位置——E为结束时间，S和E的单位为秒，E必须大于S，E必须小于引用的片段长度）\n - **格式**: 结论先行，然后是相关的引用。\n\n## 回答示例\n✅ 正确示例：\n\"系统通过编码图像实现操作[textref:1]，并利用特定算法生成回应[videoref:1:12-15][videoref:2:7-19]。\"\n\"长颈羚的主要食物是嫩树叶、叶芽和花朵[videoref:1:3-30]。\"\n\n请直接给出回答：\n=== 回答格式规范（结构化输出）===\n请使用中文 Markdown，按以下结构尽可能简洁地组织答案：结论、证据与出处。"
# )

class LLMProvider:
    def __init__(self, model: str, temperature: float = 0.2, max_retries: int = 3, timeout: int = 120):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout

    def chat(self, prompt: str) -> str:
        raise NotImplementedError

    @staticmethod
    def _backoff_sleep(attempt: int):
        time.sleep(min(2 ** attempt, 8))

class OpenAIProvider(LLMProvider):
    """OpenAI-compatible Chat Completions provider (GPT-5 placeholder)."""
    BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/responses")

    def __init__(self, model: str = "gpt-5-mini", **kwargs):
        super().__init__(model, **kwargs)
        self.model = model or "gpt-5-mini"
        self.api_key = os.getenv("OPENAI_API_KEY", "")

    def chat(self, prompt: str) -> str:
        if not self.api_key:
            return "[OPENAI_API_KEY missing]"  # graceful fallback
        payload = {
            "model": self.model,
            "input": prompt,
            "reasoning": { "effort": "low" }
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(self.BASE_URL, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503):
                    logger.warning(f"OpenAI server error {resp.status_code}: {resp.text}")
                    self._backoff_sleep(attempt)
                    continue
                if resp.status_code != 200:
                    logger.error(f"OpenAI error {resp.status_code}: {resp.text}")
                    return f"[error {resp.status_code}]"
                data = resp.json()
                return data.get("output", [{},{}])[1].get("content",[{}])[0].get("text", "") or "[empty response]"
            except requests.RequestException as e:
                logger.warning(f"OpenAI request failed attempt {attempt+1}: {e}")
                self._backoff_sleep(attempt)
        return "[request failed after retries]"

class DeepSeekProvider(LLMProvider):
    BASE_URL = "https://api.siliconflow.cn/v1/chat/completions"
    def __init__(self, model: str = "Pro/deepseek-ai/DeepSeek-V3", **kwargs):
        super().__init__(model, **kwargs)
        self.model = model or "Pro/deepseek-ai/DeepSeek-V3"
        self.api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("SILICONFLOW_API_KEY", "")

    def chat(self, prompt: str) -> str:
        if not self.api_key:
            return "[DEEPSEEK_API_KEY missing]"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(self.BASE_URL, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503):
                    logger.warning(f"DeepSeek server error {resp.status_code}: {resp.text}")
                    self._backoff_sleep(attempt)
                    continue
                if resp.status_code != 200:
                    logger.error(f"DeepSeek error {resp.status_code}: {resp.text}")
                    return f"[error {resp.status_code}]"
                data = resp.json()
                return data.get("choices", [{}])[0].get("message", {}).get("content", "") or "[empty response]"
            except requests.RequestException as e:
                logger.warning(f"DeepSeek request failed attempt {attempt+1}: {e}")
                self._backoff_sleep(attempt)
        return "[request failed after retries]"



PROVIDER_MAP = {
    'openai': OpenAIProvider,
    'gpt-5': OpenAIProvider,  # alias
    'deepseek': DeepSeekProvider,
}

def parse_contexts(raw: Any) -> List[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [str(r) for r in raw if r]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith('[') and s.endswith(']'):
            try:
                data = ast.literal_eval(s)
                if isinstance(data, list):
                    return [str(r) for r in data if r]
            except Exception:
                pass
            try:
                data = json.loads(s)
                if isinstance(data, list):
                    return [str(r) for r in data if r]
            except Exception:
                pass
        # fallback: treat as single context chunk
        return [s]
    return [str(raw)]

def build_prompt(question: str, contexts: List[str], template: str = DEFAULT_PROMPT_TEMPLATE, max_contexts: int = 10, max_chars: int =50000) -> str:
    ctxs = contexts[:]
    # Truncate overly long contexts
    processed = []
    total = 0
    for i, c in enumerate(ctxs, start=1):
        c_trim = c.replace('\n', ' ').strip()
        if total + len(c_trim) > max_chars:
            remaining = max_chars - total
            if remaining <= 50:  # don't add tiny tail
                break
            c_trim = c_trim[:remaining] + '...'
        processed.append(f"{i}. {c_trim}")
        total += len(c_trim)
        if total >= max_chars:
            break
    contexts_block = '\n'.join(processed) if processed else '(no context provided)'
    return template.format(contexts=contexts_block, question=question.strip())

from concurrent.futures import ThreadPoolExecutor, as_completed

def generate_responses(
    df: pd.DataFrame,
    provider: LLMProvider,
    overwrite: bool = False,
    limit: Optional[int] = None,
    max_workers: int = 16,
    **prompt_kwargs,
) -> pd.DataFrame:
    if 'user_input' not in df.columns:
        raise ValueError("CSV must contain 'user_input' column")
    if 'retrieved_contexts' not in df.columns:
        logger.warning("CSV missing 'retrieved_contexts' column; proceeding with empty contexts.")

    # Ensure response column exists
    if 'response' not in df.columns:
        df['response'] = ''

    # Build worklist
    work_indices = []
    for idx, row in df.iterrows():
        existing_resp = str(row.get('response', '')).strip()
        if existing_resp and not overwrite:
            continue
        work_indices.append(idx)
        if limit is not None and len(work_indices) >= limit:
            break

    def _do_one(idx: int) -> tuple[int, str]:
        row = df.loc[idx]
        question = str(row['user_input'])
        contexts = parse_contexts(row.get('retrieved_contexts'))
        prompt = build_prompt(question, contexts, **prompt_kwargs)
        answer = provider.chat(prompt)
        # Remove any reference markers like [1], [2], etc.
        answer = re.sub(r'(\[.*\])', '', answer)
        return idx, answer

    processed = 0
    if not work_indices:
        logger.info("No rows to process (responses already present or limit=0).")
        return df

    max_workers = max(1, int(max_workers))
    logger.info(f"Submitting {len(work_indices)} rows with max_workers={max_workers}...")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_do_one, idx) for idx in work_indices]
        for fut in as_completed(futures):
            try:
                idx, answer = fut.result()
                df.at[idx, 'response'] = answer
                processed += 1
                if processed % 10 == 0:
                    logger.info(f"Processed {processed}/{len(work_indices)} rows...")
            except Exception as e:
                logger.exception(f"Worker failed: {e}")

    logger.info(f"Finished. Generated answers for {processed} rows.")
    return df

def save_df(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, encoding='utf-8')
    logger.info(f"Saved updated CSV to {path}")


def main():
    parser = argparse.ArgumentParser(description="Fill CSV responses using an LLM provider.")
    parser.add_argument('--input', required=True, help='Path to input CSV.')
    parser.add_argument('--output', help='Path to output CSV (default: overwrite input).')
    parser.add_argument('--provider', choices=list(PROVIDER_MAP.keys()), required=True, help='LLM provider key.')
    parser.add_argument('--model', help='Model name for provider (defaults vary).')
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--max-retries', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=120)
    parser.add_argument('--max-workers', type=int, default=16)
    parser.add_argument('--max-contexts', type=int, default=10)
    parser.add_argument('--max-chars', type=int, default=50000)
    parser.add_argument('--limit', type=int, help='Process at most N rows.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing non-empty responses.', default=True)
    parser.add_argument('--prompt-template', help='Custom prompt template with {contexts} and {question}.')

    args = parser.parse_args()

    df = pd.read_csv(args.input, encoding='utf-8')

    provider_cls = PROVIDER_MAP[args.provider]
    model = args.model
    provider = provider_cls(model=model, temperature=args.temperature, max_retries=args.max_retries, timeout=args.timeout)

    updated = generate_responses(
        df,
        provider,
        overwrite=args.overwrite,
        limit=args.limit,
        max_workers=args.max_workers,
        template=args.prompt_template or DEFAULT_PROMPT_TEMPLATE,
        max_contexts=args.max_contexts,
        max_chars=args.max_chars,
    )

    out_path = args.output or args.input
    save_df(updated, out_path)

if __name__ == '__main__':
    main()
