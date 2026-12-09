"""Shared model selection for Stage 3 evaluators."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVALUATION_MODEL = "Pro/deepseek-ai/DeepSeek-V3.2"
DEFAULT_MEDIA_EVALUATION_MODEL = "Qwen/Qwen3.6-35B-A3B"
EVALUATION_LLM_BASE_URL = "https://api.siliconflow.cn/v1/"
DEFAULT_EVALUATION_MAX_TOKENS = 8192
DEEPSEEK_V41_FLASH_MAX_TOKENS = 32768

load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_evaluation_model() -> str:
    return os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_EVALUATION_MODEL


def get_evaluation_llm_config() -> dict[str, str | int | float]:
    model = get_evaluation_model()
    model_name = model.rsplit("/", 1)[-1].casefold()
    default_max_tokens = (
        DEEPSEEK_V41_FLASH_MAX_TOKENS
        if model_name == "deepseek-v4.1-flash"
        else DEFAULT_EVALUATION_MAX_TOKENS
    )
    return {
        "model": model,
        "base_url": EVALUATION_LLM_BASE_URL,
        "temperature": 0.1,
        "max_tokens": int(os.getenv("EVALUATION_MAX_TOKENS", str(default_max_tokens))),
        "top_p": 0.7,
    }


def get_evaluation_metadata() -> dict[str, object]:
    return {
        "judge_llm": get_evaluation_llm_config(),
        "embedding_model": os.getenv(
            "VIKNOW_EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B"
        ),
        "embedding_base_url": os.getenv(
            "EMBEDDING_BASE_URL", "http://ai.qingxiang.tech:8601/v1"
        ),
    }
