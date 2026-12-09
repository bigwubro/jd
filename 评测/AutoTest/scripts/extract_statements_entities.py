#!/usr/bin/env python
"""Extract factual statements + entities from text chunks.

Input
- A list of text chunks (each chunk is a string).

Output
- A CSV where each row corresponds to one extracted row for a chunk.
    The first row for each chunk_id is a short summary (<=50 Chinese chars)
    stored in the `statement` column, followed by factual statements.

This script intentionally uses RAGAS' `PydanticPrompt` to enforce structured outputs.

CLI usage (recommended)
- Prepare a JSON file that contains a list of strings, e.g. chunks.json:
  ["chunk 1 text...", "chunk 2 text..."]

- Run:
  python extract_statements_entities.py --input-json chunks.json --output-csv out.csv

Environment variables (optional)
- OPENAI_API_KEY      : API key
- OPENAI_BASE_URL     : base url, e.g. https://api.openai.com/v1
- OPENAI_MODEL        : model name, e.g. gpt-4o-mini

If you're using SiliconFlow / DeepSeek (as in evaluate.py), you can set:
- OPENAI_BASE_URL=https://api.siliconflow.cn/v1
- OPENAI_MODEL=Pro/deepseek-ai/DeepSeek-V3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import pandas as pd
from loguru import logger
from pydantic import BaseModel, Field

from ragas.prompt import PydanticPrompt
from ragas.run_config import RunConfig
from ragas.llms.base import LangchainLLMWrapper

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore

try:
    # Prefer chat model for better instruction following
    from langchain_openai import ChatOpenAI
except Exception as e:  # pragma: no cover
    ChatOpenAI = None  # type: ignore


# ---------------------------------------------------------------------------
# Input configuration
# ---------------------------------------------------------------------------
# Hardcode the doc_id list here (as requested). The script will iterate in order
# and assign GLOBAL chunk_id values by offsetting each document's local chunk
# indices. This guarantees unique chunk_id across documents.
DOC_ID_LIST: list[str] = [
    "202601140928261377995f",
    "2026011409282658899f9b",
    "20260114092826018f6fa0",
    "2026011409282578398a00",
]


def load_doc_filenames_from_nexus(*, doc_ids: list[str]) -> dict[str, str]:
    """Load original filenames for doc_ids from the Nexus database.

    Connection config is the same as Postgres chunk DB except the database name
    comes from env var `NEXUS_DATABASE`.

    In Nexus DB, `knowledgebase_file` (or legacy misspelled `knowledbase_file`) table:
    - `id` matches doc_id
    - `fileName` contains original filename
    """
    if not doc_ids:
        return {}

    try:
        import psycopg2  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "psycopg2 is required for Nexus DB lookup. Install it via 'pip install psycopg2-binary'."
        ) from e

    host = _get_env_required("POSTGRES_HOST")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    user = _get_env_required("POSTGRES_USER")
    password = _get_env_required("POSTGRES_PASSWORD")
    nexus_database = _get_env_required("NEXUS_DATABASE")

    conn = psycopg2.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname=nexus_database,
        connect_timeout=30,
    )

    def _query_in_clause(cur, *, table: str, col: str) -> list[tuple[Any, Any]]:
        placeholders = ",".join(["%s"] * len(doc_ids))
        sql = f'SELECT id, {col} FROM {table} WHERE id IN ({placeholders})'
        cur.execute(sql, list(doc_ids))
        return cur.fetchall()

    try:
        with conn.cursor() as cur:
            # Be defensive about table/column naming and quoting.
            candidates: list[tuple[str, str]] = [
                ("knowledgebase_file", '"fileName"'),
                ("knowledbase_file", '"fileName"'),
                ("knowledgebase_file", "filename"),
                ("knowledbase_file", "filename"),
            ]

            rows: list[tuple[Any, Any]] = []
            last_err: Optional[Exception] = None
            for table, col in candidates:
                try:
                    rows = _query_in_clause(cur, table=table, col=col)
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    conn.rollback()
                    continue

            if last_err is not None:
                raise RuntimeError(
                    "Failed to query Nexus DB for doc_id -> fileName mapping. "
                    "Please check NEXUS_DATABASE, table name, and column name."
                ) from last_err

        out: dict[str, str] = {}
        for doc_id_value, filename_value in rows:
            if doc_id_value is None:
                continue
            doc_id_str = str(doc_id_value)
            if filename_value is None:
                continue
            filename_str = str(filename_value).strip()
            if not filename_str:
                continue
            out[doc_id_str] = filename_str

        return out
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _load_dotenv_file(path: str, *, override: bool = False) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    - Ignores blank lines and lines starting with '#'.
    - Supports values optionally wrapped in single/double quotes.
    - By default does NOT override existing environment variables.
    """
    try:
        p = pathlib.Path(path)
        if not p.exists() or not p.is_file():
            return

        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue

            if (
                len(value) >= 2
                and ((value[0] == value[-1] == '"') or (value[0] == value[-1] == "'"))
            ):
                value = value[1:-1]

            if not override and key in os.environ and os.environ[key] != "":
                continue
            os.environ[key] = value
    except Exception as e:
        logger.warning(f"Failed to load .env file '{path}': {e}")


def _load_dotenv_near_script(*, override: bool = False) -> None:
    """Load a .env from the script directory or its parent directories.

    This repo sometimes places scripts under `scripts/` while `.env` lives in the project
    root (one level above). We search a few parent directories to keep UX simple.
    """
    try:
        start = pathlib.Path(__file__).resolve().parent
    except Exception:
        start = pathlib.Path.cwd()

    for p in [start, start.parent, start.parent.parent]:
        dotenv_path = p / ".env"
        if dotenv_path.exists() and dotenv_path.is_file():
            _load_dotenv_file(str(dotenv_path), override=override)
            return


def _get_env_required(name: str) -> str:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        raise RuntimeError(f"Missing required env var: {name}")
    return str(value)


def _load_chunks_with_global_ids_from_postgres(
    *,
    doc_ids: list[str],
    limit_per_doc: Optional[int] = None,
    doc_id_to_filename: Optional[dict[str, str]] = None,
) -> list[tuple[int, str, str]]:
    """Load chunks for multiple doc_ids and assign global chunk_id offsets."""

    all_items: list[tuple[int, str, str]] = []
    offset = 0

    for doc_id in doc_ids:
        doc_id_str = str(doc_id)
        chunks = load_chunks_from_postgres(doc_id=doc_id_str, limit=limit_per_doc)
        logger.info(f"Loaded {len(chunks)} chunks from Postgres for doc_id={doc_id}")

        file_name = ""
        if doc_id_to_filename is not None:
            file_name = str(doc_id_to_filename.get(doc_id_str, "") or "")
        if not file_name:
            logger.warning(f"No fileName found in Nexus for doc_id={doc_id_str}")

        for local_idx, chunk_text in enumerate(chunks):
            all_items.append((offset + local_idx, chunk_text, file_name))
        offset += len(chunks)

    return all_items  # type: ignore[return-value]


def load_chunks_from_postgres(
    *,
    doc_id: str,
    limit: Optional[int] = None,
) -> list[str]:
    """Load chunk texts from Postgres by filtering `lightrag_doc_chunks.full_doc_id`.

    Reads DB connection info from env (typically loaded from `.env`):
    - POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DATABASE

    Each row's `content` column is expected to be JSON (json/jsonb/text). We parse it and
    extract the inner field `content` (the actual chunk text).
    """
    try:
        import psycopg2  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "psycopg2 is required for Postgres input. Install it via 'pip install psycopg2-binary'."
        ) from e

    host = _get_env_required("POSTGRES_HOST")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    user = _get_env_required("POSTGRES_USER")
    password = _get_env_required("POSTGRES_PASSWORD")
    database = _get_env_required("POSTGRES_DATABASE")

    conn = psycopg2.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname=database,
        connect_timeout=30,
    )


    try:
        with conn.cursor() as cur:
            # Prefer ordering by the table's `order` column if present.
            base_sql = (
                "SELECT content FROM lightrag_doc_chunks WHERE full_doc_id = %s"
            )
            params: list[Any] = [doc_id]

            sql_candidates = [
                base_sql + ' ORDER BY "order" ASC',
                base_sql,
            ]

            rows: list[tuple[Any]] = []
            last_err: Optional[Exception] = None
            for sql in sql_candidates:
                try:
                    if limit is not None:
                        sql_try = sql + " LIMIT %s"
                        cur.execute(sql_try, params + [int(limit)])
                    else:
                        cur.execute(sql, params)
                    rows = cur.fetchall()
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    conn.rollback()
                    continue
            if last_err is not None:
                raise last_err

        chunks: list[str] = []
        for (content_value,) in rows:
            payload: Any = content_value

            # jsonb may come as dict already; text comes as str.
            if isinstance(payload, (bytes, bytearray)):
                payload = payload.decode("utf-8", errors="ignore")

            if isinstance(payload, str):
                s = payload.strip()
                if not s:
                    continue
                try:
                    payload = json.loads(s)
                except Exception:
                    # Fallback: treat it as plain chunk text
                    chunks.append(s)
                    continue

            if isinstance(payload, dict):
                chunk_text = payload.get("content")
                if isinstance(chunk_text, str) and chunk_text.strip():
                    chunks.append(chunk_text)
                continue

        return chunks
    finally:
        try:
            conn.close()
        except Exception:
            pass


class ChunkFactExtractionInput(BaseModel):
    chunk: str = Field(description="The text chunk to analyze")
    file_name: str = Field(
        default="",
        description="Original document filename for this chunk; may be empty",
    )


class StatementWithEntities(BaseModel):
    statement: str = Field(description="A single atomic factual statement")
    entities: List[str] = Field(
        default_factory=list,
        description="List of key entities mentioned in the statement",
    )


class ChunkFactExtractionOutput(BaseModel):
    summary: str = Field(
        default="",
        description="该文本块的整体摘要（中文，50字以内）",
    )
    items: List[StatementWithEntities] = Field(
        default_factory=list,
        description="Extracted factual statements and their entities",
    )


class ChunkFactExtractionPrompt(PydanticPrompt[ChunkFactExtractionInput, ChunkFactExtractionOutput]):
    instruction = (
        """
        你是一个信息抽取助手。请按照以下步骤处理输入的文本块：

        0.**额外上下文**：输入中可能包含 `file_name`（原始文件名）。它用于帮助你识别本文档的主体（例如设备型号/产品系列），尤其适用于图表解析导致正文缺少主体的情况。
        你可以利用 `file_name` 进行共指消解和补全主体。
        
        1.**事实提取**：给定一段文本，抽取其中所有的事实性陈述。
        一个事实性陈述应该包含了一个或多个实体，描述了这些实体的属性或者关系。
        对于原文中的结构化信息（例如：列举的项目、表格等），将每个项目/表格的一整行作为单独的陈述进行抽取。
        对于带有格式的文本（例如：加粗、斜体、角标等），忽略格式，仅关注文本内容。
        对于简单的事实，保留原文；对于复杂的事实，对原文进行拆解以获得简短的事实。
        使用上下文消解共指，避免使用代词（例如：他/她/它/他们/其/this/that/it）。
        ***尽可能给出明确的主体信息!***例如事实的主体是仪器设备等产品，要求使用完整的型号/名称。
        特别的，如果文本块中没有明确的主体信息，但 `file_name` 提供了相关线索，请使用 `file_name` 补全主体。
        
        2.**实体提取**：对于每个事实性陈述，输出该陈述中提到的关键实体列表。
        对于设备型号、产品名称、技术术语等专有名词，确保它们被正确识别为实体。特别的，当设备型号并列出现时，确保每个型号都作为单独的实体进行提取。
        如果没有明确的实体，返回空列表。

        3.**摘要**：基于文本块的完整内容，生成一个整体摘要，要求：
        - 中文输出
        - 50字以内
        - 尽量包含明确主体（必要时可用 `file_name` 补全）
        
        ## 生成内容要求
        事实与实体请全部用中文输出。
        仅使用文本中支持的信息。
        Format the outputs in JSON.
        只输出原始JSON，不要使用Markdown代码块（例如不要用```json包裹）。
        """
    )
    input_model = ChunkFactExtractionInput
    output_model = ChunkFactExtractionOutput
    examples = [
        (
            ChunkFactExtractionInput(
                chunk=(
                    "16442B 测试夹具也可与 B2900B/BL 系列精密仪器一起使用。\n16442B 测试夹具具备 6 个三轴连接器和 6 个 BNC 同轴连接器，用于与B2900B/BL 系列精密仪器连接。\n16442B 的三轴连接器支持高达 { } ^ { 2 0 0 \vee } 和 1 A DC 的电压。\n它与 B2901/10BL、B2901/02/11/12B 和 B2961/62B 兼容。16442B 随附以下附件：• 空白聚四氟乙烯板\n• 28 引脚双列封装 （DIP） 插座模块\n• 0.075 寸通用插座模块\n• 0.5 寸通用插座模块\n• 微型香蕉转针插头电缆，黑色（4 个）、红色（4 个）、蓝色（4 个）\n• 插针插头到插针插头电缆，黑色（3 个）、红色（3 个）、蓝色（3 个）\n• 微型香蕉到微型夹子电缆，黑色（3 个）、红色（3 个）、蓝色（3 个） –微型香蕉到微型香蕉，黑色（3 个）、红色（3 个）、蓝色（3 个） – 连接引脚组 （10 个）\n• 配件盒这些附件使 16442B 测试夹具能够支持广泛的测量应用。\n注：有关详细信息，请参阅 Keysight 16442B 测试夹具用户指南。"
                ),
                file_name="E4990A 阻抗分析仪 (20 Hz 至 10_20_30_50_120 MHz) 手册",
            ),
            ChunkFactExtractionOutput(
                summary="介绍E4990A阻抗分析仪使用16442B测试夹具的连接器规格、兼容机型与随附附件。",
                items=[
                    StatementWithEntities(
                        statement="16442B测试夹具也可与B2900B/BL系列精密仪器一起使用。",
                        entities=["16442B", "测试夹具", "B2900B", "B2900BL"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具具备6个三轴连接器和6个BNC同轴连接器，用于与B2900B/BL系列精密仪器连接。",
                        entities=["16442B", "测试夹具", "三轴连接器", "BNC同轴连接器", "B2900B", "B2900BL"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的三轴连接器支持高达200V和1A的直流电压。",
                        entities=["16442B", "测试夹具", "三轴连接器"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具与B2901/10BL、B2901/02/11/12B和B2961/62B兼容。",
                        entities=["16442B", "测试夹具", "B2901BL", "B2910BL", "B2901B", "B2902B", "B2911B", "B2912B", "B2961B", "B2962B"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有空白聚四氟乙烯板",
                        entities=["16442B", "测试夹具", "附件", "空白聚四氟乙烯板"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有28引脚双列封装（DIP）插座模块",
                        entities=["16442B", "测试夹具", "附件", "双列封装插座模块"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有0.075寸通用插座模块",
                        entities=["16442B", "测试夹具", "附件", "通用插座模块"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有0.5寸通用插座模块",
                        entities=["16442B", "测试夹具", "附件", "通用插座模块"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有12个微型香蕉转插针电缆，分别为黑色（4个）、红色（4个）、蓝色（4个）",
                        entities=["16442B", "测试夹具", "附件", "微型香蕉转插针电缆"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有9个插针到插针电缆，分别为黑色（3个）、红色（3个）、蓝色（3个）",
                        entities=["16442B", "测试夹具", "附件", "插针到插针电缆"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有9个微型香蕉到微型夹子电缆，分别为黑色（3个）、红色（3个）、蓝色（3个）",
                        entities=["16442B", "测试夹具", "附件", "微型香蕉到微型夹子电缆"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有9个微型香蕉到微型香蕉电缆，分别为黑色（3个）、红色（3个）、蓝色（3个）",
                        entities=["16442B", "测试夹具", "附件", "微型香蕉到微型香蕉电缆"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有连接引脚组（10个）",
                        entities=["16442B", "测试夹具", "附件", "连接引脚组"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件有配件盒",
                        entities=["16442B", "测试夹具", "附件", "配件盒"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的附件使其能够支持广泛的测量应用。",
                        entities=["16442B", "测试夹具", "附件"],
                    ),
                    StatementWithEntities(
                        statement="16442B测试夹具的详细信息请参阅Keysight 16442B测试夹具用户指南。",
                        entities=["16442B", "测试夹具", "Keysight", "用户指南"],
                    ),
                ]
            ),
        ),
        (
            ChunkFactExtractionInput(
                chunk=(
                    """
PVD,Wet-Plating,Spray compare
| | PVD | PLATING | SPRAY |
| :--- | :--- | :--- | :--- |
| COST | Medium | High | Low |
| Sample Leadtime (Hard Tooling) | 30 Days | 45 Days | 30 Days |
| Yield Rate | 80% | 70% | 85% |
| Manufacturing Lead-Time | 10 days | 15 days | 8 days |
                    """
                ),
                file_name="一般_PVD制程简介",
            ),
            ChunkFactExtractionOutput(
                summary="对比PVD、电镀与喷涂的成本、交期、良率与制造周期。",
                items=[
                    StatementWithEntities(
                        statement="PVD成本为中等，电镀成本为高，喷涂成本为低。",
                        entities=["成本", "PVD", "电镀", "喷涂"],
                    ),
                    StatementWithEntities(
                        statement="硬模打样交期：PVD为30天，电镀为45天，喷涂为30天。",
                        entities=["PVD", "电镀", "喷涂", "打样交期", "硬模"],
                    ),
                    StatementWithEntities(
                        statement="良率：PVD为80%，电镀为70%，喷涂为85%。",
                        entities=["PVD", "电镀", "喷涂", "良率"],
                    ),
                    StatementWithEntities(
                        statement="制造周期：PVD为10天，电镀为15天，喷涂为8天。",
                        entities=["PVD", "电镀", "喷涂", "制造周期"],
                    ),
                ]
            ),
        )
    ]


def _build_default_llm(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
):
    if ChatOpenAI is None:
        raise RuntimeError(
            "langchain_openai is not available. Please install it (or install ragas extras)."
        )

    api_key = api_key or os.getenv("OPENAI_API_KEY")
    base_url = base_url or os.getenv("OPENAI_BASE_URL")
    model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"

    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in your environment before running."
        )

    # ChatOpenAI uses base_url as provided (OpenAI-compatible).
    # IMPORTANT: Wrap with RAGAS' LangchainLLMWrapper so PydanticPrompt can:
    # - extract JSON from markdown/code-fences
    # - invoke fix_output_format retry chain
    base_llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.0,
        max_tokens=8192,
    )

    # RunConfig controls API-level retries/timeouts used by the wrapper.
    run_config = RunConfig(max_retries=2, timeout=300)
    return LangchainLLMWrapper(base_llm, run_config=run_config)


@dataclass
class ExtractConfig:
    max_concurrency: int = 16
    chunk_char_limit: int = 50000
    output_format_retries: int = 2


def _truncate_chunk(text: str, limit: int) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s
    return s[:limit] + "..."


async def extract_statements_entities_async(
    chunks: List[str],
    llm: Any,
    config: Optional[ExtractConfig] = None,
) -> pd.DataFrame:
    """Extract statements/entities for each chunk; returns a row-per-statement DataFrame."""
    config = config or ExtractConfig()
    prompt = ChunkFactExtractionPrompt()

    semaphore = asyncio.Semaphore(max(1, int(config.max_concurrency)))

    async def _one(chunk_id: int, chunk: str) -> list[dict[str, Any]]:
        chunk_text = _truncate_chunk(chunk, config.chunk_char_limit)
        if not chunk_text:
            return []

        async with semaphore:
            try:
                out = await prompt.generate(
                    llm=llm,
                    data=ChunkFactExtractionInput(chunk=chunk_text, file_name=""),
                    retries_left=max(0, int(config.output_format_retries)),
                )
            except Exception as e:
                # Avoid huge tracebacks in normal runs; the format retry chain should handle most issues.
                logger.warning(f"Chunk {chunk_id}: extraction failed after retries: {e}")
                return []

        rows: list[dict[str, Any]] = []
        first_row_for_chunk = True
        summary = (getattr(out, "summary", "") or "").strip()

        # Put summary into the first row's statement for easier human reading.
        if summary:
            rows.append(
                {
                    "chunk_id": int(chunk_id),
                    "statement": f"摘要：{summary}",
                    "entities": json.dumps([], ensure_ascii=False),
                    "context": chunk_text,
                    "filename": "",
                }
            )
            first_row_for_chunk = False

        for item in (out.items or []):
            statement = (item.statement or "").strip()
            if not statement:
                continue
            entities = [str(x).strip() for x in (item.entities or []) if str(x).strip()]
            rows.append(
                {
                    "chunk_id": int(chunk_id),
                    "statement": statement,
                    "entities": json.dumps(entities, ensure_ascii=False),
                    # Only keep context on the first row for each chunk_id to reduce file size.
                    "context": chunk_text if first_row_for_chunk else "",
                    # Same rule as context: only on first row per chunk.
                    "filename": "" if not first_row_for_chunk else "",
                }
            )
            first_row_for_chunk = False
        return rows

    task_list = [asyncio.create_task(_one(i, c)) for i, c in enumerate(chunks)]

    all_rows: list[dict[str, Any]] = []
    pbar = None
    if tqdm is not None:
        pbar = tqdm(total=len(task_list), desc="Extract chunks", unit="chunk")
    try:
        for fut in asyncio.as_completed(task_list):
            rows = await fut
            all_rows.extend(rows)
            if pbar is not None:
                pbar.update(1)
    finally:
        if pbar is not None:
            pbar.close()

    df = pd.DataFrame(all_rows, columns=["chunk_id", "statement", "entities", "context", "filename"])
    if not df.empty and "chunk_id" in df.columns:
        df = df.sort_values(["chunk_id"], kind="mergesort").reset_index(drop=True)
    return df


async def extract_statements_entities_with_ids_async(
    items: list[tuple[int, str, str]],
    llm: Any,
    config: Optional[ExtractConfig] = None,
) -> pd.DataFrame:
    """Extract statements/entities for provided (chunk_id, chunk_text) items."""
    config = config or ExtractConfig()
    prompt = ChunkFactExtractionPrompt()

    semaphore = asyncio.Semaphore(max(1, int(config.max_concurrency)))

    async def _one(chunk_id: int, chunk: str, file_name: str) -> list[dict[str, Any]]:
        chunk_text = _truncate_chunk(chunk, config.chunk_char_limit)
        if not chunk_text:
            return []

        async with semaphore:
            try:
                out = await prompt.generate(
                    llm=llm,
                    data=ChunkFactExtractionInput(chunk=chunk_text, file_name=file_name or ""),
                    retries_left=max(0, int(config.output_format_retries)),
                )
            except Exception as e:
                logger.warning(f"Chunk {chunk_id}: extraction failed after retries: {e}")
                return []

        rows: list[dict[str, Any]] = []
        first_row_for_chunk = True
        summary = (getattr(out, "summary", "") or "").strip()

        if summary:
            rows.append(
                {
                    "chunk_id": int(chunk_id),
                    "statement": f"【摘要】{summary}",
                    "entities": json.dumps([], ensure_ascii=False),
                    "context": chunk_text,
                    "filename": (file_name or ""),
                }
            )
            first_row_for_chunk = False

        for item in (out.items or []):
            statement = (item.statement or "").strip()
            if not statement:
                continue
            entities = [str(x).strip() for x in (item.entities or []) if str(x).strip()]
            rows.append(
                {
                    "chunk_id": int(chunk_id),
                    "statement": statement,
                    "entities": json.dumps(entities, ensure_ascii=False),
                    "context": chunk_text if first_row_for_chunk else "",
                    "filename": (file_name or "") if first_row_for_chunk else "",
                }
            )
            first_row_for_chunk = False
        return rows

    task_list = [
        asyncio.create_task(_one(chunk_id, chunk_text, file_name))
        for chunk_id, chunk_text, file_name in items
    ]

    all_rows: list[dict[str, Any]] = []
    pbar = None
    if tqdm is not None:
        pbar = tqdm(total=len(task_list), desc="Extract chunks", unit="chunk")
    try:
        for fut in asyncio.as_completed(task_list):
            rows = await fut
            all_rows.extend(rows)
            if pbar is not None:
                pbar.update(1)
    finally:
        if pbar is not None:
            pbar.close()

    df = pd.DataFrame(all_rows, columns=["chunk_id", "statement", "entities", "context", "filename"])
    if not df.empty and "chunk_id" in df.columns:
        df = df.sort_values(["chunk_id"], kind="mergesort").reset_index(drop=True)
    return df


def extract_statements_entities(
    chunks: List[str],
    llm: Any,
    config: Optional[ExtractConfig] = None,
) -> pd.DataFrame:
    """Sync wrapper for `extract_statements_entities_async`."""
    return asyncio.run(extract_statements_entities_async(chunks=chunks, llm=llm, config=config))


def extract_statements_entities_with_ids(
    items: list[tuple[int, str, str]],
    llm: Any,
    config: Optional[ExtractConfig] = None,
) -> pd.DataFrame:
    """Sync wrapper for `extract_statements_entities_with_ids_async`."""
    return asyncio.run(
        extract_statements_entities_with_ids_async(items=items, llm=llm, config=config)
    )


def _parse_entities_cell(value) -> list[str]:
    """Parse the `entities` cell (JSON array string) into list[str]."""
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]

    if not isinstance(value, str):
        value = str(value)

    s = value.strip()
    if not s:
        return []

    try:
        data = json.loads(s)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        pass

    return [s]


def build_multi_hop_statistics_df(extraction_df: pd.DataFrame) -> pd.DataFrame:
    """Build entity -> unique chunk_id list + frequency from extraction output."""
    if "chunk_id" not in extraction_df.columns:
        raise ValueError("Extraction output must contain column: chunk_id")
    if "entities" not in extraction_df.columns:
        raise ValueError("Extraction output must contain column: entities")

    entity_to_chunks: dict[str, set[int]] = {}

    for _, row in extraction_df.iterrows():
        try:
            chunk_id = int(row["chunk_id"])
        except Exception:
            continue

        entities = _parse_entities_cell(row.get("entities"))
        for ent in entities:
            ent_norm = ent.strip()
            if not ent_norm:
                continue
            entity_to_chunks.setdefault(ent_norm, set()).add(chunk_id)

    records: list[dict[str, Any]] = []
    for ent, chunk_set in entity_to_chunks.items():
        chunk_list = sorted(chunk_set)
        records.append(
            {
                "entity": ent,
                "chunk_list": json.dumps(chunk_list, ensure_ascii=False),
                "frequency": len(chunk_list),
            }
        )

    out_df = pd.DataFrame(records, columns=["entity", "chunk_list", "frequency"])
    out_df = out_df.sort_values(["frequency", "entity"], ascending=[False, True]).reset_index(drop=True)
    return out_df


def _load_chunks_from_json(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("Input JSON must be a JSON array of strings")
    return data


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract factual statements and entities from text chunks (from Postgres doc_id list or JSON list), write extraction CSV, and then write entity statistics CSV."
    )
    parser.add_argument(
        "--input-json",
        help="Optional: Path to JSON file containing a list of chunk strings (debug/local mode). If omitted, uses DOC_ID_LIST from code.",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        help="Output extraction CSV path",
    )
    parser.add_argument(
        "--stats-output-csv",
        help="Output statistics CSV path (default: <output_dir>/multi_hop_extraction_statistics.csv)",
    )
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--chunk-char-limit", type=int, default=50000)
    parser.add_argument("--db-limit", type=int, help="Limit number of chunks fetched from Postgres per doc_id (debug)")
    parser.add_argument(
        "--api-key",
        help="API key (falls back to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--base-url",
        help="Base URL (falls back to OPENAI_BASE_URL env var)",
    )
    parser.add_argument(
        "--model",
        help="Model name (falls back to OPENAI_MODEL env var)",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    # Load local .env so OPENAI_* and POSTGRES_* can be configured without manual 'set'.
    _load_dotenv_near_script(override=False)

    # Decide input source.
    # - If --input-json is provided: use JSON list mode (keeps local debugging possible).
    # - Otherwise: use the hardcoded DOC_ID_LIST and fetch from Postgres.
    items_with_ids: Optional[list[tuple[int, str, str]]] = None
    chunks: Optional[list[str]] = None

    if args.input_json:
        chunks = _load_chunks_from_json(args.input_json)
        logger.info(f"Loaded {len(chunks)} chunks from JSON")
    else:
        if not DOC_ID_LIST:
            raise RuntimeError(
                "DOC_ID_LIST is empty. Please edit scripts/extract_statements_entities.py and set DOC_ID_LIST before running (or pass --input-json for local mode)."
            )

        # Lookup original file names from Nexus DB, then use them as extra context.
        doc_id_to_filename = load_doc_filenames_from_nexus(doc_ids=DOC_ID_LIST)
        logger.info(
            f"Loaded {len(doc_id_to_filename)}/{len(DOC_ID_LIST)} doc_id -> fileName mappings from Nexus"
        )
        items_with_ids = _load_chunks_with_global_ids_from_postgres(
            doc_ids=DOC_ID_LIST,
            limit_per_doc=args.db_limit,
            doc_id_to_filename=doc_id_to_filename,
        )
        logger.info(f"Loaded {len(items_with_ids)} chunks total from {len(DOC_ID_LIST)} doc_ids")

    llm = _build_default_llm(api_key=args.api_key, base_url=args.base_url, model=args.model)

    cfg = ExtractConfig(max_concurrency=args.max_concurrency, chunk_char_limit=args.chunk_char_limit)

    if items_with_ids is not None:
        df = extract_statements_entities_with_ids(items=items_with_ids, llm=llm, config=cfg)
    else:
        assert chunks is not None
        df = extract_statements_entities(chunks=chunks, llm=llm, config=cfg)

    #如果输出文件不存在则创建目录
    output_dir = pathlib.Path(args.output_csv).parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(args.output_csv, index=False, encoding="utf-8")
    logger.info(f"Wrote {len(df)} rows to {args.output_csv}")

    stats_output_csv = args.stats_output_csv
    if not stats_output_csv:
        stats_output_csv = str(output_dir / "multi_hop_extraction_statistics.csv")

    stats_df = build_multi_hop_statistics_df(df)
    stats_df.to_csv(stats_output_csv, index=False, encoding="utf-8")
    logger.info(f"Wrote {len(stats_df)} rows to {stats_output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
