"""Version-aware configuration helpers for the regression pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_EVALUATION_VERSIONS = {"1.0", "2.0"}


def normalize_evaluation_version(value: Any) -> str:
    """Return the explicitly configured and validated evaluation version."""
    if value is None or str(value).strip() == "":
        raise ValueError("testset.pipeline.yaml 缺少必填字段 evaluation_version")
    version = str(value).strip()
    if version not in SUPPORTED_EVALUATION_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_EVALUATION_VERSIONS))
        raise ValueError(
            f"不支持的 evaluation_version={version!r}；可选值：{supported}"
        )
    return version


def resolve_dataset_config(raw_config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Validate and copy a testset.pipeline.yaml document without defaults."""
    if not isinstance(raw_config, dict):
        raise ValueError("testset.pipeline.yaml 顶层必须是映射")
    version = normalize_evaluation_version(raw_config.get("evaluation_version"))
    resolved = deepcopy(raw_config)
    resolved["evaluation_version"] = version
    return version, resolved


def write_resolved_pipeline(
    output_root: Path,
    *,
    source_path: Path,
    version: str,
    resolved_config: dict[str, Any],
) -> None:
    """Persist the exact version and resolved config used by a dataset run."""
    output_root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "evaluation_version": version,
        "source_pipeline": str(source_path.resolve()),
    }
    with (output_root / "run_metadata.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(metadata, file, allow_unicode=True, sort_keys=False)
    with (output_root / "resolved_pipeline.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(resolved_config, file, allow_unicode=True, sort_keys=False)
