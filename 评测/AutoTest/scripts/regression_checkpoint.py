"""Small atomic checkpoint store for row-level regression work."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import re
import tempfile
from pathlib import Path
from typing import Any


def _json_safe(value: Any) -> Any:
    """Convert common dataframe/numpy values into stable JSON values."""
    if value is None or value.__class__.__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def fingerprint(value: Any) -> str:
    """Return a stable digest for request inputs and relevant configuration."""
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def checkpoint_path(directory: Path, scope: str) -> Path:
    """Build a readable, collision-resistant checkpoint filename."""
    safe_scope = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff.-]+", "_", scope).strip("_.")
    safe_scope = safe_scope[:80] or "regression"
    suffix = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:12]
    return directory / ".checkpoints" / f"{safe_scope}_{suffix}.json"


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON durably and atomically next to its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload, temp_file, ensure_ascii=False, indent=2)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def write_dataframe_atomic(frame: Any, path: str | Path, encoding: str = "utf-8-sig") -> None:
    """Replace a CSV atomically so readers never see a half-written file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        frame.to_csv(temp_path, index=False, encoding=encoding)
        with temp_path.open("rb+") as temp_file:
            os.fsync(temp_file.fileno())
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


class SampleCheckpoint:
    """Persist status and result for each row, replacing the file atomically."""

    SCHEMA_VERSION = 1

    def __init__(self, path: Path, row_fingerprints: dict[int, str]):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        saved_rows: dict[str, dict[str, Any]] = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("schema_version") == self.SCHEMA_VERSION:
                candidate = saved.get("rows", {})
                if isinstance(candidate, dict):
                    saved_rows = candidate
        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            saved_rows = {}

        self.rows: dict[str, dict[str, Any]] = {}
        for row_idx, row_fingerprint in row_fingerprints.items():
            key = str(row_idx)
            prior = saved_rows.get(key)
            if isinstance(prior, dict) and prior.get("fingerprint") == row_fingerprint:
                self.rows[key] = prior
            else:
                self.rows[key] = {
                    "fingerprint": row_fingerprint,
                    "status": "pending",
                }
        self._save()

    def completed_results(self) -> dict[int, Any]:
        """Return saved successful row results only."""
        return {
            int(key): row["result"]
            for key, row in self.rows.items()
            if row.get("status") == "success" and "result" in row
        }

    def saved_results(self) -> dict[int, Any]:
        """Return every saved row result, including partial and failed rows."""
        return {
            int(key): row["result"]
            for key, row in self.rows.items()
            if "result" in row
        }

    def mark_running(self, row_indices: list[int]) -> None:
        for row_idx in row_indices:
            row = self.rows.get(str(row_idx))
            if row is not None and row.get("status") != "success":
                row["status"] = "running"
                row.pop("error", None)
        self._save()

    def record(self, row_idx: int, status: str, result: Any) -> None:
        row = self.rows[str(row_idx)]
        row["status"] = status
        row["result"] = _json_safe(result)
        row.pop("error", None)
        if status != "success":
            row["error"] = self._extract_error(result)
        self._save()

    @staticmethod
    def _extract_error(result: Any) -> str:
        if isinstance(result, dict):
            for key in ("_autotest_request_error", "request_error", "error"):
                if result.get(key):
                    return str(result[key])[:2000]
        if isinstance(result, (list, tuple)):
            for item in reversed(result):
                if isinstance(item, dict):
                    for key in ("_autotest_request_error", "request_error", "error"):
                        if item.get(key):
                            return str(item[key])[:2000]
                if isinstance(item, str) and item:
                    # 1.0 response tuple includes error text immediately before elapsed time.
                    return item[:2000]
        return ""

    def _save(self) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "rows": self.rows,
        }
        write_json_atomic(self.path, payload)


def dataframe_checkpoint(
    *,
    input_path: str | Path,
    output_path: str | Path,
    stage: str,
    frame: Any,
    config: Any,
) -> SampleCheckpoint:
    """Create a row checkpoint whose fingerprints include inputs and settings."""
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    run_fingerprint = {
        "stage": stage,
        "input_path": str(source),
        "output_path": str(output),
        "config": config,
    }
    row_fingerprints = {
        int(row_idx): fingerprint(
            {"run": run_fingerprint, "row": row.to_dict()}
        )
        for row_idx, row in frame.iterrows()
    }
    scope = f"{stage}_{source.stem}_{output.name}"
    return SampleCheckpoint(
        checkpoint_path(output.parent, scope),
        row_fingerprints,
    )
