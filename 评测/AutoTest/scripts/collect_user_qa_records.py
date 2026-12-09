#!/usr/bin/env python
"""Collect user Q&A records from Nexus (Postgres) + dialog storage (SSH).

Requirements (from .env)
- PostgreSQL (Nexus)
  POSTGRES_HOST, POSTGRES_PORT, POSTGRES_USER, POSTGRES_PASSWORD, NEXUS_DATABASE

- Dialog storage (SSH + SFTP)
  SSH_HOST, SSH_USERNAME, SSH_PRIVATE_KEY_PATH, DIALOG_STORAGE_DIR

Input
- A list of user ids
- A start/end datetime range: [start, end)
- A list of knowledge base ids

Output
- CSV file: 用户问答内容收集表_{起始日期}_{终止日期}.csv
  Columns:
    question, answer, username, kb_id, feedbackType, feedbackDetail, round_id, dialog_id
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import posixpath
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from loguru import logger


def _load_dotenv_file(path: str, *, override: bool = False) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ."""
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
    """Load a .env from the script directory or its parent directories."""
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


def _parse_list(value: str) -> list[str]:
    items = [x.strip() for x in value.split(",")]
    return [x for x in items if x]


def _parse_dt(value: str) -> datetime:
    """Parse datetime from ISO-like string.

    Accepted examples:
    - 2026-01-01
    - 2026-01-01T00:00:00
    - 2026-01-01 00:00:00
    """
    v = value.strip()
    if len(v) == 10 and v.count("-") == 2:
        return datetime.strptime(v, "%Y-%m-%d")

    v2 = v.replace(" ", "T")
    try:
        return datetime.fromisoformat(v2)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid datetime: {value}") from e


def _dt_token(dt: datetime) -> str:
    # Keep filename Windows-safe: avoid ':'
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0 and dt.microsecond == 0:
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d_%H%M%S")


@dataclass(frozen=True)
class RoundRow:
    round_id: str
    dialog_id: str
    user_id: str
    kb_id: str
    q_time: datetime
    score: Any


def _parse_score(raw: Any) -> Any:
    if raw is None:
        return ""
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, (int, float, bool)):
        return raw
    try:
        return json.loads(str(raw))
    except Exception:
        return str(raw)

def _connect_nexus():
    try:
        import psycopg2  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "psycopg2 is required. Install it via 'pip install psycopg2-binary'."
        ) from e

    host = _get_env_required("POSTGRES_HOST")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    user = _get_env_required("POSTGRES_USER")
    password = _get_env_required("POSTGRES_PASSWORD")
    dbname = os.getenv("NEXUS_DATABASE") or os.getenv("POSTGRES_DATABASE")
    if not dbname:
        raise RuntimeError("Missing required env var: NEXUS_DATABASE (or POSTGRES_DATABASE)")

    conn = psycopg2.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        dbname=dbname,
        connect_timeout=30,
    )
    return conn


def _fetch_rounds(
    *,
    conn,
    user_ids: list[str],
    kb_ids: list[str],
    start_dt: datetime,
    end_dt: datetime,
) -> list[RoundRow]:
    sql = (
        'SELECT r.id, r."dialogPId", r."userPId", r."knowledgeBase", r."closeDt", s."content" '\
        'FROM dialog_round r '\
        'LEFT JOIN dialog_score s ON s."roundPId" = r.id '\
        'WHERE r."userPId" = ANY(%s) '\
        '  AND r."closeDt" >= %s AND r."closeDt" < %s '\
        '  AND r."knowledgeBase" = ANY(%s) '\
        'ORDER BY r."closeDt" ASC'
    )

    with conn.cursor() as cur:
        cur.execute(sql, (user_ids, start_dt, end_dt, kb_ids))
        rows = cur.fetchall()

    out: list[RoundRow] = []
    for rid, did, uid, kbid, close_dt, score in rows:
        if rid is None or did is None or uid is None:
            continue
        out.append(
            RoundRow(
                round_id=str(rid),
                dialog_id=str(did),
                user_id=str(uid),
                kb_id=str(kbid) if kbid is not None else "",
                q_time=close_dt,
                score=_parse_score(score),
            )
        )
    return out


def _log_filter_debug(
    *,
    conn,
    user_ids: list[str],
    kb_ids: list[str],
    start_dt: datetime,
    end_dt: datetime,
) -> None:
    """Log quick counts to help diagnose why 0 rows matched."""

    try:
        with conn.cursor() as cur:
            cur.execute("select current_database(), current_schema()")
            db_schema = cur.fetchone()
            logger.info(f"Nexus db/schema = {db_schema}")

            cur.execute("select count(*) from dialog_round")
            logger.info(f"dialog_round total = {cur.fetchone()[0]}")

            cur.execute('select min("closeDt"), max("closeDt") from dialog_round')
            logger.info(f"dialog_round closeDt range = {cur.fetchone()}")

            cur.execute('select count(*) from dialog_round where "userPId" = any(%s)', (user_ids,))
            logger.info(f"match userPId (only) = {cur.fetchone()[0]}")

            cur.execute(
                'select count(*) from dialog_round where "knowledgeBase" = any(%s)',
                (kb_ids,),
            )
            logger.info(f"match knowledgeBase (only) = {cur.fetchone()[0]}")

            cur.execute(
                'select count(*) from dialog_round where "closeDt" >= %s and "closeDt" < %s',
                (start_dt, end_dt),
            )
            logger.info(f"match closeDt range (only) = {cur.fetchone()[0]}")

            cur.execute(
                'select "knowledgeBase", count(*) c from dialog_round '
                'group by 1 order by c desc nulls last limit 10'
            )
            logger.info(f"top knowledgeBase values = {cur.fetchall()}")

            cur.execute(
                'select "userPId", count(*) c from dialog_round '
                'group by 1 order by c desc nulls last limit 10'
            )
            logger.info(f"top userPId values = {cur.fetchall()}")
    except Exception as e:
        logger.warning(f"Failed to run debug queries: {e}")


def _fetch_usernames(*, conn, user_ids: list[str]) -> dict[str, str]:
    if not user_ids:
        return {}

    sql = 'SELECT id, "userName" FROM auth_user WHERE id = ANY(%s)'
    with conn.cursor() as cur:
        cur.execute(sql, (user_ids,))
        rows = cur.fetchall()

    out: dict[str, str] = {}
    for uid, uname in rows:
        if uid is None:
            continue
        out[str(uid)] = "" if uname is None else str(uname)
    return out


def _fetch_feedback(*, conn, round_ids: list[str]) -> dict[str, tuple[Optional[int], str]]:
    if not round_ids:
        return {}

    sql = 'SELECT "roundPId", "feedbackType", "feedbackDetail" FROM dialog_feedback WHERE "roundPId" = ANY(%s)'
    with conn.cursor() as cur:
        cur.execute(sql, (round_ids,))
        rows = cur.fetchall()

    out: dict[str, tuple[Optional[int], str]] = {}
    for rid, ftype, fdetail in rows:
        if rid is None:
            continue
        detail = "" if fdetail is None else str(fdetail)
        itype: Optional[int]
        try:
            itype = int(ftype) if ftype is not None else None
        except Exception:
            itype = None
        # If multiple rows exist, keep the last one returned.
        out[str(rid)] = (itype, detail)
    return out


def _feedback_label(feedback_type: Optional[int]) -> str:
    if feedback_type == 1:
        return "good"
    if feedback_type == 2:
        return "bad"
    return ""


def _open_sftp():
    try:
        import paramiko  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("paramiko is required. Install it via 'pip install paramiko'.") from e

    ssh_host = _get_env_required("SSH_HOST")
    ssh_username = _get_env_required("SSH_USERNAME")
    ssh_key_path = _get_env_required("SSH_PRIVATE_KEY_PATH")
    ssh_port = int(os.getenv("SSH_PORT", "22"))

    connect_timeout = float(os.getenv("SSH_CONNECT_TIMEOUT", "30"))
    banner_timeout = float(os.getenv("SSH_BANNER_TIMEOUT", "60"))
    auth_timeout = float(os.getenv("SSH_AUTH_TIMEOUT", "60"))
    keepalive_sec = int(os.getenv("SSH_KEEPALIVE_SEC", "30"))

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    # key_filename supports RSA/ED25519/etc; this is simplest/robust.
    client.connect(
        hostname=ssh_host,
        port=ssh_port,
        username=ssh_username,
        key_filename=ssh_key_path,
        look_for_keys=False,
        allow_agent=False,
        timeout=connect_timeout,
        banner_timeout=banner_timeout,
        auth_timeout=auth_timeout,
    )

    try:
        transport = client.get_transport()
        if transport is not None:
            transport.set_keepalive(keepalive_sec)
    except Exception:
        pass

    sftp = client.open_sftp()
    return client, sftp


def _open_sftp_with_retries(*, max_attempts: int = 5, base_sleep_sec: float = 1.0):
    """Open SSH+SFTP with retries.

    The Paramiko error "Error reading SSH protocol banner" is often transient
    (server load, network jitter, firewall middleboxes). Retrying usually fixes it.
    """

    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _open_sftp()
        except Exception as e:
            last_err = e
            if attempt >= max_attempts:
                break
            sleep_sec = base_sleep_sec * (2 ** (attempt - 1))
            sleep_sec = min(sleep_sec, 15.0)
            logger.warning(
                f"SSH connect failed (attempt {attempt}/{max_attempts}): {e}. "
                f"Retrying in {sleep_sec:.1f}s..."
            )
            time.sleep(sleep_sec)

    raise RuntimeError(f"Failed to connect SSH after {max_attempts} attempts: {last_err}")


def _read_round_json(
    *,
    sftp,
    dialog_storage_dir: str,
    dialog_id: str,
    round_id: str,
    raise_on_connection_error: bool = False,
) -> dict[str, Any]:
    remote_path = posixpath.join(dialog_storage_dir.rstrip("/"), str(dialog_id), f"{round_id}.json")
    try:
        with sftp.open(remote_path, "r") as f:
            raw = f.read()
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="replace")
        else:
            text = str(raw)
        return json.loads(text)
    except FileNotFoundError:
        logger.warning(f"Missing round json: {remote_path}")
        return {}
    except Exception as e:
        msg = str(e)
        if raise_on_connection_error and (
            "SSH" in msg
            or "banner" in msg.lower()
            or "Socket" in msg
            or "socket" in msg
            or "EOF" in msg
            or "EOFError" in msg
        ):
            raise
        logger.warning(f"Failed to read/parse json: {remote_path} ({e})")
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect user Q&A records from Nexus + dialog storage")
    parser.add_argument(
        "--user-ids",
        required=True,
        help='Comma-separated user id list, e.g. "u1,u2"',
    )
    parser.add_argument(
        "--kb-ids",
        required=True,
        help='Comma-separated knowledge base id list, e.g. "kb1,kb2"',
    )
    parser.add_argument("--start", required=True, type=_parse_dt, help='Start datetime (inclusive), e.g. "2026-01-01"')
    parser.add_argument("--end", required=True, type=_parse_dt, help='End datetime (exclusive), e.g. "2026-02-01"')
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print extra debug counts (useful when 0 rows matched).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output CSV path. Default: ./用户问答内容收集表_{start}_{end}.csv",
    )

    args = parser.parse_args()

    user_ids = _parse_list(args.user_ids)
    kb_ids = _parse_list(args.kb_ids)
    start_dt: datetime = args.start
    end_dt: datetime = args.end

    if not user_ids:
        raise SystemExit("--user-ids is empty")
    if not kb_ids:
        raise SystemExit("--kb-ids is empty")
    if end_dt <= start_dt:
        raise SystemExit("--end must be greater than --start")

    _load_dotenv_near_script(override=False)

    output_path = args.output
    if not output_path:
        output_name = f"用户问答内容收集表_{_dt_token(start_dt)}_{_dt_token(end_dt)}.csv"
        output_path = str(pathlib.Path.cwd() / output_name)

    conn = _connect_nexus()
    try:
        rounds = _fetch_rounds(conn=conn, user_ids=user_ids, kb_ids=kb_ids, start_dt=start_dt, end_dt=end_dt)
        logger.info(f"Matched dialog_round rows: {len(rounds)}")

        if args.debug or not rounds:
            _log_filter_debug(
                conn=conn,
                user_ids=user_ids,
                kb_ids=kb_ids,
                start_dt=start_dt,
                end_dt=end_dt,
            )

        unique_user_ids = sorted({r.user_id for r in rounds})
        unique_round_ids = sorted({r.round_id for r in rounds})

        usernames = _fetch_usernames(conn=conn, user_ids=unique_user_ids)
        feedback = _fetch_feedback(conn=conn, round_ids=unique_round_ids)

    finally:
        try:
            conn.close()
        except Exception:
            pass

    dialog_storage_dir = _get_env_required("DIALOG_STORAGE_DIR")

    ssh_client = None
    sftp = None
    try:
        ssh_client, sftp = _open_sftp_with_retries(max_attempts=5)

        fieldnames = [
            "question",
            "answer",
            "username",
            "kb_id",
            "feedbackType",
            "feedbackDetail",
            "round_id",
            "dialog_id",
            "user_id",
            "q_time",
            "score",
        ]

        out_dir = pathlib.Path(output_path).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for r in rounds:
                try:
                    payload = _read_round_json(
                        sftp=sftp,
                        dialog_storage_dir=dialog_storage_dir,
                        dialog_id=r.dialog_id,
                        round_id=r.round_id,
                        raise_on_connection_error=True,
                    )
                except Exception as e:
                    logger.warning(f"SFTP read failed for round_id={r.round_id}: {e}. Reconnecting once...")
                    try:
                        if sftp is not None:
                            sftp.close()
                    except Exception:
                        pass
                    try:
                        if ssh_client is not None:
                            ssh_client.close()
                    except Exception:
                        pass

                    ssh_client, sftp = _open_sftp_with_retries(max_attempts=3)
                    payload = _read_round_json(
                        sftp=sftp,
                        dialog_storage_dir=dialog_storage_dir,
                        dialog_id=r.dialog_id,
                        round_id=r.round_id,
                        raise_on_connection_error=False,
                    )

                question = ""
                answer = ""
                try:
                    ask = payload.get("ask") if isinstance(payload, dict) else None
                    if isinstance(ask, dict):
                        question = str(ask.get("question") or "")
                except Exception:
                    question = ""

                try:
                    ans = payload.get("answer") if isinstance(payload, dict) else None
                    if isinstance(ans, dict):
                        answer = str(ans.get("content") or "")
                except Exception:
                    answer = ""

                uname = usernames.get(r.user_id, "")
                ftype_int, fdetail = feedback.get(r.round_id, (None, ""))

                writer.writerow(
                    {
                        "question": question,
                        "answer": answer,
                        "username": uname,
                        "kb_id": r.kb_id,
                        "feedbackType": _feedback_label(ftype_int),
                        "feedbackDetail": fdetail,
                        "round_id": r.round_id,
                        "dialog_id": r.dialog_id,
                        "user_id": r.user_id,
                        "q_time": r.q_time.isoformat(),
                        "score": r.score,
                    }
                )

        logger.info(f"Wrote CSV: {output_path}")
        return 0

    finally:
        try:
            if sftp is not None:
                sftp.close()
        except Exception:
            pass
        try:
            if ssh_client is not None:
                ssh_client.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
