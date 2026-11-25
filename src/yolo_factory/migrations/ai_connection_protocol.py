from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AiConnectionProtocolMigrationReport:
    added_columns: int


_COLUMNS: tuple[tuple[str, str], ...] = (
    ("api_style", "VARCHAR(32) NOT NULL DEFAULT 'openai_chat'"),
    ("auth_header", "VARCHAR(64)"),
    ("auth_prefix", "VARCHAR(64)"),
    ("capabilities_json", "TEXT NOT NULL DEFAULT '{}'"),
)


def migrate_ai_connection_protocol(database: Path) -> AiConnectionProtocolMigrationReport:
    """Add the wire-protocol settings to ``ai_connections``.

    Existing rows keep working: they default to the OpenAI Chat Completions
    protocol and an empty capability record (i.e. "未验证"), rather than
    inheriting a claim nobody measured.
    """
    if not database.is_file():
        return AiConnectionProtocolMigrationReport(0)
    with sqlite3.connect(database) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_connections'"
        ).fetchone()
        if table is None:
            return AiConnectionProtocolMigrationReport(0)
        existing = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(ai_connections)")
        }
        added = 0
        for name, declaration in _COLUMNS:
            if name in existing:
                continue
            connection.execute(
                f'ALTER TABLE ai_connections ADD COLUMN "{name}" {declaration}'
            )
            added += 1
    return AiConnectionProtocolMigrationReport(added)
