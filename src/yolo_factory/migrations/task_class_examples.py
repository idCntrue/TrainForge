from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskClassExamplesMigrationReport:
    created_table: bool
    created_indexes: int


_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS task_class_examples (
    id VARCHAR(160) PRIMARY KEY,
    task_id VARCHAR(128) NOT NULL REFERENCES tasks(id) ON DELETE RESTRICT,
    class_key VARCHAR(160) NOT NULL,
    storage_key TEXT NOT NULL,
    thumb_key TEXT,
    caption VARCHAR(200),
    shapes_json TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at DATETIME NOT NULL
)
"""

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_task_class_examples_task_id ON task_class_examples(task_id)",
    "CREATE INDEX IF NOT EXISTS ix_task_class_examples_class_key ON task_class_examples(class_key)",
)


def migrate_task_class_examples(database: Path) -> TaskClassExamplesMigrationReport:
    """Create ``task_class_examples`` for the per-class annotation guide.

    Every statement is idempotent so the migration can safely run on both new
    and existing databases every time the registry is opened.
    """
    if not database.is_file():
        return TaskClassExamplesMigrationReport(False, 0)
    with sqlite3.connect(database) as connection:
        existing = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='task_class_examples'"
        ).fetchone()
        connection.execute(_TABLE_SQL)
        created_indexes = 0
        for statement in _INDEXES:
            name = statement.split("EXISTS ")[1].split(" ")[0]
            had = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (name,)
            ).fetchone()
            connection.execute(statement)
            if had is None:
                created_indexes += 1
        connection.commit()
    return TaskClassExamplesMigrationReport(existing is None, created_indexes)
