from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskDisplayNameMigrationReport:
    added_columns: int


def migrate_task_display_name(database: Path) -> TaskDisplayNameMigrationReport:
    """Add ``tasks.display_name`` for the human-readable task name.

    The task id stays the stable key used by data directories, APIs and
    training records; ``display_name`` only changes what the UI shows.
    Existing rows keep NULL and fall back to the id in the UI.
    """
    if not database.is_file():
        return TaskDisplayNameMigrationReport(0)
    with sqlite3.connect(database) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks'"
        ).fetchone()
        if table is None:
            return TaskDisplayNameMigrationReport(0)
        existing = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(tasks)")
        }
        if "display_name" in existing:
            return TaskDisplayNameMigrationReport(0)
        connection.execute(
            'ALTER TABLE tasks ADD COLUMN "display_name" VARCHAR(200)'
        )
    return TaskDisplayNameMigrationReport(1)
