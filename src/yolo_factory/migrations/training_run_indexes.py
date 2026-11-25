from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS ix_training_runs_status_created_at "
    "ON training_runs (status, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_training_runs_task_type_created_at "
    "ON training_runs (task_type, created_at DESC)",
)


@dataclass(frozen=True)
class TrainingRunIndexMigrationReport:
    created: int


def migrate_training_run_indexes(database: Path) -> TrainingRunIndexMigrationReport:
    """Keep the paginated training list fast as the registry grows.

    The page query filters by status group and task type, then orders by
    ``created_at DESC``; without these composite indexes SQLite sorts the whole
    filtered set on every request.
    """
    if not database.is_file():
        return TrainingRunIndexMigrationReport(0)
    created = 0
    with sqlite3.connect(database) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_runs'"
        ).fetchone()
        if table is None:
            return TrainingRunIndexMigrationReport(0)
        for statement in _INDEXES:
            name = statement.split("IF NOT EXISTS ", 1)[1].split(" ", 1)[0]
            existed = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (name,)
            ).fetchone()
            connection.execute(statement)
            if existed is None:
                created += 1
    return TrainingRunIndexMigrationReport(created)
