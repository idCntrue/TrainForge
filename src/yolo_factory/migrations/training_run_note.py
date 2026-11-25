from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingRunNoteMigrationReport:
    added_columns: int


def migrate_training_run_note(database: Path) -> TrainingRunNoteMigrationReport:
    """Add ``training_runs.note`` for the operator's free-form remark.

    The note is written by a person after the run finished ("best weight so
    far", "regressed, do not use"), so it lives outside ``config_json``: the
    config describes what was requested, the note describes what was learned.
    Existing rows keep NULL.
    """
    if not database.is_file():
        return TrainingRunNoteMigrationReport(0)
    with sqlite3.connect(database) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_runs'"
        ).fetchone()
        if table is None:
            return TrainingRunNoteMigrationReport(0)
        existing = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(training_runs)")
        }
        if "note" in existing:
            return TrainingRunNoteMigrationReport(0)
        connection.execute('ALTER TABLE training_runs ADD COLUMN "note" TEXT')
    return TrainingRunNoteMigrationReport(1)
