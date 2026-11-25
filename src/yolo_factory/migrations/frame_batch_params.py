from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameBatchParamsMigrationReport:
    added_columns: int


_COLUMNS: tuple[tuple[str, str], ...] = (
    ("interval_seconds", "REAL"),
    ("jpeg_quality", "INTEGER"),
    ("start_seconds", "REAL"),
    ("end_seconds", "REAL"),
    ("max_frames", "INTEGER"),
)


def migrate_frame_batch_params(database: Path) -> FrameBatchParamsMigrationReport:
    """Add per-batch extraction settings to ``frame_batches``.

    Batches created before this change keep NULL in every column; the UI then
    falls back to showing no parameter line instead of inventing defaults.
    """
    if not database.is_file():
        return FrameBatchParamsMigrationReport(0)
    with sqlite3.connect(database) as connection:
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='frame_batches'"
        ).fetchone()
        if table is None:
            return FrameBatchParamsMigrationReport(0)
        existing = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(frame_batches)")
        }
        added = 0
        for name, sql_type in _COLUMNS:
            if name in existing:
                continue
            connection.execute(
                f'ALTER TABLE frame_batches ADD COLUMN "{name}" {sql_type}'
            )
            added += 1
    return FrameBatchParamsMigrationReport(added)
