import sqlite3
from pathlib import Path

from yolo_factory.migrations.frame_batch_params import migrate_frame_batch_params
from yolo_factory.registry.database import create_registry


def test_adds_nullable_extraction_settings_idempotently(tmp_path: Path) -> None:
    database = tmp_path / "factory.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE frame_batches (id TEXT PRIMARY KEY, collection_id TEXT NOT NULL, manifest_path TEXT NOT NULL, created_at TEXT)"
        )
        connection.execute(
            "INSERT INTO frame_batches VALUES ('frames-old', 'collection-1', 'frame-batches/t/frames-old/manifest.yaml', '2026-01-01')"
        )

    first = migrate_frame_batch_params(database)
    second = migrate_frame_batch_params(database)

    assert first.added_columns == 5
    assert second.added_columns == 0
    with sqlite3.connect(database) as connection:
        columns = {str(row[1]): row for row in connection.execute("PRAGMA table_info(frame_batches)")}
        row = connection.execute(
            "SELECT interval_seconds, jpeg_quality, start_seconds, end_seconds, max_frames FROM frame_batches"
        ).fetchone()
    assert {"interval_seconds", "jpeg_quality", "start_seconds", "end_seconds", "max_frames"} <= set(columns)
    assert all(columns[name][3] == 0 for name in ("interval_seconds", "jpeg_quality", "start_seconds", "end_seconds", "max_frames"))
    assert row == (None, None, None, None, None)


def test_registry_startup_runs_frame_batch_params_migration(tmp_path: Path) -> None:
    database = tmp_path / "factory.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE frame_batches (id TEXT PRIMARY KEY, collection_id TEXT NOT NULL, manifest_path TEXT NOT NULL, created_at TEXT)"
        )

    create_registry(database)

    with sqlite3.connect(database) as connection:
        columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(frame_batches)")}
    assert "interval_seconds" in columns
