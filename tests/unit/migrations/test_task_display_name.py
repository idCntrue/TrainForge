import sqlite3
from pathlib import Path

from yolo_factory.migrations.task_display_name import migrate_task_display_name
from yolo_factory.registry.database import create_registry


def test_adds_nullable_display_name_to_legacy_tasks_idempotently(tmp_path: Path) -> None:
    database = tmp_path / "factory.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, task_type TEXT NOT NULL, annotation_format TEXT NOT NULL, classes_json TEXT NOT NULL, created_at TEXT)"
        )
        connection.execute(
            "INSERT INTO tasks VALUES ('surface-defects', 'detect', 'yolo-detect', '[]', '2026-01-01')"
        )

    first = migrate_task_display_name(database)
    second = migrate_task_display_name(database)

    assert first.added_columns == 1
    assert second.added_columns == 0
    with sqlite3.connect(database) as connection:
        columns = {str(row[1]): row for row in connection.execute("PRAGMA table_info(tasks)")}
        row = connection.execute(
            "SELECT id, display_name FROM tasks"
        ).fetchone()
    assert columns["display_name"][3] == 0
    assert row == ("surface-defects", None)


def test_registry_startup_runs_task_display_name_migration(tmp_path: Path) -> None:
    database = tmp_path / "factory.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, task_type TEXT NOT NULL, annotation_format TEXT NOT NULL, classes_json TEXT NOT NULL, created_at TEXT)"
        )

    create_registry(database)

    with sqlite3.connect(database) as connection:
        columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(tasks)")}
    assert "display_name" in columns
