import sqlite3
from yolo_factory.migrations.inference_archive import migrate_inference_archive


def test_archive_migration_is_idempotent_and_keeps_existing_rows(tmp_path):
    path = tmp_path / 'old.db'
    with sqlite3.connect(path) as connection:
        connection.execute('CREATE TABLE inference_runs (id TEXT PRIMARY KEY)')
        connection.execute("INSERT INTO inference_runs VALUES ('old')")
    assert migrate_inference_archive(path) is True
    assert migrate_inference_archive(path) is False
    with sqlite3.connect(path) as connection:
        assert connection.execute('SELECT id, archived_at FROM inference_runs').fetchone() == ('old', None)
