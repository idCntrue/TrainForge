import sqlite3
from pathlib import Path


def migrate_inference_archive(database: Path) -> bool:
    if not database.is_file():
        return False
    with sqlite3.connect(database) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inference_runs'").fetchone():
            return False
        columns = {row[1] for row in connection.execute('PRAGMA table_info(inference_runs)')}
        if 'archived_at' in columns:
            return False
        connection.execute('ALTER TABLE inference_runs ADD COLUMN archived_at DATETIME')
    return True
