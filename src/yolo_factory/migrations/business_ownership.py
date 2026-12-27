"""Add nullable business ownership fields without inventing historical actors."""
import sqlite3
from pathlib import Path


TABLE_COLUMNS = {
    "tasks": ("created_by", "updated_by"),
    "dataset_releases": ("created_by", "updated_by", "published_by"),
    "training_runs": ("created_by", "updated_by"),
    "model_versions": ("created_by", "updated_by", "published_by"),
    "inference_runs": ("created_by", "updated_by"),
}


def migrate_business_ownership(database: Path) -> int:
    if not database.is_file():
        return 0
    count = 0
    with sqlite3.connect(database) as connection:
        for table, columns in TABLE_COLUMNS.items():
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            existing = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
            for column in columns:
                if column not in existing:
                    connection.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" TEXT')
                    count += 1
    return count
