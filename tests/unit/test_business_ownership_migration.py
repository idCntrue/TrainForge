import sqlite3

from yolo_factory.migrations.business_ownership import TABLE_COLUMNS, migrate_business_ownership


def test_ownership_migration_is_reentrant_and_preserves_unknown_history(tmp_path):
    database = tmp_path / "registry.db"
    with sqlite3.connect(database) as connection:
        for table in TABLE_COLUMNS:
            connection.execute(f'CREATE TABLE "{table}" (id TEXT PRIMARY KEY)')
            connection.execute(f'INSERT INTO "{table}" (id) VALUES (?)', ("old",))
    assert migrate_business_ownership(database) == sum(map(len, TABLE_COLUMNS.values()))
    assert migrate_business_ownership(database) == 0
    with sqlite3.connect(database) as connection:
        for table, columns in TABLE_COLUMNS.items():
            assert connection.execute(f'SELECT {", ".join(columns)} FROM "{table}"').fetchone() == (None,) * len(columns)
