import sqlite3

from yolo_factory.migrations.hard_examples import migrate_hard_examples


def test_hard_example_migration_is_reentrant_and_preserves_old_batches(tmp_path):
    database = tmp_path / 'registry.db'
    with sqlite3.connect(database) as connection:
        connection.execute('CREATE TABLE frame_batches (id TEXT PRIMARY KEY)')
        connection.execute("INSERT INTO frame_batches (id) VALUES ('old')")
    migrate_hard_examples(database)
    migrate_hard_examples(database)
    with sqlite3.connect(database) as connection:
        assert connection.execute('SELECT origin_type, origin_ref FROM frame_batches').fetchone() == (None, None)
        indexes = {row[1] for row in connection.execute('PRAGMA index_list(hard_example_items)')}
        assert 'ux_hard_examples_active' in indexes
