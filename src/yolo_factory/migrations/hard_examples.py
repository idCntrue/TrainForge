"""Create hard-example storage and add optional batch provenance."""
import sqlite3
from pathlib import Path


def migrate_hard_examples(database: Path) -> None:
    if not database.is_file():
        return
    with sqlite3.connect(database) as connection:
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='frame_batches'").fetchone()
        if exists:
            columns = {row[1] for row in connection.execute('PRAGMA table_info(frame_batches)')}
            for name in ('origin_type', 'origin_ref'):
                if name not in columns:
                    connection.execute(f'ALTER TABLE frame_batches ADD COLUMN {name} TEXT')
        connection.execute('''CREATE TABLE IF NOT EXISTS hard_example_items (
            id VARCHAR(64) PRIMARY KEY, task_id VARCHAR(128), source_type VARCHAR(32) NOT NULL,
            source_ref_json TEXT NOT NULL, media_type VARCHAR(16) NOT NULL, source_path TEXT NOT NULL,
            frame_index BIGINT, image_sha256 VARCHAR(64), class_name VARCHAR(160),
            feedback_type VARCHAR(32) NOT NULL, note VARCHAR(500), status VARCHAR(16) NOT NULL,
            dismiss_reason VARCHAR(500), target_batch_id VARCHAR(128), target_frame_id VARCHAR(160),
            created_by VARCHAR(64), updated_by VARCHAR(64), created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            CHECK (source_type IN ('inference_feedback','threshold_error','false_alarm','low_confidence')),
            CHECK (media_type IN ('image','video')),
            CHECK (feedback_type IN ('false_positive','false_negative','wrong_class','low_confidence','other')),
            CHECK (status IN ('pending','imported','linked','ignored'))
        )''')
        connection.execute('CREATE INDEX IF NOT EXISTS ix_hard_examples_task_status ON hard_example_items(task_id, status)')
        connection.execute('CREATE INDEX IF NOT EXISTS ix_hard_examples_source_status ON hard_example_items(source_type, status)')
        connection.execute('CREATE INDEX IF NOT EXISTS ix_hard_examples_hash_task_type_status ON hard_example_items(image_sha256, task_id, feedback_type, status)')
        connection.execute("""CREATE UNIQUE INDEX IF NOT EXISTS ux_hard_examples_active
            ON hard_example_items(COALESCE(task_id, ''), image_sha256, feedback_type)
            WHERE image_sha256 IS NOT NULL AND status IN ('pending','imported','linked')""")
