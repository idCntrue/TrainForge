from pathlib import Path
import sqlite3


def migrate_video_collection_indexes(database: Path) -> None:
    if not database.is_file():
        return
    with sqlite3.connect(database) as connection:
        for table, name, columns in (
            ("frame_assets", "ix_frame_collection_page", "batch_id, lifecycle_status, status, frame_index"),
            ("frame_assets", "ix_frame_video_active", "video_id, lifecycle_status"),
            ("annotation_images", "ix_annotation_status_frame", "status, frame_id"),
            ("video_assets", "ix_video_collection_name", "collection_id, original_name"),
        ):
            if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                connection.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {table} ({columns})")
