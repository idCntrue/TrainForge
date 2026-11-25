"""One-off cleanup: remove failed stop-button annotation exports on production.

Only the six export ids listed below are touched, and each one is skipped if any
dataset release references it. Paths are checked to stay inside
/data/annotation-exports/stop-button/native before anything is deleted.

Usage inside the api container:
    python cleanup-failed-exports.py          # dry run
    python cleanup-failed-exports.py --apply
"""

from __future__ import annotations

import sqlite3
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/data")
DB = ROOT / "registry" / "factory.db"
TASK = "stop-button"
BASE = (ROOT / "annotation-exports" / TASK / "native").resolve()
EXPORT_IDS = [
    "annotation-stop-button-native-stop-button-20261124-135712-149",
    "annotation-stop-button-native-native-reviewed-20261124-140008-197",
    "annotation-stop-button-native-native-reviewed-20261124-153654-528",
    "annotation-stop-button-native-native-reviewed-20261124-154047-192",
    "annotation-stop-button-native-native-reviewed-20261124-155606-342",
    "annotation-stop-button-native-native-reviewed-20261124-163408-771",
]


def dir_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main(apply: bool) -> int:
    if apply:
        backup = DB.with_name(f"factory.before-export-cleanup-{datetime.now():%Y%m%d-%H%M%S}.db")
        source = sqlite3.connect(DB)
        target = sqlite3.connect(backup)
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        print(f"registry backed up to {backup}")

    connection = sqlite3.connect(DB)
    freed = 0
    removed = 0
    try:
        for export_id in EXPORT_IDS:
            row = connection.execute(
                "select zip_path, task_id from annotation_exports where id = ?", (export_id,)
            ).fetchone()
            if row is None:
                print(f"skip   {export_id}: not in registry")
                continue
            zip_path, task_id = row
            if task_id != TASK:
                print(f"refuse {export_id}: belongs to task {task_id}")
                continue
            refs = connection.execute(
                "select count(*) from dataset_releases where annotation_export_id = ?", (export_id,)
            ).fetchone()[0]
            if refs:
                print(f"refuse {export_id}: referenced by {refs} dataset release(s)")
                continue
            export_dir = (ROOT / zip_path).resolve().parent
            try:
                export_dir.relative_to(BASE)
            except ValueError:
                print(f"refuse {export_id}: {export_dir} is outside {BASE}")
                continue
            if not export_dir.is_dir():
                print(f"stale  {export_id}: directory already missing ({export_dir})")
                size = 0
            else:
                size = dir_size(export_dir)
            print(f"{'delete' if apply else 'would delete'} {export_id}  {size / 1024 / 1024:.1f} MB  {export_dir}")
            if not apply:
                continue
            if export_dir.is_dir():
                shutil.rmtree(export_dir)
            if export_dir.exists():
                print(f"  error: {export_dir} still exists, row kept")
                continue
            connection.execute("delete from annotation_exports where id = ?", (export_id,))
            connection.commit()
            freed += size
            removed += 1
    finally:
        connection.close()
    print(f"\n{'removed' if apply else 'would remove'} {len(EXPORT_IDS) if not apply else removed} export(s), "
          f"{freed / 1024 / 1024:.1f} MB freed")
    return 0


if __name__ == "__main__":
    sys.exit(main("--apply" in sys.argv))
